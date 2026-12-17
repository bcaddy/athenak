//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file NCR_radiative_snr.cpp
//! \brief A supernova remnant in a uniform medium, cooled by the NCR network.
//!
//! Port of Tigris's radiative_snr problem generator (src/pgen/radiative_snr.cpp
//! on the radiative_snr branch) and of the SubCellScheme in that branch's
//! src/feedback/injection.cpp. The NCR network replaces Tigris's cooling function and
//! operator split cooling solver. Kept from the original:
//!   - a uniform ambient medium at n_H = rho_0 and P/k_B = pgas_0, optionally with a
//!     uniform B_y set by the plasma beta beta_0 when run with MHD
//!   - a single supernova at t=0, injected with the subcell scheme
//!   - the optional density perturbation (amp_den) and decaying turbulence
//!     (turb_flag = 1, v3d)
//!   - the SNR history outputs, except the cooling solver's e_cool and e_floor
//! Not ported: thermal conduction, repeated supernovae (t_SN, dt_SN), AMR, and the
//! cooling function printers. The mesh must be uniform, and the injection sphere must
//! not cross the edge of the domain. Tigris's <feedback> and <perturbation>
//! parameters are read from <problem>, as AthenaK accepts only its own input blocks.
//!
//! The random density and velocity fields are drawn as in GOW17_decaying_turbulence,
//! with Athena++'s PerturbationGenerator spectrum, and are normalized analytically: the
//! density perturbation to unit standard deviation and the velocity to a volume rms of
//! v3d. Athena++ instead scales the velocity so that the kinetic energy added, with the
//! actual density and the supernova's momentum, is 0.5 rho_0 v3d^2 V, and removes the
//! mass weighted mean momentum. The two differ only at second order in the density
//! perturbation and in the overlap with the supernova.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "chemistry/chemistry.hpp"
#include "chemistry/radiation/radiation.hpp"
#include "chemistry/thermo/thermo.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "mhd/mhd.hpp"
#include "outputs/outputs.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "units/units.hpp"
#include "utils/random.hpp"

namespace {
// The supernova position, read by the history function
Real x_sn, y_sn, z_sn;

// History: gas hotter than this is hot gas, in K
constexpr Real kTempHot = 2.0e4;
// History: cooler gas moving outwards faster than this is shell gas, in code units
constexpr Real kVrShell = 1.0;
// The number of history variables
constexpr int kNHist = 10;

//----------------------------------------------------------------------------------------
//! \brief The subcell weight at radius r near the edge of the injection region, as
//! SubCellScheme::BoundaryWeight. All lengths are in grid cells.
KOKKOS_INLINE_FUNCTION Real BoundaryWeight(const Real r, const Real rfb_res,
                                           const Real dx_sc) {
  if (r < rfb_res - 0.5 * dx_sc) {
    return 1.0;
  } else if (r < rfb_res + 0.5 * dx_sc) {
    return (rfb_res - r) / dx_sc + 0.5;
  }
  return 0.0;
}

//----------------------------------------------------------------------------------------
//! \brief The temperature in K of gas with internal energy E_ergs per H, as the NCR
//! network sees it. The network solves x_e and T together in its private
//! SolveElectrons_; here the same solution is found from its public interface, as the
//! T where T C_v(x_e(T)) = E_ergs, with x_e(T) from NCRNetwork::ElectronAbundance at
//! fixed T. C_v grows with x_e, which lies between 0 and 1.5 (H+, He and metals), so
//! the root is between E_ergs / C_v(x_e = 1.5) and E_ergs / C_v(x_e = 0); it is
//! found by bisection in ln T to round-off.
KOKKOS_INLINE_FUNCTION Real NCRTemperature(
    const chemistry::NCRSettings &settings,
    const RegisterArray<Real, chemistry::NCRNetwork::n_freq> &rad, const Real n_H,
    const Real E_ergs, const Real xH2, const Real xH_plus, const Real gamma) {
  using chemistry::NCRNetwork;
  using chemistry::Thermo;
  Real ln_lo = Kokkos::log(E_ergs / Thermo::CvCold(xH2, NCRNetwork::xHe, 1.5, gamma));
  Real ln_hi = Kokkos::log(E_ergs / Thermo::CvCold(xH2, NCRNetwork::xHe, 0.0, gamma));
  // the bracket is at most ln(2.6 / 1.1) wide, so 50 halvings reach round-off
  for (int iter = 0; iter < 50; ++iter) {
    const Real ln_mid = 0.5 * (ln_lo + ln_hi);
    const Real T = Kokkos::exp(ln_mid);
    const Real xe =
        NCRNetwork::ElectronAbundance(settings, rad, n_H, T, xH2, xH_plus);
    if (T * Thermo::CvCold(xH2, NCRNetwork::xHe, xe, gamma) < E_ergs) {
      ln_lo = ln_mid;
    } else {
      ln_hi = ln_mid;
    }
  }
  return Kokkos::exp(0.5 * (ln_lo + ln_hi));
}

//----------------------------------------------------------------------------------------
//! \brief Random Fourier modes of an ncomp component field, as in
//! GOW17_decaying_turbulence:
//!   f(x) = sum_k [a_k cos(k.x) + b_k sin(k.x)],
//! over the wavevectors k = 2 pi n / L with nlow <= |n| <= nhigh, one of each +-n pair.
//! Every component of a_k and b_k is uniform in (-1, 1) times |n|^-(expo+2)/2, from
//! RanSt seeded with seed. Each row holds k (3 entries), a (ncomp), then b (ncomp).
//! The modes are orthogonal on the periodic box, so the mean of |f|^2 is
//! sum_k (|a_k|^2 + |b_k|^2) / 2 exactly; the field is scaled so that it is norm^2.
DualArray2D<Real> RandomModes(const int nlow, const int nhigh, const Real expo,
                              const int seed, const int ncomp, const Real norm,
                              const Real two_pi_l[3]) {
  // One wavevector of each +-n pair, the one whose first nonzero component is
  // positive, with nlow <= |n| <= nhigh
  auto is_mode = [nlow, nhigh](const int nx, const int ny, const int nz) {
    const bool upper_half =
        (nx > 0) || (nx == 0 && ny > 0) || (nx == 0 && ny == 0 && nz > 0);
    const int nsq = nx * nx + ny * ny + nz * nz;
    return upper_half && nsq >= nlow * nlow && nsq <= nhigh * nhigh;
  };
  int nmodes = 0;
  for (int nx = 0; nx <= nhigh; ++nx) {
    for (int ny = -nhigh; ny <= nhigh; ++ny) {
      for (int nz = -nhigh; nz <= nhigh; ++nz) {
        if (is_mode(nx, ny, nz)) nmodes++;
      }
    }
  }

  const int ncol = 3 + 2 * ncomp;
  DualArray2D<Real> modes("random_modes", nmodes, ncol);
  RNG_State rng_state;
  rng_state.idum = -seed;  // a non-positive idum seeds RanSt
  Real mean_sq = 0.0;
  int m = 0;
  for (int nx = 0; nx <= nhigh; ++nx) {
    for (int ny = -nhigh; ny <= nhigh; ++ny) {
      for (int nz = -nhigh; nz <= nhigh; ++nz) {
        if (!is_mode(nx, ny, nz)) continue;
        const int nsq = nx * nx + ny * ny + nz * nz;
        const Real weight = std::pow(static_cast<Real>(nsq), -(expo + 2.0) / 4.0);
        modes.h_view(m, 0) = nx * two_pi_l[0];
        modes.h_view(m, 1) = ny * two_pi_l[1];
        modes.h_view(m, 2) = nz * two_pi_l[2];
        for (int c = 3; c < ncol; ++c) {
          // Uniform in (-1, 1). 2 RanSt is exact, so the result is the same whether or
          // not the compiler fuses it with the subtraction
          modes.h_view(m, c) = weight * (2.0 * RanSt(&rng_state) - 1.0);
          mean_sq += 0.5 * SQR(modes.h_view(m, c));
        }
        m++;
      }
    }
  }

  // Scale to the requested rms
  const Real scale = norm / std::sqrt(mean_sq);
  for (int mode = 0; mode < nmodes; ++mode) {
    for (int c = 3; c < ncol; ++c) modes.h_view(mode, c) *= scale;
  }
  modes.template modify<HostMemSpace>();
  modes.template sync<DevMemSpace>();
  return modes;
}

//----------------------------------------------------------------------------------------
//! \brief The history sums over this rank's cells, with the NCR temperature computed
//! with the radiation functor RadFunc_t
template <typename RadFunc_t>
array_sum::GlobalSum SNRHistorySums(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  const bool is_mhd = (pmbp->pmhd != nullptr);
  auto &w0 = is_mhd ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  const Real gamma = is_mhd ? pmbp->pmhd->peos->eos_data.gamma
                            : pmbp->phydro->peos->eos_data.gamma;
  auto &size = pmbp->pmb->mb_size;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, nx1 = indcs.nx1;
  const int js = indcs.js, nx2 = indcs.nx2;
  const int ks = indcs.ks, nx3 = indcs.nx3;

  // Unit conversions, and the network settings and radiation for the temperature
  const Real density_cgs = pmbp->punit->density_cgs();
  const Real energy_density_cgs = pmbp->punit->pressure_cgs();
  const Real d_to_n_H =
      density_cgs / (pmbp->pchemistry->mu_H * pmbp->punit->hydrogen_mass_cgs);
  const chemistry::NCRSettings settings =
      pmbp->pchemistry->GetNetworkSettings<chemistry::NCRSettings>();
  const RadFunc_t rad_func(pmbp->pchemistry->GetRadiation());
  const int chem_start = pmbp->pchemistry->get_chemistry_scalars_first_idx();

  const Real x0 = x_sn, y0 = y_sn, z0 = z_sn;
  const Real temp_hot = kTempHot, vr_shell = kVrShell;
  const int nmkji = pmbp->nmb_thispack * nx3 * nx2 * nx1;
  const int nkji = nx3 * nx2 * nx1;
  const int nji = nx2 * nx1;
  array_sum::GlobalSum sums;
  Kokkos::parallel_reduce(
      "NCR_radiative_snr_history", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
        // compute m,k,j,i indices of thread
        const int m = idx / nkji;
        const int k = (idx - m * nkji) / nji + ks;
        const int j = (idx - m * nkji - (k - ks) * nji) / nx1 + js;
        const int i = (idx - m * nkji - (k - ks) * nji - (j - js) * nx1) + is;

        const Real vol = size.d_view(m).dx1 * size.d_view(m).dx2 * size.d_view(m).dx3;
        const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min,
                                   size.d_view(m).x1max) - x0;
        const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min,
                                   size.d_view(m).x2max) - y0;
        const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min,
                                   size.d_view(m).x3max) - z0;
        const Real rad = Kokkos::sqrt(x * x + y * y + z * z);

        const Real rho = w0(m, IDN, k, j, i);
        const Real e_int = w0(m, IEN, k, j, i);
        // Radial velocity, zero at the center where its direction is undefined
        const Real vr = (rad > 0.0) ? (w0(m, IVX, k, j, i) * x +
                                       w0(m, IVY, k, j, i) * y +
                                       w0(m, IVZ, k, j, i) * z) / rad
                                    : 0.0;

        // The temperature as the network sees it
        const Real n_H = rho * d_to_n_H;
        const Real temp = NCRTemperature(
            settings, rad_func(m, k, j, i), n_H, e_int * energy_density_cgs / n_H,
            w0(m, chem_start + chemistry::NCRNetwork::IH2, k, j, i),
            w0(m, chem_start + chemistry::NCRNetwork::IH_plus, k, j, i), gamma);

        array_sum::GlobalSum hvars;
        for (int n = 0; n < NREDUCTION_VARIABLES; ++n) {
          hvars.the_array[n] = 0.0;
        }
        // whole gas
        hvars.the_array[0] = e_int * vol;
        hvars.the_array[1] = rho * vr * vol;
        if (temp > temp_hot) {
          // hot gas
          hvars.the_array[2] = vol;
          hvars.the_array[3] = rho * vol;
          hvars.the_array[4] = e_int * vol;
        } else if (vr > vr_shell) {
          // shell gas
          hvars.the_array[5] = vol;
          hvars.the_array[6] = rho * vol;
          hvars.the_array[7] = e_int * vol;
          hvars.the_array[8] = rho * vr * vol;
          hvars.the_array[9] = rho * rad * vol;
        }
        mb_sum += hvars;
      },
      Kokkos::Sum<array_sum::GlobalSum>(sums));
  Kokkos::fence();
  return sums;
}

//----------------------------------------------------------------------------------------
//! \brief The SNR history: the thermal energy and radial momentum of all the gas, the
//! volume, mass and thermal energy of the hot gas (T > 2e4 K), and the volume, mass,
//! thermal energy, radial momentum and mass weighted radius (sum of rho r dV) of the
//! shell gas (cooler gas with v_r > 1 km/s). Radii and v_r are measured from the
//! supernova.
void NCRRadiativeSNRHistory(HistoryData *pdata, Mesh *pm) {
  pdata->nhist = kNHist;
  pdata->label[0] = "e_th";
  pdata->label[1] = "pr";
  pdata->label[2] = "V_hot";
  pdata->label[3] = "M_hot";
  pdata->label[4] = "e_hot";
  pdata->label[5] = "V_sh";
  pdata->label[6] = "M_sh";
  pdata->label[7] = "e_sh";
  pdata->label[8] = "pr_sh";
  pdata->label[9] = "RM_sh";

  using chemistry::NCRNetwork;
  using chemistry::Radiation;
  const std::string &integrator =
      pm->pmb_pack->pchemistry->GetRadiation().integrator;
  array_sum::GlobalSum sums;
  if (integrator == "six_ray") {
    sums = SNRHistorySums<Radiation::ShieldedRadiationFunc<NCRNetwork>>(pm);
  } else {
    sums = SNRHistorySums<Radiation::ConstantRadiationFunc<NCRNetwork>>(pm);
  }
  for (int n = 0; n < pdata->nhist; ++n) {
    pdata->hdata[n] = sums.the_array[n];
  }
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::NCRRadiativeSNR()
//! \brief Uniform medium with a supernova injected at t=0 with the subcell scheme of
//! Tigris's SubCellScheme::Inject. Each grid cell is split into N_sc^3 subcells, and
//! the subcells within rfb_res + 0.5/N_sc cells of the supernova each get an equal
//! share of the ejecta mass M_ej and energy E_SN, weighted down linearly over the last
//! subcell at the edge of the region. fb_op sets the fraction of each subcell's energy
//! given as radial momentum: 0 or 3, r/rmax; 1, none; 2, all of it. Each subcell's
//! mass, momentum and energy are simply added, so each cell sums its own subcells.
//! Cells that get any subcell are set fully ionized.

void ProblemGenerator::NCRRadiativeSNR(ParameterInput *pin, const bool restart) {
  // The history function and what it needs, also on restarts
  user_hist_func = NCRRadiativeSNRHistory;
  x_sn = pin->GetOrAddReal("problem", "x_SN", 0.0);
  y_sn = pin->GetOrAddReal("problem", "y_SN", 0.0);
  z_sn = pin->GetOrAddReal("problem", "z_SN", 0.0);
  if (restart) return;

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  // ----- Check the setup -----
  if (pmbp->pchemistry == nullptr ||
      pin->GetString("chemistry", "network") != "NCR") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "NCR_radiative_snr requires <chemistry>/network = NCR" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!pmy_mesh_->three_d) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "NCR_radiative_snr only works in 3D" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (pmy_mesh_->multilevel) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "NCR_radiative_snr requires a uniform mesh, without SMR or AMR"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // The mesh is uniform, so every MeshBlock has the same cells
  const Real dx = pmbp->pmb->mb_size.h_view(0).dx1;
  if (std::abs(pmbp->pmb->mb_size.h_view(0).dx2 - dx) > 1.0e-12 * dx ||
      std::abs(pmbp->pmb->mb_size.h_view(0).dx3 - dx) > 1.0e-12 * dx) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "NCR_radiative_snr requires cubic cells" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // ----- Get the input parameters from the input file -----
  // Ambient medium
  const Real n_H = pin->GetReal("problem", "rho_0");      // n_H in cm^-3
  const Real pgas_0 = pin->GetReal("problem", "pgas_0");  // P/k_B in K cm^-3
  const Real init_H2 = pin->GetOrAddReal("problem", "init_H2", 0.0);
  const Real init_H_plus = pin->GetOrAddReal("problem", "init_H+", 0.01);
  // Supernova
  const Real E_SN = pin->GetOrAddReal("problem", "E_SN", 1.0);   // in 1e51 erg
  const Real M_ej = pin->GetOrAddReal("problem", "M_ej", 10.0);  // in Msun
  const Real rfb_res = pin->GetOrAddReal("problem", "rfb_res", 3.0);
  const int n_sc = pin->GetOrAddInteger("problem", "N_sc", 3);
  const int fb_op = pin->GetOrAddInteger("problem", "fb_op", 0);
  if (fb_op < 0 || fb_op > 3) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "<problem>/fb_op = " << fb_op
              << " is not a valid option, choose from {0, 1, 2, 3}" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // Perturbations
  const Real amp_den = pin->GetOrAddReal("problem", "amp_den", 0.0);
  const int turb_flag = pin->GetOrAddInteger("problem", "turb_flag", 0);
  if (turb_flag != 0 && turb_flag != 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "<problem>/turb_flag = " << turb_flag
              << " is not supported, choose from {0, 1 (decaying turbulence)}"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const Real v3d = (turb_flag == 1) ? pin->GetReal("problem", "v3d") : 0.0;
  const int nlow = pin->GetOrAddInteger("problem", "nlow", 1);
  const int nhigh =
      pin->GetOrAddInteger("problem", "nhigh", pmy_mesh_->mesh_indcs.nx1 / 2);
  const Real expo = pin->GetOrAddReal("problem", "expo", 2.0);
  const int rseed = pin->GetOrAddInteger("problem", "rseed", 1);

  // ----- The injection region, in grid cells -----
  const Real dx_sc = 1.0 / n_sc;  // subcell spacing
  const Real rmax = rfb_res + 0.5 * dx_sc;  // subcells are centered within rmax
  // The supernova must not reach the edge of the domain, as there are no images
  auto &ms = pmy_mesh_->mesh_size;
  const Real reach = rmax * dx;
  if (x_sn - reach < ms.x1min || x_sn + reach > ms.x1max ||
      y_sn - reach < ms.x2min || y_sn + reach > ms.x2max ||
      z_sn - reach < ms.x3min || z_sn + reach > ms.x3max) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "NCR_radiative_snr: the injection region, radius " << reach
              << " around (" << x_sn << ", " << y_sn << ", " << z_sn
              << "), crosses the edge of the domain" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // The effective number of cells in the region, with the boundary weights, as
  // SubCellScheme::CalculateVolume: the subcells of one octant, times eight
  Real vol_sc = 0.0;
  for (Real xsc = 0.5 * dx_sc; xsc < rmax; xsc += dx_sc) {
    for (Real ysc = 0.5 * dx_sc; std::sqrt(xsc * xsc + ysc * ysc) < rmax;
         ysc += dx_sc) {
      for (Real zsc = 0.5 * dx_sc;; zsc += dx_sc) {
        const Real rsc = std::sqrt(xsc * xsc + ysc * ysc + zsc * zsc);
        if (rsc >= rmax) break;
        vol_sc += BoundaryWeight(rsc, rfb_res, dx_sc);
      }
    }
  }
  vol_sc *= 8.0 * dx_sc * dx_sc * dx_sc;

  // ----- Unit conversions -----
  const Real gamma = (pmbp->pmhd != nullptr) ? pmbp->pmhd->peos->eos_data.gamma
                                             : pmbp->phydro->peos->eos_data.gamma;
  const Real rho_amb = n_H * pmbp->punit->hydrogen_mass_cgs * pmbp->pchemistry->mu_H /
                       pmbp->punit->density_cgs();
  const Real p_amb = pgas_0 * pmbp->punit->k_boltzmann_cgs / pmbp->punit->pressure_cgs();
  const Real e_amb = p_amb / (gamma - 1.0);
  // Mass and energy density added by one full weight subcell
  const Real vol_grid = dx * dx * dx;
  const Real dvol_sc = dx_sc * dx_sc * dx_sc;
  const Real rho_small = M_ej * pmbp->punit->msun() / (vol_sc * vol_grid) * dvol_sc;
  const Real eps_small =
      E_SN * 1.0e51 * pmbp->punit->erg() / (vol_sc * vol_grid) * dvol_sc;

  // ----- Random fields -----
  const Real two_pi_l[3] = {2.0 * M_PI / (ms.x1max - ms.x1min),
                            2.0 * M_PI / (ms.x2max - ms.x2min),
                            2.0 * M_PI / (ms.x3max - ms.x3min)};
  const Real x1min_mesh = ms.x1min, x2min_mesh = ms.x2min, x3min_mesh = ms.x3min;
  // Velocity with volume rms v3d, and density with unit standard deviation; no modes
  // when they are off
  DualArray2D<Real> modes_v("velocity_modes", 0, 9);
  DualArray2D<Real> modes_d("density_modes", 0, 5);
  if (turb_flag == 1) modes_v = RandomModes(nlow, nhigh, expo, rseed, 3, v3d, two_pi_l);
  if (amp_den > 0.0) {
    modes_d = RandomModes(nlow, nhigh, expo, rseed + 1, 1, 1.0, two_pi_l);
  }
  const int nv = modes_v.extent_int(0);
  const int nd = modes_d.extent_int(0);
  auto modes_v_d = modes_v.d_view;
  auto modes_d_d = modes_d.d_view;

  // ----- Assign values -----
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, nx1 = indcs.nx1;
  const int js = indcs.js, je = indcs.je, nx2 = indcs.nx2;
  const int ks = indcs.ks, ke = indcs.ke, nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  const bool is_mhd = (pmbp->pmhd != nullptr);
  auto &w0 = is_mhd ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  const int chem_start = pmbp->pchemistry->get_chemistry_scalars_first_idx();
  const int iH2 = chem_start + chemistry::NCRNetwork::IH2;
  const int iH_plus = chem_start + chemistry::NCRNetwork::IH_plus;
  const Real x0 = x_sn, y0 = y_sn, z0 = z_sn;

  par_for(
      "pgen_NCR_radiative_snr", DevExeSpace(), 0, (pmbp->nmb_thispack - 1), ks, ke,
      js, je, is, ie, KOKKOS_LAMBDA(int m, int k, int j, int i) {
        // The cell's lower corner relative to the supernova, in grid cells
        const Real xl =
            (LeftEdgeX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max) - x0) /
            dx;
        const Real yl =
            (LeftEdgeX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max) - y0) /
            dx;
        const Real zl =
            (LeftEdgeX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max) - z0) /
            dx;

        // (a) ambient gas at rest
        Real d = rho_amb;
        Real mom[3] = {0.0, 0.0, 0.0};
        Real etot = e_amb;

        // (b) the supernova. The subcells are centered at (n + 1/2) dx_sc from the
        // supernova along each axis, for any integer n; those of this cell lie in
        // [xl, xl + 1) along x, and likewise along y and z
        bool injected = false;
        const int nxl = static_cast<int>(Kokkos::ceil(xl / dx_sc - 0.5));
        const int nyl = static_cast<int>(Kokkos::ceil(yl / dx_sc - 0.5));
        const int nzl = static_cast<int>(Kokkos::ceil(zl / dx_sc - 0.5));
        const int nxu = static_cast<int>(Kokkos::ceil((xl + 1.0) / dx_sc - 0.5));
        const int nyu = static_cast<int>(Kokkos::ceil((yl + 1.0) / dx_sc - 0.5));
        const int nzu = static_cast<int>(Kokkos::ceil((zl + 1.0) / dx_sc - 0.5));
        for (int nz = nzl; nz < nzu; ++nz) {
          for (int ny = nyl; ny < nyu; ++ny) {
            for (int nx = nxl; nx < nxu; ++nx) {
              const Real xs = (nx + 0.5) * dx_sc;
              const Real ys = (ny + 0.5) * dx_sc;
              const Real zs = (nz + 0.5) * dx_sc;
              const Real rs = Kokkos::sqrt(xs * xs + ys * ys + zs * zs);
              if (rs >= rmax) continue;
              injected = true;
              const Real wsc = BoundaryWeight(rs, rfb_res, dx_sc);
              // fraction of the subcell's energy given as kinetic energy
              Real fkin = rs / rmax;
              if (fb_op == 1) {
                fkin = 0.0;
              } else if (fb_op == 2) {
                fkin = 1.0;
              }
              // radial momentum density of the subcell's mass with that energy
              const Real mr_small = Kokkos::sqrt(2.0 * fkin * eps_small * rho_small);
              const Real momr = wsc * mr_small / rs;
              d += wsc * rho_small;
              mom[0] += momr * xs;
              mom[1] += momr * ys;
              mom[2] += momr * zs;
              etot += wsc * eps_small;
            }
          }
        }

        // Cell center, for the random fields, whose phases are measured from the
        // domain's lower corner
        const Real x1 = (xl + 0.5) * dx + x0 - x1min_mesh;
        const Real x2 = (yl + 0.5) * dx + y0 - x2min_mesh;
        const Real x3 = (zl + 0.5) * dx + z0 - x3min_mesh;

        // (c) density perturbation, adding mass at fixed momentum and total energy
        if (nd > 0) {
          Real delta = 0.0;
          for (int mode = 0; mode < nd; ++mode) {
            const Real phase = modes_d_d(mode, 0) * x1 + modes_d_d(mode, 1) * x2 +
                               modes_d_d(mode, 2) * x3;
            delta += modes_d_d(mode, 3) * Kokkos::cos(phase) +
                     modes_d_d(mode, 4) * Kokkos::sin(phase);
          }
          d += rho_amb * amp_den * delta;
        }

        // (d) decaying turbulence, adding velocity dv at fixed thermal energy
        if (nv > 0) {
          Real dv[3] = {0.0, 0.0, 0.0};
          for (int mode = 0; mode < nv; ++mode) {
            const Real phase = modes_v_d(mode, 0) * x1 + modes_v_d(mode, 1) * x2 +
                               modes_v_d(mode, 2) * x3;
            const Real cos_phase = Kokkos::cos(phase);
            const Real sin_phase = Kokkos::sin(phase);
            for (int c = 0; c < 3; ++c) {
              dv[c] += modes_v_d(mode, 3 + c) * cos_phase +
                       modes_v_d(mode, 6 + c) * sin_phase;
            }
          }
          for (int c = 0; c < 3; ++c) {
            etot += mom[c] * dv[c] + 0.5 * d * dv[c] * dv[c];
            mom[c] += d * dv[c];
          }
        }

        // (e) primitives
        w0(m, IDN, k, j, i) = d;
        w0(m, IVX, k, j, i) = mom[0] / d;
        w0(m, IVY, k, j, i) = mom[1] / d;
        w0(m, IVZ, k, j, i) = mom[2] / d;
        w0(m, IEN, k, j, i) =
            etot - 0.5 * (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]) / d;
        // the injection region is fully ionized
        w0(m, iH2, k, j, i) = injected ? 0.0 : init_H2;
        w0(m, iH_plus, k, j, i) = injected ? 1.0 : init_H_plus;
      });

  // ----- Magnetic field and conserved variables -----
  if (is_mhd) {
    // uniform B_y with plasma beta beta_0
    const Real beta_0 = pin->GetReal("problem", "beta_0");
    const Real b0_y = std::sqrt(2.0 * p_amb / beta_0);
    auto &b0 = pmbp->pmhd->b0;
    auto &bcc0 = pmbp->pmhd->bcc0;
    par_for(
        "pgen_NCR_radiative_snr_b", DevExeSpace(), 0, (pmbp->nmb_thispack - 1), ks,
        ke, js, je, is, ie, KOKKOS_LAMBDA(int m, int k, int j, int i) {
          b0.x1f(m, k, j, i) = 0.0;
          b0.x2f(m, k, j, i) = b0_y;
          b0.x3f(m, k, j, i) = 0.0;
          if (i == ie) b0.x1f(m, k, j, i + 1) = 0.0;
          if (j == je) b0.x2f(m, k, j + 1, i) = b0_y;
          if (k == ke) b0.x3f(m, k + 1, j, i) = 0.0;
          bcc0(m, IBX, k, j, i) = 0.0;
          bcc0(m, IBY, k, j, i) = b0_y;
          bcc0(m, IBZ, k, j, i) = 0.0;
        });
    pmbp->pmhd->peos->PrimToCons(w0, bcc0, pmbp->pmhd->u0, is, ie, js, je, ks, ke);
  } else {
    pmbp->phydro->peos->PrimToCons(w0, pmbp->phydro->u0, is, ie, js, je, ks, ke);
  }
}
