"""
Tests for chemistry using the NCR network: the thermal/chemical equilibrium test of
Section 7.1 in Kim et al. 2023, ApJS 264, 10. Port of Tigris's NCR regression test
tst/regression/scripts/tests/photchem/equil.py, run for every interpolation mode
(<chemistry>/NCR_interp_mode) and metallicity (Z_g = Z_d = Z) that it runs.

- iprob=0, thermal and chemical equilibrium as a function of n_H, is compared with the
  unshielded reference solutions at a relative tolerance of 1e-2 (P/k_B, x_H+, x_H2),
  for n_H < 1e3 cm^-3 as Tigris does. Only those 100 rows of Tigris's 161-row grid
  are run, n_H = 10^-2 to 10^2.95 cm^-3 in 0.05 dex, which also skips the
  Hopf-unstable cell at n_H = 10^5.65 cm^-3 (see docs/Chemistry.md). Tigris's
  iprob=0 checks of x_e (rEL) and of the heating/cooling balance are not ported:
  AthenaK does not output x_e, T, or the rates, and at iprob=0, where T is unknown,
  x_e cannot be recovered from the pressure.
- transient: iprob=0 at Z = 1 and NCR_interp_mode = 1, stopped partway to equilibrium
  and compared with a high-accuracy kokkos_BDF solution, to check the time evolution
  and not only the fixed point. "cold" starts at Tigris's T/mu = 1e3 K and stops at
  t = 1; "hot" starts at T/mu = 1e6 K, so the gas first cools through the CIE (hot
  electron) branch, and stops at t = 0.5. Both take hydro-like steps of 1e-2, and the
  median relative error over the cells is compared, see transient_median_rtol.
- iprob=1, chemical equilibrium as a function of T at n_H = 1 cm^-3, is compared with
  the Tigris exact-mode (NCR_interp_mode = 0) solution at Tigris's per-mode
  tolerances (x_HI, x_H2, x_e). x_e is not an AthenaK output, so it is recovered from
  the pressure: P = n_H k_B T (1.1 + x_e - x_H2) with the target T.

The reference data, test_suite/chemistry/data/ncr_equilibrium.npz, is in physical units:
  - iprob=0: Tigris tst/regression/data/ref_photchem_solutions/
    noshld_zg{log10 Z}_zd{log10 Z}_chi0.0_xi0.00.txt, the first 100 rows,
    keys iprob0_zg{log10 Z:.1f}_{nH, pok, xH2, xHII, xe} (xe is stored but not
    compared)
  - iprob=1: a converged rerun of Tigris's NCR implementation (commit
    118ffe56acd7712ace476e1e687a234a96fd5577) photchem_equil, built with
    `configure.py -ncr --prob=photchem_equil` and run with equil.py's arguments and
    interp_mode=0. Tigris's stored photchem_equil_iprob1_*.tab references are not
    converged: SolveToEquilibrium stops once the elapsed time reaches the dt = 1e5 the
    problem generator passes, while the lagged-x_e iteration is still moving, leaving
    x_e off by up to 5-8e-4 at Z >= 1, 4e-3 at Z = 0.1, and 1e-2 at Z = 0.01 (x_H+
    likewise; x_HI and x_H2 by up to 1.3e-4). The rerun drops that elapsed-time
    stop and iterates until the per-iteration relative changes of x_H+, x_e, and x_HI
    (relative to max(x_HI, 1e-2), as x_HI = 1 - x_H+ - 2 x_H2 carries ~1e-16 absolute
    round-off) are below 1e-13, with niter_max = 1e6; the physics is unchanged. At
    Z = 0.01 and T < 8e3 K the iteration ends in a period-2 round-off cycle with
    changes of ~1e-12, stable to 4e6 iterations. The output,
    photchem_equil_exact_iprob1_zg{log10 Z}_zd{log10 Z}.block0.out1.00000.tab, is
    converted with n_H = rho * density_to_nh and P/k_B = press * pressure_cgs / k_B in
    Tigris's ism units (m_H = 1.6738234e-24, k_B = 1.38065e-16, mu_H = 1.4) and the
    target temperatures T = 10^(1 + 7 k / 160), keys
    iprob1_zg{log10 Z:.1f}_{T_target, nH, pok, xHI, xH2, xe}
  - transient: this AthenaK's kokkos_BDF, run_ncr_transient's arguments with
    chemistry/kokkos_BDF_rtol=1e-9 and kokkos_BDF_atol=1e-12, converted as load_output
    does, keys transient_{cold, hot}_{nH, pok, xH2, xHII}. It is within 1.4e-5 of the
    same run at rtol = 1e-8

The radiative supernova remnant test, pgen NCR_radiative_snr with
inputs/NCR_radiative_snr_test.athinput: a 10 M_sun, 1e51 erg supernova is injected at
t = 0 into gas at n_H = 1 cm^-3 and P/k_B = 3000 K cm^-3 on a 16^3 grid of 4 pc cells,
and evolved with each ODE solver through shell formation to t = 0.05 (49 kyr), in 21
cycles.
- t = 0, exact checks that need no reference data:
  - the injection: the mass and energy added to the ambient gas are M_ej and E_SN.
  - the random fields, in a separate zero-cycle run with no supernova
    (E_SN = M_ej = 0), amp_den = 0.1, and decaying turbulence with v3d = 5 km/s.
    nhigh = 4 keeps every mode below the grid's Nyquist wavenumber, so the modes are
    exactly orthogonal on the grid: the mean of n_H is rho_0, its standard deviation
    is amp_den rho_0, the volume rms of |v| is v3d, and the internal energy is the
    ambient value everywhere.
- t = 0.05: every cell of every field of every MeshBlock, and every entry (column at
  each output time) of the SNR history (*.user.hst), are compared with the fiducial
  data test_suite/chemistry/data/ncr_radiative_snr_kokkos_BDF_high_accuracy.npz. Keys:
  time, cycle, mb_logical, one (MeshBlock, k, j, i) array per output variable, and
  user_hst, the history's rows.

The radiative supernova remnant history test: the same input at 1 pc resolution, a
64^3 grid in eight 32^3 MeshBlocks, set on the command line, to t = 0.05 in ~180
cycles. Every entry of the hydro and SNR histories (*.hydro.hst, *.user.hst) is
compared with the fiducial data test_suite/chemistry/data/
ncr_radiative_snr_64_history_kokkos_BDF_high_accuracy.npz, keys hydro_hst and
user_hst. It is too slow for CPUs, so it runs only on GPU.

Both solvers, at their default settings, are compared with the same fiducial data. It
is this AthenaK's kokkos_BDF at kokkos_BDF_rtol = 1e-8 and kokkos_BDF_atol = 1e-12, set
in a copy of the input file, run on an H100 GPU; rtol = 1e-6 is within 3e-5 of it. Each
entry may differ from the fiducial by snr_tol times the largest absolute value of its
field or history column (the net momenta, which are round-off around zero as the
problem is symmetric, by the momentum scale sqrt(2 M E_kin)). The history's dt column
is not compared, as each solver takes its own steps.
"""

# Modules
import pytest
import test_suite.testutils as testutils
import athena_read
import bin_convert
import pathlib
import numpy as np

# The units in inputs/NCR_equilibrium_test.athinput and AthenaK's constants, used to
# convert the output to physical units
length_cgs = 3.08567758e18
mass_cgs = 6.882615081124725e31
time_cgs = 3.08567758e13
density_cgs = mass_cgs / length_cgs**3
pressure_cgs = mass_cgs / length_cgs / time_cgs**2
k_boltzmann_cgs = 1.3806488e-16  # units::Units::k_boltzmann_cgs
hydrogen_mass_cgs = 1.6733e-24  # units::Units::hydrogen_mass_cgs
mu_H = 1.4  # <chemistry>/mu_H default
gamma = 1.666666666666667
x_He = 0.1  # NCRNetwork::xHe
temp_hot1 = 3.5e4  # <chemistry>/NCR_temp_hot1
energy_cgs = pressure_cgs * length_cgs**3
msun_cgs = 1.98841586e33  # units::Units::msun_cgs

ode_solvers = ["kokkos_BDF", "semi_implicit"]

# The metallicities and interpolation modes Tigris tests
metallicities = [0.01, 0.1, 1.0, 10.0**0.5]
interp_modes = [0, 1, 2, 3]  # exact, log-log, NQT2, NQT1

# iprob=0 relative tolerance, as Tigris
iprob0_rtol = 1e-2
# iprob=1 relative tolerances per interp_mode, as Tigris (equil.py tol_exact,
# tol_loglog, tol_nqt2, tol_nqt1), against the exact-mode reference
iprob1_rtol = {
    0: {"xHI": 2e-4, "xH2": 2e-4, "xe": 3e-4},
    1: {"xHI": 3e-4, "xH2": 3e-4, "xe": 3e-4},
    2: {"xHI": 5e-3, "xH2": 5e-3, "xe": 5e-3},
    3: {"xHI": 2e-2, "xH2": 2e-2, "xe": 2e-2},
}
# Command line overrides of each solver's steps for the equilibrium tests. kokkos_BDF
# converges in the input's single step of 1e5. semi_implicit stops limiting its
# substep once a species is within semi_implicit_dt_sub_frac of the equilibrium at its
# current rate coefficients, and then spends the rest of the step in one backward
# Euler step with those coefficients. A single step therefore ends within about
# dt_sub_frac / 2 of the equilibrium, 5e-2 in x_e at the default 0.1. Each further
# step starts from that state, so 1000 steps of 1e2 converge to the exact fixed point
# (x_e within 1e-10 of the exact-mode reference at iprob=1)
equilibrium_steps = {
    "kokkos_BDF": [],
    "semi_implicit": ["time/dt_max=1e2"],
}
# The transient tests: the starting T/mu in K, the stop time, and the step size, as
# command line overrides
transient_cases = {
    "cold": ["problem/Tgas_mu_init=1e3", "time/tlim=1.0"],
    "hot": ["problem/Tgas_mu_init=1e6", "time/tlim=0.5"],
}
transient_dt = "time/dt_max=1e-2"
# Largest median over the cells of |test / ref - 1| against the high-accuracy reference,
# per field. The median, not the maximum: from the hot start, semi_implicit over-cools
# by up to ~70% in the ~15 cells around n_H = 0.05 cm^-3 where H ionizes within one
# substep while the energy step still sees the neutral gas's HI cooling, as Tigris's
# subcycling solver does, and there its error depends on which substep limit happens to
# be active, so it differs between CPU and GPU. A broken update shifts every cell. x_H2 is
# only compared where the reference is above 1e-8; in hot gas it decays to round-off.
# The tolerances are 2-3 times the largest median measured on CPU and GPU
transient_median_rtol = {
    "kokkos_BDF": {"pok": 3e-4, "xH+": 1e-4, "xH2": 1e-5},
    "semi_implicit": {"pok": 1.5e-2, "xH+": 1e-3, "xH2": 5e-5},
}
transient_xH2_min = 1e-8
# The grid of each iprob, as command line overrides of the mesh of
# inputs/NCR_equilibrium_test.athinput. iprob=0 runs the input's n_H grid, only the
# compared rows, n_H < 1e3 cm^-3: the first 100 rows of Tigris's grid, n_H = 10^-2
# to 10^2.95 in 0.05 dex. iprob=1 runs Tigris's full 161-row T grid. mpi_nx1 is the
# MeshBlock size of the MPI tests, which divides nx1 into at least as many MeshBlocks
# (20 and 23) as MPI ranks
grids = {
    0: {
        "nx1": 100,
        "mpi_nx1": 5,
        "args": [],
    },
    1: {"nx1": 161, "mpi_nx1": 7, "args": ["chemistry/NCR_chem_only=true"]},
}
# The n_H grid must match the reference, as Tigris checks
nH_rtol = 1e-8
# Above temp_hot1 the reference x_H2 is a 2^-58 round-off artifact and AthenaK's H2
# decays rather than being zeroed, so there x_H2 is only checked to be negligible
xH2_hot_max = 5e-14


def assert_rel_close(name, test, ref, rtol):
    """Assert that every element of test is within rtol of ref, relatively."""
    assert test.shape == ref.shape, (
        f"{name}: shape {test.shape} does not match the reference {ref.shape}."
    )
    rel = np.abs(test / ref - 1.0)
    idx = np.argmax(rel)
    assert rel[idx] <= rtol, (
        f"{name}: maximum relative difference {rel[idx]:.3e} > {rtol:g} at row {idx}, "
        f"test = {test[idx]:.10e}, reference = {ref[idx]:.10e}."
    )


def load_output():
    """Load the final tab output, sorted by x1v, and convert it to physical units.
    Returns a dict of n_H, P/k_B, x_H2, and x_H+."""
    data_path = sorted(pathlib.Path("./tab").glob("NCR_equilibrium.hydro_w.*.tab"))[-1]
    data = athena_read.tab(data_path)
    order = np.argsort(data["x1v"])

    # The species columns are s_NN_chem_<name>
    def species(name):
        keys = [key for key in data if key.endswith(f"_chem_{name}")]
        assert len(keys) == 1, f"Found {len(keys)} columns for {name} in {data_path}."
        return data[keys[0]][order]

    return {
        "nH": data["dens"][order] * density_cgs / (mu_H * hydrogen_mass_cgs),
        "pok": (gamma - 1.0) * data["eint"][order] * pressure_cgs / k_boltzmann_cgs,
        "xH2": species("H2"),
        "xH+": species("H+"),
    }


def run_ncr_equilibrium(iprob, interp_mode, z, ode_solver, mpi=False):
    """Run inputs/NCR_equilibrium_test.athinput with the given iprob, NCR_interp_mode,
    metallicity Z = Z_g = Z_d, and ODE solver, and compare it with the Tigris reference
    solution. Both solvers' fixed points are the exact equilibrium, so they share the
    tolerances; see equilibrium_steps. This function is called by the CPU, MPI-CPU, and
    GPU tests."""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    RUN = testutils.mpi_run if mpi else testutils.run

    try:
        grid = grids[iprob]
        mb_nx1 = grid["mpi_nx1"] if mpi else grid["nx1"]
        cli_args = [
            f"mesh/nx1={grid['nx1']}",
            f"meshblock/nx1={mb_nx1}",
            *grid["args"],
            f"problem/iprob={iprob}",
            f"chemistry/ode_solver={ode_solver}",
            *equilibrium_steps[ode_solver],
            f"chemistry/NCR_interp_mode={interp_mode}",
            # Formatted as Tigris's equil.py did when making the reference
            f"chemistry/NCR_Z_g={z:f}",
            f"chemistry/NCR_Z_d={z:f}",
        ]

        input_file = "inputs/NCR_equilibrium_test.athinput"
        results = RUN(input_file, cli_args)
        assert results, (
            f"NCR equilibrium run failed for iprob={iprob}, "
            f"interp_mode={interp_mode}, Z={z:g}, ode_solver={ode_solver}."
        )

        test = load_output()
        ref = np.load("../../test_suite/chemistry/data/ncr_equilibrium.npz")
        key = f"iprob{iprob}_zg{np.log10(z):.1f}"
        label = f"iprob={iprob}, interp_mode={interp_mode}, Z={z:g}, {ode_solver}"

        assert_rel_close(f"{label} nH", test["nH"], ref[f"{key}_nH"], nH_rtol)
        if iprob == 0:
            assert_rel_close(
                f"{label} P/k", test["pok"], ref[f"{key}_pok"], iprob0_rtol
            )
            assert_rel_close(
                f"{label} xHII", test["xH+"], ref[f"{key}_xHII"], iprob0_rtol
            )
            assert_rel_close(
                f"{label} xH2", test["xH2"], ref[f"{key}_xH2"], iprob0_rtol
            )
        else:
            rtol = iprob1_rtol[interp_mode]
            T = ref[f"{key}_T_target"]
            xHI = 1.0 - test["xH+"] - 2.0 * test["xH2"]
            xe = test["pok"] / (test["nH"] * T) - (1.0 + x_He) + test["xH2"]

            assert_rel_close(f"{label} xHI", xHI, ref[f"{key}_xHI"], rtol["xHI"])
            assert_rel_close(f"{label} xe", xe, ref[f"{key}_xe"], rtol["xe"])

            cold = T < temp_hot1
            assert_rel_close(
                f"{label} xH2 (T < temp_hot1)",
                test["xH2"][cold],
                ref[f"{key}_xH2"][cold],
                rtol["xH2"],
            )
            xH2_hot = np.abs(test["xH2"][~cold]).max()
            assert xH2_hot < xH2_hot_max, (
                f"{label} xH2 (T >= temp_hot1): maximum |xH2| {xH2_hot:.3e} >= "
                f"{xH2_hot_max:g}."
            )
    finally:
        testutils.cleanup()


def run_ncr_transient(start, ode_solver, mpi=False):
    """Run iprob=0 of inputs/NCR_equilibrium_test.athinput from the transient case
    start with ode_solver, stop it before equilibrium, and compare it with the
    high-accuracy kokkos_BDF reference. This function is called by the CPU, MPI-CPU,
    and GPU tests."""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    RUN = testutils.mpi_run if mpi else testutils.run

    try:
        grid = grids[0]
        mb_nx1 = grid["mpi_nx1"] if mpi else grid["nx1"]
        cli_args = [
            f"mesh/nx1={grid['nx1']}",
            f"meshblock/nx1={mb_nx1}",
            "problem/iprob=0",
            f"chemistry/ode_solver={ode_solver}",
            transient_dt,
            *transient_cases[start],
        ]
        results = RUN("inputs/NCR_equilibrium_test.athinput", cli_args)
        assert results, f"NCR transient run failed for {start}, {ode_solver}."

        test = load_output()
        ref = np.load("../../test_suite/chemistry/data/ncr_equilibrium.npz")
        key = f"transient_{start}"
        label = f"transient {start}, {ode_solver}"

        assert_rel_close(f"{label} nH", test["nH"], ref[f"{key}_nH"], nH_rtol)
        rtol = transient_median_rtol[ode_solver]
        # The reference keys, as for iprob=0
        for field, ref_name in [("pok", "pok"), ("xH+", "xHII"), ("xH2", "xH2")]:
            ref_field = ref[f"{key}_{ref_name}"]
            mask = ref_field > transient_xH2_min if field == "xH2" else slice(None)
            rel = np.median(np.abs(test[field][mask] / ref_field[mask] - 1.0))
            assert rel <= rtol[field], (
                f"{label} {field}: median relative difference {rel:.3e} > "
                f"{rtol[field]:g}."
            )
    finally:
        testutils.cleanup()


# ---------------------------------------------------------------------------------------
# The radiative supernova remnant
snr_input_file = "inputs/NCR_radiative_snr_test.athinput"
snr_basename = "NCR_radiative_snr"

# The input file's <problem> values
snr_n_H, snr_pok = 1.0, 3000.0
snr_M_ej, snr_E_SN = 10.0, 1.0  # Msun, 1e51 erg
snr_amp_den, snr_v3d = 0.1, 5.0  # for the random fields run
snr_rho_amb = snr_n_H * mu_H * hydrogen_mass_cgs / density_cgs
snr_e_amb = snr_pok * k_boltzmann_cgs / ((gamma - 1.0) * pressure_cgs)

# The binary dumps are single precision, so the exact checks hold to ~1e-7.
snr_exact_rtol = 1e-5

# Largest |test - fiducial| / max|fiducial| of any field or history column, per grid and
# solver: about twice the error measured at each solver's default settings (16^3:
# kokkos_BDF 3.7e-3, semi_implicit 0.20; 64^3: 4.1e-3 and 0.041). The semi-implicit
# solver has no error control; its ~1% errors in the temperature are amplified in the
# shell quantities, as cells cross the 2e4 K cut between hot and shell gas.
snr_tol = {
    16: {"kokkos_BDF": 1e-2, "semi_implicit": 0.4},
    64: {"kokkos_BDF": 1e-2, "semi_implicit": 0.1},
}
snr_data_dir = "../../test_suite/chemistry/data"


def snr_clean_history():
    """Remove the SNR history files: AthenaK appends to existing ones."""
    for suffix in ("hydro", "user"):
        pathlib.Path(f"{snr_basename}.{suffix}.hst").unlink(missing_ok=True)


def load_binary_fields(filename):
    """Read a binary dump: the header and one (MeshBlock, k, j, i) array per field."""
    data = bin_convert.read_binary(filename)
    fields = {key: np.stack(data["mb_data"][key]).astype(np.float64)
              for key in data["var_names"]}
    return data, fields


def cell_volume(data):
    """Volume of a cell of the uniform mesh, in code units."""
    return ((data["x1max"] - data["x1min"]) / data["Nx1"]
            * (data["x2max"] - data["x2min"]) / data["Nx2"]
            * (data["x3max"] - data["x3min"]) / data["Nx3"])


def assert_scalar_rel_close(name, test, ref, rtol):
    """assert_rel_close for a single value."""
    assert_rel_close(name, np.atleast_1d(test), np.atleast_1d(ref), rtol)


def check_snr_injection(filename):
    """The t = 0 state is the ambient gas plus exactly M_ej and E_SN."""
    data, f = load_binary_fields(filename)
    dvol = cell_volume(data)
    kinetic = 0.5 * f["dens"] * (f["velx"] ** 2 + f["vely"] ** 2 + f["velz"] ** 2)
    added_mass = (f["dens"] - snr_rho_amb).sum() * dvol
    added_energy = (f["eint"] + kinetic - snr_e_amb).sum() * dvol
    assert_scalar_rel_close("The injected mass", added_mass,
                            snr_M_ej * msun_cgs / mass_cgs, snr_exact_rtol)
    assert_scalar_rel_close("The injected energy", added_energy,
                            snr_E_SN * 1e51 / energy_cgs, snr_exact_rtol)
    # The first cell of the first MeshBlock is a corner of the box, far from the SN
    assert_scalar_rel_close("The ambient density", f["dens"][0, 0, 0, 0], snr_rho_amb,
                            snr_exact_rtol)
    assert_scalar_rel_close("The ambient internal energy", f["eint"][0, 0, 0, 0],
                            snr_e_amb, snr_exact_rtol)


def check_snr_random_fields(filename):
    """The random fields' exact statistics, with no supernova."""
    _, f = load_binary_fields(filename)
    rho = f["dens"]
    v_rms = np.sqrt(np.mean(f["velx"] ** 2 + f["vely"] ** 2 + f["velz"] ** 2))
    assert_scalar_rel_close("The mean density", rho.mean(), snr_rho_amb, snr_exact_rtol)
    assert_scalar_rel_close("The density standard deviation", rho.std(),
                            snr_amp_den * snr_rho_amb, snr_exact_rtol)
    assert_scalar_rel_close("The rms velocity", v_rms, snr_v3d, snr_exact_rtol)
    assert np.allclose(f["eint"], snr_e_amb, rtol=snr_exact_rtol, atol=0.0), (
        "The random fields changed the internal energy."
    )


def read_history(path):
    """The column names and the rows of the history file at path."""
    with open(path) as f:
        f.readline()
        names = [s.split("=", 1)[1] for s in f.readline().lstrip("#").split()]
    return names, np.loadtxt(path, ndmin=2)


def assert_snr_close(name, test, ref, tol, scale=None):
    """Every entry of test is within tol * scale of ref; scale defaults to max|ref|."""
    assert test.shape == ref.shape, f"{name} has the wrong shape."
    scale = np.max(np.abs(ref)) if scale is None else scale
    err = np.max(np.abs(test - ref)) / scale
    assert err <= tol, (
        f"{name} differs from the fiducial data by {err:.3e} of its largest value, "
        f"more than {tol:g}."
    )


def assert_history_close(name, path, ref_hst, tol):
    """Every entry of the history file at path, except dt, is within tol of ref_hst,
    relative to its column's largest value. The net momenta (*-mom), round-off around
    zero for this symmetric problem, are relative to sqrt(2 M E_kin) instead."""
    names, hst = read_history(path)
    assert hst.shape == ref_hst.shape, f"{name} has the wrong number of rows or columns."
    p_scale = None
    if "mass" in names:
        kinetic = sum(ref_hst[:, names.index(f"{d}-KE")] for d in "123")
        p_scale = np.sqrt(2.0 * np.max(ref_hst[:, names.index("mass")])
                          * np.max(kinetic))
    for col, col_name in enumerate(names):
        if col_name == "dt":
            continue
        scale = p_scale if col_name.endswith("-mom") else None
        assert_snr_close(f"Column {col + 1} ({col_name}) of {name}", hst[:, col],
                         ref_hst[:, col], tol, scale)


def check_snr_regression(filename, reference, tol):
    """Every field of every MeshBlock and the SNR history match the fiducial data."""
    data, f = load_binary_fields(filename)
    assert data["time"] == reference["time"], (
        f"Final time was not correct. Expected {reference['time']}, got {data['time']}"
    )
    assert np.array_equal(data["mb_logical"], reference["mb_logical"]), (
        "The mesh does not match: the MeshBlocks differ."
    )
    for key, test_arr in f.items():
        assert_snr_close(f"The {key} dataset", test_arr, reference[key], tol)
    assert_history_close("the SNR history", f"{snr_basename}.user.hst",
                         reference["user_hst"], tol)


def run_ncr_radiative_snr(ode_solver, mpi=False):
    """Run the radiative SNR test with ode_solver. With MPI it uses 8 ranks, one per
    MeshBlock."""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    RUN = testutils.mpi_run if mpi else testutils.run
    run_kwargs = {"threads": 8} if mpi else {}
    try:
        snr_clean_history()
        solver_flag = f"chemistry/ode_solver={ode_solver}"
        assert RUN(snr_input_file, [solver_flag], **run_kwargs), (
            "NCR radiative SNR test run failed."
        )
        check_snr_injection(f"bin/{snr_basename}.hydro_w.00000.bin")
        fiducial = f"{snr_data_dir}/ncr_radiative_snr_kokkos_BDF_high_accuracy.npz"
        with np.load(fiducial) as reference:
            check_snr_regression(f"bin/{snr_basename}.hydro_w.00001.bin",
                                 dict(reference), snr_tol[16][ode_solver])

        snr_clean_history()
        assert RUN(
            snr_input_file,
            [solver_flag, "time/nlim=0", "problem/E_SN=0", "problem/M_ej=0",
             f"problem/amp_den={snr_amp_den}", "problem/turb_flag=1",
             f"problem/v3d={snr_v3d}", "problem/nhigh=4"],
            **run_kwargs,
        ), "NCR radiative SNR random fields run failed."
        check_snr_random_fields(f"bin/{snr_basename}.hydro_w.00000.bin")
    finally:
        snr_clean_history()
        testutils.cleanup()


# The history test's grid: 1 pc cells, eight 32^3 MeshBlocks
snr_64_args = ["mesh/nx1=64", "mesh/nx2=64", "mesh/nx3=64",
               "meshblock/nx1=32", "meshblock/nx2=32", "meshblock/nx3=32"]


def run_ncr_radiative_snr_history(ode_solver):
    """Run the radiative SNR on a 64^3 grid with ode_solver and compare its histories
    with the fiducial data. GPU only."""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    try:
        snr_clean_history()
        assert testutils.run(snr_input_file,
                             [f"chemistry/ode_solver={ode_solver}"] + snr_64_args), (
            "NCR radiative SNR 64^3 run failed."
        )
        fiducial = (f"{snr_data_dir}/"
                    "ncr_radiative_snr_64_history_kokkos_BDF_high_accuracy.npz")
        tol = snr_tol[64][ode_solver]
        with np.load(fiducial) as reference:
            for kind in ("hydro", "user"):
                assert_history_close(f"the {kind} history",
                                     f"{snr_basename}.{kind}.hst",
                                     reference[f"{kind}_hst"], tol)
    finally:
        snr_clean_history()
        testutils.cleanup()


@pytest.mark.parametrize("ode_solver", ode_solvers)
@pytest.mark.parametrize("start", transient_cases.keys())
def test_ncr_transient_gpu(start, ode_solver):
    """GPU Test of the NCR time evolution against a high-accuracy solution."""
    run_ncr_transient(start, ode_solver)


@pytest.mark.parametrize("z", metallicities, ids=lambda z: f"Z{z:.3g}")
@pytest.mark.parametrize("interp_mode", interp_modes)
@pytest.mark.parametrize("iprob", [0, 1])
@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_ncr_equilibrium_gpu(ode_solver, iprob, interp_mode, z):
    """GPU Test for the NCR equilibrium test problem."""
    run_ncr_equilibrium(iprob, interp_mode, z, ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_ncr_radiative_snr_gpu(ode_solver):
    """GPU Test for the NCR radiative supernova remnant."""
    run_ncr_radiative_snr(ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_ncr_radiative_snr_history_gpu(ode_solver):
    """GPU Test of the NCR radiative supernova remnant's history on a 64^3 grid."""
    run_ncr_radiative_snr_history(ode_solver)
