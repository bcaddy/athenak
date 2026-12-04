#ifndef ODE_SOLVERS_ODE_SOLVERS_HPP_
#define ODE_SOLVERS_ODE_SOLVERS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ode_solvers.hpp
//  \brief This file provides a single entry point for the ODE solvers.
//  It's really just a bunch of includes so that other files don't have to
//  include a significant number of ODE solver files.

#include "athena.hpp"
#include "ode_solvers/forward_euler.hpp"
#if KOKKOS_KERNELS_ENABLED
#include "ode_solvers/kokkos_bdf.hpp"
#endif
#include "ode_solvers/semi_implicit.hpp"

#endif  // ODE_SOLVERS_ODE_SOLVERS_HPP_
