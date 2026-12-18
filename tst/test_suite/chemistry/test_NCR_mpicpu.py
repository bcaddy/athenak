"""
Tests for chemistry using the NCR network on several MeshBlocks and MPI ranks: the
thermal/chemical equilibrium test, a smoke subset (log-log interpolation, Z = 1) of
the GPU tests, and the radiative supernova remnant, see test_NCR_gpu.py.
"""

# Modules
import pytest
import test_suite.chemistry.test_NCR_gpu as ncr_tests


@pytest.mark.parametrize("iprob", [0, 1])
@pytest.mark.parametrize("ode_solver", ncr_tests.ode_solvers)
def test_ncr_equilibrium_mpicpu(ode_solver, iprob):
    """MPI-CPU Test for the NCR equilibrium test problem."""
    ncr_tests.run_ncr_equilibrium(
        iprob, interp_mode=1, z=1.0, ode_solver=ode_solver, mpi=True
    )


@pytest.mark.parametrize("ode_solver", ncr_tests.ode_solvers)
@pytest.mark.parametrize("start", ncr_tests.transient_cases.keys())
def test_ncr_transient_mpicpu(start, ode_solver):
    """MPI-CPU Test of the NCR time evolution against a high-accuracy solution."""
    ncr_tests.run_ncr_transient(start, ode_solver, mpi=True)


@pytest.mark.parametrize("ode_solver", ncr_tests.ode_solvers)
def test_ncr_radiative_snr_mpicpu(ode_solver):
    """MPI-CPU Test for the NCR radiative supernova remnant, see test_NCR_gpu.py."""
    ncr_tests.run_ncr_radiative_snr(ode_solver, mpi=True)
