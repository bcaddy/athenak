"""
Test for chemistry using the GOW17 network with uniform initial conditions. Runs tests for
different ODE solvers
"""

# Modules
import pytest
import test_suite.testutils as testutils
import athena_read
import bin_convert
import pathlib
import numpy as np

ode_solvers = ["kokkos_BDF", "semi_implicit"]

# Relative tolerances of the comparisons. The semi-implicit solver has no error
# control; its error at the default semi_implicit_dt_sub_frac = 0.1 is about 1%.
big_step_rtol = {"kokkos_BDF": 1e-5, "semi_implicit": 2e-2}
cfl_dependence_rtol = {"kokkos_BDF": 5e-3, "semi_implicit": 2e-2}

# The regression tests below (PDR, decaying turbulence, time series) run each solver at
# its default settings and compare the result with reference data in
# test_suite/chemistry/data. pdr_static and the time series compare both solvers
# pointwise with the kokkos_BDF data in <stem>.npz.
#
# In the moving PDRs and decaying turbulence the solvers' results differ by large factors
# in a few cells, at the photodissociation fronts and where a velocity crosses zero, so
# these tests (the keys of high_accuracy_l2_rtol) compare each solver pointwise with its
# own data in <stem>_<ode_solver>.npz, which catches any change in its results, and in
# the L2 norm of each field with <stem>_kokkos_BDF_high_accuracy.npz, which checks that
# the results are accurate.
# The latter is from kokkos_BDF at kokkos_BDF_rtol = 1e-5 (and kokkos_BDF_atol = 1e-12,
# or 1e-15 for decaying turbulence), set in a copy of the input file, within ~0.3% of a
# converged solution. The L2 tolerances are about twice the error measured on CPU, MPI
# and GPU.
data_dir = "../../test_suite/chemistry/data"

# rtol of the time series comparison. semi_implicit's final output is within 2.5e-3 of
# kokkos_BDF's.
time_series_rtol = {"kokkos_BDF": 1e-5, "semi_implicit": 5e-3}

# Largest ||test - ref||_2 / ||ref||_2 of each field against the high-accuracy data
high_accuracy_l2_rtol = {
    "pdr_moving": {"kokkos_BDF": 0.12, "semi_implicit": 0.09},
    "pdr_moving_amr": {"kokkos_BDF": 0.14, "semi_implicit": 0.07},
    "pdr_moving_adiabatic": {"kokkos_BDF": 0.011, "semi_implicit": 0.08},
    "pdr_moving_amr_adiabatic": {"kokkos_BDF": 0.011, "semi_implicit": 0.09},
    "gow17_decaying_turbulence": {"kokkos_BDF": 0.023, "semi_implicit": 0.21},
}


def reference_path(stem, ode_solver):
    """Path of ode_solver's own reference data for the regression test <stem>."""
    return f"{data_dir}/{stem}_{ode_solver}.npz"


def high_accuracy_path(stem):
    """Path of the high-accuracy kokkos_BDF reference data for the test <stem>."""
    return f"{data_dir}/{stem}_kokkos_BDF_high_accuracy.npz"


def load_npz(path):
    """Read every array of the .npz file at path into a dict and close the file."""
    with np.load(path) as data:
        return dict(data)


def assert_final_time(test_time, reference):
    """Assert that test_time is the final time of the reference data."""
    assert test_time == reference["time"], (
        f"Final time was not correct. Expected {reference['time']}, got {test_time}"
    )


def assert_close(key, test, ref, rtol, atol):
    """Assert that test matches ref pointwise, as np.allclose."""
    assert test.shape == ref.shape, f"The {key} dataset has the wrong size."
    assert np.allclose(test, ref, rtol=rtol, atol=atol), (
        f"The {key} dataset contains incorrect value(s)."
    )


def assert_close_l2(key, test, ref, l2_rtol):
    """Assert that ||test - ref||_2 <= l2_rtol ||ref||_2."""
    assert test.shape == ref.shape, f"The {key} dataset has the wrong size."
    assert np.linalg.norm(test - ref) <= l2_rtol * np.linalg.norm(ref), (
        f"The {key} dataset differs from the high-accuracy data by more than {l2_rtol}"
        " in the L2 norm."
    )


# Final state at t=1e4 from AthenaK with the kokkos_BDF solver. Equilibrium is reached
# somewhere around t=1e2 or 1e3 but we're running the test longer to let any potential
# small errors compound into something easier to detect.
fiducial_data = {
    "time": 1e4,
    "cycle": 28,
    "dens": 109.20999908447266,
    "velx": 0.00000e00,
    "vely": 0.00000e00,
    "velz": 0.00000e00,
    "eint": 28.29541428953726,
    "s_00_chem_He+": 4.475383711262135e-07,
    "s_01_chem_OHx": 1.4357907269894265e-05,
    "s_02_chem_CHx": 6.077103531318066e-09,
    "s_03_chem_CO": 0.00013348201394480758,
    "s_04_chem_C+": 3.496788556628474e-07,
    "s_05_chem_HCO+": 6.04949597120352e-08,
    "s_06_chem_H2": 0.4499267321605884,
    "s_07_chem_H+": 2.9411085058445926e-06,
    "s_08_chem_H3+": 1.2558003104009102e-06,
    "s_09_chem_H2+": 1.9692255218135295e-09,
    "s_10_chem_O+": 8.680495137179886e-11,
    "s_11_chem_Si+": 6.625920155634519e-07,
}


def run_gow17_uniform_big_step(ode_solver, mpi=False):
    """Run the GOW17 uniform state test and compare to the known good results from
    AthenaK. Parameterized over the different ODE solvers that work for this network. This
    function is called by both the CPU and GPU tests."""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    if mpi:
        RUN = testutils.mpi_run
        fiducial_size = 12
        fiducial_data["cycle"] = 80
    else:
        RUN = testutils.run
        fiducial_size = 4

    try:
        cli_args = [
            f"chemistry/ode_solver={ode_solver}",
            f"mesh/nx1={fiducial_size}",
            f"mesh/nx2={fiducial_size}",
            f"mesh/nx3={fiducial_size}",
        ]
        input_file = "inputs/GOW17_uniform_test.athinput"
        results = RUN(input_file, cli_args)
        assert results, f"GOW17 uniform test run failed for {ode_solver} solver."

        data_path = pathlib.Path("./tab/GOW17_uniform.hydro_w.00010.tab")

        assert data_path.exists(), f"Output file not found at {data_path}"

        # Load the data
        test_data = athena_read.tab(data_path)

        for key in test_data:
            if key in ["i", "x1v"]:
                pass
            elif key == "time":
                assert test_data[key] == fiducial_data[key], (
                    f"Final time was not correct. Expected {fiducial_data[key]}, got "
                    "{test_data[key]}"
                )
            elif key == "cycle":
                assert test_data[key] == fiducial_data[key], (
                    "The number of time steps is not correct. Expected "
                    f"{fiducial_data[key]} but found {test_data[key]}."
                )
            else:
                test_arr = test_data[key]
                fiducial_arr = fiducial_data[key]
                assert test_arr.size == fiducial_size, (
                    f"The {key} dataset has the wrong size."
                )
                assert np.allclose(
                    test_arr, fiducial_arr, atol=0, rtol=big_step_rtol[ode_solver]
                ), f"The {key} dataset contains incorrect value(s)."
    finally:
        testutils.cleanup()


def run_gow17_uniform_time_series(ode_solver):
    """Run the GOW17 uniform state test and compare the time series with the kokkos_BDF
    reference data: output by output for kokkos_BDF, and only the final output, at
    tlim, for other solvers. Those take different time steps, so they write their
    outputs at different times."""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    try:
        # Run AthenaK
        input_file = "inputs/GOW17_uniform_time_series.athinput"
        results = testutils.run(input_file, [f"chemistry/ode_solver={ode_solver}"])
        assert results, (
            f"GOW17 uniform time series test run failed for {ode_solver} solver."
        )

        # Get a list of all the files; other solvers compare only the final output
        data_path = pathlib.Path("./tab/")
        files = sorted(data_path.glob("GOW17_uniform.hydro_w.*.tab"))
        outputs = slice(None) if ode_solver == "kokkos_BDF" else slice(-1, None)
        files = files[outputs]

        # Collect all the data into a single array for easy comparison
        dataset_names = (
            "dens",
            "velx",
            "vely",
            "velz",
            "eint",
            "s_00_chem_He+",
            "s_01_chem_OHx",
            "s_02_chem_CHx",
            "s_03_chem_CO",
            "s_04_chem_C+",
            "s_05_chem_HCO+",
            "s_06_chem_H2",
            "s_07_chem_H+",
            "s_08_chem_H3+",
            "s_09_chem_H2+",
            "s_10_chem_O+",
            "s_11_chem_Si+",
        )
        test_time_series = np.empty(
            len(files), dtype=[(name, "f4") for name in dataset_names]
        )

        # Gather data
        for i, f in enumerate(files):
            data = athena_read.tab(f)
            for name in dataset_names:
                test_time_series[name][i] = data[name][0]

        # Load the fiducial data
        fiducial_time_series = load_npz(f"{data_dir}/gow17_time_series.npz")[
            "time_series"
        ][outputs]

        # Compare all results
        for name in dataset_names:
            assert_close(
                name,
                test_time_series[name],
                fiducial_time_series[name],
                time_series_rtol[ode_solver],
                1e-8,
            )

    finally:
        testutils.cleanup()


def run_gow17_cfl_dependence(ode_solver, mpi=False):
    """Run the GOW17 uniform state test and check if the results depend on the CFL
    number"""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    if mpi:
        RUN = testutils.mpi_run
        fiducial_size = 12
        fiducial_data["cycle"] = 80
    else:
        RUN = testutils.run
        fiducial_size = 4

    try:
        cli_args = [
            f"chemistry/ode_solver={ode_solver}",
            f"mesh/nx1={fiducial_size}",
            f"mesh/nx2={fiducial_size}",
            f"mesh/nx3={fiducial_size}",
            "mesh/x1min=-0.01",
            "mesh/x1max=0.01",
            "mesh/x2min=-0.01",
            "mesh/x2max=0.01",
            "mesh/x3min=-0.01",
            "mesh/x3max=0.01",
            "mesh/ix3_bc=outflow",
            "mesh/ox3_bc=outflow",
            "time/tlim=0.01",
        ]
        low_cfl = 0.01
        high_cfl = 0.8
        data_path = pathlib.Path("./tab/GOW17_uniform.hydro_w.00001.tab")

        # Run for the low CFL number
        input_file = "inputs/GOW17_uniform_test.athinput"
        results = RUN(input_file, cli_args + [f"time/cfl_number={low_cfl}"])
        assert results, (
            f"GOW17 uniform test run failed for {ode_solver} solver and CFL = {low_cfl}"
            " in CFL test."
        )
        low_cfl_data = athena_read.tab(data_path)

        # Run for the high CFL number
        results = RUN(input_file, cli_args + [f"time/cfl_number={high_cfl}"])
        assert results, (
            f"GOW17 uniform test run failed for {ode_solver} solver and CFL = {high_cfl}"
            " in CFL test."
        )
        high_cfl_data = athena_read.tab(data_path)

        # Now check for correct results
        ignore_list = ("i", "x1v", "time", "cycle")
        for key in low_cfl_data:
            if key in ignore_list:
                continue

            # Tolerances set to account for the tolerances given to the ODE solver
            assert np.allclose(
                low_cfl_data[key],
                high_cfl_data[key],
                atol=5e-6,
                rtol=cfl_dependence_rtol[ode_solver],
            ), f"The {key} datasets don't match with different CFL numbers"
    finally:
        testutils.cleanup()


def run_pdr_regression(
    basename, stem, ode_solver, mpi=False, mpi_ranks=None, cli_args=None
):
    """Run a photodissociation region (PDR) test with six-ray radiation, from
    inputs/<basename>_test.athinput, with ode_solver and check its final output against
    reference data in test_suite/chemistry/data:

    - Tests in high_accuracy_l2_rtol (the moving PDRs) are compared pointwise with
      <stem>_<ode_solver>.npz, ode_solver's own earlier result, and in the L2 norm of
      each field with <stem>_kokkos_BDF_high_accuracy.npz.
    - Other tests (pdr_static) are compared pointwise with <stem>.npz, from kokkos_BDF.

    mpi_ranks sets the number of MPI ranks, which can't exceed the number of
    MeshBlocks; the default is testutils.mpi_run's. cli_args are extra input file
    overrides."""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    RUN = testutils.mpi_run if mpi else testutils.run
    run_kwargs = {"threads": mpi_ranks} if mpi and mpi_ranks is not None else {}

    try:
        input_file = f"inputs/{basename}_test.athinput"
        results = RUN(
            input_file,
            [f"chemistry/ode_solver={ode_solver}"] + (cli_args or []),
            **run_kwargs,
        )
        assert results, f"{basename} test run failed."

        # Load the final output
        data_path = sorted(pathlib.Path("./tab").glob(f"{basename}.hydro_w.*.tab"))[-1]
        test_data = athena_read.tab(data_path)

        if stem in high_accuracy_l2_rtol:
            fiducial_file = reference_path(stem, ode_solver)
        else:
            fiducial_file = f"{data_dir}/{stem}.npz"
        fiducial_data = load_npz(fiducial_file)
        assert_final_time(test_data["time"], fiducial_data)
        assert test_data["cycle"] == fiducial_data["cycle"], (
            "The number of time steps is not correct. Expected "
            f"{fiducial_data['cycle']} but found {test_data['cycle']}."
        )
        for key in fiducial_data:
            if key not in ["time", "cycle"]:
                # Differences in abundances below 1e-12 are ignored
                assert_close(key, test_data[key], fiducial_data[key], 1e-6, 1e-12)

        if stem in high_accuracy_l2_rtol:
            # Only the time is checked: the solvers take different numbers of steps
            high_accuracy = load_npz(high_accuracy_path(stem))
            assert_final_time(test_data["time"], high_accuracy)
            for key in high_accuracy:
                if key not in ["time", "cycle"]:
                    assert_close_l2(
                        key,
                        test_data[key],
                        high_accuracy[key],
                        high_accuracy_l2_rtol[stem][ode_solver],
                    )
    finally:
        testutils.cleanup()


def run_pdr_adiabatic_regression(basename, stem, ode_solver, mpi=False, mpi_ranks=None):
    """Run an adiabatic moving PDR test with the settings of Gong et al. (2023).
    GOW17_isothermal=true turns off heating and cooling, so the gas evolves
    adiabatically, and fixes the temperature used by the chemistry at 40 K, set by
    iso_sound_speed and GOW17_mu_iso in the test input files."""
    run_pdr_regression(
        basename,
        stem,
        ode_solver,
        mpi=mpi,
        mpi_ranks=mpi_ranks,
        cli_args=["chemistry/GOW17_isothermal=true"],
    )


def run_decaying_turbulence_regression(ode_solver, mpi=False):
    """Run the decaying turbulence test, with adaptive mesh refinement and six-ray
    radiation, with ode_solver and compare the final state of every MeshBlock with
    ode_solver's own reference data pointwise and with the high-accuracy kokkos_BDF data
    in the L2 norm. The mesh has to match too, so the same MeshBlocks must have been
    refined. With MPI it uses 8 ranks, one per root MeshBlock."""
    testutils.skip_if_no_kokkos_kernels(ode_solver)
    stem = "gow17_decaying_turbulence"
    RUN = testutils.mpi_run if mpi else testutils.run
    run_kwargs = {"threads": 8} if mpi else {}

    try:
        results = RUN(
            "inputs/GOW17_decaying_turbulence_test.athinput",
            [f"chemistry/ode_solver={ode_solver}"],
            **run_kwargs,
        )
        assert results, "GOW17 decaying turbulence test run failed."

        test_data = bin_convert.read_binary(
            "bin/GOW17_decaying_turbulence.hydro_w.00001.bin"
        )
        fiducial_data = load_npz(reference_path(stem, ode_solver))
        high_accuracy = load_npz(high_accuracy_path(stem))
        for reference in (fiducial_data, high_accuracy):
            assert_final_time(test_data["time"], reference)
            assert np.array_equal(test_data["mb_logical"], reference["mb_logical"]), (
                "The mesh does not match: the MeshBlocks or refinement levels differ."
            )
        assert test_data["cycle"] == fiducial_data["cycle"], (
            "The number of time steps is not correct. Expected "
            f"{fiducial_data['cycle']} but found {test_data['cycle']}."
        )

        for key in test_data["var_names"]:
            test_arr = np.stack(test_data["mb_data"][key])
            fiducial_arr = fiducial_data[key]
            # CPU and GPU builds, gcc and clang, and any number of MPI ranks agree
            # to better than 1e-6 relative, except where a field, such as a
            # velocity, crosses zero, so the atol is relative to the field's
            # largest value. Differences in abundances below 1e-15 are ignored.
            atol = max(1e-15, 1e-9 * np.max(np.abs(fiducial_arr)))
            assert_close(key, test_arr, fiducial_arr, 1e-5, atol)
            assert_close_l2(
                key,
                test_arr,
                high_accuracy[key],
                high_accuracy_l2_rtol[stem][ode_solver],
            )
    finally:
        testutils.cleanup()


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_gow17_uniform_gpu(ode_solver):
    """GPU Test for GOW17 uniform test problem."""
    run_gow17_uniform_big_step(ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_gow17_cfl_dependence_gpu(ode_solver):
    """GPU Test for if the results of network depend on the CFL number"""
    run_gow17_cfl_dependence(ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_gow17_uniform_time_series_gpu(ode_solver):
    """GPU Test for GOW17 time series problem."""
    run_gow17_uniform_time_series(ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_pdr_static_gpu(ode_solver):
    """GPU Test for the static PDR test problem."""
    run_pdr_regression("PDR_static", "pdr_static", ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_pdr_moving_gpu(ode_solver):
    """GPU Test for the moving PDR test problem."""
    run_pdr_regression("PDR_moving", "pdr_moving", ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_pdr_moving_amr_gpu(ode_solver):
    """GPU Test for the moving PDR test problem with AMR."""
    run_pdr_regression("PDR_moving_amr", "pdr_moving_amr", ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_pdr_moving_adiabatic_gpu(ode_solver):
    """GPU Test for the adiabatic moving PDR test problem."""
    run_pdr_adiabatic_regression("PDR_moving", "pdr_moving_adiabatic", ode_solver)


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_pdr_moving_amr_adiabatic_gpu(ode_solver):
    """GPU Test for the adiabatic moving PDR test problem with AMR."""
    run_pdr_adiabatic_regression(
        "PDR_moving_amr", "pdr_moving_amr_adiabatic", ode_solver
    )


@pytest.mark.parametrize("ode_solver", ode_solvers)
def test_decaying_turbulence_gpu(ode_solver):
    """GPU Test for the decaying turbulence test problem."""
    run_decaying_turbulence_regression(ode_solver)
