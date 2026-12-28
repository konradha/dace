# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Native exceptions from library environments must reach the caller without ending the process."""

import numpy as np
import pytest

import dace
import dace.library


@dace.library.environment
class ThrowingEnvironment:
    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = []
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []
    headers = ["stdexcept", "string"]
    state_fields = []
    init_code = ""
    finalize_code = ""
    dependencies = []
    catch_exceptions = True


def test_environment_exception_recovery() -> None:
    """Both call paths must preserve the native diagnostic and allow the next call to succeed."""
    sdfg = dace.SDFG("environment_exception_recovery")
    sdfg.add_array("X", [1], dace.int32)
    sdfg.add_array("Y", [1], dace.int32)
    state = sdfg.add_state()
    tasklet = state.add_tasklet(
        "checked_double",
        {"x"},
        {"y"},
        """
        if (x < 0) throw std::invalid_argument("checked_double: unsupported input " + std::to_string(x));
        if (x == 0) throw std::runtime_error("");
        y = 2 * x;
        """,
        language=dace.Language.CPP,
    )
    tasklet.environments = {ThrowingEnvironment.full_class_path()}
    state.add_edge(state.add_read("X"), None, tasklet, "x", dace.Memlet("X[0]"))
    state.add_edge(tasklet, "y", state.add_write("Y"), None, dace.Memlet("Y[0]"))

    compiled = sdfg.compile()
    x = np.array([-7], dtype=np.int32)
    y = np.zeros(1, dtype=np.int32)
    with pytest.raises(RuntimeError) as error:
        compiled(X=x, Y=y)
    assert str(error.value) == "checked_double: unsupported input -7"
    x[0] = 3
    compiled(X=x, Y=y)
    assert y[0] == 6

    args = compiled.construct_arguments(X=x, Y=y)
    x[0] = -12
    with pytest.raises(RuntimeError) as error:
        compiled.fast_call(*args)
    assert str(error.value) == "checked_double: unsupported input -12"
    x[0] = 0
    with pytest.raises(RuntimeError) as error:
        compiled.fast_call(*args)
    assert str(error.value) == ""
    x[0] = 8
    compiled.fast_call(*args)
    assert y[0] == 16
    compiled.finalize()


if __name__ == "__main__":
    test_environment_exception_recovery()
