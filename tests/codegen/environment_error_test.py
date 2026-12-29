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


def _checked_double() -> dace.SDFG:
    """Double positive inputs and throw with a diagnostic for negative inputs or an empty message for zero."""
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
    return sdfg


def test_environment_exception_recovery() -> None:
    """Both call paths must preserve the native diagnostic and allow the next call to succeed."""
    csdfg = _checked_double().compile()
    x = np.array([-7], dtype=np.int32)
    y = np.zeros(1, dtype=np.int32)

    with pytest.raises(RuntimeError, match=rf"\Achecked_double: unsupported input {x[0]}\Z"):
        csdfg(X=x, Y=y)

    x[0] = 3
    csdfg(X=x, Y=y)
    assert y[0] == 6

    callargs, initargs = csdfg.construct_arguments(X=x, Y=y)
    x[0] = -12
    with pytest.raises(RuntimeError, match=rf"\Achecked_double: unsupported input {x[0]}\Z"):
        csdfg.fast_call(callargs, initargs)

    # An empty message must replace the previous diagnostic, not signal success.
    x[0] = 0
    with pytest.raises(RuntimeError, match=r"\A\Z"):
        csdfg.fast_call(callargs, initargs)

    x[0] = 8
    csdfg.fast_call(callargs, initargs)
    assert y[0] == 16
    csdfg.finalize()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
