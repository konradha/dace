# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ctypes.util

import dace.library


@dace.library.environment
class cuBLASLt:
    """cuBLASLt block-scaled matrix multiplication on the current CUDA device."""

    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = ["cublasLt"]
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []

    headers = {"frame": ["../include/dace_cublaslt.h"], "cuda": ["../include/dace_cublaslt.h"]}
    state_fields = ["dace::blas::CublasLt __dace_cublaslt;"]
    catch_exceptions = True
    init_code = ""
    finalize_code = ""
    dependencies = []

    @staticmethod
    def handle_setup_code(node: "dace.sdfg.nodes.LibraryNode") -> str:
        """Reject explicit GPU selection. The tasklet passes its stream directly to ``matmul``."""
        return dace.library.reject_gpu_location(node)

    @staticmethod
    def is_installed() -> bool:
        """Look for cuBLASLt on Unix or Windows. Device support is checked at the call."""
        return any(ctypes.util.find_library(name) for name in ("cublasLt", "cublasLt64_13", "cublasLt64_12"))
