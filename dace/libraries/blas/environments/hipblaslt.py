# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import dace.library
from dace.libraries import hip_dialect


@dace.library.environment
class hipBLASLt:
    """hipBLASLt block-scaled matrix multiplication on the current HIP device."""

    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = ["hipblaslt"]
    # The HIP headers need a platform macro when the host compiler is not hipcc.
    cmake_compile_flags = ["-D__HIP_PLATFORM_AMD__"]
    cmake_link_flags = []
    cmake_files = []

    headers = {"frame": ["../include/dace_hipblaslt.h"], "cuda": ["../include/dace_hipblaslt.h"]}
    state_fields = ["dace::blas::HipblasLt __dace_hipblaslt;"]
    catch_exceptions = True
    init_code = ""
    finalize_code = ""
    dependencies = []

    @staticmethod
    def handle_setup_code(node: "dace.sdfg.nodes.LibraryNode") -> str:
        """Reject explicit GPU selection; handles use the current device and stream."""
        return dace.library.reject_gpu_location(node)

    @staticmethod
    def is_installed() -> bool:
        """Check for the library, not for a kernel on the current GPU."""
        return hip_dialect.find_rocm_library("hipblaslt") is not None
