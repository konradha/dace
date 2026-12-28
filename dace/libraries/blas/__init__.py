# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from dace.library import register_library
from .nodes import *
from .nodes.block_scaled_matmul import block_scaled_matmul
from .environments import *

register_library(__name__, "blas")
