.. _blas:

Working with Fast Linear Algebra (BLAS) Libraries
=================================================

DaCe natively supports linear algebra operations (such as matrix multiplication) by using Basic Linear Algebra
Subprogram (BLAS) libraries. They integrate into existing programs when using, for example, the ``@`` operator, or
calling NumPy functions such as ``numpy.dot``. In the resulting SDFG, :ref:`libnodes` will appear and can be then
expanded to use one of the fast BLAS libraries, for example `Intel MKL <https://software.intel.com/en-us/intel-mkl>`_
or `NVIDIA CUBLAS <https://developer.nvidia.com/cublas>`_.

By default, to maintain compatibility with all platforms, DaCe may expand library nodes to the native
(unoptimized) SDFG implementation. This could be useful for manual optimization (e.g., to fuse algebraic operations
together), but for most cases it is beneficial to call those libraries for their high-performance implementations.

The expansion target can be easily configured in :envvar:`library.blas.default_implementation` or manually on the graph,
for each node or for the entire ``blas`` library globally. For specific nodes, modify their ``implementation`` property.
For global configuration, change ``dace.libraries.blas.default_implementation``. You can also check if a specific BLAS
library is installed and can be found by DaCe using the ``is_installed`` static method of each library environment.

The example below shows how you can check whether a library is installed inside a Python script, as well as change the
setting:

.. code-block:: python

    from dace.libraries import blas

    print('BLAS calls will expand by default to', blas.default_implementation)

    if blas.IntelMKL.is_installed():
        blas.default_implementation = 'MKL'
    elif blas.cuBLAS.is_installed():
        blas.default_implementation = 'cuBLAS'
    elif blas.OpenBLAS.is_installed():
        blas.default_implementation = 'OpenBLAS'
    elif not blas.BLAS.is_installed():
        # No BLAS library found, use the unoptimized native SDFG fallback
        blas.default_implementation = 'pure'

.. note::
    If a library is installed but cannot be found with the above method or during compilation, the environment variables
    ``CPATH`` / ``LIBRARY_PATH`` / ``LD_LIBRARY_PATH`` may be misconfigured. See :ref:`troubleshooting` for more information.

Block-scaled matrix multiplication
----------------------------------

Inside a DaCe program, use ``blas.block_scaled_matmul`` with **already quantized** inputs. It overwrites
``c`` with ``alpha * (A @ B.T)``, where ``A`` and ``B`` denote the decoded, scaled matrices. Store **B as
[N, K]**, not [K, N]. For example, with 64 logical elements per row, MXFP4 needs 32 bytes and two scales per row:

.. code-block:: python

    import dace
    from dace.libraries import blas

    @dace.program
    def product(a: dace.uint8[3, 32], a_scale: dace.uint8[3, 2],
                b: dace.uint8[5, 32], b_scale: dace.uint8[5, 2],
                c: dace.float32[3, 5]):
        blas.block_scaled_matmul(a, a_scale, b, b_scale, c, preset='mxfp4')

Use the same preset for both operands. All arrays must be contiguous and row-major, without row padding.
For an operand with R rows (M for A, N for B), use the following element storage:

* ``mxfp8_e4m3`` and ``mxfp8_e5m2``: [R, K] of ``float8_e4m3fn`` and ``float8_e5m2``, respectively,
  or the corresponding raw ``uint8`` codes.
* ``mxfp6_e2m3`` and ``mxfp6_e3m2``: [R, K] of ``uint8``, one code in the low six bits of each byte.
* ``mxfp4`` and ``nvfp4``: [R, K/2] of ``uint8``, two E2M1 codes per byte. The even-indexed element
  occupies the low nibble by default. Set ``fp4_low_nibble_first=False`` for high nibble first on both inputs.

Use plain scales, one per consecutive block along K. K must be a multiple of the block size.
All MX presets use [R, K/32] of ``uint8`` E8M0 codes: code :math:`x` means :math:`2^{x-127}` (even for
code zero), except that 255 means NaN. ``nvfp4`` uses [R, K/16] of ``float8_e4m3fn`` or raw ``uint8``
UE4M3 codes; the sign bit is ignored. Pass the product of the two NVFP4 tensor scales as ``alpha``.
This single real scalar defaults to 1 and is applied in FP32. There is no ``beta`` or input C.
Supply a separate [M, N] output of type ``float32``, ``bfloat16`` or ``float16`` that does not overlap any input.

Set the ``implementation`` of the resulting ``blas.BlockScaledMatMul`` node before expansion:

* ``pure`` on CPU computes each block dot product, applies both block scales, and sums the scaled blocks in order.
  Both sums use FP32, with one final conversion to the output type.
* ``widen`` is available only for ``mxfp4`` and the two MXFP6 presets. It converts both operands exactly
  to E4M3 before calling ``pure``, preserving scales and ``alpha``. The conversion adds a pass over each
  operand and temporary storage of one byte per logical element, twice the packed FP4 size.
* ``dequant`` supports all six presets with plain scales. Two maps decode and scale A and B in FP32.
  An ordinary FP32 ``Gemm`` then multiplies A by the transpose of B. A final map applies ``alpha`` in
  FP32 and converts to the output type when needed.

For predictable rounding error, use finite inputs and keep nonzero intermediate results (including scaled
block sums and the final multiplication by ``alpha``) in the normal FP32 range and the result in range for
the output type. A finite mathematical result alone does not rule out intermediate overflow or underflow.

Using ``dequant`` on CPU and GPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``node.implementation = 'dequant'`` before applying automatic optimizations. On CPU the inner
``Gemm`` follows the usual BLAS default (``pure`` needs no external BLAS). With a ``GPU_Device``
schedule or any matrix in ``GPU_Global`` storage, decoding and the final map run on the GPU and
``Gemm`` uses cuBLAS or hipBLAS. This does not require hardware support for block scaling. Supply a
runtime ``alpha`` as a host scalar. Host matrices are staged on the device as needed; use device
arrays to avoid transfers. The operation must be called from outside GPU kernels.

The decoded operands require :math:`4(M+N)K` extra bytes, eight times the packed FP4 element storage
or four times byte-per-element storage, excluding scales. A ``float16`` or ``bfloat16`` result also
requires an FP32 product buffer of :math:`4MN` bytes. The two decode maps are separate from ``Gemm``
so that constant weights can be decoded outside a loop.

With gradual underflow, decoding **every finite element** of a given MX format times an E8M0 scale
:math:`2^e` is exact in FP32 for the following inclusive exponent ranges:

* ``mxfp4`` and ``mxfp6_e2m3``: -127 to 125.
* ``mxfp6_e3m2``: -127 to 123.
* ``mxfp8_e4m3``: -127 to 119.
* ``mxfp8_e5m2``: -127 to 112.

Larger scales can overflow during decoding. For ``nvfp4``, every finite element times a finite
UE4M3 block scale is exactly representable in FP32, before applying the tensor scales in ``alpha``.
These guarantees concern decoding only. ``Gemm`` may sum in a different order than ``pure``;
individual products can overflow before cancellation, and devices that flush subnormals to zero
can lose small scales or results.

Block-scaled matrix multiplication on CUDA
-------------------------------------------

Select ``cuBLASLt`` (also ``cuBLAS``) for a block-scaling capable NVIDIA GPU and toolkit. MXFP8 and
NVFP4 go directly to cuBLASLt. Both MXFP6 presets and MXFP4 use the exact E4M3 widening described
above, followed by cuBLASLt. To require native MXFP4, set ``native_mxfp4=True``; this requires compute
capability 10.7 and library support. E5M2 times E5M2 is not a documented cuBLASLt combination. If the
library cannot run a product, DaCe reports an error instead of changing its precision or implementation.

Keep ``alpha`` on the host. DaCe stages host matrices on the GPU and copies a host result back; use
``GPU_Global`` arrays to avoid these transfers. The device pointers passed to cuBLASLt and the row
pitches of A, B and C must be 16-byte aligned. With ``scale_layout='plain'``, DaCe packs the scales on
the GPU. To reuse prepacked scales, set ``scale_layout='native'`` and supply each buffer as a dense
matrix with R rounded up to 128 and the number of blocks per row rounded up to four. Store 128-by-4
tiles consecutively in row-major
tile order, with zeros for padding. Within each tile the byte offset for local row ``r`` and block ``j``
is ``(r % 32) * 16 + (r // 32) * 4 + j``. This layout is not valid for ``pure`` or hipBLASLt.

Block-scaled matrix multiplication on ROCm
-------------------------------------------

Select ``hipBLASLt`` (also ``hipBLAS`` or ``rocBLAS``) on a **gfx950** GPU such as MI350X or MI355X.
MXFP8 uses OCP E4M3 or E5M2, not FNUZ. MXFP4 is always native; high-nibble-first inputs are repacked
on the GPU. Both MXFP6 presets widen exactly to E4M3 on the GPU before calling hipBLASLt. NVFP4 is
unsupported: its 16-element UE4M3 scales cannot be used as MX scales. There is no automatic fallback.

M and N must be positive multiples of 16 and K a positive multiple of 128. Each individual input and
output buffer must be smaller than 4 GiB. Keep ``alpha`` on the host. As on CUDA, host matrices are
staged on the GPU. For both ``scale_layout='plain'`` and ``scale_layout='native'``, pass **contiguous
[R, K/32] E8M0 codes in row order**. Do not pass CUDA tiles, even if the padded dimensions happen to
match, or AMD pre-swizzled scales. Only single products without epilogues are supported.

The required API includes ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`` and ``HIP_R_4F_E2M1_EXT``
(as in ROCm 7.2.4, hipBLASLt 1.2.2). Header support does not guarantee a kernel. Availability of
plain-scale algorithms depends on the hipBLASLt build, rocRoller configuration
(``HIPBLASLT_USE_ROCROLLER``), shape and types. A missing algorithm is an error. Device results,
including the treatment of E8M0 code zero, NaNs and infinities, have not been verified on gfx950.
