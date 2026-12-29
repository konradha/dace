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

Use ``blas.block_scaled_matmul`` inside a DaCe program to multiply two **already quantized** matrices.
The function overwrites ``c`` with ``alpha * (A @ B.T)``, where ``A`` and ``B`` are the decoded, scaled
matrices. Store both operands by row: ``A`` has shape ``[M, K]`` and ``B`` has shape ``[N, K]``, not ``[K, N]``.

For example, the following program multiplies three rows of ``A`` by five rows of ``B``. Each row has
64 elements, which take 32 bytes and two scale bytes in MXFP4:

.. code-block:: python

    import dace
    from dace.libraries import blas

    @dace.program
    def product(a: dace.uint8[3, 32], a_scale: dace.uint8[3, 2],
                b: dace.uint8[5, 32], b_scale: dace.uint8[5, 2],
                c: dace.float32[3, 5]):
        blas.block_scaled_matmul(a, a_scale, b, b_scale, c, preset='mxfp4')

Use the same preset for both operands. All arrays must be contiguous and row-major, without row padding.
For an operand with ``R`` rows (``M`` for ``A``, ``N`` for ``B``), store the elements as follows:

* ``mxfp8_e4m3`` and ``mxfp8_e5m2``: ``[R, K]`` of ``float8_e4m3fn`` and ``float8_e5m2``, respectively,
  or the corresponding raw ``uint8`` codes.
* ``mxfp6_e2m3`` and ``mxfp6_e3m2``: ``[R, K]`` of ``uint8``, one code in the low six bits of each byte.
* ``mxfp4`` and ``nvfp4``: ``[R, K/2]`` of ``uint8``, two E2M1 codes per byte. The even-indexed element
  occupies the low nibble by default. Set ``fp4_low_nibble_first=False`` to put it in the high nibble
  for both inputs.

Store one scale per consecutive block along ``K``. Each row must contain a whole number of blocks:

* All MX presets use blocks of 32 elements. Supply ``[R, K/32]`` arrays of ``uint8`` E8M0 codes.
  Codes :math:`x` from 0 to 254 represent :math:`2^{x-127}`; 255 represents NaN.
* ``nvfp4`` uses blocks of 16 elements. Supply ``[R, K/16]`` arrays of ``float8_e4m3fn`` or raw ``uint8``
  UE4M3 codes. DaCe ignores the sign bit. Pass the product of the two tensor scales as ``alpha``.

DaCe applies the real scalar ``alpha`` (default 1) in FP32. There is no ``beta`` or input ``C``.
Supply a separate ``[M, N]`` output of type ``float32``, ``bfloat16`` or ``float16`` that does not overlap any input.

Set the ``implementation`` of the resulting ``blas.BlockScaledMatMul`` node before expansion:

* ``pure`` on CPU computes each block dot product, applies both block scales, and sums the scaled blocks in order.
  Both sums use FP32, with one final conversion to the output type.
* ``widen`` is available only for ``mxfp4`` and the two MXFP6 presets. It converts both operands exactly
  to E4M3 before calling ``pure``, preserving scales and ``alpha``. The conversion adds a pass over each
  operand and temporary storage of one byte per logical element, twice the packed FP4 size.
* ``dequant`` supports all six presets with plain scales on CPU and GPU. Two maps decode and scale
  the rows of A and B in FP32. An FP32 ``Gemm`` computes ``A @ B.T``. If needed, a final map
  applies ``alpha`` in FP32 and converts the result to the output type.

For predictable rounding error, use finite inputs and keep nonzero intermediate results (including scaled
block sums and the final multiplication by ``alpha``) in the normal FP32 range and the result in range for
the output type. A finite mathematical result alone does not rule out intermediate overflow or underflow.

Using ``dequant`` on CPU and GPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``node.implementation = 'dequant'`` before applying automatic optimizations. Automatic BLAS
selection preserves this choice. You do not need hardware support for block scaling.

* On CPU, the inner ``Gemm`` uses the usual BLAS default. The ``pure`` implementation needs no
  external BLAS.
* Set the node's schedule to ``GPU_Device`` or place any matrix in ``GPU_Global`` storage to run
  the maps on the GPU and use cuBLAS or hipBLAS for ``Gemm``. Call the operation from outside GPU
  kernels and pass a runtime ``alpha`` as a host scalar. DaCe copies host matrices to or from the
  device as needed. Use device arrays to avoid these transfers.

The decoded operands need :math:`4(M+N)K` extra bytes, eight times the packed FP4 storage or four
times the storage for byte-sized elements, excluding scales. For a ``float32`` output, ``Gemm``
writes directly to the result. A ``float16`` or ``bfloat16`` output needs another :math:`4MN` bytes
for the FP32 product. The separate decode maps let you move the decoding of constant weights
outside a loop.

With gradual underflow, multiplying any finite MX element by its E8M0 scale :math:`2^e` is exact
in FP32 for the following inclusive ranges of :math:`e`:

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

Select ``cuBLASLt`` (or its alias ``cuBLAS``) on an NVIDIA GPU with compute capability 10.0 or later
and CUDA and cuBLAS 12.8 or later. DaCe passes MXFP8 and NVFP4 directly to cuBLASLt. For both MXFP6
presets and MXFP4, DaCe first widens the operands to E4M3 as described above. To use native MXFP4
instead, set ``native_mxfp4=True``. This requires compute capability 10.7 and cuBLAS 13.11 or later.

cuBLASLt does not document support for multiplying two E5M2 matrices. If the library cannot run a
product, DaCe reports an error instead of changing the precision or implementation.

Keep ``alpha`` on the host. DaCe copies host inputs to the GPU and a host result back. Use
:class:`~dace.dtypes.StorageType.GPU_Global` arrays to avoid these transfers. The device pointers
passed to cuBLASLt and the row pitches of A, B and C must be 16-byte aligned.

With ``scale_layout='plain'``, DaCe packs the scales on the GPU. To reuse prepacked scales, set
``scale_layout='native'``. Round R up to a multiple of 128 and the number of blocks per row up to
a multiple of four. For example, 129 rows of five scales each require a dense [256, 8] buffer.
Store the 128-by-4 tiles consecutively in row-major tile order and fill unused positions with zeros.
Within each tile the byte offset for local row ``r`` and block ``j``
is ``(r % 32) * 16 + (r // 32) * 4 + j``. This layout is not valid for ``pure`` or hipBLASLt.

Block-scaled matrix multiplication on ROCm
-------------------------------------------

Select ``hipBLASLt`` (also ``hipBLAS`` or ``rocBLAS``) for an AMD ``gfx950`` GPU such as the MI350X
or MI355X. MXFP8 uses the OCP E4M3 and E5M2 formats, not FNUZ. MXFP4 always runs natively. DaCe
repacks high-nibble-first MXFP4 inputs on the GPU and widens both MXFP6 presets exactly to E4M3
on the GPU. hipBLASLt does not support NVFP4's UE4M3 scales for blocks of 16 elements.

Use the same plain scales for ``scale_layout='plain'`` and ``scale_layout='native'``: a contiguous
[R, K/32] matrix of E8M0 codes in row-major order. Do not use pre-swizzled AMD scales or the CUDA
tiles described above, even if the padded dimensions match. As on CUDA, keep ``alpha`` on the host.
DaCe stages host matrices on the GPU and copies a host result back.

M and N must be positive multiples of 16 and K a positive multiple of 128. Each input and output
buffer must be smaller than 4 GiB, and the device pointers passed to hipBLASLt must be 16-byte
aligned. Only single products without epilogues are supported.

The hipBLASLt headers must provide ``HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`` and
``HIP_R_4F_E2M1_EXT`` (as in ROCm 7.2.4 with hipBLASLt 1.2.2). Whether a kernel accepts plain scales
depends on the hipBLASLt build, the rocRoller setting (``HIPBLASLT_USE_ROCROLLER``), the matrix
dimensions and the data types. If no algorithm is available, DaCe reports an error instead of
selecting another implementation. Device results, including the treatment of E8M0 code zero, NaNs
and infinities, have not been verified on ``gfx950``.
