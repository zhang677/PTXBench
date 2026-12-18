/*

// ---- Shared-Memory Bank Swizzling ----
Shared memory has 32 banks that are organized such that successive 32-bit words map to successive banks. Each bank has a bandwidth of 32 bits per clock cycle. When loading and storing shared memory, bank conflicts arise if the same bank is used multiple times within a transaction, resulting in reduced bandwidth.
The swizzle patterns define the mapping of the 16-byte chunks along the swizzle width to subgroups of four banks.
The tables define the mapping of the 16-byte chunks along the 128 bytes to eight subgroups of four banks.

In the below examples, positions with the same x lie in the same bank
CU_TENSOR_MAP_SWIZZLE_NONE
```
__shared__ int4 smem[8][8];
smem[y][x] <-> smem[y][x]
```
CU_TENSOR_MAP_SWIZZLE_128B
```
__shared__ __align__(1024) int4 smem[8][8];
smem[y][x] <-> smem[y][(y % 8) ^ x]
```
CU_TENSOR_MAP_SWIZZLE_64B
``` 
__shared__ __align__(512) int4 smem[4][8];
smem[y][x] <-> smem[y][(y % 4) ^ x]
```
CU_TENSOR_MAP_SWIZZLE_32B
```
__shared__ __align__(256) int4 smem[2][8];
smem[y][x] <-> smem[y][(y % 2) ^ x]
```

// ---- Create TMA descriptors ----
CUresult cuTensorMapEncodeTiled ( CUtensorMap* tensorMap, CUtensorMapDataType tensorDataType, cuuint32_t tensorRank, void* globalAddress, const cuuint64_t* globalDim, const cuuint64_t* globalStrides, const cuuint32_t* boxDim, const cuuint32_t* elementStrides, CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill)
enum CUtensorMapDataType: Tensor map data type
Values:
CU_TENSOR_MAP_DATA_TYPE_FLOAT16
CU_TENSOR_MAP_DATA_TYPE_BFLOAT16

enum CUtensorMapFloatOOBfill: Tensor map out-of-bounds fill type
Values:
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0
CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA

enum CUtensorMapL2promotion: Tensor map L2 promotion type
Values:
CU_TENSOR_MAP_L2_PROMOTION_NONE = 0
CU_TENSOR_MAP_L2_PROMOTION_L2_64B
CU_TENSOR_MAP_L2_PROMOTION_L2_128B
CU_TENSOR_MAP_L2_PROMOTION_L2_256B

enum CUtensorMapSwizzle: Tensor map swizzling mode of shared memory banks
Values:
CU_TENSOR_MAP_SWIZZLE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_32B,        // Swizzle 16B chunks within 32B  span
CU_TENSOR_MAP_SWIZZLE_64B,        // Swizzle 16B chunks within 64B  span
CU_TENSOR_MAP_SWIZZLE_128B,       // Swizzle 16B chunks within 128B span
CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B,         // Swizzle 32B chunks within 128B span
CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B, // Swizzle 32B chunks within 128B span, additionally swap lower 8B with upper 8B within each 16B for every alternate row
CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B,         // Swizzle 64B chunks within 128B span

// The TMA setup is also related with the LBO (Leading dimension byte offset relative) and SBO (Stride dimension byte offset) of the shared memory descriptor.

Below uses M as example, N is the same. The swizzled layouts are always recommended for better performance
K-Major descriptor under 128B swizzled layouts
```
constexpr uint32_t ATOM_MMODE_DIM = BLOCK_M;
constexpr uint32_t ATOM_KMODE_DIM = 128U / sizeof(nv_bfloat16); // Span size = 128B
constexpr uint32_t SBO = 8U * 128U; // 8 spans along M-mode

create_tma_2d_descriptor_2B(
    &desc,
    ptr,
    K, M,
    ATOM_KMODE_DIM, ATOM_MMODE_DIM,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_SWIZZLE_128B, 
    CU_TENSOR_MAP_L2_PROMOTION_NONE, 
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

K-Major descriptor under non-swizzled layout:
```
constexpr uint32_t ATOM_MMODE_DIM = BLOCK_M;
constexpr uint32_t ATOM_KMODE_DIM = 16U / sizeof(nv_bfloat16); // Span size = 16B
constexpr uint32_t SBO = 8U * 16U; // 8 spans along M-mode
constexpr uint32_t LBO = (ATOM_MMODE_DIM / 8U) * SBO; // BLOCK_M spans along M-mode. Each 8 spans compose a core matrix; each core matrix has SBO bytes. There are ATOM_MMODE_DIM / 8U core matrices

create_tma_2d_descriptor_2B(
    &desc,
    ptr,
    K, M,
    ATOM_KMODE_DIM, ATOM_MMODE_DIM,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_SWIZZLE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```
For M-Major the situation can be little bit more confusing because LBO and SBO mean visually different things for Swizzle vs no Swizzle case.
MN-Major descriptor under 128B swizzled layouts
```
// Swizzle 128B -> stride-1 row slabs in MN-major order
constexpr uint32_t ATOM_KMODE_DIM = BLOCK_K;
constexpr uint32_t ATOM_MMODE_DIM = 128U / sizeof(nv_bfloat16); // Span size = 128B
constexpr uint32_t SBO = 128 * 8U; // 8 spans along K-mode 
constexpr uint32_t LBO = (ATOM_KMODE_DIM / 8U) * SBO; // Remember each element in a row is 128bits (16B) now, so LBO is essentially 128B x (# of spans lined up along K-mode). In other words, SBO x (# of core matrices lined up along K-mode)

create_tma_2d_descriptor_2B(
    &desc,
    ptr,
    M, K,
    ATOM_MMODE_DIM, ATOM_KMODE_DIM,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

MN-Major descriptor under non-swizzled layouts
```
constexpr uint32_t ATOM_KMODE_DIM = BLOCK_K;
constexpr uint32_t ATOM_MMODE_DIM = 16U / sizeof(nv_bfloat16); // Span size = 16B
constexpr uint32_t LBO = 16 * 8U; // 8 spans along K-mode
constexpr uint32_t SBO = (ATOM_KMODE_DIM / 8U) * LBO; // Switch LBO and SBO compared with the swizzle layouts

create_tma_2d_descriptor_2B(
    &desc,
    ptr,
    M, K,
    ATOM_MMODE_DIM, ATOM_KMODE_DIM,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_SWIZZLE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```


// The descriptor lives on the host stack and is passed by value. The __grid_constant__ attribute tells the compiler to place it in constant memory accessible to TMA hardware. Passing a plain struct by value WITHOUT __grid_constant__ causes illegal memory access. 
// ---- Kernel signature ----
__global__ void cta_gemm_kernel( 
    const __grid_constant__ CUtensorMap tma_A, ...)
{
    // Use &tma_A directly — it's in grid-constant memory, accessible to TMA        
    tma_load_2d_fn(&tma_A, &mbar[s], smem_dst, coord0, coord1);    
    ...
}

// ---- Host setup ----      
void run(tvm::ffi::TensorView A, ...) {     
    ...
    // 1. Create TMA descriptors for A
    CUtensorMap tma_A;
    __nv_bfloat16* a_ptr = static_cast<__nv_bfloat16*>(A.data_ptr());
    create_tma_2d_descriptor_2B(&tma_A, a_ptr, K, M, ATOM_KMODE_DIM, ATOM_MMODE_DIM, 
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_SWIZZLE_128B, 
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, 
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    ...
    // 2. CTA Launch — pass by value, no cudaMalloc needed
    cta_gemm_kernel<<<grid, block, 0, stream>>>(tma_A, ...);
}
Note: `create_tma_2d_descriptor_2B` returns `CUresult`, not `cudaError_t`. Use a separate check macro.
*/
CUresult create_tma_2d_descriptor_2B(CUtensorMap* d, void* globalAddress, uint64_t gmem_inner_dim, uint64_t gmem_outer_dim, uint32_t smem_inner_dim, uint32_t smem_outer_dim, CUtensorMapDataType dataType, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
    cuuint64_t globalDim[2] = {gmem_inner_dim, gmem_outer_dim};
    cuuint64_t globalStrides[1] = {gmem_inner_dim * 2};
    cuuint32_t boxDim[2] = {smem_inner_dim, smem_outer_dim};
    cuuint32_t elementStrides[2] = {1, 1};
    return cuTensorMapEncodeTiled(
        d,
        dataType,
        2, // tensorRank
        globalAddress,
        globalDim,
        globalStrides,
        boxDim, // BE CAREFUL: inner_box_bytes ≤ swizzle_size (for bf16 and CU_TENSOR_MAP_SWIZZLE_128B boxDim[0] ≤ 64). boxDim array specifies number of elements to be traversed along each of the tensorRank dimensions. Elements in boxDim must be non-zero, less than or equal to 256. These dimensions must 16 byte-aligned
        elementStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        l2Promotion,
        oobFill
    );
}

__device__ __forceinline__ void prefetch_tma_descriptor_fn(const CUtensorMap* d) {
    // Prefetch TMA descriptor.
    asm volatile("prefetch.tensormap [%0];" :: "l"(d) : "memory");
}

/*
cp.async.bulk.tensor is a non-blocking instruction which initiates an asynchronous copy operation of tensor data from the location in .src state space to the location in the .dst state space.

// global -> shared::cta
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.cta_group}{.level::cache_hint}
        [dstMem], [tensorMap, tensorCoords], [mbar]{, im2colInfo} {, cache-policy}

.dst =       { .shared::cta }
.src =       { .global }
.dim =       { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.cta_group = { .cta_group::1, .cta_group::2 } // Default is .cta_group::1
.load_mode = { .tile, .tile::gather4, .im2col, .im2col::w, .im2col::w::128 } // Default is .tile
.level::cache_hint =    { .L2::cache_hint }


// global -> shared::cluster
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.multicast}{.cta_group}{.level::cache_hint}
        [dstMem], [tensorMap, tensorCoords], [mbar]{, im2colInfo}
        {, ctaMask} {, cache-policy}

.dst =       { .shared::cluster }
.src =       { .global }
.dim =       { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.cta_group = { .cta_group::1, .cta_group::2 } // Default is .cta_group::1
.load_mode = { .tile, .tile::gather4, .im2col, .im2col::w, .im2col::w::128 } // Default is .tile
.level::cache_hint =    { .L2::cache_hint }
.multicast = { .multicast::cluster  }

// shared::cta -> global
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.level::cache_hint}
        [tensorMap, tensorCoords], [srcMem] {, cache-policy}

.dst =       { .global }
.src =       { .shared::cta }
.dim =       { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .bulk_group }
.load_mode = { .tile, .tile::scatter4, .im2col_no_offs }
.level::cache_hint =    { .L2::cache_hint }

The operand tensorMap is the generic address of the opaque tensor-map object which resides in .param space or .const space or .global space. The operand tensorMap specifies the properties of the tensor copy operation. The tensorMap is accessed in tensormap proxy. 
The vector operand tensorCoords specifies the starting coordinates in the tensor data in the global memory. 

The modifier `.completion_mechanism` specifies the completion mechanism that is supported on the
instruction variant. The completion mechanisms that are supported for different variants are
summarized in the following table:

| .completion-mechanism   | ``` .dst ```  | ``` .src ``` | Completion mechanism (Needed for completion of entire Async operation) |
|---------|---------|-------------|----------------|
| ``` .mbarrier::... ```  | ``` .shared::cta ```     | ``` .global ```      | mbarrier based     |
| ``` .mbarrier::... ``` | ``` .shared::cluster ``` | ``` .global ```      | mbarrier based       | 
| ``` .bulk_group ```     | ``` .global ```          | ``` .shared::cta ``` | *Bulk async-group*  based    |

The modifier `.cta_group` can only be specified with the mbarrier based completion mechanism. The modifier `.cta_group` is used to signal either the odd numbered CTA or the even numbered CTA among
the [CTA-Pair](#tcgen05-cta-pair). When `.cta_group::1` is specified, the mbarrier object `mbar` that is specified must be in the shared memory of the same CTA as the shared memory destination `dstMem` .
When `.cta_group::2` is specified, the mbarrier object `mbar` can be in shared memory of either the same CTA as the shared memory destination `dstMem` or in its [peer-CTA](#tcgen05-peer-cta) . If `.cta_group` is not specified, then it defaults to `.cta_group::1` .

The modifier `.mbarrier::complete_tx::bytes` specifies that the cp.async.bulk.tensor variant uses mbarrier based completion mechanism. Upon the completion of the asynchronous copy operation, the complete-tx operation, with completeCount argument equal to amount of data copied in bytes, will be performed on the mbarrier object specified by the operand mbar. This instruction accesses its mbarrier operand using generic-proxy.
    
The optional modifier `.multicast::cluster` allows copying of data from global memory to shared
memory of multiple CTAs in the cluster. Operand `ctaMask` specifies the destination CTAs in the
cluster such that each bit position in the 16-bit `ctaMask` operand corresponds to the `%ctaid` of the destination CTA. The source data is multicast to the same offset as `dstMem` in the shared
memory of each destination CTA. When `.cta_group` is specified as:
- `.cta_group::1` : The mbarrier signal is also multicasted to the same offset as `mbar` in the shared memory of the destination CTA.
- `.cta_group::2` : The mbarrier signal is multicasted either to all the odd numbered CTAs or the even numbered CTAs within the corresponding [CTA-Pair](#tcgen05-cta-pair) . For each destination CTA specified in the `ctaMask` , the mbarrier signal is sent either to the destination CTA or its [peer-CTA](#tcgen05-peer-cta) based on CTAs `%cluster_ctarank` parity of shared memory where the mbarrier object `mbar` resides.

The copy operation in `cp.async.bulk.tensor` is treated as a weak memory operation and the complete-tx operation on the mbarrier has `.release` semantics at the `.cluster` scope.

im2colInfo per load mode (sm_90a accepts only .im2col; .im2col::w needs sm_100a):
  .im2col          {im2colOffsets}: (dim - 2) 16-bit offsets, innermost spatial dim first, e.g. .4d: {off_w, off_h}
  .im2col::w       {wHalo, wOffset}: always two 16-bit values, for .3d / .4d / .5d
.cta_group::2 and .multicast::cluster combine with every im2col mode. The only im2col store mode is .im2col_no_offs.
cp.async.bulk.prefetch.tensor.dim.L2.global{.im2col, .im2col::w} [tensorMap, tensorCoords], im2colInfo; prefetches into L2.
*/

__device__ __forceinline__ void tma_load_2d_fn(const CUtensorMap* d, uint64_t* bar, void* smem, int32_t c0, int32_t c1) {
    // c0 and c1 are tensorCoords; globalDim={dim0, dim1} → coords={coord_in_dim0, coord_in_dim1}.
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
        :: "r"((uint32_t)__cvta_generic_to_shared(smem)),
        "l"((uint64_t)d),
        "r"((uint32_t)__cvta_generic_to_shared(&bar[0])),
        "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void tma_load_2d_cg2_fn(const CUtensorMap* d, uint64_t* bar, void* smem, int32_t c0, int32_t c1) {
    // cta_group::2 TMA 2D load. When the following umma is cta_group::2, it is faster than tma_load_2d in each CTA because it avoids the expensive cluster sync
    // This function doesn't multicast; it just allows the barrier to be in one of the peer CTAs' shared memory.
    uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    uint32_t ba = (uint32_t)__cvta_generic_to_shared(&bar[0]) & 0xFEFFFFFF; // The cta_group::2 TMA instruction requires the barrier to be specified in the leader's (peer 0) SMEM. By AND-ing with 0xFEFFFFFF, the helper canonicalizes whichever CTA's bar pointer was passed in to the peer-0 address
    asm volatile(
        "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(sa), "l"((uint64_t)d), "r"(c0), "r"(c1), "r"(ba) : "memory");
}

__device__ __forceinline__ void tma_load_multicast_2d_fn(const CUtensorMap* d, uint64_t* bar, void* smem, int32_t c0, int32_t c1, uint16_t mask) {
    uint64_t cache_hint = 0;
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%4, %5}], [%2], %3, %6;"
        :: "r"((uint32_t)__cvta_generic_to_shared(smem)),
        "l"((uint64_t)d),
        "r"((uint32_t)__cvta_generic_to_shared(&bar[0])),
        "h"(mask), "r"(c0), "r"(c1), "l"(cache_hint) : "memory");
}


/*
    // ---- TMA im2col mode (implicit-GEMM convolution) ----
    Tiled mode copies a box and keeps its layout. Im2col mode instead writes a *column* of pixels:
    smem row i = channels [c, c + channelsPerPixel) of the i-th pixel visited, rows packed back to back.
    One load therefore produces a dense (pixelsPerColumn x channelsPerPixel) tile, i.e. one K-slice of the
    implicit-GEMM matrix A[M = N*P*Q][GEMM_K = R*S*C] that never exists in global memory.

    Supported tensor ranks: 3D (NWC), 4D (NHWC), 5D (NDHWC). C must be the innermost (contiguous) dimension,
    so an NCHW tensor cannot be loaded this way without first converting it to NHWC.
    tensorCoords are innermost-first: {c, w, h, n} (4D), {c, w, n} (3D), {c, w, h, d, n} (5D).

    Descriptor-time parameters (cuTensorMapEncodeIm2col):
      pixelBoxLowerCorner[], pixelBoxUpperCorner[]: signed spatial offsets, index 0 = W, 1 = H, 2 = D.
          They define the per-image bounding box   w in [lowerW, W-1+upperW],  h in [lowerH, H-1+upperH].
      channelsPerPixel  (<= 256):  smem row width in elements.
      pixelsPerColumn   (<= 1024): number of pixels (smem rows) per load.
      elementStrides[]: {1, stride_w, stride_h, (stride_d,) 1}. Spatial entries are the traversal stride (= conv stride), <= 8.
    Instruction-time parameters:
      tensorCoords {c, w, h, n}: c = first channel; (w, h, n) = bounding-box position of the first pixel.
      im2colOffsets {off_w, off_h}: 16-bit unsigned, one per spatial dim, innermost-first (W first). Passed with the "h" constraint.
          The offset is added to every pixel position: it selects the filter tap.

    Traversal (pixel i -> pixel i+1): w += stride_w; if w > W-1+upperW then { w = lowerW; h += stride_h;
    if h > H-1+upperH then { h = lowerH; n += 1; } }.  Pixel i reads x[n][h + off_h][w + off_w][c : c+channelsPerPixel].
    Reads outside [0,H) x [0,W) (padding) and pixels with n >= N are filled with zeros (or NaN with OOB_FILL_NAN_REQUEST_ZERO_FMA).
    Zero-filled rows still count: the mbarrier always receives channelsPerPixel * pixelsPerColumn * sizeof(elem) bytes.

    Conv2d fprop with NHWC input x, KRSC filter w (K out-channels, R x S taps, C in-channels), padding pad_h/pad_w, stride, dilation:
      out[n][p][q][k] = sum_{r,s,c} x[n][p*stride_h - pad_h + r*dil_h][q*stride_w - pad_w + s*dil_w][c] * w[k][r][s][c]
      lowerW = -pad_w,  upperW = pad_w - (S-1)*dil_w        (H: pad_h, R, dil_h)       e.g. 3x3, pad 1, dil 1: all corners = -1
      first pixel of an M tile starting at output pixel m0 = (n0*P + p0)*Q + q0:
          w = q0*stride_w - pad_w,  h = p0*stride_h - pad_h,  n = n0
      filter tap (r, s):  off_w = s*dil_w,  off_h = r*dil_h
    The bounding box holds exactly Q positions per row and P per image, so smem row i is output pixel m0 + i in linear
    (n, p, q) order, wrapping across output rows and images. The filter side is a plain tiled load of w viewed as 2D [K][R*S*C].

    Limits (4D): corners in [-128, 127], im2colOffsets in [0, 255].  3D: [-32768, 32767] / [0, 65535].  5D: [-16, 15] / [0, 31].
    With a swizzle mode, channelsPerPixel * sizeof(elem) must be <= the swizzle span (bf16 + SWIZZLE_128B: channelsPerPixel <= 64).
    globalAddress is 16B aligned and globalStrides are multiples of 16 bytes (C * 2 bytes for bf16 must be a multiple of 16).

    Shared-memory layout: an im2col load of {channelsPerPixel, pixelsPerColumn} writes exactly the same bytes and swizzle pattern as a
    tiled 2D box {channelsPerPixel, pixelsPerColumn}: pixelsPerColumn rows of channelsPerPixel * 2 bytes. So the K-major UMMA
    descriptor rules in umma_bf16_im2col.h apply unchanged (see "Consuming im2col TMA tiles" there).

    ---- 2-SM (cta_group::2) implicit GEMM (pair tile 256 pixels x 128 out-channels x 64 channels) ----
    Each CTA of the pair loads its own 128-pixel im2col tile of x (A, M = 128 per CTA, 256 per pair) and one half (64 out-channels)
    of the filter tile (B, N = 128 per pair), both with .cta_group::2 so that both CTAs' bytes complete_tx on the *leader's* (rank 0)
    mbarrier. The leader does arrive_and_expect_tx(full, 2 * (A bytes + B bytes)), waits on it and issues tcgen05.mma.cta_group::2.
    The 1-SM form is the same without .cta_group::2 (tcgen05.*.cta_group::1). The epilogue can store with tma_store_im2col_4d_fn.

    Example: 3x3 conv, pad 1, stride 1, 2-SM pair, 128 output pixels x 64 channels per CTA per load
    ```
    // Host
    CUtensorMap tma_x;   // x: NHWC bf16
    create_tma_im2col_4d_descriptor_2B(&tma_x, x_ptr, C, W, H, N,
        -1, -1,          // lower corner (w, h) = -pad
        -1, -1,          // upper corner (w, h) = pad - (K-1)*dil
        64, 128,         // channelsPerPixel, pixelsPerColumn
        1, 1,            // traversal stride (w, h)
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    CUtensorMap tma_w;   // w: KRSC bf16 viewed as [K][9*C], 64 out-channels per CTA
    create_tma_2d_descriptor_2B(&tma_w, w_ptr, 9 * C, K, 64, 64, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    // Device (__cluster_dims__(2, 1, 1)): one GEMM-K step = filter tap (r, s) x 64-channel slice c0
    uint32_t cta = cluster_rank_fn();
    int m0 = (blockIdx.x / 2 * 2 + cta) * 128;                        // this CTA's 128 output pixels
    int q0 = m0 % W, p0 = (m0 / W) % H, n0 = m0 / (W * H);            // P = H, Q = W for this conv
    int k_cta = blockIdx.y * 128 + cta * 64;                          // this CTA's 64 out-channels of the pair's N = 128
    if (cta == 0) mbarrier_arrive_and_expect_tx_fn(&full[s], 2 * (128 * 128 + 64 * 128));
    tma_load_im2col_4d_cg2_fn(&tma_x, &full[s], smem_a, c0, q0 - 1, p0 - 1, n0, (uint16_t)s_tap, (uint16_t)r_tap);
    tma_load_2d_cg2_fn(&tma_w, &full[s], smem_b, (r_tap * 3 + s_tap) * C + c0, k_cta);
    ```
*/
CUresult create_tma_im2col_4d_descriptor_2B(CUtensorMap* d, void* globalAddress,
    uint64_t C, uint64_t W, uint64_t H, uint64_t N,                 // NHWC tensor extents
    int lower_w, int lower_h, int upper_w, int upper_h,             // bounding-box corners
    uint32_t channels_per_pixel, uint32_t pixels_per_column,        // smem tile = pixels_per_column rows x channels_per_pixel
    uint32_t stride_w, uint32_t stride_h,                           // traversal stride
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
    cuuint64_t globalDim[4] = {C, W, H, N};
    cuuint64_t globalStrides[3] = {C * 2, W * C * 2, H * W * C * 2}; // bytes, dims 1..3
    int lowerCorner[2] = {lower_w, lower_h};
    int upperCorner[2] = {upper_w, upper_h};
    cuuint32_t elementStrides[4] = {1, stride_w, stride_h, 1};
    return cuTensorMapEncodeIm2col(
        d, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, globalAddress, globalDim, globalStrides,
        lowerCorner, upperCorner, channels_per_pixel, pixels_per_column, elementStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2Promotion, oobFill);
}

__device__ __forceinline__ void tma_load_im2col_4d_fn(const CUtensorMap* d, uint64_t* bar, void* smem,
    int32_t c, int32_t w, int32_t h, int32_t n, uint16_t off_w, uint16_t off_h) {
    // Im2col load (cta_group::1): pixels_per_column rows x channels_per_pixel. complete_tx bytes = full tile, including zero-filled rows.
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.im2col.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2], {%7, %8};"
        :: "r"((uint32_t)__cvta_generic_to_shared(smem)),
        "l"((uint64_t)d),
        "r"((uint32_t)__cvta_generic_to_shared(&bar[0])),
        "r"(c), "r"(w), "r"(h), "r"(n), "h"(off_w), "h"(off_h) : "memory");
}

__device__ __forceinline__ void tma_load_im2col_4d_cg2_fn(const CUtensorMap* d, uint64_t* bar, void* smem,
    int32_t c, int32_t w, int32_t h, int32_t n, uint16_t off_w, uint16_t off_h) {
    // cta_group::2 im2col load into this CTA's smem; complete_tx goes to the leader's (peer 0) mbarrier at the same offset as bar.
    // Use it with tcgen05.mma.cta_group::2: the leader expects the bytes of both CTAs.
    uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    uint32_t ba = (uint32_t)__cvta_generic_to_shared(&bar[0]) & 0xFEFFFFFF; // canonicalize to the peer-0 barrier address (see tma_load_2d_cg2_fn)
    asm volatile(
        "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global.im2col.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5}], [%6], {%7, %8};"
        :: "r"(sa), "l"((uint64_t)d), "r"(c), "r"(w), "r"(h), "r"(n), "r"(ba), "h"(off_w), "h"(off_h) : "memory");
}

__device__ __forceinline__ void tma_prefetch_im2col_4d_fn(const CUtensorMap* d,
    int32_t c, int32_t w, int32_t h, int32_t n, uint16_t off_w, uint16_t off_h) {
    // Prefetch the same im2col tile into L2 (no smem write, no mbarrier).
    asm volatile(
        "cp.async.bulk.prefetch.tensor.4d.L2.global.im2col [%0, {%1, %2, %3, %4}], {%5, %6};"
        :: "l"((uint64_t)d), "r"(c), "r"(w), "r"(h), "r"(n), "h"(off_w), "h"(off_h) : "memory");
}

/*
    // ---- TMA im2col::w mode (sm_100a only) ----
    A "wide" im2col load walks along W only: one load = pixelsPerColumn consecutive W positions of ONE (n, h) row, plus
    wHalo extra pixels. With wHalo = S-1 a single load holds every s-tap of a filter row: rows [s, s + pixelsPerColumn) of the
    tile are the A operand of tap (r, s), so one TMA serves all S taps (move the UMMA descriptor start by s * 128 bytes).

    Descriptor (cuTensorMapEncodeIm2colWide, compute capability >= 10.0):
      pixelBoxLowerCornerWidth / pixelBoxUpperCornerWidth: one signed int each, in [-32768, 32767]; box w in [lowerW, W-1+upperW].
      There is no H/D box: the box is 1 pixel tall and h (and d) come from tensorCoords directly (apply the filter-row tap to h).
      channelsPerPixel <= 256, pixelsPerColumn <= 1024, elementStrides[1] = W stride.
      mode: CU_TENSOR_MAP_IM2COL_WIDE_MODE_W.
      swizzle must be CU_TENSOR_MAP_SWIZZLE_64B, _128B or _128B_ATOM_32B (NONE is rejected). No interleave.
    Instruction: tensorCoords {c, w, h, n}, im2colInfo {wHalo, wOffset} (two 16-bit "h" operands; one operand is a ptxas error).

    Shared-memory layout (coords {c, w0, h, n}):
      .im2col::w, pixelsPerColumn = P:
        rows 0..P-1     : pixels w0 + wOffset + i*stride_w of row (n, h)        (w outside [0, W) -> zeros)
        rows P..P+wHalo-1: the next wHalo pixels of the same traversal (halo), packed right after the main rows
        complete_tx bytes = (P + wHalo) * channelsPerPixel * sizeof(elem)
        past the box end (w > W-1+upperW) the walk wraps to w = lowerW of the NEXT IMAGE (n + 1) with the SAME h; n >= N -> zeros.
          So a wide tile must not cross the end of a row unless you want the same row of the next image.

    Example: 3x3 conv, pad 1, W % 128 == 0, 128 output pixels of one output row (n0, p0, q0..q0+127) per CTA
    ```
    CUtensorMap tma_xw;
    create_tma_im2col_w_4d_descriptor_2B(&tma_xw, x_ptr, C, W, H, N,
        -1, 1,                 // box w in [-1, W]: keeps q0 - 1 .. q0 + 128 inside the box even for the last tile of a row
        64, 128, 1,            // channelsPerPixel, pixelsPerColumn, W traversal stride
        CU_TENSOR_MAP_IM2COL_WIDE_MODE_W, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    // per (filter row r, channel slice c0): ONE load of 130 rows = 128 pixels + 2 halo (16640 bytes; reserve 17 KB so the next
    // buffer stays 1024-aligned), then 3 filter tiles (r,0..2) and 3 x 4 UMMAs with A start = smem_a + s * 128 bytes
    // (UMMA base offset stays 0, see umma_bf16_im2col.h). Leader expect_tx per stage = 2 * (130 * 128 + 3 * 64 * 128).
    // This issues S times fewer activation loads than one .im2col load per tap.
    tma_load_im2col_w_4d_cg2_fn(&tma_xw, &full[st], smem_a, c0, q0 - 1, p0 - 1 + r, n0, 2, 0);   // wHalo = 2, wOffset = 0
    ```
*/
CUresult create_tma_im2col_w_4d_descriptor_2B(CUtensorMap* d, void* globalAddress,
    uint64_t C, uint64_t W, uint64_t H, uint64_t N,                 // NHWC tensor extents
    int lower_w, int upper_w,                                       // W-only bounding box
    uint32_t channels_per_pixel, uint32_t pixels_per_column, uint32_t stride_w,
    CUtensorMapIm2ColWideMode mode, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
    cuuint64_t globalDim[4] = {C, W, H, N};
    cuuint64_t globalStrides[3] = {C * 2, W * C * 2, H * W * C * 2};
    cuuint32_t elementStrides[4] = {1, stride_w, 1, 1};
    return cuTensorMapEncodeIm2colWide(
        d, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, globalAddress, globalDim, globalStrides,
        lower_w, upper_w, channels_per_pixel, pixels_per_column, elementStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, mode, swizzle, l2Promotion, oobFill);
}

__device__ __forceinline__ void tma_load_im2col_w_4d_fn(const CUtensorMap* d, uint64_t* bar, void* smem,
    int32_t c, int32_t w, int32_t h, int32_t n, uint16_t w_halo, uint16_t w_offset) {
    // .im2col::w load (cta_group::1). complete_tx bytes = (pixels_per_column + w_halo) * channels_per_pixel * 2.
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.im2col::w.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2], {%7, %8};"
        :: "r"((uint32_t)__cvta_generic_to_shared(smem)),
        "l"((uint64_t)d),
        "r"((uint32_t)__cvta_generic_to_shared(&bar[0])),
        "r"(c), "r"(w), "r"(h), "r"(n), "h"(w_halo), "h"(w_offset) : "memory");
}

__device__ __forceinline__ void tma_load_im2col_w_4d_cg2_fn(const CUtensorMap* d, uint64_t* bar, void* smem,
    int32_t c, int32_t w, int32_t h, int32_t n, uint16_t w_halo, uint16_t w_offset) {
    // .im2col::w load with cta_group::2: complete_tx goes to the leader's (peer 0) mbarrier, like tma_load_im2col_4d_cg2_fn.
    uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    uint32_t ba = (uint32_t)__cvta_generic_to_shared(&bar[0]) & 0xFEFFFFFF;
    asm volatile(
        "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global.im2col::w.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5}], [%6], {%7, %8};"
        :: "r"(sa), "l"((uint64_t)d), "r"(c), "r"(w), "r"(h), "r"(n), "r"(ba), "h"(w_halo), "h"(w_offset) : "memory");
}

/*
    Common im2col mistakes
    - Coordinates are innermost-first {c, w, h, n}; offsets are {off_w, off_h}; corner arrays are {w, h}. Swapping W/H silently
      produces wrong (but plausible-looking) results when H != W or the padding is asymmetric.
    - The (w, h) coordinate is the bounding-box position (q*stride - pad), not the output pixel q: with pad 1 the first pixel is w = -1.
    - expect_tx must be the full tile size, even when rows are zero-filled (padding, or a tile that runs past the last image):
      .im2col: channelsPerPixel * pixelsPerColumn * 2;  .im2col::w: + wHalo rows.
      With .cta_group::2 the leader expects the sum over both CTAs. A wrong count completes the phase early (stale smem) or hangs.
    - cuTensorMapEncodeIm2col returns CUDA_ERROR_INVALID_VALUE (1) for: channelsPerPixel * 2 > swizzle span (e.g. 128 channels with
      SWIZZLE_128B), pixelsPerColumn > 1024, corners outside [-128, 127] (4D).
    - .im2col::w gives im2colInfo = {wHalo, wOffset}, not {off_w, off_h}; the filter-row tap goes into the h coordinate.
    - The input must be channel-innermost (NHWC). For NCHW data, im2col rows would gather along W, not C.
*/

__device__ __forceinline__ void tma_store_2d_fn(const CUtensorMap* d, void* smem, int32_t c0, int32_t c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];"
        :: "l"((uint64_t)d),
        "r"((uint32_t)__cvta_generic_to_shared(smem)),
        "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void tma_store_fence_fn() {
    // TMA store accesses shared memory across async and generic proxies
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

/*
    Im2col store (.im2col_no_offs): the inverse layout of an im2col load, without filter offsets. smem holds pixelsPerColumn rows of
    channelsPerPixel elements; row i is written to the i-th pixel of the same traversal (w, then h, then n) starting at {c, w, h, n}.
    Use an im2col descriptor of the *output* tensor (NHWC) with corners {0, 0} / {0, 0} so the box is the whole output image.
    Rows that fall past the last image (n >= N) are not written, so a partial last M tile can be stored without masking.
    Completion uses the bulk async-group: tma_store_fence_fn() before, then tma_store_commit_fn() / tma_store_wait_fn<0>().
    (There is no ::w store variant.)
*/
__device__ __forceinline__ void tma_store_im2col_4d_fn(const CUtensorMap* d, void* smem, int32_t c, int32_t w, int32_t h, int32_t n) {
    asm volatile(
        "cp.async.bulk.tensor.4d.global.shared::cta.im2col_no_offs.bulk_group [%0, {%2, %3, %4, %5}], [%1];"
        :: "l"((uint64_t)d),
        "r"((uint32_t)__cvta_generic_to_shared(smem)),
        "r"(c), "r"(w), "r"(h), "r"(n) : "memory");
}


/*
    cp.async.bulk.commit_group instruction creates a new per-thread bulk async-group and batches all prior cp{.reduce}.async.bulk{.prefetch}{.tensor} instructions satisfying the following conditions into the new bulk async-group:
    - The prior cp{.reduce}.async.bulk{.prefetch}{.tensor} instructions use bulk_group based completion mechanism, and
    - They are initiated by the executing thread but not committed to any bulk async-group.

    If there are no uncommitted cp{.reduce}.async.bulk{.prefetch}{.tensor} instructions then cp.async.bulk.commit_group results in an empty bulk async-group.

    An executing thread can wait for the completion of all cp{.reduce}.async.bulk{.prefetch}{.tensor} operations in a bulk async-group using cp.async.bulk.wait_group.

    There is no memory ordering guarantee provided between any two cp{.reduce}.async.bulk{.prefetch}{.tensor} operations within the same bulk async-group.
*/

__device__ __forceinline__ void tma_store_commit_fn() {
    // TMA store arrive/commit.
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

/*
    cp.async.bulk.wait_group instruction will cause the executing thread to wait until only N or fewer of the most recent bulk async-groups are pending and all the prior bulk async-groups committed by the executing threads are complete. For example, when N is 0, the executing thread waits on all the prior bulk async-groups to complete. Operand N is an integer constant.

    By default, cp.async.bulk.wait_group instruction will cause the executing thread to wait until completion of all the bulk async operations in the specified bulk async-group. A bulk async operation includes the following:

    - Optionally, reading from the tensormap.
    - Reading from the source locations.
    - Writing to their respective destination locations.
    - Writes being made visible to the executing thread.
*/

template<int N>
__device__ __forceinline__ void tma_store_wait_fn() {
    // cp.async.bulk.wait_group requires immediate operand, use switch for common values
    asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(N) : "memory");
}

/*
    // global -> shared::cluster
    cp.async.bulk.dst.src.completion_mechanism{.multicast}{.level::cache_hint}
  [dstMem], [srcMem], size, [mbar] {, ctaMask} {, cache-policy}

    .dst =       { .shared::cluster }
    .src =       { .global }
    .completion_mechanism = { .mbarrier::complete_tx::bytes }
    .level::cache_hint =    { .L2::cache_hint }
    .multicast = { .multicast::cluster }

    // shared::cta -> global
    cp.async.bulk.dst.src.completion_mechanism{.level::cache_hint}{.cp_mask}
  [dstMem], [srcMem], size {, cache-policy} {, byteMask}

    .dst =       { .global }
    .src =       { .shared::cta }
    .completion_mechanism = { .bulk_group }
    .level::cache_hint =    { .L2::cache_hint }

    cp.async.bulk is a non-blocking instruction which initiates an asynchronous bulk-copy operation from the location specified by source address operand srcMem to the location specified by destination address operand dstMem.
    The 32-bit operand size specifies the amount of memory to be copied, in terms of number of bytes. size must be a multiple of 16. If the value is not a multiple of 16, then the behavior is undefined. The memory range [dstMem, dstMem + size - 1] must not overflow the destination memory space and the memory range [srcMem, srcMem + size - 1] must not overflow the source memory space. Otherwise, the behavior is undefined. The addresses dstMem and srcMem must be aligned to 16 bytes.
    When the destination of the copy is .shared::cta the destination address has to be in the shared memory of the executing CTA within the cluster, otherwise the behavior is undefined.
    The modifier .mbarrier::complete_tx::bytes specifies that the cp.async.bulk variant uses mbarrier based completion mechanism. The complete-tx operation, with completeCount argument equal to amount of data copied in bytes, will be performed on the mbarrier object specified by the operand mbar. This instruction accesses its mbarrier operand using generic-proxy.
    The modifier .bulk_group specifies that the cp.async.bulk variant uses bulk [async-group](#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms-async-group) based completion mechanism.
    The copy operation in cp.async.bulk is treated as a weak memory operation and the complete-tx operation on the mbarrier has .release semantics at the .cluster scope. The copy operation is performed in the async proxy.
*/

__device__ __forceinline__ void tma_copy_1d_g2s_fn(void const* gmem, uint64_t* mbar, void* smem, int32_t bytes) {
    uint32_t smem_mbar = (uint32_t)__cvta_generic_to_shared(mbar);
    uint32_t smem_ptr  = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(smem_ptr), "l"(gmem), "r"(bytes), "r"(smem_mbar) : "memory");
}

__device__ __forceinline__ void tma_copy_1d_s2g_fn(void const* smem, void* gmem, int32_t bytes) {
    uint32_t smem_int = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
        :: "l"(gmem), "r"(smem_int), "r"(bytes) : "memory");
}