#include <cuda.h>
#include <cstdint>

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
CU_TENSOR_MAP_DATA_TYPE_UINT8      // FP8 (e4m3/e5m2) operands: TMA has no FP8 type, it moves raw bytes
CU_TENSOR_MAP_DATA_TYPE_INT32      // packed UE8M0 scale factors
CU_TENSOR_MAP_DATA_TYPE_FLOAT16
CU_TENSOR_MAP_DATA_TYPE_BFLOAT16   // bf16 output D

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

FP8 operands are 1 byte per element, so every span below counts elements = bytes. Compared with bf16:
- the global row stride is K bytes (not 2 * K): use create_tma_2d_descriptor_1B, not create_tma_2d_descriptor_2B;
- a 128B swizzle span holds 128 elements, so BLOCK_K = 128 fills exactly one span;
- the UMMA shared-memory descriptor is the same as for bf16 because it is expressed in bytes.
Below uses M as example, N is the same. The block-scaled FP8 UMMA (kind::mxf8f6f4) is used with K-major A and B here.

K-Major descriptor under 128B swizzled layouts (recommended)
```
constexpr uint32_t ATOM_MMODE_DIM = BLOCK_M;
constexpr uint32_t ATOM_KMODE_DIM = 128U / sizeof(__nv_fp8_e4m3); // Span size = 128B = 128 elements
constexpr uint32_t SBO = 8U * 128U; // 8 spans along M-mode

create_tma_2d_descriptor_1B(
    &desc,
    ptr,
    K, M,
    ATOM_KMODE_DIM, ATOM_MMODE_DIM,
    CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
// The tile must start on a 1024-B boundary; a BLOCK_M x 128 FP8 tile is BLOCK_M * 128 bytes.
// kernel: tma_load_2d_fn(&desc, bar, smem_a, k_block * 128, m_block * BLOCK_M);   // c0 = K offset, c1 = row offset
```

K-Major descriptor under non-swizzled layout:
```
constexpr uint32_t ATOM_MMODE_DIM = BLOCK_M;
constexpr uint32_t ATOM_KMODE_DIM = 16U / sizeof(__nv_fp8_e4m3); // Span size = 16B = 16 elements
constexpr uint32_t SBO = 8U * 16U; // 8 spans along M-mode
constexpr uint32_t LBO = (ATOM_MMODE_DIM / 8U) * SBO;

create_tma_2d_descriptor_1B(&desc, ptr, K, M, ATOM_KMODE_DIM, ATOM_MMODE_DIM, CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
```

bf16 output D [M, N] (row-major) for TMA stores, e.g. 128B swizzle with 64-column boxes:
```
create_tma_2d_descriptor_2B(&desc_d, d_ptr, N, M, 64, STORE_BLOCK_M, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
```

// ---- Packed UE8M0 scale factors (SM100 MN-major packed SF layout) ----
The SM100 block-scaled MMA (tcgen05.mma ... kind::mxf8f6f4.block_scale) reads one UE8M0 byte (scale 2^(e - 127)) per row
per 32 K elements from Tensor Memory. With 128-K scale granularity, the SFs are stored as int32 words, each packing the 4 bytes of
4 consecutive 128-K blocks (little-endian: byte b of word p is K-block 4 * p + b), MN-major:

    SF: int32 [K / 512, rows]     row-major, i.e. element (p, r) at SF + p * rows + r
    scale(row r, K-block kb) = 2^(((SF[kb / 4][r] >> (8 * (kb % 4))) & 0xFF) - 127)

`rows` is M for SF_A and N for SF_B; B's per-128 x 128-block SFs are expanded to one word per row. `rows` must be a
multiple of 4 so that each K/512 slice starts on a 16-B boundary (TMA global stride requirement).
A kernel needs the SF words of all rows of its tile for one packed column p: a TMA box {BLOCK_MN rows, 1} with no
swizzle, landing contiguous in shared memory (smem[r] = SF[p][row0 + r]), which is the input of
the warp transpose that precedes the tcgen05.cp copy of the SFs into Tensor Memory. Load it every 4 k-blocks, when kb % 4 == 0, at coordinates (row0, kb / 4):
```
create_tma_sf_descriptor(&tma_sfa, SF_A_ptr, M, K / 512, BLOCK_M);
create_tma_sf_descriptor(&tma_sfb, SF_B_ptr, N, K / 512, BLOCK_N);
// kernel, kb % 4 == 0:
tma_load_2d_fn(&tma_sfa, bar, smem_sfa, m_block * BLOCK_M, kb / 4);   // BLOCK_M * 4 bytes
tma_load_2d_fn(&tma_sfb, bar, smem_sfb, n_block * BLOCK_N, kb / 4);   // BLOCK_N * 4 bytes
```
The SF shared-memory buffers must be 16-B aligned (128-B aligned is a safe choice). Include their bytes in the expect_tx
count only on the k-blocks that load them.

// The descriptor lives on the host stack and is passed by value. The __grid_constant__ attribute tells the compiler to place it in constant memory accessible to TMA hardware. Passing a plain struct by value WITHOUT __grid_constant__ causes illegal memory access.
// ---- Kernel signature ----
__global__ void cta_gemm_kernel(
    const __grid_constant__ CUtensorMap tma_A, const __grid_constant__ CUtensorMap tma_SFA, ...)
{
    tma_load_2d_fn(&tma_A, &mbar[s], smem_dst, coord0, coord1);
    ...
}

// ---- Host setup ----
void run(tvm::ffi::TensorView A, tvm::ffi::TensorView SF_A, ...) {
    CUtensorMap tma_A, tma_SFA;
    create_tma_2d_descriptor_1B(&tma_A, A.data_ptr(), K, M, 128, BLOCK_M, CU_TENSOR_MAP_DATA_TYPE_UINT8,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    create_tma_sf_descriptor(&tma_SFA, SF_A.data_ptr(), M, K / 512, BLOCK_M);
    // CTA launch: pass descriptors by value, no cudaMalloc needed
    cta_gemm_kernel<<<grid, block, smem_bytes, stream>>>(tma_A, tma_SFA, ...);
}
Note: the create_* helpers return `CUresult`, not `cudaError_t`. Use a separate check macro.
*/

static CUresult create_tma_2d_descriptor_1B(CUtensorMap* d, void* globalAddress, uint64_t gmem_inner_dim, uint64_t gmem_outer_dim, uint32_t smem_inner_dim, uint32_t smem_outer_dim, CUtensorMapDataType dataType, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
    // Row-major 2D tensor of 1-byte elements (FP8 as UINT8). Row stride = gmem_inner_dim bytes (multiple of 16).
    cuuint64_t globalDim[2] = {gmem_inner_dim, gmem_outer_dim};
    cuuint64_t globalStrides[1] = {gmem_inner_dim * 1};   // bytes
    cuuint32_t boxDim[2] = {smem_inner_dim, smem_outer_dim}; // BE CAREFUL: inner_box_bytes <= swizzle span (SWIZZLE_128B: boxDim[0] <= 128 for FP8). Elements in boxDim must be non-zero and <= 256.
    cuuint32_t elementStrides[2] = {1, 1};
    return cuTensorMapEncodeTiled(d, dataType, 2, globalAddress, globalDim, globalStrides, boxDim, elementStrides,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2Promotion, oobFill);
}

static CUresult create_tma_2d_descriptor_2B(CUtensorMap* d, void* globalAddress, uint64_t gmem_inner_dim, uint64_t gmem_outer_dim, uint32_t smem_inner_dim, uint32_t smem_outer_dim, CUtensorMapDataType dataType, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
    // Row-major 2D tensor of 2-byte elements (bf16/f16, e.g. the output D). Row stride = 2 * gmem_inner_dim bytes.
    cuuint64_t globalDim[2] = {gmem_inner_dim, gmem_outer_dim};
    cuuint64_t globalStrides[1] = {gmem_inner_dim * 2};   // bytes
    cuuint32_t boxDim[2] = {smem_inner_dim, smem_outer_dim}; // SWIZZLE_128B: boxDim[0] <= 64 for 2-byte elements.
    cuuint32_t elementStrides[2] = {1, 1};
    return cuTensorMapEncodeTiled(d, dataType, 2, globalAddress, globalDim, globalStrides, boxDim, elementStrides,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2Promotion, oobFill);
}

static CUresult create_tma_sf_descriptor(CUtensorMap* d, void* sfAddress, uint64_t rows, uint64_t num_kpack, uint32_t box_rows) {
    // Packed UE8M0 SFs, int32 [num_kpack = K / 512][rows] row-major (rows contiguous, rows % 4 == 0):
    // globalDim = {rows, num_kpack}, row stride = rows * 4 bytes, box {box_rows <= 256, 1}, no swizzle.
    cuuint64_t globalDim[2] = {rows, num_kpack};
    cuuint64_t globalStrides[1] = {rows * sizeof(int32_t)};   // bytes
    cuuint32_t boxDim[2] = {box_rows, 1};
    cuuint32_t elementStrides[2] = {1, 1};
    return cuTensorMapEncodeTiled(d, CU_TENSOR_MAP_DATA_TYPE_INT32, 2, sfAddress, globalDim, globalStrides, boxDim, elementStrides,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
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