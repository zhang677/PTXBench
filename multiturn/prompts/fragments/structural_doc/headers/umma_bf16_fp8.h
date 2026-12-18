#include <cstdint>
#include <cuda_bf16.h>

/*

SM100 block-scaled FP8 UMMA: D(FP32, TMEM) += (A_e4m3 * SF_A) x (B_e4m3 * SF_B)^T with UE8M0 scale factors.
Self-contained: it first gives the general UMMA helpers (TMEM alloc/ld, epilogues, fences, kind::f16 UMMA, commit,
smem descriptor) and then the block-scaled FP8 pieces (cta_group::1 helpers, block-scaled instruction descriptor
and MMA, scale factors in Tensor Memory).

Compared to kind::f16 UMMA (umma_f16_cg2_fn below)
| | kind::f16 | kind::mxf8f6f4.block_scale (this header) |
|---|---|---|
| A/B element | bf16/f16 (2 B) | e4m3/e5m2 (1 B) |
| K per instruction | 16 elements = 32 B | 32 elements = 32 B |
| K-advance inside a 128B-swizzle atom | desc.lo += (16*2 B) >> 4 = 2 | desc.lo += (32*1 B) >> 4 = 2 (same bytes) |
| Scale factors | none | two extra TMEM operands [sfa-tmem], [sfb-tmem]; applied inside the MMA |
| Instruction descriptor | make_instr_desc_fn | make_instr_desc_mxf8_fn (different bit layout, see below) |
| Epilogue | FP32 TMEM -> bf16 | identical: scales are already applied, no FP32 promotion step (unlike SM90 1D2D) |

Every scale factor (SF) is one UE8M0 byte: an 8-bit exponent e meaning 2^(e - 127). An SF covers 32 consecutive K elements
of one row of A (M rows) or B (N rows). One tcgen05.mma consumes K = 32, i.e. exactly one SF per row of A and per row of B,
selected by the 2-bit SF id fields of the instruction descriptor: TMEM SF cells are 32-bit, holding 4 SF bytes, and the id
picks byte 0..3 of each cell.

With a per-128-K SF (gran_k = 128) the same SF is used for all four K = 32 MMAs of a
128-K block, and one packed int32 holds the SFs of 4 consecutive 128-K blocks. So:
    sf_id = k_block % 4    (the same for all 4 MMAs of the 128-K block k_block)
    the SF tile is (re)copied into TMEM once every 4 k-blocks.

Instruction syntax (cta_group must match every other tcgen05 instruction in the kernel):
```
tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [d-tmem], a-desc, b-desc, idesc, [sfa-tmem], [sfb-tmem], enable-input-d;
tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [d-tmem], a-desc, b-desc, idesc, [sfa-tmem], [sfb-tmem], enable-input-d;
```
Shapes: cta_group::1 M = 128, cta_group::2 M = 256 (128 per CTA); N a multiple of 16 up to 256; K = 32.
*/

/*

Dynamic [Tensor Memory](#tensor-memory) allocation management instructions

```
tcgen05.alloc.cta_group.sync.aligned{.shared::cta}.b32  [dst], nCols;
tcgen05.dealloc.cta_group.sync.aligned.b32  taddr, nCols;
tcgen05.relinquish_alloc_permit.cta_group.sync.aligned;
.cta_group = { .cta_group::1, .cta_group::2 }
```

`tcgen05.alloc` is a blocking instruction which dynamically allocates the specified number of columns in the [Tensor Memory](#tensor-memory) and writes
the address of the allocated Tensor Memory into shared memory at the location specified by address operand dst. The `tcgen05.alloc` blocks if the
requested amount of Tensor Memory is not available and unblocks as soon as the requested amount of Tensor Memory becomes available for allocation.

`tcgen05.dealloc` is a potentially blocking instruction which deallocates the Tensor Memory specified by the Tensor Memory address `taddr` . The operand `taddr` must point to a previous Tensor Memory allocation.

If `.cta_group::2` is specified,
- issuing warp and [peer CTA](#tcgen05-peer-cta) warp must synchronize Tensor Memory accesses before attempting to collectively deallocate the Tensor Memory , and
- `tcgen05.dealloc` may block to collectively performs the deallocation with the other peer CTA's warp.

All of the Tensor Memory that was allocated using `tcgen05.alloc` instruction in a kernel must be explicitly deallocated using `tcgen05.dealloc` before the kernel exits.

The unsigned 32-bit operand `nCols` specify the number of columns to be allocated or de-allocated. The unit of allocation and de-allocation is 32 columns and all of lanes
per column. The number of columns must be a power of 2. The operand `nCols` must be within the range [32, 512]. The number of columns allocated should not increase between
any two allocations in the execution order within the CTA.

Instruction `tcgen05.relinquish_alloc_permit` specifies that the CTA of the executing
thread is relinquishing the right to allocate [Tensor Memory](#tensor-memory) . So,
it is illegal for a CTA to perform `tcgen05.alloc` after any of its constituent threads execute `tcgen05.relinquish_alloc_permit` .

Qualifier `.cta_group` specifies the number of CTAs involved in the allocation and de-allocation operation. When `.cta_group::1` is specified, one warp from the CTA must perform the allocation and de-allocation. When
`.cta_group::2` is specified, one warp from each of the peer CTAs must collectively perform the allocation and de-allocation. Refer to the
[Issue Granularity](#tcgen05-issue-granularity) section.

When `.cta_group::2` is specified, the issuing warp must make sure that peer CTA is launched and its warps eventually participate in collective operations.

All `tcgen05` instructions within a kernel must specify the same value for the `.cta_group` qualifier.

The mandatory `.sync` qualifier indicates that the instruction causes the executing thread
to wait until all threads in the warp execute the same instruction before resuming execution.

The mandatory `.aligned` qualifier indicates that all threads in the warp must execute the
same instruction. In conditionally executed code, the instruction should only be used if it
is known that all threads in the warp evaluate the condition identically, otherwise behavior
is undefined.

The behavior of the instruction is undefined if all the threads in the warp do not use the
same values of `nCols` , or if any thread in the warp has exited.

*/

__device__ __forceinline__ void tmem_alloc_fn(uint32_t* dst_smem, int ncols) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(dst_smem);
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
   :: "r"(a), "r"(ncols));
}

__device__ __forceinline__ void tmem_dealloc_fn(uint32_t addr, int ncols) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
   :: "r"(addr), "r"(ncols));
}

/*
Asynchronous collective load from tensor memory into registers.

tcgen05.ld.sync.aligned.shape1.num{.pack}.b32    r, [taddr];
tcgen05.ld.sync.aligned.shape2.num{.pack}.b32    r, [taddr], immHalfSplitoff;
.shape1 = { .16x64b, .16x128b, .16x256b, .32x32b }
.shape2 = { .16x32bx2 }
.num    = { .x1, .x2, .x4, .x8, .x16, .x32, .x64, .x128 }
.pack   = { .pack::16b }

Instruction `tcgen05.ld` asynchronously loads data from the Tensor Memory at the location specified by the 32-bit address operand `taddr` into the destination register `r`, collectively across all threads of the warps.

All the threads in the warp must specify the same value of `taddr` , which must be the
base address of the collective load operation. Otherwise, the behavior is undefined.

The `.shape` qualifier and the `.num` qualifier together determines the total dimension of the data which is loaded from the Tensor Memory. 
The `.shape` qualifier indicates the base dimension of data to be accessed as described in the [Data Movement Shape](#tcgen05-data-movement-shape). 
The `.num` qualifier indicates the repeat factor on the base dimension resulting in the total dimension of the data that is accessed.

The shape `.16x32bx2` performs two accesses into Tensor Memory of the shape `.16x32b` .
The base address of the first access is specified by taddr and the base address of the
second access is specified by `taddr+immHalfSplitoff` , where `immHalfSplitoff` is an immediate argument.

The destination operand `r` is a brace-enclosed vector expression consisting of one or more 32-bit
registers as per the value of `.shape` and `.num`. The size of the
vector for various combinations of `.num` and `.shape` is shown in [Table 49](#tcgen05-num-shapes-ld) .

| .num   | .shape   | .shape   | .shape   |
|---------------|-------------------------------|----------|----------|
| .num   | .16x32bx2 / .16x64b / .32x32b | .16x128b | .16x256b |
| ``` .x1 ```   | 1  | 2 | 4 |
| ``` .x2 ```   | 2  | 4 | 8 |
| ``` .x4 ```   | 4  | 8 | 16|
| ``` .x8 ```   | 8  | 16| 32|
| ``` .x16 ```  | 16 | 32| 64|
| ``` .x32 ```  | 32 | 64| 128      |
| ``` .x64 ```  | 64 | 128      | NA|
| ``` .x128 ``` | 128| NA| NA|

The optional qualifier `.pack::16b` can be used to pack two 16-bit elements from adjacent
columns into a single 32-bit element during the load as shown in the section
[Packing and Unpacking](#tcgen05-tensor-memory-ld-st-packing-unpacking) .

The mandatory `.sync` qualifier indicates that `tcgen05.ld` causes the executing thread
to wait until all threads in the warp execute the same `tcgen05.ld` instruction before resuming execution.

The mandatory `.aligned` qualifier indicates that all threads in the warp must execute the
same `tcgen05.ld` instruction. In conditionally executed code, a `tcgen05.ld` instruction
should only be used if it is known that all threads in the warp evaluate the condition
identically, otherwise behavior is undefined.

The behavior of `tcgen05.ld` is undefined if all threads do not use the same values of `taddr` ,
or if any thread in the warp has exited.

*/

__device__ __forceinline__ void tmem_load_4x_fn(uint32_t col, uint32_t* r0, uint32_t* r1, uint32_t* r2, uint32_t* r3) {
    // Load 4×32b from TMEM column
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
   : "=r"(*r0),"=r"(*r1),"=r"(*r2),"=r"(*r3) : "r"(col));
}

__device__ __forceinline__ void tmem_load_8x_fn(uint32_t col,
    uint32_t* r0, uint32_t* r1, uint32_t* r2, uint32_t* r3,
    uint32_t* r4, uint32_t* r5, uint32_t* r6, uint32_t* r7) {
    // Load 8×32b from TMEM column
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
   : "=r"(*r0),"=r"(*r1),"=r"(*r2),"=r"(*r3),
     "=r"(*r4),"=r"(*r5),"=r"(*r6),"=r"(*r7) : "r"(col));
}

__device__ __forceinline__ void tmem_store_bf16_row_fn(
    __nv_bfloat16* D, uint32_t tid, uint32_t M, uint32_t N,
    uint32_t m_base, uint32_t n_base, uint32_t BN) {
    // Read TMEM columns, convert FP32->BF16, store to global D. Each thread reads its own row (m_base + tid) for BN columns starting at n_base.
    uint32_t m_idx = m_base + tid;
    if (m_idx >= M) return;
    for (uint32_t col = 0; col < BN; col += 4) {
 uint32_t r0, r1, r2, r3;
 asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
: "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(col));
 asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
 float f0 = __uint_as_float(r0);
 float f1 = __uint_as_float(r1);
 float f2 = __uint_as_float(r2);
 float f3 = __uint_as_float(r3);
 uint32_t nc = n_base + col;
 __nv_bfloat16* out = D + (uint64_t)m_idx * N + nc;
 if (nc     < N) out[0] = __float2bfloat16(f0);
 if (nc + 1 < N) out[1] = __float2bfloat16(f1);
 if (nc + 2 < N) out[2] = __float2bfloat16(f2);
 if (nc + 3 < N) out[3] = __float2bfloat16(f3);
    }
}

/*
Coalesced epilogue: TMEM -> SMEM staging -> vectorized coalesced global writes.

Phase 1: Each of 128 threads loads its row from TMEM (FP32), converts to BF16,
writes to shared memory. Phase 2: Coalesced 8-byte stores to global D.

REQUIRES blockDim.x == 128 (exactly 4 warps). The row mapping in Phase 2
uses "row = step*4 + warp_id"; other thread counts will produce wrong output.

Args:
    D: Global output pointer (BF16).
    smem_out: BM*BN BF16 buffer in shared memory (caller must allocate).
    M, N: Full matrix dimensions.
    m_block, n_block: Block start indices.
    bm, bn: Block tile sizes (BM, BN).
*/
__device__ __forceinline__ void tmem_epilogue_coalesced_4w_fn(
    __nv_bfloat16* D, __nv_bfloat16* smem_out,
    uint32_t M, uint32_t N, uint32_t m_block, uint32_t n_block,
    uint32_t BM, uint32_t BN) {
    // Phase 1: TMEM -> SMEM
    // Each of the 128 threads owns one row (tid 0..127 -> row 0..127). Load 4
    // FP32 cols at a time from TMEM, convert to BF16, write to smem_out[tid*BN+col].
    for (uint32_t col = 0; col < BN; col += 4) {
 uint32_t r0, r1, r2, r3;
 asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
: "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(col));
 asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
 uint32_t base = threadIdx.x * BN + col;
 smem_out[base + 0] = __float2bfloat16(__uint_as_float(r0));
 smem_out[base + 1] = __float2bfloat16(__uint_as_float(r1));
 smem_out[base + 2] = __float2bfloat16(__uint_as_float(r2));
 smem_out[base + 3] = __float2bfloat16(__uint_as_float(r3));
    }
    __syncthreads();
    // Phase 2: SMEM -> Global (coalesced vectorized 8-byte writes)
    // REQUIRES 4 warps: each step processes 4 rows (one per warp). row = step*4 + warp_id.
    // Each warp: 32 lanes write 4 BF16 (8 bytes) each, covering 32*4=128 cols per row.
    uint32_t warp_id = threadIdx.x / 32;
    uint32_t lane_id = threadIdx.x % 32;
    uint32_t num_steps = (BM + 3) / 4;
    for (uint32_t step = 0; step < num_steps; ++step) {
 uint32_t row = step * 4 + warp_id;
 if (row >= BM) continue;
 uint32_t global_row = m_block * BM + row;
 uint32_t col_start = lane_id * 4;
 uint32_t global_col = n_block * BN + col_start;
 if (global_row < M && global_col + 3 < N) {
     uint2 data = *reinterpret_cast<uint2*>(&smem_out[row * BN + col_start]);
     *reinterpret_cast<uint2*>(D + (uint64_t)global_row * N + global_col) = data;
 }
    }
}

/*

Waits for the completion of all prior asynchronous `tcgen05.ld` / `tcgen05.st` instructions.

```
tcgen05.wait_operation.sync.aligned;
.wait_operation = { .wait::ld, .wait::st }
```
Instruction `tcgen05.wait::ld`/`tcgen05.wait::st` causes the executing thread to block until all prior `tcgen05.ld`/`tcgen05.st` operations issued by the executing thread have completed.
The mandatory `.sync` and `.aligned` qualifiers have the same semantics as described in `tcgen05.ld` / `tcgen05.st`.

Examples:
```ptx
Example 1:

tcgen05.ld.sync.aligned.32x32b.x2.b32     {r0, r1}, [taddr0];

// Prevents subsequent tcgen05.mma from racing ahead of the tcgen05.ld

tcgen05.wait::ld.sync.aligned;

tcgen05.mma.cta_group::1.kind::f16   [taddr0],  a-desc,  b-desc, idesc, p;
```
*/

__device__ __forceinline__ void tmem_load_fence_fn() {
    // Fence for TMEM loads (tcgen05.wait::ld).
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

/*

Specialized fence for the asynchronous tcgen05 operations.

```
tcgen05.fence::before_thread_sync ;
tcgen05.fence::after_thread_sync  ;
```

The instruction `tcgen05.fence::before_thread_sync` (`tcgen05.fence::after_thread_sync`) orders all the prior (subsequent) asynchronous `tcgen05` operations with respect to the subsequent (prior) `tcgen05` and the execution
ordering operations.

The `tcgen05.fence::*` instructions compose with execution ordering instructions across a thread scope and provide ordering between `tcgen05` instructions across the same scope.

The `tcgen05.fence::before_thread_sync` (`tcgen05.fence::after_thread_sync`) instructions behave as code motion fence for prior (subsequent) `tcgen05` instructions as they cannot be hoisted across. 

Examples:
```ptx
// Producer thread:

tcgen05.cp.cta_group::1.128x256b  [taddr0], sdesc0; // Initiates an asynchronous copy operation from shared memory to the Tensor Memory.

tcgen05.fence::before_thread_sync;
st.relaxed.b32 [flag], 1;

// Consumer thread:

loop:
ld.relaxed.b32 r, [flag];
setp.eq.u32 p, r, 1;
@!p bra loop;

tcgen05.fence::after_thread_sync;
tcgen05.mma.cta_group.kind   [taddr0], adesc, bdesc, idesc, p;
```
*/


__device__ __forceinline__ void tcgen05_fence_after_fn() {
    // tcgen05 fence after thread sync.
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_before_fn() {
    // tcgen05 fence before thread sync.
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

/*

Perform the 5 th generation of matrix multiply and accumulate operation.

```
tcgen05.mma.cta_group.kind   [d-tmem],  a-desc,  b-desc, idesc,
  { disable-output-lane }, enable-input-d {, scale-input-d};
tcgen05.mma.cta_group.kind   [d-tmem], [a-tmem], b-desc, idesc,
  { disable-output-lane }, enable-input-d {, scale-input-d};
.kind      = { .kind::f16, .kind::tf32, .kind::f8f6f4 }
.cta_group = { .cta_group::1, .cta_group::2 }
```

Instruction `tcgen05.mma` is an asynchronous instruction which initiates an *MxNxK* matrix
multiply and accumulate operation, `D = A*B+D` where the `A` matrix is *MxK* , the `B` matrix is *KxN* , and the `D` matrix is *MxN* .

The operation of the form `D = A*B` is issued when the input predicate argument `enable-input-d` is false.

The 32-bit register operand `idesc` is the instruction descriptor as described
in [Instruction descriptor](#tcgen05-instruction-descriptor) , specifies
the shapes, exact types, sparsity and other details of the input matrices,
output matrix and the matrix multiply and accumulate operation.

The qualifier `.cta_group::1` specifies that the matrix multiply and
accumulate operation is performed on the Tensor Memory of the executing thread's CTA only. The qualifier
`.cta_group::2` specifies that the matrix multiply and accumulate operation is performed on the
Tensor Memory of the executing thread's CTA and its peer CTA.

The instruction `tcgen05.mma` has single thread semantics, unlike the collective
instructions `mma.sync` or `wgmma.mma_async` . So, a single thread issuing the `tcgen05.mma` will result in the initiation of the whole matrix multiply and
accumulate operation. Refer to the section [Issue Granularity](#tcgen05-issue-granularity).

The qualifier `.kind` specifies the general kind of the element types of the multiplicand
matrices. The exact types of the elements of the input and output matrices for each MMA-kind
are specified in the [Instruction descriptor](#tcgen05-instruction-descriptor) .

The address operand `d-tmem` specifies the address of the destination and the accumulation
matrix `D` in the Tensor Memory . The address operand `a-tmem` specifies the address of the matrix `A` in the Tensor Memory.

The 64-bit register operand `a-desc` and `b-desc` are the matrix descriptors which
represent the matrices `A` and `B` in shared memory respectively. The format of the
matrix descriptor is described in [Matrix Descriptors](#tcgen05-matrix-descriptors) .

Supported shapes:
| .kind::* | CTA Group | dtype | atype/btype | Shapes supported (M×N×K) |
|----------|-----------|-------|-------------|---------------------------|
| .kind::f16 | 1 | .f32 | .f16, .bf16 | 64xNxK, 128xNxK, N = {8, 16, 24, …, 256} with steps of 8, K = 16|
| .kind::f16 | 2 | .f32 | .f16, .bf16 | 128xNxK, 256xNxK, N = {16, 32, … 256} steps of 16, K = 16|

How `cta_group::2` UMMA really works:
```
CTA0 loads: A[m0:m0+m_block, :], B[n:n+n_block // 2, :]    CTA1 loads: A[m1:m1+m_block, :], B[n+n_block // 2:n+n_block, :]
      ↓ UMMA cta_group::2 ↓
SM0 TMEM = A[m0:m0+m_block, :] × B[n:n+n_block, :] (tile 0 result)      SM1 TMEM = A[m1:m1+m_block, :] × B[n:n+n_block, :] (tile 1 result)
```
Under `.cta_group::2` CTA0 and CTA1 has asymmetric roles. Both issue TMA loads into their own SMEM but CTA0 holds the barrier. The UMMA instruction
is issued by CTA0 only. After the UMMA, each CTA reads its own SM's TMEM and stores to its own tile's output
*/

__device__ __forceinline__ void umma_f16_cg2_fn(
    uint32_t tmem_c, uint64_t desc_a, uint64_t desc_b,
    uint32_t idesc, uint32_t accum) {
    // SM100 UMMA instruction: cta_group::2, kind::f16 (BF16×BF16→FP32 or FP16xFP16→FP32). accum=0 clears accumulator, accum=1 accumulates.
    // Each MMA only contracts K=16. The TMA descriptors can be set up for larger K, so the caller needs to issue multiple MMA instructions and manage the accumulation across them.
    // Also, MN-Major descriptor under 128B swizzled layouts works for m (or n) = 64 at the largest. m (or n) > 64 requires iterating with ptr offsets
    asm volatile(
        "{\n.reg .pred p;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum));
}

/*

Makes the mbarrier object track the completion of all prior async-tcgen05 operations initiated
by the executing thread.

```
tcgen05.commit.cta_group.completion_mechanism{.shared::cluster}{.multicast}.b64 [mbar] {, ctaMask};
.completion_mechanism = { .mbarrier::arrive::one }
.cta_group     = { .cta_group::1, .cta_group::2 }
.multicast     = { .multicast::cluster }
```

Single-CTA completion:

```ptx
tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [mbar];
```

For `tcgen05.commit`, the explicit shared-memory state-space qualifier is
`.shared::cluster`, including with `cta_group::1`. `.shared::cta` is invalid.
The CTA-group qualifier and address-space qualifier serve different purposes.

The instruction `tcgen05.commit` is an asynchronous instruction which makes the mbarrier object,
specified by the address operand `mbar` , track the completion of all the prior asynchronous `tcgen05` operations, as listed in [mbarrier based completion mechanism](#tcgen05-memory-consistency-model-mbarrier-completion) ,
initiated by the executing thread. Upon the completion of the tracked asynchronous `tcgen05` operations, the signal specified by the `.completion_mechanism` is triggered by the system on the mbarrier object.

This instruction accesses its `mbarrier` operand using generic-proxy.

The instruction `tcgen05.commit.cta_group::2` tracks for the completion of all prior asynchronous `tcgen05` operations with `.cta_group::2` issued by the current thread.

All `tcgen05` instructions within a kernel must specify the same value for the `.cta_group` qualifier.

The qualifier `.mbarrier::arrive::one` indicates that upon the completion of the prior
asynchronous `tcgen05` operation issued by the current thread, an arrive-on operation, with
the count argument of 1, is signaled on the mbarrier object. The scope of the arrive-on operation
is the cluster scope.

The optional qualifier `.multicast::cluster` allows signaling on the mbarrier objects of multiple
CTAs in the cluster. Operand `ctaMask` specifies the CTAs in the cluster such that each bit
position in the 16-bit `ctaMask` operand corresponds to the `%cluster_ctarank` of the destination
CTA. The mbarrier signal is multicast to the same offset as `mbar` in the shared memory of each destination CTA.

*/

__device__ __forceinline__ void umma_commit_2sm_fn(uint64_t* bar) {
    // UMMA commit with cta_group::2 multicast barrier arrive.
    uint32_t a = (uint32_t)__cvta_generic_to_shared(&bar[0]);
    asm volatile(
        "tcgen05.commit.cta_group::2"
        ".mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"
        " [%0], %1;"
        :: "r"(a), "h"((uint16_t)0x3)); // It hardcodes ctaMask=0x3 (CTAs 0 and 1 only). This works only for cluster_size=2.
}

// This SWIZZLE_128B helper leaves the matrix base offset (bits [51:49]) zero.
// It requires the swizzle pattern to start on a 1024-byte boundary;
// 128-byte alignment alone is insufficient. For other pattern starts, set
// bits [51:49] to (pattern_start_addr >> 7) & 7 before using the descriptor.
// pattern_start_addr is the swizzle pattern's shared-memory byte address,
// not an arbitrary interior submatrix pointer.
__device__ __forceinline__ uint64_t make_smem_desc_sm100_fn(void* smem_ptr, uint32_t lbo, uint32_t sbo) {
    // Build SM100 UMMA SMEM descriptor (version=1, SWIZZLE_128B).
    uint64_t d = 0;
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    d |= (uint64_t)(addr & 0x3FFFF) >> 4;
    d |= (uint64_t)((lbo & 0x3FFFF) >> 4) << 16; // LBO is stored in bits [29:16]
    d |= (uint64_t)((sbo & 0x3FFFF) >> 4) << 32; // Another pattern is to set SBO=0 with K-walked manually via the base address
    d |= (uint64_t)1 << 46;   // version = 1 (SM100)
    d |= (uint64_t)2 << 61;   // layout_type = SWIZZLE_128B
    return d;
}

__device__ __forceinline__ uint32_t make_instr_desc_fn(uint32_t M, uint32_t N) {
    // Build SM100 UMMA instruction descriptor (BF16×BF16→FP32, K-major for A and B).
    uint32_t d = 0;
    d |= (1u << 4);    // c_format = FP32
    d |= (1u << 7);    // a_format = BF16
    d |= (1u << 10);   // b_format = BF16
    d |= (0u << 15);   // a_major = 0 (A is K-Major), 1 (A is M-Major)
    d |= (0u << 16);   // b_major = 0 (B is K-Major), 1 (B is N-Major)
    d |= ((N / 8) << 17);     // n_dim. For cta_group::2, N should be the combined dimension (BN_per_cta × 2).
    d |= ((M / 16) << 24);    // m_dim. For cta_group::2, M should be the combined dimension (BM_per_cta × 2).
    return d;
}

/*
Block-scaled instruction descriptor (32-bit):
| bits    | field          | value used here |
|---------|----------------|-----------------|
| [0, 2)  | sparse id2     | 0 |
| [2, 3)  | sparse flag    | 0 = dense |
| [4, 6)  | b_sf_id        | which SF byte (0..3) of the B SF cells |
| [7, 10) | a_format       | 0 = E4M3, 1 = E5M2 |
| [10,13) | b_format       | 0 = E4M3, 1 = E5M2 |
| [13,14) | a_negate       | 0 |
| [14,15) | b_negate       | 0 |
| [15,16) | a_major        | 0 = K-major |
| [16,17) | b_major        | 0 = K-major |
| [17,23) | n_dim = N >> 3 | |
| [23,24) | scale_format   | 1 = UE8M0 (0 = UE4M3) |
| [24,29) | m_dim = M >> 4 | |
| [29,31) | a_sf_id        | which SF byte (0..3) of the A SF cells |

DO NOT reuse make_instr_desc_fn (the kind::f16 descriptor above): its bit 4 (c_format = FP32) lands on b_sf_id here and its bits 7/10
(a/b_format = BF16 = 1) mean E5M2 here, so the MMA silently computes with the wrong SF byte and the wrong FP8 type.
For cta_group::2 pass the combined M (256) and N, as for umma_f16_cg2_fn.
*/
__host__ __device__ __forceinline__ constexpr uint32_t make_instr_desc_mxf8_fn(uint32_t M, uint32_t N,
                                                                              uint32_t sfa_id, uint32_t sfb_id) {
    // E4M3 x E4M3 -> FP32, both K-major, UE8M0 scale factors.
    return ((sfb_id & 3u) << 4)      // b_sf_id
         | (0u << 7)                 // a_format = E4M3
         | (0u << 10)                // b_format = E4M3
         | (0u << 15)                // a_major = K
         | (0u << 16)                // b_major = K
         | ((N >> 3) << 17)          // n_dim
         | (1u << 23)                // scale_format = UE8M0
         | ((M >> 4) << 24)          // m_dim
         | ((sfa_id & 3u) << 29);    // a_sf_id
}

__device__ __forceinline__ void umma_mxf8_block_scale_fn(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                                         uint32_t tmem_sfa, uint32_t tmem_sfb, uint32_t accum) {
    // cta_group::1 block-scaled FP8 MMA, K = 32. accum = 0 overwrites D, 1 accumulates.
    // tmem_sfa / tmem_sfb: TMEM addresses (column, lane 0) of the SF tiles written by utccp_4x32dp128bit_fn.
    asm volatile(
        "{\n.reg .pred p;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum), "r"(tmem_sfa), "r"(tmem_sfb));
}

__device__ __forceinline__ void umma_mxf8_block_scale_cg2_fn(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                                             uint32_t tmem_sfa, uint32_t tmem_sfb, uint32_t accum) {
    // cta_group::2 variant (issued by the leader CTA only, like umma_f16_cg2_fn).
    asm volatile(
        "{\n.reg .pred p;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n}\n"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum), "r"(tmem_sfa), "r"(tmem_sfb));
}

/*
cta_group::1 versions of tmem_alloc_fn / tmem_dealloc_fn / umma_commit_2sm_fn above (which hard-code cta_group::2).
All tcgen05 instructions in a kernel must use the same .cta_group, so a 1-CTA kernel must use these together with
umma_mxf8_block_scale_fn and utccp_4x32dp128bit_fn.

tcgen05.alloc writes the allocated TMEM base address into shared memory; it is not necessarily column 0. Add it to
every column you address. A TMEM address is (lane << 16) | column. nCols must be a power of two in [32, 512].
*/
__device__ __forceinline__ void tmem_alloc_cg1_fn(uint32_t* dst_smem, uint32_t ncols) {
    // Executed by one full warp.
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"((uint32_t)__cvta_generic_to_shared(dst_smem)), "r"(ncols));
}

__device__ __forceinline__ void tmem_relinquish_alloc_permit_cg1_fn() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}

__device__ __forceinline__ void tmem_dealloc_cg1_fn(uint32_t taddr, uint32_t ncols) {
    // Executed by one full warp, after all MMAs and TMEM loads have completed.
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(taddr), "r"(ncols));
}

__device__ __forceinline__ void umma_commit_cg1_fn(uint64_t* bar) {
    // Arrive (count 1) on bar when all prior tcgen05 operations of this thread (MMA, cp) have completed.
    // .shared::cluster is required even for cta_group::1.
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
}

/*
Scale factors in Tensor Memory: shared memory -> TMEM with tcgen05.cp (UTCCP)

```
tcgen05.cp.cta_group::1.32x128b.warpx4 [taddr], s-desc;
```
copies a 32-row x 128-bit (16 B) shared-memory tile into Tensor Memory and replicates it into the four 32-lane quarters
(lanes 0-31, 32-63, 64-95, 96-127): 4 TMEM columns x 128 lanes. It is asynchronous, issued by one thread, ordered before
later tcgen05.mma instructions of the same thread, and tracked by tcgen05.commit.

Recipe for one SF tile of 128 rows (rows = M rows of A or N rows of B; one 32-bit cell per row = 4 packed UE8M0 bytes):
1. TMA the 128 packed int32 SFs of the tile into shared memory, contiguous in the row (MN) direction:
   smem[r] = SF word of row r, r = 0..127 (a TMA box of {128 rows, 1 packed column}, no swizzle).
2. Transpose them in place with one warp (sf_utccp_transpose_warp_fn) into 32 rows of 16 B:
   row l = { smem[l], smem[l + 32], smem[l + 64], smem[l + 96] },   l = 0..31.
3. fence.proxy.async.shared::cta: the transpose is a generic-proxy write and
   tcgen05.cp reads through the async proxy. Then synchronize with the MMA-issuing thread (barrier or mbarrier).
4. MMA thread: tcgen05_fence_after_fn(); utccp_4x32dp128bit_fn(tmem_sf_col, make_sf_smem_desc_fn(smem)).
   One copy fills 4 consecutive TMEM columns starting at tmem_sf_col.
5. Pass tmem_sf_col as [sfa-tmem] / [sfb-tmem] to umma_mxf8_block_scale_fn with sf_id = k_block % 4.
For tiles with more than 128 rows (e.g. BLOCK_N = 256), repeat steps 2 and 4 per 128-row chunk, using columns
tmem_sf_col + 4 * chunk. The MMA takes the base column of the whole tile.

TMEM column budget per accumulator stage: BLOCK_N (FP32 accumulator) + 4 * ceil(BLOCK_M / 128) (SFA) + 4 * ceil(BLOCK_N / 128)
(SFB), rounded up to a power of two for tcgen05.alloc. Example: 128 x 128 tile -> 128 + 4 + 4 = 136 -> allocate 256.
Do not overwrite an SF tile with tcgen05.cp while earlier MMAs that read it may still be in flight: wait for their
tcgen05.commit, or double-buffer the SF columns.
*/

__device__ __forceinline__ uint64_t make_sf_smem_desc_fn(const void* smem_ptr) {
    // SM100 shared-memory descriptor for the tcgen05.cp source: SWIZZLE_NONE, 8 x 16 B core matrices,
    // SBO = 8 rows * 16 B = 128 B, LBO = 0 (only one 16-B atom along K), version = 1, layout = SWIZZLE_NONE (0).
    uint64_t d = 0;
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    d |= (uint64_t)((addr & 0x3FFFF) >> 4);            // start address, bits [0,14)
    d |= (uint64_t)((128u & 0x3FFFF) >> 4) << 32;      // SBO, bits [32,46)
    d |= (uint64_t)1 << 46;                            // version = 1 (SM100)
    return d;                                          // LBO = 0, base offset = 0, layout_type (bits [61,64)) = 0
}

__device__ __forceinline__ void sf_utccp_transpose_warp_fn(uint32_t* smem_sf128, uint32_t lane) {
    // One warp: 128 row-contiguous 32-bit SF words -> 32 rows x 16 B, row l = {w[l], w[l+32], w[l+64], w[l+96]}.
    // smem_sf128 must be 16-B aligned. Follow with fence_async_shared_fn() before the tcgen05.cp that reads it.
    uint32_t v0 = smem_sf128[lane], v1 = smem_sf128[lane + 32], v2 = smem_sf128[lane + 64], v3 = smem_sf128[lane + 96];
    __syncwarp();
    reinterpret_cast<uint4*>(smem_sf128)[lane] = make_uint4(v0, v1, v2, v3);
    __syncwarp();
}

__device__ __forceinline__ void utccp_4x32dp128bit_fn(uint32_t tmem_col, uint64_t sf_desc) {
    // cta_group::1 UTCCP: 32 rows x 128 bit from shared memory -> 4 TMEM columns, replicated to all 4 lane quarters.
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_col), "l"(sf_desc));
}

__device__ __forceinline__ void utccp_4x32dp128bit_cg2_fn(uint32_t tmem_col, uint64_t sf_desc) {
    // cta_group::2 variant: same copy into the Tensor Memory of both CTAs of the pair.
    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(tmem_col), "l"(sf_desc));
}

/*
Minimal 1-CTA main loop for a 128 x 128 output tile with gran_k = 128 SFs (BLOCK_K = 128, K-major A/B in 128B-swizzled smem,
SF words packed 4 k-blocks per int32). Single stage for clarity; real kernels pipeline TMA/MMA over several stages.

    // tmem_base from tmem_alloc_cg1_fn(..., 256); accumulator at column 0, SFA at 128, SFB at 132
    for (uint32_t kb = 0; kb < K / 128; ++kb) {
        // TMA A/B tiles (and, when kb % 4 == 0, the SFA/SFB words of column kb / 4), wait on the TMA mbarrier
        if (kb % 4 == 0) {   // one warp; then fence_async_shared_fn() and __syncthreads()
            sf_utccp_transpose_warp_fn(smem_sfa, lane);
            sf_utccp_transpose_warp_fn(smem_sfb, lane);
        }
        if (threadIdx.x == 0) {
            tcgen05_fence_after_fn();
            if (kb % 4 == 0) {
                utccp_4x32dp128bit_fn(tmem_base + 128, make_sf_smem_desc_fn(smem_sfa));
                utccp_4x32dp128bit_fn(tmem_base + 132, make_sf_smem_desc_fn(smem_sfb));
            }
            const uint32_t idesc = make_instr_desc_mxf8_fn(128, 128, kb % 4, kb % 4);
            for (uint32_t k = 0; k < 4; ++k)   // 4 x K = 32; descriptor start address advances 32 B (>> 4 = 2)
                umma_mxf8_block_scale_fn(tmem_base, desc_a + 2 * k, desc_b + 2 * k, idesc,
                                         tmem_base + 128, tmem_base + 132, (kb | k) != 0);
            umma_commit_cg1_fn(mma_bar);
        }
        mbarrier_wait_fn(mma_bar, kb & 1);   // smem and SF columns can be reused after this
    }
    tcgen05_fence_after_fn();
    // Epilogue as for bf16 (tcgen05.ld above): warp w reads lanes 32w..32w+31, address tmem_base | ((32 * w) << 16) | col.
*/
