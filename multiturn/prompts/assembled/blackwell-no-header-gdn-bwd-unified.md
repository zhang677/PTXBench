#### [9.7.9.25. Data Movement and Conversion Instructions: Asynchronous copy](#data-movement-and-conversion-instructions-asynchronous-copy)

An asynchronous copy operation performs the underlying operation asynchronously in the background,
thus allowing the issuing threads to perform subsequent tasks.

An asynchronous copy operation can be a *bulk* operation that operates on a large amount of data, or
a *non-bulk* operation that operates on smaller sized data. The amount of data handled by a bulk
asynchronous operation must be a multiple of 16 bytes.

An asynchronous copy operation typically includes the following sequence:

- Optionally, reading from the tensormap.
- Reading data from the source location(s).
- Writing data to the destination location(s).
- Writes being made visible to the executing thread or other threads.

##### [9.7.9.25.1. Completion Mechanisms for Asynchronous Copy Operations](#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms)

A thread must explicitly wait for the completion of an asynchronous copy operation in order to
access the result of the operation. Once an asynchronous copy operation is initiated, modifying the
source memory location or tensor descriptor or reading from the destination memory location before
the asynchronous operation completes, exhibits undefined behavior.

This section describes two asynchronous copy operation completion mechanisms supported in PTX:

Async-group mechanism and mbarrier-based mechanism.

Asynchronous operations may be tracked by either of the completion mechanisms or both mechanisms.

The tracking mechanism is instruction/instruction-variant specific.

###### [9.7.9.25.1.1. Async-group mechanism](#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms-async-group)

When using the async-group completion mechanism, the issuing thread specifies a group of
asynchronous operations, called *async-group* , using a *commit* operation and tracks the completion
of this group using a *wait* operation. The thread issuing the asynchronous operation must create
separate *async-groups* for bulk and non-bulk asynchronous operations.

A *commit* operation creates a per-thread *async-group* containing all prior asynchronous operations
tracked by *async-group* completion and initiated by the executing thread but none of the asynchronous
operations following the commit operation. A committed asynchronous operation belongs to a single *async-group* .

When an *async-group* completes, all the asynchronous operations belonging to that group are
complete and the executing thread that initiated the asynchronous operations can read the result of
the asynchronous operations. All *async-groups* committed by an executing thread always complete in
the order in which they were committed. There is no ordering between asynchronous operations within
an *async-group* .

A typical pattern of using *async-group* as the completion mechanism is as follows:

- Initiate the asynchronous operations.
- Group the asynchronous operations into an *async-group* using a *commit* operation.
- Wait for the completion of the async-group using the wait operation.
- Once the *async-group* completes, access the results of all asynchronous operations in that *async-group* .

###### [9.7.9.25.1.2. Mbarrier-based mechanism](#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms-mbarrier)

A thread can track the completion of one or more asynchronous operations using the current phase of
an *mbarrier object* . When the current phase of the *mbarrier object* is complete, it implies that
all asynchronous operations tracked by this phase are complete, and all threads participating in
that *mbarrier object* can access the result of the asynchronous operations.

The *mbarrier object* to be used for tracking the completion of an asynchronous operation can be
either specified along with the asynchronous operation as part of its syntax, or as a separate
operation. For a bulk asynchronous operation, the *mbarrier object* must be specified in the
asynchronous operation, whereas for non-bulk operations, it can be specified after the asynchronous
operation.

A typical pattern of using mbarrier-based completion mechanism is as follows:

- Initiate the asynchronous operations.
- Set up an *mbarrier object* to track the asynchronous operations in its current phase, either as part of the asynchronous operation or as a separate operation.
- Wait for the *mbarrier object* to complete its current phase using `mbarrier.test_wait` or `mbarrier.try_wait` .
- Once the `mbarrier.test_wait` or `mbarrier.try_wait` operation returns `True` , access the results of the asynchronous operations tracked by the *mbarrier object* .

##### [9.7.9.25.2. Async Proxy](#async-proxy)

The `cp{.reduce}.async.bulk` operations are performed in the *asynchronous proxy* (or *async proxy*).

Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the *async proxy* , `fence.proxy.async` should be used to synchronize memory between *generic proxy* and the *async proxy* .

The completion of a `cp{.reduce}.async.bulk` operation is followed by an implicit *generic-async* proxy fence. So the result of the asynchronous operation is made visible to the generic proxy as soon as its completion is observed.

*Async-group* OR *mbarrier-based* completion mechanism must be used to wait for the completion of the `cp{.reduce}.async.bulk` instructions.

#### [9.7.13.15. Parallel Synchronization and Communication Instructions: mbarrier](#parallel-synchronization-and-communication-instructions-mbarrier)

`mbarrier` is a barrier created in shared memory that supports :

- Synchronizing any subset of threads within a CTA
- One-way synchronization of threads across CTAs of a cluster. As noted in [mbarrier support with shared memory](#parallel-synchronization-and-communication-instructions-mbarrier-smem) , threads can perform only *arrive* operations but not *wait* on an mbarrier located in `shared::cluster` space.
- Waiting for completion of asynchronous memory operations initiated by a thread and making them visible to other threads.

An *mbarrier object* is an opaque object in memory which can be initialized and invalidated using :

- mbarrier.init
- mbarrier.inval
Operations supported on *mbarrier object* s are :

- mbarrier.expect\_tx
- mbarrier.complete\_tx
- mbarrier.arrive
- mbarrier.arrive\_drop
- mbarrier.test\_wait
- mbarrier.try\_wait
- mbarrier.pending\_count
- cp.async.mbarrier.arrive
Performing any *mbarrier* operation except `mbarrier.init` on an uninitialized *mbarrier object* results in undefined behavior.

Performing any *non-mbarrier* or `mbarrier.init` operations on an initialized *mbarrier object* results in undefined behavior.

Unlike `bar{.cta}` / `barrier{.cta}` instructions which can access a limited number of barriers per CTA, *mbarrier objects* are user defined and are only limited by the total shared memory size available.

*mbarrier* operations enable threads to perform useful work after the arrival at the *mbarrier* and before waiting for the *mbarrier* to complete.

##### [9.7.13.15.1. Size and alignment of mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-size-alignment)

An mbarrier object is an opaque object with the following type and alignment requirements :

| Type  |   Alignment (bytes) | Memory space    |
|--------------|---------------------|-----------------|
| ``` .b64 ``` |     8 | ``` .shared ``` |

##### [9.7.13.15.2. Contents of the mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-contents)

An opaque *mbarrier object* keeps track of the following information :

- Current phase of the *mbarrier object*
- Count of pending arrivals for the current phase of the *mbarrier object*
- Count of expected arrivals for the next phase of the *mbarrier object*
- Count of pending asynchronous memory operations (or transactions) tracked by the current phase of the *mbarrier object* . This is also referred to as *tx-count* .

An *mbarrier object* progresses through a sequence of phases where each phase is defined by threads
performing an expected number of [arrive-on](#parallel-synchronization-and-communication-instructions-mbarrier-arrive-on) operations.

The valid range of each of the counts is as shown below:

| Count name      | Minimum value   | Maximum value   |
|------------------------|-----------------|-----------------|
| Expected arrival count | 1 | 2 ^ 20  - 1      |
| Pending arrival count  | 0 | 2 ^ 20  - 1      |
| tx-count | -(2 ^ 20  - 1)   | 2 ^ 20  - 1      |

##### [9.7.13.15.3. Lifecycle of the mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-lifecycle)

The *mbarrier object* must be initialized prior to use.

An *mbarrier object* is used to synchronize threads and asynchronous memory operations.

An *mbarrier object* may be used to perform a sequence of such synchronizations.

An *mbarrier object* must be invalidated to repurpose its memory for any purpose,
including repurposing it for another mbarrier object.

##### [9.7.13.15.4. Phase of the mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-phase)

The phase of an *mbarrier object* is the number of times the *mbarrier object* has been used to
synchronize threads and
[asynchronous](#program-order-async-operations) operations. In each phase {0, 1, 2, ...}, threads perform in program order :

- [arrive-on](#parallel-synchronization-and-communication-instructions-mbarrier-arrive-on) operations to complete the current phase and
- *test\_wait* / *try\_wait* operations to check for the completion of the current phase.

An *mbarrier object* is automatically reinitialized upon completion of the current phase for
immediate use in the next phase. The current phase is incomplete and all prior phases are complete.

For each phase of the mbarrier object, at least one *test\_wait* or *try\_wait* operation must be
performed which returns
`True` for `waitComplete` before an [arrive-on](#parallel-synchronization-and-communication-instructions-mbarrier-arrive-on) operation
in the subsequent phase.

##### [9.7.13.15.5. Tracking asynchronous operations by the mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-tracking-async-operations)

Starting with the Hopper architecture ( `sm_9x` ), *mbarrier object* supports a new count, called *tx-count* , which is used for tracking the completion of asynchronous memory operations or transactions.

*tx-count* tracks the number of asynchronous transactions, in units specified by the asynchronous memory operation, that are outstanding and yet to be complete.

The *tx-count* of an *mbarrier object* must be set to the total amount of asynchronous memory
operations, in units as specified by the asynchronous operations, to be tracked by the current
phase. Upon completion of each of the asynchronous operations, the
[complete-tx](#parallel-synchronization-and-communication-instructions-mbarrier-complete-tx-operation) operation will be performed on the *mbarrier object* and thus progress the mbarrier towards the completion of the current phase.

###### [9.7.13.15.5.1. expect-tx operation](#parallel-synchronization-and-communication-instructions-mbarrier-expect-tx-operation)

The *expect-tx* operation, with an `expectCount` argument, increases the *tx-count* of an *mbarrier object* by the value specified by `expectCount` . This sets the current phase of the *mbarrier object* to expect and track the completion of additional asynchronous transactions.

###### [9.7.13.15.5.2. complete-tx operation](#parallel-synchronization-and-communication-instructions-mbarrier-complete-tx-operation)

The *complete-tx* operation, with an `completeCount` argument, on an *mbarrier object* consists of the following:
- mbarrier signaling:
Signals the completion of asynchronous transactions that were tracked by the current phase. As a result of this, *tx-count* is decremented by `completeCount` .
- mbarrier potentially completing the current phase:
If the current phase has been completed then the mbarrier transitions to the next phase. Refer to [Phase Completion of the mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion) for details on phase completion requirements and phase transition process.

##### [9.7.13.15.6. Phase Completion of the mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion)

The requirements for completion of the current phase are described below. Upon completion of the
current phase, the phase transitions to the subsequent phase as described below.

Current phase completion requirements
An *mbarrier object* completes the current phase when all of the following conditions are met:

- The count of the pending arrivals has reached zero.
- The *tx-count* has reached zero.

Phase transition
When an *mbarrier* object completes the current phase, the following actions are performed
atomically:

- The *mbarrier object* transitions to the next phase.
- The pending arrival count is reinitialized to the expected arrival count.

##### [9.7.13.15.7. Arrive-on operation on mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-arrive-on)

An *arrive-on* operation, with an optional *count* argument, on an *mbarrier object* consists of the following 2 steps :

- mbarrier signalling: Signals the arrival of the executing thread OR completion of the asynchronous instruction which signals the arrive-on operation initiated by the executing thread on the *mbarrier object* . As a result of this, the pending arrival count is decremented by *count* . If the *count* argument is not specified, then it defaults to 1.
- mbarrier potentially completing the current phase: If the current phase has been completed then the mbarrier transitions to the next phase. Refer to [Phase Completion of the mbarrier object](#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion) for details on phase completion requirements and phase transition process.

##### [9.7.13.15.8. mbarrier support with shared memory](#parallel-synchronization-and-communication-instructions-mbarrier-smem)

The following table summarizes the support of various mbarrier operations on *mbarrier objects* located at different shared memory locations:

| mbarrier operations   | ``` .shared::cta ```   | ``` .shared::cluster ``` |
|----|------------------------|---------------------------------|
| ``` mbarrier.arrive ```      | Supported| Supported, cannot return result |
| ``` mbarrier.expect_tx ```   | Supported| Supported  |
| ``` mbarrier.complete_tx ``` | Supported| Supported  |
| Other mbarrier operations    | Supported| Not supported     |

#### [9.7.16.1. Tensor Memory](#tensor-memory)

The 5 th generation TensorCore has dedicated on-chip memory that is specialized for use by TensorCore operations. This Tensor Memory is organized as a two-dimensional matrix where the horizontal rows are called lanes and the vertical columns are called columns.

On architecture `sm_100a` / `sm_100f` , the 5 th generation TensorCore's Tensor Memory has a two-dimensional structure of 512 columns and 128 rows per CTA, with each cell being 32-bits in size.

Restrictions on threads accessing the Tensor Memory via the load and store operations are specified in [Access restrictions](#tcgen05-tensor-memory-ld-st-access-restrictions) .

##### [9.7.16.1.1. Tensor Memory Addressing](#tensor-memory-addressing)

Tensor Memory addresses are 32-bit wide and specify two components.

1. Lane index
2. Column index
The layout is as follows:

| 31~16   | 15~0   |
|------------------------------|------------------------------|
| Lane index      | Column index    |

[Figure 182](#tensor-memory-layout) shows the view of the Tensor Memory Layout within CTA.

Figure 182 Tensor Memory Layout and Addressing
> ```
> Tensor Memory Layout and Addressing within CTA:
> 
>   Tensor Memory is organized as lanes × columns:
>   - 128 lanes (rows), indexed by lane index
>   - Each (lane, column) cell holds one 32-bit value
>   - At most 512 columns (2KB) per row
> 
>   Address format (32-bit):
>   ┌────────────────────┬────────────────────┐
>   │ Bits [31:16]       │ Bits [15:0]        │
>   │ Lane index         │ Column index       │
>   └────────────────────┴────────────────────┘
> ```

##### [9.7.16.1.2. Tensor Memory Allocation](#tensor-memory-allocation)

The Tensor Memory is dynamically allocated. The Tensor Memory must be allocated by a single warp in a CTA using the [Tensor Memory Allocation and Management Instructions](#tcgen05-memory-alloc-manage-instructions) .

The allocation and deallocation of [Tensor Memory](#tensor-memory) is performed in terms of columns. The unit of allocation is 32 columns and the number of columns being allocated must be a power of 2. When a column is allocated, all 128 lanes of the column are allocated.

All of the Tensor Memory that was allocated in a kernel, must be explicitly deallocated before the kernel exits.

#### [9.7.16.4. Matrix Descriptors](#tcgen05-matrix-descriptors)

##### [9.7.16.4.1. Shared memory descriptor](#tcgen05-shared-memory-descriptor)
The shared memory descriptor describes the properties of multiplicand matrix in shared memory including its location in the shared memory of the current *CTA* . It is a 64-bit value contained in a register with the following layout:

| Bit-field   |   Size in bits | Description |
|-------------|----------------|-------------------|
| 0-13 |   14 | matrix-descriptor-encode (Matrix start address)  |
| 16-29|   14 | matrix-descriptor-encode (Leading dimension byte offset relative(LBO)) |
| 32-45|   14 | matrix-descriptor-encode (Stride dimension byte offset (SBO))      |
| 46-48|    3 | Fixed constant value of 0b001   |
| 49-51|    3 | Matrix base offset|
| 52|    1 | Leading dimension stride mode: - 0: byte offset relative |
| 53-60|    8 | Fixed constant value of 0 |
| 61-63|    3 | Specifies the swizzling mode to be used:  0. No swizzling  1. 128-Byte with 32B atomic swizzling  2. 128-Byte swizzling  4. 64-Byte swizzling  6. 32-Byte swizzling  Note: Values 3, 5 and 7 are invalid |
where matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4

The value of base offset is 0 when the repeating pattern of the specified swizzling mode starts as per shown in the table below

| Swizzling mode   | Starting address of the repeating pattern   |
|------------------|---------------------------------------------|
| 128-Byte swizzle | 1024-Byte boundary     |
| 64-Byte swizzle  | 512-Byte boundary      |
| 32-Byte swizzle  | 256-Byte boundary      |

Otherwise, the base offset must be a non-zero value, computed using the following formula: `base offset = (pattern start addr >> 0x7) & 0x7`
The following must be 16-byte aligned:
1. Matrix start address
2. Leading dimension byte offset
3. Stride dimension byte offset

One Atom is a matrix with a MN-mode and a K-mode. A "row" is an array with the same index at MN-mode. A "column" is an array with with same index at K-mode.
The chunks lay out along the major mode, and the spans lay out along the minor mode. 8 spans along the minor mode form a "core matrix".

LBO and SBO are defined as follows for matrices whose element types are normalized to 128-bits. In the tcgen05 instruction descriptor, "No Transpose" means K-Major and "Transpose" means MN-Major.
[Leading dimension byte offset relative](LBO)

| Major-ness   | Case | Definition|
|--------------|------|-------------|
| K-Major      | No-Swizzling | offset from the first column to the second columns of the 8x2 tile in the 128-bit element type normalized matrix. |
| K-Major      | Swizzling | Not used, assumed to be 1. |
| MN-Major     | No-Swizzling | offset from the first 8 columns to the next 8 columns. |
| MN-Major     | Swizzling | offset from the first (swizzle-byte-size/16) rows to the next (swizzle-byte-size/16) rows.  |

[Stride dimension byte offset](SBO)

| Major-ness   | Case | Definition|
|--------------|------|--------|
| K-Major      | All | The offset from the first 8 rows to the next 8 rows.  |
| MN-Major     | No-Swizzling | offset from the first row to the next row. |
| MN-Major     | Swizzling | offset from the first 8 columns to the next 8 columns |


| Swizzling Mode	| Major-ness	| Atom Layout: MN-mode x K-mode |
|----------------|-------------------|---------------------------|
| 128B Swizzling with 32B atomicity | MN only | 128B x 4|
| 128B| MN| 128B × 8|
| 128B| K  | 8 × 128B|
| 64B | MN| 64B × 8 |
| 64B | K  | 8 × 64B |
| 32B | MN| 32B × 8 |
| 32B | K  | 8 × 32B |
| None| MN| 16B × 8 |
| None| K  | 8 × 16B |

Below uses N as example, M is the same.
K-Major descriptor under 128B swizzled layouts
```
ATOM_MMODE_DIM = BLOCK_M;
ATOM_KMODE_DIM = 128 / sizeof(nv_bfloat16) = 64; // Span size = 128B
SBO = 8 * 128 = 1024; // 8 spans along M-mode (core matrix)
LBO = 1 # Not used, assumed to be 1.

```
MN-Major descriptor under 128B swizzled layouts
```
ATOM_KMODE_DIM = BLOCK_K;
ATOM_MMODE_DIM = 128 / sizeof(nv_bfloat16) = 64; // Span size = 128B
SBO = 128 * 8 = 1024; // 8 spans along K-mode (core matrix)
LBO = (ATOM_KMODE_DIM / 8) * SBO; // Remember each element in a row is 128bits (16B) when calculating LBO ("offset from the first (swizzle-byte-size/16) rows to the next (swizzle-byte-size/16) rows."), so LBO is essentially 128B x (# of spans lined up along K-mode). In other words, SBO x (# of core matrices lined up along K-mode)
```

K-Major descriptor under non-swizzled layout
```
ATOM_MMODE_DIM = BLOCK_M;
ATOM_KMODE_DIM = 16 / sizeof(nv_bfloat16) = 8; // Span size = 16B
SBO = 8 * 16 = 128; // 8 spans along M-mode
LBO = (ATOM_MMODE_DIM / 8) * SBO; // BLOCK_M spans along M-mode. Each 8 spans compose a core matrix; each core matrix has SBO bytes. There are ATOM_MMODE_DIM / 8U core matrices
```

MN-Major descriptor under non-swizzled layouts
ATOM_KMODE_DIM = BLOCK_K;
ATOM_MMODE_DIM = 16 / sizeof(nv_bfloat16) = 8; // Span size = 16B
LBO = 16 * 8 = 128; // 8 spans along K-mode
SBO = (ATOM_KMODE_DIM / 8) * LBO; // Switch LBO and SBO compared with the swizzle layouts

For cta_group::1, umma just takes in the atom described by {ATOM_KMODE_DIM, ATOM_MMODE_DIM} (K-major) or {ATOM_MMODE_DIM, ATOM_KMODE_DIM} (MN-major), and does not loop over these dimensions.
For cta_group::2, umma takes in doubled atom dimensions, but the descriptor is the same for both CTAs as they have the same layout and access pattern, just different tiles.


##### [9.7.16.4.2. Instruction descriptor](#tcgen05-instruction-descriptor)

The instruction descriptor describes the shapes, types and other details of all the matrices and the matrix-multiplication-and-accumulation operation. It is a 32-bit value in registers and the exact layout is dependent on the MMA-Kind:

<table>
  <caption>
    Table 42. Instruction descriptor format for
    <code>.kind::tf32</code>, <code>.kind::f16</code>,
    <code>.kind::f8f6f4</code>, and <code>.kind::i8</code>
  </caption>

  <thead>
    <tr>
      <th rowspan="2">Bits</th>
      <th rowspan="2">Size (bits)</th>
      <th rowspan="2">Description</th>
      <th colspan="4">Values</th>
    </tr>
    <tr>
      <th><code>.kind::tf32</code></th>
      <th><code>.kind::f16</code></th>
      <th><code>.kind::f8f6f4</code></th>
      <th><code>.kind::i8</code></th>
    </tr>
  </thead>

  <tbody>
    <tr>
      <td>0-1</td>
      <td>2</td>
      <td>
        <a href="#tcgen05-sparse-matrices-sparsity-selector">Sparsity selector</a>,
        if Sparsity is enabled
      </td>
      <td colspan="4">0-3</td>
    </tr>

    <tr>
      <td>2</td>
      <td>1</td>
      <td>Sparsity</td>
      <td colspan="4">
        Dense = 0<br>
        Sparse = 1
      </td>
    </tr>

    <tr>
      <td>3</td>
      <td>1</td>
      <td>Saturate for integer types</td>
      <td colspan="3">0 (NA)</td>
      <td>
        No Saturate = 0<br>
        Saturate = 1
      </td>
    </tr>

    <tr>
      <td>4-5</td>
      <td>2</td>
      <td>dtype (Matrix D type)</td>
      <td>F32 = 1</td>
      <td colspan="2">
        F16 = 0<br>
        F32 = 1
      </td>
      <td>S32 = 2</td>
    </tr>

    <tr>
      <td>6</td>
      <td>1</td>
      <td>Reserved</td>
      <td colspan="4">0</td>
    </tr>

    <tr>
      <td>7-9</td>
      <td>3</td>
      <td>atype (Matrix A type)</td>
      <td rowspan="2">TF32 = 2</td>
      <td rowspan="2">
        F16 = 0<br>
        BF16 = 1
      </td>
      <td rowspan="2">
        E4M3 = 0<br>
        E5M2 = 1<br>
        E2M3 = 3<br>
        E3M2 = 4<br>
        E2M1 = 5
      </td>
      <td rowspan="2">
        Unsigned 8b = 0<br>
        Signed 8b = 1
      </td>
    </tr>

    <tr>
      <td>10-12</td>
      <td>3</td>
      <td>btype (Matrix B type)</td>
    </tr>

    <tr>
      <td>13</td>
      <td>1</td>
      <td>Negate A Matrix</td>
      <td rowspan="2" colspan="3">
        No Negate = 0<br>
        Negate = 1
      </td>
      <td rowspan="2">No Negate = 0</td>
    </tr>

    <tr>
      <td>14</td>
      <td>1</td>
      <td>Negate B Matrix</td>
    </tr>

    <tr>
      <td>15</td>
      <td>1</td>
      <td>Transpose A Matrix</td>
      <td rowspan="2" colspan="4">
        No Transpose = 0<br>
        Transpose = 1
      </td>
    </tr>

    <tr>
      <td>16</td>
      <td>1</td>
      <td>Transpose B Matrix</td>
    </tr>

    <tr>
      <td>17-22</td>
      <td>6</td>
      <td>N, Dimension of Matrix B (3 LSBs not included)</td>
      <td colspan="4">N &gt;&gt; 3</td>
    </tr>

    <tr>
      <td>23</td>
      <td>1</td>
      <td>Reserved</td>
      <td colspan="4">0</td>
    </tr>

    <tr>
      <td>24-28</td>
      <td>5</td>
      <td>M, Dimension of Matrix A (4 LSBs not included)</td>
      <td colspan="4">M &gt;&gt; 4</td>
    </tr>

    <tr>
      <td>29</td>
      <td>1</td>
      <td>Reserved</td>
      <td colspan="4">0</td>
    </tr>

    <tr>
      <td>30-31</td>
      <td>2</td>
      <td>
        Maximum shift while attempting B matrix-reuse in <code>.ws</code>
      </td>
      <td colspan="4">
        no shift = 0<br>
        maximum shift of 8 = 1<br>
        maximum shift of 16 = 2<br>
        maximum shift of 32 = 3
      </td>
    </tr>
  </tbody>
</table>

For .kind::tf32, the transpose operations on matrices A and B are supported only with 128B swizzling mode with 32B swizzle-atomicity.

For all other MMA-Kinds, the transpose operations on matrices A and B are not supported on 128B swizzling mode with 32B swizzle-atomicity.

#### [9.7.16.5. Issue Granularity](#tcgen05-issue-granularity)

Each of the `tcgen05` operation has different requirements for the number of
threads/warps that needs to issue them.

The following table lists the execution granularity requirements of each of the `tcgen05` operation:

| tcgen05 operation | .cta_group   | Issue Granularity        |
|-------------------|--------------|-------------------------|
| ``` . mma , . cp , . shift , . commit ```  | ::1| An issue from a single thread in the current CTA would initiate the base operation.   |
|   | ::2| Issue from a single thread from the  [CTA-Pair](#tcgen05-cta-pair)  would initiate  the base operation.  When the current CTA issues the operation, the peer  CTA should be active and should not have exited. |
| ``` . alloc , . dealloc , . relinquish_alloc_permit ``` | ::1| Issue from a single warp in the current CTA would initiate the allocation management instruction.      |
|   | ::2| Issue from two warps, one in each of the current CTA  and its  [Peer CTA](#tcgen05-peer-cta)  , in order to  collectively perform the operation, i.e., the first  warp to perform the operation could block until the  the second warp in the  [Peer CTA](#tcgen05-peer-cta)  also performs the operation (see examples below). |
| ``` . ld , . st , . wait :: { ld , st } ```| N/A| Issue from a warp in the current CTA can access only 1/4 of the Tensor Memory of the current CTA. So, a warpgroup is needed to access the entire Tensor Memory of the current CTA.   |
| ``` . fence ::* ```  | N/A| A thread needs to fence all its accesses to the tensor memory that it wants to order with other accesses to the tensor memory from other threads.      |

The following example shows that:

- Before attempting to deallocate Tensor Memory, it suffices to ensure that there are no concurrent Tensor Memory accesses from the [Peer CTA](#tcgen05-peer-cta) .
- Warps can immediately exit after deallocating Tensor Memory; no extra synchronization required.

| CTA0 Warp| CTA1 Warp|
|--------------|--------------|
| barrier.cluster.arrive; barrier.cluster.wait; tcgen05.dealloc.2cta.sync.aligned; exit; | barrier.cluster.arrive; barrier.cluster.wait; tcgen05.dealloc.2cta.sync.aligned; exit; |

This example uses a cluster barrier for illustration purposes but in practice other
synchronization mechanisms are often used.

The following example illustrates a scenario in which the program exhibits non-deterministic
behavior due to incorrect synchronizaton because
`.dealloc` may or may not block:

| CTA0 Warp| CTA1 Warp|
|--------------|--------------|
| barrier.cluster.arrive; barrier.cluster.wait; tcgen05.dealloc.2cta.sync.aligned; exit; | tcgen05.dealloc.2cta.sync.aligned; barrier.cluster.arrive; barrier.cluster.wait; exit; |

##### [9.7.16.5.1. CTA Pair](#tcgen05-cta-pair)

Any 2 CTAs within the cluster whose `%cluster_ctarank` differs by the last bit only
is said to form a CTA pair.

Within a CTA pair, the CTA whose last bit in the `%cluster_ctarank` is:

- 0 is termed the even numbered CTA within the CTA pair.
- 1 is termed as the odd numbered CTA within the CTA pair.

Most of the `tcgen05` operations can either execute at a single CTA level granularity OR
at a CTA pair level granularity. When a
`tcgen05` operation is performed at CTA pair
granularity, the Tensor Memory of both the CTAs within the CTA pair are accessed. The set
of threads that need to issue the
`tcgen05` operation is listed in the [Issue Granularity](#tcgen05-issue-granularity) .

##### [9.7.16.5.2. Peer CTA](#tcgen05-peer-cta)

The peer CTA of the odd CTA within the CTA pair is the even CTA in the same pair.

Similarly, the peer CTA of the even CTA within the CTA pair is the odd CTA in the same pair.

##### [9.7.16.2.3. Data Movement Shape](#tcgen05-data-movement-shape)

The data movement shape indicates the dimension of the data to be moved to or from the Tensor Memory. These shapes are described as a tuple `lane x size` where:

- `lane` indicates the number of rows in the Tensor Memory; and
- `size` indicates the amount of data, in units of bits (b), across the columns in the Tensor Memory.

The following shapes are supported by various tcgen05 operations:

| Shape      | tcgen05.<op>   |
|-----------------------------|-----------------------------|
| ``` .16x64b ```  ,  ``` .16x128b ```  ,  ``` .16x256b ```  ,  ``` .16x32bx2 ```  ,  ``` .32x32b ```   | ``` .ld ```  /  ``` .st ``` |
| ``` .4x256b ```  ,  ``` .32x128b ```  ,  ``` .64x128b ```  ,  ``` .128x256b ```  ,  ``` .128x128b ``` | ``` .cp ```    |
| ``` .31x256b ```  (implicit)    | ``` .shift ``` |

###### [9.7.16.6.2.1. Implicitly pipelined tcgen05 Instructions](#tcgen05-memory-consistency-model-pipelined-instructions-implicit)

Instructions `tcgen05.commit` and `tcgen05.wait` are implicitly pipelined with respect
to previously issued `tcgen05.{mma,cp,shift}` and `tcgen05.{ld,st}` instructions respectively that they track from the same thread.

9.7.16.6.2.1.1. [mbarrier based completion mechanism](#tcgen05-memory-consistency-model-mbarrier-completion)

Completion of the following instruction's asynchronous operations is observed
through the mbarrier based waiting mechanism:

1. tcgen05.mma
2. tcgen05.cp
3. tcgen05.shift
`tcgen05.commit` is used to track the completion of the above asynchronous instructions.

Following are the implicitly pipelined `tcgen05` instruction pairing that uses mbarrier based completion mechanism:

- `tcgen05.mma.cta_group::N` -> `tcgen05.commit.cta_group::N` (same N)
- `tcgen05.cp.cta_group::N` -> `tcgen05.commit.cta_group::N` (same N)
- `tcgen05.shift.cta_group::N` -> `tcgen05.commit.cta_group::N` (same N)

##### [9.7.16.8.1. Access restrictions ](#tcgen05-tensor-memory-ld-st-access-restrictions)

Not all threads of the CTA can access the entire Tensor Memory via the `tcgen05.ld` and `tcgen05.st` operations.

The Tensor Memory of a CTA is divided into 4 equal chunks such that each warp of a warpgroup
in the CTA can access a chunk of the Tensor Memory. All the columns of the Tensor Memory can
be accessed by all the four warps of a warpgroup. A lane of the Tensor Memory can be accessed
by a single warp in the warpgroup. The following table describes the access restriction.

|   ID of the warp within the warpgroup | Accessible Lanes   |
|---------------------------------------|--------------------|
|           0 | 0-31  |
|           1 | 32-63 |
|           2 | 64-95 |
|           3 | 96-127|

##### [9.7.16.8.2. Packing and Unpacking ](#tcgen05-tensor-memory-ld-st-packing-unpacking)

Optionally, the following pack and unpack operations can be performed during the load and store:

1. Packing: two 16-bit chunks can be packed into a single 32-bit chunk in the register in `tcgen05.ld`
2. Unpacking: a single 32-bit chunk in the register can be unpacked into two 16-bit chunks in `tcgen05.st`

Below is the hardware parameter of NVIDIA B200 (SM100)
| Component | Value |
|-----------|---------------|
| SM Count | 148 |
| Peak MMA FP8 | ~4500 TFLOPS |
| Peak MMA BF16 | ~2250 TFLOPS (8192 ops/cycle/SM) |
| Peak MUFU (multifunction unit) | 16 ops/cycle/SM |
| Cluster Size | Portable: 8 CTAs; B200 nonportable: up to 16 CTAs |
| Max Registers / CTA | 65536 32-bit|
| Max Registers / Thread | 255 |
| Max CTA size (# of threads) | 1024 |

| Level | Capacity | Latency | Bandwidth |
|-------|----|------|---------|
| Global (HBM) | 180 GB | ~400 cycles | 8 TB/s |
| L2 Cache | 126 MB | ~100 cycles | ~16TB/s |
| Shared Memory | 0, 8, 16, 32, 64, 100, 132, 164, 196, and 228 KB per SM. A single CTA can address up to 227 KB of shared memory as 1 KB is reserved by CUDA | ~20 cycles | 128 B/cycle/SM |
| Tensor Memory (TMEM) | 256 KB (512 columns × 128 rows x 32-bit cells) / SM |  ~10 cycles | Tensor Core internal |
| Registers | 256 KB / SM  | 1 cycle | Unlimited (matched with compute) |



# GDN backward operator and numerical reference

Implement the direct GDN backward operator with the saved-input semantics,
output shapes, and dtypes described below. All six outputs must meet the
workload evaluator's numerical accuracy requirements. Bitwise reproduction of
the reference or its intermediate values is not required.

The arithmetic recipe below explains the reference's rounding-sensitive
behavior; it is a correctness guide, not an exclusive implementation contract.
Alternative formulations, reduction groupings, operation associations, and
fusion are allowed when they preserve the operator semantics and meet the
required output accuracy. Use the detailed recipe to diagnose numerical
mismatches rather than assuming every intermediate must be reproduced exactly.

Kernel decomposition, physical tile sizes, thread layouts, storage,
recomputation, and pipelining are implementation choices. A completed numerical
intermediate expresses a dependency; it does not require a separate launch,
memory write, or whole-block synchronization. Independent work may overlap,
and values may remain in registers or other suitable storage across operations.
The logical groups and loop orders describe the reference arithmetic, not a
required execution schedule.

Use symbolic batch size `B`, sequence length `T`, shared Q/K head count `H`,
and value/state head count `HV`. The key and value widths are `K=V=128`;
the saved inverse and cumulative gates use chunk size `C=64`.

## Direct operator contract

```text
dq, dk, dv, db, dg, dh0 = run(
    q, k, v, g, beta, A, initial_state, do, dht, scale
)
```

| Name | Shape | Dtype | Meaning |
|---|---:|---|---|
| `q`, `k` | `[B,T,H,K]` | BF16 | Saved query and key inputs |
| `v` | `[B,T,HV,V]` | BF16 | Saved value input |
| `g` | `[B,T,HV]` | FP32 | Saved chunk-local cumulative base-2 log decay |
| `beta` | `[B,T,HV]` | BF16 | Saved activated update gate |
| `A` | `[B,T,HV,C]` | BF16 | Saved row-wise WY inverse |
| `initial_state` | `[B,HV,V,K]` | FP32 | Initial state, V-first and K-last |
| `do` | `[B,T,HV,V]` | BF16 | Upstream output gradient |
| `dht` | `[B,HV,V,K]` | FP32 | Upstream final-state gradient |
| `scale` | scalar | FP32 | Fixed output scale |
| `dq`, `dk` | `[B,T,H,K]` | BF16 | Query and key gradients after head reduction |
| `dv` | `[B,T,HV,V]` | BF16 | Value gradient |
| `db` | `[B,T,HV]` | BF16 | Gradient of activated `beta` |
| `dg` | `[B,T,HV]` | FP32 | Gradient before the natural-log cumulative sum |
| `dh0` | `[B,HV,V,K]` | FP32 | Initial-state gradient |

Consume saved `g` and `A` directly. Do not reconstruct the cumulative sum or
inverse, normalize Q/K, or differentiate through a raw-gate activation. Require
positive head counts, `T % C == 0`, and `HV % H == 0`. For value head `hv`, gather Q/K head
`hv // (HV/H)`. Reduce only `dq` and `dk` to `H` heads; keep `dv`, `db`, and
`dg` at `HV` heads.

## Layout, gates, and numerical notation

Suppress batch and head indices for one chunk. Use

```text
Q, Kc : [C,K]       # BF16 Q/K rows gathered for this value head
Vv, dO : [C,V]     # BF16 value and upstream output-gradient rows
beta  : [C]        # BF16
g     : [C]        # FP32
A     : [C,C]      # BF16 logical chunk view of the saved inverse
S     : [K,V]      # internal live state
```

Transpose the last two logical axes when loading or storing external
`initial_state`, `dht`, and `dh0 [V,K]`. Token rows are `i,j in [0,C)`, key
coordinates are `k`, and value coordinates are `v`. Live state scans carry
across chunks within a sequence; gate cumulative sums reset at every chunk.

Let `lambda_i` be the natural-log decay increment before the forward
chunk-local cumulative sum:

```text
ell_i     = sum_{j<=i} lambda_j = ln(2) * g_i
gamma_i   = E(g_i)
gamma_end = E(g_{C-1})
eta_i     = E(g_{C-1} - g_i)
R_ij      = E(g_i - g_j)
```

The reference arithmetic uses the following notation:

```text
F(x_bf)      exact promotion of stored BF16 x_bf to FP32
RBF(x)       one round-to-nearest-even conversion of FP32 x to BF16
E(x)         approximate base-2 exponential on FP32 x,
             flushing subnormal inputs and results to zero
BFMM(X,Y)    BF16 tensor-core operands, FP32 accumulation and result
BFMMA(X,Y,Acc) BF16 tensor-core product accumulated into existing FP32 Acc
TFMM(X,Y)    raw FP32 operands entering tensor cores at TF32 input precision
MUL32(a,b)  FP32 multiply, one round-to-nearest-even result
ADD32(a,b)  FP32 add, one round-to-nearest-even result
FMA32(a,b,c) scalar FP32 fused multiply-add, one round-to-nearest-even result
lower(X)     inclusive lower triangle, j <= i; zero elsewhere
strict(X)    strict lower triangle, j < i; zero elsewhere
```

In this recipe, `TFMM` uses TF32 input precision without explicit TF32
pre-rounding. Accumulation is FP32. `BFMMA`
continues an existing accumulator, whereas standalone `BFMM` starts from zero.
`FMA32` combines completed FP32 operands with one rounding; `MUL32` followed by
`ADD32` rounds twice. Folding scalar arithmetic into a matrix accumulator or
adding separately rounded products can therefore change the result.

The recipe promotes scalar BF16 operands to FP32 and rounds at named `RBF` boundaries. Suffixes `_bf` and `_fp` describe
these reference values, not mandatory storage. Retain these distinctions when
using the recipe directly. An optimized alternative may change internal
precision, grouping, or fusion, provided all outputs still meet the required
accuracy; greater intermediate precision alone does not guarantee agreement.

## Semantic chunk algebra

The saved inverse corresponds to

```text
G = Kc @ Kc.T
L = strict(Diag(beta) @ (G * R))
A = inverse(I + L)
```

Using the supplied `A`, the semantic forward quantities are

```text
Bv    = Diag(beta) @ Vv
Bk    = Diag(beta * gamma) @ Kc
U     = A @ Bv
W     = A @ Bk
X     = U - W @ S
N     = Q @ Kc.T
P_sem = lower(N * R)
O     = scale * (Diag(gamma) @ Q @ S + P_sem @ X)
Z     = Diag(eta) @ X
Snext = gamma_end * S + Kc.T @ Z
```

These equations explain the dependencies; the reference recipe below shows
rounding and folds `scale` into selected BF16 intermediates. Use the supplied
`A`.
The returned gate gradient is with respect to `lambda`, not the saved numeric
base-2 tensor `g`:

```text
dg_j = sum_{i=j..C-1} bar_ell_i
```

Apply this inclusive reverse cumulative sum independently within each chunk,
with no extra `ln(2)` or `1/ln(2)` factor.

## Reference arithmetic recipe

### WY operands and forward state scan

For every chunk row:

```text
Bv[i,v]       = RBF(F(beta[i]) * F(Vv[i,v]))
key_beta[i,k] = RBF(F(beta[i]) * F(Kc[i,k]))
Bk_fwd[i,k]   = RBF(F(key_beta[i,k]) * gamma_i)
beta_gamma_i = F(beta[i]) * gamma_i
Kbg_fp[i,k]   = F(Kc[i,k]) * beta_gamma_i
Kbg_bwd[i,k]  = RBF(Kbg_fp[i,k])
U             = RBF(BFMM(A, Bv))
W             = RBF(BFMM(A, Bk_fwd))
```

The reference forward key path has two BF16 rounds, while `Kbg_bwd` has
one final round for the saved-WY `barA` contraction. These values need not
agree. The recipe uses unrounded `Kbg_fp` for the WY gate gradient and
`key_beta` for the second inverse key path; merging these paths can affect
output accuracy.

The reference starts with FP32 `S_live = transpose(initial_state)` and visits
chunks in increasing order:

```text
S_snap_bf = RBF(S_live)
WS_fp     = BFMM(W, S_snap_bf)
x_fp      = F(U) - WS_fp
X_bf      = RBF(x_fp)
Z_bf      = RBF(eta[:,None] * x_fp)
KS_fp     = BFMM(Kc.T, Z_bf)
S_live    = FMA32(gamma_end, S_live, KS_fp)
```

Backward uses the values represented by `S_snap_bf` and `X_bf`, which may
be retained or recomputed. In the recipe, `Z_bf` uses unrounded `x_fp`, and
the live state stays FP32 between chunks. `KS_fp` completes from a zero
accumulator before the state FMA. Starting that matrix product from
`gamma_end * S_live` has different rounding; assess such changes by their
output accuracy. These dependencies do not prescribe storage or synchronization.

### Output interaction and reverse state scan

For every chunk:

```text
N_fp         = BFMM(Q, Kc.T)
P_bf         = RBF(lower(scale * N_fp * R))
barX_local_bf = RBF(BFMM(P_bf.T, dO))
```

The recipe applies the inclusive mask before rounding `P_bf`, which already
contains `scale`; applying another scale to `barX_local_bf` would change the
operator.

The reference starts with FP32 `dS_live = transpose(dht)` and visits chunks in
decreasing order:

```text
dS_snap_bf  = RBF(dS_live)
barZ_fp     = BFMM(Kc, dS_snap_bf)
barX_fp     = FMA32(eta[:,None], barZ_fp, F(barX_local_bf))
barX_bf     = RBF(barX_fp)

state_path_fp  = BFMM(W.T, barX_bf)
output_path_fp = TFMM((F(Q) * gamma[:,None]).T, F(dO))
add_fp         = FMA32(scale, output_path_fp, -state_path_fp)
dS_live        = FMA32(gamma_end, dS_live, add_fp)      # H100 reference
# B200 reference: dS_live = ADD32(MUL32(gamma_end, dS_live), add_fp)
```

The reference forms `add_fp` from completed contractions with one FP32 FMA,
and keeps `Q*gamma` in FP32 until the TF32 operand boundary; `barX_fp` uses
one FP32 FMA. The reverse live-state update depends on the reference's code
generation: the H100 reference contracts it into one FP32 FMA, while the B200
reference rounds the decayed state with `MUL32` before `ADD32`. Either form is
acceptable on either GPU when all outputs meet the required accuracy; the
distinction is useful when diagnosing state-gradient mismatches. After chunk index `0`, the resulting `transpose(dS_live)` is the
FP32 output `dh0`.

### Direct state/output gradients

```text
barP_fp = BFMM(dO, X_bf.T)
barN_bf = RBF(lower(barP_fp * R) * scale)

dq_main_fp = BFMM(dO, S_snap_bf.T)
dq_main_fp[i,:] = (dq_main_fp[i,:] * gamma_i) * scale
dk_main_fp = BFMM(X_bf, dS_snap_bf.T)
dk_main_fp[i,:] *= eta_i
dk_state_fp = value of dk_main_fp at this point
Deta_i = sum_k(dk_state_fp[i,k] * F(Kc[i,k]))

dq_main_fp = BFMMA(barN_bf, Kc, dq_main_fp)
dk_main_fp = BFMMA(barN_bf.T, Q, dk_main_fp)

dg0_i = sum_k(dq_main_fp[i,k] * F(Q[i,k]))
        - sum_k(dk_main_fp[i,k] * F(Kc[i,k]))
eta_end_fp = sum_{i,k}(dk_state_fp[i,k] * F(Kc[i,k]))
state_dot_fp = sum_{k,v}(F(S_snap_bf[k,v]) * F(dS_snap_bf[k,v]))
end_fp = FMA32(gamma_end, state_dot_fp, eta_end_fp)
dg0_{C-1} += end_fp
```

In the recipe, `barN_bf` is the causal score-gradient boundary and the causal
products continue the FP32 Q/K accumulators. `dg0` uses the main gradients
before saved-WY contributions or output casts. Row dots and the endpoint
reduction use FP32 accumulation. The reference endpoint reduces the complete
`[C,K]` product; summing separately rounded `Deta` rows can give a different
result. Alternative reductions remain subject to output accuracy.

The `-k*dk_state` term already contributes `-Deta_i`. Restore `sum_i(Deta_i)`
at the final row because every `eta_i` depends on the chunk-end gate. The
recipe keeps both endpoint terms and `dg0` in FP32 before the suffix scan.

### Chunk-end state dot

`state_dot_fp` contracts the BF16 chunk-entry state snapshot with the BF16
chunk-exit adjoint snapshot over all `[K,V]` elements and returns one FP32
scalar per chunk and value head. Promote both operands to FP32 before
multiplying; every BF16-by-BF16 product is then exact in FP32, and products and
partial sums are accumulated in FP32. The reduction order, tiling over `K` or
`V`, and FMA contraction are not numerically significant here. Do not round
the products, partial sums, or the result to BF16, and do not substitute the
FP32 live states for the BF16 snapshots.

Add the `gamma_end`-scaled contribution once per chunk/head, even if the Q/K
gradient computation is split into key tiles.

### WY right-hand-side VJP

```text
barW_bf  = -RBF(BFMM(barX_bf, S_snap_bf.T))
barBv_fp = BFMM(A.T, barX_bf)
barBk_fp = BFMM(A.T, barW_bf)

dv_bf[i,v] = RBF(F(beta[i]) * barBv_fp[i,v])
dk_rhs_fp[i,k] = barBk_fp[i,k] * beta_gamma_i
dk_rhs_bf[i,k] = RBF(dk_rhs_fp[i,k])

dbeta_rhs_i = 0
dg_rhs_i = 0
for each logical 64-coordinate key group kt in increasing order:
    dbeta_rhs_i += sum_{k in kt}((barBk_fp[i,k] * F(Kc[i,k])) * gamma_i)
    dg_rhs_i += sum_{k in kt}(barBk_fp[i,k] * Kbg_fp[i,k])
for each logical 64-coordinate value group vt in increasing order:
    dbeta_rhs_i += sum_{v in vt}(barBv_fp[i,v] * F(Vv[i,v]))
```

The recipe negates `barW` after its BF16 cast and keeps `barBv` and `barBk`
FP32. Its 64-coordinate groups describe the reference partials, with key
partials added before value partials; they do not fix physical tiles or rule
out other accurate reductions. The direct WY gate term uses unrounded
`Kbg_fp` and already represents an adjoint of the cumulative natural-log
decay, so an extra gamma factor would change the operator. `dk_rhs_bf`
feeds the later inverse VJP.

### Saved-inverse VJP

```text
barA_fp = 0
for each logical 64-coordinate key group kt in increasing order:
    barA_fp = BFMMA(barW_bf[:,kt], Kbg_bwd[:,kt].T, barA_fp)
for each logical 64-coordinate value group vt in increasing order:
    barA_fp = BFMMA(barX_bf[:,vt], Bv[:,vt].T, barA_fp)
barA_lower_bf = RBF(strict(barA_fp))
T_bf          = RBF(BFMM(barA_lower_bf, A.T))
Ltmp_fp       = BFMM(A.T, T_bf)
C_L_fp        = strict(-Ltmp_fp)
D_bf          = RBF(strict(C_L_fp * R))

G_fp      = BFMM(Kc, Kc.T)
first_fp  = BFMM(D_bf, Kc)
second_fp = BFMM(D_bf.T, key_beta)

dbeta_fp = dbeta_rhs
for each logical 64-coordinate key group kt in increasing order:
    dbeta_fp[i] += sum_{k in kt}(first_fp[i,k] * F(Kc[i,k]))
dk_inv_fp[i,k] = FMA32(F(beta[i]), first_fp[i,k], second_fp[i,k])
dk_wy_fp[i,k]  = dk_inv_fp[i,k] + F(dk_rhs_bf[i,k])
rbar[i,j] = F(D_bf[i,j]) * (G_fp[i,j] * F(beta[i]))
```

The reference accumulates key products followed by value products into one
FP32 `barA` accumulator. `G_fp` also continues one accumulator across key
groups. Independently rounded full products followed by addition can differ.
The recipe rounds strict-lower `barA` and the first inverse product to BF16;
the second inverse product stays FP32. Its decay ratio precedes the `D_bf`
rounding, and `beta` enters at the displayed later operations.

The reference adds inverse key-group partials directly to `dbeta`, and forms
`dk_wy_fp` as `FMA32(F(beta), first_fp, second_fp) + F(dk_rhs_bf)` from completed
products. Accumulating `beta * first_fp` inside `second_fp`, or combining
main/WY branches before their output reductions, changes rounding. These are
numerical considerations when selecting an alternative, not a requirement to
use separate buffers, launches, or synchronization for each expression.

### Final accumulation and outputs

The direct `gamma` and `eta` paths are already in `dg0`. For each row, form
the remaining saved-WY decay contribution in FP32:

```text
row_i = sum_j(rbar[i,j])
col_i = sum_j(rbar[j,i])
re_i = row_i - col_i
dg2_i = dg_rhs_i + re_i
dg_cum_fp[i] = dg0_i + dg2_i
```

`rbar` already contains `R` through `D_bf`; do not multiply by the ratio again.
The reference reduces rows and columns separately in FP32 before subtracting;
an interleaved add/subtract reduction has different rounding and needs to meet
the same output accuracy requirements.
Any separate `etabar` accumulator stays zero, because adding that path again
would double-count the `eta` terms in `dg0`.

Perform one chunk-local FP32 inclusive reverse cumulative sum:

```text
dg_fp = chunk_local_reverse_cumsum_fp32(dg_cum_fp, C)
```

The sum resets at each chunk boundary and introduces no logarithm-base factor.
Store `dg_fp` directly as FP32 `dg`. Let `r=HV/H`; the value heads belonging
to Q/K head `h` are `hv=h*r .. (h+1)*r-1`. Define the elementwise reduction

```text
head_reduce_bf16(x) = RBF(sum_fp32_{hv=h*r..(h+1)*r-1}(F(RBF(x[...,hv,:]))))

dq[...,h,:] = head_reduce_bf16(dq_main_fp)
dk_main_head_bf = head_reduce_bf16(dk_main_fp)
dk_wy_head_bf   = head_reduce_bf16(dk_wy_fp)
dk[...,h,:] = RBF(F(dk_main_head_bf) + F(dk_wy_head_bf))

dv[...,hv,:]    = dv_bf
db[...,hv]      = RBF(dbeta_fp)
dg[...,hv]      = dg_fp
dh0[...,hv,:,:] = transpose(dS_live)

return dq, dk, dv, db, dg, dh0
```

The reference rounds each value-head Q/K contribution to BF16, reduces
main/WY branches independently to BF16, and adds the two reduced `dk` values
with a final BF16 rounding. This explains accuracy differences that can arise
from fusing the reductions; it does not require intermediate storage or
exclude another formulation that meets the output accuracy requirements.
Output dtypes remain BF16 for `dq`, `dk`, `dv`, and `db`, and FP32 for `dg`
and `dh0`.


