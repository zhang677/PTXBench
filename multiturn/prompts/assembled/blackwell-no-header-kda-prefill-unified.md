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



# Optimization Pattern: Kimi Delta Attention prefill

Implement the packed KDA operator with the shapes, gate definitions, sequence
semantics, and numerical accuracy described below. Correctness applies to both
the token output and the final state; bitwise reproduction of a particular
kernel is not required.

Kernel decomposition, physical tile sizes, reduction trees, triangular-solve
algorithm, storage placement, fusion, and pipelining are implementation choices.
Alternative formulations are allowed when both returned tensors meet the
required numerical tolerances. Named intermediates describe values and
precision boundaries, not mandatory buffers or separate kernel launches.

## Packed operator contract

```text
output, final_state = run(
    q, k, v, g, beta, A_log, dt_bias, initial_state,
    cu_seqlens, scale, lower_bound
)
```

Let `T` be the packed-token count, `N` the sequence count, and
`Hq = Hk = Hv = H` the symbolic head count. The key and value widths are
`K = V = 128`.

| Name | Shape | Dtype | Meaning |
|---|---|---|---|
| `q`, `k` | `[T,H,K]` | BF16 | Raw queries and keys |
| `v` | `[T,H,V]` | BF16 | Values |
| `g` | `[T,H,K]` | BF16 | Raw coordinate-wise decay projection |
| `beta` | `[T,H]` | BF16 | Raw update logits |
| `A_log` | `[H]` | FP32 | Per-head log scale for the decay gate |
| `dt_bias` | `[H,K]` | FP32 | Per-head, per-coordinate decay bias |
| `initial_state` | `[N,H,V,K]` | FP32 | Initial k-last state |
| `cu_seqlens` | `[N+1]` | INT64 | Packed sequence boundaries |
| `scale` | scalar | FP32 | Supplied output scale |
| `lower_bound` | scalar | FP32 | Supplied negative bounded-gate parameter |
| `output` | `[T,H,V]` | BF16 | Packed token outputs |
| `final_state` | `[N,H,V,K]` | FP32 | Final k-last state |

Inputs are contiguous tensors on the same CUDA device. Boundaries are
nondecreasing, start at zero, and end at `T`. Each sequence starts from its
own initial state. State updates, cumulative decays, and causal interactions
must never mix logical sequences. Mask partial tiles without treating padded
positions as real tokens.

Use the supplied numeric `scale` and `lower_bound`. Initial state is required;
`None` values and a softplus decay parameterization are outside this contract.

## Input transforms and recurrence

Normalize Q and K independently over their key coordinates. Use FP32
accumulation with epsilon `1e-6`, multiply by the FP32 reciprocal square root,
and round the normalized vectors to BF16 before subsequent products. Activate
the raw gates in FP32:

```text
Q_t        = RBF(FP32(q_t) * rsqrt(sum_fp32(q_t * q_t) + 1e-6))
K_t        = RBF(FP32(k_t) * rsqrt(sum_fp32(k_t * k_t) + 1e-6))
SIG(x)     = FMA32(TANH_APPROX_F32(FP32(0.5 * x)), 0.5, 0.5)
beta_t     = SIG(FP32(beta_raw_t))
gate_scale = FP32(lower_bound * log2(e))      # once, on the host
x_t[d]     = FP32(exp(A_log) * FP32(FP32(g_t[d]) + dt_bias[d]))
ell2_t[d]  = FP32(gate_scale * SIG(x_t[d]))   # base-2 log decay
alpha_t    = exp2(ell2_t)
```

The square products in the norm are formed after promoting the inputs to
FP32. Apply normalization and gate activation once. `TANH_APPROX_F32` denotes
the native approximate FP32 hyperbolic tangent (`tanh.approx.f32`).
`FMA32(a,b,c)` evaluates the exact `a*b+c` with one FP32 round-to-nearest-even
rounding. Both the decay and the beta activations use this tanh-based sigmoid;
a reciprocal/exponential sigmoid is not numerically interchangeable with it.
The reference folds `log2(e)` into `lower_bound` before multiplying by the
sigmoid, so `ell2` is already a base-2 log decay; forming the natural-log decay
first and converting it afterwards rounds differently. Other transcendental
implementations may vary within the required numerical accuracy.

Suppress sequence/head indices and transpose external `[V,K]` state to
`S [K,V]` for the equations. The real-number recurrence is

```text
Sbar_t = alpha_t[:,None] * S_{t-1}
r_t    = beta_t * (v_t - K_t @ Sbar_t)
S_t    = Sbar_t + K_t[:,None] * r_t[None,:]
o_t    = (scale * Q_t) @ S_t
```

Decay acts separately on every key-coordinate row of the state. It cannot
be replaced by a scalar gate or moved outside a dot product as a scalar.

## Chunk formulation

For token rows `i,j` within a chunk, define `G_i = sum_{r<=i} ell2_r` and
`D_ij = exp2(G_i - G_j)`, both coordinate-wise. Then

```text
L_ij = beta_i * dot(K_i * D_ij, K_j)       if j < i, else 0
R    = inverse(I + L)
P_ij = dot(Q_i * D_ij, K_j)                if j <= i, else 0
Kd_i = K_i * exp2(G_i)
Qd_i = Q_i * exp2(G_i)
Kr_i = K_i * exp2(G_last - G_i)

X     = R @ (beta[:,None] * (Vv - Kd @ S_in))
O     = scale * (Qd @ S_in + P @ X)
S_out = exp2(G_last)[:,None] * S_in + Kr.T @ X
```

These equations expose matrix work without requiring an explicit inverse or
a particular solve algorithm. A fused solve may compute the corrected values
directly. Preserve the strictly lower mask in `L`, the inclusive causal mask
in `P`, and the incoming-state contribution.

## Numerically significant boundaries

The finite-precision form uses 16-token logical chunks and BF16 state
rounding between them. This is a numerical boundary, not a physical tile or
launch-size requirement. FP32 external state is rounded to BF16 initially;
the final BF16 state is promoted to FP32. For an empty sequence, return the
BF16-rounded initial state promoted to FP32.

Use `F` for exact BF16-to-FP32 promotion, `RBF` for round-to-nearest-even
BF16 conversion, and `MM` for BF16 operands with FP32 accumulation.
`BMUL`, `BADD`, and `BSUB` mean the corresponding operation followed by
BF16 rounding. `FMA32(a,b,c)` is the FP32 fused operation `a*b+c`.

In the following form, `G2` is the FP32 chunk-local cumulative sum of
`ell2`, accumulated sequentially over the chunk's rows. The last valid token
determines the total decay. Missing rows contribute zero log-decay increments and zero
Q/K/V contributions.

```text
gamma_end = exp2(G2_last)                     # FP32
e_i       = RBF(exp2(G2_i))
einv_i    = RBF(exp2(-G2_i))
end_bf    = RBF(gamma_end)
scale_bf  = RBF(scale)

Kd_i = BMUL(K_i, e_i)
Qd_i = BMUL(BMUL(Q_i, e_i), scale_bf)
Ki_i = BMUL(K_i, einv_i)
Kr_i = BMUL(Ki_i, end_bf)

L_fp = strict_lower(MM(Kd, Ki.T) * beta[:,None])
P_bf = lower(RBF(MM(Qd, Ki.T)))
```

Construct the unit-lower inverse factor from `L_fp` with sufficient accuracy,
and use its BF16 representation `R_bf` in the products below. The reference
inverts the two 8x8 diagonal blocks by FP32 forward substitution, merges them
into the 16x16 inverse with BF16-operand matrix products, and stores `R_bf`.
The inverse's block sizes, pivot traversal, and internal precision are not
prescribed.
A direct solve may replace factor construction if it preserves the resulting
corrected values to the required accuracy.

The important downstream rounding points are

```text
S_bf     = RBF(initial_state.transpose(-1,-2))  # once per sequence
beta_bf  = RBF(beta)

# For each logical chunk:
pred_bf  = RBF(MM(Kd, S_bf))
res_bf   = BSUB(Vv, pred_bf)
rhs_bf   = BMUL(res_bf, beta_bf[:,None])
X_bf     = RBF(MM(R_bf, rhs_bf))

inter_bf = RBF(MM(Qd, S_bf))
intra_bf = RBF(MM(P_bf, X_bf))
O_bf     = BADD(inter_bf, intra_bf)

delta_fp = MM(Kr.T, X_bf)
S_bf     = RBF(FMA32(F(S_bf), gamma_end[:,None], delta_fp))
```

The reference keeps the live state in BF16 between 16-token chunks, as shown;
an FP32 live state is permitted when both outputs meet the required accuracy.
Query scaling is already included in `Qd`; do not apply it again.
The restored key has rounded inverse-decay and total-decay factors.
The residual is rounded before beta multiplication, the two output terms
are rounded before their BF16 addition, and state is rounded after its update.
Removing these boundaries or retaining a different live-state precision can
change the result even if the real-number recurrence is unchanged.

These boundaries guide numerical accuracy. Fusion, reassociation, alternative
solves, and different
physical chunking are permitted when they retain the required accuracy of
both output and final state.


