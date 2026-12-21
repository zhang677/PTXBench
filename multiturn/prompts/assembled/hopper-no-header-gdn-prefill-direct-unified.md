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

Below is the hardware parameter of NVIDIA H100
| Component | Value |
|-----------|---------------|
| SM Count | 132 |
| Peak FP8 | ~1978 TFLOPS |
| Peak BF16 | ~989 TFLOPS |
| Cluster Size | Up to 16 SMs |
| Max Registers / CTA | 65536 |
| Max Registers / Thread | 255 |
| Max CTA size (# of threads) | 1024 |

| Level | Capacity | Latency | Bandwidth |
|-------|----|------|---------|
| Global (HBM) | 80 GB | ~500 cycles | 3.35 TB/s |
| L2 Cache | 50 MB | ~100 cycles | ~12TB/s |
| Shared Memory | 256 KB / SM (228 KB usable with 28KB L1 Cache) | ~30 cycles | 128 B/cycle/SM |
| Registers | 256 KB / SM  | 1 cycle | Unlimited (matched with compute) |

Below are some common errors and solutions.
# Common Causes of Incorrect Results
1. Wrong wgmma descriptor stride: Revise the tma doc

2. Swizzle mismatch between TMA and wgmma descriptor

3. Missing fence.proxy.async (manual loads before WGMMA)
```cpp
// WRONG
smem[i] = global[i];
__syncthreads();
wgmma_m64n64k16_fn_(acc, da, db);  // WGMMA may see stale data!
// CORRECT
smem[i] = global[i];
__syncthreads();
fence_proxy_async_fn()
__syncwarp();
wgmma_fence_fn();
wgmma_m64n64k16_fn_(acc, da, db);
```

4. Barrier race conditions
```cpp
// WRONG: empty arrives before math finishes
mbarrier_arrive_fn(empty_barriers[s]);
wgmma_wait_fn();  // Race!
// CORRECT
wgmma_wait_fn();
mbarrier_arrive_fn(empty_barriers[s]);
```

# Execution timeout
Hangs and Deadlocks
Cause: Barrier expected arrivals don't match actual arrivals.
Debug:
```cpp
  // Add debug prints (disable in production!)
  if (tid == 0) {
      printf("Block %d: init barrier %d with %d arrivals\n",
             blockIdx.x, s, expected_arrivals);
}
```
Common mistakes: - init_smem_barrier_fn(empty_barriers[s], 4) but only 3 consumer warps call arrive() - Cluster barriers initialized with wrong count - Not all threads reach arrive() due to early exit.

# Register Spill
Symptom: Performance drops dramatically
Causes: 1. Too many accumulators live simultaneously 2. Loop unrolling creates too many variables 3. Missing #pragma unroll causing inefficient code
Solutions: 1. Process tiles sequentially with accumulator reuse 2. Use #pragma nounroll where appropriate 3. Reduce NUM_MATH_REGS request

Debug hints end.



# Optimization Pattern: Gated DeltaNet prefill

Implement the packed GDN operator with the shapes, input definitions, sequence
semantics, and numerical accuracy described below. Correctness applies to both
the token output and the final state; bitwise reproduction of a particular
kernel is not required.

Kernel decomposition, physical tile sizes, reduction trees, triangular-solve
algorithm, context partitioning, fusion, and pipelining are implementation
choices. Alternative formulations are allowed when both returned tensors meet
the required numerical tolerances. Named intermediates describe values and
precision boundaries, not mandatory buffers or separate kernel launches.

## Packed operator contract

```text
output, new_state = run(
    q, k, v, state, g, beta, cu_seqlens, scale
)
```

Let `T` be the packed-token count, `N` the sequence count, and `Hq,Hk,Hv`
the symbolic query, key, and value/state head counts. Require positive head
counts with `Hv % Hq == 0` and `Hv % Hk == 0`. The key and value widths
are `K = V = 128`.

| Name | Shape | Dtype | Meaning |
|---|---|---|---|
| `q` | `[T,Hq,K]` | BF16 | Queries, consumed without additional normalization |
| `k` | `[T,Hk,K]` | BF16 | Keys, consumed without additional normalization |
| `v` | `[T,Hv,V]` | BF16 | Values |
| `state` | `[N,Hv,V,K]` | FP32 | Initial k-last state |
| `g` | `[T,Hv]` | FP32 | Multiplicative decay coefficient in `[0,1]` |
| `beta` | `[T,Hv]` | FP32 | Update coefficient in `[0,1]` |
| `cu_seqlens` | `[N+1]` | INT64 | Packed sequence boundaries |
| `scale` | scalar | FP32 | Accepted but ignored; effective scale is `1/sqrt(K)` |
| `output` | `[T,Hv,V]` | BF16 | Packed token outputs |
| `new_state` | `[N,Hv,V,K]` | FP32 | Final k-last state |

Inputs are contiguous tensors on the same CUDA device. Boundaries are
nondecreasing, start at zero, and end at `T`. Each sequence starts from its
own initial state. State updates, cumulative decays, and causal interactions
must never mix logical sequences. Mask partial tiles without treating padded
positions as real tokens.

For value head `h`, use query head `h // (Hv / Hq)` and key head
`h // (Hv / Hk)`. Preserve the initial FP32 state for an empty sequence,
which produces no token output.

Use the effective output scale `s = 1/sqrt(K)`; the `scale` argument does
not alter it. Do not add Q/K normalization.

## Decay and recurrence

For each token and value head, `g` is the FP32 multiplicative decay
coefficient and `beta` is the FP32 update coefficient. Both lie in `[0,1]`
and are used as provided in the equations below.

Retain the stabilized decay conversion:

```text
l2 = log2(FP32(g + 1e-10))
```

The FP32 addition precedes the logarithm. Preserve its behavior for zero
and very small `g`; using `log2(g)` alone removes the stabilization.
Input generation is outside the timed operator. Stabilized logarithms,
cumulative decays, chunk factors, state propagation, and both returned
outputs remain inside it.

Suppress sequence/head indices and transpose external `[V,K]` state into
`S [K,V]` for the equations. With effective decay `rho_t = exp2(l2_t)`,
the real-number recurrence is

```text
Sbar_t = rho_t * S_{t-1}
r_t    = beta_t * (v_t - k_t @ Sbar_t)
S_t    = Sbar_t + k_t[:,None] * r_t[None,:]
o_t    = (s * q_t) @ S_t
```

GDN uses one scalar decay per token/head. The coefficients, stabilized logarithms,
and decay scans use FP32 precision, but no particular exponential instruction
or scan tree is required.

## Chunk formulation

For one sequence/head, arrange token rows as `Q,Kd [C,K]` and
`Vv [C,V]`. Here `Kd` is the key matrix, not a decayed key. Define

```text
G_i      = sum_{r<=i} l2_r                    # chunk-local FP32 scan
gamma_i  = exp2(G_i)
ratio_ij = exp2(G_i - G_j)                    # causal pairs only
eta_i    = exp2(G_last - G_i)

L_ij = beta_i * dot(Kd_i, Kd_j) * ratio_ij    if j < i, else 0
R    = inverse(I + L)
A    = R @ diag(beta)
P_ij = dot(Q_i, Kd_j) * ratio_ij              if j <= i, else 0

X     = A @ (Vv - gamma[:,None] * (Kd @ S_in))
O     = s * (gamma[:,None] * (Q @ S_in) + P @ X)
S_out = gamma_last * S_in + Kd.T @ (eta[:,None] * X)
```

Preserve the strictly lower mask in `L`, the inclusive causal mask in
`P`, and the incoming-state contribution. Beta scales rows of the lower
system `L` and columns of its inverse in `A`. Form decay ratios from log
differences to avoid division by underflowed cumulative products.

The equations allow a direct triangular solve, explicit inverse, or another
factorization. They do not require any specific inverse hierarchy, intermediate
inverse dtype, kernel count, or context-parallel dispatch rule.

## Numerically significant boundaries

The following 64-token formulation identifies important precision boundaries.
It does not prescribe physical tiles or require a sequential implementation.
Use `F` for exact BF16-to-FP32 promotion, `RBF` for round-to-nearest-even
BF16 conversion, and `MM` for BF16 operands with FP32 accumulation.

Keep the live state and returned final state in FP32. Use a BF16 chunk-entry
state operand for the Q/K state products. Let `A_bf` be a sufficiently accurate
BF16 representation of the factor `A` above, with beta already included. The
reference inverts the ungated system `I + strict(Diag(beta) Kd Kd.T)` in FP16,
rounds `-beta * inverse` to BF16, and then applies the decay ratio
`exp2(G_i - G_j)` before rounding `A_bf` again; the gated and ungated inverses
are related exactly by that diagonal similarity.

```text
S_operand_bf = RBF(S_fp)
KS_fp       = MM(Kd, S_operand_bf)
pred_bf     = RBF(KS_fp * gamma[:,None])
residual_bf = RBF(F(Vv) - F(pred_bf))

X_fp = MM(A_bf, residual_bf)
X_bf = RBF(X_fp)
end_values_bf = RBF(X_fp * eta[:,None])        # see the per-GPU note below

P_bf     = RBF(lower((MM(Q, Kd.T) * ratio) * s))
inter_fp = (MM(Q, S_operand_bf) * gamma[:,None]) * s
O_bf     = RBF(inter_fp + MM(P_bf, X_bf))

S_fp = gamma_last * S_fp + MM(Kd.T, end_values_bf)
```

FP32 sums here may use accumulator continuation or other fusion that meets
the required numerical accuracy. The significant boundaries are the rounded
state operand, prediction and residual, BF16 output factors, and separate
decayed end values used for the state update. Carrying only a BF16 live state
discards information required by the FP32 final state.

For a partial chunk, padded positions have neutral decay and zero update
contribution. The total decay is that of the last valid token. Store the
final state in external `[V,K]` orientation after all tokens of the sequence.

An implementation may resolve incoming states through a scan or partition
composition instead of a sequential chunk loop. It must retain each sequence's
initial-state contribution and produce both outputs to the required accuracy.
A partition boundary is not a state reset. No particular partition length,
transfer-matrix precision, or state-fixup algorithm is mandated.

State-dependent BF16 rounding of the prediction and residual is part of the
recurrence. An affine transfer derived from real-valued equations does not
automatically preserve these rounding boundaries. Composed incoming states
must still satisfy the accuracy requirement for both outputs.

## Per-GPU reference differences

The FlashInfer reference uses the same 64-token boundaries above on H100 and
B200, including context-parallel partitioning of this workload's sequences.
It differs between GPUs only on the state side:

- On B200 the end values are `RBF(X_fp * eta)`, as displayed. On H100 they
  are formed from the rounded corrected values, `RBF(F(X_bf) * eta)`.
- The partition-entry state fixup uses TF32 tensor-core products with FP32
  accumulation on B200 and FP32 scalar arithmetic on H100.
- On B200 the final state comes from the partition-composition path; on H100
  it comes from the chunk recurrence over the last partition.

Either variant is acceptable on either GPU when both outputs meet the
required accuracy. These differences mainly affect the final state, not the
token output.


