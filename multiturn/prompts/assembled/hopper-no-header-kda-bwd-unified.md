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



# KDA backward operator and numerical reference

Implement the direct KDA backward operator with the saved-input semantics,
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

The equations are parameterized by batch size `B`, sequence length `T`, heads
`H`, widths `K,V`, and chunk size `C`. The reference workload uses
`B=4, T=4096, H=96, K=V=128, C=64`, with V-first state, `safe_gate=True`,
recomputation enabled, no packed sequences or context parallelism, and
`scale=1/sqrt(K)`.

## Direct operator contract

```text
dq, dk, dv, db, dg, dh0 = run(
    q, k, v, g, beta, Aqk, Akk, initial_state, do, dht, scale
)
```

| Name | Shape | Dtype | Meaning |
|---|---:|---|---|
| `q`, `k` | `[B,T,H,K]` | BF16 | Saved, already-normalized query and key |
| `v` | `[B,T,H,V]` | BF16 | Saved value |
| `g` | `[B,T,H,K]` | FP32 | Saved chunk-local cumulative base-2 log decay |
| `beta` | `[B,T,H]` | BF16 | Saved activated update coefficient |
| `Aqk` | `[B,T,H,C]` | BF16 | Saved scaled causal Q/K factor |
| `Akk` | `[B,T,H,C]` | BF16 | Saved row-wise WY inverse factor |
| `initial_state` | `[B,H,V,K]` | FP32 | Initial state, V-first and K-last |
| `do` | `[B,T,H,V]` | BF16 | Upstream output gradient |
| `dht` | `[B,H,V,K]` | FP32 | Upstream final-state gradient |
| `scale` | scalar | FP32 | Output scale |
| `dq`, `dk` | `[B,T,H,K]` | FP32 | Raw direct query and key gradients |
| `dv` | `[B,T,H,V]` | BF16 | Value gradient |
| `db` | `[B,T,H]` | FP32 | Gradient of activated `beta` |
| `dg` | `[B,T,H,K]` | FP32 | Gradient before the natural-log cumulative sum |
| `dh0` | `[B,H,V,K]` | FP32 | Initial-state gradient |

Consume saved `g`, `Aqk`, and `Akk` directly. Do not reconstruct them or apply
Q/K normalization, beta sigmoid, raw-gate activation, or parameter VJPs. This
direct contract keeps `dq`, `dk`, `db`, and `dg` in FP32; a public autograd
wrapper may cast them and therefore has a different output boundary.

The active workload has one value head per Q/K head, so there is no grouped-head
reduction. Require `T % C == 0` for this dense direct contract.

## Layout, gates, and numerical notation

Suppress batch and head indices for one chunk. Use

```text
Q, Kd : [C,K]
Vv    : [C,V]
S     : [V,K]       # external and live state, V-first / K-last
Aqk, Akk : [C,C]    # logical chunk views of the saved tensors
```

Token rows are `i,j in [0,C)`, key coordinates are `d`, and value coordinates
are `r`. All scans and cumulative sums reset at logical-sequence boundaries;
chunks must not cross such boundaries.

Let `ell_i[d]` be the natural-log decay increment before the forward chunk-local
cumulative sum. The saved tensor and its derived factors are

```text
g_i[d]     = (sum_{s<=i} ell_s[d]) / ln(2)
gamma_i[d] = E(g_i[d])
eta_i[d]   = E(g_{C-1}[d] - g_i[d])
R_ij[d]    = E(g_i[d] - g_j[d])
```

where the decay is independently defined for every key coordinate. The
reference arithmetic uses the following notation:

```text
F(x_bf)       exact promotion of BF16 x_bf to FP32
RBF(x)        one round-to-nearest-even conversion of FP32 x to BF16
E(x)          base-2 exponential on FP32 x
BFMM(X,Y)     BF16 tensor-core operands, FP32 accumulation and result
BFMMA(X,Y,Acc) BF16 tensor-core product accumulated into existing FP32 Acc
TFMM(X,Y)     FP32 operands entering tensor cores at TF32 input precision
lower(X)      inclusive lower triangle, j <= i
strict(X)     strict lower triangle, j < i
```

In this recipe, `TFMM` uses TF32 input precision. Reductions accumulate in
FP32. `BFMMA` continues an existing tensor-core accumulator, whereas standalone
`BFMM` starts from zero. A separately completed product followed by scalar
arithmetic, including scalar FP32 FMA, rounds differently from using the scalar
term as the tensor-core accumulator. Folding scalar arithmetic into a matrix
accumulator, or changing grouping across the displayed rounding boundaries, can
therefore change the result.

## Semantic chunk algebra

The token recurrence, with state `S [V,K]`, is

```text
alpha_t[d] = exp(ell_t[d])
Sbar_t     = S_{t-1} * alpha_t[None,:]
residual_t = beta_t * (v_t - Sbar_t @ k_t)
S_t        = Sbar_t + residual_t[:,None] * k_t[None,:]
o_t        = S_t @ (scale * q_t)
```

For the parallel chunk form define

```text
L_ij  = beta_i * sum_d(k_i[d] * k_j[d] * R_ij[d])  if j < i else 0
A     = inverse(I + L)
P0_ij = sum_d(q_i[d] * k_j[d] * R_ij[d])            if j <= i else 0

Kgamma = Kd * gamma
Keta   = Kd * eta
Qgamma = Q * gamma
Bv     = beta[:,None] * Vv
Bk     = beta[:,None] * Kgamma
U      = A @ Bv
W      = A @ Bk
X      = U - W @ S.T
O      = scale * (Qgamma @ S.T + P0 @ X)
Snext  = gamma_{C-1}[None,:] * S + X.T @ Keta
```

`Aqk` is a BF16 materialization of `lower(scale*P0)`. `Akk` is the supplied
BF16 materialization of the row-wise inverse `A`; its forward construction may
have used mixed-precision block solves, so it is not interchangeable with a
fresh exact inverse. These statements describe the saved inputs, not work to
repeat inside backward.

The returned `dg` is with respect to `ell`, not the stored numeric `g`. After
forming the cumulative adjoint, return

```text
dg_j[d] = sum_{i=j..C-1} bar_ell_i[d]
```

with no extra `ln(2)` or `1/ln(2)` factor.

## Reference arithmetic recipe

Suffixes `_bf` and `_fp` describe the precision of these reference values at
a dependency boundary, not mandatory storage. Retain these distinctions when
using the recipe directly. An optimized alternative may change internal
precision, grouping, or fusion, provided all outputs still meet the required
accuracy; greater intermediate precision alone does not guarantee agreement.

### WY operands and forward state scan

For every chunk row:

```text
Bv_bf[i,r]       = RBF(F(beta[i]) * F(Vv[i,r]))
key_beta_bf[i,d] = RBF(F(Kd[i,d]) * F(beta[i]))
Bk_bf[i,d]       = RBF(F(key_beta_bf[i,d]) * E(g[i,d]))
Qgamma_bf[i,d]   = RBF(F(Q[i,d]) * E(g[i,d]))
Keta_bf[i,d]     = RBF(F(Kd[i,d]) * E(g[C-1,d] - g[i,d]))

U_bf = RBF(BFMM(Akk, Bv_bf))
W_bf = RBF(BFMM(Akk, Bk_bf))
```

`Bk_bf` has two BF16 boundaries: the BF16-by-BF16 `K*beta` product rounds
before it is promoted for multiplication by the FP32 exponential, and the
result rounds again before the matrix product. `Qgamma_bf` and `Keta_bf`
are independently rounded BF16 operands that may be produced where consumed.
The safe-gate column path independently forms the same `key_beta_bf` value
before applying its anchored exponential.

Initialize `S_live_fp` from FP32 `initial_state`. For chunks in increasing
order:

```text
H_bf      = RBF(S_live_fp)                     # save chunk-entry state
pred_fp   = BFMM(W_bf, H_bf.T)
X_fp      = F(U_bf) - pred_fp
X_bf      = RBF(X_fp)                          # save corrected value
update_fp = BFMM(X_bf.T, Keta_bf)              # complete product from zero
S_live_fp = E(g[C-1])[None,:] * S_live_fp + update_fp
```

The update consumes BF16 `X_bf`; the live state remains FP32 between chunks.

The reference completes `update_fp` from a zero tensor-core accumulator and
then combines it with the live state; the scalar update may use FP32 FMA.
Using `gamma_end * S_live_fp` as the product's initial accumulator, as in
`BFMMA(X_bf.T, Keta_bf, gamma_end * S_live_fp)`, has different rounding.
A final `dg` failure can originate in the forward `H_bf` and `X_bf` snapshots;
passing `dv` and `dh0` does not establish that those snapshots match.

### Output interaction and reverse state scan

The VJP through the local output interaction is

```text
dP0_fp        = lower(scale * BFMM(do, X_bf.T))
barX_local_bf = RBF(BFMM(Aqk.T, do))
```

`dP0_fp` is the FP32 adjoint of unscaled `P0`. Saved `Aqk` already contains
`scale`, so do not apply another scale in the `barX_local` path.

Initialize `dS_live_fp` from FP32 `dht`. For chunks in decreasing order:

```text
dH_bf  = RBF(dS_live_fp)
barX_fp = F(barX_local_bf) + BFMM(Keta_bf, dH_bf.T)
barX_bf = RBF(barX_fp)

add_fp = scale * BFMM(do.T, Qgamma_bf) - BFMM(barX_bf.T, W_bf)
dS_live_fp = E(g[C-1])[None,:] * dS_live_fp + add_fp
```

`dH_bf` feeds both the corrected-value and later key-gradient paths. Keep the
live adjoint FP32; after processing the first sequence chunk, store it directly
as FP32 `dh0 [V,K]`.

### Direct state/output gradients

```text
dq_state_fp = BFMM(do, H_bf) * E(g) * scale
dk_state_fp = BFMM(X_bf, dH_bf) * E(g[C-1] - g)

dg_state_fp[i,d] = F(Q[i,d])  * dq_state_fp[i,d]
                   - F(Kd[i,d]) * dk_state_fp[i,d]

state_dot_fp[d] = sum_r(F(H_bf[r,d]) * F(dH_bf[r,d]))
end_k[d] = state_dot_fp[d] * E(g[C-1,d])
           + sum_i(F(Kd[i,d]) * dk_state_fp[i,d])
dg_state_fp[C-1,d] += end_k[d]
```

`state_dot_fp[d]` contracts the BF16 chunk-entry state snapshot with the BF16
chunk-exit adjoint snapshot over the value axis, giving one FP32 value per key
coordinate. Promote both operands to FP32 before multiplying; every
BF16-by-BF16 product is then exact in FP32, and products and partial sums are
accumulated in FP32. The reduction order, value tiling, and FMA contraction are
not numerically significant here. Do not round the products, partial sums, or
the result to BF16, and do not substitute the FP32 live states for the BF16
snapshots. The Q/K and `barW` matrix products over V continue their FP32
tensor-core accumulators across value groups.

### WY right-hand side and saved-inverse VJP

```text
barW_bf  = -RBF(BFMM(barX_bf, H_bf))
barBv_fp = BFMM(Akk.T, barX_bf)
barBk_fp = BFMM(Akk.T, barW_bf)

dv_bf[i,r] = RBF(F(beta[i]) * barBv_fp[i,r])
gamma_beta[i,d] = E(g[i,d]) * F(beta[i])
Kgamma_fp[i,d] = F(Kd[i,d]) * E(g[i,d])
dk_rhs_fp[i,d] = barBk_fp[i,d] * gamma_beta[i,d]

db_rhs_fp[i] = 0
for each value tile vt in increasing order:
    db_rhs_fp[i] += sum_{r in vt}(barBv_fp[i,r] * F(Vv[i,r]))
for each key tile kt in increasing order:
    db_rhs_fp[i] += sum_{d in kt}(barBk_fp[i,d] * Kgamma_fp[i,d])
dg_rhs_fp[i,d] = (Kgamma_fp[i,d] * barBk_fp[i,d]) * F(beta[i])
```

Keep `barBv`, `barBk`, `dk_rhs`, `db_rhs`, and `dg_rhs` in FP32. `dv_bf` is the
final BF16 value gradient. The value and key tiles above are FP32 partial
groups whose width depends on the reference's selected configuration; they do
not fix physical storage or transfer tiles, and regrouping these FP32 partials
is subject only to output accuracy. The intra-chunk pair reductions below use
logical groups of 32 key coordinates.
Preserve the unrounded `Kgamma_fp` in the scalar VJPs and the displayed factor
association.

For the inverse VJP, first form a separately rounded key operand without beta:

```text
Kgamma_bf = RBF(Kgamma_fp)

barA0_fp = 0
for each value tile vt in increasing order:
    barA0_fp = BFMMA(barX_bf[:,vt], Vv[:,vt].T, barA0_fp)
for each key tile kt in increasing order:
    barA0_fp = BFMMA(barW_bf[:,kt], Kgamma_bf[:,kt].T, barA0_fp)

D_bf[i,j] = RBF(barA0_fp[i,j] * F(beta[j]))  if j < i
              BF16(0)                         otherwise
tmp_bf    = RBF(BFMM(D_bf, Akk.T))
dL_fp     = strict(-BFMM(Akk.T, tmp_bf))
```

The value and key products share one FP32 tensor-core accumulator. Add all
value tiles first, then each key tile in order; do not form independent full
value/key products and add once.
Both `D_bf` and `tmp_bf` are checker-visible BF16 boundaries; do not retain both
inverse products in FP32.

### Safe-gate intra-chunk VJP

The pair dependencies below use `R_ij` as algebraic shorthand. Evaluate the
ratios using the anchored schedule below, with FP32 `dP0_fp` and `dL_fp`:

```text
dq_pair[i,d] = sum_{j<=i} dP0[i,j] * Kd[j,d] * R_ij[d]

dk_first_unscaled[i,d] = sum_{j<i} dL[i,j] * Kd[j,d] * R_ij[d]
dk_first[i,d] = dk_first_unscaled[i,d] * F(beta[i])

dk_second[j,d] = sum_{i>=j} dP0[i,j] * Q[i,d] * R_ij[d]
                 + sum_{i>j} dL[i,j] * F(key_beta_bf[i,d]) * R_ij[d]

db_inv_tile[kt,i] = sum_{d in kt}(dk_first_unscaled[i,d] * F(Kd[i,d]))

dg_pair[i,d] = F(Q[i,d]) * dq_pair[i,d]
               + (dk_first[i,d] - dk_second[i,d]) * F(Kd[i,d])
```

For the active safe-gate arithmetic, group the 64 rows into four logical `BC=16`
subchunks and the 128 key coordinates into four logical `BK=32` tiles. These
groups determine gate anchors and numerical partials, not thread-block or
memory-transfer shapes. Diagonal blocks use row 8 as their midpoint gate anchor;
cross-subchunk row paths use the first row of the destination block, and column
paths use the last row of the source block. Factor each exponential ratio around
its anchor. For example,

```text
# One anchored row-path block; a is its gate-anchor row.
Kanch_fp[j,d] = F(Kd[j,d]) * E(g[a,d] - g[j,d])

dq_block_fp = TFMM(dP0_block_fp, Kanch_fp)
dk_first_unscaled_block_fp = TFMM(dL_block_fp, Kanch_fp)

dq_block_fp[i,d] *= E(g[i,d] - g[a,d])
dk_first_unscaled_block_fp[i,d] *= E(g[i,d] - g[a,d])
```

The analogous column-path contractions also use `TFMM`; cross-subchunk loops
continue their existing FP32 tensor-core accumulators.

The anchored factors are algebraically equal to `R_ij[d]` but have different
rounding from a direct exponent difference. In both diagonal and cross-block
column paths, form `key_beta_bf = RBF(Kd * beta)` first, promote it, and then
multiply by the anchored exponential. Keep that scaled operand FP32 at the
TF32 matrix-product boundary; do not replace the intermediate BF16 product
with `F(Kd) * F(beta)` or cast the scaled operand back to BF16. Row paths
instead apply beta to `dk_first_unscaled` after the contractions.

```text
# Key-beta contribution to one column-path block.
key_beta_bf[i,d] = RBF(F(Kd[i,d]) * F(beta[i]))
key_col_fp[i,d] = F(key_beta_bf[i,d]) * E(g[i,d] - g[a,d])

dk_second_L_block_fp = TFMM(dL_block_fp.T, key_col_fp)
dk_second_L_block_fp[j,d] *= E(g[a,d] - g[j,d])
```

The FP32 matrix operands enter tensor cores at TF32 input precision. Pair
contributions remain FP32 when combined with the state/WY gradients; they
are not separately stored BF16 tensors.

Reduce `dk_first_unscaled * Kd` before multiplying the first key path by beta.
Compute `db_inv_tile` independently for each of the four key tiles, yielding four
FP32 partials. Preserve the FP32 reduction grouping of those partials and
then add `db_rhs_fp` once. Do not cast either term to BF16.

`dg_pair` names the algebraic contribution. Preserve the final expression
below when combining it with the existing state/WY gradient, since regrouping
the terms changes FP32 rounding and scalar FMA contraction.

### Final accumulation and outputs

```text
dq_fp     = dq_pair + dq_state_fp
dk_base_fp = dk_state_fp + dk_rhs_fp
dk_fp     = (dk_first + dk_base_fp) + dk_second
db_fp     = reduce_key_tile_partials_fp32(db_inv_tile) + db_rhs_fp
dg_base_fp = dg_state_fp + dg_rhs_fp
dg_cum_fp = F(Q) * dq_pair + ((dk_first - dk_second) * F(Kd) + dg_base_fp)
dg_fp     = chunk_local_reverse_cumsum_fp32(dg_cum_fp, C)

return dq_fp, dk_fp, dv_bf, db_fp, dg_fp, dh0_fp
```

The reverse cumulative sum is inclusive, independent for every key coordinate,
and resets at each chunk boundary. There is no head reduction or output
postprocessing. The output dtypes are FP32 for `dq`, `dk`, `db`, `dg`, and
`dh0`, and BF16 only for `dv`.


