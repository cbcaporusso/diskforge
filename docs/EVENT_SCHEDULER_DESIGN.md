# Exact discrete-radius event scheduler

The compression schedule has only 2536 discrete radii. Between particle moves,
pair distances are constant, so scanning all `N` particles at every radius is
unnecessary. Each unordered nearby pair can instead be scheduled at the first
discrete step where the source predicate `distance < 2*r` becomes true.

This scheduler accelerates overlap discovery only. It does not parallelize or
reorder the serial stochastic relaxation.

## Radius calendar

Precompute the radii by evaluating the source recurrence sequentially and
applying the same final clamp. Do not use an analytic inversion:

```cpp
r[k + 1] = min(r[k] + 1/(5000*r[k]) - 1/(5000*r_end) + 5e-6,
               r_end);
```

For a fixed pair, evaluate `d = sqrt(d2)` exactly as in the source predicate,
then search `diameter[k] = 2*r[k]` with `upper_bound`. Searching squared
diameters is not equivalent at floating-point contact boundaries. The strict
upper bound is required because exact tangency does not satisfy the source's
strict overlap predicate.

The fixed step universe favors a bucket calendar over a heap:

```cpp
struct PairEvent {
    uint32_t a;
    uint32_t b;
    uint64_t generation_a;
    uint64_t generation_b;
};

std::vector<std::vector<PairEvent>> events_at_step;
```

## Initialization

Enumerate every unordered pair in the current 3x3 linked-cell neighborhood
without modifying the grid. Schedule a pair only when its distance is below the
final diameter. The 3x3 stencil is complete only when the cell width is at least
the final diameter; this is a runtime assertion, not an implicit assumption.

## Per-step processing

At radius step `k`:

1. Consume the entire bucket before moving any particle.
2. Discard an event if either saved particle generation is stale.
3. Confirm the pair overlap predicate in debug builds.
4. Mark both endpoints in a representative bitset.
5. Enumerate representatives in ascending particle ID.
6. Run the source-shaped relaxation unchanged.

The source-shaped ordering constraints are important:

- obtain each representative's current neighbor list only when that
  representative is reached;
- preserve linked-list neighbor order;
- force the first trial for every listed neighbor, including self and currently
  non-overlapping particles;
- preserve duplicate processing, RNG calls, and the previous-step anchor;
- update anchors only after the entire radius step.

## Versioning and local refresh

Every successfully relocated particle is dirty, even when it ends in the same
cell. A particle processed multiple times in one radius step needs only one
generation increment after that step because the event calendar is not queried
during relaxation.

After relaxation:

1. increment every distinct dirty particle's generation;
2. update its previous-step anchor to the final accepted position;
3. enumerate each dirty particle's final 3x3 neighborhood;
4. schedule dirty-unchanged pairs once and dirty-dirty pairs only from the lower
   labeled dirty endpoint.

Old events touching a dirty endpoint become stale automatically. Events between
two unchanged particles remain valid.

## Rebuild policy

Stale events can accumulate. Rebuild future buckets read-only when any
deterministic threshold is crossed, for example:

```text
dirty_count > N/3
or queued_events > max(4*N, 3*live_count_at_last_rebuild)
or stale_events > max(N, 2*valid_events)
```

Never clear and re-add the spatial grid during a scheduler rebuild. Rebuilding
the linked lists changes later neighbor ordering, RNG consumption, and the final
trajectory.

## Inductive correctness condition

After every processed radius step:

- positions, anchors, linked-cell order, and RNG state match the scan engine;
- every pair capable of overlapping before `r_end` has one live future event;
- any additional entries are stale by generation;
- an independent all-pairs oracle finds no current overlap.

If no live event is due, a full scan would be empty and neither engine consumes
random numbers. If events are due, batching their endpoints and enumerating them
in ascending order reproduces the scan representative list. The unchanged
serial relaxation then produces the same state, and local rescheduling restores
the invariant.

Small debug runs and self-tests compare the calendar representative bitset with
a direct O(N²) pair scan before every move and require no overlap after
relaxation. The reference scan implements periodic distance and
`sqrt(d2) < 2*r` locally; it does not reuse the linked cells or optimized
predicate. Stress cases include periodic edges/corners, exact tangency and
adjacent `nextafter` values, dirty particles that remain in their original
cell, repeated moves of one particle in a step, and deliberately frequent
calendar rebuilds.
