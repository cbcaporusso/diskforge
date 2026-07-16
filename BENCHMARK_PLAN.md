# Dense-random optimization benchmark plan

This plan is intentionally fixed before collecting headline timings. The source
algorithm is stochastic and rejection-heavy, so a single wall-clock run is not
evidence of a speedup.

## Semantic tiers

Results must be reported separately:

1. **Source-shaped baseline**: reconstructed serial linked-cell algorithm,
   including the original behavior that every particle in each overlapping
   representative's 3x3-cell neighborhood is relocated at least once.
2. **Exact CPU optimizations**: same radius schedule, representative order,
   neighbor order, floating-point contact predicate, random-number stream, and
   accepted trajectory. Candidate changes include allocation reuse, guarded
   squared-distance rejection, scalar radius storage, dirty-only anchor updates,
   and read-only parallel overlap discovery.
3. **Event-driven exact scheduler**: replaces empty full-system scans with
   versioned pair events on the same discrete radius schedule. Relaxation remains
   serial and source-ordered.
4. **Algorithm-changing variants**: deduplicated moves, colored parallel
   relaxation, alternative initialization, RNG changes, GPU batching, or a
   different minimizer. These can be useful, but cannot inherit exact-trajectory
   claims from tiers 1-3.

The unmodified `dense_random.cpp` snapshot is not itself a runnable baseline:
`Disk_PBC.h`, `Cells_2D_PBC.h`, `Utils.h`, and their implementations were not
provided. It is retained as `dense_random_legacy.cpp` for provenance.

## Correctness gates

Every performance candidate must pass:

- warning-clean release build and an ASan/UBSan debug build;
- deterministic CLI seed that is printed in every result;
- independent O(N^2) minimum-image overlap oracle on final configurations;
- finite coordinates in `[0, box)`, exact particle count, target radius and
  packing fraction;
- cell membership and neighbor-completeness tests, including periodic edges and
  corners;
- exact fixed-seed differential comparison for semantics-preserving variants;
- known-answer RNG/derived-geometry/checksum tests and OpenMP equality across
  explicit and runtime-default team sizes without leaking runtime settings;
- explicit timeout and proposal cap for rejection-heavy initialization and
  relaxation;
- no output-file collisions between seeds or concurrent runs.

Near-contact tests include exact tangency, adjacent `nextafter` values,
subnormal products, and squared-threshold overflow. A squared-distance test is
used only to reject `d2 > (2*r)^2`; all remaining cases evaluate the source
predicate `sqrt(d2) < 2*r`.

## Workloads

Primary:

- `N=4096`, `PF=0.5 -> 0.6`, `r_end=0.5`, all 2536 source radius increments;
- fixed serialized starting configurations, so compression is compared on
  identical inputs;
- at least 30 predeclared seeds, paired across engines.

Secondary:

- initialization and compression timed separately;
- constant-density sizes 256, 1024, 4096, 16384, and 65536;
- snapshots near PF 0.50, 0.55, 0.59, and 0.60;
- periodic-boundary, high-cell-occupancy, near-tangent, and high-rejection
  adversarial cases;
- CPU overlap discovery with 1, 2, 3, 6 physical cores and 12 SMT threads;
- GPU latency at `N=4096` and throughput for batches of independent simulations.

The commented one-million-particle case is attempted only after memory estimates
and smaller scaling runs succeed. Timeouts and failed runs remain in the report.

## Metrics and statistics

Primary metrics:

- compression wall time per valid configuration;
- end-to-end wall time per valid configuration;
- valid configurations per second.

Diagnostic metrics:

- neighbor distance checks, random proposals, rejected proposals, forced moves,
  full-system scans, scheduled/invalidated events;
- initialization, overlap discovery, relaxation, validation, and output time;
- peak RSS and major page faults;
- CPU thread count and affinity;
- GPU allocation, transfer, kernel, synchronization, and total time.

For each seed, compute `T_baseline / T_candidate`. Report the median, geometric
mean, 5th/95th percentiles, and a seed-clustered bootstrap 95% confidence
interval. A headline speedup is accepted only if the lower confidence bound is
greater than one for the primary workload. Run order is randomized in paired
AB/BA blocks; best-run or ratio-of-minima claims are forbidden.

Every report also gives attempted/completed/failed runs per engine and the
fraction of scheduled baseline/candidate pairs that both completed and matched
the configured equivalence field. The machine manifest records the executable's
Git repository, commit, and dirty state when those can be established without
guessing; copied binaries outside a worktree are labeled unavailable. The
manifest is captured before scheduling, and the resolved executable path and
SHA-256 are checked again after the last child; a mutation invalidates the
campaign. Report destinations must be distinct and are atomically replaced
from checked sibling temporary files.

Thread results include speedup and parallel efficiency. GPU results are compared
against the best measured CPU implementation, not only the serial legacy
baseline, and kernel-only GPU timing is secondary to end-to-end timing.

## Build and machine record

The current machine is an AMD Ryzen 5 9600X (6 cores/12 threads, AVX-512) with an
NVIDIA GeForce RTX 5060 Ti 16 GiB. GCC 13.3 maps `-march=native` to `znver4`.
CUDA builds must use `/usr/local/cuda-12.8/bin/nvcc -arch=sm_120`; the default
CUDA 12.0 compiler cannot target this GPU.

Final timing requires a quieter session than the initial audit: swap was nearly
full, the host load was variable, hardware performance counters were restricted,
and the GPU was driving the desktop. Provisional measurements from that state
are useful for engineering decisions but are labeled as such.
