# dense_random: reproducible CPU round

`dense_random` is a C++20 reconstruction of the original periodic hard-disk
compression program. The application entry point and reusable simulation
foundations live under `src/`; CLI parsing, validation, initialization,
periodic cells, and independent oracles have direct unit-test boundaries. The
engine driver is being decomposed
incrementally from `dense_random.cpp`. The untouched source is archived as
`dense_random_legacy.cpp` (SHA-256
`1f6b8fba7f65a2a2f7e442c77736306e4dd886b862da3c8ca96357e53e86704e`);
it still refers to the unavailable historical headers and is not part of the
build.

Measured results and confidence intervals are in
[`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md); the predeclared methodology is
in [`BENCHMARK_PLAN.md`](BENCHMARK_PLAN.md). Scientific interpretation,
censoring rules, reproducibility limits, and the non-restart scope are stated
in [`SCIENTIFIC_SCOPE.md`](SCIENTIFIC_SCOPE.md).

## Build and verify

```bash
make release          # -O3 -march=native -flto, OpenMP
make debug            # assertions and symbols
make asan             # AddressSanitizer + UndefinedBehaviorSanitizer
make test
make asan-test
```

All variants disable floating-point contraction so native FMA selection cannot
change the seeded trajectory between release and diagnostic builds. The managed
execution environment rejects LeakSanitizer under ptrace, so `asan-test`
disables leak scanning only; AddressSanitizer and UndefinedBehaviorSanitizer
remain active.

The default engine is the exact event calendar and the default seed is the
fixed, verified-completing seed `42`. Every run prints parseable `INIT`,
`RESULT`, and `COUNTERS` records. The final checksum covers the ordered
coordinates, radius, and box. Every completed engine is checked independently
with an O(N^2), long-double, no-cell-list oracle.
That oracle uses a deterministic cyclic partition over the OpenMP runtime team
by default; integer counts and the finite long-double minimum are combined in
thread-index order. Use `--oracle-threads 1` for the original serial resource
profile or `--oracle-threads N` for an explicit bound (`0` means the runtime
default). This setting never changes the simulation engine, trajectory, or
reported engine thread count.

Add `--json` for one JSON line per engine. Its `timing_seconds` object separates
`initialization`, `compression`, per-engine state/cell `engine_setup`, overlap
`discovery`, serial `relaxation`, event `scheduler`, `production`
(`initialization + compression`), `validation`, and `total`. Compression starts
before the engine cell list and cached stencils are constructed. Use
`--skip-oracle` for large timing sweeps; the default still runs both
independent O(N^2) oracles, while a skipped JSON run emits `"valid": null` and
`"oracle": null`. Finite/in-box coordinates, cell membership, periodic
self-image geometry, and absence of source-predicate overlaps are checked
unconditionally with an O(N + local-neighbors) final pass.

## Run and compare

```bash
./dense_random run --engine scan-fast --seed 42 --particles 4096
./dense_random run --engine event --seed 42 --particles 4096 --skip-oracle --json

./dense_random run --engine all --seed 42 --particles 256 \
  --pf-in 0.35 --pf-end 0.45 --compression-a 250 \
  --epsilon-floor 0.001 --threads 6

make benchmark-smoke
make benchmark             # 30 seeds x 3 paired repeats; writes results/
```

`--engine all` initializes once, clones the same post-initialization RNG state,
then runs all four engines and reports baseline-relative speedups plus
exact/max-coordinate agreement.
Use `--output configuration.txt` to write coordinates (engine suffixes are
added for an `all` run). Coordinate sets are staged and checked before atomic
replacement, and no success record is emitted if staging fails. See
`./dense_random --help` for all controls.

Use `--manifest run.json` for an opt-in schema-v2 reproducibility sidecar. It
records the raw invocation, working directory and executable path, compiler and
named Make-profile metadata, every resolved scientific/control parameter,
selected locale/OpenMP environment values, initialization state and work
statistics, floating-point representation/rounding metadata, the actual oracle
team size, an RNG continuation probe,
initial/final state checksums,
oracle results, complete per-engine JSON records, and artifact paths. Seeds are
stored exactly as decimal strings in the authoritative parameter record; the
unchanged result-line `seed` field remains a JSON integer and therefore requires
an arbitrary-precision integer parser for values above 2^53. Nominal profile
flags do not capture caller-supplied `CPPFLAGS`, `CXXFLAGS`, or `LDFLAGS`, and
the continuation probe is not a serialized, restartable RNG state.
Coordinate and manifest targets are all staged before publication, each is
atomically replaced, and aliased targets are rejected. The separate renames do
not claim multi-file transactional atomicity if a later publish itself fails.

The primary `make benchmark` target uses `scripts/benchmark.py`, pins the six
physical cores, randomizes adjacent baseline/candidate order, retains timeouts
and nonzero exits, checksum-gates exact pairs, and reports clustered-bootstrap
confidence intervals for compression, accounted total, and observed process
wall time. Reports include per-engine completion, matched-pair coverage, and
the source commit/dirty state when the executable is inside a Git worktree.
Executable provenance is captured before the first child run and its path and
SHA-256 are verified again afterward; a mutation invalidates otherwise
successful timings. JSON and Markdown reports are written through checked
sibling temporary files, and aliased report paths are rejected before work
starts.
Override `BENCHMARK_SEEDS`, `BENCHMARK_REPEATS`, or `BENCHMARK_RESULTS_DIR`
from `make` when needed. The harness exits nonzero when any run fails even
though it still writes both reports; this is intentional so the stochastic
relocation cap cannot disappear from a speedup summary.

To compare two builds of the same engines after a refactor, use the separate
binary-parity harness:

```bash
PARITY_BASELINE=/path/to/pre-refactor/dense_random make parity
```

It randomizes adjacent baseline/candidate order for every engine, seed, and
repeat; requires exact state, oracle, and work-counter equality (apart from the
explicitly ignored `sqrt_calls` work counter); retains child failures; and
reports seed-clustered confidence intervals for compression, accounted total,
and observed process wall time. The default engineering no-regression gate
requires the lower 95% confidence bound for baseline/candidate time to be at
least 0.95 for every metric and engine. Both executables are hashed before and
after the campaign, and the JSON/Markdown reports are atomically replaced.
An optimization that deliberately changes measured work may add repeatable
`--ignore-counter NAME` options; every ignored name is recorded in both reports,
while state, oracle, and every other counter remain exact. The default ignores
only `sqrt_calls`, preserving the pre-refactor parity contract.

For custom experiments:

```bash
./scripts/benchmark.py \
  --engine scan-legacy --engine scan-fast --engine scan-omp --engine event \
  --baseline scan-legacy --seeds 1:31 --repeats 3 --n 4096 --threads 6 \
  --affinity 0-5 --env OMP_PROC_BIND=close --env OMP_PLACES=cores \
  --timeout 600 \
  --command-template '{program} run --engine {engine} --n {n} --seed {seed} --threads {threads} --json --no-output --skip-oracle' \
  --overlaps-key '' --valid-key '' \
  --json-out results/primary_4096.json \
  --markdown-out results/primary_4096.md
```

The engines are:

- `scan-legacy`: ascending full-particle overlap scans, `sqrt` distance tests,
  temporary neighbor vectors, per-particle radius writes, and full anchor
  copies.
- `scan-fast`: the same serial ordering and RNG stream, with squared-distance
  rejection guards, reusable buffers, one scalar radius, dirty-only anchor
  updates, and precomputed unique 3x3 cell stencils. Discovery enumerates each
  unordered within-cell or neighboring-cell pair once, flags both endpoints,
  and compacts representatives in ascending particle order. Once per radius it
  locates the first squared value for which `sqrt(d2) < 2*r` is false, then
  reuses that exact cutoff for pair tests. This preserves the source predicate
  even for tangencies, subnormal products, and squared-threshold overflow.
  During relocation it removes a particle once, tests rejected candidate
  coordinates while the particle is absent, and inserts only the accepted candidate; the
  final cell ordering and seeded trajectory remain bitwise identical to
  `scan-legacy`.
- `scan-omp`: `scan-fast` with only the cell-owned overlap-discovery traversal
  parallelized. Relaxed atomic endpoint flags are compacted serially in
  particle-index order, so thread count does not change work counters,
  relaxation order, or the checksum. Small systems can be slower because of
  OpenMP overhead. On the Ryzen 5 9600X use `--threads 6`;
  letting libgomp use all 12 SMT threads is much slower because this workload
  creates a team at every radius step. Explicit team sizes are scoped to each
  parallel region, and the caller's OpenMP dynamic setting is restored.
- `event`: replaces every-radius full-particle discovery scans with a
  precomputed discrete-radius bucket calendar. Unordered pair events carry
  their scheduling epoch in a compact 16-byte record; an event is stale when
  either endpoint moved at a later step. Each due bucket is consumed before any
  move, its endpoints are compacted in ascending particle order, and the
  unchanged `scan-fast` serial relaxation follows. Consumed bucket storage is
  released because past steps can never be scheduled again. Dirty particles
  invalidate old events and trigger local read-only rescheduling; deterministic
  queue/staleness thresholds rebuild only the calendar, never the linked-cell
  grid.

Relocation draws both displacement components through one paired RNG operation.
It performs the same two `mt19937_64` transitions and scalar conversions in the
same order, but updates RNG bookkeeping once; tests lock both coordinates and
the following stream value against two independent scalar draws.

`COUNTERS` and JSON split `distance_checks` into `discovery_distance_checks`,
`relaxation_distance_checks`, and `scheduler_distance_checks`. Event runs also
report candidate/scheduled/valid/stale events, dirty generation bumps, local
refreshes, rebuilds, dropped entries, peak queue size, and the final queue size.
`sqrt_calls` counts legacy contact confirmations, event-scheduler distance
evaluations, and the one or two source square roots used by optimized engines
to construct each radius cutoff. These are honest
executed-work counters, not model-level invariants: `scan-legacy` performs
directed scans with early exits, whereas `scan-fast` and `scan-omp` test each
local unordered discovery pair once.

The test suite locks the seed-42 `mt19937_64` stream and explicit
integer-to-double conversion with known answers. Dedicated initializer tests
lock lattice-MC and RSA coordinates, work counters, RNG continuation, repeat
determinism, zero-sweep behavior, independent no-overlap validation, and
failure paths. The suite also checks complete state, oracle, and counter
equality for OpenMP team sizes 1, 2, 3, 4, and the runtime default under
multiple binding/dynamic/schedule environments.

The default initializer places disks on a deterministic near-square
non-overlapping lattice and applies seeded hard-disk Monte Carlo sweeps in a
seeded shuffled visit order. `--init rsa` enables true random sequential
adsorption; near its jamming density it can exhaust `--rsa-attempts`, so
lattice-MC is the robust default.

Both initializers are preparation protocols, not equilibrium samplers. Finite
lattice-MC sweeps can retain the rectangular seed grid, and preparation,
compression, and relocation work are not physical time. Hard-cap exhaustion is
a censored or failed realization; it must remain in ensemble and performance
accounting. Use `scripts/lattice_memory.py` and
`scripts/cap_sensitivity.py` for checkpointed sensitivity reports, and see
[`SCIENTIFIC_SCOPE.md`](SCIENTIFIC_SCOPE.md) before making structural,
ensemble, dynamical, bitwise-portability, or restart claims.

Linked-cell construction validates the squared grid size before allocating any
grid vectors. It rejects grids whose empty fixed metadata (occupant-vector
headers, nine-cell stencils, and stencil counts) would exceed 128 MiB, or whose
cell IDs would exceed the signed-integer representation, with
`std::invalid_argument`. This ceiling is about two million empty cells on the
supported 64-bit toolchain—roughly 390 times the default 4096-particle grid—so
normal trajectories and cell ordering are unchanged while pathological dilute
geometries fail deterministically instead of through `std::bad_alloc`.

## Reconstructed semantics

At each radius increment, an “overlapping representative” is every particle
that overlaps at least one other particle, collected in ascending index order.
For each representative, its current periodic 3x3 cell neighborhood is frozen;
the list includes the representative itself. Every listed particle is forced
to take at least one random displacement, sampled in the same square
`[-2r, 2r]^2` as the source, and retries are always centered on that particle's
position at the end of the previous compression step. A swap-with-last cell
layout makes removal O(1); cell width is at least the final diameter, making
the 3x3 search complete.

The unavailable historical `Cells_2D_PBC` implementation prevents a claim of
bit-for-bit compatibility with its internal list ordering. Swap-delete ordering
is a deterministic, source-shaped reconstruction; equivalence claims in this
round are between the four engines operating on that shared ordering. Self-tests
compare every engine's representatives with a structurally independent O(N²)
pair scan before each relaxation step and require zero overlaps afterward.
That scanner does not call the cell list, optimized contact helper, event
calendar, or final oracle. Debug runs enable the same checks automatically for
`N <= 128`; self-test also forces frequent calendar rebuilds and covers strict
tangency, adjacent `nextafter` values, and periodic edge/corner pairs.

The per-step reference scan intentionally reproduces the source program's
double-precision `sqrt(d2) < 2*r` decision so it can verify trajectory
equivalence. Final `valid` is a separate, more conservative physical check:
its long-double minimum-image geometry can classify an extremely near-contact
pair as overlapping even when the rounded double-precision source predicate
classifies it as tangent. Both contracts have explicit regression tests; the
stricter final oracle never changes the generated trajectory.
