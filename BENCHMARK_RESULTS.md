# Dense-random optimization results

Results collected on 2026-07-16 with the benchmark-snapshot release binary:

- CPU: AMD Ryzen 5 9600X, 6 physical cores / 12 threads
- compiler: GCC 13.3, `-O3 -march=native -flto -ffp-contract=off`
- binary SHA-256:
  `dbc08497f584c58754bd30f37d0d8b059cb066fef2ccc66591f2bf69e0550245`
- workload: `N=4096`, `PF=0.5 -> 0.6`, 2536 radius increments
- seeds: 1 through 30
- repeats: 3 per seed and candidate
- affinity: CPUs 0-5, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`
- ordering: randomized adjacent baseline/candidate AB/BA blocks
- statistics: per-seed median ratios and 10,000-sample seed-clustered bootstrap

The comparison baseline is the self-contained `scan-legacy` reconstruction, not
the unbuildable archived source. The historical headers and implementations were
not supplied, so no result is labeled as a timing of the original executable.

A subsequent numerical audit replaced bare squared-contact tests with a
legacy-equivalent guarded predicate and made the event calendar search
`sqrt(d2)` against diameters. All established checksums and output bytes were
unchanged. A five-seed, three-repeat `N=4096` diagnostic found no measurable
regression: pre/post geometric-mean compression ratios were 1.008 for
`scan-fast` and 1.008 for `event` (ratios above one favor the corrected build).
These short unpinned diagnostics do not replace the primary benchmark below.

## Refactor parity before and after deep optimization

The refactor used a locked executable from commit `c29e413` as its performance
and numerical baseline:

- baseline SHA-256:
  `dbc08497f584c58754bd30f37d0d8b059cb066fef2ccc66591f2bf69e0550245`;
- preoptimization refactor SHA-256:
  `5786d54a480551a386cd102af370348448d27bd05a3e5962206f02ca564d87fd`;
- final optimized SHA-256:
  `a7ea37d942da443d4faaf7eadb824c427ea6e3c02ad3b41aa710f3601cbbbe1a`.

Before any deep optimization, a pinned campaign covered all four engines, 11
predeclared completing seeds, and three paired repeats. All 132 pairs had
identical physical state, oracle, and counters apart from the newly introduced
`sqrt_calls` instrumentation. Every engine passed the predeclared 0.95 lower-CI
no-regression gate. Baseline/candidate compression ratios were 0.9915
`scan-legacy`, 0.9952 `scan-fast`, 1.0303 `scan-omp`, and 1.0086 `event`.
This established performance parity before optimization work began.

After the exact optimizations, the same 11-seed x 3-repeat x 4-engine campaign
again matched all 132 pairs. The final comparison ignores only three explicitly
changed work-accounting fields—`sqrt_calls`, `distance_checks`, and
`discovery_distance_checks`—while requiring exact state, oracle, and every
other counter:

| Engine | Final compression ratio vs locked baseline (95% CI) | Process-wall ratio (95% CI) |
|---|---:|---:|
| `scan-legacy` | **1.0081x** [1.0055, 1.0109] | **1.0078x** [1.0052, 1.0106] |
| `scan-fast` | **1.1662x** [1.1591, 1.1736] | **1.1624x** [1.1554, 1.1697] |
| `scan-omp` | **1.0766x** [1.0513, 1.0938] | **1.0729x** [1.0479, 1.0896] |
| `event` | **1.0935x** [1.0857, 1.1001] | **1.0880x** [1.0804, 1.0943] |

Thus every final engine is demonstrably faster than its own pre-refactor path;
none merely relies on the 5% engineering tolerance.

A separate oracle-enabled five-seed x two-repeat campaign exercised the full
default workflow. The parallel deterministic long-double oracle preserved all
validation results and raised total ratios to 1.249x for
`scan-legacy`, 2.024x for `scan-fast`, 2.404x for `scan-omp`, and 2.554x for
`event`. Compression ratios in that campaign agreed with the production-only
result above.

The final exact optimizations were:

1. cache relocation candidate neighborhoods without changing candidate order;
2. enumerate each unordered discovery pair once and atomically flag endpoints;
3. cache the exact guarded squared-contact cutoff once per radius;
4. parallelize the independent O(N^2) long-double oracle deterministically;
5. compact event records from 24 to 16 bytes and reclaim consumed buckets;
6. draw paired displacement components with the same two RNG transitions but
   one bookkeeping update;
7. keep cold manifest rendering outside hot-path LTO and use the measured
   single-partition LTO layout.

Rejected experiments are part of the result: explicit local-counter batching
regressed `event`/OpenMP, squared event scheduling changed unfavorable code
layout despite exact states, and a persistent OpenMP team had a poor
risk/reward balance for the serial-relaxation workload. They were not retained.

### Post-audit cell-grid capacity change

The fixed linked-cell metadata safety ceiling was subsequently raised from
64 MiB to 128 MiB so the requested `N=1048576`, `PF=0.5` grid can retain its
original 1283-by-1283 cell partition. This expands only the constructor's
accepted allocation range; grids already accepted by the 64 MiB build use the
same dimensions, ordering, and hot paths. The capacity-expanded release binary
has SHA-256
`2af285bdbc6e598d88151ff6c8ec73aff35373026cc5e6e262ab2a85350e3b06`.

A fresh comparison against the final optimized 64 MiB binary covered the same
11 completing seeds, three repeats, and four engines. All 132/132 pairs matched
exactly in state, oracle, and every non-ignored counter, and every timing metric
passed the predeclared 0.95 no-regression gate:

| Engine | Compression ratio vs 64 MiB build (95% CI) | Process-wall ratio (95% CI) |
|---|---:|---:|
| `scan-legacy` | 0.9928 [0.9815, 1.0025] | 0.9930 [0.9816, 1.0026] |
| `scan-fast` | 1.0013 [0.9969, 1.0055] | 1.0012 [0.9968, 1.0058] |
| `scan-omp` | 0.9932 [0.9726, 1.0073] | 0.9931 [0.9725, 1.0075] |
| `event` | 0.9978 [0.9962, 0.9991] | 0.9978 [0.9953, 1.0007] |

An allocation smoke run at `N=1048576`, `PF=0.5`, and zero compression steps
completed with 219364 KiB peak resident memory. This smoke establishes that the
target grid can be allocated and validated; it is not a performance or
completion claim for the full `PF=0.3 -> 0.5` protocol.

## Scientific sensitivity audits

The preparation-memory campaign ran 8 seeds at each of 10 sweep counts from 0
through 256, for 80/80 validated zero-compression runs. Each run's v2 manifest
attested the requested sweep/move protocol, `N * sweeps` initialization trials,
acceptance/RNG statistics, and equality of initial, final, and independently
recomputed state fingerprints. Coordinate SHA-256 and pre/post executable,
harness, and helper hashes were also stable.

For the actual rectangular initializer, medians across the eight predeclared
seeds were:

| MC sweeps | Rectangular Bragg mean power | Peak minus local spectral background | Circular-mean-aligned RMS / diameter | Acceptance fraction |
|---:|---:|---:|---:|---:|
| 0 | 1.0000 | 1.0000 | 0.0000 | undefined |
| 8 (default) | 0.22367 | 0.22342 | 0.35082 | 0.28569 |
| 32 | 0.009462 | 0.009144 | 0.63036 | 0.27104 |
| 64 | 0.000478 | 0.000256 | 0.88121 | 0.26621 |
| 128 | 0.000197 | -0.000167 | 1.23103 | 0.26465 |
| 256 | 0.000305 | -0.000027 | 1.73712 | 0.26318 |

The independent-uniform reference power at `N=4096` is `1/N = 0.000244`,
but it is not an interacting-hard-disk null. The local-background contrast is
therefore the more relevant fixed-mode control. These results show strong
residual rectangular registry at the default eight sweeps and no resolved
fixed-grid peak above the local background by 128-256 sweeps. They do not prove
equilibrium, ergodicity, or independence.

The cap-sensitivity campaign revisited the three seeds censored at the primary
one-million relocation-trial cap. All 12 scheduled runs had strict,
machine-classified outcomes and stable binary/harness evidence:

| Seed | Observed minimum-completing-cap bracket | Completed-state fingerprint |
|---:|---:|---:|
| 9 | `(1,000,000, 2,000,000]` | `0x68b81cc43c0aeb7e` |
| 13 | `(10,000,000, +infinity)` | no completion observed |
| 26 | `(2,000,000, 5,000,000]` | `0xa708f8ef97b97a80` |

All repeated completions at higher caps retained the same fingerprint, and no
completion-monotonicity contradiction occurred. Thus seeds 9 and 26 were not
physical failures; they were censored by the computational cap. Any ensemble
or speedup over only the 27 one-million-cap completers remains explicitly
conditional on completion.

## Primary paired result

Speedup is reconstructed-legacy time divided by candidate time. The table shows
the geometric mean and seed-clustered bootstrap 95% confidence interval over 27
matched completing seeds and 81 paired repeats per candidate.

| Candidate | Compression | Production (init + compression) | Observed process wall |
|---|---:|---:|---:|
| `scan-fast` | **3.537x** [3.507, 3.568] | **3.524x** [3.493, 3.556] | **3.510x** [3.479, 3.541] |
| `scan-omp`, 6 cores | **6.480x** [6.379, 6.577] | **6.427x** [6.327, 6.526] | **6.371x** [6.273, 6.466] |
| `event` | **8.874x** [8.711, 9.033] | **8.757x** [8.595, 8.913] | **8.648x** [8.492, 8.796] |

For `event` compression, the median per-seed speedup was 8.906x, with a
5th-95th percentile range of 8.104x-9.488x.

## Event versus the best scan baseline

A separate direct 30-seed x 3-repeat paired run compared `event` with the
six-physical-core `scan-omp` engine:

| Metric | Event speedup over 6-core OpenMP |
|---|---:|
| Compression | **1.355x** [1.342, 1.368] |
| Production | **1.349x** [1.336, 1.363] |
| Observed process wall | **1.343x** [1.331, 1.357] |

Thus the event scheduler improves not only on the serial reconstruction but also
on the best measured faithful multicore scan implementation.

## Completion and correctness

The source-shaped relocation can enter a locally infeasible rejection loop.
Every exact engine uses the same finite one-million-trial safety cap.

- Seeds 9, 13, and 26 reached the cap in every engine and repeat.
- Completion was 27/30 seeds (90%).
- The primary report contains 486 successful and 54 retained nonzero runs.
- No failed seed was retried, replaced, or removed from the report.
- Speedups are conditional on the 27 matched seeds for which both baseline and
  candidate completed.

The timing sweep skipped the quadratic oracle to keep validation from masking
the optimized compute time, but required matching final checksums for every
successful exact pair. A separate oracle-enabled 30-seed pass then established:

- 54/54 successful `scan-fast`/`event` outputs had `valid=true`;
- every successful output had zero overlapping pairs;
- all matched `scan-fast` and `event` checksums were identical;
- the same three seeds reached the same relocation cap;
- there were no checksum/equivalence exclusions.

Additional verification:

- warning-clean release and debug builds;
- AddressSanitizer and UndefinedBehaviorSanitizer self-tests pass;
- release/debug/ASan self-test checksum:
  `0xf24084dada512ddb`;
- no-argument default (`event`, seed 42) completes and passes the independent
  oracle, checksum `0x706d9db1c8213c8b`;
- forced event-calendar rebuilds, periodic edges/corners, strict tangency, and
  adjacent `nextafter` cases are covered;
- small debug and self-test runs compare every engine's due representative set
  with a cell-list-independent O(N²) scan before relaxation and require zero
  overlaps afterward.

## Why it is faster

Representative seed 1, identical final checksum
`0x11dc1f338883b164`:

| Work counter | `scan-legacy` | `event` |
|---|---:|---:|
| Full-particle overlap scans | 10,387,456 | 0 |
| Discovery distance checks | 62,688,072 | 0 |
| Scheduler distance checks | 0 | 154,634 |
| Total distance checks | 74,129,298 | 11,595,860 |
| Temporary neighbor vectors | 14,283,826 | 0 |
| Cell removals/additions | 3,890,164 each | 43,594 each |
| Per-particle radius writes | 10,387,456 | 0 |
| Anchor writes | 10,387,456 | 30,817 |

The event engine scheduled 15,515 entries: 3,104 valid, 6,441 stale, and
5,970 discarded by one deterministic rebuild. Peak queued events were 6,362
and the final queue was empty.

The largest exact changes were:

1. reject clearly separated pairs with squared distances, confirm the source
   `sqrt(d2) < 2*r` predicate near contact, and reuse/precompute cell-neighbor
   stencils;
2. remove a particle once, query rejected candidate coordinates directly, and
   insert only the accepted coordinate;
3. store the monodisperse radius once and update only dirty anchors;
4. replace 2536 global overlap scans with a versioned discrete-radius event
   calendar while preserving serial relaxation/RNG order;
5. use a one-box periodic-wrap fast path with the original formula as fallback.

## Hardware-path decisions

- Six physical CPU cores were useful for scan discovery, but the serial event
  engine was still about 1.35x faster end-to-end.
- Do not use all 12 SMT threads for `scan-omp` on this CPU. A diagnostic seed
  measured about 35 s at 12 threads versus about 0.24 s at 6 because a thread
  team is launched at every radius step.
- A faithful FP64 CUDA prototype on the RTX 5060 Ti was a no-go: the CPU was
  66.3x faster at `G=1` and still 1.95x faster at `G=512`, even before GPU
  transfers and outer scheduling. FP32 crossed over only for large independent
  batches and did not have adequate global-coordinate resolution.
- Held-out PGO testing added only about 2.3%; it was not made part of the
  reproducible default build.

## Reproduction

```bash
make release
make test
make asan-test
make benchmark
```

`make benchmark` writes the primary JSON and Markdown reports under `results/`.
It deliberately exits nonzero if any run reaches the relocation cap, while
still preserving the reports.

Raw reports used for this summary:

| Artifact | SHA-256 |
|---|---|
| Primary timing JSON | `cc105df22022872d4e67932e7a1132400c024c83be9021f1726383a1ed404a99` |
| Primary timing Markdown | `fe86b347a078d2d1b9ea80a1d36fb8a961a2ed1c5f10c568051a0b9b7bc11b07` |
| Oracle-validation JSON | `929a54470b15a10a59b2cb7dbe94a596d3ab448a99406de1e37a56f30fe020d3` |
| Oracle-validation Markdown | `c67989065343180eb06dd6d20addb361d9236fa02d859681da0a84ce56f5c924` |
| Event-vs-OpenMP JSON | `e82ab38c9fc3b44c750124c513e2aa44e15961ac0f0a2f7d4b897c4019395702` |
| Event-vs-OpenMP Markdown | `1e48a4b87f969c7f97b0db787ea14b46c8489a87ea588ae364baed32778220e7` |
| Preoptimization parity JSON | `6efc191471cc5ac77654be84e77cac1681fc6390416e644de08e2151d6381d02` |
| Preoptimization parity Markdown | `263e8ac404356514302aca6e846d7e8614b27a55576a306a3b8d4b5061aaaa6a` |
| Final parity JSON | `4fa272042c71dd88ce604849d29ddf80470835b51bf416b23547b30cf98fd281` |
| Final parity Markdown | `f2d46e597ee9891e8fd46b81bcf8a29302c7163f990c28112276384d4ba964bc` |
| Final oracle workflow JSON | `0c03a575dcc54c9632605b2c25b4d10873930f7494d37fd6025d89d7c875c6bf` |
| Final oracle workflow Markdown | `eade3cec67243cb64b09064a7ed84b13e7297bbb74f0dfe8e797e6effa259257` |
| 128 MiB capacity parity JSON | `6a784b561015a539c701f2eefe932ee40bf1d574e2d5c1e3582c7f3fa7aa5ae1` |
| 128 MiB capacity parity Markdown | `5cd3f568a09db88b20fea31e582860c957af3dd55b54831fac0fcf92e9ad27bc` |
| Lattice-memory JSON | `a6419339034a606bca0c079fc8818b8dca3bf4a82861faacb0ed621f0d28c90d` |
| Cap-sensitivity JSON | `7ef8f7a2d8fdec795abb09e9dec487acf85e8a6d446f0fa37cd8f816a7f3e443` |

The final parity and scientific-audit artifacts were written under the ignored
workspace `results/` directory; earlier primary artifacts were generated under
`/tmp`. Rerunning the commands above recreates them.
