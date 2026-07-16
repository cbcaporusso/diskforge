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

The raw artifacts were generated under `/tmp`; rerunning the commands above
recreates workspace-local reports with the same harness configuration.
