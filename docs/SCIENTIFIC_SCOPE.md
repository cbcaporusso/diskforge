# Scientific scope and reporting contract for DiskForge

DiskForge constructs non-overlapping periodic hard-disk configurations.
It is a deterministic computational preparation and compression workflow once
the executable, parameters, environment, and seed are fixed. It is not a
physical dynamics integrator, and its work counters are not units of physical
time.

## Preparation protocols are not equilibrium samplers

`lattice-mc` starts from the deterministic near-square rectangular grid used by
the initializer, then applies a finite number of seeded hard-disk Monte Carlo
sweeps. Finite sweep count can retain registry with that grid or other
structural correlations. Neither the default eight sweeps nor an acceptance
fraction demonstrates equilibration, ergodicity, or independence between
seeds.

`rsa` is random sequential adsorption and is likewise a nonequilibrium
preparation protocol. Near its jamming regime it can exhaust its finite
per-particle attempt cap.

Compression steps and forced relocation trials are algorithmic operations, not
a physical trajectory. Structural or ensemble claims should therefore show
sensitivity to at least initializer, sweep count, move scale, independent
seeds, and relevant size and packing-fraction choices.

The initializer-memory diagnostic isolates preparation by setting the initial
and final packing fractions equal:

```bash
./scripts/lattice_memory.py \
  --program ./diskforge \
  --seeds 1:9 \
  --sweeps 0,1,2,4,8,16,32,64,128,256 \
  --json-out results/lattice_memory.json
```

It reports reciprocal modes of the actual rectangular seed grid, a local
reciprocal-mode background contrast, and a circular-mean-translation-aligned,
label-resolved RMS displacement. Its three density-scaled directional probes
are independently rounded and are not claimed to form a triangular reciprocal
triad or shell. The independent-uniform `1/N` power is not an interacting
hard-disk null. Loss of these diagnostics is evidence against simple fixed-grid
registry but is not sufficient evidence for equilibrium.

## Hard caps create censored realizations

`--rsa-attempts`, `--max-trials`, and `--max-steps` are computational safety
caps. Exhaustion is a censored or failed realization, not a completed sample
and not a physical outcome. The standalone executable emits no success
coordinate or complete manifest for a capped run.

Scientific and performance reports must count every attempted seed as
completed, cap-exhausted, timed out, or otherwise failed. Statistics over
completers alone are conditional summaries and can be selection-biased. The
relocation-cap diagnostic records exact commands and outcomes at increasing
caps, retains state-fingerprint evidence for completions, and reports observed
censor brackets without calling them confidence intervals:

```bash
./scripts/cap_sensitivity.py \
  --program ./diskforge \
  --seeds 1:14 \
  --caps 100000,1000000,2000000,5000000,10000000 \
  --json-out results/cap_sensitivity.json
```

Its interval interpretation assumes that the executable and effective
environment remain fixed, the run is deterministic, and the cap is the only
changed parameter. The application checksum is a 64-bit diagnostic
fingerprint, not a collision-resistant proof of state identity.

## Scope of numerical equivalence

Bitwise engine-equivalence claims apply within the same executable, starting
from the same initialized state and parameters, under the tested IEEE binary64
environment and default round-to-nearest mode. The current test matrix covers
the documented compiler/runtime build and listed OpenMP configurations.
`-ffp-contract=off` removes contraction as one source of drift; it does not
guarantee identical bits across compiler or standard-library versions,
platform `libm` or `long double` implementations, CPUs selected by
`-march=native`, architectures, floating-point modes, code revisions, or
release and diagnostic binaries.

The independent final oracle intentionally uses long-double geometry. Its
minimum-distance value can therefore vary with the platform long-double
implementation even when the binary64 trajectory agrees.

Performance equivalence is a statistical engineering claim, not an identity.
The binary-comparison harness uses paired adjacent runs, exact non-timing
result gates, seed-clustered bootstrap intervals, executable hashes, and a
predeclared no-regression threshold. Reports must retain failures and matched
pair coverage.

## Provenance exports are not restart checkpoints

Coordinate files and schema-v2 manifests are provenance exports. The current
CLI has no `--input` or `--restart` workflow and makes no historical
input-format compatibility guarantee. The archived source depends on
unavailable historical headers; `scan-legacy` names the reconstructed reference
engine and does not imply compatibility with an unavailable old binary.

`initialization.rng.continuation_probe_next_raw` is a one-value known-answer
probe, not serialized `std::mt19937_64` state. An exact step-boundary restart
would require a versioned representation of ordered positions, anchors, radius
and step, cell-member ordering or a proven canonical reconstruction, and the
full RNG state and index (or an exact versioned draw offset), together with
source and executable identity. None of those restart guarantees is currently
claimed.

Manifest build flags are the nominal named Make-profile flags. Caller-supplied
`CPPFLAGS`, `CXXFLAGS`, and `LDFLAGS` are not captured. Result-line 64-bit
integers retain exact decimal lexemes in the JSON file but require an
arbitrary-precision JSON consumer to remain exact; the authoritative manifest
seed is also stored as a decimal string.

Artifact staging provides atomic visibility per replaced file after successful
close. A multi-engine coordinate set plus manifest is not a multi-file
transaction, publication is not claimed crash-durable, and concurrent writers
are outside the supported workflow.
