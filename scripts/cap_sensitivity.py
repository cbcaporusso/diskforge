#!/usr/bin/env python3
"""Measure deterministic relocation-cap sensitivity without treating censoring as failure.

The harness runs each configured seed at every cap in increasing order.  A
relocation-cap exhaustion supplies a strict lower bound, a completed run
supplies an inclusive upper bound, and timeouts or unrelated errors supply no
bound.  Reports retain bounded stream excerpts plus full byte counts and
SHA-256 digests so the derived intervals remain auditable without
accumulating child output in memory.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import shlex
import string
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Mapping, Pattern, Sequence

import benchmark


SCHEMA_NAME = "dense_random.cap_sensitivity"
SCHEMA_VERSION = 2
DEFAULT_COMMAND_TEMPLATE = (
    "{program} run --engine {engine} --n {n} --seed {seed} "
    "--threads {threads} --max-trials {cap} --json --no-output --skip-oracle"
)
DEFAULT_CAP_EXHAUSTED_REGEX = (
    r"ERROR: relocation trial limit exhausted for particle "
    r"(?P<particle>[0-9]+)\n"
)
DEFAULT_CAP_EXHAUSTED_RETURNCODE = 2
DEFAULT_MAX_RUNS = 10_000
HARD_MAX_RUNS = 1_000_000
DEFAULT_RETAINED_STREAM_BYTES = 65_536
HARD_MAX_RETAINED_STREAM_BYTES = 16 * 1024 * 1024
MAX_PARTICLE_COUNT = (1 << 31) - 1
STREAM_READ_CHUNK_BYTES = 1 << 20
FNV_FINGERPRINT_PATTERN = re.compile(r"0x[0-9a-f]+")
SUPPORTED_TEMPLATE_FIELDS = frozenset(
    {"program", "engine", "seed", "cap", "n", "threads"}
)
MAX_SIZE_T = (1 << (8 * struct.calcsize("P"))) - 1
RELEVANT_ENVIRONMENT_KEYS = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "GLIBC_TUNABLES",
        "GOMP_CPU_AFFINITY",
        "KMP_AFFINITY",
        "KMP_BLOCKTIME",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "MALLOC_ARENA_MAX",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OMP_DYNAMIC",
        "OMP_NUM_THREADS",
        "OMP_PLACES",
        "OMP_PROC_BIND",
        "OMP_SCHEDULE",
        "OMP_THREAD_LIMIT",
        "OPENBLAS_NUM_THREADS",
        "PATH",
        "ROCR_VISIBLE_DEVICES",
        "SLURM_CPU_BIND",
        "SLURM_CPUS_PER_TASK",
        "TMPDIR",
        "TZ",
        "VECLIB_MAXIMUM_THREADS",
    }
)
RELEVANT_ENVIRONMENT_PREFIXES = (
    "BLIS_",
    "DENSE_RANDOM_",
    "GOMP_",
    "KMP_",
    "MALLOC_",
    "MKL_",
    "NUMEXPR_",
    "OMP_",
    "OPENBLAS_",
    "SLURM_",
    "VECLIB_",
)


class ConfigurationError(ValueError):
    """Raised before child execution when the requested campaign is invalid."""


def require_safe_report_path(
    value: str,
    *,
    protected_paths: Sequence[Path],
) -> Path:
    """Reject a report target that aliases an input executable or this script."""

    report = benchmark.resolved_output_path(value)
    if report.exists() and not report.is_file():
        raise ConfigurationError(
            f"--json-out exists and is not a regular file: {value!r}"
        )
    for protected in protected_paths:
        aliased = report == protected.resolve(strict=False)
        if not aliased:
            try:
                aliased = os.path.samefile(report, protected)
            except (FileNotFoundError, NotADirectoryError):
                pass
            except OSError as error:
                raise ConfigurationError(
                    f"cannot compare report and protected path: {error}"
                ) from error
        if aliased:
            raise ConfigurationError(
                f"--json-out must not alias protected input {str(protected)!r}"
            )
    return report


def parse_integer_groups(
    groups: Iterable[str],
    *,
    name: str,
    minimum: int,
    maximum: int,
    max_values: int,
) -> list[int]:
    """Parse bounded integers and Python-style ``start:stop[:step]`` ranges."""

    if max_values < 1:
        raise ConfigurationError(f"maximum {name} value count must be positive")

    values: list[int] = []
    try:
        for group in groups:
            for raw_token in group.split(","):
                token = raw_token.strip()
                if not token:
                    continue
                if ":" not in token:
                    if len(values) >= max_values:
                        raise ConfigurationError(
                            f"{name} expansion exceeds hard limit {max_values}"
                        )
                    values.append(int(token, 0))
                    continue
                parts = token.split(":")
                if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
                    raise ConfigurationError(f"invalid {name} range: {token!r}")
                start = int(parts[0], 0)
                stop = int(parts[1], 0)
                step = int(parts[2], 0) if len(parts) == 3 and parts[2] else 1
                if step == 0:
                    raise ConfigurationError(
                        f"zero step in {name} range: {token!r}"
                    )
                expanded = range(start, stop, step)
                count = len(expanded)
                if count > max_values - len(values):
                    raise ConfigurationError(
                        f"{name} expansion exceeds hard limit {max_values}"
                    )
                values.extend(expanded)
    except ConfigurationError:
        raise
    except OverflowError as error:
        raise ConfigurationError(
            f"{name} range is too large to expand safely: {error}"
        ) from error
    except ValueError as error:
        raise ConfigurationError(f"invalid {name} integer: {error}") from error

    if not values:
        raise ConfigurationError(f"at least one {name} is required")
    out_of_range = [value for value in values if value < minimum or value > maximum]
    if out_of_range:
        raise ConfigurationError(
            f"{name} values must be in [{minimum}, {maximum}]: {out_of_range}"
        )
    duplicates = [
        value
        for value, count in collections.Counter(values).items()
        if count > 1
    ]
    if duplicates:
        raise ConfigurationError(f"duplicate {name} values are not allowed: {duplicates}")
    return values


def parse_command_template(template: str) -> list[str]:
    try:
        tokens = shlex.split(template)
    except ConfigurationError:
        raise
    except ValueError as error:
        raise ConfigurationError(f"invalid command template: {error}") from error
    if not tokens:
        raise ConfigurationError("command template is empty")

    fields: set[str] = set()
    formatter = string.Formatter()
    try:
        for token in tokens:
            for _, field_name, _, _ in formatter.parse(token):
                if field_name is None:
                    continue
                if field_name not in SUPPORTED_TEMPLATE_FIELDS:
                    supported = ", ".join(sorted(SUPPORTED_TEMPLATE_FIELDS))
                    raise ConfigurationError(
                        f"unsupported command-template field {field_name!r}; "
                        f"supported: {supported}"
                    )
                fields.add(field_name)
    except ValueError as error:
        raise ConfigurationError(f"invalid command-template formatting: {error}") from error

    missing = {"program", "seed", "cap"} - fields
    if missing:
        raise ConfigurationError(
            "command template must contain placeholders: "
            + ", ".join(f"{{{field}}}" for field in sorted(missing))
        )
    return tokens


def expand_command(
    template_tokens: Sequence[str],
    *,
    program: str,
    engine: str,
    seed: int,
    cap: int,
    n: int,
    threads: int,
    affinity: str | None,
    taskset_program: str,
) -> list[str]:
    replacements = {
        "program": program,
        "engine": engine,
        "seed": str(seed),
        "cap": str(cap),
        "n": str(n),
        "threads": str(threads),
    }
    try:
        command = [token.format_map(replacements) for token in template_tokens]
    except (KeyError, IndexError, ValueError) as error:
        raise ConfigurationError(f"cannot expand command template: {error}") from error
    if affinity:
        command = [taskset_program, "--cpu-list", affinity, *command]
    return command


def empty_result_evidence(*, checksum_key: str) -> dict[str, Any]:
    return {
        "result": None,
        "result_json_line": None,
        "checksum_key": checksum_key,
        "checksum": None,
        "parse_error": None,
        "checksum_error": None,
    }


def optional_result_evidence(stdout: str, *, checksum_key: str) -> dict[str, Any]:
    evidence = empty_result_evidence(checksum_key=checksum_key)
    try:
        result, line_number = benchmark.parse_one_json_object_line(stdout)
    except benchmark.ResultParseError as error:
        evidence["parse_error"] = str(error)
        return evidence

    try:
        # Python's decoder accepts NaN and Infinity as extensions, but the
        # report is strict JSON. Preserve the raw stream instead of allowing a
        # non-finite child value to make final report serialization fail.
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as error:
        evidence["parse_error"] = f"result is not strict finite JSON: {error}"
        return evidence

    evidence["result"] = result
    evidence["result_json_line"] = line_number
    try:
        checksum = benchmark.get_path(result, checksum_key)
    except KeyError:
        evidence["checksum_error"] = (
            f"checksum field {checksum_key!r} is missing"
        )
    else:
        if not isinstance(checksum, str) or FNV_FINGERPRINT_PATTERN.fullmatch(
            checksum
        ) is None:
            evidence["checksum_error"] = (
                f"checksum field {checksum_key!r} must match 0x[0-9a-f]+ exactly"
            )
        else:
            evidence["checksum"] = checksum
    return evidence


def seed_identity_matches(actual: Any, expected: int) -> bool:
    """Accept an exact integer or its canonical unsigned decimal spelling."""

    if isinstance(actual, bool):
        return False
    if isinstance(actual, int):
        return actual == expected
    if isinstance(actual, str):
        return actual == str(expected)
    return False


def validate_completed_evidence(
    evidence: Mapping[str, Any],
    *,
    engine: str,
    seed: int,
    n: int,
    identity_check: bool,
) -> tuple[str | None, str | None]:
    if evidence["parse_error"] is not None:
        return "json_parse_error", str(evidence["parse_error"])
    result = evidence["result"]
    if not isinstance(result, Mapping):
        return "json_parse_error", "child result is not a JSON object"
    if identity_check:
        for field in ("engine", "seed", "n"):
            try:
                actual = benchmark.get_path(result, field)
            except KeyError:
                return "result_mismatch", f"required identity field {field!r} is missing"
            if field == "seed":
                matches = seed_identity_matches(actual, seed)
                expected: Any = seed
            elif field == "engine":
                matches = isinstance(actual, str) and actual == engine
                expected = engine
            else:
                matches = (
                    isinstance(actual, int)
                    and not isinstance(actual, bool)
                    and actual == n
                )
                expected = n
            if not matches:
                return (
                    "result_mismatch",
                    f"result {field}={actual!r}, expected {expected!r}",
                )
    if evidence["checksum_error"] is not None:
        return "checksum_error", str(evidence["checksum_error"])
    return None, None


def classify_completed_process(
    *,
    returncode: int,
    stdout: str | None,
    stderr: str | None,
    stdout_byte_count: int,
    stdout_truncated: bool,
    stderr_truncated: bool,
    cap_exhausted_pattern: Pattern[str],
    cap_exhausted_returncode: int,
    checksum_key: str,
    engine: str,
    seed: int,
    n: int,
    identity_check: bool,
) -> dict[str, Any]:
    evidence = empty_result_evidence(checksum_key=checksum_key)
    streams_untruncated = not stdout_truncated and not stderr_truncated
    stderr_match = (
        cap_exhausted_pattern.fullmatch(stderr)
        if streams_untruncated and stderr is not None
        else None
    )
    cap_contract = {
        "expected_returncode": cap_exhausted_returncode,
        "returncode_matches": returncode == cap_exhausted_returncode,
        "stdout_empty": stdout_byte_count == 0,
        "stdout_untruncated": not stdout_truncated,
        "stderr_untruncated": not stderr_truncated,
        "stderr_complete_utf8": stderr is not None,
        "stderr_exact_fullmatch": stderr_match is not None,
    }
    classified: dict[str, Any] = {
        "status": "error",
        "error_kind": None,
        "error": None,
        "cap_exhausted_particle": None,
        "cap_exhausted_match": None,
        "cap_exhaustion_contract": cap_contract,
        **evidence,
    }

    if returncode != 0:
        cap_contract_satisfied = (
            returncode == cap_exhausted_returncode
            and stdout_byte_count == 0
            and streams_untruncated
            and stdout is not None
            and stderr_match is not None
        )
        if cap_contract_satisfied:
            particle = stderr_match.groupdict().get("particle")
            try:
                particle_number = int(particle) if particle else None
            except ValueError:
                particle_number = None
            classified.update(
                {
                    "status": "cap_exhausted",
                    "cap_exhausted_particle": particle_number,
                    "cap_exhausted_match": stderr_match.group(0),
                }
            )
            return classified
        failed_terms = [
            key
            for key in (
                "returncode_matches",
                "stdout_empty",
                "stdout_untruncated",
                "stderr_untruncated",
                "stderr_complete_utf8",
                "stderr_exact_fullmatch",
            )
            if not cap_contract[key]
        ]
        message = (
            f"process exited with status {returncode}; strict cap-exhaustion "
            f"contract failed: {', '.join(failed_terms)}"
        )
        classified.update(
            {"error_kind": "nonzero_exit", "error": message}
        )
        return classified

    if stdout_truncated:
        classified.update(
            {
                "error_kind": "stdout_truncated",
                "error": (
                    "completed stdout exceeded the retained-byte limit; "
                    "increase --retain-stream-bytes to validate the JSON result"
                ),
            }
        )
        return classified
    if stdout is None:
        classified.update(
            {
                "error_kind": "stdout_encoding_error",
                "error": "completed stdout is not valid UTF-8",
            }
        )
        return classified

    evidence = optional_result_evidence(stdout, checksum_key=checksum_key)
    classified.update(evidence)

    error_kind, message = validate_completed_evidence(
        evidence,
        engine=engine,
        seed=seed,
        n=n,
        identity_check=identity_check,
    )
    if error_kind is not None:
        classified.update({"error_kind": error_kind, "error": message})
        return classified
    classified["status"] = "completed"
    return classified


def summarize_spooled_stream(
    stream: BinaryIO, *, retained_byte_limit: int
) -> tuple[dict[str, Any], str | None]:
    """Hash a disk-backed stream and retain only a bounded head/tail excerpt."""

    stream.flush()
    stream.seek(0)
    digest = hashlib.sha256()
    byte_count = 0
    while True:
        chunk = stream.read(STREAM_READ_CHUNK_BYTES)
        if not chunk:
            break
        digest.update(chunk)
        byte_count += len(chunk)

    truncated = byte_count > retained_byte_limit
    if not truncated:
        prefix_limit = byte_count
        suffix_limit = 0
    else:
        prefix_limit = (retained_byte_limit + 1) // 2
        suffix_limit = retained_byte_limit - prefix_limit

    stream.seek(0)
    prefix = stream.read(prefix_limit)
    suffix = b""
    if suffix_limit:
        stream.seek(-suffix_limit, os.SEEK_END)
        suffix = stream.read(suffix_limit)

    complete_text: str | None = None
    utf8_error: str | None = None
    if not truncated:
        try:
            complete_text = prefix.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            utf8_error = str(error)

    raw_sha256 = digest.hexdigest()
    evidence = {
        "byte_count": byte_count,
        "sha256": raw_sha256,
        "raw_bytes_sha256": raw_sha256,
        "retained_byte_limit": retained_byte_limit,
        "retained_byte_count": len(prefix) + len(suffix),
        "truncated": truncated,
        "retention_policy": "complete-or-split-prefix-suffix",
        "retained_prefix_byte_count": len(prefix),
        "retained_prefix_utf8_replace": prefix.decode("utf-8", errors="replace"),
        "retained_suffix_byte_count": len(suffix),
        "retained_suffix_utf8_replace": suffix.decode("utf-8", errors="replace"),
        "complete_utf8_valid": None if truncated else complete_text is not None,
        "complete_utf8_error": utf8_error,
    }
    return evidence, complete_text


def executable_snapshot(executable: Path) -> dict[str, Any]:
    """Capture a per-run executable identity without trusting path stability."""

    snapshot: dict[str, Any] = {
        "path": str(executable),
        "sha256": None,
        "size_bytes": None,
        "mtime_ns": None,
        "device": None,
        "inode": None,
        "error": None,
    }
    try:
        stat = executable.stat()
        digest = benchmark.sha256_file(executable)
        if digest is None:
            raise OSError("SHA-256 computation failed")
    except OSError as error:
        snapshot["error"] = str(error)
    else:
        snapshot.update(
            {
                "sha256": digest,
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "device": stat.st_dev,
                "inode": stat.st_ino,
            }
        )
    return snapshot


def snapshots_match(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    fields = ("sha256", "size_bytes", "device", "inode")
    return (
        before.get("error") is None
        and after.get("error") is None
        and all(before.get(field) == after.get(field) for field in fields)
    )


def run_case(
    *,
    run_index: int,
    command: Sequence[str],
    engine: str,
    seed: int,
    cap: int,
    n: int,
    timeout_seconds: float,
    working_directory: str,
    child_environment: Mapping[str, str],
    cap_exhausted_pattern: Pattern[str],
    cap_exhausted_returncode: int,
    retained_stream_bytes: int,
    checksum_key: str,
    identity_check: bool,
    executable: Path,
) -> dict[str, Any]:
    started_at = benchmark.utc_now()
    start = time.perf_counter()
    record: dict[str, Any] = {
        "run_index": run_index,
        "seed": seed,
        "cap": cap,
        "engine": engine,
        "command": list(command),
        "command_display": shlex.join(command),
        "working_directory": working_directory,
        "started_at": started_at,
        "finished_at": None,
        "timeout_seconds": timeout_seconds,
        "harness_wall_seconds": None,
        "returncode": None,
        "stdout": None,
        "stderr": None,
        "status": "error",
        "error_kind": "launch_error",
        "error": None,
        "cap_exhausted_particle": None,
        "cap_exhausted_match": None,
        "cap_exhaustion_contract": None,
        "result": None,
        "result_json_line": None,
        "checksum_key": checksum_key,
        "checksum": None,
        "parse_error": None,
        "checksum_error": None,
        "executable_before": None,
        "executable_after": None,
        "executable_unchanged_during_run": False,
    }
    before = executable_snapshot(executable)
    record["executable_before"] = before
    try:
        with tempfile.TemporaryFile(
            mode="w+b", prefix="dense-random-cap-stdout-"
        ) as stdout_spool, tempfile.TemporaryFile(
            mode="w+b", prefix="dense-random-cap-stderr-"
        ) as stderr_spool:
            try:
                completed = subprocess.run(
                    list(command),
                    stdout=stdout_spool,
                    stderr=stderr_spool,
                    timeout=timeout_seconds,
                    check=False,
                    cwd=working_directory,
                    env={**os.environ, **child_environment},
                )
            except subprocess.TimeoutExpired:
                completed = None
                record.update(
                    {
                        "status": "timeout",
                        "error_kind": "timeout",
                        "error": f"exceeded {timeout_seconds:g} seconds",
                    }
                )
            except OSError as error:
                completed = None
                record["error"] = str(error)

            stdout_evidence, stdout_text = summarize_spooled_stream(
                stdout_spool, retained_byte_limit=retained_stream_bytes
            )
            stderr_evidence, stderr_text = summarize_spooled_stream(
                stderr_spool, retained_byte_limit=retained_stream_bytes
            )
            record["stdout"] = stdout_evidence
            record["stderr"] = stderr_evidence

            if completed is not None:
                record["returncode"] = completed.returncode
                record.update(
                    classify_completed_process(
                        returncode=completed.returncode,
                        stdout=stdout_text,
                        stderr=stderr_text,
                        stdout_byte_count=int(stdout_evidence["byte_count"]),
                        stdout_truncated=bool(stdout_evidence["truncated"]),
                        stderr_truncated=bool(stderr_evidence["truncated"]),
                        cap_exhausted_pattern=cap_exhausted_pattern,
                        cap_exhausted_returncode=cap_exhausted_returncode,
                        checksum_key=checksum_key,
                        engine=engine,
                        seed=seed,
                        n=n,
                        identity_check=identity_check,
                    )
                )
    finally:
        after = executable_snapshot(executable)
        record["executable_after"] = after
        record["executable_unchanged_during_run"] = snapshots_match(before, after)
        record["harness_wall_seconds"] = time.perf_counter() - start
        record["finished_at"] = benchmark.utc_now()
    return record


def checksum_identity(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def derive_seed_analysis(seed: int, runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ordered = sorted(runs, key=lambda run: int(run["cap"]))
    exhausted_caps = [
        int(run["cap"]) for run in ordered if run["status"] == "cap_exhausted"
    ]
    completed = [run for run in ordered if run["status"] == "completed"]
    completed_caps = [int(run["cap"]) for run in completed]
    noninformative = [
        {"cap": int(run["cap"]), "status": str(run["status"])}
        for run in ordered
        if run["status"] in {"timeout", "error"}
    ]

    lower_exclusive = max(exhausted_caps) if exhausted_caps else None
    upper_inclusive = min(completed_caps) if completed_caps else None
    completion_violations: list[dict[str, Any]] = []
    reversed_pairs = [
        {"completed_cap": completed_cap, "higher_exhausted_cap": exhausted_cap}
        for completed_cap in completed_caps
        for exhausted_cap in exhausted_caps
        if exhausted_cap > completed_cap
    ]
    if reversed_pairs:
        completion_violations.append(
            {
                "code": "cap_exhaustion_after_completion",
                "detail": (
                    "a higher cap exhausted after a lower cap completed; deterministic "
                    "monotone stopping is contradicted"
                ),
                "observations": reversed_pairs,
            }
        )

    fingerprints: dict[str, dict[str, Any]] = {}
    for run in completed:
        identity = checksum_identity(run["checksum"])
        entry = fingerprints.setdefault(
            identity, {"state_fingerprint": run["checksum"], "caps": []}
        )
        entry["caps"].append(int(run["cap"]))
    fingerprint_groups = sorted(
        fingerprints.values(), key=lambda group: group["caps"][0]
    )
    fingerprint_violations: list[dict[str, Any]] = []
    if len(fingerprint_groups) > 1:
        fingerprint_violations.append(
            {
                "code": "completed_state_fingerprint_mismatch",
                "detail": (
                    "completed caps produced different non-cryptographic FNV-style "
                    "state fingerprints; completed-state invariance is contradicted"
                ),
                "observations": fingerprint_groups,
            }
        )

    warnings: list[dict[str, Any]] = []
    if noninformative:
        warnings.append(
            {
                "code": "noninformative_runs_present",
                "detail": "timeouts and unrelated errors contribute no censor bound",
                "observations": noninformative,
            }
        )

    monotone = not completion_violations
    if not monotone:
        interval_kind = "inconsistent_observations"
    elif lower_exclusive is not None and upper_inclusive is not None:
        interval_kind = "interval_censored"
    elif lower_exclusive is not None:
        interval_kind = "right_censored"
    elif upper_inclusive is not None:
        interval_kind = "left_censored"
    else:
        interval_kind = "uninformative"

    point_identified = None
    if (
        monotone
        and lower_exclusive is not None
        and upper_inclusive is not None
        and lower_exclusive + 1 == upper_inclusive
    ):
        point_identified = upper_inclusive

    return {
        "seed": seed,
        "outcomes": [
            {
                "cap": int(run["cap"]),
                "status": str(run["status"]),
                "state_fingerprint": (
                    run["checksum"] if run["status"] == "completed" else None
                ),
            }
            for run in ordered
        ],
        "status_counts": dict(
            collections.Counter(str(run["status"]) for run in ordered)
        ),
        "completion_monotonicity": {
            "consistent_with_observations": monotone,
            "violations": completion_violations,
            "warnings": warnings,
        },
        "completed_state_fingerprint_invariance": {
            "invariant_across_completed_caps": not fingerprint_violations,
            "fingerprint_kind": (
                "64-bit FNV-style state fingerprint; non-cryptographic and not "
                "collision-resistant"
            ),
            "violations": fingerprint_violations,
            "fingerprint_groups": fingerprint_groups,
        },
        "censor_interval": {
            "kind": interval_kind,
            "lower": (
                {"value": lower_exclusive, "inclusive": False}
                if lower_exclusive is not None
                else None
            ),
            "upper": (
                {"value": upper_inclusive, "inclusive": True}
                if upper_inclusive is not None
                else None
            ),
            "point_identified_under_monotonicity": point_identified,
            "informative_exhausted_caps": exhausted_caps,
            "informative_completed_caps": completed_caps,
            "noninformative_runs": noninformative,
        },
    }


def build_summary(
    runs: Sequence[Mapping[str, Any]], analyses: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    completion_inconsistent = [
        int(analysis["seed"])
        for analysis in analyses
        if not analysis["completion_monotonicity"]["consistent_with_observations"]
    ]
    fingerprint_inconsistent = [
        int(analysis["seed"])
        for analysis in analyses
        if not analysis["completed_state_fingerprint_invariance"][
            "invariant_across_completed_caps"
        ]
    ]
    return {
        "run_count": len(runs),
        "seed_count": len(analyses),
        "run_status_counts": dict(
            collections.Counter(str(run["status"]) for run in runs)
        ),
        "censor_interval_counts": dict(
            collections.Counter(
                str(analysis["censor_interval"]["kind"])
                for analysis in analyses
            )
        ),
        "completion_monotonicity_consistent_seed_count": (
            len(analyses) - len(completion_inconsistent)
        ),
        "seeds_with_completion_monotonicity_violations": completion_inconsistent,
        "completed_state_fingerprint_invariant_seed_count": (
            len(analyses) - len(fingerprint_inconsistent)
        ),
        "seeds_with_completed_state_fingerprint_mismatch": fingerprint_inconsistent,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run dense_random at increasing relocation-trial caps and emit an "
            "auditable censoring report."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--program", default="./dense_random")
    parser.add_argument("--engine", default="event")
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--seeds",
        action="append",
        default=[],
        metavar="GROUP",
        help="comma-separated seeds or start:stop[:step] ranges",
    )
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument(
        "--caps",
        action="append",
        default=[],
        metavar="GROUP",
        help=(
            "comma-separated caps or start:stop[:step] ranges; default "
            "100,1000,10000,100000,1000000 when omitted"
        ),
    )
    parser.add_argument("--cap", action="append", type=int, default=[])
    parser.add_argument(
        "--max-runs",
        type=int,
        default=DEFAULT_MAX_RUNS,
        help=(
            "hard limit for range expansion and the seed-by-cap schedule; "
            f"absolute ceiling {HARD_MAX_RUNS}"
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="atomically publish a running report after this many recorded runs",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--retain-stream-bytes",
        type=int,
        default=DEFAULT_RETAINED_STREAM_BYTES,
        help=(
            "maximum stdout bytes and stderr bytes retained per run; full byte "
            "counts and SHA-256 digests are always recorded; hard ceiling "
            f"{HARD_MAX_RETAINED_STREAM_BYTES}"
        ),
    )
    parser.add_argument("--command-template", default=DEFAULT_COMMAND_TEMPLATE)
    parser.add_argument("--checksum-key", default="state.checksum")
    parser.add_argument(
        "--cap-exhausted-regex",
        default=DEFAULT_CAP_EXHAUSTED_REGEX,
        help=(
            "exact full-stderr regex; optional named group 'particle' is recorded"
        ),
    )
    parser.add_argument(
        "--cap-exhausted-returncode",
        type=int,
        default=DEFAULT_CAP_EXHAUSTED_RETURNCODE,
        help="only this exact exit status can classify as cap_exhausted",
    )
    parser.add_argument("--affinity", metavar="CPU_LIST")
    parser.add_argument("--taskset-program", default="taskset")
    parser.add_argument(
        "--env", action="append", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument(
        "--compiler-command", default=os.environ.get("CXX", "c++")
    )
    parser.add_argument(
        "--no-identity-check",
        action="store_true",
        help="do not require result engine, seed, and n fields to match",
    )
    parser.add_argument(
        "--json-out",
        help="required atomic JSON report path",
    )
    parser.add_argument("--self-test", action="store_true")
    return parser


def validate_arguments(
    args: argparse.Namespace,
) -> tuple[
    list[int], list[int], list[str], dict[str, str], Pattern[str], Path
]:
    if not 1 <= args.max_runs <= HARD_MAX_RUNS:
        raise ConfigurationError(
            f"--max-runs must be in [1, {HARD_MAX_RUNS}]"
        )
    if args.checkpoint_every < 1:
        raise ConfigurationError("--checkpoint-every must be positive")
    seed_groups = list(args.seeds) + [str(seed) for seed in args.seed]
    if not seed_groups:
        seed_groups = ["1:10"]
    seeds = parse_integer_groups(
        seed_groups,
        name="seed",
        minimum=0,
        maximum=2**64 - 1,
        max_values=args.max_runs,
    )

    cap_groups = list(args.caps) + [str(cap) for cap in args.cap]
    if not cap_groups:
        cap_groups = ["100,1000,10000,100000,1000000"]
    caps = sorted(
        parse_integer_groups(
            cap_groups,
            name="cap",
            minimum=1,
            maximum=MAX_SIZE_T,
            max_values=args.max_runs,
        )
    )
    if len(seeds) > args.max_runs // len(caps):
        raise ConfigurationError(
            f"seed-by-cap schedule exceeds --max-runs={args.max_runs}"
        )
    if not 1 <= args.n <= MAX_PARTICLE_COUNT:
        raise ConfigurationError(
            f"--n must be in [1, {MAX_PARTICLE_COUNT}]"
        )
    if args.threads < 0:
        raise ConfigurationError("--threads cannot be negative")
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        raise ConfigurationError("--timeout must be finite and positive")
    if not (
        0 <= args.retain_stream_bytes <= HARD_MAX_RETAINED_STREAM_BYTES
    ):
        raise ConfigurationError(
            "--retain-stream-bytes must be in "
            f"[0, {HARD_MAX_RETAINED_STREAM_BYTES}]"
        )
    if not 1 <= args.cap_exhausted_returncode <= 255:
        raise ConfigurationError(
            "--cap-exhausted-returncode must be in [1, 255]"
        )
    if not args.checksum_key:
        raise ConfigurationError("--checksum-key cannot be empty")
    if not args.json_out or args.json_out == "-":
        raise ConfigurationError("--json-out must name a file for atomic output")
    executable = benchmark.resolve_executable(args.program)
    if executable is None or benchmark.sha256_file(executable) is None:
        raise ConfigurationError(
            f"--program could not be resolved and hashed: {args.program!r}"
        )
    require_safe_report_path(
        args.json_out,
        protected_paths=(
            executable,
            Path(__file__).resolve(),
            Path(benchmark.__file__).resolve(),
        ),
    )
    child_environment = benchmark.parse_environment(args.env)
    template_tokens = parse_command_template(args.command_template)
    try:
        pattern = re.compile(args.cap_exhausted_regex)
    except re.error as error:
        raise ConfigurationError(f"invalid --cap-exhausted-regex: {error}") from error

    # Exercise formatting before running any child.
    expand_command(
        template_tokens,
        program=args.program,
        engine=args.engine,
        seed=seeds[0],
        cap=caps[0],
        n=args.n,
        threads=args.threads,
        affinity=args.affinity,
        taskset_program=args.taskset_program,
    )
    return seeds, caps, template_tokens, child_environment, pattern, executable


def effective_environment_evidence(
    overrides: Mapping[str, str],
) -> dict[str, Any]:
    inherited_prefixed_keys = {
        key
        for key in os.environ
        if key.startswith(RELEVANT_ENVIRONMENT_PREFIXES)
    }
    keys = sorted(
        RELEVANT_ENVIRONMENT_KEYS | inherited_prefixed_keys | set(overrides)
    )
    inherited = {key: os.environ.get(key) for key in keys}
    effective = {
        key: overrides[key] if key in overrides else inherited[key] for key in keys
    }
    return {
        "relevant_keys": keys,
        "inherited_relevant_environment": inherited,
        "explicit_child_overrides": dict(sorted(overrides.items())),
        "effective_child_environment": effective,
    }


def build_campaign_configuration(
    args: argparse.Namespace,
    *,
    seeds: Sequence[int],
    caps: Sequence[int],
    schedule: Sequence[Mapping[str, Any]],
    working_directory: str,
    environment_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "program": args.program,
        "resolved_program": str(
            benchmark.resolve_executable(args.program)
        ),
        "engine": args.engine,
        "n": args.n,
        "threads": args.threads,
        "seeds": list(seeds),
        "caps": list(caps),
        "scheduled_run_count": len(schedule),
        "max_runs": args.max_runs,
        "checkpoint_every": args.checkpoint_every,
        "timeout_seconds": args.timeout,
        "retained_stream_bytes_per_stream": args.retain_stream_bytes,
        "stream_spooling": (
            "disk-backed temporary files; bounded complete-or-split-prefix-suffix "
            "retention; SHA-256 covers every raw byte"
        ),
        "retained_text_decoding": (
            "retained excerpts use UTF-8 replacement decoding; complete streams "
            "must decode as strict UTF-8 for semantic classification"
        ),
        "command_template": args.command_template,
        "checksum_key": args.checksum_key,
        "checksum_semantics": (
            "64-bit FNV-style state fingerprint; non-cryptographic and not "
            "collision-resistant"
        ),
        "cap_exhausted_regex": args.cap_exhausted_regex,
        "cap_exhausted_match_mode": "exact full stderr",
        "cap_exhausted_returncode": args.cap_exhausted_returncode,
        "identity_check": not args.no_identity_check,
        "seed_identity_contract": (
            "exact JSON integer or exact canonical unsigned decimal string"
        ),
        "affinity": args.affinity,
        "taskset_program": args.taskset_program if args.affinity else None,
        "working_directory": working_directory,
        "environment": dict(environment_evidence),
        "schedule_policy": "seed-major; caps strictly increasing within each seed",
        "json_out": args.json_out,
    }


def build_campaign_checkpoint(
    *,
    status: str,
    started_at: str,
    harness: Mapping[str, Any],
    configuration: Mapping[str, Any],
    machine: Mapping[str, Any],
    schedule: Sequence[Mapping[str, Any]],
    runs: Sequence[Mapping[str, Any]],
    error: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if status not in {"running", "interrupted", "failed"}:
        raise ValueError(f"invalid checkpoint status: {status!r}")
    recorded_count = len(runs)
    scheduled_count = len(schedule)
    return {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "report_kind": "campaign_checkpoint",
        "generated_at": benchmark.utc_now(),
        "generated_at_local": benchmark.local_now(),
        "started_at": started_at,
        "finished_at": benchmark.utc_now() if status != "running" else None,
        "error": dict(error) if error is not None else None,
        "harness": dict(harness),
        "configuration": dict(configuration),
        "machine": dict(machine),
        "progress": {
            "scheduled_run_count": scheduled_count,
            "recorded_run_count": recorded_count,
            "remaining_run_count": max(0, scheduled_count - recorded_count),
            "last_recorded_run_index": (
                int(runs[-1]["run_index"]) if runs else None
            ),
            "run_status_counts": dict(
                collections.Counter(str(run["status"]) for run in runs)
            ),
        },
        "schedule": [dict(item) for item in schedule],
        "runs": [dict(run) for run in runs],
    }


def concise_campaign_error(error: BaseException) -> dict[str, str]:
    message = " ".join(str(error).splitlines()).strip()
    if not message:
        message = (
            "campaign interrupted by user"
            if isinstance(error, KeyboardInterrupt)
            else "no additional detail"
        )
    if len(message) > 500:
        message = message[:497] + "..."
    return {"kind": type(error).__name__, "message": message}


def write_json_report(path: Path, report: Mapping[str, Any]) -> None:
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    benchmark.atomic_replace_text(path, text)


def self_test_require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def self_test_expect_configuration_error(action: Any, message: str) -> None:
    try:
        action()
    except ConfigurationError:
        return
    raise AssertionError(message)


def run_self_tests() -> None:
    parsed = parse_integer_groups(
        ["1,3:7:2"],
        name="cap",
        minimum=1,
        maximum=100,
        max_values=3,
    )
    self_test_require(parsed == [1, 3, 5], "bounded range parsing failed")
    self_test_expect_configuration_error(
        lambda: parse_integer_groups(
            ["1,1"], name="cap", minimum=1, maximum=100, max_values=10
        ),
        "duplicate caps were accepted",
    )
    self_test_expect_configuration_error(
        lambda: parse_integer_groups(
            ["0:1000000000000000000"],
            name="seed",
            minimum=0,
            maximum=2**64 - 1,
            max_values=4,
        ),
        "unbounded range expansion was accepted",
    )

    template = parse_command_template(
        "{program} --seed {seed} --cap {cap} --engine {engine}"
    )
    expanded = expand_command(
        template,
        program="/tmp/program with spaces",
        engine="event",
        seed=7,
        cap=100,
        n=16,
        threads=1,
        affinity="0-1",
        taskset_program="taskset",
    )
    self_test_require(
        expanded
        == [
            "taskset",
            "--cpu-list",
            "0-1",
            "/tmp/program with spaces",
            "--seed",
            "7",
            "--cap",
            "100",
            "--engine",
            "event",
        ],
        "command expansion did not preserve argument boundaries",
    )

    pattern = re.compile(DEFAULT_CAP_EXHAUSTED_REGEX)

    def classify(
        *,
        returncode: int,
        stdout: str,
        stderr: str,
        stdout_truncated: bool = False,
        stderr_truncated: bool = False,
    ) -> dict[str, Any]:
        return classify_completed_process(
            returncode=returncode,
            stdout=None if stdout_truncated else stdout,
            stderr=None if stderr_truncated else stderr,
            stdout_byte_count=len(stdout.encode("utf-8")),
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            cap_exhausted_pattern=pattern,
            cap_exhausted_returncode=DEFAULT_CAP_EXHAUSTED_RETURNCODE,
            checksum_key="state.checksum",
            engine="event",
            seed=7,
            n=16,
            identity_check=True,
        )

    result = {
        "engine": "event",
        "seed": "7",
        "n": 16,
        "state": {"checksum": "0xabc"},
    }
    completed = classify(
        returncode=0, stdout=json.dumps(result) + "\n", stderr=""
    )
    self_test_require(completed["status"] == "completed", "completion rejected")
    self_test_require(
        completed["checksum"] == "0xabc", "valid FNV fingerprint rejected"
    )

    noncanonical_seed = dict(result)
    noncanonical_seed["seed"] = "07"
    bad_seed = classify(
        returncode=0, stdout=json.dumps(noncanonical_seed) + "\n", stderr=""
    )
    self_test_require(
        bad_seed["error_kind"] == "result_mismatch",
        "noncanonical decimal seed identity was accepted",
    )
    bad_fingerprint_result = dict(result)
    bad_fingerprint_result["state"] = {"checksum": "0xABC"}
    bad_fingerprint = classify(
        returncode=0,
        stdout=json.dumps(bad_fingerprint_result) + "\n",
        stderr="",
    )
    self_test_require(
        bad_fingerprint["error_kind"] == "checksum_error",
        "noncanonical FNV fingerprint was accepted",
    )

    exhausted = classify(
        returncode=DEFAULT_CAP_EXHAUSTED_RETURNCODE,
        stdout="",
        stderr="ERROR: relocation trial limit exhausted for particle 9\n",
    )
    self_test_require(
        exhausted["status"] == "cap_exhausted", "exact exhaustion was rejected"
    )
    self_test_require(
        exhausted["cap_exhausted_particle"] == 9,
        "exhausted particle was not recorded",
    )
    for label, candidate in (
        (
            "wrong return code",
            classify(
                returncode=1,
                stdout="",
                stderr="ERROR: relocation trial limit exhausted for particle 9\n",
            ),
        ),
        (
            "nonempty stdout",
            classify(
                returncode=DEFAULT_CAP_EXHAUSTED_RETURNCODE,
                stdout="noise",
                stderr="ERROR: relocation trial limit exhausted for particle 9\n",
            ),
        ),
        (
            "extra stderr",
            classify(
                returncode=DEFAULT_CAP_EXHAUSTED_RETURNCODE,
                stdout="",
                stderr=(
                    "prefix\nERROR: relocation trial limit exhausted for particle 9\n"
                ),
            ),
        ),
        (
            "truncated stream",
            classify(
                returncode=DEFAULT_CAP_EXHAUSTED_RETURNCODE,
                stdout="",
                stderr="ERROR: relocation trial limit exhausted for particle 9\n",
                stderr_truncated=True,
            ),
        ),
    ):
        self_test_require(
            candidate["status"] == "error",
            f"cap exhaustion accepted with {label}",
        )

    malformed = classify(returncode=0, stdout="not json\n", stderr="")
    self_test_require(
        malformed["status"] == "error", "malformed completion was accepted"
    )
    self_test_require(
        malformed["error_kind"] == "json_parse_error",
        "malformed completion had the wrong error kind",
    )

    with tempfile.TemporaryFile(mode="w+b") as spool:
        raw = b"0123456789"
        spool.write(raw)
        stream_evidence, complete_text = summarize_spooled_stream(
            spool, retained_byte_limit=5
        )
    self_test_require(complete_text is None, "truncated stream exposed full text")
    self_test_require(stream_evidence["byte_count"] == 10, "wrong stream byte count")
    self_test_require(
        stream_evidence["raw_bytes_sha256"] == hashlib.sha256(raw).hexdigest(),
        "wrong full-stream SHA-256",
    )
    self_test_require(
        stream_evidence["retained_byte_count"] == 5,
        "retained-byte cap was not enforced",
    )
    with tempfile.TemporaryFile(mode="w+b") as spool:
        spool.write(b"\xff")
        invalid_utf8_evidence, invalid_utf8_text = summarize_spooled_stream(
            spool, retained_byte_limit=1
        )
    self_test_require(invalid_utf8_text is None, "invalid UTF-8 exposed exact text")
    self_test_require(
        invalid_utf8_evidence["complete_utf8_valid"] is False
        and invalid_utf8_evidence["complete_utf8_error"] is not None,
        "invalid UTF-8 decoding evidence was not recorded",
    )

    synthetic_runs = [
        {"seed": 1, "cap": 10, "status": "cap_exhausted", "checksum": None},
        {"seed": 1, "cap": 20, "status": "timeout", "checksum": None},
        {"seed": 1, "cap": 100, "status": "completed", "checksum": "0x1"},
        {"seed": 1, "cap": 1000, "status": "completed", "checksum": "0x1"},
    ]
    interval = derive_seed_analysis(1, synthetic_runs)
    self_test_require(
        interval["censor_interval"]["kind"] == "interval_censored",
        "wrong interval-censoring classification",
    )
    self_test_require(
        interval["censor_interval"]["lower"]
        == {"value": 10, "inclusive": False},
        "wrong exclusive lower bound",
    )
    self_test_require(
        interval["censor_interval"]["upper"]
        == {"value": 100, "inclusive": True},
        "wrong inclusive upper bound",
    )
    self_test_require(
        interval["completion_monotonicity"]["consistent_with_observations"]
        is True,
        "monotone outcomes were rejected",
    )

    right = derive_seed_analysis(
        2,
        [
            {"seed": 2, "cap": 10, "status": "cap_exhausted", "checksum": None},
            {"seed": 2, "cap": 100, "status": "cap_exhausted", "checksum": None},
        ],
    )
    self_test_require(
        right["censor_interval"]["kind"] == "right_censored",
        "right censoring was not identified",
    )
    self_test_require(
        right["censor_interval"]["lower"]["value"] == 100,
        "right-censor lower bound is wrong",
    )
    left = derive_seed_analysis(
        3,
        [{"seed": 3, "cap": 10, "status": "completed", "checksum": "0x1"}],
    )
    self_test_require(
        left["censor_interval"]["kind"] == "left_censored",
        "left censoring was not identified",
    )
    inconsistent = derive_seed_analysis(
        4,
        [
            {"seed": 4, "cap": 10, "status": "completed", "checksum": "0x1"},
            {"seed": 4, "cap": 100, "status": "cap_exhausted", "checksum": None},
        ],
    )
    self_test_require(
        inconsistent["censor_interval"]["kind"] == "inconsistent_observations",
        "completion reversal was not isolated as inconsistent",
    )
    checksum_mismatch = derive_seed_analysis(
        5,
        [
            {"seed": 5, "cap": 10, "status": "completed", "checksum": "0x1"},
            {"seed": 5, "cap": 100, "status": "completed", "checksum": "0x2"},
        ],
    )
    self_test_require(
        checksum_mismatch["completion_monotonicity"][
            "consistent_with_observations"
        ]
        is True,
        "fingerprint mismatch contaminated completion monotonicity",
    )
    self_test_require(
        checksum_mismatch["completed_state_fingerprint_invariance"][
            "invariant_across_completed_caps"
        ]
        is False,
        "completed-state fingerprint mismatch was not diagnosed",
    )

    timeout_run = run_case(
        run_index=0,
        command=[sys.executable, "-c", "import time; time.sleep(10)"],
        engine="event",
        seed=1,
        cap=1,
        n=1,
        timeout_seconds=0.05,
        working_directory=str(Path.cwd().resolve()),
        child_environment={},
        cap_exhausted_pattern=pattern,
        cap_exhausted_returncode=DEFAULT_CAP_EXHAUSTED_RETURNCODE,
        retained_stream_bytes=32,
        checksum_key="state.checksum",
        identity_check=False,
        executable=Path(sys.executable).resolve(),
    )
    self_test_require(timeout_run["status"] == "timeout", "timeout not classified")
    self_test_require(
        timeout_run["executable_unchanged_during_run"] is True,
        "per-run executable identity was not stable",
    )
    self_test_require(
        isinstance(timeout_run["stdout"]["sha256"], str),
        "timeout stream SHA-256 is missing",
    )

    environment = effective_environment_evidence({"OMP_NUM_THREADS": "3"})
    self_test_require(
        environment["effective_child_environment"]["OMP_NUM_THREADS"] == "3",
        "effective child environment ignored an override",
    )

    with tempfile.TemporaryDirectory(prefix="dense-random-cap-sensitivity-test-") as temp:
        path = Path(temp) / "report.json"
        over_schedule = build_parser().parse_args(
            [
                "--program",
                sys.executable,
                "--seeds",
                "1,2",
                "--caps",
                "1,2",
                "--max-runs",
                "3",
                "--json-out",
                str(path),
            ]
        )
        self_test_expect_configuration_error(
            lambda: validate_arguments(over_schedule),
            "schedule above --max-runs was accepted",
        )
        bad_checkpoint = build_parser().parse_args(["--checkpoint-every", "0"])
        self_test_expect_configuration_error(
            lambda: validate_arguments(bad_checkpoint),
            "nonpositive --checkpoint-every was accepted",
        )
        checkpoint = build_campaign_checkpoint(
            status="running",
            started_at="2026-01-01T00:00:00+00:00",
            harness={"script_sha256": "abc"},
            configuration={"checkpoint_every": 1},
            machine={"binary": {"sha256": "def"}},
            schedule=[
                {"run_index": 0, "seed": 1, "cap": 10},
                {"run_index": 1, "seed": 1, "cap": 100},
            ],
            runs=[{"run_index": 0, "status": "cap_exhausted"}],
        )
        write_json_report(path, checkpoint)
        checkpoint_round_trip = json.loads(path.read_text(encoding="utf-8"))
        self_test_require(
            checkpoint_round_trip["status"] == "running"
            and checkpoint_round_trip["report_kind"] == "campaign_checkpoint"
            and checkpoint_round_trip["progress"]["recorded_run_count"] == 1
            and checkpoint_round_trip["progress"]["remaining_run_count"] == 1
            and len(checkpoint_round_trip["runs"]) == 1,
            "running checkpoint status/progress serialization failed",
        )
        report = {
            "schema_name": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "analysis": interval,
        }
        write_json_report(path, report)
        self_test_require(
            json.loads(path.read_text(encoding="utf-8")) == report,
            "atomic JSON report round trip failed",
        )
        self_test_require(
            not any(item.suffix == ".tmp" for item in path.parent.iterdir()),
            "atomic report left a temporary file",
        )
        self_test_expect_configuration_error(
            lambda: require_safe_report_path(
                str(Path(__file__).resolve()),
                protected_paths=(Path(__file__).resolve(),),
            ),
            "report path was allowed to overwrite the harness",
        )
        self_test_expect_configuration_error(
            lambda: require_safe_report_path(
                str(Path(benchmark.__file__).resolve()),
                protected_paths=(Path(benchmark.__file__).resolve(),),
            ),
            "report path was allowed to overwrite benchmark.py",
        )

    print("cap_sensitivity.py self-test: PASS")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_tests()
        return 0

    try:
        (
            seeds,
            caps,
            template_tokens,
            child_environment,
            pattern,
            executable,
        ) = validate_arguments(args)
    except (ConfigurationError, benchmark.ConfigurationError, ValueError) as error:
        parser.error(str(error))

    harness_argv = [sys.argv[0], *(list(argv) if argv is not None else sys.argv[1:])]
    started_at = benchmark.utc_now()
    working_directory = str(Path.cwd().resolve())
    environment_evidence = effective_environment_evidence(child_environment)
    schedule = [
        {"run_index": index, "seed": seed, "cap": cap}
        for index, (seed, cap) in enumerate(
            (seed, cap) for seed in seeds for cap in caps
        )
    ]
    harness = {
        "argv": harness_argv,
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": benchmark.sha256_file(Path(__file__).resolve()),
        "benchmark_module_path": str(Path(benchmark.__file__).resolve()),
        "benchmark_module_sha256": benchmark.sha256_file(
            Path(benchmark.__file__).resolve()
        ),
    }
    configuration = build_campaign_configuration(
        args,
        seeds=seeds,
        caps=caps,
        schedule=schedule,
        working_directory=working_directory,
        environment_evidence=environment_evidence,
    )
    initial_executable = executable_snapshot(executable)
    machine: dict[str, Any] = {
        "manifest_status": "not_collected",
        "binary": {
            "requested_path": args.program,
            "resolved_path": str(executable),
            "sha256": initial_executable["sha256"],
            "size_bytes": initial_executable["size_bytes"],
        },
    }
    runs: list[dict[str, Any]] = []
    report_path = Path(args.json_out)

    def publish_checkpoint(
        status: str, error: Mapping[str, str] | None = None
    ) -> None:
        write_json_report(
            report_path,
            build_campaign_checkpoint(
                status=status,
                started_at=started_at,
                harness=harness,
                configuration=configuration,
                machine=machine,
                schedule=schedule,
                runs=runs,
                error=error,
            ),
        )

    def publish_terminal_checkpoint(status: str, error: BaseException) -> None:
        detail = concise_campaign_error(error)
        try:
            publish_checkpoint(status, detail)
        except Exception as checkpoint_error:
            checkpoint_detail = concise_campaign_error(checkpoint_error)
            print(
                f"cap_sensitivity.py: {status}: {detail['message']}; "
                "could not publish terminal checkpoint: "
                f"{checkpoint_detail['kind']}: {checkpoint_detail['message']}",
                file=sys.stderr,
            )
        else:
            print(
                f"cap_sensitivity.py: {status}: {detail['kind']}: "
                f"{detail['message']}",
                file=sys.stderr,
            )

    try:
        machine = benchmark.machine_manifest(args.program, args.compiler_command)
        # This atomic checkpoint exists before the first campaign child launch.
        publish_checkpoint("running")

        for item in schedule:
            command = expand_command(
                template_tokens,
                program=str(executable),
                engine=args.engine,
                seed=item["seed"],
                cap=item["cap"],
                n=args.n,
                threads=args.threads,
                affinity=args.affinity,
                taskset_program=args.taskset_program,
            )
            runs.append(
                run_case(
                    run_index=item["run_index"],
                    command=command,
                    engine=args.engine,
                    seed=item["seed"],
                    cap=item["cap"],
                    n=args.n,
                    timeout_seconds=args.timeout,
                    working_directory=working_directory,
                    child_environment=child_environment,
                    cap_exhausted_pattern=pattern,
                    cap_exhausted_returncode=args.cap_exhausted_returncode,
                    retained_stream_bytes=args.retain_stream_bytes,
                    checksum_key=args.checksum_key,
                    identity_check=not args.no_identity_check,
                    executable=executable,
                )
            )
            if len(runs) % args.checkpoint_every == 0:
                publish_checkpoint("running")

        executable_integrity = benchmark.verify_executable_integrity(
            machine["binary"]
        )
        per_run_executable_stable = all(
            run["executable_unchanged_during_run"] is True for run in runs
        )
        binary_evidence_valid = (
            executable_integrity.get("unchanged") is True
            and per_run_executable_stable
        )
        analyses = [
            derive_seed_analysis(
                seed, [run for run in runs if int(run["seed"]) == seed]
            )
            for seed in seeds
        ]
        summary = build_summary(runs, analyses)
        completion_monotonicity_consistent = not summary[
            "seeds_with_completion_monotonicity_violations"
        ]
        completed_state_fingerprint_invariant = not summary[
            "seeds_with_completed_state_fingerprint_mismatch"
        ]
        final_script_sha256 = benchmark.sha256_file(
            Path(__file__).resolve()
        )
        final_benchmark_module_sha256 = benchmark.sha256_file(
            Path(benchmark.__file__).resolve()
        )
        harness.update(
            {
                "script_sha256_final": final_script_sha256,
                "script_unchanged": (
                    final_script_sha256 is not None
                    and final_script_sha256 ==
                        harness["script_sha256"]
                ),
                "benchmark_module_sha256_final":
                    final_benchmark_module_sha256,
                "benchmark_module_unchanged": (
                    final_benchmark_module_sha256 is not None
                    and final_benchmark_module_sha256 ==
                        harness["benchmark_module_sha256"]
                ),
            }
        )
        harness_evidence_valid = (
            harness["script_unchanged"] is True
            and harness["benchmark_module_unchanged"] is True
        )
        problematic_status = any(
            run["status"] in {"timeout", "error"} for run in runs
        )
        analysis_evidence_valid = (
            binary_evidence_valid
            and harness_evidence_valid
            and completion_monotonicity_consistent
            and completed_state_fingerprint_invariant
            and not problematic_status
        )
        report: dict[str, Any] = {
            "schema_name": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "report_kind": "final-analysis",
            "generated_at": benchmark.utc_now(),
            "generated_at_local": benchmark.local_now(),
            "started_at": started_at,
            "harness": harness,
            "configuration": configuration,
            "classification_definitions": {
                "completed": (
                    "exit status zero with exactly one identity-valid JSON-object result "
                    "and a state fingerprint matching 0x[0-9a-f]+"
                ),
                "cap_exhausted": (
                    "the configured exact exit status, empty stdout, untruncated "
                    "streams, and an exact full-stderr regex match"
                ),
                "timeout": "child exceeded the configured wall-time limit",
                "error": (
                    "launch, non-cap exit, malformed result, identity, or checksum error"
                ),
            },
            "censoring_contract": {
                "estimand": (
                    "minimum relocation-trial cap at which the deterministic invocation "
                    "completes"
                ),
                "cap_exhausted": (
                    "strict lower bound: minimum completing cap > observed cap"
                ),
                "completed": (
                    "inclusive upper bound: minimum completing cap <= observed cap"
                ),
                "timeout_or_error": "noninformative; contributes no cap bound",
                "assumption": (
                    "interval interpretation is conditional on a stable binary and "
                    "deterministic completion monotonicity under cap-only stopping; "
                    "completed-state fingerprint invariance is diagnosed separately"
                ),
                "not_claimed": (
                    "intervals are observed censor brackets, not confidence intervals "
                    "or estimates for unobserved seeds"
                ),
            },
            "machine": machine,
            "executable_integrity": executable_integrity,
            "per_run_executable_integrity_valid": per_run_executable_stable,
            "binary_evidence_valid": binary_evidence_valid,
            "harness_evidence_valid": harness_evidence_valid,
            "completion_monotonicity_valid": completion_monotonicity_consistent,
            "completed_state_fingerprint_invariance_valid": (
                completed_state_fingerprint_invariant
            ),
            "censor_analysis_valid": (
                binary_evidence_valid
                and harness_evidence_valid
                and completion_monotonicity_consistent
            ),
            "analysis_evidence_valid": analysis_evidence_valid,
            "schedule": schedule,
            "runs": runs,
            "per_seed": analyses,
            "summary": summary,
        }
        write_json_report(report_path, report)

        return 0 if analysis_evidence_valid else 2
    except KeyboardInterrupt as error:
        publish_terminal_checkpoint("interrupted", error)
        return 130
    except Exception as error:
        publish_terminal_checkpoint("failed", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
