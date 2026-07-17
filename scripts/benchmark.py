#!/usr/bin/env python3
"""Reproducible paired benchmark runner for dense_random.

The default command contract matches the repository CLI:

    {program} run --engine {engine} --n {n} --seed {seed}
        --threads {threads} --json --no-output

Each child process must print exactly one line that is a JSON object. Other
non-JSON log lines are retained but ignored by the parser. Every candidate is
run next to a fresh baseline in a deterministically randomized AB/BA block for
each (seed, repeat). Comparisons use only blocks in which both runs produced a
valid result.

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_COMMAND_TEMPLATE = (
    "{program} run --engine {engine} --n {n} --seed {seed} "
    "--threads {threads} --json --no-output"
)
DEFAULT_ENGINES = ("scan-legacy", "scan-fast", "scan-omp", "event")


class ResultParseError(ValueError):
    """Raised when stdout does not contain exactly one JSON object line."""


class ConfigurationError(ValueError):
    """Raised for an invalid benchmark configuration."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def local_now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def parse_environment(assignments: Sequence[str]) -> dict[str, str]:
    environment: dict[str, str] = {}
    for assignment in assignments:
        if "=" not in assignment:
            raise ConfigurationError(
                f"invalid --env value {assignment!r}; expected KEY=VALUE"
            )
        key, value = assignment.split("=", 1)
        if not key:
            raise ConfigurationError("--env key cannot be empty")
        if "\x00" in key or "\x00" in value or "=" in key:
            raise ConfigurationError(f"invalid environment assignment: {assignment!r}")
        environment[key] = value
    return environment


def resolve_executable(program: str) -> Path | None:
    if os.sep in program or (os.altsep and os.altsep in program):
        path = Path(program).expanduser()
        try:
            return path.resolve(strict=True) if path.is_file() else None
        except OSError:
            return None
    found = shutil.which(program)
    if not found:
        return None
    try:
        return Path(found).resolve(strict=True)
    except OSError:
        return Path(found).absolute()


def sha256_file(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def cpu_model() -> str | None:
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip() or None
    except OSError:
        pass
    return platform.processor() or None


def format_cpu_set(cpus: Iterable[int]) -> str:
    ordered = sorted(set(cpus))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = previous = ordered[0]
    for cpu in ordered[1:]:
        if cpu == previous + 1:
            previous = cpu
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = cpu
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def current_affinity() -> str | None:
    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:
        return None
    try:
        return format_cpu_set(getter(0))
    except OSError:
        return None


def compiler_manifest(command_text: str) -> dict[str, Any]:
    manifest: dict[str, Any] = {"command": command_text, "version": None}
    try:
        command = shlex.split(command_text)
        if not command:
            return manifest
        completed = subprocess.run(
            [*command, "--version"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        output = completed.stdout.strip() or completed.stderr.strip()
        manifest.update(
            {
                "resolved_path": shutil.which(command[0]),
                "returncode": completed.returncode,
                "version": output.splitlines()[0] if output else None,
            }
        )
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        manifest["error"] = str(error)
    return manifest


def git_source_manifest(search_paths: Sequence[Path]) -> dict[str, Any]:
    """Describe the first Git worktree containing one of ``search_paths``.

    :func:`machine_manifest` passes only the executable's directory. Falling
    back to the harness worktree could falsely attribute an unrelated or copied
    binary to the harness's current commit. Git failures are recorded rather
    than making a benchmark fail.
    """

    manifest: dict[str, Any] = {
        "repository_root": None,
        "commit": None,
        "dirty": None,
    }
    git = shutil.which("git")
    if not git:
        manifest["error"] = "git executable not found"
        return manifest

    unique_paths: list[Path] = []
    seen: set[str] = set()
    for path in search_paths:
        try:
            normalized = path.expanduser().resolve()
        except OSError:
            normalized = path.expanduser().absolute()
        key = str(normalized)
        if key not in seen:
            seen.add(key)
            unique_paths.append(normalized)

    repository_root: Path | None = None
    discovery_errors: list[str] = []
    for path in unique_paths:
        try:
            completed = subprocess.run(
                [git, "-C", str(path), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            discovery_errors.append(f"{path}: {error}")
            continue
        if completed.returncode == 0 and completed.stdout.strip():
            repository_root = Path(completed.stdout.strip()).resolve()
            break

    if repository_root is None:
        if discovery_errors:
            manifest["error"] = "; ".join(discovery_errors)
        return manifest

    manifest["repository_root"] = str(repository_root)
    commands = {
        "commit": [git, "-C", str(repository_root), "rev-parse", "HEAD"],
        "status": [
            git,
            "-C",
            str(repository_root),
            "status",
            "--porcelain=v1",
            "--untracked-files=normal",
        ],
    }
    errors: list[str] = []
    for name, command in commands.items():
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            errors.append(f"{name}: {error}")
            continue
        if completed.returncode != 0:
            detail = completed.stderr.strip() or f"exit status {completed.returncode}"
            errors.append(f"{name}: {detail}")
            continue
        if name == "commit":
            manifest["commit"] = completed.stdout.strip() or None
        else:
            manifest["dirty"] = bool(completed.stdout)
    if errors:
        manifest["error"] = "; ".join(errors)
    return manifest


def machine_manifest(program: str, compiler_command: str) -> dict[str, Any]:
    executable = resolve_executable(program)
    binary: dict[str, Any] = {
        "requested_path": program,
        "resolved_path": str(executable) if executable else None,
        "sha256": sha256_file(executable) if executable else None,
    }
    if executable:
        try:
            stat = executable.stat()
            binary.update(
                {
                    "size_bytes": stat.st_size,
                    "modified_at": dt.datetime.fromtimestamp(
                        stat.st_mtime, dt.timezone.utc
                    ).isoformat(),
                }
            )
        except OSError as error:
            binary["metadata_error"] = str(error)

    source_search_paths = [executable.parent] if executable else []

    uname = platform.uname()
    return {
        "hostname": socket.gethostname(),
        "system": uname.system,
        "kernel_release": uname.release,
        "kernel_version": uname.version,
        "machine": uname.machine,
        "platform": platform.platform(),
        "cpu_model": cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "process_affinity": current_affinity(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "binary": binary,
        "compiler": compiler_manifest(compiler_command),
        "source_control": git_source_manifest(source_search_paths),
    }


def verify_executable_integrity(binary_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Re-resolve and hash the benchmark executable after all child runs.

    A benchmark assembled from runs produced by more than one executable is not
    valid evidence, even when every child process otherwise succeeds.  Missing
    pre-run provenance is reported as unavailable; an executable that becomes
    unreadable after a successful pre-run hash is treated as changed.
    """

    requested = binary_manifest.get("requested_path")
    initial_path = binary_manifest.get("resolved_path")
    initial_sha256 = binary_manifest.get("sha256")
    result: dict[str, Any] = {
        "verified_at": utc_now(),
        "requested_path": requested,
        "initial_resolved_path": initial_path,
        "final_resolved_path": None,
        "initial_sha256": initial_sha256,
        "final_sha256": None,
        "unchanged": None,
        "status": "unavailable",
    }
    if not requested or not initial_path or not initial_sha256:
        result["error"] = "pre-run executable path or SHA-256 was unavailable"
        return result

    final_path = resolve_executable(str(requested))
    result["final_resolved_path"] = str(final_path) if final_path else None
    if final_path is None:
        result.update(
            {
                "unchanged": False,
                "status": "changed",
                "error": "benchmark executable could not be resolved after the runs",
            }
        )
        return result

    final_sha256 = sha256_file(final_path)
    result["final_sha256"] = final_sha256
    same_path = str(final_path) == str(initial_path)
    same_hash = final_sha256 is not None and final_sha256 == initial_sha256
    unchanged = same_path and same_hash
    result.update(
        {
            "unchanged": unchanged,
            "status": "unchanged" if unchanged else "changed",
        }
    )
    if not unchanged:
        details: list[str] = []
        if not same_path:
            details.append("resolved executable path changed")
        if final_sha256 is None:
            details.append("post-run SHA-256 could not be read")
        elif not same_hash:
            details.append("executable SHA-256 changed")
        result["error"] = "; ".join(details)
    return result


def invalidate_runs_for_executable_change(
    runs: Sequence[dict[str, Any]], integrity: Mapping[str, Any]
) -> None:
    """Exclude otherwise-successful timings when executable integrity failed."""

    if integrity.get("unchanged") is not False:
        return
    message = str(
        integrity.get("error")
        or "benchmark executable changed while the benchmark was running"
    )
    for run in runs:
        if run.get("status") == "ok":
            run["status"] = "executable_changed"
            run["error"] = message
            run["metrics"] = {}


def parse_one_json_object_line(stdout: str) -> tuple[dict[str, Any], int]:
    """Return the sole JSON-object line and its one-based line number.

    A line counts only when the complete stripped line parses as a JSON object.
    JSON-looking diagnostic arrays, strings, and numbers do not count.
    """

    objects: list[tuple[dict[str, Any], int]] = []
    for line_number, line in enumerate(stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            objects.append((value, line_number))

    if not objects:
        raise ResultParseError("stdout contained no complete JSON object line")
    if len(objects) != 1:
        line_numbers = ", ".join(str(line_number) for _, line_number in objects)
        raise ResultParseError(
            f"stdout contained {len(objects)} JSON object lines (lines {line_numbers})"
        )
    return objects[0]


def get_path(value: Mapping[str, Any], dotted_path: str) -> Any:
    """Read a dot-separated object path, preserving explicit null values."""

    current: Any = value
    for component in dotted_path.split("."):
        if not isinstance(current, Mapping) or component not in current:
            raise KeyError(dotted_path)
        current = current[component]
    return current


def finite_number(value: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} is not numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{field} is not finite")
    if positive and converted <= 0.0:
        raise ValueError(f"{field} must be greater than zero")
    return converted


def percentile(values: Sequence[float], probability: float) -> float:
    """Linear-interpolated percentile using the (n - 1) index convention."""

    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def geometric_mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("geometric mean requires at least one value")
    if any(value <= 0.0 or not math.isfinite(value) for value in values):
        raise ValueError("geometric mean requires finite positive values")
    return math.exp(math.fsum(math.log(value) for value in values) / len(values))


def seed_clustered_bootstrap(
    ratios_by_seed: Mapping[int, float],
    *,
    samples: int,
    random_seed: int,
) -> dict[str, Any]:
    """Percentile bootstrap that resamples whole seed clusters.

    Repeats are collapsed into one paired ratio per seed before this function is
    called. Resampling therefore preserves seed as the independent unit rather
    than incorrectly treating repeated timings as independent observations.
    """

    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    seeds = sorted(ratios_by_seed)
    if not seeds:
        return {
            "samples": samples,
            "random_seed": random_seed,
            "cluster_unit": "seed",
            "median": None,
            "geometric_mean": None,
        }

    rng = random.Random(random_seed)
    median_draws: list[float] = []
    geometric_draws: list[float] = []
    for _ in range(samples):
        draw = [ratios_by_seed[rng.choice(seeds)] for _ in seeds]
        median_draws.append(statistics.median(draw))
        geometric_draws.append(geometric_mean(draw))

    return {
        "samples": samples,
        "random_seed": random_seed,
        "cluster_unit": "seed",
        "median": [
            percentile(median_draws, 0.025),
            percentile(median_draws, 0.975),
        ],
        "geometric_mean": [
            percentile(geometric_draws, 0.025),
            percentile(geometric_draws, 0.975),
        ],
    }


def summarize_ratios(
    ratios_by_seed: Mapping[int, float],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    values = list(ratios_by_seed.values())
    if not values:
        return {
            "seed_count": 0,
            "median": None,
            "geometric_mean": None,
            "p5": None,
            "p95": None,
            "bootstrap_95_ci": seed_clustered_bootstrap(
                {},
                samples=bootstrap_samples,
                random_seed=bootstrap_seed,
            ),
        }
    return {
        "seed_count": len(values),
        "median": statistics.median(values),
        "geometric_mean": geometric_mean(values),
        "p5": percentile(values, 0.05),
        "p95": percentile(values, 0.95),
        "bootstrap_95_ci": seed_clustered_bootstrap(
            ratios_by_seed,
            samples=bootstrap_samples,
            random_seed=bootstrap_seed,
        ),
    }


def parse_seed_groups(groups: Iterable[str]) -> list[int]:
    """Parse comma-separated integers and Python-style start:stop[:step] ranges."""

    seeds: list[int] = []
    for group in groups:
        for token in group.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" not in token:
                seeds.append(int(token, 0))
                continue
            parts = token.split(":")
            if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
                raise ConfigurationError(f"invalid seed range: {token!r}")
            start = int(parts[0], 0)
            stop = int(parts[1], 0)
            step = int(parts[2], 0) if len(parts) == 3 and parts[2] else 1
            if step == 0:
                raise ConfigurationError(f"zero step in seed range: {token!r}")
            seeds.extend(range(start, stop, step))

    if not seeds:
        raise ConfigurationError("at least one seed is required")
    if any(seed < 0 or seed > (2**64 - 1) for seed in seeds):
        raise ConfigurationError("seeds must fit in an unsigned 64-bit integer")
    duplicates = [seed for seed, count in collections.Counter(seeds).items() if count > 1]
    if duplicates:
        raise ConfigurationError(f"duplicate seeds are not allowed: {duplicates}")
    return seeds


def parse_template(template: str) -> list[str]:
    try:
        tokens = shlex.split(template)
    except ValueError as error:
        raise ConfigurationError(f"invalid command template: {error}") from error
    if not tokens:
        raise ConfigurationError("command template is empty")
    return tokens


def expand_command(
    template_tokens: Sequence[str],
    *,
    program: str,
    engine: str,
    seed: int,
    repeat: int,
    n: int,
    threads: int,
    affinity: str | None,
    taskset_program: str,
) -> list[str]:
    replacements = {
        "program": program,
        "engine": engine,
        "seed": str(seed),
        "repeat": str(repeat),
        "n": str(n),
        "threads": str(threads),
    }
    try:
        command = [token.format_map(replacements) for token in template_tokens]
    except KeyError as error:
        supported = ", ".join(sorted(replacements))
        raise ConfigurationError(
            f"unknown command-template placeholder {error}; supported: {supported}"
        ) from error
    except (IndexError, ValueError) as error:
        raise ConfigurationError(f"invalid command-template formatting: {error}") from error
    if affinity:
        command = [taskset_program, "--cpu-list", affinity, *command]
    return command


def schedule_blocks(
    seeds: Sequence[int],
    repeats: int,
    engines: Sequence[str],
    baseline: str,
    order_seed: int,
) -> list[dict[str, Any]]:
    """Create deterministic randomized, adjacent baseline/candidate blocks."""

    rng = random.Random(order_seed)
    candidates = [engine for engine in engines if engine != baseline]
    pairs = [
        (seed, repeat, candidate)
        for seed in seeds
        for repeat in range(repeats)
        for candidate in candidates
    ]
    rng.shuffle(pairs)
    blocks: list[dict[str, Any]] = []
    for block_index, (seed, repeat, candidate) in enumerate(pairs):
        engine_order = [baseline, candidate]
        rng.shuffle(engine_order)
        blocks.append(
            {
                "block_index": block_index,
                "seed": seed,
                "repeat": repeat,
                "candidate": candidate,
                "engine_order": engine_order,
            }
        )
    return blocks


def decoded_timeout_stream(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


def sanitized_stream_tail(value: Any, *, lines: int = 5, characters: int = 800) -> str:
    """Return a compact printable tail suitable for an error summary."""

    text = decoded_timeout_stream(value)
    printable = "".join(
        character if character in "\n\t" or character.isprintable() else " "
        for character in text
    )
    nonempty_lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in printable.splitlines()
        if line.strip()
    ]
    tail = " | ".join(nonempty_lines[-lines:])
    return tail[-characters:]


def validate_result(
    result: Mapping[str, Any],
    *,
    engine: str,
    seed: int,
    n: int,
    compression_key: str,
    total_key: str,
    overlaps_key: str | None,
    valid_key: str | None,
    identity_check: bool,
) -> tuple[str, str | None, dict[str, float]]:
    """Validate identity/correctness fields and extract comparison metrics."""

    if identity_check:
        expected = {"engine": engine, "seed": seed, "n": n}
        for key, expected_value in expected.items():
            try:
                actual = get_path(result, key)
            except KeyError:
                return "result_mismatch", f"required identity field {key!r} is missing", {}
            if actual != expected_value:
                return (
                    "result_mismatch",
                    f"result {key}={actual!r}, expected {expected_value!r}",
                    {},
                )

    if valid_key:
        try:
            valid = get_path(result, valid_key)
        except KeyError:
            return "invalid_result", f"validity field {valid_key!r} is missing", {}
        if not isinstance(valid, bool):
            return "invalid_result", f"validity field {valid_key!r} is not boolean", {}
        if not valid:
            return "invalid_result", f"validity field {valid_key!r} is false", {}

    if overlaps_key:
        try:
            overlaps = get_path(result, overlaps_key)
        except KeyError:
            return "invalid_result", f"overlap field {overlaps_key!r} is missing", {}
        if isinstance(overlaps, bool) or not isinstance(overlaps, int):
            return "invalid_result", f"overlap field {overlaps_key!r} is not an integer", {}
        if overlaps != 0:
            return "invalid_result", f"overlap oracle reported {overlaps} pairs", {}

    metrics: dict[str, float] = {}
    for output_name, field in (
        ("compression_seconds", compression_key),
        ("total_seconds", total_key),
    ):
        try:
            raw_value = get_path(result, field)
            metrics[output_name] = finite_number(raw_value, field, positive=True)
        except (KeyError, ValueError) as error:
            return "metric_error", str(error), {}
    return "ok", None, metrics


def run_one(
    *,
    command: Sequence[str],
    engine: str,
    seed: int,
    repeat: int,
    n: int,
    block_index: int,
    pair_candidate: str,
    position_in_block: int,
    timeout_seconds: float,
    compression_key: str,
    total_key: str,
    overlaps_key: str | None,
    valid_key: str | None,
    identity_check: bool,
    child_environment: Mapping[str, str],
) -> dict[str, Any]:
    started_at = utc_now()
    start = time.perf_counter()
    record: dict[str, Any] = {
        "block_index": block_index,
        "pair_candidate": pair_candidate,
        "position_in_block": position_in_block,
        "engine": engine,
        "seed": seed,
        "repeat": repeat,
        "command": list(command),
        "command_display": shlex.join(command),
        "started_at": started_at,
        "timeout_seconds": timeout_seconds,
        "timed_out": False,
        "returncode": None,
        "stdout": "",
        "stderr": "",
        "result": None,
        "result_json_line": None,
        "metrics": {},
        "status": "launch_error",
        "error": None,
    }
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            env={**os.environ, **child_environment},
        )
    except subprocess.TimeoutExpired as error:
        record.update(
            {
                "timed_out": True,
                "stdout": decoded_timeout_stream(error.stdout),
                "stderr": decoded_timeout_stream(error.stderr),
                "status": "timeout",
                "error": f"exceeded {timeout_seconds:g} seconds",
            }
        )
    except OSError as error:
        record.update({"status": "launch_error", "error": str(error)})
    else:
        record["returncode"] = completed.returncode
        record["stdout"] = completed.stdout
        record["stderr"] = completed.stderr
        if completed.returncode != 0:
            stderr_tail = sanitized_stream_tail(completed.stderr)
            message = f"process exited with status {completed.returncode}"
            if stderr_tail:
                message += f"; stderr tail: {stderr_tail}"
            record.update(
                {
                    "status": "nonzero_exit",
                    "error": message,
                }
            )
        else:
            try:
                result, line_number = parse_one_json_object_line(completed.stdout)
            except ResultParseError as error:
                record.update({"status": "json_parse_error", "error": str(error)})
            else:
                record["result"] = result
                record["result_json_line"] = line_number
                status, message, metrics = validate_result(
                    result,
                    engine=engine,
                    seed=seed,
                    n=n,
                    compression_key=compression_key,
                    total_key=total_key,
                    overlaps_key=overlaps_key,
                    valid_key=valid_key,
                    identity_check=identity_check,
                )
                record.update({"status": status, "error": message, "metrics": metrics})
    finally:
        record["harness_wall_seconds"] = time.perf_counter() - start
        if record["status"] == "ok":
            record["metrics"]["process_wall_seconds"] = record["harness_wall_seconds"]
        record["finished_at"] = utc_now()
    return record


def build_engine_run_completion(
    runs: Sequence[Mapping[str, Any]], engines: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Summarize actual child-process outcomes for each configured engine."""

    records: dict[str, dict[str, Any]] = {}
    for engine in engines:
        engine_runs = [run for run in runs if run["engine"] == engine]
        status_counts = collections.Counter(str(run["status"]) for run in engine_runs)
        attempted = len(engine_runs)
        completed = status_counts.get("ok", 0)
        records[engine] = {
            "attempted_run_count": attempted,
            "completed_run_count": completed,
            "failed_run_count": attempted - completed,
            "completion_fraction": completed / attempted if attempted else None,
            "status_counts": dict(status_counts),
        }
    return records


def build_comparisons(
    runs: Sequence[Mapping[str, Any]],
    *,
    baseline: str,
    candidates: Sequence[str],
    seeds: Sequence[int],
    repeats: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    equivalence_key: str | None,
) -> list[dict[str, Any]]:
    indexed_runs: dict[tuple[str, str, int, int], Mapping[str, Any]] = {}
    successful: dict[tuple[str, str, int, int], Mapping[str, Any]] = {}
    for run in runs:
        key = (
            str(run["pair_candidate"]),
            str(run["engine"]),
            int(run["seed"]),
            int(run["repeat"]),
        )
        indexed_runs[key] = run
        if run["status"] == "ok":
            successful[key] = run

    comparisons: list[dict[str, Any]] = []
    for candidate in candidates:
        scheduled_pair_count = len(seeds) * repeats
        baseline_completed_run_count = 0
        candidate_completed_run_count = 0
        both_completed_pair_count = 0
        matched_pair_count = 0
        for seed in seeds:
            for repeat in range(repeats):
                baseline_run = indexed_runs.get((candidate, baseline, seed, repeat))
                candidate_run = indexed_runs.get((candidate, candidate, seed, repeat))
                baseline_completed = (
                    baseline_run is not None and baseline_run["status"] == "ok"
                )
                candidate_completed = (
                    candidate_run is not None and candidate_run["status"] == "ok"
                )
                baseline_completed_run_count += int(baseline_completed)
                candidate_completed_run_count += int(candidate_completed)
                if not (baseline_completed and candidate_completed):
                    continue
                both_completed_pair_count += 1
                if not equivalence_key:
                    matched_pair_count += 1
                    continue
                try:
                    baseline_equivalence = get_path(
                        baseline_run["result"], equivalence_key
                    )
                    candidate_equivalence = get_path(
                        candidate_run["result"], equivalence_key
                    )
                except (KeyError, TypeError):
                    continue
                if baseline_equivalence == candidate_equivalence:
                    matched_pair_count += 1

        comparison: dict[str, Any] = {
            "baseline": baseline,
            "candidate": candidate,
            "completion": {
                "scheduled_pair_count": scheduled_pair_count,
                "baseline_completed_run_count": baseline_completed_run_count,
                "candidate_completed_run_count": candidate_completed_run_count,
                "both_completed_pair_count": both_completed_pair_count,
                "both_completed_fraction": (
                    both_completed_pair_count / scheduled_pair_count
                    if scheduled_pair_count
                    else None
                ),
                "matched_pair_count": matched_pair_count,
                "matched_completion_fraction": (
                    matched_pair_count / scheduled_pair_count
                    if scheduled_pair_count
                    else None
                ),
            },
            "metrics": {},
        }
        for metric in (
            "compression_seconds",
            "total_seconds",
            "process_wall_seconds",
        ):
            per_seed: list[dict[str, Any]] = []
            ratios_by_seed: dict[int, float] = {}
            paired_repeat_count = 0
            for seed in seeds:
                baseline_values: list[float] = []
                candidate_values: list[float] = []
                repeat_ratios: list[dict[str, Any]] = []
                missing_repeats: list[int] = []
                excluded_repeats: list[dict[str, Any]] = []
                for repeat in range(repeats):
                    baseline_run = successful.get((candidate, baseline, seed, repeat))
                    candidate_run = successful.get((candidate, candidate, seed, repeat))
                    if baseline_run is None or candidate_run is None:
                        missing_repeats.append(repeat)
                        continue
                    if equivalence_key:
                        try:
                            baseline_equivalence = get_path(
                                baseline_run["result"], equivalence_key
                            )
                            candidate_equivalence = get_path(
                                candidate_run["result"], equivalence_key
                            )
                        except (KeyError, TypeError):
                            excluded_repeats.append(
                                {
                                    "repeat": repeat,
                                    "reason": (
                                        f"equivalence field {equivalence_key!r} is missing"
                                    ),
                                }
                            )
                            continue
                        if baseline_equivalence != candidate_equivalence:
                            excluded_repeats.append(
                                {
                                    "repeat": repeat,
                                    "reason": (
                                        f"{equivalence_key} mismatch: "
                                        f"{baseline_equivalence!r} != "
                                        f"{candidate_equivalence!r}"
                                    ),
                                }
                            )
                            continue
                    baseline_value = float(baseline_run["metrics"][metric])
                    candidate_value = float(candidate_run["metrics"][metric])
                    baseline_values.append(baseline_value)
                    candidate_values.append(candidate_value)
                    repeat_ratios.append(
                        {
                            "repeat": repeat,
                            "baseline_seconds": baseline_value,
                            "candidate_seconds": candidate_value,
                            "ratio": baseline_value / candidate_value,
                        }
                    )

                seed_record: dict[str, Any] = {
                    "seed": seed,
                    "paired_repeats": len(repeat_ratios),
                    "missing_repeats": missing_repeats,
                    "excluded_repeats": excluded_repeats,
                    "repeat_ratios": repeat_ratios,
                    "baseline_median_seconds": None,
                    "candidate_median_seconds": None,
                    "ratio": None,
                }
                if repeat_ratios:
                    baseline_median = statistics.median(baseline_values)
                    candidate_median = statistics.median(candidate_values)
                    ratio = baseline_median / candidate_median
                    seed_record.update(
                        {
                            "baseline_median_seconds": baseline_median,
                            "candidate_median_seconds": candidate_median,
                            "ratio": ratio,
                        }
                    )
                    ratios_by_seed[seed] = ratio
                    paired_repeat_count += len(repeat_ratios)
                per_seed.append(seed_record)

            # Give every candidate/metric stream an independent deterministic
            # bootstrap stream without making results depend on list ordering.
            stream_material = f"{bootstrap_seed}\0{baseline}\0{candidate}\0{metric}".encode()
            stream_seed = int.from_bytes(hashlib.sha256(stream_material).digest()[:8], "big")
            summary = summarize_ratios(
                ratios_by_seed,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=stream_seed,
            )
            geometric_ci = summary["bootstrap_95_ci"]["geometric_mean"]
            summary["headline_lower_ci_gt_one"] = (
                geometric_ci is not None and geometric_ci[0] > 1.0
            )
            comparison["metrics"][metric] = {
                "paired_repeat_count": paired_repeat_count,
                "per_seed": per_seed,
                "summary": summary,
            }
        comparisons.append(comparison)
    return comparisons


def format_number(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}g}"


def markdown_report(report: Mapping[str, Any]) -> str:
    config = report["configuration"]
    machine = report["machine"]
    binary = machine["binary"]
    compiler = machine["compiler"]
    source_control = machine.get("source_control", {})
    executable_integrity = report.get("executable_integrity", {})
    dirty = source_control.get("dirty")
    git_state = "dirty" if dirty is True else "clean" if dirty is False else "unavailable"
    child_environment = config["child_environment"]
    environment_text = (
        ", ".join(f"`{key}={value}`" for key, value in sorted(child_environment.items()))
        if child_environment
        else "none"
    )
    binary_unchanged = executable_integrity.get("unchanged")
    binary_unchanged_text = (
        "yes"
        if binary_unchanged is True
        else "no"
        if binary_unchanged is False
        else "unavailable"
    )
    lines = [
        "# Dense-random benchmark report",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Generated (local): `{report['generated_at_local']}`",
        f"- Program: `{config['program']}`",
        f"- Baseline: `{config['baseline']}`",
        f"- Engines: {', '.join(f'`{engine}`' for engine in config['engines'])}",
        f"- Seeds: {', '.join(str(seed) for seed in config['seeds'])}",
        f"- Repeats per seed: {config['repeats']}",
        f"- Particle count: {config['n']}",
        f"- Requested threads: {config['threads']}",
        f"- Affinity: `{config['affinity'] or 'not pinned'}`",
        f"- Per-run timeout: {format_number(config['timeout_seconds'])} s",
        f"- Randomized schedule seed: {config['order_seed']}",
        "",
        "## Environment manifest",
        "",
        f"- Host: `{machine['hostname']}`",
        f"- Kernel: `{machine['system']} {machine['kernel_release']}`",
        f"- CPU: `{machine['cpu_model'] or 'unavailable'}` "
        f"({machine['logical_cpu_count'] or 'unknown'} logical CPUs)",
        f"- Harness-process affinity: `{machine['process_affinity'] or 'unavailable'}`",
        f"- Requested taskset affinity: `{config['affinity'] or 'not pinned'}`",
        f"- Child environment overrides: {environment_text}",
        f"- Binary: `{binary['resolved_path'] or 'unavailable'}`",
        f"- Binary SHA-256: `{binary['sha256'] or 'unavailable'}`",
        "- Post-run binary SHA-256: "
        f"`{executable_integrity.get('final_sha256') or 'unavailable'}`",
        f"- Binary unchanged during benchmark: `{binary_unchanged_text}`",
        f"- Compiler: `{compiler.get('version') or 'unavailable'}`",
        f"- Git repository: `{source_control.get('repository_root') or 'unavailable'}`",
        f"- Git commit: `{source_control.get('commit') or 'unavailable'}`",
        f"- Git working tree: `{git_state}`",
        f"- Harness argv: `{shlex.join(report['harness_argv'])}`",
        "",
        "Speedup ratios are baseline seconds divided by candidate seconds; values",
        "above one favor the candidate. Each per-seed ratio is the baseline median",
        "divided by the candidate median over successfully matched repeat indices.",
        "`total_seconds` is the program-reported sum of its instrumented phases;",
        "`process_wall_seconds` is the harness-observed subprocess wall time and is",
        "the genuine end-to-end measure including setup, CLI, JSON, and startup.",
        "",
        "## Run status",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    if executable_integrity.get("unchanged") is False:
        reason = str(executable_integrity.get("error") or "integrity check failed")
        lines[2:2] = [
            "> INVALID BENCHMARK EVIDENCE: the executable changed during the run.",
            f"> Reason: {reason}",
            "",
        ]
    for status, count in sorted(report["run_status_counts"].items()):
        lines.append(f"| {status} | {count} |")

    lines.extend(
        [
            "",
            "### Completion by engine",
            "",
            "Baseline runs are attempted once per candidate in every seed/repeat block;",
            "candidate engines are attempted once per seed/repeat.",
            "",
            "| Engine | Attempted | Completed | Failed | Completion fraction |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for engine, completion in report["engine_run_completion"].items():
        lines.append(
            "| {engine} | {attempted} | {completed} | {failed} | {fraction} |".format(
                engine=engine,
                attempted=completion["attempted_run_count"],
                completed=completion["completed_run_count"],
                failed=completion["failed_run_count"],
                fraction=format_number(completion["completion_fraction"]),
            )
        )

    lines.extend(
        [
            "",
            "### Comparison coverage",
            "",
            "A matched pair has two successful runs and, when configured, matching",
            "equivalence fields. The matched completion fraction uses all scheduled",
            "seed/repeat pairs as its denominator.",
            "",
            "| Candidate | Scheduled pairs | Baseline completed | Candidate completed | "
            "Both completed | Matched pairs | Matched completion fraction |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for comparison in report["comparisons"]:
        completion = comparison["completion"]
        lines.append(
            "| {candidate} | {scheduled} | {baseline_completed} | "
            "{candidate_completed} | {both_completed} | {matched} | {fraction} |".format(
                candidate=comparison["candidate"],
                scheduled=completion["scheduled_pair_count"],
                baseline_completed=completion["baseline_completed_run_count"],
                candidate_completed=completion["candidate_completed_run_count"],
                both_completed=completion["both_completed_pair_count"],
                matched=completion["matched_pair_count"],
                fraction=format_number(completion["matched_completion_fraction"]),
            )
        )

    lines.extend(
        [
            "",
            "## Paired speedups",
            "",
            "| Candidate | Metric | Seeds | Paired runs | Median | Geometric mean "
            "(bootstrap 95% CI) | P5 | P95 | Lower GM CI > 1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for comparison in report["comparisons"]:
        for metric, metric_report in comparison["metrics"].items():
            summary = metric_report["summary"]
            ci = summary["bootstrap_95_ci"]["geometric_mean"]
            ci_text = (
                "NA"
                if ci is None
                else f"{format_number(summary['geometric_mean'])} "
                f"[{format_number(ci[0])}, {format_number(ci[1])}]"
            )
            lines.append(
                "| {candidate} | {metric} | {seed_count} | {paired} | {median} | "
                "{ci_text} | {p5} | {p95} | {accepted} |".format(
                    candidate=comparison["candidate"],
                    metric=metric,
                    seed_count=summary["seed_count"],
                    paired=metric_report["paired_repeat_count"],
                    median=format_number(summary["median"]),
                    ci_text=ci_text,
                    p5=format_number(summary["p5"]),
                    p95=format_number(summary["p95"]),
                    accepted=(
                        "yes" if summary["headline_lower_ci_gt_one"] else "no"
                    ),
                )
            )

    lines.extend(
        [
            "",
            "## Per-seed ratios",
            "",
            "| Candidate | Metric | Seed | Paired repeats | Baseline median (s) | "
            "Candidate median (s) | Ratio | Missing repeats | Excluded repeats |",
            "|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for comparison in report["comparisons"]:
        for metric, metric_report in comparison["metrics"].items():
            for seed_record in metric_report["per_seed"]:
                missing = ",".join(str(value) for value in seed_record["missing_repeats"])
                excluded = "; ".join(
                    f"{item['repeat']}: {item['reason']}"
                    for item in seed_record["excluded_repeats"]
                ).replace("|", "\\|")
                lines.append(
                    "| {candidate} | {metric} | {seed} | {paired} | {baseline} | "
                    "{candidate_time} | {ratio} | {missing} | {excluded} |".format(
                        candidate=comparison["candidate"],
                        metric=metric,
                        seed=seed_record["seed"],
                        paired=seed_record["paired_repeats"],
                        baseline=format_number(seed_record["baseline_median_seconds"]),
                        candidate_time=format_number(
                            seed_record["candidate_median_seconds"]
                        ),
                        ratio=format_number(seed_record["ratio"]),
                        missing=missing or "none",
                        excluded=excluded or "none",
                    )
                )

    failed_runs = [run for run in report["runs"] if run["status"] != "ok"]
    lines.extend(["", "## Failures and excluded runs", ""])
    if not failed_runs:
        lines.append("None.")
    else:
        lines.extend(
            [
                "| Engine | Seed | Repeat | Status | Return code | Harness wall (s) | Error |",
                "|---|---:|---:|---|---:|---:|---|",
            ]
        )
        for run in failed_runs:
            error = str(run.get("error") or "").replace("|", "\\|").replace("\n", " ")
            lines.append(
                "| {engine} | {seed} | {repeat} | {status} | {returncode} | "
                "{wall} | {error} |".format(
                    engine=run["engine"],
                    seed=run["seed"],
                    repeat=run["repeat"],
                    status=run["status"],
                    returncode=(
                        run["returncode"] if run["returncode"] is not None else "NA"
                    ),
                    wall=format_number(run["harness_wall_seconds"]),
                    error=error or "NA",
                )
            )

    lines.extend(
        [
            "",
            "## Statistical method",
            "",
            "Only runs with exit status zero, exactly one JSON-object result line,",
            "matching engine/seed/particle-count identity, a passing validity gate,",
            "matching configured equivalence fields, and finite positive timing fields",
            "enter comparisons. Repeat matching is performed before medians are taken.",
            "The 95% confidence intervals are",
            "percentile intervals from resampling whole seed clusters with replacement.",
            "The headline gate uses the lower confidence bound of the geometric mean.",
            "Timeouts and all other failures remain in the JSON report and in the table",
            "above; they are never silently replaced or retried.",
            "",
        ]
    )
    return "\n".join(lines)


def resolved_output_path(value: str) -> Path:
    """Return a canonical absolute output path without requiring it to exist."""

    try:
        return Path(value).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as error:
        raise ConfigurationError(f"cannot resolve output path {value!r}: {error}") from error


def validate_distinct_output_paths(
    json_out: str | None, markdown_out: str | None
) -> None:
    """Reject two file outputs that name the same target or existing inode."""

    if not json_out or json_out == "-" or not markdown_out or markdown_out == "-":
        return
    json_path = resolved_output_path(json_out)
    markdown_path = resolved_output_path(markdown_out)
    aliased = json_path == markdown_path
    if not aliased:
        try:
            aliased = os.path.samefile(json_path, markdown_path)
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError as error:
            raise ConfigurationError(
                f"cannot compare output paths {json_out!r} and {markdown_out!r}: {error}"
            ) from error
    if aliased:
        raise ConfigurationError(
            "--json-out and --markdown-out must name distinct files "
            f"({json_out!r} aliases {markdown_out!r})"
        )


def atomic_replace_text(path: Path, text: str) -> None:
    """Stage ``text`` beside ``path`` and atomically replace it.

    The temporary file is flushed and fsynced before replacement. The parent
    directory is not fsynced, so this guarantees atomic visibility but does not
    claim crash durability.
    """

    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            descriptor = -1
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        try:
            if descriptor >= 0:
                os.close(descriptor)
        finally:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def write_artifacts(
    report: Mapping[str, Any],
    *,
    json_out: str | None,
    markdown_out: str | None,
) -> None:
    validate_distinct_output_paths(json_out, markdown_out)
    json_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    markdown_text = markdown_report(report)
    stdout_parts: list[str] = []

    if json_out and json_out != "-":
        atomic_replace_text(Path(json_out), json_text)
    else:
        stdout_parts.append(json_text.rstrip())

    if markdown_out and markdown_out != "-":
        atomic_replace_text(Path(markdown_out), markdown_text)
    else:
        stdout_parts.append(markdown_text.rstrip())

    if stdout_parts:
        sys.stdout.write("\n\n---\n\n".join(stdout_parts) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run randomized paired dense_random benchmarks and emit JSON and Markdown."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--program", default="./dense_random", help="benchmark executable")
    parser.add_argument(
        "--engine",
        action="append",
        default=[],
        help=(
            "engine name; repeat to replace the default engine set "
            f"({', '.join(DEFAULT_ENGINES)})"
        ),
    )
    parser.add_argument(
        "--baseline",
        help="baseline engine (defaults to the first --engine)",
    )
    parser.add_argument(
        "--seeds",
        action="append",
        default=[],
        metavar="SPEC",
        help="comma-separated seeds or Python-style ranges such as 1:31",
    )
    parser.add_argument(
        "--seed",
        action="append",
        default=[],
        type=int,
        help="single seed; may be repeated",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--n", type=int, default=4096, help="particle count")
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="value substituted into the command template",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="timeout in seconds for each child process",
    )
    parser.add_argument(
        "--order-seed",
        type=int,
        default=20260716,
        help="seed for block and within-block run order",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260716,
        help="root seed for deterministic bootstrap streams",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument(
        "--command-template",
        default=DEFAULT_COMMAND_TEMPLATE,
        help=(
            "shell-like argv template; supported placeholders are {program}, {engine}, "
            "{seed}, {repeat}, {n}, and {threads}; no shell is invoked"
        ),
    )
    parser.add_argument(
        "--affinity",
        metavar="CPU_LIST",
        help="prefix commands with taskset --cpu-list CPU_LIST",
    )
    parser.add_argument("--taskset-program", default="taskset")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="child environment override; repeat as needed",
    )
    parser.add_argument(
        "--compiler-command",
        default=os.environ.get("CXX", "c++"),
        help="compiler queried with --version for the environment manifest",
    )
    parser.add_argument(
        "--compression-key",
        default="timing_seconds.compression",
        help="dot-separated result field",
    )
    parser.add_argument(
        "--total-key",
        default="timing_seconds.total",
        help="dot-separated result field",
    )
    parser.add_argument(
        "--overlaps-key",
        default="oracle.overlaps",
        help="dot-separated integer field that must equal zero; empty disables",
    )
    parser.add_argument(
        "--valid-key",
        default="",
        help="optional dot-separated boolean field that must be true",
    )
    parser.add_argument(
        "--equivalence-key",
        default="state.checksum",
        help=(
            "dot-separated field that must match within every baseline/candidate "
            "pair; empty disables for algorithm-changing variants"
        ),
    )
    parser.add_argument(
        "--no-identity-check",
        action="store_true",
        help="do not require result engine, seed, and n to match the invocation",
    )
    parser.add_argument("--json-out", help="JSON output path; '-' means stdout")
    parser.add_argument("--markdown-out", help="Markdown output path; '-' means stdout")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run synthetic parser/statistics tests and exit",
    )
    return parser


def validate_arguments(
    args: argparse.Namespace,
) -> tuple[list[str], list[int], str, dict[str, str]]:
    engines = list(args.engine) if args.engine else list(DEFAULT_ENGINES)
    if len(engines) < 2:
        raise ConfigurationError("provide at least two --engine values")
    duplicates = [name for name, count in collections.Counter(engines).items() if count > 1]
    if duplicates:
        raise ConfigurationError(f"duplicate engines are not allowed: {duplicates}")
    baseline = args.baseline or engines[0]
    if baseline not in engines:
        raise ConfigurationError("--baseline must name one of the configured engines")
    seed_groups = list(args.seeds) + [str(seed) for seed in args.seed]
    seeds = parse_seed_groups(seed_groups)
    if args.repeats < 1:
        raise ConfigurationError("--repeats must be positive")
    if args.n < 1:
        raise ConfigurationError("--n must be positive")
    if args.threads < 0:
        raise ConfigurationError("--threads cannot be negative")
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        raise ConfigurationError("--timeout must be finite and positive")
    if args.bootstrap_samples < 1:
        raise ConfigurationError("--bootstrap-samples must be positive")
    child_environment = parse_environment(args.env)
    validate_distinct_output_paths(args.json_out, args.markdown_out)
    if args.json_out == "-" and args.markdown_out == "-":
        # Both formats are still emitted, separated by a Markdown horizontal
        # rule. This check merely documents that the combination is intentional.
        pass
    return engines, seeds, baseline, child_environment


def run_self_tests() -> None:
    parsed, line = parse_one_json_object_line(
        'diagnostic\n[1, 2]\n{"engine":"x","timing":{"total":2}}\ntrailer\n'
    )
    assert parsed["engine"] == "x"
    assert line == 3

    for invalid in ("", "text only\n", '{"a":1}\n{"b":2}\n'):
        try:
            parse_one_json_object_line(invalid)
        except ResultParseError:
            pass
        else:
            raise AssertionError(f"parser accepted invalid stdout: {invalid!r}")

    assert get_path({"a": {"b": 3}}, "a.b") == 3
    assert parse_environment(["A=1", "B=x=y"]) == {"A": "1", "B": "x=y"}
    assert sanitized_stream_tail("first\nbad\x00line\nlast\n", lines=2) == (
        "bad line | last"
    )
    try:
        parse_environment(["MISSING_SEPARATOR"])
    except ConfigurationError:
        pass
    else:
        raise AssertionError("invalid environment assignment was accepted")

    with tempfile.TemporaryDirectory(
        prefix="dense-random-benchmark-transaction-test-"
    ) as temp:
        directory = Path(temp)
        json_path = directory / "report.json"
        lexical_alias = directory / "nested" / ".." / "report.json"
        try:
            validate_distinct_output_paths(str(json_path), str(lexical_alias))
        except ConfigurationError:
            pass
        else:
            raise AssertionError("lexically aliased output paths were accepted")

        json_path.write_text("old\n", encoding="utf-8")
        hard_link = directory / "hard-link.json"
        os.link(json_path, hard_link)
        try:
            validate_distinct_output_paths(str(json_path), str(hard_link))
        except ConfigurationError:
            pass
        else:
            raise AssertionError("hard-linked output paths were accepted")
        symbolic_link = directory / "symbolic-link.json"
        symbolic_link.symlink_to(json_path.name)
        try:
            validate_distinct_output_paths(str(json_path), str(symbolic_link))
        except ConfigurationError:
            pass
        else:
            raise AssertionError("symbolically linked output paths were accepted")
        validate_distinct_output_paths("-", "-")

        before_entries = {path.name for path in directory.iterdir()}
        old_inode = json_path.stat().st_ino
        atomic_replace_text(json_path, "new benchmark report\n")
        assert json_path.read_text(encoding="utf-8") == "new benchmark report\n"
        assert json_path.stat().st_ino != old_inode
        assert {path.name for path in directory.iterdir()} == before_entries

        directory_target = directory / "cannot-replace-directory"
        directory_target.mkdir()
        try:
            atomic_replace_text(directory_target, "must not remain staged\n")
        except OSError:
            pass
        else:
            raise AssertionError("atomic replacement unexpectedly replaced a directory")
        assert not any(
            path.name.startswith(f".{directory_target.name}.")
            for path in directory.iterdir()
        )

        executable = directory / "synthetic-executable"
        executable.write_bytes(b"initial executable bytes\n")
        initial_binary = {
            "requested_path": str(executable),
            "resolved_path": str(executable.resolve()),
            "sha256": sha256_file(executable),
        }
        assert verify_executable_integrity(initial_binary)["unchanged"] is True
        executable.write_bytes(b"mutated executable bytes\n")
        mutation = verify_executable_integrity(initial_binary)
        assert mutation["unchanged"] is False
        assert mutation["status"] == "changed"
        assert mutation["final_sha256"] != mutation["initial_sha256"]
        synthetic_run = {"status": "ok", "error": None, "metrics": {"time": 1.0}}
        invalidate_runs_for_executable_change([synthetic_run], mutation)
        assert synthetic_run["status"] == "executable_changed"
        assert synthetic_run["metrics"] == {}

    expanded = expand_command(
        parse_template("{program} --engine {engine} --seed {seed}"),
        program="/tmp/program with spaces",
        engine="candidate",
        seed=17,
        repeat=2,
        n=32,
        threads=4,
        affinity="0-3",
        taskset_program="taskset",
    )
    assert expanded == [
        "taskset",
        "--cpu-list",
        "0-3",
        "/tmp/program with spaces",
        "--engine",
        "candidate",
        "--seed",
        "17",
    ]
    values = [1.0, 2.0, 4.0]
    assert statistics.median(values) == 2.0
    assert math.isclose(geometric_mean(values), 2.0)
    assert math.isclose(percentile(values, 0.05), 1.1)
    assert math.isclose(percentile(values, 0.95), 3.8)

    constant_summary = summarize_ratios(
        {10: 2.0, 20: 2.0, 30: 2.0},
        bootstrap_samples=100,
        bootstrap_seed=7,
    )
    assert constant_summary["median"] == 2.0
    assert constant_summary["geometric_mean"] == 2.0
    assert constant_summary["bootstrap_95_ci"]["median"] == [2.0, 2.0]
    assert constant_summary["bootstrap_95_ci"]["geometric_mean"] == [2.0, 2.0]

    synthetic_runs: list[dict[str, Any]] = []
    synthetic_values = {
        ("base", 1, 0): (4.0, 6.0),
        ("cand", 1, 0): (2.0, 3.0),
        ("base", 1, 1): (6.0, 9.0),
        ("cand", 1, 1): (3.0, 4.5),
        ("base", 2, 0): (3.0, 5.0),
        ("cand", 2, 0): (2.0, 4.0),
        ("base", 2, 1): (100.0, 100.0),  # unmatched failure; must be excluded
    }
    for (engine, seed, repeat), (compression, total) in synthetic_values.items():
        status = "timeout" if (engine, seed, repeat) == ("base", 2, 1) else "ok"
        synthetic_runs.append(
            {
                "engine": engine,
                "pair_candidate": "cand",
                "seed": seed,
                "repeat": repeat,
                "status": status,
                "result": {
                    "state": {
                        "checksum": (
                            "different"
                            if (engine, seed, repeat) == ("cand", 2, 0)
                            else f"state-{seed}-{repeat}"
                        )
                    }
                },
                "metrics": {
                    "compression_seconds": compression,
                    "total_seconds": total,
                    "process_wall_seconds": total + 0.25,
                },
            }
        )
    comparison = build_comparisons(
        synthetic_runs,
        baseline="base",
        candidates=["cand"],
        seeds=[1, 2],
        repeats=2,
        bootstrap_samples=100,
        bootstrap_seed=11,
        equivalence_key=None,
    )[0]
    compression = comparison["metrics"]["compression_seconds"]
    assert compression["paired_repeat_count"] == 3
    seed_records = {record["seed"]: record for record in compression["per_seed"]}
    assert seed_records[1]["ratio"] == 2.0
    assert seed_records[2]["ratio"] == 1.5
    assert seed_records[2]["missing_repeats"] == [1]
    assert compression["summary"]["seed_count"] == 2
    assert comparison["completion"] == {
        "scheduled_pair_count": 4,
        "baseline_completed_run_count": 3,
        "candidate_completed_run_count": 3,
        "both_completed_pair_count": 3,
        "both_completed_fraction": 0.75,
        "matched_pair_count": 3,
        "matched_completion_fraction": 0.75,
    }

    engine_completion = build_engine_run_completion(
        synthetic_runs, ["base", "cand"]
    )
    assert engine_completion["base"] == {
        "attempted_run_count": 4,
        "completed_run_count": 3,
        "failed_run_count": 1,
        "completion_fraction": 0.75,
        "status_counts": {"ok": 3, "timeout": 1},
    }
    assert engine_completion["cand"] == {
        "attempted_run_count": 3,
        "completed_run_count": 3,
        "failed_run_count": 0,
        "completion_fraction": 1.0,
        "status_counts": {"ok": 3},
    }

    equivalence_comparison = build_comparisons(
        synthetic_runs,
        baseline="base",
        candidates=["cand"],
        seeds=[1, 2],
        repeats=2,
        bootstrap_samples=100,
        bootstrap_seed=11,
        equivalence_key="state.checksum",
    )[0]
    assert equivalence_comparison["completion"]["both_completed_pair_count"] == 3
    assert equivalence_comparison["completion"]["matched_pair_count"] == 2
    assert equivalence_comparison["completion"]["matched_completion_fraction"] == 0.5
    assert (
        equivalence_comparison["metrics"]["compression_seconds"][
            "paired_repeat_count"
        ]
        == 2
    )

    git = shutil.which("git")
    if git:
        with tempfile.TemporaryDirectory(prefix="dense-random-benchmark-test-") as temp:
            repository = Path(temp)
            subprocess.run(
                [git, "init", "--quiet", str(repository)],
                capture_output=True,
                text=True,
                check=True,
            )
            tracked = repository / "tracked.txt"
            tracked.write_text("benchmark provenance test\n", encoding="utf-8")
            subprocess.run(
                [git, "-C", str(repository), "add", "tracked.txt"],
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(
                [
                    git,
                    "-C",
                    str(repository),
                    "-c",
                    "user.name=Benchmark Self Test",
                    "-c",
                    "user.email=benchmark-self-test@example.invalid",
                    "commit",
                    "--quiet",
                    "-m",
                    "test provenance",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            clean_source = git_source_manifest([repository])
            assert clean_source["repository_root"] == str(repository.resolve())
            assert clean_source["commit"]
            assert clean_source["dirty"] is False
            (repository / "untracked.txt").write_text("dirty\n", encoding="utf-8")
            assert git_source_manifest([repository])["dirty"] is True

    schedule_a = schedule_blocks([1, 2, 3], 2, ["a", "b"], "a", 99)
    schedule_b = schedule_blocks([1, 2, 3], 2, ["a", "b"], "a", 99)
    assert schedule_a == schedule_b
    assert all(sorted(block["engine_order"]) == ["a", "b"] for block in schedule_a)
    print("benchmark.py self-test: PASS")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    harness_argv = [sys.argv[0], *(list(argv) if argv is not None else sys.argv[1:])]
    if args.self_test:
        run_self_tests()
        return 0

    try:
        engines, seeds, baseline, child_environment = validate_arguments(args)
        template_tokens = parse_template(args.command_template)
        # Validate formatting before any expensive child process is started.
        expand_command(
            template_tokens,
            program=args.program,
            engine=engines[0],
            seed=seeds[0],
            repeat=0,
            n=args.n,
            threads=args.threads,
            affinity=args.affinity,
            taskset_program=args.taskset_program,
        )
    except (ConfigurationError, ValueError) as error:
        parser.error(str(error))

    started_at = utc_now()
    # Capture all potentially mutable provenance before even constructing the
    # randomized schedule, and therefore before any child process can run.
    machine = machine_manifest(args.program, args.compiler_command)
    schedule = schedule_blocks(seeds, args.repeats, engines, baseline, args.order_seed)
    runs: list[dict[str, Any]] = []
    for block in schedule:
        for position, engine in enumerate(block["engine_order"]):
            command = expand_command(
                template_tokens,
                program=args.program,
                engine=engine,
                seed=block["seed"],
                repeat=block["repeat"],
                n=args.n,
                threads=args.threads,
                affinity=args.affinity,
                taskset_program=args.taskset_program,
            )
            runs.append(
                run_one(
                    command=command,
                    engine=engine,
                    seed=block["seed"],
                    repeat=block["repeat"],
                    n=args.n,
                    block_index=block["block_index"],
                    pair_candidate=block["candidate"],
                    position_in_block=position,
                    timeout_seconds=args.timeout,
                    compression_key=args.compression_key,
                    total_key=args.total_key,
                    overlaps_key=args.overlaps_key or None,
                    valid_key=args.valid_key or None,
                    identity_check=not args.no_identity_check,
                    child_environment=child_environment,
                )
            )

    executable_integrity = verify_executable_integrity(machine["binary"])
    invalidate_runs_for_executable_change(runs, executable_integrity)
    candidates = [engine for engine in engines if engine != baseline]
    comparisons = build_comparisons(
        runs,
        baseline=baseline,
        candidates=candidates,
        seeds=seeds,
        repeats=args.repeats,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        equivalence_key=args.equivalence_key or None,
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "generated_at_local": local_now(),
        "started_at": started_at,
        "harness_argv": harness_argv,
        "configuration": {
            "program": args.program,
            "command_template": args.command_template,
            "engines": engines,
            "baseline": baseline,
            "seeds": seeds,
            "repeats": args.repeats,
            "n": args.n,
            "threads": args.threads,
            "timeout_seconds": args.timeout,
            "order_seed": args.order_seed,
            "bootstrap_seed": args.bootstrap_seed,
            "bootstrap_samples": args.bootstrap_samples,
            "affinity": args.affinity,
            "taskset_program": args.taskset_program if args.affinity else None,
            "child_environment": child_environment,
            "compression_key": args.compression_key,
            "total_key": args.total_key,
            "overlaps_key": args.overlaps_key or None,
            "valid_key": args.valid_key or None,
            "equivalence_key": args.equivalence_key or None,
            "identity_check": not args.no_identity_check,
        },
        "metric_definitions": {
            "compression_seconds": (
                f"program JSON field {args.compression_key}; primary algorithm timing"
            ),
            "total_seconds": (
                f"program JSON field {args.total_key}; sum of program-instrumented phases"
            ),
            "process_wall_seconds": (
                "harness-observed subprocess wall time including process startup and CLI"
            ),
        },
        "machine": machine,
        "executable_integrity": executable_integrity,
        "benchmark_evidence_valid": executable_integrity.get("unchanged"),
        "schedule": schedule,
        "run_status_counts": dict(collections.Counter(run["status"] for run in runs)),
        "engine_run_completion": build_engine_run_completion(runs, engines),
        "runs": runs,
        "comparisons": comparisons,
    }
    write_artifacts(
        report,
        json_out=args.json_out,
        markdown_out=args.markdown_out,
    )
    return 0 if all(run["status"] == "ok" for run in runs) else 2


if __name__ == "__main__":
    raise SystemExit(main())
