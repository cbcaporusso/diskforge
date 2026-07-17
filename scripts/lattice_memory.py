#!/usr/bin/env python3
"""Measure residual lattice memory after lattice-MC initialization.

The production initializer starts from a deterministic near-square rectangular
grid, not a triangular grid.  This diagnostic therefore reports reciprocal
Bragg modes of that actual initializer and an aligned, label-resolved
displacement from it.  Three independently rounded, density-scaled directional
probes are included as an orientation-locked structural diagnostic; they are
not asserted to form a reciprocal triad or lattice shell.

Every child run uses equal initial and final packing fractions, so compression
performs zero steps and the coordinate output is exactly the post-initializer
configuration.  Only the Python standard library and helpers from benchmark.py
are used.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

import benchmark


DEFAULT_SWEEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
DEFAULT_SEEDS = "1:9"
TRIANGULAR_MODE_ANGLES_DEGREES = (30.0, 90.0, 150.0)
MAX_SIZE_T = (1 << (8 * struct.calcsize("P"))) - 1
MAX_UINT64 = (1 << 64) - 1
DEFAULT_MAX_RUNS = 10_000
HARD_MAX_RUNS = 1_000_000
MAX_PARTICLE_COUNT = (1 << 31) - 1
HARD_MAX_BOOTSTRAP_WORK = 100_000_000
DEFAULT_RETAINED_STREAM_BYTES = 64 * 1024
HARD_MAX_RETAINED_STREAM_BYTES = 16 * 1024 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
RELEVANT_ENVIRONMENT_KEYS = (
    "GOMP_CPU_AFFINITY",
    "GOMP_SPINCOUNT",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "OMP_DYNAMIC",
    "OMP_NUM_THREADS",
    "OMP_PLACES",
    "OMP_PROC_BIND",
    "OMP_SCHEDULE",
    "OMP_WAIT_POLICY",
    "PATH",
    "TZ",
)

CONFIGURATION_HEADER = re.compile(
    r"^# engine (?P<engine>\S+) seed (?P<seed>[0-9]+) "
    r"N (?P<n>[0-9]+) box (?P<box>\S+) radius (?P<radius>\S+)$"
)


class DiagnosticError(ValueError):
    """Raised when a child result or coordinate artifact is inconsistent."""


def require_safe_report_path(
    value: str,
    *,
    protected_paths: Sequence[Path],
) -> Path:
    """Reject a report target that aliases an input executable or this script."""

    report = benchmark.resolved_output_path(value)
    if report.exists() and not report.is_file():
        raise benchmark.ConfigurationError(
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
                raise benchmark.ConfigurationError(
                    f"cannot compare report and protected path: {error}"
                ) from error
        if aliased:
            raise benchmark.ConfigurationError(
                f"--json-out must not alias protected input {str(protected)!r}"
            )
    return report


def file_identity_manifest(path: Path) -> dict[str, Any]:
    """Capture the canonical path, byte count, and SHA-256 of a required file."""

    resolved = path.expanduser().resolve(strict=True)
    stat = resolved.stat()
    return {
        "resolved_path": str(resolved),
        "size_bytes": stat.st_size,
        "sha256": benchmark.sha256_file(resolved),
    }


def verify_file_identity(initial: Mapping[str, Any]) -> dict[str, Any]:
    """Re-hash a script or dependency and compare it with its pre-run identity."""

    resolved_path = initial.get("resolved_path")
    result: dict[str, Any] = {
        "initial_resolved_path": resolved_path,
        "final_resolved_path": None,
        "initial_sha256": initial.get("sha256"),
        "final_sha256": None,
        "unchanged": False,
    }
    if not isinstance(resolved_path, str) or not initial.get("sha256"):
        result["error"] = "pre-run file path or SHA-256 was unavailable"
        return result
    try:
        final_path = Path(resolved_path).resolve(strict=True)
    except OSError as error:
        result["error"] = f"file could not be resolved after the runs: {error}"
        return result
    final_sha256 = benchmark.sha256_file(final_path)
    result["final_resolved_path"] = str(final_path)
    result["final_sha256"] = final_sha256
    result["unchanged"] = (
        str(final_path) == resolved_path
        and final_sha256 is not None
        and final_sha256 == initial.get("sha256")
    )
    if not result["unchanged"]:
        result["error"] = "resolved path or SHA-256 changed during analysis"
    return result


def finalize_run_executable_identity(
    record: dict[str, Any],
    before: Mapping[str, Any],
) -> None:
    after = verify_file_identity(before)
    unchanged = after["unchanged"] is True
    record["executable_after"] = after
    record["executable_unchanged_during_run"] = unchanged
    if not unchanged:
        record.update(
            {
                "status": "executable_changed",
                "analysis_evidence_valid": False,
                "error": "executable identity changed during this run",
            }
        )


def inspect_spooled_stream(path: Path, retained_byte_cap: int) -> dict[str, Any]:
    """Hash a child stream and retain at most its final configured byte count."""

    byte_count = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    retained_byte_count = min(byte_count, retained_byte_cap)
    with path.open("rb") as handle:
        if retained_byte_count:
            handle.seek(byte_count - retained_byte_count)
            retained = handle.read(retained_byte_count)
        else:
            retained = b""
    if len(retained) != retained_byte_count:
        raise DiagnosticError("failed to retain the requested child-stream bytes")
    truncated = byte_count > retained_byte_cap
    try:
        retained_text = retained.decode("utf-8", errors="strict")
        decode_errors = False
    except UnicodeDecodeError:
        retained_text = retained.decode("utf-8", errors="replace")
        decode_errors = True
    return {
        "byte_count": byte_count,
        "sha256": digest.hexdigest(),
        "raw_sha256": digest.hexdigest(),
        "retained_byte_cap": retained_byte_cap,
        "retained_byte_count": retained_byte_count,
        "retained_region": "tail" if truncated else "complete",
        "retained_text": retained_text,
        "text_encoding": "utf-8",
        "decode_error_policy": "replace",
        "decode_errors": decode_errors,
        "truncated": truncated,
    }


def read_run_manifest(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a size-bounded v2 run manifest and return raw-byte evidence."""

    byte_count = path.stat().st_size
    if byte_count > MAX_MANIFEST_BYTES:
        raise DiagnosticError(
            f"run manifest has {byte_count} bytes; limit is {MAX_MANIFEST_BYTES}"
        )
    raw = path.read_bytes()
    if len(raw) != byte_count:
        raise DiagnosticError("run manifest byte count changed while reading")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise DiagnosticError("run manifest is not valid UTF-8") from error
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise DiagnosticError(f"run manifest is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise DiagnosticError("run manifest root is not an object")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise DiagnosticError(
            f"run manifest is not strict finite JSON: {error}"
        ) from error
    return value, {
        "byte_count": byte_count,
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "text_encoding": "utf-8",
    }


def manifest_object(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DiagnosticError(f"manifest field {field} is not an object")
    return value


def manifest_integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DiagnosticError(f"manifest field {field} is not an integer")
    return value


def manifest_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiagnosticError(f"manifest field {field} is not numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise DiagnosticError(f"manifest field {field} is not finite")
    return converted


def validate_run_manifest(
    manifest: Mapping[str, Any],
    result: Mapping[str, Any],
    coordinates: Mapping[str, Any],
    *,
    args: argparse.Namespace,
    seed: int,
    mc_sweeps: int,
    manifest_path: Path,
    coordinate_path: Path,
) -> dict[str, Any]:
    """Lock the diagnostic run to its resolved v2 preparation parameters."""

    if (
        manifest.get("schema") != "dense_random.run-manifest"
        or manifest.get("schema_version") != 2
        or manifest.get("status") != "complete"
    ):
        raise DiagnosticError("run manifest schema, version, or status differs")

    parameters = manifest_object(manifest.get("parameters"), "parameters")
    expected_parameters = {
        "engine_request": args.engine,
        "initializer": "lattice-mc",
        "particle_count": args.n,
        "seed": str(seed),
        "initial_packing_fraction": args.packing_fraction,
        "final_packing_fraction": args.packing_fraction,
        "final_radius": args.radius,
        "mc_sweeps": mc_sweeps,
        "mc_step_scale": args.mc_step_scale,
        "threads_requested": args.threads,
        "oracle_enabled": False,
    }
    for field, expected in expected_parameters.items():
        if parameters.get(field) != expected:
            raise DiagnosticError(
                f"manifest parameter {field}={parameters.get(field)!r}; "
                f"expected {expected!r}"
            )

    initialization = manifest_object(
        manifest.get("initialization"), "initialization"
    )
    initial_state = manifest_object(
        initialization.get("state"), "initialization.state"
    )
    statistics_object = manifest_object(
        initialization.get("statistics"), "initialization.statistics"
    )
    rng = manifest_object(initialization.get("rng"), "initialization.rng")
    result_state = manifest_object(result.get("state"), "result.state")

    expected_trials = args.n * mc_sweeps
    trials = manifest_integer(
        statistics_object.get("trials"), "initialization.statistics.trials"
    )
    accepted = manifest_integer(
        statistics_object.get("accepted"), "initialization.statistics.accepted"
    )
    rng_draws = manifest_integer(
        statistics_object.get("rng_draws"), "initialization.statistics.rng_draws"
    )
    if trials != expected_trials:
        raise DiagnosticError(
            f"manifest initialization trials={trials}; expected {expected_trials}"
        )
    if not 0 <= accepted <= trials:
        raise DiagnosticError("manifest initialization accepted count is invalid")
    acceptance_fraction = statistics_object.get("acceptance_fraction")
    if trials == 0:
        if acceptance_fraction is not None:
            raise DiagnosticError("zero-trial manifest acceptance fraction is non-null")
    else:
        expected_fraction = accepted / trials
        if manifest_float(
            acceptance_fraction,
            "initialization.statistics.acceptance_fraction",
        ) != expected_fraction:
            raise DiagnosticError("manifest acceptance fraction is inconsistent")

    if (
        rng.get("algorithm") != "std::mt19937_64"
        or rng.get("seed") != str(seed)
        or manifest_integer(
            rng.get("draws_consumed"), "initialization.rng.draws_consumed"
        ) != rng_draws
        or not isinstance(rng.get("continuation_probe_next_raw"), str)
    ):
        raise DiagnosticError("manifest initialization RNG evidence is inconsistent")

    fingerprint = coordinates["fingerprint"]
    if (
        initial_state.get("checksum") != fingerprint
        or result_state.get("checksum") != fingerprint
    ):
        raise DiagnosticError(
            "manifest initial, final JSON, and coordinate FNV fingerprints differ"
        )
    if (
        initial_state.get("n") != args.n
        or initial_state.get("box") != coordinates["box"]
        or initial_state.get("radius") != coordinates["radius"]
        or initial_state.get("requested_packing_fraction")
            != args.packing_fraction
    ):
        raise DiagnosticError("manifest initial state differs from requested coordinates")
    tolerance = 32.0 * sys.float_info.epsilon * max(1.0, args.packing_fraction)
    if not math.isclose(
        manifest_float(
            initial_state.get("actual_packing_fraction"),
            "initialization.state.actual_packing_fraction",
        ),
        args.packing_fraction,
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise DiagnosticError("manifest actual initial packing fraction differs")

    results = manifest.get("results")
    if results != [dict(result)]:
        raise DiagnosticError("manifest result object differs from captured stdout JSON")
    artifacts = manifest_object(manifest.get("artifacts"), "artifacts")
    if (
        artifacts.get("manifest") != str(manifest_path)
        or artifacts.get("coordinates") != [str(coordinate_path)]
    ):
        raise DiagnosticError("manifest artifact paths differ from the invocation")

    return {
        "state": dict(initial_state),
        "statistics": dict(statistics_object),
        "rng": dict(rng),
    }


def range_item_count(start: int, stop: int, step: int) -> int:
    """Return ``len(range(start, stop, step))`` without platform overflow."""

    if step > 0:
        if start >= stop:
            return 0
        return (stop - start + step - 1) // step
    if start <= stop:
        return 0
    magnitude = -step
    return (start - stop + magnitude - 1) // magnitude


def parse_nonnegative_groups(
    groups: Iterable[str],
    *,
    name: str,
    maximum_value: int = MAX_SIZE_T,
    maximum_items: int = DEFAULT_MAX_RUNS,
) -> list[int]:
    """Parse bounded comma-separated integers and start:stop[:step] ranges."""

    if maximum_items < 1:
        raise benchmark.ConfigurationError(
            f"maximum {name} item count must be positive"
        )

    values: list[int] = []
    for group in groups:
        for token in group.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" not in token:
                value = int(token, 0)
                if value < 0 or value > maximum_value:
                    raise benchmark.ConfigurationError(
                        f"{name} values must be in [0, {maximum_value}]"
                    )
                if len(values) >= maximum_items:
                    raise benchmark.ConfigurationError(
                        f"{name} specification exceeds the {maximum_items}-item limit"
                    )
                values.append(value)
                continue
            parts = token.split(":")
            if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
                raise benchmark.ConfigurationError(
                    f"invalid {name} range: {token!r}"
                )
            start = int(parts[0], 0)
            stop = int(parts[1], 0)
            step = int(parts[2], 0) if len(parts) == 3 and parts[2] else 1
            if step == 0:
                raise benchmark.ConfigurationError(
                    f"zero step in {name} range: {token!r}"
                )
            item_count = range_item_count(start, stop, step)
            if item_count:
                final_value = start + (item_count - 1) * step
                if (
                    start < 0
                    or start > maximum_value
                    or final_value < 0
                    or final_value > maximum_value
                ):
                    raise benchmark.ConfigurationError(
                        f"{name} values must be in [0, {maximum_value}]"
                    )
            if item_count > maximum_items - len(values):
                raise benchmark.ConfigurationError(
                    f"{name} range {token!r} exceeds the "
                    f"{maximum_items}-item limit"
                )
            values.extend(range(start, stop, step))

    if not values:
        raise benchmark.ConfigurationError(f"at least one {name} value is required")
    duplicates = [
        value
        for value, count in collections.Counter(values).items()
        if count > 1
    ]
    if duplicates:
        raise benchmark.ConfigurationError(
            f"duplicate {name} values are not allowed: {duplicates}"
        )
    return values


def finite_float(text: str, field: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise DiagnosticError(f"{field} is not a floating-point number") from error
    if not math.isfinite(value):
        raise DiagnosticError(f"{field} is not finite")
    return value


def state_fingerprint(
    points: Sequence[tuple[float, float]], radius: float, box: float
) -> str:
    """Reproduce dense_random's 64-bit FNV state fingerprint exactly."""

    offset_basis = 1469598103934665603
    prime = 1099511628211
    mask = (1 << 64) - 1
    value = offset_basis

    def mix(word: int) -> None:
        nonlocal value
        value ^= word
        value = (value * prime) & mask

    def double_bits(number: float) -> int:
        return struct.unpack("<Q", struct.pack("<d", number))[0]

    mix(len(points))
    mix(double_bits(radius))
    mix(double_bits(box))
    for x, y in points:
        mix(double_bits(x))
        mix(double_bits(y))
    return f"0x{value:x}"


def parse_configuration(
    path: Path,
    *,
    expected_engine: str,
    expected_seed: int,
    expected_n: int,
) -> dict[str, Any]:
    """Parse and strictly validate a dense_random coordinate artifact."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise DiagnosticError(f"cannot read coordinate output: {error}") from error
    if len(lines) != expected_n + 3:
        raise DiagnosticError(
            f"coordinate output has {len(lines)} lines; expected {expected_n + 3}"
        )
    if lines[0] != "# dense_random C++20 configuration":
        raise DiagnosticError("coordinate output has an unknown format header")
    header = CONFIGURATION_HEADER.fullmatch(lines[1])
    if header is None:
        raise DiagnosticError("coordinate output has an invalid state header")
    if lines[2] != "# columns: particle x y radius":
        raise DiagnosticError("coordinate output has an invalid column header")

    engine = header.group("engine")
    seed = int(header.group("seed"))
    n = int(header.group("n"))
    box = finite_float(header.group("box"), "coordinate header box")
    radius = finite_float(header.group("radius"), "coordinate header radius")
    if engine != expected_engine or seed != expected_seed or n != expected_n:
        raise DiagnosticError(
            "coordinate identity differs from the requested engine, seed, or size"
        )
    if box <= 0.0 or radius <= 0.0:
        raise DiagnosticError("coordinate box and radius must be positive")

    points: list[tuple[float, float]] = []
    for expected_particle, line in enumerate(lines[3:]):
        fields = line.split()
        if len(fields) != 4:
            raise DiagnosticError(
                f"coordinate row {expected_particle} does not have four fields"
            )
        try:
            particle = int(fields[0], 10)
        except ValueError as error:
            raise DiagnosticError(
                f"coordinate row {expected_particle} has an invalid particle ID"
            ) from error
        if particle != expected_particle:
            raise DiagnosticError(
                f"coordinate row {expected_particle} has particle ID {particle}"
            )
        x = finite_float(fields[1], f"particle {particle} x")
        y = finite_float(fields[2], f"particle {particle} y")
        row_radius = finite_float(fields[3], f"particle {particle} radius")
        if not (0.0 <= x < box and 0.0 <= y < box):
            raise DiagnosticError(f"particle {particle} is outside the periodic box")
        if row_radius != radius:
            raise DiagnosticError(f"particle {particle} radius differs from the header")
        points.append((x, y))

    return {
        "engine": engine,
        "seed": seed,
        "n": n,
        "box": box,
        "radius": radius,
        "points": points,
        "fingerprint": state_fingerprint(points, radius, box),
    }


def initializer_geometry(n: int, box: float) -> dict[str, Any]:
    """Return the exact deterministic grid used by initialize_lattice_mc."""

    columns = math.ceil(math.sqrt(float(n)))
    rows = (n + columns - 1) // columns
    spacing_x = box / columns
    spacing_y = box / rows
    points = [
        (
            spacing_x * ((particle % columns) + 0.5),
            spacing_y * ((particle // columns) + 0.5),
        )
        for particle in range(n)
    ]
    return {
        "columns": columns,
        "rows": rows,
        "spacing_x": spacing_x,
        "spacing_y": spacing_y,
        "points": points,
    }


def mode_amplitude(
    points: Sequence[tuple[float, float]],
    box: float,
    mode_x: int,
    mode_y: int,
) -> float:
    """Return |N^-1 sum exp(i 2 pi (mx*x+my*y)/L)|."""

    phases = [
        2.0 * math.pi * (mode_x * x + mode_y * y) / box
        for x, y in points
    ]
    real = math.fsum(math.cos(phase) for phase in phases) / len(points)
    imaginary = math.fsum(math.sin(phase) for phase in phases) / len(points)
    return math.hypot(real, imaginary)


def bragg_mode_record(
    points: Sequence[tuple[float, float]],
    box: float,
    mode_x: int,
    mode_y: int,
) -> dict[str, Any]:
    amplitude = mode_amplitude(points, box, mode_x, mode_y)
    return {
        "indices": [mode_x, mode_y],
        "amplitude": amplitude,
        "power": amplitude * amplitude,
    }


def bragg_peak_with_local_background(
    points: Sequence[tuple[float, float]],
    box: float,
    mode_x: int,
    mode_y: int,
) -> dict[str, Any]:
    """Return a peak and the eight immediately neighboring reciprocal modes."""

    peak = bragg_mode_record(points, box, mode_x, mode_y)
    background_modes = [
        bragg_mode_record(points, box, mode_x + delta_x, mode_y + delta_y)
        for delta_x in (-1, 0, 1)
        for delta_y in (-1, 0, 1)
        if (delta_x != 0 or delta_y != 0)
        and (mode_x + delta_x != 0 or mode_y + delta_y != 0)
    ]
    background_power = math.fsum(
        float(mode["power"]) for mode in background_modes
    ) / len(background_modes)
    peak["local_background_modes"] = background_modes
    peak["local_background_mean_power"] = background_power
    peak["peak_minus_local_background"] = (
        float(peak["power"]) - background_power
    )
    return peak


def nearest_periodic_mode(
    target_radius: float, target_angle_degrees: float
) -> tuple[int, int]:
    """Choose the closest integer reciprocal-box vector to a target vector."""

    angle = math.radians(target_angle_degrees)
    target_x = target_radius * math.cos(angle)
    target_y = target_radius * math.sin(angle)
    center_x = math.floor(target_x)
    center_y = math.floor(target_y)
    candidates: list[tuple[tuple[float, float, int, int, int, int], int, int]] = []
    for mode_x in range(center_x - 2, center_x + 4):
        for mode_y in range(center_y - 2, center_y + 4):
            if mode_x == 0 and mode_y == 0:
                continue
            vector_error = (mode_x - target_x) ** 2 + (mode_y - target_y) ** 2
            radial_error = abs(math.hypot(mode_x, mode_y) - target_radius)
            key = (
                vector_error,
                radial_error,
                abs(mode_y),
                abs(mode_x),
                mode_x,
                mode_y,
            )
            candidates.append((key, mode_x, mode_y))
    _, mode_x, mode_y = min(candidates)
    return mode_x, mode_y


def triangular_directional_probes(
    points: Sequence[tuple[float, float]], box: float
) -> dict[str, Any]:
    """Measure three independently rounded, density-scaled directional probes.

    For number density rho, an equilateral triangular lattice has direct
    spacing a=sqrt(2/(sqrt(3)*rho)) and first reciprocal-shell magnitude
    4*pi/(sqrt(3)*a).  In units of the square box's fundamental reciprocal
    wave number, this is sqrt(2*N/sqrt(3)).  Each target direction is rounded
    independently to a nearby integer mode so the probes are invariant under
    periodic wrapping and global translations.  The rounded vectors need not
    close as a reciprocal triad and are not called a triangular lattice shell.
    """

    target_radius = math.sqrt(2.0 * len(points) / math.sqrt(3.0))
    modes: list[dict[str, Any]] = []
    for target_angle in TRIANGULAR_MODE_ANGLES_DEGREES:
        mode_x, mode_y = nearest_periodic_mode(target_radius, target_angle)
        record = bragg_mode_record(points, box, mode_x, mode_y)
        actual_radius = math.hypot(mode_x, mode_y)
        actual_angle = math.degrees(math.atan2(mode_y, mode_x))
        record.update(
            {
                "target_angle_degrees": target_angle,
                "actual_angle_degrees": actual_angle,
                "angular_error_degrees": actual_angle - target_angle,
                "target_index_radius": target_radius,
                "actual_index_radius": actual_radius,
                "relative_radial_error":
                    (actual_radius - target_radius) / target_radius,
            }
        )
        modes.append(record)

    powers = [float(mode["power"]) for mode in modes]
    mean_power = math.fsum(powers) / len(powers)
    geometric_power = math.prod(powers) ** (1.0 / len(powers))
    random_power = 1.0 / len(points)
    return {
        "modes": modes,
        "mean_power": mean_power,
        "minimum_power": min(powers),
        "geometric_mean_power": geometric_power,
        "independent_uniform_power": random_power,
        "independent_uniform_baseline_adjusted_power":
            (mean_power - random_power) / (1.0 - random_power),
    }


def minimum_image(displacement: float, box: float) -> float:
    return displacement - box * math.floor(displacement / box + 0.5)


def circular_shift(displacements: Sequence[float], box: float) -> tuple[float, float]:
    phases = [2.0 * math.pi * displacement / box for displacement in displacements]
    mean_real = math.fsum(math.cos(phase) for phase in phases) / len(phases)
    mean_imaginary = math.fsum(math.sin(phase) for phase in phases) / len(phases)
    shift = box * math.atan2(mean_imaginary, mean_real) / (2.0 * math.pi)
    return shift, math.hypot(mean_real, mean_imaginary)


def displacement_metrics(
    points: Sequence[tuple[float, float]],
    ideal_points: Sequence[tuple[float, float]],
    box: float,
    radius: float,
) -> dict[str, float]:
    if len(points) != len(ideal_points):
        raise DiagnosticError("observed and ideal coordinate counts differ")
    dx = [minimum_image(point[0] - ideal[0], box) for point, ideal in zip(points, ideal_points)]
    dy = [minimum_image(point[1] - ideal[1], box) for point, ideal in zip(points, ideal_points)]
    shift_x, resultant_x = circular_shift(dx, box)
    shift_y, resultant_y = circular_shift(dy, box)
    aligned_dx = [minimum_image(value - shift_x, box) for value in dx]
    aligned_dy = [minimum_image(value - shift_y, box) for value in dy]
    raw_msd = math.fsum(x * x + y * y for x, y in zip(dx, dy)) / len(points)
    aligned_msd = (
        math.fsum(x * x + y * y for x, y in zip(aligned_dx, aligned_dy))
        / len(points)
    )
    diameter = 2.0 * radius
    return {
        "raw_rms_over_diameter": math.sqrt(raw_msd) / diameter,
        "circular_mean_aligned_rms_over_diameter":
            math.sqrt(aligned_msd) / diameter,
        "alignment_shift_x_over_box": shift_x / box,
        "alignment_shift_y_over_box": shift_y / box,
        "alignment_resultant_x": resultant_x,
        "alignment_resultant_y": resultant_y,
    }


def compute_metrics(
    points: Sequence[tuple[float, float]], box: float, radius: float
) -> dict[str, Any]:
    if len(points) < 2:
        raise DiagnosticError("lattice-memory metrics require at least two particles")
    geometry = initializer_geometry(len(points), box)
    initializer_modes = [
        bragg_peak_with_local_background(
            points, box, int(geometry["columns"]), 0
        ),
        bragg_peak_with_local_background(
            points, box, 0, int(geometry["rows"])
        ),
    ]
    powers = [float(mode["power"]) for mode in initializer_modes]
    background_powers = [
        float(mode["local_background_mean_power"])
        for mode in initializer_modes
    ]
    peak_minus_background = [
        float(mode["peak_minus_local_background"])
        for mode in initializer_modes
    ]
    mean_power = math.fsum(powers) / len(powers)
    random_power = 1.0 / len(points)
    return {
        "initializer_geometry": {
            "kind": "near-square-rectangular",
            "columns": geometry["columns"],
            "rows": geometry["rows"],
            "spacing_x": geometry["spacing_x"],
            "spacing_y": geometry["spacing_y"],
        },
        "initializer_bragg": {
            "modes": initializer_modes,
            "mean_power": mean_power,
            "minimum_power": min(powers),
            "independent_uniform_power": random_power,
            "independent_uniform_baseline_adjusted_power":
                (mean_power - random_power) / (1.0 - random_power),
            "local_background_mean_power":
                math.fsum(background_powers) / len(background_powers),
            "peak_minus_local_background_mean":
                math.fsum(peak_minus_background) / len(peak_minus_background),
        },
        "triangular_directional_probes": triangular_directional_probes(points, box),
        "label_displacement": displacement_metrics(
            points,
            geometry["points"],
            box,
            radius,
        ),
    }


SUMMARY_METRICS = {
    "initializer_bragg.mean_power": (
        "metrics.initializer_bragg.mean_power"
    ),
    "initializer_bragg.independent_uniform_baseline_adjusted_power": (
        "metrics.initializer_bragg.independent_uniform_baseline_adjusted_power"
    ),
    "initializer_bragg.local_background_mean_power": (
        "metrics.initializer_bragg.local_background_mean_power"
    ),
    "initializer_bragg.peak_minus_local_background_mean": (
        "metrics.initializer_bragg.peak_minus_local_background_mean"
    ),
    "triangular_directional_probes.mean_power": (
        "metrics.triangular_directional_probes.mean_power"
    ),
    "triangular_directional_probes.minimum_power": (
        "metrics.triangular_directional_probes.minimum_power"
    ),
    "triangular_directional_probes.geometric_mean_power": (
        "metrics.triangular_directional_probes.geometric_mean_power"
    ),
    "triangular_directional_probes.independent_uniform_baseline_adjusted_power": (
        "metrics.triangular_directional_probes."
        "independent_uniform_baseline_adjusted_power"
    ),
    "label_displacement.circular_mean_aligned_rms_over_diameter": (
        "metrics.label_displacement.circular_mean_aligned_rms_over_diameter"
    ),
    "label_displacement.raw_rms_over_diameter": (
        "metrics.label_displacement.raw_rms_over_diameter"
    ),
    "label_displacement.alignment_resultant_x": (
        "metrics.label_displacement.alignment_resultant_x"
    ),
    "label_displacement.alignment_resultant_y": (
        "metrics.label_displacement.alignment_resultant_y"
    ),
}


METRIC_DEFINITIONS = {
    "initializer_bragg.mode_amplitude": {
        "formula": "abs(N^-1 sum_j exp(i 2*pi*(mx*x_j+my*y_j)/L))",
        "modes": "(columns,0) and (0,rows) of the actual rectangular initializer",
        "range": "[0,1] up to floating-point roundoff",
        "interpretation": "one is perfect retained initializer registry; small is weak registry",
    },
    "initializer_bragg.mean_power": {
        "formula": "mean of the two initializer-mode amplitudes squared",
        "independent_uniform_expectation": "1/N",
    },
    "initializer_bragg.independent_uniform_baseline_adjusted_power": {
        "formula": "(mean_power-1/N)/(1-1/N)",
        "interpretation": (
            "adjusted against independent uniform points; 1/N is not a "
            "hard-disk null expectation, and the value is not clipped"
        ),
    },
    "initializer_bragg.local_background": {
        "formula": (
            "mean power of the available eight nearest integer reciprocal "
            "neighbors around each rectangular initializer peak"
        ),
        "interpretation": (
            "local spectral background, not an interacting-hard-disk null model"
        ),
    },
    "initializer_bragg.peak_minus_local_background_mean": {
        "formula": "mean over the two initializer peaks of peak power minus local-background power",
        "interpretation": "local peak contrast; may be negative",
    },
    "triangular_directional_probes": {
        "formula": "three independently rounded periodic integer-mode powers at density-scaled target directions",
        "target_angles_degrees": list(TRIANGULAR_MODE_ANGLES_DEGREES),
        "target_index_radius": "sqrt(2*N/sqrt(3))",
        "interpretation": (
            "orientation-locked directional probes; independently rounded "
            "vectors need not close as a reciprocal triad and are neither a "
            "triangular shell nor rotation invariant"
        ),
    },
    "triangular_directional_probes.independent_uniform_baseline_adjusted_power": {
        "formula": "(mean_power-1/N)/(1-1/N)",
        "interpretation": (
            "adjusted against independent uniform points; 1/N is not a "
            "hard-disk null expectation, and the value is not clipped"
        ),
    },
    "label_displacement.circular_mean_aligned_rms_over_diameter": {
        "formula": "sqrt(mean minimum-image squared displacement after circular-mean x/y translation alignment)/(2*r)",
        "interpretation": (
            "label-resolved memory; when either alignment resultant is low, "
            "the fitted global shift and aligned RMS are weakly determined"
        ),
    },
    "label_displacement.alignment_resultant": {
        "formula": "magnitude of the circular mean of labeled x or y displacements",
        "range": "[0,1]",
        "interpretation": "near zero means the fitted global translation is weakly determined",
    },
}


def bootstrap_summary(
    values_by_seed: Mapping[int, float],
    *,
    samples: int,
    random_seed: int,
) -> dict[str, Any]:
    seeds = sorted(values_by_seed)
    if not seeds:
        return {
            "seed_count": 0,
            "resampling_unit": "seed",
            "resampling_seed": random_seed,
            "bootstrap_samples": samples,
            "mean": None,
            "median": None,
            "p5": None,
            "p95": None,
            "bootstrap_95_ci": {"mean": None, "median": None},
            "interval_interpretation": (
                "marginal descriptive seed resampling conditional on successful "
                "runs; not an interval for a difference between sweep counts"
            ),
        }
    values = [values_by_seed[seed] for seed in seeds]
    rng = random.Random(random_seed)
    mean_draws: list[float] = []
    median_draws: list[float] = []
    for _ in range(samples):
        draw = [values_by_seed[rng.choice(seeds)] for _ in seeds]
        mean_draws.append(math.fsum(draw) / len(draw))
        median_draws.append(float(statistics.median(draw)))
    return {
        "seed_count": len(values),
        "resampling_unit": "seed",
        "resampling_seed": random_seed,
        "bootstrap_samples": samples,
        "mean": math.fsum(values) / len(values),
        "median": float(statistics.median(values)),
        "p5": benchmark.percentile(values, 0.05),
        "p95": benchmark.percentile(values, 0.95),
        "bootstrap_95_ci": {
            "mean": [
                benchmark.percentile(mean_draws, 0.025),
                benchmark.percentile(mean_draws, 0.975),
            ],
            "median": [
                benchmark.percentile(median_draws, 0.025),
                benchmark.percentile(median_draws, 0.975),
            ],
        },
        "interval_interpretation": (
            "marginal descriptive seed resampling conditional on successful "
            "runs; not an interval for a difference between sweep counts"
        ),
    }


def summarize_records(
    records: Sequence[Mapping[str, Any]],
    sweeps: Sequence[int],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for sweep in sweeps:
        subset = [record for record in records if record["mc_sweeps"] == sweep]
        successful = [record for record in subset if record["status"] == "ok"]
        metric_summaries: dict[str, Any] = {}
        for metric_name, path in SUMMARY_METRICS.items():
            values_by_seed = {
                int(record["seed"]): float(benchmark.get_path(record, path))
                for record in successful
            }
            stream_material = (
                f"{bootstrap_seed}\0{sweep}\0{metric_name}".encode("utf-8")
            )
            stream_seed = int.from_bytes(
                hashlib.sha256(stream_material).digest()[:8], "big"
            )
            metric_summaries[metric_name] = bootstrap_summary(
                values_by_seed,
                samples=bootstrap_samples,
                random_seed=stream_seed,
            )
        summaries[str(sweep)] = {
            "attempted_count": len(subset),
            "successful_count": len(successful),
            "conditional_on_success": True,
            "summary_population": "successful runs only",
            "status_counts": dict(
                collections.Counter(str(record["status"]) for record in subset)
            ),
            "metrics": metric_summaries,
        }
    return summaries


def validate_child_result(
    result: Mapping[str, Any],
    coordinates: Mapping[str, Any],
    *,
    engine: str,
    seed: int,
    n: int,
    packing_fraction: float,
    radius: float,
) -> None:
    expected_identity = {
        "engine": engine,
        "initializer": "lattice-mc",
        "n": n,
    }
    for key, expected in expected_identity.items():
        if result.get(key) != expected:
            raise DiagnosticError(
                f"result {key}={result.get(key)!r}; expected {expected!r}"
            )
    actual_seed = result.get("seed")
    if isinstance(actual_seed, bool) or (
        actual_seed != seed and actual_seed != str(seed)
    ):
        raise DiagnosticError(
            f"result seed={actual_seed!r}; expected {seed!r}"
        )
    state = result.get("state")
    counters = result.get("counters")
    if not isinstance(state, Mapping) or not isinstance(counters, Mapping):
        raise DiagnosticError("result state or counters object is missing")
    if counters.get("steps") != 0:
        raise DiagnosticError(
            "equal packing fractions unexpectedly performed compression steps"
        )
    if result.get("valid") is not None or result.get("oracle") is not None:
        raise DiagnosticError("--skip-oracle result did not report null validation")
    if state.get("box") != coordinates["box"]:
        raise DiagnosticError("JSON and coordinate box values differ")
    if state.get("radius") != coordinates["radius"] or state.get("radius") != radius:
        raise DiagnosticError("JSON, coordinate, or requested radius values differ")
    if state.get("checksum") != coordinates["fingerprint"]:
        raise DiagnosticError("JSON FNV fingerprint does not match coordinates")
    output_pf = state.get("packing_fraction")
    if isinstance(output_pf, bool) or not isinstance(output_pf, (int, float)):
        raise DiagnosticError("result packing fraction is not numeric")
    tolerance = 32.0 * sys.float_info.epsilon * max(1.0, packing_fraction)
    if not math.isclose(
        float(output_pf), packing_fraction, rel_tol=0.0, abs_tol=tolerance
    ):
        raise DiagnosticError("result packing fraction differs from the request")


def run_one(
    *,
    schedule_index: int,
    seed: int,
    mc_sweeps: int,
    args: argparse.Namespace,
    child_environment: Mapping[str, str],
    resolved_program: str,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schedule_index": schedule_index,
        "seed": seed,
        "mc_sweeps": mc_sweeps,
        "status": "launch_error",
        "error": None,
        "returncode": None,
        "timed_out": False,
        "timeout_seconds": args.timeout,
        "command": [],
        "command_display": "",
        "stdout": None,
        "stderr": None,
        "streams_truncated": False,
        "stream_decode_errors": False,
        "analysis_evidence_valid": False,
        "result_json_line": None,
        "result": None,
        "coordinate_sha256": None,
        "coordinate_fingerprint": None,
        "manifest_evidence": None,
        "manifest": None,
        "initialization_evidence": None,
        "metrics": None,
        "executable_before": None,
        "executable_after": None,
        "executable_unchanged_during_run": False,
    }
    try:
        executable_before = file_identity_manifest(Path(resolved_program))
    except OSError as error:
        record["error"] = f"cannot identify executable before run: {error}"
        return record
    record["executable_before"] = executable_before
    with tempfile.TemporaryDirectory(prefix="dense-random-lattice-memory-") as temp:
        coordinate_path = Path(temp) / "configuration.txt"
        manifest_path = Path(temp) / "run-manifest.json"
        stdout_path = Path(temp) / "stdout.bin"
        stderr_path = Path(temp) / "stderr.bin"
        command = [
            resolved_program,
            "run",
            "--engine",
            args.engine,
            "--n",
            str(args.n),
            "--seed",
            str(seed),
            "--init",
            "lattice-mc",
            "--pf-in",
            repr(args.packing_fraction),
            "--pf-end",
            repr(args.packing_fraction),
            "--radius-end",
            repr(args.radius),
            "--mc-sweeps",
            str(mc_sweeps),
            "--mc-step-scale",
            repr(args.mc_step_scale),
            "--threads",
            str(args.threads),
            "--json",
            "--skip-oracle",
            "--output",
            str(coordinate_path),
            "--manifest",
            str(manifest_path),
        ]
        if args.affinity:
            command = [
                args.taskset_program,
                "--cpu-list",
                args.affinity,
                *command,
            ]
        record["command"] = command
        record["command_display"] = shlex.join(command)
        record["started_at"] = benchmark.utc_now()
        started = time.perf_counter()
        try:
            with stdout_path.open("wb") as stdout_handle, stderr_path.open(
                "wb"
            ) as stderr_handle:
                completed = subprocess.run(
                    command,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    timeout=args.timeout,
                    check=False,
                    env={**os.environ, **child_environment},
                )
        except subprocess.TimeoutExpired:
            record.update(
                {
                    "timed_out": True,
                    "status": "timeout",
                    "error": f"exceeded {args.timeout:g} seconds",
                }
            )
        except OSError as error:
            record.update({"status": "launch_error", "error": str(error)})
        else:
            record["returncode"] = completed.returncode
            if completed.returncode != 0:
                record.update(
                    {
                        "status": "nonzero_exit",
                        "error": f"process exited with status {completed.returncode}",
                    }
                )
            else:
                record["status"] = "pending_output_validation"
        finally:
            record["harness_wall_seconds"] = time.perf_counter() - started
            record["finished_at"] = benchmark.utc_now()

        try:
            stdout_evidence = inspect_spooled_stream(
                stdout_path, args.retained_stream_bytes
            )
            stderr_evidence = inspect_spooled_stream(
                stderr_path, args.retained_stream_bytes
            )
        except (OSError, DiagnosticError) as error:
            record.update(
                {
                    "status": "stream_evidence_error",
                    "error": f"cannot inspect spooled child streams: {error}",
                }
            )
            finalize_run_executable_identity(record, executable_before)
            return record

        record["stdout"] = stdout_evidence
        record["stderr"] = stderr_evidence
        record["streams_truncated"] = bool(
            stdout_evidence["truncated"] or stderr_evidence["truncated"]
        )
        record["stream_decode_errors"] = bool(
            stdout_evidence["decode_errors"] or stderr_evidence["decode_errors"]
        )
        if record["status"] == "nonzero_exit":
            stderr_tail = benchmark.sanitized_stream_tail(
                stderr_evidence["retained_text"]
            )
            if stderr_tail:
                record["error"] += f"; retained stderr tail: {stderr_tail}"
        elif record["status"] == "pending_output_validation":
            if record["streams_truncated"]:
                truncated_names = [
                    name
                    for name, evidence in (
                        ("stdout", stdout_evidence),
                        ("stderr", stderr_evidence),
                    )
                    if evidence["truncated"]
                ]
                record.update(
                    {
                        "status": "truncated_output",
                        "error": (
                            "successful child output exceeded the retained-byte "
                            "cap for " + ", ".join(truncated_names)
                        ),
                    }
                )
            elif record["stream_decode_errors"]:
                record.update(
                    {
                        "status": "invalid_stream_encoding",
                        "error": (
                            "successful child stdout or stderr was not valid UTF-8"
                        ),
                    }
                )
            else:
                try:
                    result, line_number = benchmark.parse_one_json_object_line(
                        stdout_evidence["retained_text"]
                    )
                    try:
                        json.dumps(result, allow_nan=False)
                    except (TypeError, ValueError) as error:
                        raise DiagnosticError(
                            f"child result is not strict finite JSON: {error}"
                        ) from error
                    coordinates = parse_configuration(
                        coordinate_path,
                        expected_engine=args.engine,
                        expected_seed=seed,
                        expected_n=args.n,
                    )
                    validate_child_result(
                        result,
                        coordinates,
                        engine=args.engine,
                        seed=seed,
                        n=args.n,
                        packing_fraction=args.packing_fraction,
                        radius=args.radius,
                    )
                    manifest, manifest_evidence = read_run_manifest(
                        manifest_path
                    )
                    initialization_evidence = validate_run_manifest(
                        manifest,
                        result,
                        coordinates,
                        args=args,
                        seed=seed,
                        mc_sweeps=mc_sweeps,
                        manifest_path=manifest_path,
                        coordinate_path=coordinate_path,
                    )
                    metrics = compute_metrics(
                        coordinates["points"],
                        float(coordinates["box"]),
                        float(coordinates["radius"]),
                    )
                    coordinate_sha256 = benchmark.sha256_file(coordinate_path)
                    if coordinate_sha256 is None:
                        raise DiagnosticError(
                            "coordinate output could not be hashed after validation"
                        )
                except (
                    benchmark.ResultParseError,
                    DiagnosticError,
                    KeyError,
                    OSError,
                    TypeError,
                ) as error:
                    record.update({"status": "invalid_output", "error": str(error)})
                else:
                    record.update(
                        {
                            "status": "ok",
                            "analysis_evidence_valid": True,
                            "result_json_line": line_number,
                            "result": result,
                            "coordinate_sha256": coordinate_sha256,
                            "coordinate_fingerprint": coordinates["fingerprint"],
                            "manifest_evidence": manifest_evidence,
                            "manifest": manifest,
                            "initialization_evidence": initialization_evidence,
                            "metrics": metrics,
                        }
                    )
    finalize_run_executable_identity(record, executable_before)
    return record


def build_schedule(
    seeds: Sequence[int],
    sweeps: Sequence[int],
    order_seed: int,
    *,
    max_runs: int,
) -> list[dict[str, int]]:
    if not seeds or not sweeps:
        raise benchmark.ConfigurationError(
            "schedule requires at least one seed and sweep count"
        )
    if len(seeds) > max_runs // len(sweeps):
        raise benchmark.ConfigurationError(
            f"requested seed/sweep product exceeds --max-runs={max_runs}"
        )
    schedule = [
        {"seed": seed, "mc_sweeps": sweep}
        for seed in seeds
        for sweep in sweeps
    ]
    random.Random(order_seed).shuffle(schedule)
    for index, item in enumerate(schedule):
        item["schedule_index"] = index
    return schedule


def effective_relevant_environment(
    overrides: Mapping[str, str],
) -> dict[str, str | None]:
    """Return effective child values for environment keys affecting execution."""

    environment = {**os.environ, **overrides}
    return {
        key: environment.get(key)
        for key in RELEVANT_ENVIRONMENT_KEYS
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--program", default="./dense_random")
    parser.add_argument("--engine", default="event", choices=(
        "scan-legacy", "scan-fast", "scan-omp", "event"
    ))
    parser.add_argument("--seeds", action="append", default=[])
    parser.add_argument(
        "--sweeps",
        action="append",
        default=[],
        metavar="SPEC",
        help="comma-separated counts or start:stop[:step] ranges",
    )
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--packing-fraction", type=float, default=0.5)
    parser.add_argument("--radius", type=float, default=0.5)
    parser.add_argument("--mc-step-scale", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--affinity")
    parser.add_argument("--taskset-program", default="taskset")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--order-seed", type=int, default=20260717)
    parser.add_argument("--bootstrap-seed", type=int, default=20260717)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument(
        "--max-runs",
        type=int,
        default=DEFAULT_MAX_RUNS,
        help=(
            "hard limit on the materialized seed-by-sweep schedule "
            f"(absolute ceiling: {HARD_MAX_RUNS})"
        ),
    )
    parser.add_argument(
        "--retained-stream-bytes",
        type=int,
        default=DEFAULT_RETAINED_STREAM_BYTES,
        help=(
            "maximum retained bytes for each spooled child stdout/stderr "
            f"(absolute ceiling: {HARD_MAX_RETAINED_STREAM_BYTES})"
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="atomically checkpoint progress after this many completed runs",
    )
    parser.add_argument("--compiler-command", default=os.environ.get("CXX", "c++"))
    parser.add_argument(
        "--json-out",
        default="results/lattice_memory.json",
        help="atomic JSON report path; stdout is intentionally unsupported",
    )
    parser.add_argument("--self-test", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> tuple[list[int], list[int], dict[str, str]]:
    if not 2 <= args.n <= MAX_PARTICLE_COUNT:
        raise benchmark.ConfigurationError(
            f"--n must be in [2, {MAX_PARTICLE_COUNT}]"
        )
    for value, name, positive in (
        (args.packing_fraction, "--packing-fraction", True),
        (args.radius, "--radius", True),
        (args.mc_step_scale, "--mc-step-scale", False),
        (args.timeout, "--timeout", True),
    ):
        if not math.isfinite(value) or (value <= 0.0 if positive else value < 0.0):
            qualifier = "positive" if positive else "nonnegative"
            raise benchmark.ConfigurationError(f"{name} must be finite and {qualifier}")
    if args.threads < 0:
        raise benchmark.ConfigurationError("--threads must be nonnegative")
    if args.bootstrap_samples < 1:
        raise benchmark.ConfigurationError("--bootstrap-samples must be positive")
    if args.checkpoint_every < 1:
        raise benchmark.ConfigurationError("--checkpoint-every must be positive")
    if not 1 <= args.max_runs <= HARD_MAX_RUNS:
        raise benchmark.ConfigurationError(
            f"--max-runs must be in [1, {HARD_MAX_RUNS}]"
        )
    if not (
        1
        <= args.retained_stream_bytes
        <= HARD_MAX_RETAINED_STREAM_BYTES
    ):
        raise benchmark.ConfigurationError(
            "--retained-stream-bytes must be in "
            f"[1, {HARD_MAX_RETAINED_STREAM_BYTES}]"
        )
    if not args.json_out or args.json_out == "-":
        raise benchmark.ConfigurationError(
            "--json-out must name a file for atomic report publication"
        )
    seeds = parse_nonnegative_groups(
        args.seeds or [DEFAULT_SEEDS],
        name="seed",
        maximum_value=MAX_UINT64,
        maximum_items=args.max_runs,
    )
    sweeps = parse_nonnegative_groups(
        args.sweeps or [",".join(str(value) for value in DEFAULT_SWEEPS)],
        name="sweep",
        maximum_value=MAX_SIZE_T,
        maximum_items=args.max_runs,
    )
    if len(seeds) > args.max_runs // len(sweeps):
        raise benchmark.ConfigurationError(
            f"requested {len(seeds) * len(sweeps)} runs exceeds "
            f"--max-runs={args.max_runs}"
        )
    bootstrap_work = (
        args.bootstrap_samples
        * len(seeds)
        * len(sweeps)
        * len(SUMMARY_METRICS)
    )
    if bootstrap_work > HARD_MAX_BOOTSTRAP_WORK:
        raise benchmark.ConfigurationError(
            "bootstrap work exceeds the hard limit "
            f"{HARD_MAX_BOOTSTRAP_WORK}: {bootstrap_work}"
        )
    executable = benchmark.resolve_executable(args.program)
    if executable is None or benchmark.sha256_file(executable) is None:
        raise benchmark.ConfigurationError(
            f"--program could not be resolved and hashed: {args.program!r}"
        )
    require_safe_report_path(
        args.json_out,
        protected_paths=(
            executable,
            Path(__file__).resolve(),
            Path(benchmark.__file__).resolve(),
            Path(sys.executable).resolve(),
        ),
    )
    return seeds, sweeps, benchmark.parse_environment(args.env)


def self_test_require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_self_test() -> None:
    self_test_require(
        parse_nonnegative_groups(
            ["0,1,2:6:2"], name="sweep", maximum_items=4
        ) == [0, 1, 2, 4],
        "bounded range parsing differs",
    )
    try:
        parse_nonnegative_groups(["1,1"], name="sweep")
    except benchmark.ConfigurationError:
        pass
    else:
        raise AssertionError("duplicate sweep counts were accepted")
    try:
        parse_nonnegative_groups(
            ["0:1000000000000000000000000"],
            name="sweep",
            maximum_value=MAX_SIZE_T,
            maximum_items=4,
        )
    except benchmark.ConfigurationError:
        pass
    else:
        raise AssertionError("an oversized range was materialized")
    try:
        build_schedule([1, 2, 3], [0, 1], 7, max_runs=5)
    except benchmark.ConfigurationError:
        pass
    else:
        raise AssertionError("a schedule exceeding max_runs was accepted")

    box = 4.0
    radius = 0.2
    square = initializer_geometry(16, box)
    square_points = square["points"]
    metrics = compute_metrics(square_points, box, radius)
    self_test_require(
        math.isclose(
            metrics["initializer_bragg"]["mean_power"], 1.0,
            rel_tol=0.0, abs_tol=1.0e-14,
        ),
        "perfect initializer Bragg power differs",
    )
    self_test_require(
        math.isclose(
            metrics["initializer_bragg"][
                "independent_uniform_baseline_adjusted_power"
            ],
            1.0,
            rel_tol=0.0, abs_tol=1.0e-14,
        ),
        "perfect independent-uniform-adjusted initializer Bragg power differs",
    )
    self_test_require(
        metrics["label_displacement"][
            "circular_mean_aligned_rms_over_diameter"
        ] == 0.0,
        "perfect initializer circular-mean-aligned RMS is nonzero",
    )
    self_test_require(
        math.isclose(
            metrics["initializer_bragg"]["local_background_mean_power"],
            0.0,
            rel_tol=0.0,
            abs_tol=1.0e-28,
        ),
        "perfect initializer local reciprocal background is nonzero",
    )
    self_test_require(
        math.isclose(
            metrics["initializer_bragg"][
                "peak_minus_local_background_mean"
            ],
            1.0,
            rel_tol=0.0,
            abs_tol=1.0e-14,
        ),
        "perfect initializer local-background peak contrast differs",
    )

    translated = [
        ((x + 0.37) % box, (y - 0.21) % box) for x, y in square_points
    ]
    translated_metrics = compute_metrics(translated, box, radius)
    self_test_require(
        math.isclose(
            translated_metrics["initializer_bragg"]["mean_power"], 1.0,
            rel_tol=0.0, abs_tol=1.0e-13,
        ),
        "Bragg power is not translation invariant",
    )
    self_test_require(
        translated_metrics["label_displacement"]["raw_rms_over_diameter"] > 0.5,
        "raw displacement did not retain the imposed translation",
    )
    self_test_require(
        math.isclose(
            translated_metrics["label_displacement"][
                "circular_mean_aligned_rms_over_diameter"
            ],
            0.0,
            rel_tol=0.0,
            abs_tol=2.0e-15,
        ),
        "circular-mean-aligned RMS did not remove a rigid translation",
    )

    triangular_points = [
        (
            box * (column + 0.5 * (row % 2) + 0.5) / 7.0 % box,
            box * (row + 0.5) / 8.0,
        )
        for row in range(8)
        for column in range(7)
    ]
    directional_probes = triangular_directional_probes(triangular_points, box)
    self_test_require(
        [mode["indices"] for mode in directional_probes["modes"]]
        == [[7, 4], [0, 8], [-7, 4]],
        "independently rounded directional-probe selection differs",
    )
    self_test_require(
        math.isclose(
            directional_probes["minimum_power"], 1.0,
            rel_tol=0.0,
            abs_tol=1.0e-13,
        ),
        "commensurate directional-probe power differs",
    )

    with tempfile.TemporaryDirectory(prefix="lattice-memory-self-test-") as temp:
        path = Path(temp) / "configuration.txt"
        lines = [
            "# dense_random C++20 configuration",
            "# engine event seed 17 N 16 box 4 radius 0.20000000000000001",
            "# columns: particle x y radius",
        ]
        lines.extend(
            f"{index} {x:.17g} {y:.17g} {radius:.17g}"
            for index, (x, y) in enumerate(square_points)
        )
        benchmark.atomic_replace_text(path, "\n".join(lines) + "\n")
        parsed = parse_configuration(
            path, expected_engine="event", expected_seed=17, expected_n=16
        )
        self_test_require(
            parsed["points"] == square_points,
            "coordinate parser changed exact points",
        )
        self_test_require(
            parsed["fingerprint"]
            == state_fingerprint(square_points, radius, box),
            "coordinate parser FNV fingerprint differs",
        )

        packing_fraction = math.pi * len(square_points) * radius * radius / (
            box * box
        )
        synthetic_result = {
            "state": {"checksum": parsed["fingerprint"]},
        }
        manifest_path = Path(temp) / "run-manifest.json"
        manifest = {
            "schema": "dense_random.run-manifest",
            "schema_version": 2,
            "status": "complete",
            "parameters": {
                "engine_request": "event",
                "initializer": "lattice-mc",
                "particle_count": 16,
                "seed": "17",
                "initial_packing_fraction": packing_fraction,
                "final_packing_fraction": packing_fraction,
                "final_radius": radius,
                "mc_sweeps": 2,
                "mc_step_scale": 1.0,
                "threads_requested": 1,
                "oracle_enabled": False,
            },
            "initialization": {
                "state": {
                    "n": 16,
                    "box": box,
                    "radius": radius,
                    "requested_packing_fraction": packing_fraction,
                    "actual_packing_fraction": packing_fraction,
                    "checksum": parsed["fingerprint"],
                },
                "statistics": {
                    "trials": 32,
                    "accepted": 8,
                    "acceptance_fraction": 0.25,
                    "rng_draws": 64,
                },
                "rng": {
                    "algorithm": "std::mt19937_64",
                    "seed": "17",
                    "draws_consumed": 64,
                    "continuation_probe_next_raw": "123456789",
                },
            },
            "results": [synthetic_result],
            "artifacts": {
                "manifest": str(manifest_path),
                "coordinates": [str(path)],
            },
        }
        manifest_text = json.dumps(manifest, sort_keys=True) + "\n"
        benchmark.atomic_replace_text(manifest_path, manifest_text)
        parsed_manifest, manifest_evidence = read_run_manifest(manifest_path)
        self_test_require(
            manifest_evidence["raw_sha256"]
            == hashlib.sha256(manifest_text.encode("utf-8")).hexdigest(),
            "manifest raw-byte SHA-256 differs",
        )
        initialization_evidence = validate_run_manifest(
            parsed_manifest,
            synthetic_result,
            parsed,
            args=argparse.Namespace(
                engine="event",
                n=16,
                packing_fraction=packing_fraction,
                radius=radius,
                mc_step_scale=1.0,
                threads=1,
            ),
            seed=17,
            mc_sweeps=2,
            manifest_path=manifest_path,
            coordinate_path=path,
        )
        self_test_require(
            initialization_evidence["statistics"]["trials"] == 32
            and initialization_evidence["rng"]["draws_consumed"] == 64,
            "validated initialization manifest evidence differs",
        )
        corrupted = lines.copy()
        corrupted[3] = corrupted[3].replace("0 ", "1 ", 1)
        benchmark.atomic_replace_text(path, "\n".join(corrupted) + "\n")
        try:
            parse_configuration(
                path, expected_engine="event", expected_seed=17, expected_n=16
            )
        except DiagnosticError:
            pass
        else:
            raise AssertionError("out-of-order coordinate IDs were accepted")

        stream_path = Path(temp) / "spooled-stream.bin"
        stream_bytes = b"0123456789"
        stream_path.write_bytes(stream_bytes)
        stream = inspect_spooled_stream(stream_path, 4)
        self_test_require(stream["byte_count"] == 10, "stream byte count differs")
        self_test_require(
            stream["sha256"] == hashlib.sha256(stream_bytes).hexdigest(),
            "stream SHA-256 differs",
        )
        self_test_require(
            stream["raw_sha256"] == hashlib.sha256(stream_bytes).hexdigest(),
            "stream raw SHA-256 differs",
        )
        self_test_require(stream["truncated"] is True, "stream truncation was missed")
        self_test_require(
            stream["decode_errors"] is False,
            "ASCII stream incorrectly reported a decode error",
        )
        self_test_require(
            stream["retained_text"] == "6789",
            "stream tail retention differs",
        )
        stream_path.write_bytes(b"\xff")
        invalid_utf8 = inspect_spooled_stream(stream_path, 4)
        self_test_require(
            invalid_utf8["decode_errors"] is True
            and invalid_utf8["retained_text"] == "\ufffd",
            "invalid UTF-8 stream evidence differs",
        )

    constant = bootstrap_summary(
        {1: 0.25, 2: 0.25, 3: 0.25}, samples=100, random_seed=9
    )
    self_test_require(
        constant["bootstrap_95_ci"]["mean"] == [0.25, 0.25],
        "constant bootstrap mean interval differs",
    )
    self_test_require(
        constant["bootstrap_95_ci"]["median"] == [0.25, 0.25],
        "constant bootstrap median interval differs",
    )
    self_test_require(
        build_schedule([1, 2], [0, 4], 11, max_runs=4)
        == build_schedule([1, 2], [0, 4], 11, max_runs=4),
        "schedule randomization is not deterministic",
    )
    try:
        require_safe_report_path(
            str(Path(__file__).resolve()),
            protected_paths=(Path(__file__).resolve(),),
        )
    except benchmark.ConfigurationError:
        pass
    else:
        raise AssertionError("report path was allowed to overwrite the harness")
    try:
        require_safe_report_path(
            str(Path(benchmark.__file__).resolve()),
            protected_paths=(Path(benchmark.__file__).resolve(),),
        )
    except benchmark.ConfigurationError:
        pass
    else:
        raise AssertionError("report path was allowed to overwrite benchmark.py")
    script_manifest = file_identity_manifest(Path(__file__))
    self_test_require(
        verify_file_identity(script_manifest)["unchanged"] is True,
        "unchanged script identity did not verify",
    )
    print("lattice_memory.py self-test: PASS")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    try:
        seeds, sweeps, child_environment = validate_args(args)
    except (benchmark.ConfigurationError, ValueError) as error:
        parser.error(str(error))

    script_preflight = file_identity_manifest(Path(__file__))
    benchmark_preflight = file_identity_manifest(Path(benchmark.__file__))
    working_directory = str(Path.cwd().resolve())
    effective_environment = effective_relevant_environment(child_environment)
    machine = benchmark.machine_manifest(args.program, args.compiler_command)
    if not machine["binary"].get("resolved_path") or not machine["binary"].get("sha256"):
        parser.error("benchmark executable could not be resolved and hashed")
    resolved_program = str(machine["binary"]["resolved_path"])

    schedule = build_schedule(
        seeds,
        sweeps,
        args.order_seed,
        max_runs=args.max_runs,
    )
    started_at = benchmark.utc_now()
    harness_argv = [
        sys.argv[0],
        *(list(argv) if argv is not None else sys.argv[1:]),
    ]
    harness_evidence = {
        "argv": harness_argv,
        "working_directory": working_directory,
        "script_preflight": script_preflight,
        "benchmark_module_preflight": benchmark_preflight,
        "effective_relevant_child_environment": effective_environment,
    }
    configuration = {
        "program": args.program,
        "resolved_program": resolved_program,
        "engine": args.engine,
        "seeds": seeds,
        "mc_sweeps": sweeps,
        "n": args.n,
        "packing_fraction": args.packing_fraction,
        "radius": args.radius,
        "mc_step_scale": args.mc_step_scale,
        "threads": args.threads,
        "timeout_seconds": args.timeout,
        "affinity": args.affinity,
        "taskset_program": args.taskset_program if args.affinity else None,
        "child_environment": child_environment,
        "order_seed": args.order_seed,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_samples": args.bootstrap_samples,
        "max_runs": args.max_runs,
        "retained_stream_bytes": args.retained_stream_bytes,
        "checkpoint_every": args.checkpoint_every,
        "json_out": str(benchmark.resolved_output_path(args.json_out)),
    }
    records: list[dict[str, Any]] = []

    def write_progress(status: str, error: str | None = None) -> None:
        progress = {
            "schema": "dense_random.lattice_memory",
            "schema_version": 1,
            "status": status,
            "report_kind": "campaign-progress",
            "started_at": started_at,
            "updated_at": benchmark.utc_now(),
            "harness": harness_evidence,
            "configuration": configuration,
            "machine": machine,
            "schedule": schedule,
            "scheduled_run_count": len(schedule),
            "completed_run_count": len(records),
            "run_status_counts": dict(
                collections.Counter(
                    str(record["status"]) for record in records
                )
            ),
            "error": error,
            "records": records,
        }
        benchmark.atomic_replace_text(
            Path(args.json_out),
            json.dumps(
                progress, indent=2, sort_keys=True, allow_nan=False
            ) + "\n",
        )

    write_progress("running")
    try:
        for index, item in enumerate(schedule, start=1):
            records.append(
                run_one(
                    schedule_index=item["schedule_index"],
                    seed=item["seed"],
                    mc_sweeps=item["mc_sweeps"],
                    args=args,
                    child_environment=child_environment,
                    resolved_program=resolved_program,
                )
            )
            if (
                index % args.checkpoint_every == 0
                or index == len(schedule)
            ):
                write_progress("running")
    except KeyboardInterrupt:
        write_progress("interrupted", "campaign interrupted by user")
        return 130
    except Exception as error:
        write_progress(
            "failed",
            f"{type(error).__name__}: {error}",
        )
        return 2
    integrity = benchmark.verify_executable_integrity(machine["binary"])
    script_integrity = verify_file_identity(script_preflight)
    benchmark_integrity = verify_file_identity(benchmark_preflight)
    binary_evidence_valid = integrity.get("unchanged") is True
    script_evidence_valid = script_integrity.get("unchanged") is True
    benchmark_evidence_valid = benchmark_integrity.get("unchanged") is True
    records_evidence_valid = all(
        record["status"] == "ok"
        and record["analysis_evidence_valid"] is True
        and record["streams_truncated"] is False
        and record["stream_decode_errors"] is False
        for record in records
    )
    analysis_evidence_valid = (
        binary_evidence_valid
        and script_evidence_valid
        and benchmark_evidence_valid
        and records_evidence_valid
    )
    report: dict[str, Any] = {
        "schema": "dense_random.lattice_memory",
        "schema_version": 1,
        "status": "complete",
        "report_kind": "final-analysis",
        "generated_at": benchmark.utc_now(),
        "generated_at_local": benchmark.local_now(),
        "started_at": started_at,
        "harness": {
            **harness_evidence,
            "script_integrity": script_integrity,
            "benchmark_module_integrity": benchmark_integrity,
        },
        "scientific_scope": {
            "initializer_geometry": "near-square-rectangular",
            "compression_steps_expected": 0,
            "statement": (
                "Initializer Bragg and circular-mean-aligned displacement "
                "metrics quantify memory of the actual rectangular seed. "
                "The triangular-direction probes are independently rounded, "
                "orientation-locked probes, not a reciprocal triad or shell."
            ),
            "limitation": (
                "Loss of these order parameters does not by itself establish "
                "equilibrium, ergodicity, or statistically independent samples."
            ),
            "statistical_interpretation": (
                "Bootstrap intervals are marginal descriptive seed-resampling "
                "intervals conditional on successful runs; they are not paired "
                "or unpaired intervals for differences between sweep counts."
            ),
            "fingerprint_evidence": (
                "The C++ JSON and manifest field named checksum is a 64-bit "
                "FNV state fingerprint, not a cryptographic checksum. The "
                "coordinate SHA-256 is the authoritative retained byte digest."
            ),
            "artifact_policy": (
                "Per-run coordinate and manifest files are ephemeral and are "
                "deleted after validation. The report retains their SHA-256 "
                "evidence and validated manifest content, so runs are "
                "rerunnable but the report alone is not raw-data-auditable."
            ),
        },
        "configuration": configuration,
        "metric_definitions": METRIC_DEFINITIONS,
        "machine": machine,
        "executable_integrity": integrity,
        "binary_evidence_valid": binary_evidence_valid,
        "script_evidence_valid": script_evidence_valid,
        "benchmark_module_evidence_valid": benchmark_evidence_valid,
        "records_evidence_valid": records_evidence_valid,
        "analysis_evidence_valid": analysis_evidence_valid,
        "schedule": schedule,
        "run_status_counts": dict(
            collections.Counter(str(record["status"]) for record in records)
        ),
        "summary_by_sweep": summarize_records(
            records,
            sweeps,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        ),
        "records": records,
    }
    json_text = json.dumps(
        report, indent=2, sort_keys=True, allow_nan=False
    ) + "\n"
    benchmark.atomic_replace_text(Path(args.json_out), json_text)
    return 0 if analysis_evidence_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
