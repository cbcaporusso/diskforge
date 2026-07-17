#!/usr/bin/env python3
"""Paired, checksum-gated performance comparison of two dense_random binaries."""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Mapping, Sequence

import benchmark


DEFAULT_TEMPLATE = (
    "{program} run --engine {engine} --n {n} --seed {seed} "
    "--threads {threads} --json --no-output --skip-oracle"
)


def stable_result(
    result: Mapping[str, Any],
    ignored_counters: Sequence[str] = ("sqrt_calls",),
) -> dict[str, Any]:
    """Return every non-timing result field used for exact parity gating."""

    normalized = copy.deepcopy(dict(result))
    normalized.pop("timing_seconds", None)
    normalized.pop("comparison", None)
    counters = normalized.get("counters")
    if isinstance(counters, dict):
        for counter in ignored_counters:
            counters.pop(counter, None)
    return normalized


def differing_paths(lhs: Any, rhs: Any, prefix: str = "") -> list[str]:
    differences: list[str] = []
    if type(lhs) is not type(rhs):
        return [prefix or "/"]
    if isinstance(lhs, dict):
        for key in sorted(lhs.keys() | rhs.keys()):
            path = f"{prefix}/{key}"
            if key not in lhs or key not in rhs:
                differences.append(path)
            else:
                differences.extend(differing_paths(lhs[key], rhs[key], path))
    elif isinstance(lhs, list):
        if len(lhs) != len(rhs):
            differences.append(f"{prefix}/length")
        for index, (left_item, right_item) in enumerate(zip(lhs, rhs)):
            differences.extend(
                differing_paths(left_item, right_item, f"{prefix}/{index}")
            )
    elif lhs != rhs:
        differences.append(prefix or "/")
    return differences


def build_schedule(
    engines: Sequence[str],
    seeds: Sequence[int],
    repeats: int,
    order_seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(order_seed)
    blocks = [
        {"engine": engine, "seed": seed, "repeat": repeat}
        for engine in engines
        for seed in seeds
        for repeat in range(repeats)
    ]
    rng.shuffle(blocks)
    for index, block in enumerate(blocks):
        order = ["baseline", "candidate"]
        if rng.getrandbits(1):
            order.reverse()
        block["block_index"] = index
        block["order"] = order
    return blocks


def run_implementation(
    *,
    implementation: str,
    program: str,
    block: Mapping[str, Any],
    position: int,
    args: argparse.Namespace,
    template_tokens: Sequence[str],
    child_environment: Mapping[str, str],
) -> dict[str, Any]:
    command = benchmark.expand_command(
        template_tokens,
        program=program,
        engine=str(block["engine"]),
        seed=int(block["seed"]),
        repeat=int(block["repeat"]),
        n=args.n,
        threads=args.threads,
        affinity=args.affinity,
        taskset_program=args.taskset_program,
    )
    record = benchmark.run_one(
        command=command,
        engine=str(block["engine"]),
        seed=int(block["seed"]),
        repeat=int(block["repeat"]),
        n=args.n,
        block_index=int(block["block_index"]),
        pair_candidate=str(block["engine"]),
        position_in_block=position,
        timeout_seconds=args.timeout,
        compression_key="timing_seconds.compression",
        total_key="timing_seconds.total",
        overlaps_key=None,
        valid_key=None,
        identity_check=True,
        child_environment=child_environment,
    )
    record["implementation"] = implementation
    record["program"] = program
    return record


def compare_pair(
    block: Mapping[str, Any],
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    ignored_counters: Sequence[str],
) -> dict[str, Any]:
    pair: dict[str, Any] = {
        "block_index": block["block_index"],
        "engine": block["engine"],
        "seed": block["seed"],
        "repeat": block["repeat"],
        "order": block["order"],
        "baseline_status": baseline["status"],
        "candidate_status": candidate["status"],
        "status": "child_failure",
        "equivalent": None,
        "differing_paths": [],
        "ratios": {},
    }
    if baseline["status"] != "ok" or candidate["status"] != "ok":
        if (
            baseline["status"] == candidate["status"]
            and baseline.get("error") == candidate.get("error")
        ):
            pair["status"] = "matched_failure"
        return pair

    baseline_result = stable_result(baseline["result"], ignored_counters)
    candidate_result = stable_result(candidate["result"], ignored_counters)
    differences = differing_paths(baseline_result, candidate_result)
    pair["differing_paths"] = differences[:50]
    pair["equivalent"] = not differences
    if differences:
        pair["status"] = "numerical_mismatch"
        return pair

    pair["status"] = "ok"
    pair["ratios"] = {
        metric: baseline["metrics"][metric] / candidate["metrics"][metric]
        for metric in (
            "compression_seconds",
            "total_seconds",
            "process_wall_seconds",
        )
    }
    return pair


def summarize_engine(
    engine: str,
    pairs: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    parity_threshold: float,
) -> dict[str, Any]:
    engine_pairs = [pair for pair in pairs if pair["engine"] == engine]
    successful = [pair for pair in engine_pairs if pair["status"] == "ok"]
    summary: dict[str, Any] = {
        "scheduled_pairs": len(engine_pairs),
        "equivalent_pairs": len(successful),
        "matched_failures": sum(
            pair["status"] == "matched_failure" for pair in engine_pairs
        ),
        "status_counts": dict(
            collections.Counter(str(pair["status"]) for pair in engine_pairs)
        ),
        "metrics": {},
    }
    for metric_index, metric in enumerate(
        ("compression_seconds", "total_seconds", "process_wall_seconds")
    ):
        repeat_ratios: dict[int, list[float]] = collections.defaultdict(list)
        for pair in successful:
            repeat_ratios[int(pair["seed"])].append(
                float(pair["ratios"][metric])
            )
        ratios_by_seed = {
            seed: statistics.median(values)
            for seed, values in repeat_ratios.items()
        }
        metric_summary = benchmark.summarize_ratios(
            ratios_by_seed,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + metric_index,
        )
        geometric_ci = metric_summary["bootstrap_95_ci"]["geometric_mean"]
        metric_summary["ratios_by_seed"] = {
            str(seed): ratio for seed, ratio in sorted(ratios_by_seed.items())
        }
        metric_summary["parity_threshold"] = parity_threshold
        metric_summary["no_regression"] = bool(
            geometric_ci is not None and geometric_ci[0] >= parity_threshold
        )
        summary["metrics"][metric] = metric_summary
    summary["parity_pass"] = bool(
        summary["equivalent_pairs"] == summary["scheduled_pairs"]
        and all(
            metric["no_regression"]
            for metric in summary["metrics"].values()
        )
    )
    return summary


def markdown_report(report: Mapping[str, Any]) -> str:
    config = report["config"]
    lines = [
        "# Refactor binary performance parity",
        "",
        f"- Baseline: `{config['baseline']}`",
        f"- Candidate: `{config['candidate']}`",
        f"- Baseline SHA-256: `{report['baseline_machine']['binary']['sha256']}`",
        f"- Candidate SHA-256: `{report['candidate_machine']['binary']['sha256']}`",
        f"- N: {config['n']}",
        f"- Seeds: `{config['seeds']}`",
        f"- Repeats: {config['repeats']}",
        f"- Affinity: `{config['affinity'] or 'unchanged'}`",
        f"- Engineering no-regression threshold: {config['parity_threshold']:.3f}",
        f"- Overall parity: `{'PASS' if report['parity_pass'] else 'FAIL'}`",
        "",
        "Ratios are baseline seconds divided by candidate seconds; values above "
        "one favor the refactored candidate. Each seed contributes the median "
        "of its paired repeats, and confidence intervals resample seed clusters.",
        "",
        "| Engine | Metric | Exact pairs | Geometric mean (95% CI) | Median | Gate |",
        "|---|---|---:|---:|---:|---|",
    ]
    for engine in config["engines"]:
        engine_summary = report["engine_summaries"][engine]
        for metric in (
            "compression_seconds",
            "total_seconds",
            "process_wall_seconds",
        ):
            summary = engine_summary["metrics"][metric]
            ci = summary["bootstrap_95_ci"]["geometric_mean"]
            ci_text = (
                "unavailable"
                if ci is None
                else f"{summary['geometric_mean']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
            )
            lines.append(
                f"| `{engine}` | `{metric}` | "
                f"{engine_summary['equivalent_pairs']}/"
                f"{engine_summary['scheduled_pairs']} | {ci_text} | "
                f"{benchmark.format_number(summary['median'], 5)} | "
                f"{'PASS' if summary['no_regression'] else 'FAIL'} |"
            )
    ignored_counters = ", ".join(
        f"`counters.{counter}`" for counter in config["ignored_counters"])
    lines.extend(
        [
            "",
            "Exact comparison removes timing fields and these explicitly ignored "
            f"work counters: {ignored_counters}. All remaining state, oracle, and "
            "counter fields must match.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline")
    parser.add_argument("--candidate")
    parser.add_argument("--engine", action="append")
    parser.add_argument("--seeds", action="append")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--affinity")
    parser.add_argument("--taskset-program", default="taskset")
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--order-seed", type=int, default=20260716)
    parser.add_argument("--bootstrap-seed", type=int, default=20260716)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--parity-threshold", type=float, default=0.95)
    parser.add_argument(
        "--ignore-counter",
        action="append",
        dest="ignored_counters",
        default=["sqrt_calls"],
        metavar="NAME",
        help=(
            "counter omitted from exact comparison; repeatable "
            "(default: sqrt_calls)"
        ),
    )
    parser.add_argument("--command-template", default=DEFAULT_TEMPLATE)
    parser.add_argument("--compiler-command", default="g++")
    parser.add_argument("--json-out")
    parser.add_argument("--markdown-out")
    parser.add_argument("--self-test", action="store_true")
    return parser


def run_self_test() -> None:
    first = {
        "engine": "event",
        "state": {"checksum": "0x1"},
        "timing_seconds": {"compression": 1.0},
        "counters": {"steps": 4, "sqrt_calls": 0},
    }
    second = copy.deepcopy(first)
    second["timing_seconds"]["compression"] = 2.0
    second["counters"]["sqrt_calls"] = 99
    assert stable_result(first) == stable_result(second)
    second["counters"]["distance_checks"] = 7
    assert stable_result(first) != stable_result(second)
    assert stable_result(first, ("sqrt_calls", "distance_checks")) == stable_result(
        second, ("sqrt_calls", "distance_checks"))
    second["counters"].pop("distance_checks")
    second["state"]["checksum"] = "0x2"
    assert differing_paths(stable_result(first), stable_result(second)) == [
        "/state/checksum"
    ]
    schedule = build_schedule(["event"], [1, 2], 2, 7)
    assert len(schedule) == 4
    assert all(set(block["order"]) == {"baseline", "candidate"} for block in schedule)
    constant = benchmark.summarize_ratios(
        {1: 1.0, 2: 1.0}, bootstrap_samples=50, bootstrap_seed=3
    )
    assert constant["bootstrap_95_ci"]["geometric_mean"] == [1.0, 1.0]
    print("compare_binaries.py self-test: PASS")


def validate_args(args: argparse.Namespace) -> None:
    if not args.baseline or not args.candidate:
        raise benchmark.ConfigurationError(
            "--baseline and --candidate are required")
    if args.repeats < 1 or args.n < 1 or args.threads < 0:
        raise benchmark.ConfigurationError(
            "repeats and n must be positive; threads must be nonnegative")
    if args.timeout <= 0.0 or args.bootstrap_samples < 1:
        raise benchmark.ConfigurationError(
            "timeout and bootstrap samples must be positive")
    if not 0.0 < args.parity_threshold <= 1.0:
        raise benchmark.ConfigurationError(
            "--parity-threshold must be in (0, 1]")
    if any(
        not counter or "/" in counter or "." in counter
        for counter in args.ignored_counters
    ):
        raise benchmark.ConfigurationError(
            "ignored counter names must be nonempty JSON object keys")
    args.ignored_counters = list(dict.fromkeys(args.ignored_counters))
    benchmark.validate_distinct_output_paths(args.json_out, args.markdown_out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    try:
        validate_args(args)
        engines = args.engine or [
            "scan-legacy", "scan-fast", "scan-omp", "event"
        ]
        seeds = benchmark.parse_seed_groups(args.seeds or ["1:13"])
        template_tokens = benchmark.parse_template(args.command_template)
        child_environment = benchmark.parse_environment(args.env)
    except (benchmark.ConfigurationError, ValueError) as error:
        parser.error(str(error))

    baseline_machine = benchmark.machine_manifest(
        args.baseline, args.compiler_command)
    candidate_machine = benchmark.machine_manifest(
        args.candidate, args.compiler_command)
    for label, machine in (
        ("baseline", baseline_machine),
        ("candidate", candidate_machine),
    ):
        if not machine["binary"]["resolved_path"] or not machine["binary"]["sha256"]:
            parser.error(f"{label} executable could not be resolved and hashed")

    schedule = build_schedule(engines, seeds, args.repeats, args.order_seed)
    runs: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for block in schedule:
        pair_runs: dict[str, dict[str, Any]] = {}
        for position, implementation in enumerate(block["order"]):
            program = (
                args.baseline
                if implementation == "baseline"
                else args.candidate
            )
            record = run_implementation(
                implementation=implementation,
                program=program,
                block=block,
                position=position,
                args=args,
                template_tokens=template_tokens,
                child_environment=child_environment,
            )
            pair_runs[implementation] = record
            runs.append(record)
        pairs.append(
            compare_pair(
                block,
                pair_runs["baseline"],
                pair_runs["candidate"],
                args.ignored_counters,
            ))

    baseline_integrity = benchmark.verify_executable_integrity(
        baseline_machine["binary"])
    candidate_integrity = benchmark.verify_executable_integrity(
        candidate_machine["binary"])
    engine_summaries = {
        engine: summarize_engine(
            engine,
            pairs,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed + index * 101,
            parity_threshold=args.parity_threshold,
        )
        for index, engine in enumerate(engines)
    }
    integrity_pass = (
        baseline_integrity.get("unchanged") is True
        and candidate_integrity.get("unchanged") is True
    )
    parity_pass = integrity_pass and all(
        summary["parity_pass"] for summary in engine_summaries.values()
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": benchmark.utc_now(),
        "config": {
            "baseline": args.baseline,
            "candidate": args.candidate,
            "engines": engines,
            "seeds": seeds,
            "repeats": args.repeats,
            "n": args.n,
            "threads": args.threads,
            "timeout_seconds": args.timeout,
            "affinity": args.affinity,
            "child_environment": child_environment,
            "order_seed": args.order_seed,
            "bootstrap_seed": args.bootstrap_seed,
            "bootstrap_samples": args.bootstrap_samples,
            "parity_threshold": args.parity_threshold,
            "ignored_counters": args.ignored_counters,
            "command_template": args.command_template,
        },
        "baseline_machine": baseline_machine,
        "candidate_machine": candidate_machine,
        "baseline_integrity": baseline_integrity,
        "candidate_integrity": candidate_integrity,
        "run_status_counts": dict(
            collections.Counter(str(run["status"]) for run in runs)),
        "pair_status_counts": dict(
            collections.Counter(str(pair["status"]) for pair in pairs)),
        "engine_summaries": engine_summaries,
        "integrity_pass": integrity_pass,
        "parity_pass": parity_pass,
        "schedule": schedule,
        "pairs": pairs,
        "runs": runs,
    }
    json_text = json.dumps(
        report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    markdown_text = markdown_report(report)
    if args.json_out:
        benchmark.atomic_replace_text(Path(args.json_out), json_text)
    else:
        print(json_text, end="")
    if args.markdown_out:
        benchmark.atomic_replace_text(
            Path(args.markdown_out), markdown_text)
    else:
        print(markdown_text, end="")
    return 0 if parity_pass else 1


if __name__ == "__main__":
    sys.exit(main())
