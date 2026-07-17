#!/usr/bin/env python3
"""Public CLI and output-contract regression tests."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = Path(os.environ.get("DENSE_RANDOM_BIN", ROOT / "dense_random"))

MICRO_OPTIONS = [
    "--n",
    "16",
    "--seed",
    "42",
    "--pf-in",
    "0.35",
    "--pf-end",
    "0.45",
    "--compression-a",
    "250",
    "--epsilon-floor",
    "0.001",
    "--mc-sweeps",
    "2",
    "--threads",
    "2",
]

TOP_LEVEL_KEYS = {
    "engine",
    "initializer",
    "n",
    "seed",
    "threads",
    "timing_seconds",
    "state",
    "valid",
    "oracle",
    "counters",
}
TIMING_KEYS = {
    "initialization",
    "compression",
    "engine_setup",
    "discovery",
    "relaxation",
    "scheduler",
    "production",
    "validation",
    "total",
}
STATE_KEYS = {"box", "radius", "packing_fraction", "checksum"}
ORACLE_KEYS = {"pairs", "overlaps", "minimum_distance"}
COUNTER_KEYS = {
    "steps",
    "overlap_particle_scans",
    "representatives",
    "neighbor_lists",
    "neighbor_visits",
    "move_trials",
    "accepted_moves",
    "distance_checks",
    "discovery_distance_checks",
    "relaxation_distance_checks",
    "scheduler_distance_checks",
    "candidate_point_queries",
    "event_candidate_pairs",
    "event_events_scheduled",
    "event_initial_events",
    "event_local_events",
    "event_rebuild_events",
    "event_valid_events",
    "event_stale_events",
    "event_generation_bumps",
    "event_dirty_particles",
    "event_local_refreshes",
    "event_rebuilds",
    "event_rebuild_dropped_events",
    "event_peak_queued",
    "event_queued_end",
    "sqrt_calls",
    "temporary_vectors",
    "cell_removals",
    "cell_additions",
    "radius_writes",
    "anchor_writes",
    "rng_draws",
}


def invoke(
    *arguments: str,
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    child_environment = os.environ.copy()
    if env:
        child_environment.update(env)
    return subprocess.run(
        [str(PROGRAM), *arguments],
        cwd=ROOT,
        env=child_environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def parse_json_lines(stdout: str) -> list[dict[str, object]]:
    lines = [line for line in stdout.splitlines() if line]
    return [json.loads(line) for line in lines]


def assert_timing_invariants(
    testcase: unittest.TestCase, result: dict[str, object]
) -> None:
    timing = result["timing_seconds"]
    testcase.assertIsInstance(timing, dict)
    assert isinstance(timing, dict)
    testcase.assertEqual(set(timing), TIMING_KEYS)
    for value in timing.values():
        testcase.assertIsInstance(value, (int, float))
        testcase.assertTrue(math.isfinite(value))
        testcase.assertGreaterEqual(value, 0.0)
    testcase.assertAlmostEqual(
        timing["production"],
        timing["initialization"] + timing["compression"],
        places=14,
    )
    testcase.assertAlmostEqual(
        timing["total"], timing["production"] + timing["validation"], places=14
    )


class CliContractTests(unittest.TestCase):
    maxDiff = None

    def test_micro_event_json_contract(self) -> None:
        completed = invoke("run", "--engine", "event", *MICRO_OPTIONS, "--json")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stderr, "")
        results = parse_json_lines(completed.stdout)
        self.assertEqual(len(results), 1)
        result = results[0]

        self.assertEqual(set(result), TOP_LEVEL_KEYS)
        self.assertEqual(result["engine"], "event")
        self.assertEqual(result["initializer"], "lattice-mc")
        self.assertEqual(result["n"], 16)
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["threads"], 1)
        assert_timing_invariants(self, result)

        state = result["state"]
        self.assertIsInstance(state, dict)
        assert isinstance(state, dict)
        self.assertEqual(set(state), STATE_KEYS)
        self.assertEqual(state["box"], 5.2844363968080144)
        self.assertEqual(state["radius"], 0.5)
        self.assertAlmostEqual(state["packing_fraction"], 0.45, places=15)
        self.assertEqual(state["checksum"], "0xa4c35ffcf0461dd5")

        self.assertTrue(result["valid"])
        oracle = result["oracle"]
        self.assertIsInstance(oracle, dict)
        assert isinstance(oracle, dict)
        self.assertEqual(set(oracle), ORACLE_KEYS)
        self.assertEqual(oracle["pairs"], 120)
        self.assertEqual(oracle["overlaps"], 0)
        self.assertEqual(oracle["minimum_distance"], 1.000891571003649)

        counters = result["counters"]
        self.assertIsInstance(counters, dict)
        assert isinstance(counters, dict)
        self.assertEqual(set(counters), COUNTER_KEYS)
        expected = {
            "steps": 41,
            "representatives": 14,
            "neighbor_visits": 82,
            "move_trials": 1007,
            "accepted_moves": 82,
            "distance_checks": 3187,
            "relaxation_distance_checks": 2977,
            "scheduler_distance_checks": 210,
            "rng_draws": 2014,
        }
        for key, value in expected.items():
            self.assertEqual(counters[key], value, key)
        self.assertEqual(
            counters["distance_checks"],
            counters["discovery_distance_checks"]
            + counters["relaxation_distance_checks"]
            + counters["scheduler_distance_checks"],
        )

    def test_skip_oracle_preserves_state_and_counters(self) -> None:
        normal = invoke("run", "--engine", "event", *MICRO_OPTIONS, "--json")
        skipped = invoke(
            "run",
            "--engine",
            "event",
            *MICRO_OPTIONS,
            "--json",
            "--skip-oracle",
        )
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(skipped.returncode, 0, skipped.stderr)
        normal_result = parse_json_lines(normal.stdout)[0]
        skipped_result = parse_json_lines(skipped.stdout)[0]

        self.assertEqual(skipped_result["valid"], None)
        self.assertEqual(skipped_result["oracle"], None)
        self.assertEqual(skipped_result["state"], normal_result["state"])
        self.assertEqual(skipped_result["counters"], normal_result["counters"])
        timing = skipped_result["timing_seconds"]
        assert isinstance(timing, dict)
        self.assertEqual(timing["validation"], 0)
        self.assertEqual(timing["total"], timing["production"])

    def test_parallel_oracle_preserves_exact_results(self) -> None:
        serial = invoke(
            "run",
            "--engine",
            "event",
            *MICRO_OPTIONS,
            "--oracle-threads",
            "1",
            "--json",
            "--no-output",
        )
        parallel = invoke(
            "run",
            "--engine",
            "event",
            *MICRO_OPTIONS,
            "--oracle-threads",
            "3",
            "--json",
            "--no-output",
        )
        self.assertEqual(serial.returncode, 0, serial.stderr)
        self.assertEqual(parallel.returncode, 0, parallel.stderr)
        serial_result = parse_json_lines(serial.stdout)[0]
        parallel_result = parse_json_lines(parallel.stdout)[0]
        self.assertEqual(parallel_result["state"], serial_result["state"])
        self.assertEqual(parallel_result["oracle"], serial_result["oracle"])
        self.assertEqual(
            parallel_result["counters"], serial_result["counters"])
        self.assertGreater(
            parallel_result["timing_seconds"]["validation"], 0)  # type: ignore[index]

    def test_all_engines_json_order_and_equivalence(self) -> None:
        completed = invoke("run", "--engine", "all", *MICRO_OPTIONS, "--json")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        results = parse_json_lines(completed.stdout)
        self.assertEqual(
            [result["engine"] for result in results],
            ["scan-legacy", "scan-fast", "scan-omp", "event"],
        )
        self.assertNotIn("comparison", results[0])
        checksum = results[0]["state"]["checksum"]  # type: ignore[index]
        for result in results:
            self.assertEqual(result["state"]["checksum"], checksum)  # type: ignore[index]
            self.assertTrue(result["valid"])
            self.assertEqual(result["oracle"]["overlaps"], 0)  # type: ignore[index]
        for result in results[1:]:
            comparison = result["comparison"]
            self.assertEqual(comparison["baseline"], "scan-legacy")  # type: ignore[index]
            self.assertTrue(comparison["bitwise_equal"])  # type: ignore[index]
            self.assertEqual(comparison["max_coordinate_difference"], 0)  # type: ignore[index]

        common_counter_keys = {
            "representatives",
            "neighbor_lists",
            "neighbor_visits",
            "move_trials",
            "accepted_moves",
            "relaxation_distance_checks",
            "rng_draws",
        }
        baseline_counters = results[0]["counters"]
        for result in results[1:]:
            for key in common_counter_keys:
                self.assertEqual(result["counters"][key], baseline_counters[key])  # type: ignore[index]

    def test_text_record_order(self) -> None:
        completed = invoke("run", "--engine", "all", *MICRO_OPTIONS)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        lines = completed.stdout.splitlines()
        prefixes = [line.split(maxsplit=1)[0] for line in lines]
        self.assertEqual(
            prefixes,
            [
                "INIT",
                "RESULT",
                "COUNTERS",
                "RESULT",
                "COUNTERS",
                "RESULT",
                "COUNTERS",
                "RESULT",
                "COUNTERS",
                "COMPARISON",
                "COMPARISON",
                "COMPARISON",
            ],
        )
        self.assertTrue(all("bitwise_equal=yes" in line for line in lines[-3:]))

    def test_equal_packing_fraction_has_exact_zero_step_endpoint(self) -> None:
        completed = invoke(
            "run",
            "--engine",
            "all",
            "--n",
            "1",
            "--pf-in",
            "0.01",
            "--pf-end",
            "0.01",
            "--radius-end",
            "3.7",
            "--mc-sweeps",
            "0",
            "--json",
            "--no-output",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        results = parse_json_lines(completed.stdout)
        self.assertEqual(len(results), 4)
        for result in results:
            self.assertEqual(result["state"]["radius"], 3.7)  # type: ignore[index]
            self.assertEqual(result["counters"]["steps"], 0)  # type: ignore[index]

    def test_openmp_runtime_profiles_are_reproducible(self) -> None:
        common = [
            *MICRO_OPTIONS,
            "--n",
            "37",
            "--seed",
            "424242",
            "--json",
            "--no-output",
        ]
        serial = invoke("run", "--engine", "scan-fast", *common)
        self.assertEqual(serial.returncode, 0, serial.stderr)
        serial_result = parse_json_lines(serial.stdout)[0]

        profiles = [
            (
                0,
                {"OMP_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE"},
                1,
            ),
            (
                0,
                {"OMP_NUM_THREADS": "3", "OMP_DYNAMIC": "TRUE"},
                3,
            ),
            (
                2,
                {
                    "OMP_NUM_THREADS": "7",
                    "OMP_DYNAMIC": "FALSE",
                    "OMP_PROC_BIND": "close",
                },
                2,
            ),
            (
                4,
                {
                    "OMP_NUM_THREADS": "7",
                    "OMP_DYNAMIC": "FALSE",
                    "OMP_PROC_BIND": "spread",
                    "OMP_PLACES": "threads",
                    "OMP_SCHEDULE": "dynamic",
                },
                4,
            ),
        ]
        for requested_threads, environment, expected_threads in profiles:
            with self.subTest(
                requested_threads=requested_threads, environment=environment
            ):
                completed = invoke(
                    "run",
                    "--engine",
                    "scan-omp",
                    *common,
                    "--threads",
                    str(requested_threads),
                    env=environment,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                result = parse_json_lines(completed.stdout)[0]
                self.assertEqual(result["threads"], expected_threads)
                self.assertEqual(result["state"], serial_result["state"])
                self.assertEqual(result["oracle"], serial_result["oracle"])
                self.assertEqual(result["counters"], serial_result["counters"])

    def test_configuration_output_bytes_and_shape(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dense-random-cli-") as directory:
            output = Path(directory) / "configuration.txt"
            output.write_bytes(b"pre-existing sentinel\n")
            completed = invoke(
                "run",
                "--engine",
                "event",
                *MICRO_OPTIONS,
                "--json",
                "--output",
                str(output),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            content = output.read_bytes()
            self.assertEqual(
                hashlib.sha256(content).hexdigest(),
                "18a5c53e116dbff19a1c4c48a47aa9e895e980d685a0ae5b92a8e2804ae363f9",
            )
            lines = content.decode("utf-8").splitlines()
            self.assertEqual(
                lines[:3],
                [
                    "# dense_random C++20 configuration",
                    "# engine event seed 42 N 16 box 5.2844363968080144 radius 0.5",
                    "# columns: particle x y radius",
                ],
            )
            self.assertEqual(len(lines), 19)
            for expected_id, line in enumerate(lines[3:]):
                fields = line.split()
                self.assertEqual(len(fields), 4)
                self.assertEqual(int(fields[0]), expected_id)
                self.assertGreaterEqual(float(fields[1]), 0.0)
                self.assertLess(float(fields[1]), 5.2844363968080144)
                self.assertGreaterEqual(float(fields[2]), 0.0)
                self.assertLess(float(fields[2]), 5.2844363968080144)
                self.assertEqual(float(fields[3]), 0.5)

    def test_manifest_sidecar_contract_and_atomic_replacement(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dense-random-cli-") as directory:
            manifest_path = Path(directory) / 'run "quoted".json'
            coordinate_path = Path(directory) / "coordinates.txt"
            manifest_path.write_text("pre-existing manifest sentinel\n")
            coordinate_path.write_text("pre-existing coordinate sentinel\n")
            maximum_seed = str(2**64 - 1)
            completed = invoke(
                "run",
                "--engine",
                "event",
                *MICRO_OPTIONS,
                "--seed",
                maximum_seed,
                "--json",
                "--output",
                str(coordinate_path),
                "--manifest",
                str(manifest_path),
                env={"OMP_WAIT_POLICY": "PASSIVE"},
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = parse_json_lines(completed.stdout)[0]
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["schema"], "dense_random.run-manifest")
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(
                manifest["invocation"]["selected_environment"][
                    "OMP_WAIT_POLICY"
                ],
                "PASSIVE",
            )
            self.assertEqual(
                manifest["runtime"]["floating_point"]["rounding_mode"],
                "to-nearest",
            )
            self.assertTrue(
                manifest["runtime"]["floating_point"]["double_is_iec559"]
            )
            self.assertEqual(
                manifest["parameters"]["seed"], maximum_seed)
            self.assertEqual(
                manifest["parameters"]["engine_request"], "event")
            self.assertEqual(
                manifest["parameters"]["particle_count"], 16)
            self.assertEqual(
                manifest["parameters"]["oracle_threads_requested"], 0)
            self.assertEqual(len(manifest["results"]), 1)
            self.assertEqual(manifest["results"][0], result)
            self.assertEqual(
                manifest["initialization"]["state"]["n"], 16)
            self.assertIn(
                "actual_packing_fraction",
                manifest["initialization"]["state"],
            )
            self.assertEqual(
                manifest["initialization"]["state"][
                    "requested_packing_fraction"
                ],
                0.35,
            )
            self.assertEqual(
                manifest["initialization"]["rng"]["algorithm"],
                "std::mt19937_64",
            )
            self.assertEqual(
                manifest["initialization"]["rng"]["draws_consumed"],
                manifest["initialization"]["statistics"]["rng_draws"],
            )
            self.assertGreaterEqual(
                manifest["initialization"]["oracle"]["threads_used"], 1
            )
            self.assertRegex(
                manifest["initialization"]["rng"][
                    "continuation_probe_next_raw"
                ],
                r"^0x[0-9a-f]+$",
            )
            self.assertFalse(
                manifest["initialization"]["rng"][
                    "serialized_state_included"
                ]
            )
            self.assertEqual(
                manifest["artifacts"]["manifest"], str(manifest_path))
            self.assertEqual(
                manifest["artifacts"]["coordinates"],
                [str(coordinate_path)],
            )
            self.assertEqual(manifest["build"]["profile"], "release")
            self.assertIn(
                "-ffp-contract=off",
                manifest["build"]["nominal_profile_flags"],
            )
            self.assertIn(
                "-flto-partition=one",
                manifest["build"]["nominal_profile_flags"],
            )
            self.assertFalse(
                manifest["build"]["custom_build_overrides_recorded"])
            self.assertTrue(coordinate_path.read_text().startswith(
                "# dense_random C++20 configuration\n"))
            self.assertFalse(any(
                ".tmp." in path.name for path in Path(directory).iterdir()))

    def test_manifest_resolves_path_invocation_to_running_executable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dense-random-cli-") as directory:
            root = Path(directory)
            launcher = root / "from-path"
            launcher.symlink_to(PROGRAM.resolve())
            manifest_path = root / "path-run.json"
            environment = os.environ.copy()
            environment["PATH"] = (
                str(root) + os.pathsep + environment.get("PATH", "")
            )
            completed = subprocess.run(
                [
                    launcher.name,
                    "run",
                    "--engine",
                    "event",
                    *MICRO_OPTIONS,
                    "--json",
                    "--manifest",
                    str(manifest_path),
                ],
                cwd=root,
                env=environment,
                check=False,
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            executable = Path(
                json.loads(manifest_path.read_text())["invocation"][
                    "executable"
                ]
            )
            self.assertTrue(executable.samefile(PROGRAM))

    def test_manifest_failure_discards_coordinate_stage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dense-random-cli-") as directory:
            coordinate_path = Path(directory) / "coordinates.txt"
            coordinate_path.write_bytes(b"coordinate sentinel\n")
            manifest_path = Path(directory) / "manifest-directory"
            manifest_path.mkdir()
            completed = invoke(
                "run",
                "--engine",
                "event",
                *MICRO_OPTIONS,
                "--json",
                "--output",
                str(coordinate_path),
                "--manifest",
                str(manifest_path),
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(completed.stdout, "")
            self.assertIn(
                "ERROR: manifest path exists and is not a regular file:",
                completed.stderr,
            )
            self.assertEqual(
                coordinate_path.read_bytes(), b"coordinate sentinel\n")
            self.assertTrue(manifest_path.is_dir())
            self.assertFalse(any(
                ".tmp." in path.name for path in Path(directory).iterdir()))

    def test_manifest_and_coordinates_must_not_alias(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dense-random-cli-") as directory:
            target = Path(directory) / "shared-target"
            target.write_bytes(b"shared sentinel\n")
            completed = invoke(
                "run",
                "--engine",
                "event",
                *MICRO_OPTIONS,
                "--json",
                "--output",
                str(target),
                "--manifest",
                str(target),
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(completed.stdout, "")
            self.assertIn(
                "ERROR: artifact paths alias each other:",
                completed.stderr,
            )
            self.assertEqual(target.read_bytes(), b"shared sentinel\n")
            self.assertEqual(list(Path(directory).iterdir()), [target])

    def test_manifest_and_coordinates_reject_hard_link_aliases(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dense-random-cli-") as directory:
            coordinate_path = Path(directory) / "coordinates"
            manifest_path = Path(directory) / "manifest-hard-link"
            coordinate_path.write_bytes(b"shared sentinel\n")
            manifest_path.hardlink_to(coordinate_path)
            completed = invoke(
                "run",
                "--engine",
                "event",
                *MICRO_OPTIONS,
                "--json",
                "--output",
                str(coordinate_path),
                "--manifest",
                str(manifest_path),
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(completed.stdout, "")
            self.assertIn(
                "ERROR: artifact paths alias each other:",
                completed.stderr,
            )
            self.assertEqual(
                coordinate_path.read_bytes(), b"shared sentinel\n")
            self.assertEqual(
                manifest_path.read_bytes(), b"shared sentinel\n")

    def test_output_failure_emits_no_success_record(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dense-random-cli-") as directory:
            target = Path(directory) / "existing-directory"
            target.mkdir()
            completed = invoke(
                "run",
                "--engine",
                "event",
                *MICRO_OPTIONS,
                "--json",
                "--output",
                str(target),
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(completed.stdout, "")
            self.assertIn(
                "ERROR: output path exists and is not a regular file:",
                completed.stderr,
            )
            self.assertTrue(target.is_dir())
            self.assertEqual(list(Path(directory).iterdir()), [target])

    def test_all_engine_output_staging_is_transactional(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dense-random-cli-") as directory:
            base = Path(directory) / "configuration"
            blocked = Path(f"{base}.scan-omp")
            blocked.mkdir()
            completed = invoke(
                "run",
                "--engine",
                "all",
                *MICRO_OPTIONS,
                "--json",
                "--output",
                str(base),
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(completed.stdout, "")
            self.assertIn(
                "ERROR: output path exists and is not a regular file:",
                completed.stderr,
            )
            self.assertEqual(list(Path(directory).iterdir()), [blocked])

    def test_aliases_and_implicit_run(self) -> None:
        canonical = invoke("run", "--engine", "event", *MICRO_OPTIONS, "--json")
        alias = invoke("run", "--engine", "event-fast", *MICRO_OPTIONS, "--json")
        implicit = invoke("--engine", "event", *MICRO_OPTIONS, "--json")
        for completed in (canonical, alias, implicit):
            self.assertEqual(completed.returncode, 0, completed.stderr)
        canonical_result = parse_json_lines(canonical.stdout)[0]
        for completed in (alias, implicit):
            result = parse_json_lines(completed.stdout)[0]
            self.assertEqual(result["engine"], "event")
            self.assertEqual(result["state"], canonical_result["state"])
            self.assertEqual(result["counters"], canonical_result["counters"])

        help_outputs = []
        for arguments in (("--help",), ("-h",), ("help",), ("run", "--help")):
            completed = invoke(*arguments)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            help_outputs.append(completed.stdout)
        self.assertTrue(all(output == help_outputs[0] for output in help_outputs))
        self.assertIn("(default event)", help_outputs[0])
        self.assertIn("(default 42)", help_outputs[0])

    def test_self_test_aliases(self) -> None:
        outputs = []
        for argument in ("self-test", "--self-test"):
            completed = invoke(argument)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            outputs.append(completed.stdout)
        for output in outputs:
            self.assertRegex(
                output,
                r"^SELF_TEST PASS checksum=0xf24084dada512ddb steps=9 "
                r".* event_rebuilds=8\n$",
            )

    def test_errors_are_stable_and_machine_visible(self) -> None:
        cases = [
            (
                ("run", "--engine", "event", *MICRO_OPTIONS, "--max-trials", "1", "--json"),
                "ERROR: relocation trial limit exhausted for particle 7\n",
            ),
            (
                ("run", "--engine", "does-not-exist"),
                "ERROR: unknown engine: does-not-exist\n",
            ),
            (
                ("run", "--n", "0"),
                "ERROR: particle count must be in [1, INT_MAX]\n",
            ),
            (
                ("run", "--threads", "-1"),
                "ERROR: threads must be nonnegative (zero means runtime default)\n",
            ),
            (
                (
                    "run",
                    "--engine",
                    "event",
                    "--n",
                    "2",
                    "--pf-in",
                    "0.5",
                    "--pf-end",
                    "0.6",
                    "--radius-end",
                    "1e308",
                    "--mc-sweeps",
                    "0",
                    "--max-steps",
                    "2",
                    "--json",
                ),
                "ERROR: derived box length is non-finite; reduce --radius-end, "
                "--particles, or the packing-fraction range\n",
            ),
            (
                (
                    "run",
                    "--engine",
                    "event",
                    "--n",
                    "16",
                    "--pf-in",
                    "0.5",
                    "--pf-end",
                    "0.6",
                    "--radius-end",
                    "1e150",
                    "--compression-a",
                    "5000",
                    "--epsilon-floor",
                    "1e-300",
                    "--mc-sweeps",
                    "0",
                    "--max-steps",
                    "1000000",
                    "--skip-oracle",
                    "--json",
                ),
                "ERROR: compression increment does not advance the "
                "floating-point radius\n",
            ),
        ]
        for arguments, expected_stderr in cases:
            with self.subTest(arguments=arguments):
                completed = invoke(*arguments)
                self.assertEqual(completed.returncode, 2)
                self.assertEqual(completed.stdout, "")
                self.assertEqual(completed.stderr, expected_stderr)

    def test_default_integration_checksum(self) -> None:
        completed = invoke("--json", timeout=20.0)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = parse_json_lines(completed.stdout)[0]
        self.assertEqual(result["engine"], "event")
        self.assertEqual(result["n"], 4096)
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["threads"], 1)
        self.assertEqual(result["state"]["checksum"], "0x706d9db1c8213c8b")  # type: ignore[index]
        self.assertTrue(result["valid"])
        self.assertEqual(result["oracle"]["pairs"], 8_386_560)  # type: ignore[index]
        self.assertEqual(result["oracle"]["overlaps"], 0)  # type: ignore[index]
        self.assertEqual(result["counters"]["steps"], 2536)  # type: ignore[index]


if __name__ == "__main__":
    unittest.main(verbosity=2)
