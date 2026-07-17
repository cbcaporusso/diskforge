#include "dense_random/manifest.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using dense_random::RunManifestData;
using dense_random::render_run_manifest;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_manifest_contract_and_escaping() {
    RunManifestData data;
    data.argv = {"dense_random", "line\nquote\"slash\\"};
    data.working_directory = "/tmp/work";
    data.executable = "/tmp/dense_random";
    data.parameters.seed = std::numeric_limits<std::uint64_t>::max();
    data.manifest_path = "manifest\".json";
    data.floating_point_rounding_mode = "to-nearest";
    data.environment = {{"OMP_PLACES", "cores\"quoted"}};
    data.parameters.output_path = "coordinates.txt";
    data.initial_particle_count = 2;
    data.initial_box = 10.0;
    data.initial_radius = 0.5;
    data.initial_checksum = 0x1234;
    data.next_rng_raw = 0xabcd;
    data.initialization.trials = 4;
    data.initialization.accepted = 3;
    data.initialization.distance_checks = 7;
    data.initialization.rng_draws = 8;
    data.initialization.seconds = 0.25;
    data.initial_oracle.performed = true;
    data.initial_oracle.pairs_checked = 1;
    data.initial_oracle.minimum_distance = 2.0;
    data.initial_oracle.seconds = 0.125;
    data.result_json_objects = {
        "{\"engine\":\"event\",\"state\":{\"checksum\":\"0x1\"}}"};
    data.coordinate_paths = {"coordinates.txt"};

    const std::string rendered = render_run_manifest(data);
    require(
        rendered.starts_with(
            "{\n  \"schema\":\"dense_random.run-manifest\",\n"
            "  \"schema_version\":2,\n"
            "  \"status\":\"complete\","),
        "manifest schema preamble differs");
    require(
        rendered.find("line\\nquote\\\"slash\\\\") != std::string::npos,
        "manifest JSON string escaping differs");
    require(
        rendered.find(
            "\"selected_environment\":{\"OMP_PLACES\":"
            "\"cores\\\"quoted\"}") != std::string::npos,
        "manifest selected environment differs");
    require(
        rendered.find("\"rounding_mode\":\"to-nearest\"") !=
            std::string::npos,
        "manifest floating-point runtime differs");
    require(
        rendered.find("\"seed\":\"18446744073709551615\"") !=
            std::string::npos,
        "manifest lost the full uint64 seed");
    require(
        rendered.find("\"acceptance_fraction\":0.75") !=
            std::string::npos,
        "manifest initialization statistics differ");
    require(
        rendered.find(
            "\"continuation_probe_next_raw\":\"0xabcd\"") !=
            std::string::npos,
        "manifest RNG continuation differs");
    require(
        rendered.find(
            "\"results\":[{\"engine\":\"event\","
            "\"state\":{\"checksum\":\"0x1\"}}]") !=
            std::string::npos,
        "manifest result object was quoted or altered");
    require(rendered.ends_with("}\n"),
            "manifest is not newline terminated");

    data.initialization.trials = 0;
    data.initialization.accepted = 0;
    const std::string zero_trial = render_run_manifest(data);
    require(
        zero_trial.find("\"acceptance_fraction\":null") !=
            std::string::npos,
        "zero-trial acceptance fraction must be undefined");
}

}  // namespace

int main() {
    try {
        test_manifest_contract_and_escaping();
        std::cout << "MANIFEST_TEST PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "MANIFEST_TEST FAIL: " << error.what() << '\n';
        return 1;
    }
}
