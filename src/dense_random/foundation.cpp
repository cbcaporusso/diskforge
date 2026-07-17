#include "dense_random/foundation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace dense_random {

std::string_view engine_name(Engine engine) {
    switch (engine) {
        case Engine::scan_legacy:
            return "scan-legacy";
        case Engine::scan_fast:
            return "scan-fast";
        case Engine::scan_omp:
            return "scan-omp";
        case Engine::event:
            return "event";
    }
    throw std::logic_error("unknown engine");
}

std::string_view initializer_name(Initializer initializer) {
    switch (initializer) {
        case Initializer::lattice_mc:
            return "lattice-mc";
        case Initializer::rsa:
            return "rsa";
    }
    throw std::logic_error("unknown initializer");
}

Engine parse_engine(std::string_view value) {
    if (value == "scan-legacy") {
        return Engine::scan_legacy;
    }
    if (value == "scan-fast") {
        return Engine::scan_fast;
    }
    if (value == "scan-omp") {
        return Engine::scan_omp;
    }
    if (value == "event" || value == "event-fast") {
        return Engine::event;
    }
    throw std::invalid_argument("unknown engine: " + std::string(value));
}

Initializer parse_initializer(std::string_view value) {
    if (value == "lattice-mc") {
        return Initializer::lattice_mc;
    }
    if (value == "rsa") {
        return Initializer::rsa;
    }
    throw std::invalid_argument("unknown initializer: " + std::string(value));
}

void validate_parameters(const Parameters& parameters) {
    if (parameters.particle_count == 0 ||
        parameters.particle_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("particle count must be in [1, INT_MAX]");
    }
    if (!(parameters.initial_packing_fraction > 0.0) ||
        !(parameters.final_packing_fraction > 0.0) ||
        parameters.initial_packing_fraction > parameters.final_packing_fraction) {
        throw std::invalid_argument("packing fractions require 0 < pf-in <= pf-end");
    }
    if (!(parameters.final_radius > 0.0) || !(parameters.compression_a > 0.0) ||
        !(parameters.epsilon_floor > 0.0) || !(parameters.mc_step_scale >= 0.0)) {
        throw std::invalid_argument(
            "radius, compression-a and epsilon-floor must be positive; mc-step-scale nonnegative");
    }
    if (parameters.rsa_attempts_per_particle == 0 || parameters.max_trials_per_move == 0 ||
        parameters.max_compression_steps == 0) {
        throw std::invalid_argument("attempt and step limits must be positive");
    }
    if (parameters.threads < 0) {
        throw std::invalid_argument(
            "threads must be nonnegative (zero means runtime default)");
    }
    if (parameters.oracle_threads < 0) {
        throw std::invalid_argument(
            "oracle threads must be nonnegative (zero means runtime default)");
    }
}

double box_length(const Parameters& parameters) {
    const double box =
        std::sqrt(kPi * static_cast<double>(parameters.particle_count) *
                  parameters.final_radius * parameters.final_radius /
                  parameters.final_packing_fraction);
    if (!(box > 0.0) || !std::isfinite(box)) {
        throw std::invalid_argument(
            "derived box length is non-finite; reduce --radius-end, --particles, "
            "or the packing-fraction range");
    }
    return box;
}

double initial_radius(const Parameters& parameters, double box) {
    if (parameters.initial_packing_fraction ==
        parameters.final_packing_fraction) {
        return parameters.final_radius;
    }
    const double radius =
        std::sqrt(parameters.initial_packing_fraction * box * box /
                  (static_cast<double>(parameters.particle_count) * kPi));
    if (!(radius > 0.0) || !std::isfinite(radius)) {
        throw std::invalid_argument(
            "derived initial radius is non-finite; use a smaller physical scale");
    }
    // Algebraically radius <= final_radius because pf-in <= pf-end. The box
    // round trip can exceed that endpoint by one ULP, so enforce the physical
    // invariant explicitly.
    return std::min(radius, parameters.final_radius);
}

}  // namespace dense_random
