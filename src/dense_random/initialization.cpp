#include "dense_random/initialization.hpp"

#include "dense_random/cell_list.hpp"
#include "dense_random/overlap.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dense_random {

namespace {

using Clock = std::chrono::steady_clock;

void validate_periodic_disk_geometry(double radius,
                                     double box,
                                     std::string_view initializer) {
    if (radius + radius > box) {
        throw std::invalid_argument(
            std::string(initializer) +
            " requires disk diameter no larger than the periodic box");
    }
}

void validate_initialized_state(const std::vector<Point>& points,
                                const PeriodicCellList& cells,
                                double radius,
                                double box,
                                std::string_view initializer) {
    validate_periodic_disk_geometry(radius, box, initializer);
    if (!cells.validate(points)) {
        throw std::logic_error(
            std::string("cell-list invariant failed after ") +
            std::string(initializer) + " initialization");
    }
    const StrictOverlapCutoff cutoff =
        make_strict_overlap_cutoff(radius + radius);
    std::uint64_t distance_checks = 0;
    for (std::size_t particle = 0; particle < points.size(); ++particle) {
        if (has_strict_overlap(
                points, cells, static_cast<int>(particle), cutoff, box,
                distance_checks)) {
            throw std::logic_error(
                std::string(initializer) +
                " initialization produced a source-predicate overlap");
        }
    }
}

InitialConfiguration initialize_lattice_mc(const Parameters& parameters) {
    const auto start = Clock::now();
    const double box = box_length(parameters);
    const double radius = initial_radius(parameters, box);
    validate_periodic_disk_geometry(radius, box, "lattice-MC");
    const double diameter = 2.0 * radius;
    const StrictOverlapCutoff cutoff =
        make_strict_overlap_cutoff(diameter);
    const std::size_t columns =
        static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(
            parameters.particle_count))));
    const std::size_t rows = (parameters.particle_count + columns - 1) / columns;
    const double spacing_x = box / static_cast<double>(columns);
    const double spacing_y = box / static_cast<double>(rows);
    const double spacing_tolerance =
        16.0 * std::numeric_limits<double>::epsilon() * std::max(box, diameter);
    if (std::min(spacing_x, spacing_y) + spacing_tolerance < diameter) {
        throw std::invalid_argument(
            "pf-in is too high for the near-square lattice initializer at this particle count");
    }

    std::vector<Point> points(parameters.particle_count);
    for (std::size_t particle = 0; particle < parameters.particle_count; ++particle) {
        const std::size_t x = particle % columns;
        const std::size_t y = particle / columns;
        points[particle] = {spacing_x * (static_cast<double>(x) + 0.5),
                            spacing_y * (static_cast<double>(y) + 0.5)};
    }

    PeriodicCellList cells(box, 2.0 * parameters.final_radius, parameters.particle_count);
    for (std::size_t particle = 0; particle < points.size(); ++particle) {
        cells.add(static_cast<int>(particle), points[particle]);
    }

    ReproducibleRng rng(parameters.seed);
    InitStats stats;
    const double move_extent = parameters.mc_step_scale * radius;
    if (!std::isfinite(move_extent)) {
        throw std::invalid_argument(
            "derived Monte Carlo move extent is non-finite; reduce --mc-step-scale");
    }
    std::vector<std::size_t> visit_order(parameters.particle_count);
    std::iota(visit_order.begin(), visit_order.end(), 0);
    for (std::size_t sweep = 0; sweep < parameters.mc_sweeps; ++sweep) {
        for (std::size_t remaining = visit_order.size(); remaining > 1; --remaining) {
            std::swap(visit_order[remaining - 1], visit_order[rng.index(remaining)]);
        }
        for (const std::size_t particle : visit_order) {
            ++stats.trials;
            const Point previous = points[particle];
            cells.remove(static_cast<int>(particle));
            const Point displacement =
                rng.symmetric_pair(move_extent);
            points[particle] = wrap_point(
                {previous.x + displacement.x,
                 previous.y + displacement.y},
                box);
            cells.add(static_cast<int>(particle), points[particle]);

            if (has_strict_overlap(points, cells, static_cast<int>(particle), cutoff, box,
                                   stats.distance_checks)) {
                cells.remove(static_cast<int>(particle));
                points[particle] = previous;
                cells.add(static_cast<int>(particle), points[particle]);
            } else {
                ++stats.accepted;
            }
        }
    }

    validate_initialized_state(
        points, cells, radius, box, "lattice-MC");
    stats.rng_draws = rng.draw_count();
    stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return InitialConfiguration(std::move(points), rng, box, radius, stats);
}

InitialConfiguration initialize_rsa(const Parameters& parameters) {
    const auto start = Clock::now();
    const double box = box_length(parameters);
    const double radius = initial_radius(parameters, box);
    validate_periodic_disk_geometry(radius, box, "RSA");
    const StrictOverlapCutoff cutoff =
        make_strict_overlap_cutoff(radius + radius);
    std::vector<Point> points(parameters.particle_count);
    PeriodicCellList cells(box, 2.0 * parameters.final_radius, parameters.particle_count);
    ReproducibleRng rng(parameters.seed);
    InitStats stats;

    for (std::size_t particle = 0; particle < points.size(); ++particle) {
        bool placed = false;
        for (std::size_t attempt = 0; attempt < parameters.rsa_attempts_per_particle; ++attempt) {
            ++stats.trials;
            points[particle] = {rng.unit() * box, rng.unit() * box};
            cells.add(static_cast<int>(particle), points[particle]);
            if (!has_strict_overlap(points, cells, static_cast<int>(particle), cutoff, box,
                                    stats.distance_checks)) {
                ++stats.accepted;
                placed = true;
                break;
            }
            cells.remove(static_cast<int>(particle));
        }
        if (!placed) {
            throw std::runtime_error(
                "RSA exhausted --rsa-attempts; lower --pf-in or increase the limit");
        }
    }

    validate_initialized_state(points, cells, radius, box, "RSA");
    stats.rng_draws = rng.draw_count();
    stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return InitialConfiguration(std::move(points), rng, box, radius, stats);
}

}  // namespace

InitialConfiguration initialize(const Parameters& parameters) {
    if (parameters.initializer == Initializer::lattice_mc) {
        return initialize_lattice_mc(parameters);
    }
    return initialize_rsa(parameters);
}

}  // namespace dense_random
