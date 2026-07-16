#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dense_random {

using Clock = std::chrono::steady_clock;
constexpr double kPi = std::numbers::pi_v<double>;

struct Point {
    double x = 0.0;
    double y = 0.0;
};

double wrap_coordinate(double value, double box) {
    // Relocation displacements are normally smaller than one box, so resolve
    // that overwhelmingly common case without a division and floor. Retain
    // the exact source-shaped formula for wider diagnostic/custom moves.
    if (value == 0.0) {
        return 0.0;  // Preserve the legacy normalization of negative zero.
    }
    const double original = value;
    if (value < 0.0) {
        value += box;
        if (value >= 0.0 && value < box) {
            return value;
        }
    } else if (value >= box) {
        value -= box;
        if (value >= 0.0 && value < box) {
            return value;
        }
    } else {
        return value;
    }

    value = original - box * std::floor(original / box);
    if (value >= box) {
        value = 0.0;
    }
    return value;
}

Point wrap_point(Point point, double box) {
    point.x = wrap_coordinate(point.x, box);
    point.y = wrap_coordinate(point.y, box);
    return point;
}

double minimum_image(double delta, double box) {
    const double half_box = 0.5 * box;
    if (delta > half_box) {
        delta -= box;
    } else if (delta < -half_box) {
        delta += box;
    }
    return delta;
}

double squared_distance(const Point& lhs, const Point& rhs, double box) {
    const double dx = minimum_image(lhs.x - rhs.x, box);
    const double dy = minimum_image(lhs.y - rhs.y, box);
    return dx * dx + dy * dy;
}

class ReproducibleRng {
  public:
    explicit ReproducibleRng(std::uint64_t seed) : engine_(seed) {}

    std::uint64_t raw() {
        ++draw_count_;
        return engine_();
    }

    double unit() {
        // The conversion is explicit so results do not depend on a standard-library
        // uniform_real_distribution implementation.
        return static_cast<double>(raw() >> 11U) * 0x1.0p-53;
    }

    double symmetric(double extent) {
        return (2.0 * unit() - 1.0) * extent;
    }

    std::size_t index(std::size_t bound) {
        if (bound == 0) {
            throw std::invalid_argument("random index bound must be positive");
        }
        const std::uint64_t range = static_cast<std::uint64_t>(bound);
        const std::uint64_t threshold = (0ULL - range) % range;
        std::uint64_t value = 0;
        do {
            value = raw();
        } while (value < threshold);
        return static_cast<std::size_t>(value % range);
    }

    std::uint64_t draw_count() const {
        return draw_count_;
    }

  private:
    std::mt19937_64 engine_;
    std::uint64_t draw_count_ = 0;
};

class PeriodicCellList {
  public:
    PeriodicCellList(double box, double interaction_cutoff, std::size_t particle_count)
        : box_(box),
          cells_per_axis_(compute_cells_per_axis(box, interaction_cutoff)),
          cell_size_(box / static_cast<double>(cells_per_axis_)),
          members_(static_cast<std::size_t>(cells_per_axis_) *
                   static_cast<std::size_t>(cells_per_axis_)),
          neighbor_cells_(members_.size()),
          neighbor_cell_counts_(members_.size(), 0),
          particle_cell_(particle_count, -1),
          particle_slot_(particle_count, 0) {
        if (cell_size_ < interaction_cutoff) {
            throw std::logic_error("cell size is smaller than the interaction cutoff");
        }
        for (std::size_t cell = 0; cell < members_.size(); ++cell) {
            neighbor_cell_counts_[cell] =
                fill_unique_neighbor_cells(static_cast<int>(cell), neighbor_cells_[cell]);
        }
    }

    int cells_per_axis() const {
        return cells_per_axis_;
    }

    double cell_size() const {
        return cell_size_;
    }

    bool contains(int particle) const {
        return particle_cell_.at(static_cast<std::size_t>(particle)) >= 0;
    }

    void add(int particle, const Point& point) {
        const std::size_t index = static_cast<std::size_t>(particle);
        if (particle_cell_.at(index) >= 0) {
            throw std::logic_error("attempted to add a particle already in the cell list");
        }
        const int cell = cell_for(point);
        auto& occupants = members_.at(static_cast<std::size_t>(cell));
        particle_cell_[index] = cell;
        particle_slot_[index] = occupants.size();
        occupants.push_back(particle);
    }

    void remove(int particle) {
        const std::size_t index = static_cast<std::size_t>(particle);
        const int cell = particle_cell_.at(index);
        if (cell < 0) {
            throw std::logic_error("attempted to remove a particle absent from the cell list");
        }

        auto& occupants = members_.at(static_cast<std::size_t>(cell));
        const std::size_t slot = particle_slot_.at(index);
        const int last_particle = occupants.back();
        occupants[slot] = last_particle;
        particle_slot_[static_cast<std::size_t>(last_particle)] = slot;
        occupants.pop_back();
        particle_cell_[index] = -1;
    }

    void gather_neighbors(int particle, std::vector<int>& output) const {
        output.clear();
        for_each_neighbor_until(particle, [&output](int neighbor) {
            output.push_back(neighbor);
            return true;
        });
    }

    std::vector<int> neighbors_allocating(int particle) const {
        std::vector<int> output;
        for_each_neighbor_until_dynamic(particle, [&output](int neighbor) {
            output.push_back(neighbor);
            return true;
        });
        return output;
    }

    template <typename Visitor>
    bool for_each_neighbor_until(int particle, Visitor&& visitor) const {
        const std::size_t particle_index = static_cast<std::size_t>(particle);
        if (particle < 0 || particle_index >= particle_cell_.size()) {
            throw std::out_of_range("neighbor query particle index is out of range");
        }
        const int center = particle_cell_[particle_index];
        if (center < 0) {
            throw std::logic_error("neighbor query for particle absent from the cell list");
        }

        return for_each_stencil_neighbor_until(center, std::forward<Visitor>(visitor));
    }

    template <typename Visitor>
    bool for_each_point_neighbor_until(const Point& point, Visitor&& visitor) const {
        return for_each_stencil_neighbor_until(cell_for(point), std::forward<Visitor>(visitor));
    }

    template <typename Visitor>
    bool for_each_neighbor_until_dynamic(int particle, Visitor&& visitor) const {
        const int center = particle_cell_.at(static_cast<std::size_t>(particle));
        if (center < 0) {
            throw std::logic_error("neighbor query for particle absent from the cell list");
        }

        std::array<int, 9> neighbor_cells{};
        const int neighbor_cell_count = fill_unique_neighbor_cells(center, neighbor_cells);
        for (int cell_index = 0; cell_index < neighbor_cell_count; ++cell_index) {
            const auto& occupants =
                members_.at(static_cast<std::size_t>(neighbor_cells[cell_index]));
            for (const int neighbor : occupants) {
                if (!visitor(neighbor)) {
                    return false;
                }
            }
        }
        return true;
    }

    bool validate(const std::vector<Point>& points) const {
        if (points.size() != particle_cell_.size()) {
            return false;
        }
        for (const Point& point : points) {
            if (!point_is_in_box(point)) {
                return false;
            }
        }
        std::vector<unsigned char> seen(points.size(), 0);
        for (std::size_t cell = 0; cell < members_.size(); ++cell) {
            const auto& occupants = members_[cell];
            for (std::size_t slot = 0; slot < occupants.size(); ++slot) {
                const int particle = occupants[slot];
                if (particle < 0 || static_cast<std::size_t>(particle) >= points.size()) {
                    return false;
                }
                const std::size_t index = static_cast<std::size_t>(particle);
                if (seen[index] != 0 || particle_cell_[index] != static_cast<int>(cell) ||
                    particle_slot_[index] != slot || cell_for(points[index]) != static_cast<int>(cell)) {
                    return false;
                }
                seen[index] = 1;
            }
        }
        for (std::size_t index = 0; index < seen.size(); ++index) {
            if (particle_cell_[index] < 0 || seen[index] == 0) {
                return false;
            }
        }
        return true;
    }

  private:
    static int compute_cells_per_axis(double box, double interaction_cutoff) {
        if (!(box > 0.0) || !std::isfinite(box) || !(interaction_cutoff > 0.0) ||
            !std::isfinite(interaction_cutoff)) {
            throw std::invalid_argument(
                "box and interaction cutoff must be finite and positive");
        }
        const double cells = std::floor(box / interaction_cutoff);
        if (!std::isfinite(cells) ||
            cells > static_cast<double>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("cell count exceeds the supported integer range");
        }
        return std::max(1, static_cast<int>(cells));
    }

    bool point_is_in_box(const Point& point) const {
        return std::isfinite(point.x) && std::isfinite(point.y) && point.x >= 0.0 &&
               point.x < box_ && point.y >= 0.0 && point.y < box_;
    }

    template <typename Visitor>
    bool for_each_stencil_neighbor_until(int center, Visitor&& visitor) const {
        const std::size_t center_index = static_cast<std::size_t>(center);
        const auto& neighbor_cells = neighbor_cells_[center_index];
        const int neighbor_cell_count = neighbor_cell_counts_[center_index];
        for (int cell_index = 0; cell_index < neighbor_cell_count; ++cell_index) {
            const auto& occupants =
                members_[static_cast<std::size_t>(neighbor_cells[cell_index])];
            for (const int neighbor : occupants) {
                if (!visitor(neighbor)) {
                    return false;
                }
            }
        }
        return true;
    }

    int cell_for(const Point& point) const {
        if (!point_is_in_box(point)) {
            throw std::invalid_argument(
                "cell-list coordinate must be finite and inside [0, box)");
        }
        int x = static_cast<int>(point.x / cell_size_);
        int y = static_cast<int>(point.y / cell_size_);
        x = std::clamp(x, 0, cells_per_axis_ - 1);
        y = std::clamp(y, 0, cells_per_axis_ - 1);
        return y * cells_per_axis_ + x;
    }

    int fill_unique_neighbor_cells(int center, std::array<int, 9>& output) const {
        const int center_x = center % cells_per_axis_;
        const int center_y = center / cells_per_axis_;
        int count = 0;
        for (int offset_y = -1; offset_y <= 1; ++offset_y) {
            for (int offset_x = -1; offset_x <= 1; ++offset_x) {
                const int x = (center_x + offset_x + cells_per_axis_) % cells_per_axis_;
                const int y = (center_y + offset_y + cells_per_axis_) % cells_per_axis_;
                const int candidate = y * cells_per_axis_ + x;
                bool duplicate = false;
                for (int previous = 0; previous < count; ++previous) {
                    if (output[previous] == candidate) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) {
                    output[count++] = candidate;
                }
            }
        }
        return count;
    }

    double box_;
    int cells_per_axis_;
    double cell_size_;
    std::vector<std::vector<int>> members_;
    std::vector<std::array<int, 9>> neighbor_cells_;
    std::vector<int> neighbor_cell_counts_;
    std::vector<int> particle_cell_;
    std::vector<std::size_t> particle_slot_;
};

enum class Engine {
    scan_legacy,
    scan_fast,
    scan_omp,
    event,
};

enum class Initializer {
    lattice_mc,
    rsa,
};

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

struct Parameters {
    std::size_t particle_count = 64U * 64U;
    std::uint64_t seed = 42ULL;
    double initial_packing_fraction = 0.500;
    double final_packing_fraction = 0.600;
    double final_radius = 0.5;
    double compression_a = 5000.0;
    double epsilon_floor = 0.000005;
    std::size_t mc_sweeps = 8;
    double mc_step_scale = 1.0;
    std::size_t rsa_attempts_per_particle = 100000;
    std::size_t max_trials_per_move = 1000000;
    std::size_t max_compression_steps = 1000000;
    int threads = 0;
    std::string engine = "event";
    Initializer initializer = Initializer::lattice_mc;
    std::string output_path;
    bool json = false;
    bool skip_oracle = false;
};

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
        throw std::invalid_argument("threads must be nonnegative (zero means runtime default)");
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
    const double radius =
        std::sqrt(parameters.initial_packing_fraction * box * box /
                  (static_cast<double>(parameters.particle_count) * kPi));
    if (!(radius > 0.0) || !std::isfinite(radius)) {
        throw std::invalid_argument(
            "derived initial radius is non-finite; use a smaller physical scale");
    }
    return radius;
}

struct InitStats {
    std::uint64_t trials = 0;
    std::uint64_t accepted = 0;
    std::uint64_t distance_checks = 0;
    std::uint64_t rng_draws = 0;
    double seconds = 0.0;
};

struct InitialConfiguration {
    std::vector<Point> points;
    ReproducibleRng rng_after_initialization;
    double box = 0.0;
    double radius = 0.0;
    InitStats stats;

    InitialConfiguration(std::vector<Point> input_points,
                         const ReproducibleRng& rng,
                         double input_box,
                         double input_radius,
                         InitStats input_stats)
        : points(std::move(input_points)),
          rng_after_initialization(rng),
          box(input_box),
          radius(input_radius),
          stats(input_stats) {}
};

bool strict_overlap_from_squared(double distance_squared,
                                 double diameter,
                                 std::uint64_t* sqrt_calls = nullptr) {
    // The squared comparison is only a rejection guard. Near contact, rounding
    // makes d2 < diameter*diameter differ from sqrt(d2) < diameter, including
    // at apparently exact tangency. Fall back for equality as well: subnormal
    // products can round down such that sqrt(d2) is still strictly smaller.
    const double diameter_squared = diameter * diameter;
    if (distance_squared > diameter_squared) {
        return false;
    }
    if (sqrt_calls != nullptr) {
        ++*sqrt_calls;
    }
    return std::sqrt(distance_squared) < diameter;
}

bool has_strict_overlap(const std::vector<Point>& points,
                        const PeriodicCellList& cells,
                        int particle,
                        double radius,
                        double box,
                        std::uint64_t& distance_checks,
                        std::uint64_t* sqrt_calls = nullptr) {
    const double diameter = radius + radius;
    bool overlap = false;
    cells.for_each_neighbor_until(particle, [&](int neighbor) {
        if (neighbor == particle) {
            return true;
        }
        ++distance_checks;
        if (strict_overlap_from_squared(
                squared_distance(points[static_cast<std::size_t>(particle)],
                                 points[static_cast<std::size_t>(neighbor)], box),
                diameter, sqrt_calls)) {
            overlap = true;
            return false;
        }
        return true;
    });
    return overlap;
}

InitialConfiguration initialize_lattice_mc(const Parameters& parameters) {
    const auto start = Clock::now();
    const double box = box_length(parameters);
    const double radius = initial_radius(parameters, box);
    const double diameter = 2.0 * radius;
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
            points[particle] =
                wrap_point({previous.x + rng.symmetric(move_extent),
                            previous.y + rng.symmetric(move_extent)},
                           box);
            cells.add(static_cast<int>(particle), points[particle]);

            if (has_strict_overlap(points, cells, static_cast<int>(particle), radius, box,
                                   stats.distance_checks)) {
                cells.remove(static_cast<int>(particle));
                points[particle] = previous;
                cells.add(static_cast<int>(particle), points[particle]);
            } else {
                ++stats.accepted;
            }
        }
    }

    if (!cells.validate(points)) {
        throw std::logic_error("cell-list invariant failed after lattice-MC initialization");
    }
    stats.rng_draws = rng.draw_count();
    stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return InitialConfiguration(std::move(points), rng, box, radius, stats);
}

InitialConfiguration initialize_rsa(const Parameters& parameters) {
    const auto start = Clock::now();
    const double box = box_length(parameters);
    const double radius = initial_radius(parameters, box);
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
            if (!has_strict_overlap(points, cells, static_cast<int>(particle), radius, box,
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

    if (!cells.validate(points)) {
        throw std::logic_error("cell-list invariant failed after RSA initialization");
    }
    stats.rng_draws = rng.draw_count();
    stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return InitialConfiguration(std::move(points), rng, box, radius, stats);
}

InitialConfiguration initialize(const Parameters& parameters) {
    if (parameters.initializer == Initializer::lattice_mc) {
        return initialize_lattice_mc(parameters);
    }
    return initialize_rsa(parameters);
}

struct Counters {
    std::uint64_t compression_steps = 0;
    std::uint64_t overlap_particle_scans = 0;
    std::uint64_t representatives = 0;
    std::uint64_t neighbor_lists = 0;
    std::uint64_t neighbor_visits = 0;
    std::uint64_t move_trials = 0;
    std::uint64_t accepted_moves = 0;
    std::uint64_t distance_checks = 0;
    std::uint64_t discovery_distance_checks = 0;
    std::uint64_t relaxation_distance_checks = 0;
    std::uint64_t scheduler_distance_checks = 0;
    std::uint64_t candidate_point_queries = 0;
    std::uint64_t event_candidate_pairs = 0;
    std::uint64_t event_events_scheduled = 0;
    std::uint64_t event_initial_events = 0;
    std::uint64_t event_local_events = 0;
    std::uint64_t event_rebuild_events = 0;
    std::uint64_t event_valid_events = 0;
    std::uint64_t event_stale_events = 0;
    std::uint64_t event_generation_bumps = 0;
    std::uint64_t event_dirty_particles = 0;
    std::uint64_t event_local_refreshes = 0;
    std::uint64_t event_rebuilds = 0;
    std::uint64_t event_rebuild_dropped_events = 0;
    std::uint64_t event_peak_queued = 0;
    std::uint64_t event_queued_end = 0;
    std::uint64_t sqrt_calls = 0;
    std::uint64_t temporary_vectors = 0;
    std::uint64_t cell_removals = 0;
    std::uint64_t cell_additions = 0;
    std::uint64_t radius_writes = 0;
    std::uint64_t anchor_writes = 0;
    std::uint64_t rng_draws = 0;
};

struct SimulationState {
    std::vector<Point> points;
    std::vector<Point> anchors;
    std::vector<double> legacy_radii;
    double radius;
    double box;
    PeriodicCellList cells;

    SimulationState(const InitialConfiguration& initial, double final_radius)
        : points(initial.points),
          anchors(initial.points),
          legacy_radii(initial.points.size(), initial.radius),
          radius(initial.radius),
          box(initial.box),
          cells(initial.box, 2.0 * final_radius, initial.points.size()) {
        for (std::size_t particle = 0; particle < points.size(); ++particle) {
            cells.add(static_cast<int>(particle), points[particle]);
        }
    }
};

struct Workspace {
    std::vector<int> representatives;
    std::vector<int> neighbors;
    std::vector<int> dirty_particles;
    std::vector<unsigned char> dirty_flags;
    std::vector<unsigned char> overlap_flags;

    explicit Workspace(std::size_t particle_count)
        : dirty_flags(particle_count, 0), overlap_flags(particle_count, 0) {
        representatives.reserve(particle_count);
        neighbors.reserve(particle_count);
        dirty_particles.reserve(particle_count);
    }

    void mark_dirty(int particle) {
        const std::size_t index = static_cast<std::size_t>(particle);
        if (dirty_flags[index] == 0) {
            dirty_flags[index] = 1;
            dirty_particles.push_back(particle);
        }
    }

    void write_dirty_anchors(SimulationState& state, Counters& counters) {
        for (const int particle : dirty_particles) {
            const std::size_t index = static_cast<std::size_t>(particle);
            state.anchors[index] = state.points[index];
            ++counters.anchor_writes;
        }
    }

    void clear_dirty() {
        for (const int particle : dirty_particles) {
            dirty_flags[static_cast<std::size_t>(particle)] = 0;
        }
        dirty_particles.clear();
    }

    void update_dirty_anchors(SimulationState& state, Counters& counters) {
        write_dirty_anchors(state, counters);
        clear_dirty();
    }
};

bool has_overlap_legacy(const SimulationState& state,
                        int particle,
                        Counters& counters,
                        std::uint64_t& phase_distance_checks) {
    const std::vector<int> neighbors = state.cells.neighbors_allocating(particle);
    ++counters.temporary_vectors;
    for (const int neighbor : neighbors) {
        if (neighbor == particle) {
            continue;
        }
        ++counters.distance_checks;
        ++phase_distance_checks;
        ++counters.sqrt_calls;
        const double distance =
            std::sqrt(squared_distance(state.points[static_cast<std::size_t>(particle)],
                                       state.points[static_cast<std::size_t>(neighbor)], state.box));
        if (distance <
            state.legacy_radii[static_cast<std::size_t>(particle)] +
                state.legacy_radii[static_cast<std::size_t>(neighbor)]) {
            return true;
        }
    }
    return false;
}

bool has_overlap_fast(const SimulationState& state,
                      int particle,
                      Counters& counters,
                      std::uint64_t& phase_distance_checks) {
    std::uint64_t checks = 0;
    const bool overlap = has_strict_overlap(state.points, state.cells, particle, state.radius,
                                            state.box, checks, &counters.sqrt_calls);
    counters.distance_checks += checks;
    phase_distance_checks += checks;
    return overlap;
}

bool has_overlap_at_point_fast(const SimulationState& state,
                               const Point& candidate,
                               Counters& counters) {
    const double diameter = state.radius + state.radius;
    bool overlap = false;
    state.cells.for_each_point_neighbor_until(candidate, [&](int neighbor) {
        ++counters.distance_checks;
        ++counters.relaxation_distance_checks;
        if (strict_overlap_from_squared(
                squared_distance(candidate, state.points[static_cast<std::size_t>(neighbor)],
                                 state.box),
                diameter, &counters.sqrt_calls)) {
            overlap = true;
            return false;
        }
        return true;
    });
    return overlap;
}

void discover_overlaps_legacy(const SimulationState& state,
                              Workspace& workspace,
                              Counters& counters) {
    workspace.representatives.clear();
    for (std::size_t particle = 0; particle < state.points.size(); ++particle) {
        ++counters.overlap_particle_scans;
        if (has_overlap_legacy(state, static_cast<int>(particle), counters,
                               counters.discovery_distance_checks)) {
            workspace.representatives.push_back(static_cast<int>(particle));
        }
    }
    counters.representatives += workspace.representatives.size();
}

void discover_overlaps_fast(const SimulationState& state,
                            Workspace& workspace,
                            Counters& counters) {
    workspace.representatives.clear();
    for (std::size_t particle = 0; particle < state.points.size(); ++particle) {
        ++counters.overlap_particle_scans;
        if (has_overlap_fast(state, static_cast<int>(particle), counters,
                             counters.discovery_distance_checks)) {
            workspace.representatives.push_back(static_cast<int>(particle));
        }
    }
    counters.representatives += workspace.representatives.size();
}

int discover_overlaps_omp(const SimulationState& state,
                          Workspace& workspace,
                          Counters& counters,
                          int requested_threads) {
    workspace.representatives.clear();
    std::fill(workspace.overlap_flags.begin(), workspace.overlap_flags.end(), 0);
    std::uint64_t distance_checks = 0;
    std::uint64_t sqrt_calls = 0;
    int threads_used = 1;

#ifdef _OPENMP
    omp_set_dynamic(0);
    if (requested_threads > 0) {
        omp_set_num_threads(requested_threads);
    }
#pragma omp parallel reduction(+ : distance_checks, sqrt_calls)
    {
#pragma omp single
        { threads_used = omp_get_num_threads(); }
#pragma omp for schedule(static)
        for (std::ptrdiff_t particle = 0;
             particle < static_cast<std::ptrdiff_t>(state.points.size()); ++particle) {
            std::uint64_t local_checks = 0;
            std::uint64_t local_sqrt_calls = 0;
            workspace.overlap_flags[static_cast<std::size_t>(particle)] =
                static_cast<unsigned char>(
                    has_strict_overlap(state.points, state.cells, static_cast<int>(particle),
                                       state.radius, state.box, local_checks,
                                       &local_sqrt_calls));
            distance_checks += local_checks;
            sqrt_calls += local_sqrt_calls;
        }
    }
#else
    (void)requested_threads;
    for (std::size_t particle = 0; particle < state.points.size(); ++particle) {
        std::uint64_t local_checks = 0;
        std::uint64_t local_sqrt_calls = 0;
        workspace.overlap_flags[particle] = static_cast<unsigned char>(
            has_strict_overlap(state.points, state.cells, static_cast<int>(particle),
                               state.radius, state.box, local_checks,
                               &local_sqrt_calls));
        distance_checks += local_checks;
        sqrt_calls += local_sqrt_calls;
    }
#endif

    counters.overlap_particle_scans += state.points.size();
    counters.distance_checks += distance_checks;
    counters.discovery_distance_checks += distance_checks;
    counters.sqrt_calls += sqrt_calls;
    // Serial compaction is the reproducibility boundary: output is always index ordered.
    for (std::size_t particle = 0; particle < workspace.overlap_flags.size(); ++particle) {
        if (workspace.overlap_flags[particle] != 0) {
            workspace.representatives.push_back(static_cast<int>(particle));
        }
    }
    counters.representatives += workspace.representatives.size();
    return threads_used;
}

void relocate_until_clear_legacy(SimulationState& state,
                                 int particle,
                                 ReproducibleRng& rng,
                                 const Parameters& parameters,
                                 Counters& counters) {
    const std::size_t index = static_cast<std::size_t>(particle);
    const double displacement_extent = 2.0 * state.radius;
    for (std::size_t trial = 0; trial < parameters.max_trials_per_move; ++trial) {
        ++counters.move_trials;
        state.cells.remove(particle);
        ++counters.cell_removals;
        state.points[index] =
            wrap_point({state.anchors[index].x + rng.symmetric(displacement_extent),
                        state.anchors[index].y + rng.symmetric(displacement_extent)},
                       state.box);
        counters.rng_draws += 2;
        state.cells.add(particle, state.points[index]);
        ++counters.cell_additions;

        if (!has_overlap_legacy(state, particle, counters,
                                counters.relaxation_distance_checks)) {
            ++counters.accepted_moves;
            return;
        }
    }
    throw std::runtime_error("relocation trial limit exhausted for particle " +
                             std::to_string(particle));
}

void relocate_until_clear_fast(SimulationState& state,
                               int particle,
                               ReproducibleRng& rng,
                               const Parameters& parameters,
                               Counters& counters) {
    const std::size_t index = static_cast<std::size_t>(particle);
    const double displacement_extent = 2.0 * state.radius;
    const Point previous_position = state.points[index];
    state.cells.remove(particle);
    ++counters.cell_removals;

    for (std::size_t trial = 0; trial < parameters.max_trials_per_move; ++trial) {
        ++counters.move_trials;
        const Point candidate =
            wrap_point({state.anchors[index].x + rng.symmetric(displacement_extent),
                        state.anchors[index].y + rng.symmetric(displacement_extent)},
                       state.box);
        counters.rng_draws += 2;
        ++counters.candidate_point_queries;

        if (!has_overlap_at_point_fast(state, candidate, counters)) {
            state.points[index] = candidate;
            state.cells.add(particle, candidate);
            ++counters.cell_additions;
            ++counters.accepted_moves;
            return;
        }
    }

    state.points[index] = previous_position;
    state.cells.add(particle, previous_position);
    ++counters.cell_additions;
    throw std::runtime_error("relocation trial limit exhausted for particle " +
                             std::to_string(particle));
}

void relax_representatives(SimulationState& state,
                           Workspace& workspace,
                           ReproducibleRng& rng,
                           const Parameters& parameters,
                           Engine engine,
                           Counters& counters) {
    for (const int representative : workspace.representatives) {
        if (engine == Engine::scan_legacy) {
            std::vector<int> neighbors = state.cells.neighbors_allocating(representative);
            ++counters.temporary_vectors;
            ++counters.neighbor_lists;
            counters.neighbor_visits += neighbors.size();
            for (const int particle : neighbors) {
                relocate_until_clear_legacy(state, particle, rng, parameters, counters);
            }
        } else {
            state.cells.gather_neighbors(representative, workspace.neighbors);
            ++counters.neighbor_lists;
            counters.neighbor_visits += workspace.neighbors.size();
            for (const int particle : workspace.neighbors) {
                workspace.mark_dirty(particle);
                relocate_until_clear_fast(state, particle, rng, parameters, counters);
            }
        }
    }
}

struct OracleResult {
    bool performed = false;
    std::uint64_t pairs_checked = 0;
    std::uint64_t overlapping_pairs = 0;
    double minimum_distance = std::numeric_limits<double>::infinity();
    double seconds = 0.0;
};

OracleResult final_oracle(const std::vector<Point>& points, double radius, double box) {
    const auto start = Clock::now();
    if (!(radius > 0.0) || !std::isfinite(radius) || !(box > 0.0) ||
        !std::isfinite(box)) {
        throw std::invalid_argument("oracle requires a finite positive radius and box");
    }
    for (const Point& point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0.0 ||
            point.x >= box || point.y < 0.0 || point.y >= box) {
            throw std::invalid_argument(
                "oracle received a non-finite or out-of-box coordinate");
        }
    }
    OracleResult result;
    result.performed = true;
    const long double long_box = static_cast<long double>(box);
    const long double half_box = 0.5L * long_box;
    const long double diameter = 2.0L * static_cast<long double>(radius);
    long double minimum = std::numeric_limits<long double>::infinity();

    for (std::size_t lhs = 0; lhs < points.size(); ++lhs) {
        for (std::size_t rhs = lhs + 1; rhs < points.size(); ++rhs) {
            long double dx = std::fabs(static_cast<long double>(points[lhs].x) -
                                       static_cast<long double>(points[rhs].x));
            long double dy = std::fabs(static_cast<long double>(points[lhs].y) -
                                       static_cast<long double>(points[rhs].y));
            if (dx > half_box) {
                dx = long_box - dx;
            }
            if (dy > half_box) {
                dy = long_box - dy;
            }
            const long double distance = std::hypotl(dx, dy);
            minimum = std::min(minimum, distance);
            ++result.pairs_checked;
            if (distance < diameter) {
                ++result.overlapping_pairs;
            }
        }
    }
    result.minimum_distance = static_cast<double>(minimum);
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

std::uint64_t checksum(const std::vector<Point>& points, double radius, double box) {
    constexpr std::uint64_t offset_basis = 1469598103934665603ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;
    std::uint64_t hash = offset_basis;
    const auto mix = [&hash](std::uint64_t value) {
        hash ^= value;
        hash *= prime;
    };
    mix(static_cast<std::uint64_t>(points.size()));
    mix(std::bit_cast<std::uint64_t>(radius));
    mix(std::bit_cast<std::uint64_t>(box));
    for (const Point& point : points) {
        mix(std::bit_cast<std::uint64_t>(point.x));
        mix(std::bit_cast<std::uint64_t>(point.y));
    }
    return hash;
}

struct RunResult {
    Engine engine = Engine::scan_fast;
    std::vector<Point> points;
    double radius = 0.0;
    double box = 0.0;
    double seconds = 0.0;
    double setup_seconds = 0.0;
    double discovery_seconds = 0.0;
    double relaxation_seconds = 0.0;
    double scheduler_seconds = 0.0;
    int threads_used = 1;
    Counters counters;
    OracleResult oracle;
    std::uint64_t state_checksum = 0;
};

double compression_increment(double radius, const Parameters& parameters) {
    return 1.0 / (parameters.compression_a * radius) -
           1.0 / (parameters.compression_a * parameters.final_radius) +
           parameters.epsilon_floor;
}

enum class EventScheduleOrigin {
    initial,
    local,
    rebuild,
};

struct PairEvent {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    std::uint64_t generation_a = 0;
    std::uint64_t generation_b = 0;
};

std::size_t first_strict_event_step(const std::vector<double>& diameters,
                                    double distance,
                                    std::size_t current_step) {
    if (current_step + 1U >= diameters.size()) {
        return diameters.size();
    }
    const auto search_begin =
        diameters.begin() + static_cast<std::ptrdiff_t>(current_step + 1U);
    const auto event_position =
        std::upper_bound(search_begin, diameters.end(), distance);
    return static_cast<std::size_t>(event_position - diameters.begin());
}

class EventCalendar {
  public:
    EventCalendar(const SimulationState& state,
                  const Parameters& parameters,
                  Counters& counters)
        : radii_(build_radii(state.radius, parameters)),
          diameters_(radii_.size()),
          events_at_step_(radii_.size()),
          generations_(state.points.size(), 0),
          endpoint_bits_((state.points.size() + 63U) / 64U, 0) {
        const double final_diameter = 2.0 * parameters.final_radius;
        if (state.cells.cell_size() < final_diameter) {
            throw std::logic_error(
                "event scheduler requires cell width at least the final diameter");
        }
        std::transform(radii_.begin(), radii_.end(), diameters_.begin(),
                       [](double radius) { return radius + radius; });
        enumerate_all_pairs(state, 0, EventScheduleOrigin::initial, counters);
        live_count_at_last_rebuild_ = queued_events_;
        counters.event_queued_end = queued_events_;
    }

    std::size_t step_count() const {
        return radii_.size() - 1U;
    }

    double radius_at(std::size_t step) const {
        return radii_.at(step);
    }

    void discover_representatives(const SimulationState& state,
                                  std::size_t step,
                                  Workspace& workspace,
                                  Counters& counters,
                                  bool verify_with_scan) {
#ifndef NDEBUG
        verify_with_scan = true;
#endif
        if (step == 0 || step >= events_at_step_.size()) {
            throw std::out_of_range("event calendar step is out of range");
        }

        std::fill(endpoint_bits_.begin(), endpoint_bits_.end(), 0);
        auto& bucket = events_at_step_[step];
        if (queued_events_ < bucket.size()) {
            throw std::logic_error("event queue accounting underflow");
        }
        queued_events_ -= bucket.size();

        const double diameter = state.radius + state.radius;
        for (const PairEvent& event : bucket) {
            const std::size_t a = event.a;
            const std::size_t b = event.b;
            if (event.generation_a != generations_[a] ||
                event.generation_b != generations_[b]) {
                ++stale_since_rebuild_;
                ++counters.event_stale_events;
                continue;
            }
#ifndef NDEBUG
            if (!strict_overlap_from_squared(
                    squared_distance(state.points[a], state.points[b], state.box),
                    diameter)) {
                throw std::logic_error("live event is not overlapping at its scheduled step");
            }
#else
            (void)diameter;
#endif
            endpoint_bits_[a / 64U] |= 1ULL << (a % 64U);
            endpoint_bits_[b / 64U] |= 1ULL << (b % 64U);
            ++valid_since_rebuild_;
            ++counters.event_valid_events;
        }
        bucket.clear();

        workspace.representatives.clear();
        for (std::size_t block_index = 0; block_index < endpoint_bits_.size(); ++block_index) {
            std::uint64_t block = endpoint_bits_[block_index];
            while (block != 0) {
                const unsigned offset = std::countr_zero(block);
                const std::size_t particle = block_index * 64U + offset;
                if (particle < state.points.size()) {
                    workspace.representatives.push_back(static_cast<int>(particle));
                }
                block &= block - 1U;
            }
        }
        counters.representatives += workspace.representatives.size();
        counters.event_queued_end = queued_events_;

        if (verify_with_scan) {
            verify_representatives_with_scan(state, workspace.representatives, step);
        }
    }

    void finish_step(SimulationState& state,
                     std::size_t step,
                     Workspace& workspace,
                     Counters& counters,
                     bool force_rebuild) {
        const std::size_t dirty_count = workspace.dirty_particles.size();
        counters.event_dirty_particles += dirty_count;
        for (const int particle : workspace.dirty_particles) {
            ++generations_[static_cast<std::size_t>(particle)];
            ++counters.event_generation_bumps;
        }
        workspace.write_dirty_anchors(state, counters);

        if (step < step_count()) {
            const bool rebuild =
                force_rebuild || dirty_count > state.points.size() / 3U ||
                queued_events_ >
                    std::max(4ULL * static_cast<std::uint64_t>(state.points.size()),
                             3ULL * live_count_at_last_rebuild_) ||
                stale_since_rebuild_ >
                    std::max(static_cast<std::uint64_t>(state.points.size()),
                             std::uint64_t{2} * valid_since_rebuild_);
            if (rebuild) {
                rebuild_future(state, step, counters);
            } else if (dirty_count != 0) {
                ++counters.event_local_refreshes;
                enumerate_dirty_pairs(state, step, workspace, counters);
            }
        }

        workspace.clear_dirty();
        counters.event_queued_end = queued_events_;
    }

  private:
    static std::vector<double> build_radii(double initial_radius,
                                           const Parameters& parameters) {
        std::vector<double> radii;
        radii.reserve(std::min<std::size_t>(parameters.max_compression_steps, 4095U) + 1U);
        radii.push_back(initial_radius);
        while (radii.back() < parameters.final_radius) {
            if (radii.size() - 1U >= parameters.max_compression_steps) {
                throw std::runtime_error("compression step limit exhausted");
            }
            const double increment = compression_increment(radii.back(), parameters);
            if (!(increment > 0.0) || !std::isfinite(increment)) {
                throw std::runtime_error("non-positive or non-finite compression increment");
            }
            radii.push_back(
                std::min(parameters.final_radius, radii.back() + increment));
        }
        return radii;
    }

    void schedule_pair(const SimulationState& state,
                       int first,
                       int second,
                       std::size_t current_step,
                       EventScheduleOrigin origin,
                       Counters& counters) {
        if (first == second || current_step >= step_count()) {
            return;
        }
        const int a = std::min(first, second);
        const int b = std::max(first, second);
        ++counters.event_candidate_pairs;
        ++counters.distance_checks;
        ++counters.scheduler_distance_checks;
        const double distance =
            std::sqrt(squared_distance(state.points[static_cast<std::size_t>(a)],
                                       state.points[static_cast<std::size_t>(b)], state.box));
        ++counters.sqrt_calls;
        const std::size_t event_step =
            first_strict_event_step(diameters_, distance, current_step);
        if (event_step == diameters_.size()) {
            return;
        }

        events_at_step_[event_step].push_back(
            {static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(b),
             generations_[static_cast<std::size_t>(a)],
             generations_[static_cast<std::size_t>(b)]});
        ++queued_events_;
        ++counters.event_events_scheduled;
        switch (origin) {
            case EventScheduleOrigin::initial:
                ++counters.event_initial_events;
                break;
            case EventScheduleOrigin::local:
                ++counters.event_local_events;
                break;
            case EventScheduleOrigin::rebuild:
                ++counters.event_rebuild_events;
                break;
        }
        counters.event_peak_queued = std::max(counters.event_peak_queued, queued_events_);
    }

    void enumerate_all_pairs(const SimulationState& state,
                             std::size_t current_step,
                             EventScheduleOrigin origin,
                             Counters& counters) {
        for (std::size_t particle = 0; particle < state.points.size(); ++particle) {
            state.cells.for_each_neighbor_until(static_cast<int>(particle), [&](int neighbor) {
                if (neighbor > static_cast<int>(particle)) {
                    schedule_pair(state, static_cast<int>(particle), neighbor, current_step,
                                  origin, counters);
                }
                return true;
            });
        }
    }

    void enumerate_dirty_pairs(const SimulationState& state,
                               std::size_t current_step,
                               const Workspace& workspace,
                               Counters& counters) {
        for (const int particle : workspace.dirty_particles) {
            state.cells.for_each_neighbor_until(particle, [&](int neighbor) {
                if (neighbor == particle) {
                    return true;
                }
                if (workspace.dirty_flags[static_cast<std::size_t>(neighbor)] != 0 &&
                    neighbor < particle) {
                    return true;
                }
                schedule_pair(state, particle, neighbor, current_step,
                              EventScheduleOrigin::local, counters);
                return true;
            });
        }
    }

    void rebuild_future(const SimulationState& state,
                        std::size_t current_step,
                        Counters& counters) {
        ++counters.event_rebuilds;
        counters.event_rebuild_dropped_events += queued_events_;
        for (std::size_t step = current_step + 1U; step < events_at_step_.size(); ++step) {
            events_at_step_[step].clear();
        }
        queued_events_ = 0;
        enumerate_all_pairs(state, current_step, EventScheduleOrigin::rebuild, counters);
        live_count_at_last_rebuild_ = queued_events_;
        stale_since_rebuild_ = 0;
        valid_since_rebuild_ = 0;
    }

    static void verify_representatives_with_scan(const SimulationState& state,
                                                 const std::vector<int>& representatives,
                                                 std::size_t step) {
        std::vector<int> expected;
        expected.reserve(representatives.size());
        for (std::size_t particle = 0; particle < state.points.size(); ++particle) {
            std::uint64_t ignored_checks = 0;
            if (has_strict_overlap(state.points, state.cells, static_cast<int>(particle),
                                   state.radius, state.box, ignored_checks)) {
                expected.push_back(static_cast<int>(particle));
            }
        }
        if (expected != representatives) {
            throw std::logic_error("event/full-scan representative mismatch at step " +
                                   std::to_string(step));
        }
    }

    std::vector<double> radii_;
    std::vector<double> diameters_;
    std::vector<std::vector<PairEvent>> events_at_step_;
    std::vector<std::uint64_t> generations_;
    std::vector<std::uint64_t> endpoint_bits_;
    std::uint64_t queued_events_ = 0;
    std::uint64_t live_count_at_last_rebuild_ = 0;
    std::uint64_t stale_since_rebuild_ = 0;
    std::uint64_t valid_since_rebuild_ = 0;
};

RunResult run_engine(const InitialConfiguration& initial,
                     const Parameters& parameters,
                     Engine engine,
                     bool verify_event_representatives = false,
                     bool force_event_rebuilds = false) {
    const auto start = Clock::now();
    SimulationState state(initial, parameters.final_radius);
    ReproducibleRng rng = initial.rng_after_initialization;
    Workspace workspace(state.points.size());
    Counters counters;
    const double setup_seconds =
        std::chrono::duration<double>(Clock::now() - start).count();
    int threads_used = 1;
    double discovery_seconds = 0.0;
    double relaxation_seconds = 0.0;
    double scheduler_seconds = 0.0;

    if (engine == Engine::event) {
        const auto scheduler_start = Clock::now();
        EventCalendar calendar(state, parameters, counters);
        scheduler_seconds +=
            std::chrono::duration<double>(Clock::now() - scheduler_start).count();
        for (std::size_t step = 1; step <= calendar.step_count(); ++step) {
            state.radius = calendar.radius_at(step);
            ++counters.compression_steps;

            const auto discovery_start = Clock::now();
            calendar.discover_representatives(state, step, workspace, counters,
                                              verify_event_representatives);
            discovery_seconds +=
                std::chrono::duration<double>(Clock::now() - discovery_start).count();

            const auto relaxation_start = Clock::now();
            relax_representatives(state, workspace, rng, parameters, engine, counters);
            relaxation_seconds +=
                std::chrono::duration<double>(Clock::now() - relaxation_start).count();

            const auto refresh_start = Clock::now();
            calendar.finish_step(state, step, workspace, counters, force_event_rebuilds);
            scheduler_seconds +=
                std::chrono::duration<double>(Clock::now() - refresh_start).count();

#ifndef NDEBUG
            if (!state.cells.validate(state.points)) {
                throw std::logic_error("cell-list invariant failed during compression");
            }
#endif
        }
    } else {
        while (state.radius < parameters.final_radius) {
            if (counters.compression_steps >= parameters.max_compression_steps) {
                throw std::runtime_error("compression step limit exhausted");
            }
            const double increment = compression_increment(state.radius, parameters);
            if (!(increment > 0.0) || !std::isfinite(increment)) {
                throw std::runtime_error("non-positive or non-finite compression increment");
            }
            state.radius = std::min(parameters.final_radius, state.radius + increment);
            ++counters.compression_steps;

            const auto discovery_start = Clock::now();
            if (engine == Engine::scan_legacy) {
                std::fill(state.legacy_radii.begin(), state.legacy_radii.end(), state.radius);
                counters.radius_writes += state.legacy_radii.size();
                discover_overlaps_legacy(state, workspace, counters);
            } else if (engine == Engine::scan_fast) {
                discover_overlaps_fast(state, workspace, counters);
            } else {
                threads_used =
                    discover_overlaps_omp(state, workspace, counters, parameters.threads);
            }
            discovery_seconds +=
                std::chrono::duration<double>(Clock::now() - discovery_start).count();

            const auto relaxation_start = Clock::now();
            relax_representatives(state, workspace, rng, parameters, engine, counters);

            if (engine == Engine::scan_legacy) {
                state.anchors = state.points;
                counters.anchor_writes += state.anchors.size();
            } else {
                workspace.update_dirty_anchors(state, counters);
            }
            relaxation_seconds +=
                std::chrono::duration<double>(Clock::now() - relaxation_start).count();

#ifndef NDEBUG
            if (!state.cells.validate(state.points)) {
                throw std::logic_error("cell-list invariant failed during compression");
            }
#endif
        }
    }

    RunResult result;
    result.engine = engine;
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    result.setup_seconds = setup_seconds;
    result.discovery_seconds = discovery_seconds;
    result.relaxation_seconds = relaxation_seconds;
    result.scheduler_seconds = scheduler_seconds;
    result.points = std::move(state.points);
    result.radius = state.radius;
    result.box = state.box;
    result.threads_used = threads_used;
    result.counters = counters;
    if (!parameters.skip_oracle) {
        result.oracle = final_oracle(result.points, result.radius, result.box);
    }
    result.state_checksum = checksum(result.points, result.radius, result.box);
    return result;
}

double maximum_coordinate_difference(const RunResult& lhs, const RunResult& rhs) {
    if (lhs.points.size() != rhs.points.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double maximum = 0.0;
    for (std::size_t particle = 0; particle < lhs.points.size(); ++particle) {
        maximum = std::max(maximum, std::fabs(lhs.points[particle].x - rhs.points[particle].x));
        maximum = std::max(maximum, std::fabs(lhs.points[particle].y - rhs.points[particle].y));
    }
    return maximum;
}

bool positions_bitwise_equal(const RunResult& lhs, const RunResult& rhs) {
    if (lhs.points.size() != rhs.points.size() ||
        std::bit_cast<std::uint64_t>(lhs.radius) != std::bit_cast<std::uint64_t>(rhs.radius)) {
        return false;
    }
    for (std::size_t particle = 0; particle < lhs.points.size(); ++particle) {
        if (std::bit_cast<std::uint64_t>(lhs.points[particle].x) !=
                std::bit_cast<std::uint64_t>(rhs.points[particle].x) ||
            std::bit_cast<std::uint64_t>(lhs.points[particle].y) !=
                std::bit_cast<std::uint64_t>(rhs.points[particle].y)) {
            return false;
        }
    }
    return true;
}

void write_configuration(const RunResult& result,
                         const Parameters& parameters,
                         const std::string& path) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("cannot open output file: " + path);
    }
    output << "# dense_random C++20 configuration\n"
           << "# engine " << engine_name(result.engine) << " seed " << parameters.seed << " N "
           << result.points.size() << " box " << std::setprecision(17) << result.box << " radius "
           << result.radius << "\n"
           << "# columns: particle x y radius\n";
    for (std::size_t particle = 0; particle < result.points.size(); ++particle) {
        output << particle << ' ' << std::setprecision(17) << result.points[particle].x << ' '
               << result.points[particle].y << ' ' << result.radius << '\n';
    }
}

void print_initialization(const InitialConfiguration& initial, const Parameters& parameters) {
    std::cout << std::setprecision(10) << "INIT"
              << " initializer=" << initializer_name(parameters.initializer)
              << " n=" << initial.points.size() << " seed=" << parameters.seed
              << " box=" << initial.box << " radius=" << initial.radius
              << " pf=" << parameters.initial_packing_fraction
              << " seconds=" << initial.stats.seconds << " trials=" << initial.stats.trials
              << " accepted=" << initial.stats.accepted
              << " distance_checks=" << initial.stats.distance_checks
              << " rng_draws=" << initial.stats.rng_draws << '\n';
}

void print_result(const RunResult& result, const Parameters& parameters) {
    const double packing_fraction =
        static_cast<double>(result.points.size()) * kPi * result.radius * result.radius /
        (result.box * result.box);
    std::cout << std::setprecision(10) << "RESULT"
              << " engine=" << engine_name(result.engine) << " n=" << result.points.size()
              << " seed=" << parameters.seed << " threads=" << result.threads_used
              << " radius=" << result.radius << " pf=" << packing_fraction
              << " seconds=" << result.seconds << " oracle_seconds=" << result.oracle.seconds
              << " engine_setup_seconds=" << result.setup_seconds
              << " discovery_seconds=" << result.discovery_seconds
              << " relaxation_seconds=" << result.relaxation_seconds
              << " scheduler_seconds=" << result.scheduler_seconds
              << " checksum=0x" << std::hex << result.state_checksum << std::dec
              << " oracle=" << (result.oracle.performed ? "performed" : "skipped");
    if (result.oracle.performed) {
        std::cout << " oracle_pairs=" << result.oracle.pairs_checked
                  << " oracle_overlaps=" << result.oracle.overlapping_pairs
                  << " min_distance=" << result.oracle.minimum_distance;
    }
    std::cout << '\n';
    const Counters& counters = result.counters;
    std::cout << "COUNTERS"
              << " engine=" << engine_name(result.engine)
              << " steps=" << counters.compression_steps
              << " overlap_particle_scans=" << counters.overlap_particle_scans
              << " representatives=" << counters.representatives
              << " neighbor_lists=" << counters.neighbor_lists
              << " neighbor_visits=" << counters.neighbor_visits
              << " move_trials=" << counters.move_trials
              << " accepted_moves=" << counters.accepted_moves
              << " distance_checks=" << counters.distance_checks
              << " discovery_distance_checks=" << counters.discovery_distance_checks
              << " relaxation_distance_checks=" << counters.relaxation_distance_checks
              << " scheduler_distance_checks=" << counters.scheduler_distance_checks
              << " candidate_point_queries=" << counters.candidate_point_queries
              << " event_candidate_pairs=" << counters.event_candidate_pairs
              << " event_events_scheduled=" << counters.event_events_scheduled
              << " event_initial_events=" << counters.event_initial_events
              << " event_local_events=" << counters.event_local_events
              << " event_rebuild_events=" << counters.event_rebuild_events
              << " event_valid_events=" << counters.event_valid_events
              << " event_stale_events=" << counters.event_stale_events
              << " event_generation_bumps=" << counters.event_generation_bumps
              << " event_dirty_particles=" << counters.event_dirty_particles
              << " event_local_refreshes=" << counters.event_local_refreshes
              << " event_rebuilds=" << counters.event_rebuilds
              << " event_rebuild_dropped_events="
              << counters.event_rebuild_dropped_events
              << " event_peak_queued=" << counters.event_peak_queued
              << " event_queued_end=" << counters.event_queued_end
              << " sqrt_calls=" << counters.sqrt_calls
              << " temporary_vectors=" << counters.temporary_vectors
              << " cell_removals=" << counters.cell_removals
              << " cell_additions=" << counters.cell_additions
              << " radius_writes=" << counters.radius_writes
              << " anchor_writes=" << counters.anchor_writes
              << " rng_draws=" << counters.rng_draws << '\n';
}

void print_json_result(const RunResult& result,
                       const InitialConfiguration& initial,
                       const OracleResult& initial_oracle,
                       const Parameters& parameters,
                       const RunResult* baseline) {
    const bool validation_performed = initial_oracle.performed && result.oracle.performed;
    const double validation_seconds =
        validation_performed ? initial_oracle.seconds + result.oracle.seconds : 0.0;
    const double production_seconds = initial.stats.seconds + result.seconds;
    const double total_seconds = production_seconds + validation_seconds;
    const double packing_fraction =
        static_cast<double>(result.points.size()) * kPi * result.radius * result.radius /
        (result.box * result.box);
    const Counters& counters = result.counters;

    std::cout << std::setprecision(17) << '{'
              << "\"engine\":\"" << engine_name(result.engine) << "\","
              << "\"initializer\":\"" << initializer_name(parameters.initializer) << "\","
              << "\"n\":" << result.points.size() << ','
              << "\"seed\":" << parameters.seed << ','
              << "\"threads\":" << result.threads_used << ','
              << "\"timing_seconds\":{"
              << "\"initialization\":" << initial.stats.seconds << ','
              << "\"compression\":" << result.seconds << ','
              << "\"engine_setup\":" << result.setup_seconds << ','
              << "\"discovery\":" << result.discovery_seconds << ','
              << "\"relaxation\":" << result.relaxation_seconds << ','
              << "\"scheduler\":" << result.scheduler_seconds << ','
              << "\"production\":" << production_seconds << ','
              << "\"validation\":" << validation_seconds << ','
              << "\"total\":" << total_seconds << "},"
              << "\"state\":{"
              << "\"box\":" << result.box << ','
              << "\"radius\":" << result.radius << ','
              << "\"packing_fraction\":" << packing_fraction << ','
              << "\"checksum\":\"0x" << std::hex << result.state_checksum << std::dec << "\"},"
              << "\"valid\":";
    if (validation_performed) {
        std::cout << (result.oracle.overlapping_pairs == 0 ? "true" : "false");
    } else {
        std::cout << "null";
    }
    std::cout << ",\"oracle\":";
    if (validation_performed) {
        std::cout << '{'
                  << "\"pairs\":" << result.oracle.pairs_checked << ','
                  << "\"overlaps\":" << result.oracle.overlapping_pairs << ','
                  << "\"minimum_distance\":";
        if (std::isfinite(result.oracle.minimum_distance)) {
            std::cout << result.oracle.minimum_distance;
        } else {
            std::cout << "null";
        }
        std::cout << '}';
    } else {
        std::cout << "null";
    }
    std::cout << ",\"counters\":{"
              << "\"steps\":" << counters.compression_steps << ','
              << "\"overlap_particle_scans\":" << counters.overlap_particle_scans << ','
              << "\"representatives\":" << counters.representatives << ','
              << "\"neighbor_lists\":" << counters.neighbor_lists << ','
              << "\"neighbor_visits\":" << counters.neighbor_visits << ','
              << "\"move_trials\":" << counters.move_trials << ','
              << "\"accepted_moves\":" << counters.accepted_moves << ','
              << "\"distance_checks\":" << counters.distance_checks << ','
              << "\"discovery_distance_checks\":" << counters.discovery_distance_checks << ','
              << "\"relaxation_distance_checks\":" << counters.relaxation_distance_checks << ','
              << "\"scheduler_distance_checks\":" << counters.scheduler_distance_checks << ','
              << "\"candidate_point_queries\":" << counters.candidate_point_queries << ','
              << "\"event_candidate_pairs\":" << counters.event_candidate_pairs << ','
              << "\"event_events_scheduled\":" << counters.event_events_scheduled << ','
              << "\"event_initial_events\":" << counters.event_initial_events << ','
              << "\"event_local_events\":" << counters.event_local_events << ','
              << "\"event_rebuild_events\":" << counters.event_rebuild_events << ','
              << "\"event_valid_events\":" << counters.event_valid_events << ','
              << "\"event_stale_events\":" << counters.event_stale_events << ','
              << "\"event_generation_bumps\":" << counters.event_generation_bumps << ','
              << "\"event_dirty_particles\":" << counters.event_dirty_particles << ','
              << "\"event_local_refreshes\":" << counters.event_local_refreshes << ','
              << "\"event_rebuilds\":" << counters.event_rebuilds << ','
              << "\"event_rebuild_dropped_events\":"
              << counters.event_rebuild_dropped_events << ','
              << "\"event_peak_queued\":" << counters.event_peak_queued << ','
              << "\"event_queued_end\":" << counters.event_queued_end << ','
              << "\"sqrt_calls\":" << counters.sqrt_calls << ','
              << "\"temporary_vectors\":" << counters.temporary_vectors << ','
              << "\"cell_removals\":" << counters.cell_removals << ','
              << "\"cell_additions\":" << counters.cell_additions << ','
              << "\"radius_writes\":" << counters.radius_writes << ','
              << "\"anchor_writes\":" << counters.anchor_writes << ','
              << "\"rng_draws\":" << counters.rng_draws << '}';
    if (baseline != nullptr) {
        std::cout << ",\"comparison\":{"
                  << "\"baseline\":\"" << engine_name(baseline->engine) << "\","
                  << "\"speedup\":" << baseline->seconds / result.seconds << ','
                  << "\"bitwise_equal\":"
                  << (positions_bitwise_equal(*baseline, result) ? "true" : "false") << ','
                  << "\"max_coordinate_difference\":"
                  << maximum_coordinate_difference(*baseline, result) << '}';
    }
    std::cout << "}\n";
}

template <typename Integer>
Integer parse_integer(std::string_view text, std::string_view option) {
    Integer value{};
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto parsed = std::from_chars(begin, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::invalid_argument("invalid integer for " + std::string(option) + ": " +
                                    std::string(text));
    }
    return value;
}

double parse_double(std::string_view text, std::string_view option) {
    std::size_t consumed = 0;
    const std::string owned(text);
    const double value = std::stod(owned, &consumed);
    if (consumed != owned.size() || !std::isfinite(value)) {
        throw std::invalid_argument("invalid number for " + std::string(option) + ": " + owned);
    }
    return value;
}

void print_usage(std::ostream& output) {
    output
        << "Usage:\n"
        << "  dense_random run [options]\n"
        << "  dense_random self-test\n\n"
        << "Core options:\n"
        << "  --engine scan-legacy|scan-fast|scan-omp|event|all  (default event)\n"
        << "  --seed UINT64                              (default 42)\n"
        << "  --particles N, --n N                       (default 4096)\n"
        << "  --init lattice-mc|rsa                      (default lattice-mc)\n"
        << "  --pf-in X --pf-end X --radius-end X\n"
        << "  --mc-sweeps N --mc-step-scale X\n"
        << "  --rsa-attempts N                           attempts per particle\n"
        << "  --compression-a X --epsilon-floor X\n"
        << "  --max-trials N --max-steps N\n"
        << "  --threads N                                scan-omp; 0 uses runtime default\n"
        << "  --output PATH                              write final coordinates\n"
        << "  --no-output                                clear a preceding output path\n"
        << "  --skip-oracle                              omit O(N^2) validation for timing\n"
        << "  --json                                     one JSON line per engine\n";
}

Parameters parse_run_arguments(int argc, char** argv, int first_option) {
    Parameters parameters;
    for (int index = first_option; index < argc; ++index) {
        const std::string_view option(argv[index]);
        const auto take_value = [&]() -> std::string_view {
            if (++index >= argc) {
                throw std::invalid_argument("missing value for " + std::string(option));
            }
            return argv[index];
        };

        if (option == "--engine") {
            parameters.engine = std::string(take_value());
            if (parameters.engine != "all") {
                (void)parse_engine(parameters.engine);
            }
        } else if (option == "--seed") {
            parameters.seed = parse_integer<std::uint64_t>(take_value(), option);
        } else if (option == "--particles" || option == "--n") {
            parameters.particle_count = parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--init") {
            parameters.initializer = parse_initializer(take_value());
        } else if (option == "--pf-in") {
            parameters.initial_packing_fraction = parse_double(take_value(), option);
        } else if (option == "--pf-end") {
            parameters.final_packing_fraction = parse_double(take_value(), option);
        } else if (option == "--radius-end") {
            parameters.final_radius = parse_double(take_value(), option);
        } else if (option == "--mc-sweeps") {
            parameters.mc_sweeps = parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--mc-step-scale") {
            parameters.mc_step_scale = parse_double(take_value(), option);
        } else if (option == "--rsa-attempts") {
            parameters.rsa_attempts_per_particle =
                parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--compression-a") {
            parameters.compression_a = parse_double(take_value(), option);
        } else if (option == "--epsilon-floor") {
            parameters.epsilon_floor = parse_double(take_value(), option);
        } else if (option == "--max-trials") {
            parameters.max_trials_per_move =
                parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--max-steps") {
            parameters.max_compression_steps =
                parse_integer<std::size_t>(take_value(), option);
        } else if (option == "--threads") {
            parameters.threads = parse_integer<int>(take_value(), option);
        } else if (option == "--output") {
            parameters.output_path = std::string(take_value());
        } else if (option == "--no-output") {
            parameters.output_path.clear();
        } else if (option == "--skip-oracle") {
            parameters.skip_oracle = true;
        } else if (option == "--json") {
            parameters.json = true;
        } else if (option == "--help" || option == "-h") {
            print_usage(std::cout);
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + std::string(option));
        }
    }
    validate_parameters(parameters);
    return parameters;
}

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error("self-test failure: " + std::string(message));
    }
}

bool relaxation_counters_equal(const Counters& lhs, const Counters& rhs) {
    return lhs.compression_steps == rhs.compression_steps &&
           lhs.representatives == rhs.representatives &&
           lhs.neighbor_lists == rhs.neighbor_lists &&
           lhs.neighbor_visits == rhs.neighbor_visits &&
           lhs.move_trials == rhs.move_trials &&
           lhs.accepted_moves == rhs.accepted_moves &&
           lhs.relaxation_distance_checks == rhs.relaxation_distance_checks &&
           lhs.candidate_point_queries == rhs.candidate_point_queries &&
           lhs.cell_removals == rhs.cell_removals &&
           lhs.cell_additions == rhs.cell_additions &&
           lhs.anchor_writes == rhs.anchor_writes &&
           lhs.rng_draws == rhs.rng_draws;
}

int self_test() {
    const auto reference_wrap = [](double value, double box) {
        value -= box * std::floor(value / box);
        if (value >= box) {
            value = 0.0;
        }
        return value;
    };
    constexpr double wrap_box = 7.25;
    std::vector<double> wrap_values{
        0.0,
        -0.0,
        std::nextafter(0.0, -std::numeric_limits<double>::infinity()),
        std::nextafter(0.0, std::numeric_limits<double>::infinity()),
        wrap_box,
        -wrap_box,
        std::nextafter(wrap_box, 0.0),
        std::nextafter(wrap_box, std::numeric_limits<double>::infinity()),
        std::nextafter(-wrap_box, -std::numeric_limits<double>::infinity()),
        std::nextafter(-wrap_box, 0.0),
        1234.56789,
        -1234.56789,
    };
    for (int multiple = -12; multiple <= 12; ++multiple) {
        wrap_values.push_back(static_cast<double>(multiple) * wrap_box);
    }
    for (const double value : wrap_values) {
        require(std::bit_cast<std::uint64_t>(wrap_coordinate(value, wrap_box)) ==
                    std::bit_cast<std::uint64_t>(reference_wrap(value, wrap_box)),
                "wrap fast path differs from the floor reference");
    }

    Parameters parameters;
    parameters.particle_count = 36;
    parameters.seed = 424242;
    parameters.initial_packing_fraction = 0.30;
    parameters.final_packing_fraction = 0.36;
    parameters.final_radius = 0.5;
    parameters.compression_a = 100.0;
    parameters.epsilon_floor = 0.004;
    parameters.mc_sweeps = 3;
    parameters.mc_step_scale = 0.75;
    parameters.max_trials_per_move = 100000;
    parameters.threads = 4;
    validate_parameters(parameters);

    const InitialConfiguration initial = initialize(parameters);
    const OracleResult initial_oracle =
        final_oracle(initial.points, initial.radius, initial.box);
    require(initial_oracle.overlapping_pairs == 0, "lattice-MC initializer has overlaps");

    const RunResult legacy = run_engine(initial, parameters, Engine::scan_legacy);
    const RunResult fast = run_engine(initial, parameters, Engine::scan_fast);
    const RunResult omp = run_engine(initial, parameters, Engine::scan_omp);
    const RunResult event =
        run_engine(initial, parameters, Engine::event, true, false);
    const RunResult event_rebuild =
        run_engine(initial, parameters, Engine::event, true, true);
    const RunResult fast_repeat = run_engine(initial, parameters, Engine::scan_fast);

    require(legacy.oracle.overlapping_pairs == 0, "legacy final oracle found an overlap");
    require(fast.oracle.overlapping_pairs == 0, "fast final oracle found an overlap");
    require(omp.oracle.overlapping_pairs == 0, "OpenMP final oracle found an overlap");
    require(event.oracle.overlapping_pairs == 0, "event final oracle found an overlap");
    require(event_rebuild.oracle.overlapping_pairs == 0,
            "rebuilding event final oracle found an overlap");
    require(positions_bitwise_equal(legacy, fast),
            "legacy and fast positions are not bitwise identical");
    require(positions_bitwise_equal(fast, omp),
            "fast and OpenMP positions are not bitwise identical");
    require(positions_bitwise_equal(fast, event),
            "fast and event positions are not bitwise identical");
    require(positions_bitwise_equal(fast, event_rebuild),
            "fast and rebuilding-event positions are not bitwise identical");
    require(relaxation_counters_equal(fast.counters, event.counters),
            "fast and event RNG-sensitive counters differ");
    require(relaxation_counters_equal(fast.counters, event_rebuild.counters),
            "fast and rebuilding-event RNG-sensitive counters differ");
    require(fast.state_checksum == fast_repeat.state_checksum,
            "repeated fast run is not deterministic");
    require(legacy.counters.sqrt_calls > 0 && legacy.counters.temporary_vectors > 0,
            "legacy path did not exercise sqrt/allocation baseline");
    require(fast.counters.sqrt_calls > 0 &&
                fast.counters.sqrt_calls < legacy.counters.sqrt_calls &&
                fast.counters.temporary_vectors == 0,
            "fast path did not reduce guarded sqrt calls and temporary allocations");
    require(legacy.counters.anchor_writes ==
                legacy.counters.compression_steps * parameters.particle_count,
            "legacy did not refresh every anchor");
    require(fast.counters.anchor_writes <= legacy.counters.anchor_writes,
            "dirty-anchor optimization wrote more anchors than legacy");
    require(legacy.counters.cell_removals == legacy.counters.move_trials &&
                legacy.counters.cell_additions == legacy.counters.move_trials,
            "legacy path no longer mutates the cell list on every trial");
    require(fast.counters.cell_removals == fast.counters.accepted_moves &&
                fast.counters.cell_additions == fast.counters.accepted_moves,
            "fast path did not reduce cell mutations to accepted moves");
    require(fast.counters.candidate_point_queries == fast.counters.move_trials,
            "fast path did not query every candidate point directly");
    require(fast.counters.distance_checks ==
                fast.counters.discovery_distance_checks +
                    fast.counters.relaxation_distance_checks +
                    fast.counters.scheduler_distance_checks,
            "fast distance-check phase counters do not sum to the aggregate");
    require(event.counters.distance_checks ==
                event.counters.discovery_distance_checks +
                    event.counters.relaxation_distance_checks +
                    event.counters.scheduler_distance_checks,
            "event distance-check phase counters do not sum to the aggregate");
    require(event.counters.event_events_scheduled > 0 &&
                event.counters.event_queued_end == 0,
            "event path did not exercise and drain its calendar");
    require(event.counters.event_generation_bumps == event.counters.anchor_writes,
            "event generations and dirty-anchor updates diverged");
    require(event_rebuild.counters.event_rebuilds > 0 &&
                event_rebuild.counters.event_rebuild_events > 0,
            "forced event rebuild path was not exercised");

    const std::vector<double> strict_thresholds{1.0, 4.0, 9.0};
    require(first_strict_event_step(strict_thresholds, 4.0, 0) == 2,
            "exact tangency was scheduled as an overlap");
    require(first_strict_event_step(
                strict_thresholds,
                std::nextafter(4.0, -std::numeric_limits<double>::infinity()), 0) == 1,
            "value immediately below tangency was not scheduled at the contact step");
    require(first_strict_event_step(
                strict_thresholds,
                std::nextafter(4.0, std::numeric_limits<double>::infinity()), 0) == 2,
            "value immediately above tangency was scheduled too early");
    require(first_strict_event_step(strict_thresholds, 9.0, 0) ==
                strict_thresholds.size(),
            "final-step tangency incorrectly produced an event");

    const double contact_radius = 0x1.d391075c3a5f8p-2;
    const double contact_dx = 0x1.d37ac47146d6cp-1;
    const double contact_dy = 0x1.208d140f826dap-6;
    const double contact_d2 = contact_dx * contact_dx + contact_dy * contact_dy;
    const double contact_diameter = contact_radius + contact_radius;
    require(contact_d2 < contact_diameter * contact_diameter &&
                std::sqrt(contact_d2) == contact_diameter,
            "contact regression no longer exercises squared-predicate disagreement");
    std::uint64_t contact_sqrt_calls = 0;
    require(!strict_overlap_from_squared(contact_d2, contact_diameter,
                                         &contact_sqrt_calls) &&
                contact_sqrt_calls == 1,
            "guarded contact predicate differs from the legacy strict predicate");

    const double subnormal_diameter = 0x1.0000000000001p-537;
    const double subnormal_d2 = subnormal_diameter * subnormal_diameter;
    require(strict_overlap_from_squared(subnormal_d2, subnormal_diameter),
            "guarded contact predicate mishandled subnormal product rounding");
    require(!strict_overlap_from_squared(
                std::nextafter(contact_diameter * contact_diameter,
                               std::numeric_limits<double>::infinity()),
                contact_diameter),
            "guarded contact predicate accepted a distance above the squared guard");
    const double overflow_diameter =
        std::nextafter(std::sqrt(std::numeric_limits<double>::max()),
                       std::numeric_limits<double>::infinity());
    require(std::isinf(overflow_diameter * overflow_diameter) &&
                strict_overlap_from_squared(std::numeric_limits<double>::max(),
                                            overflow_diameter),
            "guarded contact predicate mishandled squared-threshold overflow");

    bool non_finite_oracle_rejected = false;
    try {
        (void)final_oracle(
            {{std::numeric_limits<double>::quiet_NaN(), 0.0}}, 0.5, 2.0);
    } catch (const std::invalid_argument&) {
        non_finite_oracle_rejected = true;
    }
    require(non_finite_oracle_rejected, "oracle accepted a non-finite coordinate");

    PeriodicCellList incomplete_cells(4.0, 1.0, 2);
    const std::vector<Point> incomplete_points{{0.5, 0.5}, {2.5, 2.5}};
    incomplete_cells.add(0, incomplete_points[0]);
    require(!incomplete_cells.validate(incomplete_points),
            "cell-list validation accepted a missing particle");
    bool invalid_cell_coordinate_rejected = false;
    try {
        incomplete_cells.add(
            1, {std::numeric_limits<double>::quiet_NaN(), 2.5});
    } catch (const std::invalid_argument&) {
        invalid_cell_coordinate_rejected = true;
    }
    require(invalid_cell_coordinate_rejected,
            "cell list accepted a non-finite coordinate");

    Parameters periodic_parameters = parameters;
    periodic_parameters.particle_count = 2;
    periodic_parameters.compression_a = 100.0;
    periodic_parameters.epsilon_floor = 0.002;
    periodic_parameters.max_compression_steps = 1000;
    ReproducibleRng periodic_rng(991);
    InitStats periodic_stats;
    const InitialConfiguration edge_initial(
        {{0.10, 5.0}, {9.15, 5.0}}, periodic_rng, 10.0, 0.45, periodic_stats);
    const RunResult edge_fast =
        run_engine(edge_initial, periodic_parameters, Engine::scan_fast);
    const RunResult edge_event =
        run_engine(edge_initial, periodic_parameters, Engine::event, true, true);
    require(positions_bitwise_equal(edge_fast, edge_event),
            "periodic-edge event trajectory differs from scan-fast");

    ReproducibleRng corner_rng(992);
    const InitialConfiguration corner_initial(
        {{0.10, 0.10}, {9.40, 9.40}}, corner_rng, 10.0, 0.45, periodic_stats);
    const RunResult corner_fast =
        run_engine(corner_initial, periodic_parameters, Engine::scan_fast);
    const RunResult corner_event =
        run_engine(corner_initial, periodic_parameters, Engine::event, true, true);
    require(positions_bitwise_equal(corner_fast, corner_event),
            "periodic-corner event trajectory differs from scan-fast");

    Parameters rsa_parameters = parameters;
    rsa_parameters.particle_count = 16;
    rsa_parameters.seed = 17;
    rsa_parameters.initial_packing_fraction = 0.10;
    rsa_parameters.final_packing_fraction = 0.10;
    rsa_parameters.initializer = Initializer::rsa;
    rsa_parameters.rsa_attempts_per_particle = 10000;
    const InitialConfiguration rsa = initialize(rsa_parameters);
    require(final_oracle(rsa.points, rsa.radius, rsa.box).overlapping_pairs == 0,
            "RSA initializer has overlaps");

    std::cout << "SELF_TEST PASS"
              << " checksum=0x" << std::hex << fast.state_checksum << std::dec
              << " steps=" << fast.counters.compression_steps
              << " legacy_seconds=" << legacy.seconds << " fast_seconds=" << fast.seconds
              << " omp_seconds=" << omp.seconds << " event_seconds=" << event.seconds
              << " event_rebuilds=" << event_rebuild.counters.event_rebuilds << '\n';
    return 0;
}

int run_command(const Parameters& parameters) {
    const InitialConfiguration initial = initialize(parameters);
    OracleResult initial_oracle;
    if (!parameters.skip_oracle) {
        initial_oracle = final_oracle(initial.points, initial.radius, initial.box);
    }
    if (initial_oracle.performed && initial_oracle.overlapping_pairs != 0) {
        throw std::runtime_error("initializer failed the independent O(N^2) oracle");
    }
    if (!parameters.json) {
        print_initialization(initial, parameters);
    }

    std::vector<RunResult> results;
    if (parameters.engine == "all") {
        results.push_back(run_engine(initial, parameters, Engine::scan_legacy));
        results.push_back(run_engine(initial, parameters, Engine::scan_fast));
        results.push_back(run_engine(initial, parameters, Engine::scan_omp));
        results.push_back(run_engine(initial, parameters, Engine::event));
    } else {
        results.push_back(run_engine(initial, parameters, parse_engine(parameters.engine)));
    }

    bool oracle_failure = false;
    for (std::size_t index = 0; index < results.size(); ++index) {
        const RunResult& result = results[index];
        if (parameters.json) {
            const RunResult* baseline =
                results.size() > 1 && index > 0 ? &results.front() : nullptr;
            print_json_result(result, initial, initial_oracle, parameters, baseline);
        } else {
            print_result(result, parameters);
        }
        oracle_failure = oracle_failure ||
                         (result.oracle.performed && result.oracle.overlapping_pairs != 0);
        if (!parameters.output_path.empty()) {
            std::string path = parameters.output_path;
            if (results.size() > 1) {
                path += "." + std::string(engine_name(result.engine));
            }
            write_configuration(result, parameters, path);
        }
    }

    if (results.size() > 1 && !parameters.json) {
        const RunResult& legacy = results[0];
        for (std::size_t index = 1; index < results.size(); ++index) {
            const RunResult& candidate = results[index];
            std::cout << std::setprecision(10) << "COMPARISON"
                      << " baseline=" << engine_name(legacy.engine)
                      << " candidate=" << engine_name(candidate.engine)
                      << " speedup=" << legacy.seconds / candidate.seconds
                      << " bitwise_equal="
                      << (positions_bitwise_equal(legacy, candidate) ? "yes" : "no")
                      << " max_coordinate_difference="
                      << maximum_coordinate_difference(legacy, candidate) << '\n';
        }
    }

    if (oracle_failure) {
        std::cerr << "ERROR: final O(N^2) oracle found overlapping pairs\n";
        return 3;
    }
    return 0;
}

}  // namespace dense_random

int main(int argc, char** argv) {
    try {
        if (argc >= 2) {
            const std::string_view command(argv[1]);
            if (command == "self-test" || command == "--self-test") {
                return dense_random::self_test();
            }
            if (command == "--help" || command == "-h" || command == "help") {
                dense_random::print_usage(std::cout);
                return 0;
            }
            if (command == "run") {
                return dense_random::run_command(
                    dense_random::parse_run_arguments(argc, argv, 2));
            }
        }
        return dense_random::run_command(dense_random::parse_run_arguments(argc, argv, 1));
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}
