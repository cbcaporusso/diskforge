#!/usr/bin/env python3
"""Render DiskForge's lattice-MC creation and de-overlap process as a GIF.

The visualizer mirrors the deterministic scan-fast trajectory in the C++
implementation.  When the release executable is present, the final Python
coordinates are checked bit-for-bit against its coordinate output before the
GIF is written.
"""

from __future__ import annotations

import argparse
import math
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


MASK64 = (1 << 64) - 1
OVERLAP_PLAYBACK_RATE = 0.85


class Mt19937_64:
    """Small, exact implementation of C++ ``std::mt19937_64``."""

    def __init__(self, seed: int) -> None:
        self.state = [0] * 312
        self.state[0] = seed & MASK64
        for index in range(1, 312):
            previous = self.state[index - 1]
            self.state[index] = (
                6364136223846793005 * (previous ^ (previous >> 62)) + index
            ) & MASK64
        self.position = 312

    def raw(self) -> int:
        if self.position >= 312:
            self._twist()
        value = self.state[self.position]
        self.position += 1
        value ^= (value >> 29) & 0x5555555555555555
        value ^= (value << 17) & 0x71D67FFFEDA60000
        value ^= (value << 37) & 0xFFF7EEE000000000
        value ^= value >> 43
        return value & MASK64

    def _twist(self) -> None:
        for index in range(312):
            joined = (self.state[index] & 0xFFFFFFFF80000000) | (
                self.state[(index + 1) % 312] & 0x7FFFFFFF
            )
            twisted = joined >> 1
            if joined & 1:
                twisted ^= 0xB5026F5AA96619E9
            self.state[index] = self.state[(index + 156) % 312] ^ twisted
        self.position = 0

    def unit(self) -> float:
        return float(self.raw() >> 11) * float.fromhex("0x1.0p-53")

    def symmetric_pair(self, extent: float) -> tuple[float, float]:
        return (
            (2.0 * self.unit() - 1.0) * extent,
            (2.0 * self.unit() - 1.0) * extent,
        )

    def index(self, bound: int) -> int:
        threshold = ((-bound) & MASK64) % bound
        value = self.raw()
        while value < threshold:
            value = self.raw()
        return value % bound


def wrap_coordinate(value: float, box: float) -> float:
    if value == 0.0:
        return 0.0
    original = value
    if value < 0.0:
        value += box
        if 0.0 <= value < box:
            return value
    elif value >= box:
        value -= box
        if 0.0 <= value < box:
            return value
    else:
        return value
    value = original - box * math.floor(original / box)
    return 0.0 if value >= box else value


def squared_distance(
    left: tuple[float, float], right: tuple[float, float], box: float
) -> float:
    dx = left[0] - right[0]
    dy = left[1] - right[1]
    half_box = 0.5 * box
    if dx > half_box:
        dx -= box
    elif dx < -half_box:
        dx += box
    if dy > half_box:
        dy -= box
    elif dy < -half_box:
        dy += box
    return dx * dx + dy * dy


class CellList:
    def __init__(self, box: float, cutoff: float, particles: int) -> None:
        self.box = box
        self.axis = max(1, math.floor(box / cutoff))
        self.cell_size = box / self.axis
        self.members: list[list[int]] = [[] for _ in range(self.axis**2)]
        self.particle_cell = [-1] * particles
        self.particle_slot = [0] * particles
        self.neighbor_cells = [self._neighbor_cells(cell) for cell in range(self.axis**2)]

    def _neighbor_cells(self, center: int) -> list[int]:
        center_x = center % self.axis
        center_y = center // self.axis
        result: list[int] = []
        for offset_y in (-1, 0, 1):
            for offset_x in (-1, 0, 1):
                x = (center_x + offset_x + self.axis) % self.axis
                y = (center_y + offset_y + self.axis) % self.axis
                candidate = y * self.axis + x
                if candidate not in result:
                    result.append(candidate)
        return result

    def cell_for(self, point: tuple[float, float]) -> int:
        x = min(self.axis - 1, max(0, int(point[0] / self.cell_size)))
        y = min(self.axis - 1, max(0, int(point[1] / self.cell_size)))
        return y * self.axis + x

    def add(self, particle: int, point: tuple[float, float]) -> None:
        cell = self.cell_for(point)
        self.particle_cell[particle] = cell
        self.particle_slot[particle] = len(self.members[cell])
        self.members[cell].append(particle)

    def remove(self, particle: int) -> None:
        cell = self.particle_cell[particle]
        slot = self.particle_slot[particle]
        occupants = self.members[cell]
        last = occupants[-1]
        occupants[slot] = last
        self.particle_slot[last] = slot
        occupants.pop()
        self.particle_cell[particle] = -1

    def gather_cell_neighbors(self, cell: int) -> list[int]:
        return [
            particle
            for neighbor_cell in self.neighbor_cells[cell]
            for particle in self.members[neighbor_cell]
        ]

    def gather_neighbors(self, particle: int) -> list[int]:
        return self.gather_cell_neighbors(self.particle_cell[particle])

    def unordered_pairs(self):
        for cell, occupants in enumerate(self.members):
            for first in range(len(occupants)):
                for second in range(first + 1, len(occupants)):
                    yield occupants[first], occupants[second]
            for neighbor_cell in self.neighbor_cells[cell]:
                if neighbor_cell <= cell:
                    continue
                for particle in occupants:
                    for neighbor in self.members[neighbor_cell]:
                        yield particle, neighbor


@dataclass
class Frame:
    points: list[tuple[float, float]]
    radius: float
    stage: str
    detail: str
    progress: float
    visible: int | None = None
    overlaps: set[int] = field(default_factory=set)
    overlap_pairs: list[tuple[int, int]] = field(default_factory=list)
    moved: set[int] = field(default_factory=set)
    duration: int = 90


@dataclass(frozen=True)
class Parameters:
    particles: int = 256
    seed: int = 42
    pf_in: float = 0.30
    pf_end: float = 0.58
    final_radius: float = 0.5
    mc_sweeps: int = 3
    mc_step_scale: float = 1.0
    compression_a: float = 80.0
    epsilon_floor: float = 0.003
    max_trials: int = 1_000_000


def has_overlap(
    point: tuple[float, float],
    neighbors: list[int],
    points: list[tuple[float, float]],
    diameter: float,
    box: float,
    skip: int | None = None,
) -> bool:
    for neighbor in neighbors:
        if neighbor == skip:
            continue
        if math.sqrt(squared_distance(point, points[neighbor], box)) < diameter:
            return True
    return False


def discover_overlaps(
    points: list[tuple[float, float]], cells: CellList, radius: float, box: float
) -> list[int]:
    return discover_overlap_state(points, cells, radius, box)[0]


def discover_overlap_state(
    points: list[tuple[float, float]], cells: CellList, radius: float, box: float
) -> tuple[list[int], list[tuple[int, int]]]:
    flags = [False] * len(points)
    pairs: list[tuple[int, int]] = []
    diameter = radius + radius
    for first, second in cells.unordered_pairs():
        if math.sqrt(squared_distance(points[first], points[second], box)) < diameter:
            flags[first] = True
            flags[second] = True
            pairs.append((first, second))
    representatives = [index for index, overlap in enumerate(flags) if overlap]
    return representatives, pairs


def simulate(parameters: Parameters) -> tuple[list[Frame], float, list[tuple[float, float]]]:
    count = parameters.particles
    box = math.sqrt(
        math.pi * count * parameters.final_radius**2 / parameters.pf_end
    )
    radius = min(
        math.sqrt(parameters.pf_in * box * box / (count * math.pi)),
        parameters.final_radius,
    )
    columns = math.ceil(math.sqrt(count))
    rows = (count + columns - 1) // columns
    spacing_x = box / columns
    spacing_y = box / rows
    points = [
        (spacing_x * (particle % columns + 0.5), spacing_y * (particle // columns + 0.5))
        for particle in range(count)
    ]
    frames: list[Frame] = []

    placement_stride = max(1, count // 16)
    for visible in range(placement_stride, count + placement_stride, placement_stride):
        shown = min(count, visible)
        frames.append(
            Frame(
                points.copy(), radius, "1 · CREATE", "near-square seed lattice",
                0.10 * shown / count, visible=shown, duration=110,
            )
        )

    cells = CellList(box, 2.0 * parameters.final_radius, count)
    for particle, point in enumerate(points):
        cells.add(particle, point)
    rng = Mt19937_64(parameters.seed)
    visit_order = list(range(count))
    accepted_total = 0
    trials_total = 0
    capture_stride = max(1, count // 6)
    move_extent = parameters.mc_step_scale * radius
    for sweep in range(parameters.mc_sweeps):
        for remaining in range(len(visit_order), 1, -1):
            other = rng.index(remaining)
            visit_order[remaining - 1], visit_order[other] = (
                visit_order[other], visit_order[remaining - 1]
            )
        recent_moves: set[int] = set()
        for visit, particle in enumerate(visit_order, start=1):
            trials_total += 1
            previous = points[particle]
            cells.remove(particle)
            dx, dy = rng.symmetric_pair(move_extent)
            candidate = (
                wrap_coordinate(previous[0] + dx, box),
                wrap_coordinate(previous[1] + dy, box),
            )
            cells.add(particle, candidate)
            if has_overlap(
                candidate, cells.gather_neighbors(particle), points, 2.0 * radius,
                box, skip=particle,
            ):
                cells.remove(particle)
                points[particle] = previous
                cells.add(particle, previous)
            else:
                points[particle] = candidate
                accepted_total += 1
                recent_moves.add(particle)
            if visit % capture_stride == 0 or visit == count:
                frames.append(
                    Frame(
                        points.copy(), radius, "2 · RANDOMIZE",
                        f"initial MC sweep {sweep + 1}/{parameters.mc_sweeps}  ·  "
                        f"accepted {accepted_total}/{trials_total}",
                        0.10 + 0.20 * (sweep + visit / count) / parameters.mc_sweeps,
                        moved=recent_moves.copy(), duration=75,
                    )
                )
                recent_moves.clear()

    frames.append(
        Frame(
            points.copy(), radius, "3 · INITIAL STATE", "overlap-free at initial radius",
            0.30, duration=650,
        )
    )

    # run_engine constructs a fresh linked-cell list from the initialized
    # coordinates in particle-index order; do the same before compression.
    cells = CellList(box, 2.0 * parameters.final_radius, count)
    for particle, point in enumerate(points):
        cells.add(particle, point)

    anchors = points.copy()
    compression_steps: list[tuple[float, list[int], set[int], int]] = []
    total_trials = 0
    while radius < parameters.final_radius:
        increment = (
            1.0 / (parameters.compression_a * radius)
            - 1.0 / (parameters.compression_a * parameters.final_radius)
            + parameters.epsilon_floor
        )
        radius = min(parameters.final_radius, radius + increment)
        representatives, overlap_pairs = discover_overlap_state(
            points, cells, radius, box
        )
        detected_points = points.copy()
        overlap_set = set(representatives)
        moved: set[int] = set()
        dirty: list[int] = []
        dirty_flags = [False] * count
        for representative in representatives:
            neighbors = cells.gather_neighbors(representative)
            for particle in neighbors:
                if not dirty_flags[particle]:
                    dirty_flags[particle] = True
                    dirty.append(particle)
                previous = points[particle]
                cells.remove(particle)
                accepted = False
                for _ in range(parameters.max_trials):
                    total_trials += 1
                    dx, dy = rng.symmetric_pair(2.0 * radius)
                    candidate = (
                        wrap_coordinate(anchors[particle][0] + dx, box),
                        wrap_coordinate(anchors[particle][1] + dy, box),
                    )
                    candidate_neighbors = cells.gather_cell_neighbors(cells.cell_for(candidate))
                    if not has_overlap(
                        candidate, candidate_neighbors, points, 2.0 * radius, box
                    ):
                        points[particle] = candidate
                        cells.add(particle, candidate)
                        moved.add(particle)
                        accepted = True
                        break
                if not accepted:
                    points[particle] = previous
                    cells.add(particle, previous)
                    raise RuntimeError(f"relocation cap exhausted for particle {particle}")
        for particle in dirty:
            anchors[particle] = points[particle]
        if discover_overlaps(points, cells, radius, box):
            raise RuntimeError("de-overlap stage left an overlapping pair")
        compression_steps.append((radius, representatives, moved, total_trials))

        fraction = count * math.pi * radius * radius / (box * box)
        progress = 0.30 + 0.68 * (
            (fraction - parameters.pf_in) / (parameters.pf_end - parameters.pf_in)
        )
        if representatives:
            frames.append(
                Frame(
                    detected_points, radius, "4 · DETECT",
                    f"compression step {len(compression_steps)}  ·  "
                    f"{len(overlap_pairs)} overlapping pairs",
                    progress, overlaps=overlap_set,
                    overlap_pairs=overlap_pairs,
                    duration=round(240 / OVERLAP_PLAYBACK_RATE),
                )
            )
        frames.append(
            Frame(
                points.copy(), radius,
                "5 · DE-OVERLAP" if representatives else "4 · COMPRESS",
                (
                    f"relocated {len(moved)} disks  ·  overlap-free"
                    if representatives else "radius increased  ·  no overlap triggered"
                ),
                progress,
                moved=moved,
                duration=(
                    round(105 / OVERLAP_PLAYBACK_RATE)
                    if representatives else 105
                ),
            )
        )

    frames.append(
        Frame(
            points.copy(), radius, "6 · COMPLETE",
            f"packing fraction {parameters.pf_end:.2f}  ·  all overlaps resolved",
            1.0, duration=1300,
        )
    )
    return frames, box, points


def font(size: int, bold: bool = False, serif: bool = False, mono: bool = False):
    if mono:
        name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    elif serif:
        name = "DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf"
    else:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def render_frame(
    frame: Frame,
    box: float,
    parameters: Parameters,
) -> Image.Image:
    width, height = 1000, 1080
    paper = "#07131d"
    ink = "#edf3f6"
    muted = "#94a5b1"
    grid = "#263b48"
    blue = "#55a6d9"
    orange = "#f2a65a"
    red = "#ff5d5d"
    pale_red = "#d97070"

    image = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(image)
    phase_font = font(19, bold=True)
    detail_font = font(18, serif=True)
    body_font = font(16)
    small_font = font(13)
    mono_bold = font(15, bold=True, mono=True)

    phases = {
        "1 · CREATE": "LATTICE PLACEMENT",
        "2 · RANDOMIZE": "INITIAL RANDOMIZATION (MC)",
        "3 · INITIAL STATE": "INITIAL STATE",
        "4 · DETECT": "OVERLAP DETECTION",
        "4 · COMPRESS": "COMPRESSION",
        "5 · DE-OVERLAP": "DE-OVERLAP",
        "6 · COMPLETE": "FINAL STATE",
    }

    left, top, size = 85, 35, 830
    scale = size / box
    simulation = Image.new("RGB", (size, size), "#0b1b26")
    simulation_draw = ImageDraw.Draw(simulation)
    for fraction in (0.25, 0.50, 0.75):
        coordinate = round(size * fraction)
        simulation_draw.line((coordinate, 0, coordinate, size), fill=grid, width=1)
        simulation_draw.line((0, coordinate, size, coordinate), fill=grid, width=1)

    visible = len(frame.points) if frame.visible is None else frame.visible
    radius_px = frame.radius * scale

    # Short red center-to-center segments expose real overlapping pairs.  Pairs
    # crossing a periodic seam are represented by the enlarged endpoint halos.
    for first, second in frame.overlap_pairs:
        first_point = frame.points[first]
        second_point = frame.points[second]
        dx = second_point[0] - first_point[0]
        dy = second_point[1] - first_point[1]
        if abs(dx) <= box / 2.0 and abs(dy) <= box / 2.0:
            x1 = first_point[0] * scale
            y1 = size - first_point[1] * scale
            x2 = second_point[0] * scale
            y2 = size - second_point[1] * scale
            simulation_draw.line((x1, y1, x2, y2), fill=red, width=4)

    for particle, point in enumerate(frame.points[:visible]):
        color = blue
        if particle in frame.overlaps:
            color = pale_red
        elif particle in frame.moved:
            color = orange
        x = point[0] * scale
        y = size - point[1] * scale
        for offset_x in (-size, 0, size):
            for offset_y in (-size, 0, size):
                cx = x + offset_x
                cy = y + offset_y
                halo_px = 1.52 * radius_px if particle in frame.overlaps else radius_px
                if (
                    cx + halo_px < 0 or cx - halo_px > size
                    or cy + halo_px < 0 or cy - halo_px > size
                ):
                    continue
                if particle in frame.overlaps:
                    simulation_draw.ellipse(
                        (cx - halo_px, cy - halo_px, cx + halo_px, cy + halo_px),
                        outline=red,
                        width=4,
                    )
                simulation_draw.ellipse(
                    (cx - radius_px, cy - radius_px, cx + radius_px, cy + radius_px),
                    fill=color,
                    outline="#dce7ec",
                    width=1,
                )

    image.paste(simulation, (left, top))
    draw.rectangle((left, top, left + size, top + size), outline=ink, width=2)

    tick_font = font(12)
    for fraction in (0.0, 0.25, 0.50, 0.75, 1.0):
        position = round(size * fraction)
        value = box * fraction
        label = f"{value:.1f}"
        label_width = draw.textbbox((0, 0), label, font=tick_font)[2]
        draw.line((left + position, top + size, left + position, top + size + 6), fill=ink, width=1)
        draw.text(
            (left + position - label_width / 2, top + size + 9),
            label,
            fill=muted,
            font=tick_font,
        )
        y_position = top + size - position
        draw.line((left - 6, y_position, left, y_position), fill=ink, width=1)
        draw.text((left - 42, y_position - 8), label, fill=muted, font=tick_font)
    draw.text((left + size / 2 - 18, top + size + 34), "x / σ", fill=ink, font=body_font)
    draw.text((left - 70, top + size / 2 - 12), "y / σ", fill=ink, font=body_font)

    footer_top = 938
    footer_left = 85
    footer_right = 915
    draw.line((footer_left, footer_top, footer_right, footer_top), fill="#415461", width=1)
    phase = phases[frame.stage]
    draw.text((footer_left, footer_top + 15), phase, fill=ink, font=phase_font)

    packing_fraction = len(frame.points) * math.pi * frame.radius**2 / box**2
    visible_text = (
        f"N = {visible}/{len(frame.points)}"
        if visible != len(frame.points)
        else f"N = {len(frame.points)}"
    )
    radius_ratio = frame.radius / parameters.final_radius
    stats = (
        f"{visible_text}    φ = {packing_fraction:.4f}    "
        f"R = {frame.radius:.4f}    R/Rf = {radius_ratio:.4f}"
    )
    stats_width = draw.textbbox((0, 0), stats, font=mono_bold)[2]
    draw.text((footer_right - stats_width, footer_top + 18), stats, fill=ink, font=mono_bold)

    draw.text((footer_left, footer_top + 52), frame.detail, fill=ink, font=detail_font)
    initial_radius = min(
        math.sqrt(
            parameters.pf_in * box * box
            / (parameters.particles * math.pi)
        ),
        parameters.final_radius,
    )
    radius_fraction = (
        (frame.radius - initial_radius)
        / (parameters.final_radius - initial_radius)
    )
    line_y = footer_top + 102
    line_left = footer_left
    line_right = footer_right
    marker_x = line_left + (line_right - line_left) * max(0.0, min(1.0, radius_fraction))
    draw.line((line_left, line_y, line_right, line_y), fill="#354955", width=5)
    draw.line((line_left, line_y, marker_x, line_y), fill=blue, width=5)
    draw.ellipse((marker_x - 7, line_y - 7, marker_x + 7, line_y + 7), fill=blue, outline=ink)
    draw.text(
        (line_left, line_y + 12),
        f"Ri = {initial_radius:.4f}",
        fill=muted,
        font=small_font,
    )
    final_label = f"Rf = {parameters.final_radius:.4f}"
    final_width = draw.textbbox((0, 0), final_label, font=small_font)[2]
    draw.text((line_right - final_width, line_y + 12), final_label, fill=muted, font=small_font)
    radius_label = f"R = {frame.radius:.4f}"
    radius_width = draw.textbbox((0, 0), radius_label, font=small_font)[2]
    radius_label_x = max(
        line_left,
        min(line_right - radius_width, marker_x - radius_width / 2),
    )
    draw.text((radius_label_x, line_y - 25), radius_label, fill=blue, font=small_font)

    return image


def bit_pattern(value: float) -> bytes:
    return struct.pack("=d", value)


def verify_with_binary(
    binary: Path, parameters: Parameters, expected: list[tuple[float, float]]
) -> None:
    with tempfile.TemporaryDirectory(prefix="diskforge-gif-") as directory:
        output = Path(directory) / "configuration.txt"
        command = [
            str(binary.resolve()), "run", "--engine", "scan-fast",
            "--particles", str(parameters.particles), "--seed", str(parameters.seed),
            "--pf-in", str(parameters.pf_in), "--pf-end", str(parameters.pf_end),
            "--radius-end", str(parameters.final_radius),
            "--mc-sweeps", str(parameters.mc_sweeps),
            "--mc-step-scale", str(parameters.mc_step_scale),
            "--compression-a", str(parameters.compression_a),
            "--epsilon-floor", str(parameters.epsilon_floor),
            "--max-trials", str(parameters.max_trials), "--skip-oracle",
            "--no-manifest", "--output", str(output),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        actual: list[tuple[float, float]] = []
        for line in output.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                fields = line.split()
                actual.append((float(fields[1]), float(fields[2])))
        if len(actual) != len(expected):
            raise RuntimeError("C++ verification produced a different particle count")
        for particle, (python_point, cpp_point) in enumerate(zip(expected, actual)):
            if any(
                bit_pattern(python_value) != bit_pattern(cpp_value)
                for python_value, cpp_value in zip(python_point, cpp_point)
            ):
                delta = max(abs(a - b) for a, b in zip(python_point, cpp_point))
                raise RuntimeError(
                    f"Python/C++ trajectory mismatch at particle {particle} (delta={delta:.3e})"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path("docs/assets/diskforge_creation_process.gif"),
    )
    parser.add_argument("--binary", type=Path, default=Path("./diskforge"))
    parser.add_argument("--no-verify", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    parameters = Parameters()
    frames, box, final_points = simulate(parameters)
    verification = "verification skipped"
    if not args.no_verify:
        if not args.binary.is_file():
            raise SystemExit(f"verification binary not found: {args.binary}; run make release")
        verify_with_binary(args.binary, parameters, final_points)
        verification = "final state verified against C++"

    images = [
        render_frame(frame, box, parameters)
        for frame in frames
    ]
    durations = [frame.duration for frame in frames]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        args.output,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=True,
    )
    print(
        f"wrote {args.output} ({len(frames)} frames; "
        f"{verification})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
