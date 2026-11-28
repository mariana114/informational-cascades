"""Create print-ready figures from the experiment CSV."""

import csv
import math
import statistics
import argparse
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


TOPOLOGIES = ("erdos_renyi", "watts_strogatz", "barabasi_albert")
LABELS = {
    "erdos_renyi": "Ердеша—Реньї",
    "watts_strogatz": "Воттса—Строгаца",
    "barabasi_albert": "Барабаші—Альберта",
}
COLORS = {
    "erdos_renyi": "#0072B2",
    "watts_strogatz": "#D55E00",
    "barabasi_albert": "#009E73",
}
PROBABILITIES = (0.1, 0.2, 0.3)


def _font(size: int, bold: bool = False):
    path = Path(r"C:\Windows\Fonts") / ("arialbd.ttf" if bold else "arial.ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def _centered(draw, center_x, y, text, font, fill="#202124"):
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((center_x - (box[2] - box[0]) / 2, y), text, font=font, fill=fill)


def _read_groups(csv_path: Path):
    fractions = defaultdict(list)
    rounds = defaultdict(list)
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            model = row["model"]
            topology = row["topology"]
            vertices = int(row["vertices"])
            if model == "IC":
                probability = float(row["ic_probability"])
                fractions[(topology, vertices, probability)].append(float(row["active_fraction"]))
                rounds[(model, topology, vertices, probability)].append(float(row["rounds"]))
            else:
                rounds[(model, topology, vertices, None)].append(float(row["rounds"]))
    return fractions, rounds


def _draw_round_comparison(groups, output: Path):
    """Compare cascade depth for IC probabilities and LT by size/topology."""
    width, height = 2400, 1120
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(42, True)
    subtitle_font = _font(25)
    panel_font = _font(31, True)
    label_font = _font(25)
    tick_font = _font(23)
    legend_font = _font(24)

    _centered(draw, width // 2, 18, "Глибина каскаду за моделом і топологією", title_font)
    _centered(draw, width // 2, 72, "Середня кількість раундів ± стандартне відхилення, 50 запусків", subtitle_font, "#555555")

    left, right, gap = 150, 70, 65
    panel_width = (width - left - right - 2 * gap) // 3
    plot_top, plot_bottom = 270, 890
    plot_height = plot_bottom - plot_top
    plot_left_pad, plot_right_pad = 80, 25
    plot_width = panel_width - plot_left_pad - plot_right_pad
    positions = [round(i * plot_width / 3) for i in range(4)]
    categories = ("0.1", "0.2", "0.3", "LT")

    # Color identifies topology; the last x category is the LT model.
    legend_y = 135
    legend_width = 500
    start_x = (width - 3 * legend_width) // 2
    for i, topology in enumerate(TOPOLOGIES):
        x = start_x + i * legend_width
        color = COLORS[topology]
        draw.line((x, legend_y + 15, x + 48, legend_y + 15), fill=color, width=6)
        draw.ellipse((x + 18, legend_y + 7, x + 34, legend_y + 23), fill=color)
        draw.text((x + 62, legend_y - 3), LABELS[topology], font=legend_font, fill="#202124")
    draw.polygon([(1945, legend_y + 5), (1955, legend_y + 15), (1945, legend_y + 25), (1935, legend_y + 15)], fill="#202124")
    draw.text((1965, legend_y - 3), "LT", font=legend_font, fill="#202124")

    label = Image.new("RGBA", (plot_height, 48), (255, 255, 255, 0))
    ImageDraw.Draw(label).text((0, 0), "Кількість раундів", font=label_font, fill="#202124")
    label = label.rotate(90, expand=True)
    image.paste(label, (10, plot_top + (plot_height - label.height) // 2), label)

    for panel, n in enumerate((100, 300, 600)):
        panel_x = left + panel * (panel_width + gap)
        x0 = panel_x + plot_left_pad
        x1 = x0 + plot_width
        values_for_size = [
            value
            for (model, _topology, size, _probability), values in groups.items()
            if size == n
            for value in values
        ]
        ymax = max(5, int(math.ceil(max(values_for_size) / 5) * 5))
        _centered(draw, panel_x + panel_width // 2, 205, f"n = {n}", panel_font)

        ticks = list(range(0, ymax + 1, max(1, ymax // 5)))
        if ticks[-1] != ymax:
            ticks.append(ymax)
        for tick in ticks:
            y = plot_bottom - round((tick / ymax) * plot_height)
            draw.line((x0, y, x1, y), fill="#D9DEE5", width=2)
            box = draw.textbbox((0, 0), str(tick), font=tick_font)
            draw.text((x0 - (box[2] - box[0]) - 14, y - 15), str(tick), font=tick_font, fill="#40464D")
        draw.line((x0, plot_top, x0, plot_bottom), fill="#343A40", width=3)
        draw.line((x0, plot_bottom, x1, plot_bottom), fill="#343A40", width=3)

        for x, category in zip((x0 + p for p in positions), categories):
            draw.line((x, plot_bottom, x, plot_bottom + 8), fill="#343A40", width=2)
            _centered(draw, x, plot_bottom + 15, category, tick_font)

        for topology in TOPOLOGIES:
            color = COLORS[topology]
            ic_points = []
            for probability_index, probability in enumerate(PROBABILITIES):
                vals = groups[("IC", topology, n, probability)]
                mean = statistics.mean(vals)
                sd = statistics.stdev(vals)
                x = x0 + positions[probability_index]
                y_mean = plot_bottom - round((mean / ymax) * plot_height)
                y_low = plot_bottom - round((max(0, mean - sd) / ymax) * plot_height)
                y_high = plot_bottom - round((min(ymax, mean + sd) / ymax) * plot_height)
                draw.line((x, y_high, x, y_low), fill=color, width=3)
                draw.line((x - 8, y_high, x + 8, y_high), fill=color, width=3)
                draw.line((x - 8, y_low, x + 8, y_low), fill=color, width=3)
                ic_points.append((x, y_mean))
            draw.line(ic_points, fill=color, width=5)
            for x, y in ic_points:
                draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline="white", width=2)

            vals = groups[("LT", topology, n, None)]
            mean = statistics.mean(vals)
            sd = statistics.stdev(vals)
            x = x0 + positions[3]
            y_mean = plot_bottom - round((mean / ymax) * plot_height)
            y_low = plot_bottom - round((max(0, mean - sd) / ymax) * plot_height)
            y_high = plot_bottom - round((min(ymax, mean + sd) / ymax) * plot_height)
            draw.line((x, y_high, x, y_low), fill=color, width=3)
            draw.line((x - 8, y_high, x + 8, y_high), fill=color, width=3)
            draw.line((x - 8, y_low, x + 8, y_low), fill=color, width=3)
            draw.polygon([(x, y_mean - 10), (x + 10, y_mean), (x, y_mean + 10), (x - 10, y_mean)], fill=color, outline="white")

    _centered(draw, width // 2, 985, "p для IC; остання категорія показує модель LT", label_font)
    image.save(output, dpi=(300, 300), optimize=True)


def _draw_figure(groups, metric, output: Path, title: str, y_label: str, limits):
    width, height = 2400, 1120
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(44, True)
    subtitle_font = _font(27)
    panel_font = _font(31, True)
    label_font = _font(27)
    tick_font = _font(24)
    legend_font = _font(25)

    _centered(draw, width // 2, 22, title, title_font)
    _centered(draw, width // 2, 80, "Середнє ± стандартне відхилення, 50 запусків", subtitle_font, "#555555")

    left, right, gap = 150, 70, 65
    panel_width = (width - left - right - 2 * gap) // 3
    plot_top, plot_bottom = 290, 900
    plot_height = plot_bottom - plot_top
    plot_left_pad, plot_right_pad = 85, 28
    plot_width = panel_width - plot_left_pad - plot_right_pad

    # Legend is shared by all three panels.
    legend_y = 155
    legend_width = 500
    start_x = (width - 3 * legend_width) // 2
    for i, topology in enumerate(TOPOLOGIES):
        x = start_x + i * legend_width
        color = COLORS[topology]
        draw.line((x, legend_y + 16, x + 48, legend_y + 16), fill=color, width=6)
        draw.ellipse((x + 18, legend_y + 8, x + 34, legend_y + 24), fill=color)
        draw.text((x + 62, legend_y - 2), LABELS[topology], font=legend_font, fill="#202124")

    # Rotated shared y-axis label.
    label = Image.new("RGBA", (plot_height, 50), (255, 255, 255, 0))
    ImageDraw.Draw(label).text((0, 0), y_label, font=label_font, fill="#202124")
    label = label.rotate(90, expand=True)
    image.paste(label, (12, plot_top + (plot_height - label.height) // 2), label)

    for panel, n in enumerate((100, 300, 600)):
        panel_x = left + panel * (panel_width + gap)
        x0 = panel_x + plot_left_pad
        x1 = x0 + plot_width
        ymax = limits(n, groups)
        _centered(draw, panel_x + panel_width // 2, 220, f"n = {n}", panel_font)

        if metric == "fraction":
            ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        else:
            step = 5 if ymax <= 30 else 10
            ticks = list(range(0, int(ymax), step))
            if not ticks or ticks[-1] != ymax:
                ticks.append(ymax)

        for tick in ticks:
            y = plot_bottom - round((tick / ymax) * plot_height)
            draw.line((x0, y, x1, y), fill="#D9DEE5", width=2)
            text = f"{tick:.1f}" if metric == "fraction" else str(tick)
            box = draw.textbbox((0, 0), text, font=tick_font)
            draw.text((x0 - (box[2] - box[0]) - 16, y - 16), text, font=tick_font, fill="#40464D")

        draw.line((x0, plot_top, x0, plot_bottom), fill="#343A40", width=3)
        draw.line((x0, plot_bottom, x1, plot_bottom), fill="#343A40", width=3)

        positions = [x0 + round(i * plot_width / 2) for i in range(3)]
        for x, probability in zip(positions, PROBABILITIES):
            draw.line((x, plot_bottom, x, plot_bottom + 8), fill="#343A40", width=2)
            _centered(draw, x, plot_bottom + 16, f"{probability:.1f}", tick_font)

        for topology in TOPOLOGIES:
            points = []
            color = COLORS[topology]
            for x, probability in zip(positions, PROBABILITIES):
                values = groups[(topology, n, probability)]
                mean = statistics.mean(values)
                sd = statistics.stdev(values)
                low, high = max(0, mean - sd), min(ymax, mean + sd)
                y_mean = plot_bottom - round((mean / ymax) * plot_height)
                y_low = plot_bottom - round((low / ymax) * plot_height)
                y_high = plot_bottom - round((high / ymax) * plot_height)
                draw.line((x, y_high, x, y_low), fill=color, width=3)
                draw.line((x - 9, y_high, x + 9, y_high), fill=color, width=3)
                draw.line((x - 9, y_low, x + 9, y_low), fill=color, width=3)
                points.append((x, y_mean))
            draw.line(points, fill=color, width=6)
            for x, y in points:
                draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color, outline="white", width=2)

    _centered(draw, width // 2, 990, "Імовірність передавання p", label_font)
    image.save(output, dpi=(300, 300), optimize=True)


def generate_figures(csv_path: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    fractions, rounds = _read_groups(csv_path)
    coverage_path = output_dir / "cascade_comparison.png"
    rounds_path = output_dir / "cascade_rounds.png"
    _draw_figure(
        fractions,
        "fraction",
        coverage_path,
        "Охоплення каскаду в моделі IC",
        "Частка активованих вершин",
        lambda _n, _groups: 1.0,
    )

    _draw_round_comparison(rounds, rounds_path)
    return coverage_path, rounds_path


def main():
    parser = argparse.ArgumentParser(description="Create figures from cascade experiment CSV data.")
    parser.add_argument("--input", type=Path, default=Path("results/cascade_raw.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    for path in generate_figures(args.input, args.output_dir):
        print(f"Saved {path.resolve()}")


if __name__ == "__main__":
    main()
