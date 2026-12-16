# Manuscript use: Shared publication and analysis support.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Draw the revised Figure 1 workflow and optionally compare with the preceding version."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rendered_figures"
STEM = "Figure_1_workflow"
WIDTH, HEIGHT, DPI = 504, 414, 600  # typographic points
INK, CONNECTOR = "#252B30", "#6F7478"
PALETTE = {
    "input": ("#F2F4F6", "#7C8794", "#38424D"),
    "retention": ("#F1F7F2", "#689476", "#315A3D"),
    "shape": ("#FCF3F2", "#C47D77", "#8E4843"),
    "interpretation": ("#F0F5FA", "#7397BD", "#345E87"),
    "gate": ("#FFF9ED", "#B9A474", "#635133"),
    "recommendation": ("#F5F0F8", "#9C84AE", "#604671"),
    "validation": ("#ECF7F6", "#57958E", "#286863"),
}


def workflow():
    findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8.2,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
    })
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.axis("off")
    renderer = fig.canvas.get_renderer()
    text_boxes = []

    def rectangle(x, y, w, h, fill, edge, dashed=False):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                               linestyle=(0, (3.0, 2.2)) if dashed else "-",
                               linewidth=.7 if dashed else .9, zorder=2))
        return x, y, w, h

    def centered(box, y, text, size=8.2, color=INK, bold=False):
        x, _, width, _ = box
        artist = ax.text(x + width / 2, y, text, ha="center", va="center",
                         fontweight="bold" if bold else "normal",
                         fontsize=size, color=color, zorder=4)
        text_boxes.append((artist, box))

    def inline(box, y, parts):
        widths = []
        for text, size, italic, _ in parts:
            font = FontProperties(family="Arial", size=size, style="italic" if italic else "normal")
            width, _, _ = renderer.get_text_width_height_descent(text, font, ismath=False)
            widths.append(width * 72 / fig.dpi)
        x0, _, box_w, _ = box
        x = x0 + (box_w - sum(widths)) / 2
        for (text, size, italic, offset), width in zip(parts, widths):
            artist = ax.text(x, y + offset, text, ha="left", va="baseline", fontsize=size,
                             fontstyle="italic" if italic else "normal", color=INK, zorder=4)
            text_boxes.append((artist, box))
            x += width

    def block(x, y, w, h, title, palette, title_size=9.5):
        fill, edge, title_color = PALETTE[palette]
        box = rectangle(x, y, w, h, fill, edge)
        centered(box, y + h - 10, title, size=title_size, color=title_color, bold=True)
        return box

    def tail(start, end):
        ax.plot([start[0], end[0]], [start[1], end[1]], color=CONNECTOR,
                linewidth=.8, solid_capstyle="round", zorder=1)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9.5,
                                    color=CONNECTOR, linewidth=.85,
                                    shrinkA=0, shrinkB=1.2, zorder=1))

    left, middle, right = 12, 178, 344
    col_width = 148
    centers = [x + col_width / 2 for x in (left, middle, right)]
    box = block(left, 360, col_width, 43, "Alkaloid structures", "input")
    centered(box, 375, "101 laboratory-prepared alkaloids")
    box = block(middle, 360, col_width, 43, "Molecular descriptors", "input")
    centered(box, 382.4, "ChemAxon standardization;", size=7)
    centered(box, 374, "RDKit: 208 for retention,", size=7)
    centered(box, 365.6, "≤400 for peak shape", size=7)
    box = block(right, 360, col_width, 43, "Experimental measurements", "input", 9.2)
    centered(box, 379, "RT and USP tailing factor,")
    centered(box, 368, "10 systems")

    tail((centers[0], 348), (centers[-1], 348))
    for x in centers:
        tail((x, 360), (x, 348))
        arrow((x, 348), (x, 336))

    box = block(left, 284, col_width, 52, "Retention-time QSRR", "retention")
    centered(box, 307, "Column-specific models;")
    centered(box, 295, "LOO, repeated and nested CV")
    box = block(middle, 284, col_width, 52, "Peak-shape risk", "shape")
    centered(box, 307, "Column-specific Q70 classifiers;")
    centered(box, 295, "nested-CV ROC AUC")

    box = block(left, 212, col_width, 56, "Real-sample application", "retention")
    inline(box, 238.6, [
        ("18 compounds from ", 8.2, False, 0),
        ("C. decumbens", 8.2, True, 0),
    ])
    centered(box, 225, "→ predicted retention matrix")

    box = block(middle, 212, col_width, 56, "Peak-quality score (PQS)", "shape")
    centered(box, 244, "Fixed scale from column-level")
    inline(box, 229.3, [
        ("tailing (", 8.2, False, 0),
        ("C", 8.2, True, 0),
        ("c", 7.0, True, -1.8),
        ("); structure-based", 8.2, False, 0),
    ])
    centered(box, 220, "adjustment where AUC ≥ 0.75")

    for x in centers[:2]:
        arrow((x, 284), (x, 268))
        arrow((x, 212), (x, 199))

    block(right, 212, col_width, 124, "Descriptor-based interpretation", "interpretation", 9)
    for y, label in [(283, "Unified gradient boosting + SHAP"),
                     (252, "Retention correlation"), (221, "Descriptor overlap")]:
        box = rectangle(353, y, 130, 23, "white", PALETTE["interpretation"][1], dashed=True)
        centered(box, y + 11.5, label, size=7.7)

    box = block(12, 166, 314, 33, "Preparative feasibility gate", "gate")
    centered(box, 174.5, "Seven systems measured at 3 µL; HILIC systems excluded")
    arrow((169, 166), (169, 153))

    block(12, 88, 480, 65, "Integrated recommendation", "recommendation", 10.1)
    for x, label, formula, detail in [
        (21, "Single-column ranking", "CSS + PQS → ICRS",
         "Pairwise resolution · early retention · window coverage"),
        (256, "Two-dimensional shortlist", "TOSS + Pair PQS → top five pairs",
         "Mean CSS · orthogonality · conflict rescue · 2D coverage"),
    ]:
        box = rectangle(x, 94, 227, 38, "white", PALETTE["recommendation"][1], dashed=True)
        centered(box, 123, label, size=8.6, color=PALETTE["recommendation"][2], bold=True)
        centered(box, 112, formula, size=8.1)
        centered(box, 102, detail, size=7.7)

    arrow((252, 88), (252, 75))
    box = block(12, 38, 480, 37, "Validation", "validation", 10.1)
    centered(box, 54, "Measured retention of the real sample (three comparison levels) · "
             "1,000 simulated mixtures of training compounds", size=8.0)
    centered(box, 44.5, "Loading test of four standards (0.5–5 µL)", size=8.0)

    arrow((252, 38), (252, 26))
    box = rectangle(48, 6, 408, 20, "#FAFAFA", "#777777", dashed=True)
    centered(box, 16, "Next step, not part of this study: scouting injections of shortlisted systems → preparative scale-up",
             size=8.0, color="#555555")

    fig.canvas.draw()
    for artist, (x, y, w, h) in text_boxes:
        bounds = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
        assert artist.get_fontsize() >= 7
        assert (bounds.x0 >= x + 3 and bounds.x1 <= x + w - 3
                and bounds.y0 >= y + 2 and bounds.y1 <= y + h - 2), (artist.get_text(), bounds)
    return fig


def comparison(old_path, new, output):
    with Image.open(old_path) as archived, Image.open(new) as revised:
        side_w, side_h = revised.size
        old = archived.convert("RGB")
        old.thumbnail((side_w, side_h), Image.Resampling.LANCZOS)
        gap, header = 126, 175
        canvas = Image.new("RGB", (side_w * 2 + gap, side_h + header), "white")
        canvas.paste(old, ((side_w - old.width) // 2, header + (side_h - old.height) // 2))
        canvas.paste(revised.convert("RGB"), (side_w + gap, header))
    ink = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(findfont(FontProperties(family="Arial", weight="bold"),
                                      fallback_to_default=False), 88)
    for x, title in [(side_w // 2, "Reference Figure 1"), (side_w + gap + side_w // 2, "Rendered Figure 1")]:
        ink.text((x, 80), title, font=font, anchor="mm", fill=INK)
    canvas.save(output / "Figure_1_before_after.png", dpi=(DPI, DPI))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fig = workflow()
    png = args.output / f"{STEM}.png"
    fig.savefig(png, dpi=DPI)
    fig.savefig(args.output / f"{STEM}.tiff", dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(args.output / f"{STEM}.pdf")
    fig.savefig(args.output / f"{STEM}.svg")
    plt.close(fig)
    if args.before:
        comparison(args.before, png, args.output)


if __name__ == "__main__":
    main()

