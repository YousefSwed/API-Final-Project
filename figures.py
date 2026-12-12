"""Tables and figures for the paper and the project page. Run with: uv run python figures.py"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from experiment import RESULTS
from pipeline import load_songs, tuning_split
from report import CHOSEN, MAIN_GENRES, differences, extension_references, holm, ir10, load_grid, pvalue, wer

PAPER = Path("paper")
SITE = Path("docs")
SIZES = ("tiny", "base", "small", "medium", "large-v2")
INPUTS = ("mix", "vocals", CHOSEN)
SEGMENTATIONS = ("native", "windows", "rms")
INPUT_NAMES = {"mix": "Mix", "vocals": "Separated", CHOSEN: "Mix-back"}  # figure legends: the method's name
TABLE_NAMES = {"mix": "Mix", "vocals": "Sep.", CHOSEN: "Post"}  # the paper's tables abbreviate as in Tables I and II
SEGMENTATION_NAMES = {"native": "Native long-form", "windows": "Overlapping windows", "rms": "Vocal-activity clips"}
# Categorical slots 1-3, which pass the colour-blindness checks as a set. Aqua is below 3:1 on
# white, so the cost figure's markers differ in shape too, the differences figure keeps each pair
# in a fixed order that its caption states, and every plotted number is also in a table.
COLORS = {"mix": "#2a78d6", "vocals": "#eb6834", CHOSEN: "#1baf7a"}
MARKERS = {"mix": "o", "vocals": "s", CHOSEN: "D"}
INK, MUTED, GRID, BASELINE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "svg.fonttype": "none",
        "savefig.dpi": 200,
    }
)


def condition(size, input_name, segmentation):
    """The large models decode vocal-activity clips in batches, the smaller ones one at a time."""
    if segmentation == "rms" and size.startswith("large"):
        segmentation = "rms_batched"
    return f"{size}_{input_name}_{segmentation}"


def signed(value):
    return f"${value:+.2f}$"


def pale(color):
    """A quarter of the colour on white, for bars whose difference doesn't survive correction."""
    return matplotlib.colors.to_hex(0.25 * np.array(matplotlib.colors.to_rgb(color)) + 0.75)


def interval(d, star=False):
    return f"{signed(d['diff'])}{'$^*$' if star else ''} [{signed(d['low'])}, {signed(d['high'])}]"


def tabular(columns, header, rows):
    return "\n".join([f"\\begin{{tabular}}{{{columns}}}", "\\toprule", *header, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", ""])


def lowest_bold(values):
    best = min(values)
    return [f"\\textbf{{{v:.2f}}}" if v == best else f"{v:.2f}" for v in values]


def main():
    songs = load_songs()
    held_out = tuning_split(songs)[1]
    kept = np.array([song in held_out for song in songs])
    runs, counts = load_grid(songs)
    averaged = {c: setting.mean(0) for c, setting in counts.items()}
    wer_all = {c: float(wer(setting).mean()) for c, setting in counts.items()}
    wer_held = {c: float(wer(setting[kept])) for c, setting in averaged.items()}
    ir10_all = {c: float(ir10(setting).mean()) for c, setting in counts.items()}
    minutes = {c: statistics.mean(sum(s["seconds"] for s in run["songs"].values()) for run in seeds) / 60 for c, seeds in runs.items()}
    peak = {c: statistics.median(run["peak_gpu_gb"] for run in seeds) for c, seeds in runs.items()}
    separation = json.loads((RESULTS / "separation.json").read_text(encoding="utf-8"))
    separation_minutes = sum(separation["seconds"].values()) / 60

    def compare(a, b, mask=kept):
        a, b = averaged[a][mask], averaged[b][mask]
        low, high = np.percentile(differences(a, b), [2.5, 97.5])
        return {"diff": float(wer(a) - wer(b)), "low": float(low), "high": float(high), "p": float(pvalue(a, b))}

    # The same three families as report.py, so the same comparisons survive Holm's correction.
    families = {"mix": {}, "vocals": {}, "native": {}}
    for size in SIZES:
        for segmentation in SEGMENTATIONS:
            mix, vocals, post = (condition(size, i, segmentation) for i in INPUTS)
            families["mix"][vocals] = compare(vocals, mix)
            families["mix"][post] = compare(post, mix)
            families["vocals"][post] = compare(post, vocals)
            if segmentation != "native":
                for input_name in INPUTS:
                    families["native"][condition(size, input_name, segmentation)] = compare(
                        condition(size, input_name, segmentation), condition(size, input_name, "native")
                    )
    survivors = {name: set(holm([(d["p"], c) for c, d in family.items()])) for name, family in families.items()}

    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    (SITE / "figures").mkdir(parents=True, exist_ok=True)

    # Table: WER on all songs and held-out songs, and IR10 on all songs.
    header = [
        " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{SEGMENTATION_NAMES[g]}}}" for g in SEGMENTATIONS) + " \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
        "Whisper" + " & Mix & Sep. & Post" * 3 + " \\\\",
    ]
    rows = []
    for title, values in (
        ("(a) WER (\\%), all 79 songs", wer_all),
        ("(b) WER (\\%), 59 held-out songs", wer_held),
        ("(c) IR10 (\\%), all 79 songs", ir10_all),
    ):
        if rows:
            rows.append("\\midrule")
        rows.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for size in SIZES:
            cells = []
            for g in SEGMENTATIONS:
                cells += lowest_bold([values[condition(size, i, g)] for i in INPUTS])
            rows.append(f"{size} & " + " & ".join(cells) + " \\\\")
    (PAPER / "tables" / "wer.tex").write_text(tabular("l" + "ccc" * 3, header, rows), encoding="utf-8")

    # Table: input effects on held-out songs.
    rows = []
    for size in SIZES:
        for g in SEGMENTATIONS:
            mix, vocals, post = (condition(size, i, g) for i in INPUTS)
            rows.append(
                f"{size if g == 'native' else ''} & {SEGMENTATION_NAMES[g]} & "
                f"{interval(families['mix'][vocals], vocals in survivors['mix'])} & "
                f"{interval(families['mix'][post], post in survivors['mix'])} & "
                f"{interval(families['vocals'][post], post in survivors['vocals'])} \\\\"
            )
        if size != SIZES[-1]:
            rows.append("\\addlinespace")
    header = ["Whisper & Segmentation & Sep. $-$ Mix & Post $-$ Mix & Post $-$ Sep. \\\\"]
    (PAPER / "tables" / "inputs.tex").write_text(tabular("llccc", header, rows), encoding="utf-8")

    # Table: segmentation effects on held-out songs.
    rows = []
    for size in SIZES:
        for input_name in INPUTS:
            cells = []
            for g in ("windows", "rms"):
                c = condition(size, input_name, g)
                cells.append(interval(families["native"][c], c in survivors["native"]))
            rows.append(f"{size if input_name == 'mix' else ''} & {TABLE_NAMES[input_name]} & " + " & ".join(cells) + " \\\\")
        if size != SIZES[-1]:
            rows.append("\\addlinespace")
    header = ["Whisper & Input & Windows $-$ Native & Clips $-$ Native \\\\"]
    (PAPER / "tables" / "segmentation.tex").write_text(tabular("llcc", header, rows), encoding="utf-8")

    # Table: languages and genres, native long-form on all songs, against the mix.
    groups = {language: [s["language"] == language for s in songs] for language in ("de", "en", "es", "fr")}
    groups |= {genre: [s["genre"] == genre for s in songs] for genre in MAIN_GENRES}
    groups["Other"] = [s["genre"] not in MAIN_GENRES for s in songs]
    rows = []
    for group, mask in groups.items():
        mask = np.array(mask)
        cells = []
        for size in ("tiny", "large-v2"):
            mix = condition(size, "mix", "native")
            cells += [interval(compare(condition(size, i, "native"), mix, mask)) for i in ("vocals", CHOSEN)]
        rows.append(f"{group} & {mask.sum()} & " + " & ".join(cells) + " \\\\")
        if group == "fr":
            rows.append("\\addlinespace")
    header = [
        " & & \\multicolumn{2}{c}{tiny} & \\multicolumn{2}{c}{large-v2} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
        "Group & Songs & Sep. $-$ Mix & Post $-$ Mix & Sep. $-$ Mix & Post $-$ Mix \\\\",
    ]
    (PAPER / "tables" / "groups.tex").write_text(tabular("lrcccc", header, rows), encoding="utf-8")

    # Table: cost. Minutes average the three inputs; separation comes on top for two of them.
    rows = []
    for size in SIZES:
        sequential = [peak[condition(size, i, g)] for i in INPUTS for g in SEGMENTATIONS if not (size == "large-v2" and g == "rms")]
        memory = f"{statistics.median(sequential):.2f}"
        if size == "large-v2":
            memory += f" ({statistics.median(peak[condition(size, i, 'rms')] for i in INPUTS):.2f})"
        times = [statistics.mean(minutes[condition(size, i, g)] for i in INPUTS) for g in SEGMENTATIONS]
        rows.append(f"{size} & {memory} & " + " & ".join(f"{t:.1f}" for t in times) + " \\\\")
    rows += ["\\midrule", f"HTDemucs & {separation['peak_gpu_gb']:.2f} & \\multicolumn{{3}}{{c}}{{{separation_minutes:.1f}}} \\\\"]
    header = [
        " & & \\multicolumn{3}{c}{Minutes for 79 songs} \\\\",
        "\\cmidrule(lr){3-5}",
        "Model & GPU (GB) & Native & Windows & Clips \\\\",
    ]
    (PAPER / "tables" / "cost.tex").write_text(tabular("lrrrr", header, rows), encoding="utf-8")

    # Table: the extensions, each corrected within its own family as in report.py.
    extensions = {}
    extension_families = {}
    for c in averaged:
        family, references = extension_references(c)
        for reference in references.values():
            extensions[c, reference] = compare(c, reference)
            extension_families.setdefault(family, []).append((extensions[c, reference]["p"], (c, reference)))
    extension_survivors = {name: set(holm(pvalues)) for name, pvalues in extension_families.items()}
    starred = set().union(*extension_survivors.values())

    def gaps(size, segmentation, *pairs):
        keys = [(condition(size, a, segmentation), condition(size, b, segmentation)) for a, b in pairs]
        return [interval(extensions[key], key in starred) for key in keys]

    def wers(size, segmentation, *inputs):
        return " / ".join(lowest_bold([wer_all[condition(size, i, segmentation)] for i in inputs]))

    def panel_row(size, segmentation, cells):
        return " & ".join([size if segmentation == "native" else "", SEGMENTATION_NAMES[segmentation], *cells]) + " \\\\"

    header = [
        "\\multicolumn{7}{l}{\\emph{(a) Whisper large-v3 with HTDemucs}} \\\\",
        "Whisper & Segmentation & Sep. $-$ Mix & Post $-$ Mix & Post $-$ Sep. & \\multicolumn{2}{c}{WER, all songs: Mix / Sep. / Post} \\\\",
    ]
    rows = []
    for g in SEGMENTATIONS:
        cells = gaps("large-v3", g, ("vocals", "mix"), (CHOSEN, "mix"), (CHOSEN, "vocals"))
        rows.append(panel_row("large-v3", g, [*cells, f"\\multicolumn{{2}}{{c}}{{{wers('large-v3', g, *INPUTS)}}}"]))
    rows += [
        "\\midrule",
        "\\multicolumn{7}{l}{\\emph{(b) mdx\\_extra (MDX) as the separator, against HTDemucs (HT)}} \\\\",
        "Whisper & Segmentation & MDX Sep. $-$ Mix & MDX Post $-$ Mix & MDX Post $-$ MDX Sep. & MDX Sep. $-$ HT Sep. & MDX Post $-$ HT Post \\\\",
        "\\midrule",
    ]
    mdx_pairs = (("mdxvocals", "mix"), ("mdxmixback20", "mix"), ("mdxmixback20", "mdxvocals"), ("mdxvocals", "vocals"), ("mdxmixback20", CHOSEN))
    for size in ("tiny", "large-v2"):
        rows += [panel_row(size, g, gaps(size, g, *mdx_pairs)) for g in SEGMENTATIONS]
    rows += [
        "\\midrule",
        "\\multicolumn{7}{l}{\\emph{(c) Mix-back at 30\\,\\% instead of 20\\,\\%, with HTDemucs}} \\\\",
        "Whisper & Segmentation & 30\\,\\% $-$ Mix & 30\\,\\% $-$ 20\\,\\% & & \\multicolumn{2}{c}{WER, all songs: Mix / 20\\,\\% / 30\\,\\%} \\\\",
        "\\midrule",
    ]
    for size in ("tiny", "large-v2"):
        for g in SEGMENTATIONS:
            cells = gaps(size, g, ("mixback30", "mix"), ("mixback30", CHOSEN))
            levels = wers(size, g, "mix", CHOSEN, "mixback30")
            rows.append(panel_row(size, g, [*cells, "", f"\\multicolumn{{2}}{{c}}{{{levels}}}"]))
    (PAPER / "tables" / "extensions.tex").write_text(tabular("llccccc", header, rows), encoding="utf-8")

    # Figure: what separation and post-processing change against the mix, by model size. Solid bars survive
    # Holm's correction among the 30 comparisons with the mix, pale bars (outlined in the same colour) don't.
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    x = np.arange(len(SIZES))
    width = 0.38
    for ax, g in zip(axes, SEGMENTATIONS):
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        for offset, input_name in ((-width / 2, "vocals"), (width / 2, CHOSEN)):
            cs = [condition(s, input_name, g) for s in SIZES]
            ds = [families["mix"][c] for c in cs]
            y = np.array([d["diff"] for d in ds])
            errors = np.array([[d["diff"] - d["low"], d["high"] - d["diff"]] for d in ds]).T
            color = COLORS[input_name]
            fills = [color if c in survivors["mix"] else pale(color) for c in cs]
            ax.bar(x + offset, y, width, color=fills, edgecolor=color, linewidth=0.8, zorder=2)
            ax.errorbar(x + offset, y, yerr=errors, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=3)
        ax.set_title(SEGMENTATION_NAMES[g], fontsize=8, color=INK)
        ax.set_xticks(x, SIZES, rotation=30, ha="right", rotation_mode="anchor")
    axes[0].set_ylabel("WER change against the mix (points)")
    handles = [Patch(facecolor=COLORS[i], label=INPUT_NAMES[i]) for i in ("vocals", CHOSEN)] + [
        Patch(facecolor=MUTED, edgecolor=MUTED, label="Survives Holm's correction"),
        Patch(facecolor=pale(MUTED), edgecolor=MUTED, label="Does not survive"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    # The PNG is for the presentation, which takes no PDF figures.
    for path in (PAPER / "figures" / "differences.pdf", PAPER / "figures" / "differences.png", SITE / "figures" / "differences.svg"):
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    # Figure: accuracy against total time, native long-form, separation included in the time.
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for input_name in INPUTS:
        cs = [condition(s, input_name, "native") for s in SIZES]
        extra = 0 if input_name == "mix" else separation_minutes
        xs = [minutes[c] + extra for c in cs]
        ys = [wer_all[c] for c in cs]
        ax.plot(xs, ys, color=COLORS[input_name], linewidth=1.5, marker=MARKERS[input_name], markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.8, label=INPUT_NAMES[input_name])
        if input_name == "mix":
            # Left of the steep part of the curve, below its flat part.
            offsets = {"tiny": (-5, -3), "base": (-5, -3), "small": (-5, -9), "medium": (0, -11), "large-v2": (0, -11)}
            for size, xi, yi in zip(SIZES, xs, ys):
                dx, dy = offsets[size]
                ax.annotate(size, (xi, yi), xytext=(dx, dy), textcoords="offset points", ha="right" if dx else "center",
                            fontsize=7, color=MUTED)
    ax.set_xlabel("Minutes for 79 songs, separation included")
    ax.set_ylabel("WER (%), all songs")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for path in (PAPER / "figures" / "cost.pdf", PAPER / "figures" / "cost.png", SITE / "figures" / "cost.svg"):
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    mdx = json.loads((RESULTS / "separation_mdx_extra.json").read_text(encoding="utf-8"))
    site = {
        "sizes": (*SIZES, "large-v3"),
        "segmentations": SEGMENTATIONS,
        "inputs": INPUTS,
        "conditions": {
            f"{s}|{g}|{i}": {
                "wer_all": round(wer_all[c], 4),
                "wer_held_out": round(wer_held[c], 4),
                "ir10": round(ir10_all[c], 2),
                "minutes": round(minutes[c], 1),
                "peak_gb": round(peak[c], 2),
            }
            for s in (*SIZES, "large-v3")
            for g in SEGMENTATIONS
            for i in INPUTS
            for c in [condition(s, i, g)]
        },
        "extensions": {
            f"{c} - {reference}": {k: round(d[k], 2) for k in ("diff", "low", "high")} | {"survives": (c, reference) in starred}
            for (c, reference), d in sorted(extensions.items())
        },
        "extension_wer_all": {c: round(wer_all[c], 2) for c in sorted(averaged) if extension_references(c)[0]},
        "separation_mdx_extra": {"minutes": round(sum(mdx["seconds"].values()) / 60, 1), "peak_gb": round(mdx["peak_gpu_gb"], 2)},
        "separation": {"minutes": round(separation_minutes, 1), "peak_gb": round(separation["peak_gpu_gb"], 2)},
    }
    (SITE / "results.json").write_text(json.dumps(site, indent=1), encoding="utf-8")

    # Numbers the text quotes that no table holds.
    print("Holm survivors:", {name: len(s) for name, s in survivors.items()},
          {name: f"{len(s)} of {len(extension_families[name])}" for name, s in extension_survivors.items()})
    for a, b in (
        ("medium_mixback20_native", "large-v2_mix_native"),
        ("large-v2_mixback20_rms_batched", "large-v2_mix_native"),
        ("large-v2_mix_rms_batched", "large-v2_mix_native"),
        ("large-v3_mix_rms_batched", "large-v2_mixback20_rms_batched"),
        ("large-v3_mixback20_rms_batched", "large-v2_mixback20_rms_batched"),
    ):
        d = compare(a, b)
        print(f"{a} - {b} held out: {interval(d)}  p {d['p']:.4f}")
        print(f"  times {minutes[a]:.1f} vs {minutes[b]:.1f} min, peak {peak[a]:.2f} vs {peak[b]:.2f} GB")


if __name__ == "__main__":
    main()
