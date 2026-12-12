"""Corpus WER and paired comparisons. Run with: uv run python report.py [tuning|post|extensions]"""
import functools
import json
import statistics
import sys
from collections import defaultdict

import jiwer
import numpy as np
from alt_eval.tokenizer import LyricsTokenizer, tokens_as_words

from experiment import RESULTS, TUNING
from pipeline import POSTPROCESSING, load_songs, tuning_split

TOKENIZER = LyricsTokenizer()
NO_TRANSFORM = jiwer.Compose([])
LONG_BLOCK = 10
CHOSEN = "mixback20"
MAIN_GENRES = ("Pop", "Rock", "Hip-Hop", "Indie", "Reggae")
# Sequential RMS lost to batched on large-v2 tuning songs, so it isn't part of the final grid.
REJECTED = {"large-v2_mix_rms", "large-v2_vocals_rms"}
PRIMARY_SIZES = ("tiny", "base", "small", "medium", "large-v2")
PRIMARY_INPUTS = ("mix", "vocals", CHOSEN)
POST_TUNING = {"tiny": ("native", "windows6", "rms"), "large-v2": ("native", "windows6", "rms_batched")}
# Each candidate against the setting it would replace.
TUNING_REFERENCE = {
    "native_nocheck": "native",
    "windows6": "native",
    "windows6_nocheck": "windows6",
    "windows0": "windows6",
    "windows3": "windows6",
    "windows10": "windows6",
    "rms": "native",
    "rms_nocheck": "rms",
    "rms_batched": "rms",
    "rms_batched_timed": "rms",
}


@functools.cache
def words(text, language):
    """The words alt-eval scores, with one shared tokenizer because building one per song is slow."""
    return [token.text.lower() for token in tokens_as_words(TOKENIZER(text, language=language))]


def song_counts(run, songs):
    """Song by (S, D, I, hits, words in long blocks), so that comparisons can pair the songs."""
    rows = []
    for song in songs:
        output = jiwer.process_words(
            [words(song["text"], song["language"])],
            [words(run["songs"][song["name"]]["text"], song["language"])],
            reference_transform=NO_TRANSFORM,
            hypothesis_transform=NO_TRANSFORM,
        )
        blocks = [
            chunk.hyp_end_idx - chunk.hyp_start_idx
            for chunk in output.alignments[0]
            if chunk.type in ("insert", "substitute")
        ]
        long_blocks = sum(size for size in blocks if size >= LONG_BLOCK)
        rows.append([output.substitutions, output.deletions, output.insertions, output.hits, long_blocks])
    return np.array(rows, dtype=float)


def wer(counts):
    """Corpus WER in %, summing over the song axis."""
    substitutions, deletions, insertions, hits, _ = np.moveaxis(counts.sum(-2), -1, 0)
    return 100 * (substitutions + deletions + insertions) / (substitutions + deletions + hits)


def ir10(counts):
    """Syed et al.'s hallucination measure: words in long blocks, in % of the reference words."""
    substitutions, deletions, _, hits, long_blocks = np.moveaxis(counts.sum(-2), -1, 0)
    return 100 * long_blocks / (substitutions + deletions + hits)


def differences(counts, reference):
    """WER differences over bootstrap resamples of the songs."""
    picks = np.random.default_rng(0).integers(0, len(counts), (10000, len(counts)))
    return wer(counts[picks]) - wer(reference[picks])


def pvalue(counts, reference):
    """Two-sided bootstrap p-value for a zero WER difference."""
    gaps = differences(counts, reference)
    return 2 * min((gaps >= 0).mean(), (gaps <= 0).mean())


def comparison(counts, reference):
    """WER difference with a 95 % bootstrap interval that resamples songs."""
    low, high = np.percentile(differences(counts, reference), [2.5, 97.5])
    return f"{wer(counts) - wer(reference):+6.2f}  CI {low:+.2f} to {high:+.2f}"


def holm(pvalues):
    """The labels of the (p, label) pairs that survive Holm's correction at 5 %."""
    survivors = []
    for rank, (p, label) in enumerate(sorted(pvalues)):
        if p > 0.05 / (len(pvalues) - rank):
            break
        survivors.append(label)
    return survivors


def tuning_report():
    songs = tuning_split(load_songs())[0]
    for size in ("tiny", "base", "small", "medium", "large-v2"):
        for input_name in ("mix", "vocals"):
            paths ={name: RESULTS / "tuning" / f"{size}_{input_name}_{name}.json" for name in TUNING}
            runs = {
                name: json.loads(path.read_text(encoding="utf-8"))
                for name, path in paths.items()
                if path.exists()
            }
            counts = {name: song_counts(run, songs) for name, run in runs.items()}
            print(f"\n{size} {input_name}: WER, then the difference from the setting it would replace")
            for name, setting in counts.items():
                substitutions, deletions, insertions, *_ = setting.sum(0)
                minutes = sum(song["seconds"] for song in runs[name]["songs"].values()) / 60
                line = (
                    f"  {name:18} {wer(setting):6.2f}  S{substitutions:.0f} D{deletions:.0f} "
                    f"I{insertions:.0f}  {minutes:.1f} min"
                )
                reference = TUNING_REFERENCE.get(name)
                if reference in counts:
                    line += f"  vs {reference}: {comparison(setting, counts[reference])}"
                print(line)


def post_report():
    """Each candidate against plain vocals on the tuning songs, then its average gain."""
    songs = tuning_split(load_songs())[0]

    def counts(size, input_name, setting):
        path = RESULTS / "tuning" / f"{size}_{input_name}_{setting}.json"
        return song_counts(json.loads(path.read_text(encoding="utf-8")), songs)

    gains = defaultdict(list)
    for size, settings in POST_TUNING.items():
        for setting in settings:
            plain = counts(size, "vocals", setting)
            print(f"\n{size} {setting}: plain vocals {wer(plain):.2f}")
            for candidate in POSTPROCESSING:
                processed = counts(size, candidate, setting)
                gains[candidate].append(wer(plain) - wer(processed))
                _, deletions, insertions, *_ = processed.sum(0)
                print(
                    f"  {candidate:11} {wer(processed):6.2f}  D{deletions:.0f} I{insertions:.0f}"
                    f"  vs vocals: {comparison(processed, plain)}"
                )

    print("\nAverage WER gain over plain vocals, largest first")
    for candidate, values in sorted(gains.items(), key=lambda item: -np.mean(item[1])):
        print(f"  {candidate:11} {np.mean(values):+.2f}  by cell {np.round(values, 2).tolist()}")


def held_out_comparisons(counts):
    """Paired differences on the songs that played no part in choosing the settings."""
    print(f"\nPaired differences on the {len(next(iter(counts.values())))} held-out songs")
    families = defaultdict(list)
    for condition, setting in counts.items():
        size, input_name, segmentation = condition.split("_", 2)
        references = {}
        if segmentation != "native":
            references["native"] = f"{size}_{input_name}_native"
        if input_name != "mix":
            references["mix"] = f"{size}_mix_{segmentation}"
        if input_name in POSTPROCESSING:
            references["vocals"] = f"{size}_vocals_{segmentation}"
        print(f"  {condition:28} WER {wer(setting):6.2f}  IR10 {ir10(setting):5.2f}")
        for family, reference in references.items():
            if reference in counts:
                print(f"    vs {family + ':':7} {comparison(setting, counts[reference])}")
                families[family].append((pvalue(setting, counts[reference]), condition))

    print("\nDifferences that survive Holm's correction at 5 %, within each kind of comparison")
    for family, pvalues in families.items():
        survivors = holm(pvalues)
        print(f"  vs {family}: {len(survivors)} of {len(pvalues)}: {', '.join(survivors)}")


def breakdowns(counts, songs, label):
    """Separation and post-processing by language and by genre."""
    languages = {song["language"] for song in songs}
    groups = {language: [song["language"] == language for song in songs] for language in sorted(languages)}
    groups |= {genre: [song["genre"] == genre for song in songs] for genre in MAIN_GENRES}
    groups["Other"] = [song["genre"] not in MAIN_GENRES for song in songs]

    for condition, mix in counts.items():
        size, input_name, segmentation = condition.split("_", 2)
        post = counts.get(f"{size}_{CHOSEN}_{segmentation}")
        if input_name != "mix" or post is None:
            continue
        vocals = counts[f"{size}_vocals_{segmentation}"]
        print(f"\n{size} {segmentation} on {label}: WER for mix, vocals and {CHOSEN}, then each against the mix")
        for group, mask in groups.items():
            mask = np.array(mask)
            print(
                f"  {group:8} {mask.sum():3} songs  {wer(mix[mask]):6.2f} {wer(vocals[mask]):6.2f} "
                f"{wer(post[mask]):6.2f}  vocals {comparison(vocals[mask], mix[mask])}"
                f"  {CHOSEN} {comparison(post[mask], mix[mask])}"
            )


def is_primary(condition):
    """The main grid, whose Holm families must not grow when extensions are added."""
    size, input_name, _ = condition.split("_", 2)
    return size in PRIMARY_SIZES and input_name in PRIMARY_INPUTS and condition not in REJECTED


def extension_references(condition):
    """An extension condition's Holm family, and the conditions it is compared with by label."""
    size, input_name, segmentation = condition.split("_", 2)
    if is_primary(condition) or condition in REJECTED:
        return None, {}
    if size == "large-v3":
        # The mix is the reference here, so it isn't compared with itself.
        family, inputs = "large-v3", {"mix": {}, "vocals": {"mix": "mix"}, CHOSEN: {"mix": "mix", "vocals": "vocals"}}[input_name]
    elif input_name == "mdxvocals":
        family, inputs = "mdx_extra", {"mix": "mix", "HTDemucs vocals": "vocals"}
    elif input_name == "mdxmixback20":
        family, inputs = "mdx_extra", {"mix": "mix", "mdx_extra vocals": "mdxvocals", f"HTDemucs {CHOSEN}": CHOSEN}
    else:
        family, inputs = "mix-back levels", {"mix": "mix", CHOSEN: CHOSEN}
    return family, {label: f"{size}_{reference}_{segmentation}" for label, reference in inputs.items()}


def extensions_report(songs, counts):
    """Each extension against its references on held-out songs, with Holm's correction per extension."""
    kept = np.array([song in tuning_split(songs)[1] for song in songs])
    averaged = {condition: setting.mean(0)[kept] for condition, setting in counts.items()}
    families = defaultdict(list)
    for condition in sorted(averaged):
        family, references = extension_references(condition)
        if family is None:
            continue
        print(f"\n{condition}: held-out WER {wer(averaged[condition]):.2f}, IR10 {ir10(averaged[condition]):.2f}, "
              f"all songs {wer(counts[condition].mean(0)):.2f}, {len(counts[condition])} seed(s)")
        for label, reference in references.items():
            print(f"  vs {label:22} {comparison(averaged[condition], averaged[reference])}")
            families[family].append((pvalue(averaged[condition], averaged[reference]), f"{condition} vs {label}"))
    print("\nDifferences that survive Holm's correction at 5 %, within each extension")
    for family, pvalues in families.items():
        survivors = holm(pvalues)
        print(f"  {family}: {len(survivors)} of {len(pvalues)}: {', '.join(survivors)}")


def load_grid(songs):
    """Each condition's runs, and their counts as seeds by songs by (S, D, I, hits, long blocks)."""
    runs = defaultdict(list)
    for path in sorted(RESULTS.glob("*_seed*.json")):
        runs[path.stem.rsplit("_seed", 1)[0]].append(json.loads(path.read_text(encoding="utf-8")))
    counts = {condition: np.array([song_counts(run, songs) for run in seeds]) for condition, seeds in runs.items()}
    return runs, counts


def main():
    if sys.argv[1:] == ["tuning"]:
        tuning_report()
        return
    if sys.argv[1:] == ["post"]:
        post_report()
        return

    songs = load_songs()
    runs, counts = load_grid(songs)
    if sys.argv[1:] == ["extensions"]:
        extensions_report(songs, counts)
        return
    for condition, seeds in runs.items():
        setting = counts[condition]
        wers = wer(setting).tolist()
        spread = statistics.stdev(wers) if len(wers) > 1 else 0.0
        print(f"\n{condition}: {len(seeds)} seed(s)")
        print(f"  WER {statistics.mean(wers):.2f} %  sd {spread:.2f}  range {min(wers):.2f}-{max(wers):.2f}")
        substitutions, deletions, insertions, *_ = setting.sum(1).mean(0)
        print(
            f"  substitutions {substitutions:.0f}  deletions {deletions:.0f}  insertions {insertions:.0f}"
            f"  IR10 {ir10(setting).mean():.2f} %"
        )
        for language in sorted({song["language"] for song in songs}):
            mask = np.array([song["language"] == language for song in songs])
            print(f"  {language}: {wer(setting[:, mask]).mean():.2f} %")
        minutes = statistics.mean(sum(s["seconds"] for s in run["songs"].values()) for run in seeds) / 60
        # The driver counts the whole card, so another app opening mid-run inflates a single reading.
        peak = statistics.median(run["peak_gpu_gb"] for run in seeds)
        print(f"  {minutes:.1f} min per run, peak GPU memory {peak:.2f} GB")

    # Every vocals input needs this once, on top of the decoding minutes above. Mix-back takes milliseconds.
    separation = json.loads((RESULTS / "separation.json").read_text(encoding="utf-8"))
    minutes = sum(separation["seconds"].values()) / 60
    print(f"\nHTDemucs: {minutes:.1f} min for all songs, peak GPU memory {separation['peak_gpu_gb']:.2f} GB")

    averaged = {condition: setting.mean(0) for condition, setting in counts.items() if is_primary(condition)}
    held_out = tuning_split(songs)[1]
    kept = np.array([song in held_out for song in songs])
    held_out_counts = {condition: setting[kept] for condition, setting in averaged.items()}
    held_out_comparisons(held_out_counts)
    breakdowns(averaged, songs, "all songs")
    breakdowns(held_out_counts, held_out, "held-out songs")


if __name__ == "__main__":
    main()
