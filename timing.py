"""How close the demo's word times are to Jam-ALT's line timings.

uv run python timing.py decode   # word times for every song in the demo's settings (GPU)
uv run python timing.py          # compare them with the reference line times
"""
import json
import sys

import ctranslate2
import jiwer
import numpy as np

import report
from demo import INPUTS, SITE_SIZES, SITE_SONGS, inputs, timed_words
from experiment import RESULTS, write_json
from pipeline import DATA, load_songs, load_whisper

OUT = RESULTS / "timing"
TOLERANCES_S = (0.3, 0.5, 1.0)


def decode():
    ctranslate2.set_random_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    songs = load_songs()
    for size in SITE_SIZES:
        if all((OUT / f"{size}_{i}.json").exists() for i in INPUTS):
            continue
        model = load_whisper(size)
        words = {input_name: {} for input_name in INPUTS}
        for song in songs:
            audio = inputs(DATA / song["file_name"])
            for input_name in INPUTS:
                timed = timed_words(model, size, audio[input_name], audio["vocals"], song["language"])
                words[input_name][song["name"]] = [[round(float(w.start), 2), round(float(w.end), 2), w.word] for w in timed]
            print(f"{size} {song['name']}", flush=True)
        for input_name in INPUTS:
            write_json(OUT / f"{size}_{input_name}.json", words[input_name])
        del model


def timing_errors(song, words):
    """Signed error of each line's start, and each matched word's distance from its line, in seconds.

    Only words that the alignment matches to the reference count, and a line's start only when
    its first reference word was matched.
    """
    ref = [(token, i) for i, line in enumerate(song["lines"]) for token in report.words(line["text"], song["language"])]
    hyp = [(token, start, end) for start, end, text in words for token in report.words(text, song["language"])]
    output = jiwer.process_words(
        [[token for token, _ in ref]],
        [[token for token, *_ in hyp]],
        reference_transform=report.NO_TRANSFORM,
        hypothesis_transform=report.NO_TRANSFORM,
    )
    starts, distances = [], []
    for chunk in output.alignments[0]:
        if chunk.type != "equal":
            continue
        for i, j in zip(range(chunk.ref_start_idx, chunk.ref_end_idx), range(chunk.hyp_start_idx, chunk.hyp_end_idx)):
            line = song["lines"][ref[i][1]]
            _, start, end = hyp[j]
            middle = (start + end) / 2
            distances.append(max(line["start"] - middle, 0, middle - line["end"]))
            if i == 0 or ref[i - 1][1] != ref[i][1]:
                starts.append(start - line["start"])
    return starts, distances


def summary(songs, words):
    starts, distances, lines = [], [], 0
    for song in songs:
        s, d = timing_errors(song, words[song["name"]])
        starts += s
        distances += d
        lines += len(song["lines"])
    starts, distances = np.array(starts), np.array(distances)
    within = ", ".join(f"{100 * (np.abs(starts) <= t).mean():.0f} % within {t} s" for t in TOLERANCES_S)
    return (
        f"{len(starts)} of {lines} line starts: median error {np.median(np.abs(starts)):.2f} s"
        f" (median signed {np.median(starts):+.2f} s), {within};"
        f" matched words inside their line {100 * (distances == 0).mean():.0f} %,"
        f" within 1 s {100 * (distances <= 1).mean():.0f} %"
    )


def main():
    songs = load_songs()
    demo_songs = [song for song in songs if song["name"] in SITE_SONGS]
    for size in SITE_SIZES:
        for input_name in INPUTS:
            words = json.loads((OUT / f"{size}_{input_name}.json").read_text(encoding="utf-8"))
            print(f"\n{size} {input_name}")
            print(f"  all 79 songs: {summary(songs, words)}")
            print(f"  5 demo songs: {summary(demo_songs, words)}")


if __name__ == "__main__":
    decode() if sys.argv[1:] == ["decode"] else main()
