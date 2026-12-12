"""Prepare the data, then run one condition per process so that a seed fully fixes the run.

uv run python experiment.py prepare
uv run python experiment.py prepare --separator mdx_extra
uv run python experiment.py run large-v2 mix native --seed 0
uv run python experiment.py run tiny mdxmixback20 windows --seed 0
uv run python experiment.py tune large-v2
uv run python experiment.py tune base rms rms_batched
uv run python experiment.py tune tiny native windows6 rms --inputs gate mixback10
"""
import argparse
import itertools
import json
import random
import time
from pathlib import Path

import ctranslate2

from pipeline import (
    DATA,
    OVERLAP_S,
    POSTPROCESSING,
    SAMPLE_RATE,
    SEPARATORS,
    VOCALS,
    PeakGpuMemory,
    fetch_dataset,
    fixed_windows,
    input_parts,
    load_audio,
    load_songs,
    load_whisper,
    separate,
    transcribe_clips,
    transcribe_clips_batched,
    transcribe_native,
    transcribe_windows,
    tuning_split,
    vocal_clips,
)

RESULTS = Path("results")
NO_CHECK = {"no_speech_threshold": None}
TUNING = {
    "native": {"segmentation": "native"},
    "native_nocheck": {"segmentation": "native", **NO_CHECK},
    "windows6": {"segmentation": "windows"},
    "windows6_nocheck": {"segmentation": "windows", **NO_CHECK},
    "windows0": {"segmentation": "windows", "overlap": 0.0},
    "windows3": {"segmentation": "windows", "overlap": 3.0},
    "windows10": {"segmentation": "windows", "overlap": 10.0},
    "rms": {"segmentation": "rms"},
    "rms_nocheck": {"segmentation": "rms", **NO_CHECK},
    "rms_batched": {"segmentation": "rms_batched", "without_timestamps": True},
    "rms_batched_timed": {"segmentation": "rms_batched", "without_timestamps": False},
}


def write_json(path, data):
    """Write through a temp file, because a result file that exists counts as a finished run."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)


def prepare(separator):
    fetch_dataset()
    RESULTS.mkdir(exist_ok=True)
    random.seed(0)  # Demucs models pick a random time shift.
    seconds = {}
    with PeakGpuMemory() as memory:
        for song in load_songs():
            start = time.perf_counter()
            separate(DATA / song["file_name"], VOCALS.parent / separator, separator)
            seconds[song["name"]] = time.perf_counter() - start
            print(f"{song['name']}: {seconds[song['name']]:.1f} s", flush=True)
    # shortcut: songs already cached by an interrupted run record near-zero times, so delete the
    # cache before the final timing.
    name = "separation.json" if separator == "htdemucs" else f"separation_{separator}.json"
    write_json(RESULTS / name, {"peak_gpu_gb": memory.gb, "seconds": seconds})


def load_input(song, input_name):
    if input_name == "mix":
        return load_audio(DATA / song["file_name"])
    separator, step = input_parts(input_name)
    vocals = load_audio(VOCALS.parent / separator / f"{song['name']}.flac")
    return vocals if step == "vocals" else POSTPROCESSING[step](vocals, load_input(song, "mix"))


def decode(model, audio, language, clips, segmentation, overlap=OVERLAP_S, **options):
    if segmentation == "native":
        return transcribe_native(model, audio, language, **options)
    if segmentation == "rms":
        return transcribe_clips(model, audio, language, clips, **options)
    if segmentation == "rms_batched":
        return transcribe_clips_batched(model, audio, language, clips, **options)
    windows = fixed_windows(len(audio) / SAMPLE_RATE, overlap=overlap)
    return "".join(w.word for w in transcribe_windows(model, audio, language, windows, **options))


def run(size, input_name, segmentation, seed):
    out = RESULTS / f"{size}_{input_name}_{segmentation}_seed{seed}.json"
    if out.exists():
        print(f"{out} exists, skipping")
        return

    ctranslate2.set_random_seed(seed)  # Only takes effect before a process's first decode.
    songs = {}
    with PeakGpuMemory() as memory:
        model = load_whisper(size)
        for song in load_songs():
            audio = load_input(song, input_name)
            # Clips come from the plain vocals of the same separator as the input.
            boundaries = "mdxvocals" if input_name.startswith("mdx") else "vocals"
            vocals = load_input(song, boundaries) if segmentation.startswith("rms") else None
            start = time.perf_counter()
            clips = vocal_clips(vocals) if segmentation.startswith("rms") else None
            text = decode(model, audio, song["language"], clips, segmentation)
            songs[song["name"]] = {"text": text, "seconds": time.perf_counter() - start}
            print(f"{song['name']}: {songs[song['name']]['seconds']:.1f} s", flush=True)
    RESULTS.mkdir(exist_ok=True)
    write_json(out, {"peak_gpu_gb": memory.gb, "songs": songs})


def tune(size, settings, inputs):
    """Candidates on the tuning songs, in one process so that the seed fixes the whole sweep."""
    folder = RESULTS / "tuning"
    folder.mkdir(parents=True, exist_ok=True)
    ctranslate2.set_random_seed(0)
    model = load_whisper(size)
    songs = tuning_split(load_songs())[0]
    for input_name, name in itertools.product(inputs, settings):
        out = folder / f"{size}_{input_name}_{name}.json"
        if out.exists():
            continue
        results = {}
        for song in songs:
            audio = load_input(song, input_name)
            clips = vocal_clips(load_input(song, "vocals"))
            start = time.perf_counter()
            text = decode(model, audio, song["language"], clips, **TUNING[name])
            results[song["name"]] = {"text": text, "seconds": time.perf_counter() - start}
        write_json(out, {"songs": results})
        print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--separator", default="htdemucs", choices=SEPARATORS.values())
    run_parser = commands.add_parser("run")
    run_parser.add_argument("size")
    run_parser.add_argument("input", choices=["mix", *(p + s for p in SEPARATORS for s in ["vocals", *POSTPROCESSING])])
    run_parser.add_argument("segmentation", choices=["native", "windows", "rms", "rms_batched"])
    run_parser.add_argument("--seed", type=int, default=0)
    tune_parser = commands.add_parser("tune")
    tune_parser.add_argument("size")
    tune_parser.add_argument("settings", nargs="*")
    tune_parser.add_argument("--inputs", nargs="*", default=["mix", "vocals"])
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args.separator)
    elif args.command == "tune":
        tune(args.size, args.settings or TUNING, args.inputs)
    else:
        run(args.size, args.input, args.segmentation, args.seed)
