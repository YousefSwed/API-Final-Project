"""End-to-end wall-clock time of two pipelines, timing every step, model and audio loading included.

uv run python benchmark.py all        # each pipeline three times, counterbalanced (ABBAAB), each run in a fresh process
uv run python benchmark.py summary    # step times, totals and a check that the runs reproduce the grid's WER

The separated vocals are written to a fresh folder in every run, so nothing comes from the cache.
"""
import time

START = time.perf_counter()  # before the heavy imports, so that their time is measured too

import argparse
import contextlib
import json
import random
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

OUT = Path("results/benchmark")
# The comparison of the paper's Cost section: medium with separation and mix-back against large-v2 on
# the mix, both in Whisper's long-form mode.
PIPELINES = {"medium-post": ("medium", "mixback20"), "large-v2-mix": ("large-v2", "mix")}
# Counterbalanced, so that drift such as a warming GPU doesn't favour one pipeline.
ORDER = [("medium-post", 1), ("large-v2-mix", 1), ("large-v2-mix", 2), ("medium-post", 2), ("medium-post", 3), ("large-v2-mix", 3)]


class Clock:
    def __init__(self):
        self.seconds = defaultdict(float)

    @contextlib.contextmanager
    def __call__(self, step):
        start = time.perf_counter()
        yield
        self.seconds[step] += time.perf_counter() - start


def run(name, rep, limit=None):
    size, input_name = PIPELINES[name]
    clock = Clock()
    with clock("imports"):
        import ctranslate2
        import torch
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio
        from faster_whisper.utils import download_model

        from pipeline import (
            DATA,
            POSTPROCESSING,
            PeakGpuMemory,
            demucs_model,
            demucs_vocals,
            load_audio,
            load_songs,
            transcribe_native,
            write_vocals,
        )

    ctranslate2.set_random_seed(0)  # as seed 0 of the grid
    random.seed(0)  # Demucs's random time shift, as in experiment.py prepare
    songs = load_songs()[:limit]
    out_dir = OUT / "smoke" if limit else OUT
    vocals_dir = out_dir / f"vocals_{name}_run{rep}"
    shutil.rmtree(vocals_dir, ignore_errors=True)
    results = {}
    with PeakGpuMemory() as memory:
        if input_name != "mix":
            # All songs are separated first and HTDemucs is unloaded before Whisper, so the peak is the
            # larger of the two models, as the paper's Cost section assumes.
            with clock("load HTDemucs"):
                separator = demucs_model()
                torch.cuda.synchronize()
            for song in songs:
                with clock("read song for HTDemucs"):
                    left, right = decode_audio(str(DATA / song["file_name"]), sampling_rate=separator.samplerate, split_stereo=True)
                with clock("separate"):
                    vocals = demucs_vocals(separator, left, right)
                with clock("write vocals"):
                    write_vocals(vocals_dir / f"{song['name']}.flac", vocals, separator.samplerate)
                print(f"separated {song['name']}", flush=True)
            with clock("unload HTDemucs"):
                del separator
                demucs_model.cache_clear()
                torch.cuda.empty_cache()
        with clock("find Whisper files (Hugging Face check)"):
            path = download_model(size)
        with clock("load Whisper"):
            model = WhisperModel(path, device="cuda", compute_type="float16")
        for song in songs:
            with clock("read song for Whisper"):
                audio = load_audio(DATA / song["file_name"])
            if input_name != "mix":
                with clock("read vocals"):
                    vocals = load_audio(vocals_dir / f"{song['name']}.flac")
                with clock("mix back"):
                    audio = POSTPROCESSING[input_name](vocals, audio)
            start = time.perf_counter()
            with clock("decode"):
                text = transcribe_native(model, audio, song["language"])
            results[song["name"]] = {"text": text, "seconds": time.perf_counter() - start}
            print(f"decoded {song['name']}: {results[song['name']]['seconds']:.1f} s", flush=True)
    shutil.rmtree(vocals_dir, ignore_errors=True)
    data = {
        "pipeline": name,
        "run": rep,
        "seconds": dict(clock.seconds),
        "in_process_seconds": time.perf_counter() - START,
        "peak_gpu_gb": memory.gb,
        "songs": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_run{rep}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def run_all():
    """Each run in its own process; the parent adds the whole process's wall-clock time."""
    for name, rep in ORDER:
        out = OUT / f"{name}_run{rep}.json"
        if out.exists():
            print(f"{out} exists, skipping", flush=True)
            continue
        start = time.perf_counter()
        subprocess.run([sys.executable, __file__, "run", name, str(rep)], check=True)
        data = json.loads(out.read_text(encoding="utf-8"))
        data["process_seconds"] = time.perf_counter() - start
        out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name} run {rep}: {data['process_seconds'] / 60:.1f} min", flush=True)


def spread(values, scale=1.0, digits=1):
    values = [v / scale for v in values]
    return f"{statistics.median(values):.{digits}f} [{min(values):.{digits}f}-{max(values):.{digits}f}]"


def summary():
    from report import song_counts, wer
    from pipeline import load_songs, tuning_split

    songs = load_songs()
    held_out = tuning_split(songs)[1]
    grid = {"medium-post": "medium_mixback20_native", "large-v2-mix": "large-v2_mix_native"}
    print("Median [min-max] over runs; seconds unless marked. Each run is a fresh process on all 79 songs.")
    for name in PIPELINES:
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob(f"{name}_run*.json"))]
        print(f"\n{name}: {len(runs)} runs")
        for run_data in runs:
            steps = sum(run_data["seconds"].values())
            # Every step happens inside the process, and the process includes Python's own start and exit.
            assert steps <= run_data["in_process_seconds"] <= run_data["process_seconds"], run_data["run"]
        for step in runs[0]["seconds"]:
            print(f"  {step:42s} {spread([r['seconds'][step] for r in runs], digits=2)}")
        outside = [r["in_process_seconds"] - sum(r["seconds"].values()) for r in runs]
        print(f"  {'other work inside the process':42s} {spread(outside, digits=2)}")
        startup = [r["process_seconds"] - r["in_process_seconds"] for r in runs]
        print(f"  {'Python start before the first line, and exit':42s} {spread(startup, digits=2)}")
        print(f"  {'whole process (min)':42s} {spread([r['process_seconds'] for r in runs], 60, 2)}")
        print(f"  {'peak GPU memory (GB)':42s} {spread([r['peak_gpu_gb'] for r in runs], digits=2)}")
        reference = json.loads((Path("results") / f"{grid[name]}_seed0.json").read_text(encoding="utf-8"))
        print(f"  grid seed 0 decoding: {sum(s['seconds'] for s in reference['songs'].values()) / 60:.2f} min")
        for run_data in runs:
            same = sum(run_data["songs"][s]["text"] == reference["songs"][s]["text"] for s in reference["songs"])
            print(
                f"  run {run_data['run']}: WER {wer(song_counts(run_data, songs)):.2f} all, "
                f"{wer(song_counts(run_data, held_out)):.2f} held out; text equal to grid seed 0 on {same} of {len(songs)} songs"
            )
        print(f"  grid seed 0: WER {wer(song_counts(reference, songs)):.2f} all, {wer(song_counts(reference, held_out)):.2f} held out")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("all")
    run_parser = commands.add_parser("run")
    run_parser.add_argument("pipeline", choices=PIPELINES)
    run_parser.add_argument("rep", type=int)
    run_parser.add_argument("--limit", type=int, help="first N songs only, written to results/benchmark/smoke")
    commands.add_parser("summary")
    args = parser.parse_args()
    if args.command == "all":
        run_all()
    elif args.command == "run":
        run(args.pipeline, args.rep, args.limit)
    else:
        summary()
