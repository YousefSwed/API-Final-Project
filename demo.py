"""Segment-timed lyrics for any song, and the data behind the project page's demo.

uv run python demo.py song.mp3 --language en
uv run python demo.py song.mp3 --language de --size tiny --input vocals
uv run python demo.py --site
"""
import argparse
import json
from pathlib import Path

import ctranslate2
import soundfile as sf

import report
from pipeline import (
    DATA,
    POSTPROCESSING,
    SAMPLE_RATE,
    VOCALS,
    clip_segments_batched,
    fixed_windows,
    load_audio,
    load_songs,
    load_whisper,
    separate,
    transcribe_windows,
    tuning_split,
    vocal_clips,
)

OUT = Path("results/demo")
SITE = Path("docs")
INPUTS = ("mix", "vocals", "mixback20")
SITE_SIZES = ("tiny", "base", "small", "medium", "large-v2", "large-v3")  # tiny first keeps its seeded run as before
# Held-out songs whose licences allow changed copies: one per language where mix-back helped
# large-v2, then the song where it hurt most.
SITE_SONGS = (
    "LUNABLIND_-_Vision__Radio_Edit_",
    "Freifliegen_-_durch.dick.und.duenn",
    "Mère_nature_-_Law'",
    "10._Disparan_-_criatura",
    "Intentando_Destacar_-_Sundayers_",
)
LINE_GAP_S = 0.5
LINE_WORDS = 10
SENTENCE_ENDS = (".", "!", "?")


def inputs(path):
    """The mix, its HTDemucs vocals, and the vocals with 20 % of the mix added back."""
    mix = load_audio(path)
    vocals = load_audio(separate(path, VOCALS))
    return {"mix": mix, "vocals": vocals, "mixback20": POSTPROCESSING["mixback20"](vocals, mix)}


def timed_words(model, size, audio, vocals, language):
    """Words from each size's decoder in the grid. Asking for word times leaves the text unchanged."""
    if size.startswith("large"):  # large-v2 and large-v3 use batched vocal-activity clips, as in the grid
        segments = clip_segments_batched(model, audio, language, vocal_clips(vocals), word_timestamps=True)
        return [word for segment in segments for word in segment.words]
    return transcribe_windows(model, audio, language, fixed_windows(len(audio) / SAMPLE_RATE))


def timed_lines(words):
    """Group words into lines at pauses, sentence ends or a length cap. Only the lines are shown."""
    lines = []
    for word in words:
        last = lines[-1] if lines else None
        if (
            last is None
            or word.start - last["end"] >= LINE_GAP_S
            or len(last["text"].split()) >= LINE_WORDS
            or last["text"].endswith(SENTENCE_ENDS)
        ):
            lines.append({"start": round(float(word.start), 2), "end": 0.0, "text": word.word.strip()})
        else:
            lines[-1]["text"] += word.word
        lines[-1]["end"] = round(float(word.end), 2)
    return lines


def lrc(lines):
    return "".join(f"[{int(line['start'] // 60):02d}:{line['start'] % 60:05.2f}]{line['text']}\n" for line in lines)


def transcribe_file(path, language, size, input_name):
    ctranslate2.set_random_seed(0)
    audio = inputs(path)
    lines = timed_lines(timed_words(load_whisper(size), size, audio[input_name], audio["vocals"], language))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{Path(path).stem}_{size}_{input_name}.lrc"
    out.write_text(lrc(lines), encoding="utf-8")
    print(lrc(lines) + f"\nwrote {out}")


def build_site():
    """Reference lyrics, timed transcripts and 16 kHz mono audio for the page's demo."""
    ctranslate2.set_random_seed(0)
    by_name = {song["name"]: song for song in load_songs()}
    held_out = tuning_split(list(by_name.values()))[1]
    songs = [by_name[name] for name in SITE_SONGS]
    for song in songs:
        # Separated and mixed-back audio are changed copies, which ND licences forbid sharing.
        assert "ND" not in song["license_type"] and song in held_out, song["name"]

    (SITE / "audio").mkdir(parents=True, exist_ok=True)
    audio = [inputs(DATA / song["file_name"]) for song in songs]
    for number, versions in enumerate(audio, 1):
        for input_name, signal in versions.items():
            sf.write(SITE / "audio" / f"{number}_{input_name}.mp3", signal.clip(-1, 1), SAMPLE_RATE)

    results = [{} for _ in songs]
    for size in SITE_SIZES:
        model = load_whisper(size)
        for song, versions, result in zip(songs, audio, results):
            for input_name in INPUTS:
                words = timed_words(model, size, versions[input_name], versions["vocals"], song["language"])
                text = "".join(word.word for word in words)
                counts = report.song_counts({"songs": {song["name"]: {"text": text}}}, [song])
                result.setdefault(size, {})[input_name] = {
                    "wer": round(float(report.wer(counts)), 1),
                    "lines": timed_lines(words),
                }
            print(f"{size} {song['name']}", flush=True)
        del model

    keys = ("title", "artist", "language", "genre", "license_type")
    site = [
        {"number": n, **{k: song[k] for k in keys}, "reference": song["lines"], "results": r}
        for n, (song, r) in enumerate(zip(songs, results), 1)
    ]
    (SITE / "demo.json").write_text(json.dumps(site, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("song", nargs="?")
    parser.add_argument("--language", help="en, de, fr, es or any other code Whisper knows")
    parser.add_argument("--size", default="large-v2")
    parser.add_argument("--input", default="mixback20", choices=INPUTS)
    parser.add_argument("--site", action="store_true")
    args = parser.parse_args()
    if args.site:
        build_site()
    elif args.song and args.language:
        transcribe_file(args.song, args.language, args.size, args.input)
    else:
        parser.error("give a song and --language, or --site")
