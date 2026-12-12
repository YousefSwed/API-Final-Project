"""One song end to end, plus the checks later phases rely on.

Run after `experiment.py prepare` with: uv run python -u smoke.py
"""
import time

from alt_eval import compute_metrics

from pipeline import (
    DATA,
    SAMPLE_RATE,
    VOCALS,
    PeakGpuMemory,
    fixed_windows,
    load_audio,
    load_songs,
    load_whisper,
    separate,
    transcribe_native,
    transcribe_windows,
)

SONG = "HILA_-_Give_Me_the_Same"


def timed(label, duration, work):
    start = time.perf_counter()
    result = work()
    seconds = time.perf_counter() - start
    print(f"{label:28} {seconds:6.1f} s  {duration / seconds:5.1f}x realtime")
    return result


def main():
    rows = load_songs()
    song = next(row for row in rows if row["name"] == SONG)
    language = song["language"]
    print(f"{len(rows)} songs, testing {SONG} ({language}, {song['genre']})")

    mix_path = DATA / song["file_name"]
    mix = load_audio(mix_path)
    duration = len(mix) / SAMPLE_RATE

    vocals = load_audio(timed("HTDemucs separation", duration, lambda: separate(mix_path, VOCALS)))
    print(f"samples: mix {len(mix)}, vocals {len(vocals)}")
    assert len(mix) == len(vocals), "mix and vocals must stay aligned for mix-back"

    windows = fixed_windows(duration)
    print(f"{duration:.1f} s song, {len(windows)} windows")

    def wer(text):
        metrics = compute_metrics([song["text"]], [text], languages=[language], include_other=False)
        return f"WER {metrics['WER']:.3f}  S{metrics['substitutions']} D{metrics['deletions']} I{metrics['insertions']}"

    def words_to_text(words):
        return "".join(word.word for word in words)

    for size in ("tiny", "large-v2"):
        with PeakGpuMemory() as memory:
            model = load_whisper(size)
            for name, audio in (("mix", mix), ("vocals", vocals)):
                words = timed(
                    f"{size} {name} windows",
                    duration,
                    lambda: transcribe_windows(model, audio, language, windows),
                )
                print("   ", wer(words_to_text(words)))
                starts = [word.start for word in words]
                assert all(a <= b for a, b in zip(starts, starts[1:])), "merged words out of order"

                text = timed(
                    f"{size} {name} native",
                    duration,
                    lambda: transcribe_native(model, audio, language),
                )
                print("   ", wer(text))
        print(f"{size} peak GPU memory including model: {memory.gb:.2f} GB")
        del model

    print(words_to_text(words)[:300])


if __name__ == "__main__":
    main()
