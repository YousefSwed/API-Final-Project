"""Song -> vocals -> post-processing -> overlapping windows or vocal clips -> Whisper -> lyrics."""
import functools
import json
import math
import os
import random
import threading
from pathlib import Path

import noisereduce
import numpy as np
import pynvml
import soundfile as sf
import torch

# CTranslate2 finds CUDA 12 by DLL name, and the cu128 torch wheel bundles those DLLs here.
os.environ["PATH"] = os.pathsep.join([str(Path(torch.__file__).parent / "lib"), os.environ["PATH"]])

from demucs.apply import apply_model
from demucs.pretrained import get_model
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.audio import decode_audio
from huggingface_hub import snapshot_download

DATA = Path("data/jam-alt")
VOCALS = Path("cache/vocals/htdemucs")
# An input name's prefix picks the separator: "vocals" and "mixback20" are HTDemucs, "mdxvocals" is mdx_extra.
SEPARATORS = {"": "htdemucs", "mdx": "mdx_extra"}
SAMPLE_RATE = 16000
WINDOW_S = 30.0
OVERLAP_S = 6.0
TUNING_SONGS_PER_LANGUAGE = 5
# Vocal activity settings from Syed et al.
RMS_HOP = 512
RMS_THRESHOLD = 0.1
RMS_MIN_SILENCE_S = 1.0
RMS_PAD_S = 0.2
RMS_MIN_CUT_SILENCE_S = 0.098
GATE_FADE_FRAMES = 3  # About 100 ms at this hop, enough to stop the cuts clicking.


def fetch_dataset():
    snapshot_download(
        "jamendolyrics/jam-alt",
        repo_type="dataset",
        revision="v1.4.0",
        local_dir=DATA,
        allow_patterns=["metadata.jsonl", "subsets/*/audio/*.mp3"],
    )


def load_songs():
    """All songs in a fixed order, because a seed only reproduces a run in the same order."""
    with open(DATA / "metadata.jsonl", encoding="utf-8") as file:
        songs = [json.loads(line) for line in file]
    return sorted(songs, key=lambda song: song["name"])


def tuning_split(songs):
    """The songs for choosing settings, and the rest, held out for claims about new methods."""
    rng = random.Random(0)
    tuning = []
    for language in sorted({song["language"] for song in songs}):
        same_language = [song for song in songs if song["language"] == language]
        tuning += rng.sample(same_language, TUNING_SONGS_PER_LANGUAGE)
    return tuning, [song for song in songs if song not in tuning]


def load_audio(path):
    """Mono 16 kHz float32. Mix and vocals both come through here so they stay sample-aligned."""
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


def input_parts(input_name):
    """The separator and the post-processing an input asks for: "mdxmixback20" is mdx_extra, then mixback20."""
    prefix = "mdx" if input_name.startswith("mdx") else ""
    return SEPARATORS[prefix], input_name[len(prefix):]


@functools.cache
def demucs_model(name="htdemucs"):
    return get_model(name).cuda().eval()


def demucs_vocals(model, left, right):
    """The vocals, stereo at the model's sample rate, from both channels of a song at that rate."""
    wav = torch.from_numpy(np.stack([left, right]))
    # Same normalisation as the demucs command line.
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std()
    with torch.no_grad():
        sources = apply_model(model, ((wav - mean) / std)[None], device="cuda", progress=False)[0]
    vocals = (sources[model.sources.index("vocals")].cpu() * std + mean).numpy()
    del sources
    torch.cuda.empty_cache()
    return vocals


def write_vocals(path, vocals, samplerate):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, vocals.T.clip(-1, 1), samplerate, subtype="PCM_24")


def separate(song_path, out_dir, model_name="htdemucs"):
    """Write the song's vocals from a Demucs model once and return their path."""
    out_path = Path(out_dir) / f"{Path(song_path).stem}.flac"
    if out_path.exists():
        return out_path

    model = demucs_model(model_name)
    left, right = decode_audio(str(song_path), sampling_rate=model.samplerate, split_stereo=True)
    write_vocals(out_path, demucs_vocals(model, left, right), model.samplerate)
    return out_path


def fixed_windows(duration, window=WINDOW_S, overlap=OVERLAP_S):
    """Overlapping windows, in seconds, that cover the whole song."""
    starts = np.arange(0, max(duration - overlap, 1e-6), window - overlap)
    return [{"start": float(s), "end": min(float(s) + window, duration)} for s in starts]


def merge_windows(windows, words_per_window):
    """Give each overlap's first half to the earlier window and its second half to the later one."""
    merged = []
    for i, (window, words) in enumerate(zip(windows, words_per_window)):
        left = (window["start"] + windows[i - 1]["end"]) / 2 if i else -math.inf
        right = (windows[i + 1]["start"] + window["end"]) / 2 if i + 1 < len(windows) else math.inf
        merged += [w for w in words if left <= (w.start + w.end) / 2 < right]
    return merged


def frame_rms(audio, frame=2048, hop=RMS_HOP):
    """librosa.feature.rms with its defaults, since one formula doesn't justify the dependency."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, frame // 2), frame)[::hop]
    return np.sqrt((frames**2).mean(1))


def vocal_segments(vocals):
    """Sample ranges of singing. Port of get_speech_timestamps_rms from Syed et al.'s mss-alt."""
    hop = RMS_HOP
    pad = SAMPLE_RATE * RMS_PAD_S
    max_samples = SAMPLE_RATE * WINDOW_S - hop - 2 * pad
    min_silence = SAMPLE_RATE * RMS_MIN_SILENCE_S
    min_cut_silence = SAMPLE_RATE * RMS_MIN_CUT_SILENCE_S
    rms = frame_rms(vocals)
    levels = rms / rms.max()

    triggered = False
    speeches = []
    current = {}
    temp_end = prev_end = next_start = 0

    for i, level in enumerate(levels):
        position = hop * i
        if level >= RMS_THRESHOLD and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = position

        if level >= RMS_THRESHOLD and not triggered:
            triggered = True
            current["start"] = position
            continue

        if triggered and position - current["start"] > max_samples:
            if prev_end:
                current["end"] = prev_end
                speeches.append(current)
                current = {}
                if next_start < prev_end:
                    triggered = False
                else:
                    current["start"] = next_start
                prev_end = next_start = temp_end = 0
            else:
                # No silence to cut at, so cut at the quietest frame of the segment's second half.
                first = current["start"] // hop
                middle = first + (i + 1 - first) // 2
                quietest = levels[middle : i + 1]
                cut = hop * (middle + int(np.flatnonzero(quietest == quietest.min())[-1]))
                current["end"] = cut
                speeches.append(current)
                current = {"start": cut}
                prev_end = next_start = temp_end = 0
                continue

        if level < RMS_THRESHOLD and triggered:
            if not temp_end:
                temp_end = position
            if position - temp_end > min_cut_silence:
                prev_end = temp_end
            if position - temp_end < min_silence:
                continue
            current["end"] = temp_end
            if current["end"] > current["start"]:
                speeches.append(current)
            current = {}
            prev_end = next_start = temp_end = 0
            triggered = False

    if current and len(vocals) > current["start"]:
        current["end"] = len(vocals)
        speeches.append(current)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - pad))
        if i != len(speeches) - 1:
            silence = speeches[i + 1]["start"] - speech["end"]
            if silence < 2 * pad:
                speech["end"] += int(silence // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - silence // 2))
            else:
                speech["end"] = int(min(len(vocals), speech["end"] + pad))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - pad))
        else:
            speech["end"] = int(min(len(vocals), speech["end"] + pad))
    return speeches


def vocal_clips(vocals):
    """Segments joined into clips of at most 30 s, in seconds. Port of merge_segments in mss-alt."""
    segments = vocal_segments(vocals)
    if not segments:
        return []
    clips = []
    start = segments[0]["start"]
    end = 0
    for segment in segments:
        if segment["end"] - start > WINDOW_S * SAMPLE_RATE and end > start:
            clips.append({"start": start / SAMPLE_RATE, "end": end / SAMPLE_RATE})
            start = segment["start"]
        end = segment["end"]
    clips.append({"start": start / SAMPLE_RATE, "end": end / SAMPLE_RATE})
    return clips


def gate_gain(vocals):
    """Per-sample gain that mutes the frames far below the song's peak, with short fades."""
    rms = frame_rms(vocals)
    keep = (rms >= RMS_THRESHOLD * rms.max()).astype(np.float32)
    keep = np.convolve(keep, np.ones(GATE_FADE_FRAMES) / GATE_FADE_FRAMES, mode="same")
    return np.interp(np.arange(len(vocals)), RMS_HOP * np.arange(len(keep)), keep).astype(np.float32)


# No underscores in these names, because result files are split on them.
POSTPROCESSING = {
    "gate": lambda vocals, mix: vocals * gate_gain(vocals),
    "mixback5": lambda vocals, mix: vocals + 0.05 * mix,
    "mixback10": lambda vocals, mix: vocals + 0.1 * mix,
    "mixback20": lambda vocals, mix: vocals + 0.2 * mix,
    # Levels above 20 %, added after the main grid to check whether 20 % was only the largest tried.
    "mixback30": lambda vocals, mix: vocals + 0.3 * mix,
    "mixback50": lambda vocals, mix: vocals + 0.5 * mix,
    "mixback100": lambda vocals, mix: vocals + mix,
    # The gate comes last, since mixing back afterwards would refill the gaps with bleed.
    "gatemix10": lambda vocals, mix: (vocals + 0.1 * mix) * gate_gain(vocals),
    "spectral": lambda vocals, mix: noisereduce.reduce_noise(y=vocals, sr=SAMPLE_RATE),
    "spectral50": lambda vocals, mix: noisereduce.reduce_noise(y=vocals, sr=SAMPLE_RATE, prop_decrease=0.5),
}


def load_whisper(size):
    return WhisperModel(size, device="cuda", compute_type="float16")


def transcribe_native(model, audio, language, **options):
    """Whisper's own long-form mode, with the settings from Syed et al."""
    segments, _ = model.transcribe(
        audio, language=language, beam_size=5, condition_on_previous_text=False, **options
    )
    return "".join(segment.text for segment in segments)


def transcribe_clips(model, audio, language, clips, **options):
    """Native mode inside each clip, skipping the audio between clips."""
    flat = [time for clip in clips for time in (clip["start"], clip["end"])]
    return transcribe_native(model, audio, language, clip_timestamps=flat, **options)


def clip_segments_batched(model, audio, language, clips, **options):
    """Syed et al.'s decoder: one pass per clip, with no fallback and no resuming."""
    pipeline = BatchedInferencePipeline(model=model)
    segments, _ = pipeline.transcribe(
        audio, language=language, beam_size=5, clip_timestamps=clips, batch_size=8, **options
    )
    return list(segments)


def transcribe_clips_batched(model, audio, language, clips, **options):
    return "".join(segment.text for segment in clip_segments_batched(model, audio, language, clips, **options))


def transcribe_windows(model, audio, language, windows, **options):
    """Decode each window independently, then merge their words.

    The sequential decoder resumes where Whisper stopped early inside a window. A single batched
    decode doesn't, and it dropped half the words of the vocals on one test song.
    """
    words_per_window = []
    for window in windows:
        clip = audio[int(window["start"] * SAMPLE_RATE) : int(window["end"] * SAMPLE_RATE)]
        segments, _ = model.transcribe(
            clip,
            language=language,
            beam_size=5,
            condition_on_previous_text=False,
            word_timestamps=True,
            **options,
        )
        words = [word for segment in segments for word in segment.words]
        for word in words:
            word.start += window["start"]
            word.end += window["start"]
        words_per_window.append(words)
    return merge_windows(windows, words_per_window)


class PeakGpuMemory:
    """Peak extra GPU memory in GB, read from the driver because torch can't see CTranslate2's."""

    def __enter__(self):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.baseline = self.peak = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._poll)
        self.thread.start()
        return self

    def _poll(self):
        while not self.done.wait(0.05):
            self.peak = max(self.peak, pynvml.nvmlDeviceGetMemoryInfo(self.handle).used)

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        self.gb = (self.peak - self.baseline) / 1e9
