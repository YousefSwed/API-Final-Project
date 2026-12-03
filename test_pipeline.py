"""Checks for the window arithmetic and merge. Run with: uv run python test_pipeline.py"""
from types import SimpleNamespace

import numpy as np

from pipeline import (
    POSTPROCESSING,
    SAMPLE_RATE,
    fixed_windows,
    frame_rms,
    gate_gain,
    input_parts,
    load_songs,
    merge_windows,
    tuning_split,
    vocal_clips,
    vocal_segments,
)
from demo import lrc, timed_lines
from report import holm, ir10, is_primary, song_counts, wer
from timing import timing_errors


def word(start, end):
    return SimpleNamespace(start=start, end=end)


def tone(seconds):
    return 0.5 * np.sin(np.linspace(0, 2000 * seconds, int(seconds * SAMPLE_RATE), dtype=np.float32))


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def test_fixed_windows():
    assert fixed_windows(5) == [{"start": 0.0, "end": 5}]
    assert fixed_windows(30) == [{"start": 0.0, "end": 30}]
    assert fixed_windows(31) == [{"start": 0.0, "end": 30.0}, {"start": 24.0, "end": 31}]
    windows = fixed_windows(100)
    assert [w["start"] for w in windows] == [0, 24, 48, 72]
    assert windows[-1]["end"] == 100
    assert all(w["end"] - w["start"] <= 30 for w in windows)


def test_merge_keeps_each_overlap_word_once():
    # These windows overlap from 24 to 30 s, so ownership switches at 27 s.
    windows = [{"start": 0.0, "end": 30.0}, {"start": 24.0, "end": 54.0}]
    first = [word(1, 2), word(26, 26.5), word(27.5, 28)]
    second = [word(26, 26.5), word(27.5, 28), word(40, 41)]
    assert [w.start for w in merge_windows(windows, [first, second])] == [1, 26, 27.5, 40]


def test_frame_rms_matches_librosa_framing():
    audio = silence(1)
    assert len(frame_rms(audio)) == 1 + len(audio) // 512
    assert np.isclose(frame_rms(np.ones(4096, dtype=np.float32))[2], 1)


def test_quiet_gaps_split_segments():
    vocals = np.concatenate([tone(5), silence(3), tone(5), silence(2)])
    first, second = vocal_segments(vocals)
    assert abs(first["end"] / SAMPLE_RATE - 5.2) < 0.1
    assert abs(second["start"] / SAMPLE_RATE - 7.8) < 0.1


def test_clips_join_segments_up_to_30_s():
    short_gap = vocal_clips(np.concatenate([tone(5), silence(3), tone(5)]))
    assert len(short_gap) == 1
    long_songs = vocal_clips(np.concatenate([tone(20), silence(5), tone(20)]))
    assert len(long_songs) == 2
    assert long_songs[1]["start"] > 20


def test_unbroken_singing_is_cut_below_30_s():
    clips = vocal_clips(tone(70))
    assert all(clip["end"] - clip["start"] <= 30 for clip in clips)
    assert all(a["end"] == b["start"] for a, b in zip(clips, clips[1:]))
    assert clips[0]["start"] == 0 and abs(clips[-1]["end"] - 70) < 0.01


def test_gate_mutes_only_the_quiet_part():
    vocals = np.concatenate([tone(2), 0.001 * tone(2), tone(2)])
    gain = gate_gain(vocals)
    assert len(gain) == len(vocals)
    assert gain[SAMPLE_RATE] == 1 and gain[3 * SAMPLE_RATE] == 0 and gain[5 * SAMPLE_RATE] == 1
    assert ((gain > 0) & (gain < 1)).sum() < 0.2 * SAMPLE_RATE * 2


def test_postprocessing_keeps_the_length():
    vocals, mix = tone(5), 0.5 * tone(5)
    for name, process in POSTPROCESSING.items():
        assert len(process(vocals, mix)) == len(vocals), name
        assert "_" not in name


def test_input_names_pick_separator_and_step():
    assert input_parts("vocals") == ("htdemucs", "vocals")
    assert input_parts("mixback20") == ("htdemucs", "mixback20")
    assert input_parts("mdxvocals") == ("mdx_extra", "vocals")
    assert input_parts("mdxmixback20") == ("mdx_extra", "mixback20")


def test_extensions_stay_out_of_the_main_holm_families():
    assert is_primary("tiny_mix_native") and is_primary("large-v2_mixback20_rms_batched")
    for extension in ("large-v3_mix_native", "tiny_mdxvocals_windows", "tiny_mixback50_rms", "large-v2_mix_rms"):
        assert not is_primary(extension), extension


def test_tuning_split():
    songs = load_songs()
    tuning, held_out = tuning_split(songs)
    assert len(tuning) == 20 and len(held_out) == 59
    assert {song["language"] for song in tuning} == {song["language"] for song in songs}
    assert sum(song["language"] == "es" for song in tuning) == 5


def test_only_long_blocks_count_for_ir10():
    song = {"name": "x", "language": "en", "text": "one two three four"}

    def counts(hypothesis):
        return song_counts({"songs": {"x": {"text": hypothesis}}}, [song])

    assert counts("one two three four " + "la " * 9).tolist() == [[0, 0, 9, 4, 0]]
    long_insertion = counts("one two three four " + "la " * 10)
    assert long_insertion.tolist() == [[0, 0, 10, 4, 10]]
    assert ir10(long_insertion) == 250 and wer(long_insertion) == 250
    assert counts("one two three four").tolist() == [[0, 0, 0, 4, 0]]


def test_holm_stops_at_the_first_failure():
    assert holm([(0.04, "b"), (0.001, "a")]) == ["a", "b"]
    assert holm([(0.03, "a"), (0.04, "b")]) == []
    assert holm([(0.001, "a"), (0.03, "b"), (0.04, "c")]) == ["a"]


def test_lines_break_at_pauses_sentence_ends_and_length():
    def spoken(*words):
        return [SimpleNamespace(start=s, end=s + 0.3, word=f" {w}") for s, w in words]

    lines = timed_lines(spoken((1, "one"), (1.4, "two."), (1.8, "three"), (3, "four")))
    assert [line["text"] for line in lines] == ["one two.", "three", "four"]
    assert (lines[0]["start"], lines[0]["end"]) == (1, 1.7)
    assert len(timed_lines(spoken(*[(i * 0.3, "la") for i in range(11)]))) == 2
    assert lrc([{"start": 75.5, "text": "four"}]) == "[01:15.50]four\n"


def test_line_starts_come_from_each_lines_first_matched_word():
    song = {
        "language": "en",
        "lines": [{"start": 1, "end": 2, "text": "one two"}, {"start": 5, "end": 6, "text": "three four"}],
    }
    words = [[1.1, 1.3, " one"], [1.5, 1.9, " two"], [4.8, 5.2, " three"], [7.0, 7.2, " four"]]
    starts, distances = timing_errors(song, words)
    assert np.allclose(starts, [0.1, -0.2]) and np.allclose(distances, [0, 0, 0, 1.1])
    starts, _ = timing_errors(song, [[1.1, 1.3, " one"], [5.5, 5.7, " four"]])
    assert np.allclose(starts, [0.1])  # the second line's first word was not matched


if __name__ == "__main__":
    test_fixed_windows()
    test_merge_keeps_each_overlap_word_once()
    test_frame_rms_matches_librosa_framing()
    test_quiet_gaps_split_segments()
    test_clips_join_segments_up_to_30_s()
    test_unbroken_singing_is_cut_below_30_s()
    test_gate_mutes_only_the_quiet_part()
    test_postprocessing_keeps_the_length()
    test_input_names_pick_separator_and_step()
    test_extensions_stay_out_of_the_main_holm_families()
    test_tuning_split()
    test_only_long_blocks_count_for_ir10()
    test_holm_stops_at_the_first_failure()
    test_lines_break_at_pauses_sentence_ends_and_length()
    test_line_starts_come_from_each_lines_first_matched_word()
    print("ok")
