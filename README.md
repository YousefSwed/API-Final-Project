# When does source separation help Whisper transcribe lyrics?

Full mix, HTDemucs vocals, and vocals with 20 % of the mix added back, across Whisper tiny to large-v2 and three segmentations, on the 79 songs of Jam-ALT, plus extensions with higher mix-back levels, a second separator (mdx_extra) and Whisper large-v3. The paper is `paper/main.pdf` and the project page with the timed-lyrics demo is `docs/`, served by GitHub Pages at https://yousefswed.github.io/API-Final-Project/.

## Setup

Python 3.12 through [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (8 GB is enough for large-v2).

```bash
uv sync
```

## Reproduce

```bash
uv run python experiment.py prepare                              # download Jam-ALT v1.4.0, separate the vocals
uv run python experiment.py prepare --separator mdx_extra        # extension: the second separator (7.3 GB peak)
uv run python experiment.py run large-v2 mixback20 rms_batched --seed 0
uv run python report.py                                          # every result file in results/
uv run python report.py extensions                               # the extensions, corrected in their own families
uv run python figures.py                                         # paper tables and figures, site data
uv run python demo.py --site                                     # demo data and audio for docs/
latexmk -pdf -cd paper/main.tex                                  # then copy paper/main.pdf to docs/paper.pdf
uv run python test_pipeline.py
uv run python benchmark.py all                                   # end-to-end timing, 3 runs per pipeline, about 2 hours
uv run python benchmark.py summary > results/benchmark.txt
```

The grid is every model (`tiny`, `base`, `small`, `medium`, `large-v2`) with every input (`mix`, `vocals`, `mixback20`) and segmentation (`native`, `windows`, `rms`), except that large-v2 uses `rms_batched` instead of `rms`. Every condition was run with seeds 0, 1 and 2 except large-v2 `rms_batched`, which is deterministic (one run). The extensions, with seed 0, are `mixback30` for tiny and large-v2; `mdxvocals` and `mdxmixback20` for tiny and large-v2; and `large-v3` with `mix`, `vocals` and `mixback20` (`native`, `windows`, `rms_batched`). Two side runs, large-v2 `mix` and `vocals` with sequential `rms` clips (seed 0), are outside the grid; the paper uses them to compare the batched and sequential clip decoders (`uv run python experiment.py run large-v2 mix rms --seed 0`, likewise for `vocals`). Run each condition in its own process, because a seed only fixes the decoding from the start of a process.

Settings were chosen on 20 tuning songs with `experiment.py tune` and `report.py tuning` / `report.py post`.

## Timed lyrics for any song

```bash
uv run python demo.py song.mp3 --language en
uv run python demo.py song.mp3 --language de --size tiny --input vocals
```

This writes an LRC file to `results/demo/`. To check the timing against Jam-ALT's line timings, run `uv run python timing.py decode` (GPU, about 45 minutes with the vocals already separated) and then `uv run python timing.py`.

## Files

- `pipeline.py`: separation, post-processing, segmentation and decoding
- `experiment.py`: runs one condition per process and records time and peak GPU memory
- `report.py`: WER, IR10, bootstrap intervals, Holm's correction, breakdowns by language and genre
- `figures.py`: LaTeX tables, figures and `docs/results.json`
- `benchmark.py`: wall-clock time of medium with separation and mix-back against large-v2 on the mix, from process start to process end, with every step timed
- `demo.py`: timed lyrics and the page's demo data
- `docs/`: the project page; to view it locally, run `uv run python -m http.server -d docs`

The five demo songs are Creative Commons songs from Jamendo through Jam-ALT. They are held-out songs whose licences allow sharing changed copies: one per language where mix-back helped large-v2, and the one where it hurt most. They are examples, not a sample, and the page credits each one.
