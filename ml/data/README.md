# Data preparation

These scripts download SEP-28k, extract the labelled clips and build speaker-independent train, dev and test manifests. Run them from `ml/`, in this order:

```
python -m data.fetch_metadata       # label and episode files, pinned to upstream commits
python -m data.find_replacements    # current URLs for dead podcast links -> url_overrides.csv
python -m data.download             # episodes as 16 kHz mono WAV, plus download_report.csv
python -m data.verify_replacements  # checks each replacement file against its labels
python -m data.extract_clips        # 3-second clips
python -m data.build_splits         # manifests and split_summary.md
```

Everything they write goes to `ml/.data/`, which is git-ignored. The raw episodes take about 32 GB and the clips about 2.6 GB. You need ffmpeg on your PATH.

## Sources

- Episode URLs come from Apple's [ml-stuttering-events-dataset](https://github.com/apple/ml-stuttering-events-dataset).
- Labels and the SEP-28k-E split come from `SEP-28k-Extended_clips.csv` in [ml-stuttering-events-dataset-extended](https://github.com/th-nuernberg/ml-stuttering-events-dataset-extended). The split is in the `SEP28k-E` column.

Both are pinned to a specific commit in `config.py`, so the labels can't change between runs.

## Labels

Each SEP-28k column records how many of the three annotators heard that event.

- An event is present when 2 or more annotators marked it.
- A clip is dropped when 2 or more annotators marked Music, NoSpeech, Unsure or DifficultToUnderstand.
- `build_splits.py` stops with an error if any speaker shows up in more than one split.

## Replacement URLs

Some podcast links in the original episode list are dead. A replacement is only accepted from the publisher's own current feed or server. Mirrors and archives are not used. `url_overrides.csv` keeps the evidence for each replacement: where it was found, the feed title, the server's Last-Modified date and the file size.

A replacement is used for training only after `verify_replacements.py` marks it `verified`. That takes three checks:

1. Date: the file was last modified before SEP-28k was released (February 2021), so it can't have been edited after the labels were made.
2. Length: the episode is at least as long as its last labelled clip.
3. Alignment: clips the annotators marked as no speech (and not music) have to be among the quietest 20% of their episode. If an intro or ad had been added since 2021, every timestamp would shift and those clips would land on speech. The script also tests the whole podcast at shifted offsets, and the quiet clips should separate best at offset 0.

It also copies a few labelled clips per podcast into `.data/reports/spotcheck/` so you can check them by ear.

Verified replacements go into train only. `build_splits.py` drops their dev and test clips, because these checks hold for a podcast as a whole but can't clear every single episode, and a misaligned episode in the test set would make the results wrong.
