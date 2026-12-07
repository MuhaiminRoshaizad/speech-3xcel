"""Build the train/dev/test manifests from the SEP-28k-E partition.

Keeps a clip only when its audio was extracted, it comes from an original
URL or a verified replacement, and it passes the exclusion filter.
Replacement audio goes into train only: its timing checks hold for the
show as a whole but can't clear a single episode, and a misaligned
episode in dev or test would make the reported results wrong. Those
clips are dropped, never moved, so the speaker split stays intact. Labels
use the 2-of-3 majority rule (labels.py). Stops with an error if any
speaker appears in more than one split.

Writes .data/manifests/manifest_{train,dev,test}.csv and
.data/reports/split_summary.md.

Usage: python -m data.build_splits
"""

from collections import Counter

from .config import (CLIP_DIR, CLIPS_CSV, EVENT_COLUMNS, MANIFEST_DIR, OVERRIDES_CSV,
                     REPORT_DIR, SPLIT_COLUMN, SPLITS)
from .io import clip_wav, read_csv, write_csv
from .labels import event_labels, is_excluded, overlapping_speakers

FIELDS = ["path", "show", "ep_id", "clip_id", "speaker", *EVENT_COLUMNS.values()]


def main() -> None:
    overrides = read_csv(OVERRIDES_CSV)
    unverified = {(o["show"], o["ep_id"]) for o in overrides if o["status"] != "verified"}
    replaced = {(o["show"], o["ep_id"]) for o in overrides if o["status"] == "verified"}
    kept = {s: [] for s in SPLITS}
    dropped = {s: Counter() for s in SPLITS}

    for c in read_csv(CLIPS_CSV):
        split = c[SPLIT_COLUMN]
        path = clip_wav(CLIP_DIR, c["Show"], c["EpId"], c["ClipId"])
        if (c["Show"], c["EpId"]) in unverified:
            dropped[split]["unverified replacement"] += 1
        elif (c["Show"], c["EpId"]) in replaced and split != "train":
            dropped[split]["replacement audio, train only"] += 1
        elif not path.exists():
            dropped[split]["no audio"] += 1
        elif is_excluded(c):
            dropped[split]["music / no speech / unsure / unclear"] += 1
        else:
            kept[split].append({"path": path.relative_to(CLIP_DIR).as_posix(), "show": c["Show"],
                                "ep_id": c["EpId"], "clip_id": c["ClipId"], "speaker": c["speaker"],
                                **event_labels(c)})

    overlap = overlapping_speakers({**r, "split": s} for s in SPLITS for r in kept[s])
    if overlap:
        raise SystemExit(f"Speaker leak between splits: {overlap}")

    for s in SPLITS:
        write_csv(MANIFEST_DIR / f"manifest_{s}.csv", kept[s], FIELDS)
    summary = _summary(kept, dropped)
    (REPORT_DIR / "split_summary.md").write_text(summary, encoding="utf-8")
    print(summary)


def _summary(kept: dict, dropped: dict) -> str:
    events = list(EVENT_COLUMNS.values())
    lines = ["| split | clips | speakers | " + " | ".join(events) + " | dropped |",
             "|---" * (len(events) + 4) + "|"]
    for s in SPLITS:
        rows = kept[s]
        pos = [sum(r[e] for r in rows) for e in events]
        why = ", ".join(f"{k}: {v:,}" for k, v in dropped[s].items())
        lines.append(f"| {s} | {len(rows):,} | {len({r['speaker'] for r in rows})} | "
                     + " | ".join(f"{p:,}" for p in pos) + f" | {why} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
