"""Check that each replacement file is the audio the labels were made on.

Run after download.py. For every "candidate" in url_overrides.csv:

1. Length. The episode must be at least as long as its last labelled clip.
2. Alignment. Clips where most annotators heard no speech, and no music,
   should be among the quietest clips of their episode. If the file had gained an intro or
   an ad since 2021, the timestamps would shift and those clips would land
   on speech. The script also scans the whole show at a range of offsets;
   the quiet-clip separation should peak at offset 0.
3. Listening sample. A few clips per show are copied to
   .data/reports/spotcheck/ with their labels, to be checked by ear.

Candidates that pass become "verified"; the rest become "rejected" with a
note. build_splits.py uses only verified replacements.

Usage: python -m data.verify_replacements
"""

import random
from collections import defaultdict

import numpy as np

from .config import CLIPS_CSV, OVERRIDES_CSV, REPORT_DIR, SAMPLE_RATE, WAV_DIR
from .io import clip_wav, episode_wav, read_csv, read_wav, write_csv, write_wav
from .labels import votes

OFFSETS_S = (-30, -10, -5, -2, -1, 0, 1, 2, 5, 10, 30)
# A no-speech clip must sit in the quietest 20% of its episode.
QUIET_PERCENTILE = 20.0
SPOTCHECK_PER_SHOW = 8


def _rms_db(audio: np.ndarray, start: int, stop: int) -> float | None:
    if start < 0 or stop > len(audio):
        return None
    seg = audio[start:stop].astype(np.float64)
    return 10 * np.log10(np.mean(seg ** 2) + 1e-9)


def _is_silent(clip: dict) -> bool:
    # Music counts as "no speech" in SEP-28k but is loud, so it can't be used here.
    return votes(clip, "NoSpeech") >= 2 and votes(clip, "Music") < 2


def _auc(quiet: list[float], speech: list[float]) -> float:
    """Probability that a random no-speech clip is quieter than a random speech clip."""
    q, s = np.asarray(quiet)[:, None], np.asarray(speech)[None, :]
    return float(np.mean((q < s) + 0.5 * (q == s)))


def main() -> None:
    overrides = read_csv(OVERRIDES_CSV)
    clips_by_ep = defaultdict(list)
    for c in read_csv(CLIPS_CSV):
        clips_by_ep[(c["Show"], c["EpId"])].append(c)

    show_energy = defaultdict(lambda: defaultdict(lambda: ([], [])))  # show -> offset -> (quiet, speech)
    for o in overrides:
        if o["status"] != "candidate":
            continue
        key = (o["show"], o["ep_id"])
        wav = episode_wav(WAV_DIR, *key)
        if not wav.exists():
            o["notes"] = "not downloaded yet"
            continue
        audio = read_wav(wav)
        clips = clips_by_ep[key]
        last_stop = max(int(c["Stop"]) for c in clips)
        notes = []
        if last_stop > len(audio):
            notes.append(f"shorter than labels ({len(audio) / SAMPLE_RATE:.1f}s < {last_stop / SAMPLE_RATE:.1f}s)")

        for off in OFFSETS_S:
            shift = off * SAMPLE_RATE
            for c in clips:
                e = _rms_db(audio, int(c["Start"]) + shift, int(c["Stop"]) + shift)
                if e is None:
                    continue
                if _is_silent(c):
                    show_energy[o["show"]][off][0].append(e)
                elif votes(c, "NoStutteredWords") >= 2:
                    show_energy[o["show"]][off][1].append(e)

        energies = np.array([_rms_db(audio, int(c["Start"]), int(c["Stop"])) for c in clips], dtype=float)
        cutoff = np.nanpercentile(energies, QUIET_PERCENTILE)
        loud_quiet = [c["ClipId"] for c, e in zip(clips, energies)
                      if _is_silent(c) and e > cutoff]
        if loud_quiet:
            notes.append(f"no-speech clips not quiet: {', '.join(loud_quiet)}")

        o["status"] = "rejected" if notes else "verified"
        o["notes"] = "; ".join(notes) or f"length ok; {sum(_is_silent(c) for c in clips)} no-speech clips quiet"
        print(o["show"], o["ep_id"], o["status"], o["notes"])

    write_csv(OVERRIDES_CSV, overrides, list(overrides[0].keys()))

    for show, by_offset in show_energy.items():
        print(f"\n{show}: separation of no-speech vs speech clips by offset (1.0 = perfect)")
        for off in OFFSETS_S:
            quiet, speech = by_offset[off]
            if quiet and speech:
                print(f"  {off:+4d}s  AUC {_auc(quiet, speech):.3f}  ({len(quiet)} no-speech clips)")
        _spotcheck(show, clips_by_ep, overrides)


def _spotcheck(show: str, clips_by_ep: dict, overrides: list[dict]) -> None:
    eps = [o["ep_id"] for o in overrides if o["show"] == show and o["status"] == "verified"]
    pool = [c for ep in eps for c in clips_by_ep[(show, ep)]
            if any(votes(c, k) >= 2 for k in ("Interjection", "WordRep", "SoundRep", "NoSpeech"))]
    out = REPORT_DIR / "spotcheck" / show
    rows = []
    for c in random.Random(0).sample(pool, min(SPOTCHECK_PER_SHOW, len(pool))):
        audio = read_wav(episode_wav(WAV_DIR, show, c["EpId"]))
        path = clip_wav(out, show, c["EpId"], c["ClipId"])
        write_wav(path, audio[int(c["Start"]):int(c["Stop"])])
        heard = [k for k in ("Interjection", "WordRep", "SoundRep", "Prolongation", "Block", "NoSpeech")
                 if votes(c, k) >= 2]
        rows.append({"file": path.name, "labels": " + ".join(heard)})
    write_csv(out / "labels.csv", rows, ["file", "labels"])
    print(f"  {len(rows)} listening clips -> {out}")


if __name__ == "__main__":
    main()
