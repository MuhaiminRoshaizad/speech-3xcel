"""Cut the labelled 3-second clips out of the downloaded episodes.

Follows Apple's extract_clips.py: Start and Stop are sample indices into the
16 kHz episode. Clips whose range runs past the end of the file are skipped
and counted, because that means the file is not the one that was labelled.

Usage: python -m data.extract_clips
"""

from collections import Counter, defaultdict

from .config import CLIP_DIR, CLIPS_CSV, WAV_DIR
from .io import clip_wav, episode_wav, read_csv, read_wav, write_wav


def main() -> None:
    by_ep = defaultdict(list)
    for c in read_csv(CLIPS_CSV):
        by_ep[(c["Show"], c["EpId"])].append(c)

    counts = Counter()
    for (show, ep_id), clips in by_ep.items():
        wav = episode_wav(WAV_DIR, show, ep_id)
        if not wav.exists():
            counts["episode missing"] += len(clips)
            continue
        audio = read_wav(wav)
        for c in clips:
            out = clip_wav(CLIP_DIR, show, ep_id, c["ClipId"])
            start, stop = int(c["Start"]), int(c["Stop"])
            if stop > len(audio):
                counts["out of range"] += 1
            elif out.exists():
                counts["already extracted"] += 1
            else:
                write_wav(out, audio[start:stop])
                counts["extracted"] += 1
    for k, v in counts.items():
        print(f"{k}: {v:,}")


if __name__ == "__main__":
    main()
