"""Download every SEP-28k episode and convert it to 16 kHz mono WAV.

Replaces Apple's download_audio.py, which shells out to wget (missing on
Windows) and does not record failures. The ffmpeg conversion is the same:
-ac 1 -ar 16000. Episodes whose WAV already exists are skipped, so the
script can be stopped and run again.

Writes .data/reports/download_report.csv with one row per episode.

Usage: python -m data.download [--workers 4]
"""

import argparse
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from .config import DOWNLOAD_REPORT, EPISODES_CSV, OVERRIDES_CSV, WAV_DIR
from .io import episode_wav, read_csv, read_episodes, wav_seconds, write_csv

FIELDS = ["show", "ep_id", "url", "replaced", "status", "detail", "seconds"]
USER_AGENT = "speech3xcel-dataset-download/0.1"


def _overrides() -> dict[tuple[str, str], str]:
    if not OVERRIDES_CSV.exists():
        return {}
    return {(r["show"], r["ep_id"]): r["new_url"]
            for r in read_csv(OVERRIDES_CSV) if r["status"] in ("candidate", "verified")}


def _fetch(url: str, dest: Path) -> None:
    with requests.get(url, stream=True, timeout=(20, 120), headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        kind = r.headers.get("Content-Type", "")
        if kind.startswith("text/"):
            raise ValueError(f"got {kind}, not audio")
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def _one(ep: dict, url: str, replaced: bool) -> dict:
    row = {"show": ep["show"], "ep_id": ep["ep_id"], "url": url, "replaced": replaced,
           "status": "ok", "detail": "", "seconds": ""}
    wav = episode_wav(WAV_DIR, ep["show"], ep["ep_id"])
    if wav.exists():
        row.update(detail="already downloaded", seconds=f"{wav_seconds(wav):.2f}")
        return row
    wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "source"
        try:
            _fetch(url, src)
        except requests.HTTPError as e:
            return {**row, "status": "http_error", "detail": str(e.response.status_code)}
        except (requests.RequestException, ValueError) as e:
            return {**row, "status": "fetch_error", "detail": type(e).__name__ + ": " + str(e)[:200]}
        part = wav.with_suffix(".part.wav")
        done = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                               "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(part)],
                              capture_output=True, text=True)
        if done.returncode != 0:
            part.unlink(missing_ok=True)
            return {**row, "status": "ffmpeg_error", "detail": done.stderr.strip()[:200]}
        part.replace(wav)
    row["seconds"] = f"{wav_seconds(wav):.2f}"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    overrides = _overrides()
    jobs = []
    for ep in read_episodes(EPISODES_CSV):
        new = overrides.get((ep["show"], ep["ep_id"]))
        jobs.append((ep, new or ep["url"], new is not None))

    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_one, *job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            print(f"[{i}/{len(jobs)}] {row['show']} {row['ep_id']}: {row['status']} {row['detail']}", flush=True)

    rows.sort(key=lambda r: (r["show"], int(r["ep_id"])))
    write_csv(DOWNLOAD_REPORT, rows, FIELDS)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"{ok}/{len(rows)} episodes available -> {DOWNLOAD_REPORT}")


if __name__ == "__main__":
    main()
