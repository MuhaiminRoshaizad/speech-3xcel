"""Find current URLs for episodes whose original link is dead.

Replacements come only from the publisher's own current feed or server.
Mirrors and archives are not used. Every candidate is written to
url_overrides.csv with its evidence, as status "candidate". It becomes
"verified" or "rejected" only after verify_replacements.py has checked the
downloaded audio.

Stuttering is Cool: the original links went through Google's feedproxy,
which has shut down. The podcast's own feed now serves the same file names
through blubrry, which redirects to stutteringiscool.com/sound/<file>.

Strong Voices (SoundCloud account deleted) and I Stutter So What (origin
server down) have no current source, so they get no candidates.

Usage: python -m data.find_replacements
"""

import posixpath
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import requests

from .config import EPISODES_CSV, OVERRIDES_CSV
from .io import read_episodes, write_csv

SIC_FEED = "https://feeds.feedburner.com/StutteringIsCool"
SIC_SERVER = "https://media.blubrry.com/stutteringiscool/stutteringiscool.com/sound/"

# SEP-28k was released in February 2021. A file last modified before then
# cannot have been re-edited since the labels were made.
DATASET_RELEASE = "2021-02-24"

FIELDS = ["show", "ep_id", "old_url", "new_url", "found_in", "feed_title", "last_modified", "bytes", "status", "notes"]


def _filename(url: str) -> str:
    return posixpath.basename(urlparse(url).path)


def _feed_items(url: str) -> dict[str, tuple[str, str]]:
    root = ET.fromstring(requests.get(url, timeout=60).content)
    items = {}
    for item in root.iter("item"):
        enc = item.find("enclosure")
        if enc is not None:
            items[_filename(enc.get("url")).lower()] = (enc.get("url"), item.findtext("title") or "")
    return items


def _head(url: str) -> requests.Response:
    return requests.head(url, allow_redirects=True, timeout=60)


def main() -> None:
    feed = _feed_items(SIC_FEED)
    rows = []
    for ep in read_episodes(EPISODES_CSV):
        if "feedproxy.google.com" not in ep["url"]:
            continue
        name = _filename(ep["url"])
        if name.lower() in feed:
            new_url, title, found_in = feed[name.lower()][0], feed[name.lower()][1], "current RSS feed"
        else:
            # Older episodes have dropped out of the feed but are still on the publisher's server.
            new_url, title, found_in = SIC_SERVER + name, "", "publisher server"
        r = _head(new_url)
        modified = r.headers.get("Last-Modified", "")
        notes = []
        if r.status_code != 200 or not r.headers.get("Content-Type", "").startswith("audio/"):
            notes.append(f"HTTP {r.status_code} {r.headers.get('Content-Type', '')}")
        if modified and parsedate_to_datetime(modified).date().isoformat() >= DATASET_RELEASE:
            notes.append("modified after SEP-28k release")
        if not modified:
            notes.append("no Last-Modified header")
        rows.append({
            "show": ep["show"], "ep_id": ep["ep_id"], "old_url": ep["url"], "new_url": r.url,
            "found_in": found_in, "feed_title": title, "last_modified": modified,
            "bytes": r.headers.get("Content-Length", ""),
            "status": "rejected" if notes else "candidate", "notes": "; ".join(notes),
        })
        print(ep["show"], ep["ep_id"], rows[-1]["status"], rows[-1]["notes"])
    write_csv(OVERRIDES_CSV, rows, FIELDS)
    print(f"{sum(r['status'] == 'candidate' for r in rows)} candidates, "
          f"{sum(r['status'] == 'rejected' for r in rows)} rejected -> {OVERRIDES_CSV.name}")


if __name__ == "__main__":
    main()
