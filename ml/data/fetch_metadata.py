"""Download the SEP-28k label and episode files from their pinned commits.

Usage: python -m data.fetch_metadata
"""

import requests

from .config import META_DIR, METADATA_FILES


def main() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in METADATA_FILES.items():
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        (META_DIR / name).write_bytes(r.content)
        print(f"{name}: {len(r.content):,} bytes")


if __name__ == "__main__":
    main()
