"""Paths, pinned sources and label names shared by the data scripts."""

from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ML_ROOT / ".data"
META_DIR = DATA_ROOT / "meta"
WAV_DIR = DATA_ROOT / "wavs"
CLIP_DIR = DATA_ROOT / "clips"
MANIFEST_DIR = DATA_ROOT / "manifests"
REPORT_DIR = DATA_ROOT / "reports"

# Committed, because it is the evidence behind every replaced URL.
OVERRIDES_CSV = Path(__file__).resolve().parent / "url_overrides.csv"

SAMPLE_RATE = 16_000

# Pinned to a commit so the label files cannot change under us.
_APPLE = "https://raw.githubusercontent.com/apple/ml-stuttering-events-dataset/fe954e110c8cb2216a0a99eb2bf77e8e6b8208ea"
_EXTENDED = "https://raw.githubusercontent.com/th-nuernberg/ml-stuttering-events-dataset-extended/5f599c5549a42ca11ee332a4445ee881f6fc238f"

METADATA_FILES = {
    "SEP-28k_episodes.csv": f"{_APPLE}/SEP-28k_episodes.csv",
    "SEP-28k-Extended_clips.csv": f"{_EXTENDED}/SEP-28k-Extended_clips.csv",
    # FluencyBank labels only. The audio needs TalkBank membership (docs/CHANGES.md).
    "fluencybank_labels.csv": f"{_APPLE}/fluencybank_labels.csv",
}

EPISODES_CSV = META_DIR / "SEP-28k_episodes.csv"
CLIPS_CSV = META_DIR / "SEP-28k-Extended_clips.csv"
DOWNLOAD_REPORT = REPORT_DIR / "download_report.csv"

# SEP-28k column name -> event name used in the manifests and in the app.
EVENT_COLUMNS = {
    "Block": "block",
    "Prolongation": "prolongation",
    "SoundRep": "sound_rep",
    "WordRep": "word_rep",
    "Interjection": "interjection",
}

# A clip is dropped when a majority heard any of these.
EXCLUDE_COLUMNS = ("Music", "NoSpeech", "Unsure", "DifficultToUnderstand")

ANNOTATORS = 3
MAJORITY = 2

SPLIT_COLUMN = "SEP28k-E"
SPLITS = ("train", "dev", "test")
