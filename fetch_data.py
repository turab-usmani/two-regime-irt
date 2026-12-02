"""Download the Measurement Data Bank files used in the paper, pinned to one snapshot.

Writes the six local development suites to starting_kit/data/<suite>/{items,subjects,response}.parquet,
the layout every script in this repository reads. With --with-bank it also caches the formatted tables
of every suite (about 1.2 GB), which build_v8_all.py and list_v8_suites.py need.

Usage:
    python fetch_data.py               # six local suites only (enough for all tables in the paper)
    python fetch_data.py --with-bank   # also the full bank, for rebuilding v8 or the 83-suite list

Set HF_TOKEN in your environment if the dataset requires authentication.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "aims-foundations/measurement-db"
REVISION = "54074453da7b9911be0f48e4c560be547bc84d21"
LOCAL_SIX = ["matharena", "mmdocrag", "multi_swebench", "real_webagents", "researchcodebench", "swe_rebench"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-bank", action="store_true", help="also cache formatted tables for all suites")
    args = ap.parse_args()

    patterns = ["tabular_checkpoint.json"] + [f"{b}/formatted_tables/*.parquet" for b in LOCAL_SIX]
    if args.with_bank:
        patterns.append("*/formatted_tables/*.parquet")

    snap = Path(snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        allow_patterns=patterns,
        token=os.environ.get("HF_TOKEN"),
    ))

    out = Path(__file__).resolve().parent / "starting_kit" / "data"
    for b in LOCAL_SIX:
        src = snap / b / "formatted_tables"
        dst = out / b
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "items.parquet", dst / "items.parquet")
        shutil.copy(src / "subjects.parquet", dst / "subjects.parquet")
        shutil.copy(src / "responses.parquet", dst / "response.parquet")
        print(f"{b}: written to {dst}")
    print(f"Snapshot cached at {snap}")


if __name__ == "__main__":
    main()
