#!/usr/bin/env python3
"""Download all recordings from the Lift Open Apple Watch Strength IMU Dataset.

Usage:
    python3 community-dataset/scripts/download_dataset.py
    python3 community-dataset/scripts/download_dataset.py --out ml/data/watch/community
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync the Lift Open Wrist IMU Dataset locally.")
    parser.add_argument(
        "--base-url",
        default="https://kinetix-open-dataset.lift-app.workers.dev",
        help="Base URL of the Lift Open Dataset Worker",
    )
    parser.add_argument("--out", default="ml/data/watch/community", help="Destination directory for CSV + meta.json")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "LiftDatasetDownloader/1.0"}

    def fetch(url: str) -> bytes:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as resp:
            return resp.read()

    manifest = json.loads(fetch(f"{base}/index.json").decode("utf-8"))

    submissions = manifest.get("submissions", [])
    downloaded = 0
    for item in submissions:
        sid = item["submission_id"]
        csv_path = out / f"{sid}.csv"
        meta_path = out / f"{sid}.meta.json"
        if not csv_path.exists():
            csv_path.write_bytes(gzip.decompress(fetch(item["imu_url"])))
            downloaded += 1
        if not meta_path.exists():
            meta_path.write_bytes(fetch(item["meta_url"]))

    print(f"Synced {len(submissions)} total workouts ({downloaded} newly downloaded) into {out}")


if __name__ == "__main__":
    main()
