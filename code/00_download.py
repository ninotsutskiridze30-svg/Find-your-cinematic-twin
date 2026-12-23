"""Download and safely extract the MovieLens small dataset."""

from __future__ import annotations

import zipfile
from pathlib import Path

import requests

from common import ML_DIR, RAW_DIR, ensure_directories, timed_step

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def main() -> None:
    ensure_directories()
    archive_path = RAW_DIR / "cache" / "ml-latest-small.zip"
    with timed_step("download MovieLens small"):
        if not (ML_DIR / "ratings.csv").exists():
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            if not archive_path.exists():
                response = requests.get(URL, stream=True, timeout=60)
                response.raise_for_status()
                temporary = archive_path.with_suffix(".tmp")
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                temporary.replace(archive_path)
            destination_root = RAW_DIR.resolve()
            with zipfile.ZipFile(archive_path) as archive:
                for member in archive.infolist():
                    destination = (RAW_DIR / member.filename).resolve()
                    if destination_root not in destination.parents and destination != destination_root:
                        raise ValueError(f"Unsafe path in MovieLens archive: {member.filename}")
                archive.extractall(RAW_DIR)
        required = (ML_DIR / "ratings.csv", ML_DIR / "movies.csv", ML_DIR / "links.csv")
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"MovieLens archive is missing required files: {', '.join(missing)}")


if __name__ == "__main__":
    main()
