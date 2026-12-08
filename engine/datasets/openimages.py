from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile
import hashlib
import json
import time

from .base import DatasetSource

CONFIG = {
    "repo": "choygdev/OpenImagesV7-Unofficial-Curated-Detection",
    "tree_url": "https://huggingface.co/api/datasets/{repo}/tree/main",
    "file_url": "https://huggingface.co/datasets/{repo}/resolve/main/{path}",
    "files": ["names.txt", "attribution.csv"],
    "attempts": 3,
    "retry_seconds": 5
}


class OpenImages(DatasetSource):
    """Curated Open Images V7 on Hugging Face, CC BY images in zip shards of the dataset directory format."""

    def download(self, out_dir: Path) -> None:
        """Download names.txt, attribution.csv and every shard of the repository, and extract the shards.

        Args:
            out_dir: dataset directory to write, with names.txt, attribution.csv and the split directories.
        """
        download_dir = out_dir / "downloads"
        download_dir.mkdir(parents=True, exist_ok=True)
        record_path = download_dir / "extracted.txt"
        record_path.touch()
        extracted = set(record_path.read_text(encoding="utf-8").splitlines())

        # the top-level files of the repository, a large file has its sha256 in lfs
        tree_url = CONFIG["tree_url"].format(repo=CONFIG["repo"])

        try:
            with urlopen(tree_url, timeout=60) as response:
                entries = [entry for entry in json.load(response) if entry["type"] == "file"]
        except (OSError, HTTPException) as error:
            raise SystemExit(f"cannot list the files of {CONFIG['repo']}: {error}")

        archives = [entry for entry in entries if entry["path"].endswith(".zip")]
        total = sum(entry["size"] for entry in archives)
        print(f"{CONFIG['repo']}: {len(archives)} shards, {total / 1e9:.1f} GB")

        # the class names and the authors of the images, replaced only when the new file is whole
        for name in CONFIG["files"]:
            print(f"downloading {name}")
            (download_dir / name).unlink(missing_ok=True)
            self.fetch(CONFIG["file_url"].format(repo=CONFIG["repo"], path=name), download_dir / name)
            (download_dir / name).replace(out_dir / name)

        # one shard at a time, so that the archives take the space of one shard
        for i, entry in enumerate(archives, 1):
            key = f"{entry['path']} {entry['lfs']['oid']}"

            if key in extracted:
                print(f"[{i}/{len(archives)}] {entry['path']}: extracted before")
                continue

            print(f"[{i}/{len(archives)}] {entry['path']}: {entry['size'] / 1e9:.2f} GB")
            archive_path = download_dir / entry["path"]
            self.fetch(CONFIG["file_url"].format(repo=CONFIG["repo"], path=entry["path"]), archive_path)
            digest = hashlib.sha256()

            with archive_path.open("rb") as f:
                while chunk := f.read(1 << 20):
                    digest.update(chunk)

            # a damaged download is removed, so the next run gets it again
            if digest.hexdigest() != entry["lfs"]["oid"]:
                archive_path.unlink()
                raise SystemExit(f"{entry['path']} does not match the sha256 of the repository, run again to download it again")

            with ZipFile(archive_path) as archive:
                archive.extractall(out_dir)

            with record_path.open("a", encoding="utf-8") as f:
                f.write(f"{key}\n")

            archive_path.unlink()

        print(f"\nSaved: {out_dir}")

    def fetch(self, url: str, path: Path) -> None:
        """Download a file, continuing after the bytes already in path, and exit when it fails too often.

        Args:
            url: file url.
            path: file to write.
        """
        failures = 0
        error = None

        while failures < CONFIG["attempts"]:
            before = path.stat().st_size if path.exists() else 0
            request = Request(url, headers={"Range": f"bytes={before}-"})

            try:
                with urlopen(request, timeout=60) as response:
                    # a server without range requests sends the whole file
                    done = before if response.status == 206 else 0
                    total = done + int(response.headers.get("Content-Length", 0))

                    with path.open("ab" if done else "wb") as f:
                        while chunk := response.read(1 << 20):
                            f.write(chunk)

                # a closed connection ends the read early, and the next attempt continues
                if path.stat().st_size >= total:
                    return

            except HTTPError as http_error:
                http_error.close()
                error = http_error

                # the requested range is past the end of a complete file
                if http_error.code == 416:
                    return

                # a refused or missing file does not change on retry
                if http_error.code < 500 and http_error.code != 429:
                    raise SystemExit(f"cannot download {url}: {http_error}")

            except (OSError, HTTPException) as other_error:
                error = other_error

            # an attempt that got more bytes is not a failure, so a long file can finish after many closed connections
            after = path.stat().st_size if path.exists() else 0

            if after <= before:
                failures += 1

            if failures < CONFIG["attempts"]:
                time.sleep(CONFIG["retry_seconds"])

        raise SystemExit(f"cannot download {url} ({error}), run again to continue")
