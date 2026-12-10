"""Fetch fixed demo assets using the system's trusted certificates."""

import hashlib
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def cache_verified_download(path, url, sha256, *, local_copy=None):
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return

    data = local_copy.read_bytes() if local_copy is not None and local_copy.is_file() else None
    if data is None or hashlib.sha256(data).hexdigest() != sha256:
        print(f"Downloading {path.name}: {url}", flush=True)
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read()
        except URLError as error:
            raise RuntimeError(f"Could not download {url}. Place the official file at {path}. {error}") from error

    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"SHA-256 did not match for {path.name}. Expected the official file from {url}.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        downloaded = Path(directory) / path.name
        downloaded.write_bytes(data)
        downloaded.replace(path)
