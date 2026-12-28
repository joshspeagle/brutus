#!/usr/bin/env python
"""Download (or verify) the data files the test suite needs.

The files come from the ``test-data-v1`` release of the brutus repository, so
CI does not depend on Harvard Dataverse, where users download them. They go
into the pooch cache (``pooch.os_cache("astro-brutus")``) and are symlinked
into ``data/DATAFILES``. Pooch checks every file against the hash in
``brutus.data.download``; with a warm cache nothing is downloaded.

Usage: python .github/scripts/fetch_test_data.py
"""

import shutil
import tempfile

import pooch

from brutus.data import (
    fetch_dustmaps,
    fetch_grids,
    fetch_isos,
    fetch_nns,
    fetch_offsets,
    fetch_tracks,
)
from brutus.data.download import strato

RELEASE = "https://github.com/joshspeagle/brutus/releases/download/test-data-v1/"
DATA_DIR = "data/DATAFILES"
FETCHERS = (
    fetch_grids,
    fetch_isos,
    fetch_tracks,
    fetch_nns,
    fetch_dustmaps,
    fetch_offsets,
)
# GitHub limits a release file to 2 GiB, so the dust map is stored in parts.
SPLIT = "bayestar2019_v1.h5"
PARTS = (f"{SPLIT}.part0", f"{SPLIT}.part1")


def join_parts():
    """Download the parts of the dust map and join them in the pooch cache."""
    path = strato.abspath / SPLIT
    if path.exists() and pooch.file_hash(path) == strato.registry[SPLIT]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, open(path, "wb") as out:
        parts = pooch.create(
            path=tmp,
            base_url=RELEASE,
            registry=dict.fromkeys(PARTS),
            retry_if_failed=3,
        )
        for part in PARTS:
            with open(parts.fetch(part), "rb") as f:
                shutil.copyfileobj(f, out)


def main():
    strato.urls = {name: RELEASE + name for name in strato.registry}
    join_parts()
    for fetch in FETCHERS:
        print(f"ok: {fetch(target_dir=DATA_DIR)}", flush=True)


if __name__ == "__main__":
    main()
