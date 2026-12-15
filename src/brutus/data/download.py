"""
Harvard Dataverse and Zenodo download utilities managed by Pooch.
"""

import pathlib

__all__ = [
    "fetch_isos",
    "fetch_tracks",
    "fetch_dustmaps",
    "fetch_grids",
    "fetch_offsets",
    "fetch_nns",
    "fetch_filters",
]

import pooch

# Mapping of data file names to their corresponding DOIs for citation and download
_dois = {
    "MIST_1.2_iso_vvcrit0.0.h5": "10.7910/DVN/FZMFQY/BKAG41",
    "MIST_1.2_iso_vvcrit0.4.h5": "10.7910/DVN/FZMFQY/PRGJIP",
    "MIST_1.2_EEPtrk.h5": "10.7910/DVN/JV866N/FJ5NNO",
    "bayestar2019_v1.h5": "10.7910/DVN/G49MEI/Y9UZPG",
    "grid_mist_v9.h5": "10.7910/DVN/7BA4ZG/Z7MGA7",
    "grid_mist_v8.h5": "10.7910/DVN/7BA4ZG/NKVZFT",
    "grid_bayestar_v5.h5": "10.7910/DVN/7BA4ZG/LLZP0B",
    "offsets_mist_v9.txt": "10.7910/DVN/L7D1FY/ASPSUR",
    "offsets_mist_v8.txt": "10.7910/DVN/L7D1FY/QTNKKN",
    "offsets_bs_v9.txt": "10.7910/DVN/L7D1FY/W4O6NJ",
    "nn_c3k.h5": "10.7910/DVN/MSCY2O/XHU1VJ",
}

# Provisional Zenodo hosting (DOI: 10.5281/zenodo.25561867; concept DOI:
# 10.5281/zenodo.25085424) for the filter curves. URLs/DOIs may later be
# aligned with Harvard Dataverse mirrors. Each file is fetched individually by
# Pooch so users download only what they request.
_ZENODO_RECORD = "25561867"
_ZENODO_BASE = f"https://zenodo.org/records/{_ZENODO_RECORD}/files"
_zenodo_urls = {f: f"{_ZENODO_BASE}/{f}?download=1" for f in ("filters_v1.h5",)}

# Create a Pooch data manager for robust file downloading and caching
strato = pooch.create(
    path=pooch.os_cache("astro-brutus"),  # Cache directory for downloaded files
    base_url="https://dataverse.harvard.edu/api/access/datafile/",  # Base URL for file downloads
    registry={
        # Mapping of file names to their SHA256 hashes for integrity checking
        "MIST_1.2_iso_vvcrit0.0.h5": "ac46048acb9c9c1c10f02ac1bd958a8c4dd80498923297907fd64c5f3d82cb57",
        "MIST_1.2_iso_vvcrit0.4.h5": "25d97db9760df5e4e3b65c686a04d5247cae5027c55683e892acb7d1a05c30f7",
        "MIST_1.2_EEPtrk.h5": "001558c1b32f4a85ea9acca3ad3f7332a565167da3f6164a565c3f3f05afc11b",
        "bayestar2019_v1.h5": "73064ab18f4d1d57b356f7bd8cbcc77be836f090f660cca6727da85ed973d1e6",
        "grid_mist_v9.h5": "7d128a5caded78ca9d1788a8e6551b4329aeed9ca74e7a265e531352ecb75288",
        "grid_mist_v8.h5": "b07d9c19e7ff5e475b1b061af6d1bb4ebd13e0e894fd0703160206964f1084e0",
        "grid_bayestar_v5.h5": "c5d195430393ebd6c8865a9352c8b0906b2c43ec56d3645bb9d5b80e6739fd0c",
        "offsets_mist_v9.txt": "e2c33ee4669ff4da67bcdd6e2d7551fbe4d4b3a6f95d29bb220da622304af468",
        "offsets_mist_v8.txt": "35425281b5d828431ca5ef93262cb7c6f406814b649d7e7ca4866b8203408e5f",
        "offsets_bs_v9.txt": "b5449c08eb7b894b6d9aa1449a351851ca800ef4ed461c987434a0c250cba386",
        "nn_c3k.h5": "bc86d4bf55b2173b97435d24337579a2f337e80ed050c73f1e31abcd04163259",
        # Filter curves and CALSPEC Vega spectrum
        "filters_v1.h5": "9e823d23d152c4b6c4e527020ff1a92f2e6dffe9b67f4d577fe58a228d52876a",
    },
    env="ASTRO_BRUTUS_DATA_DIR",  # Environment variable to override cache path
    retry_if_failed=3,  # Retry downloads up to 3 times if they fail
)

# Customize the URLs for each file using their DOIs (Dataverse) and Zenodo URLs
strato.urls = {
    **{
        k: f"{strato.base_url}:persistentId?persistentId=doi:{v}"
        for k, v in _dois.items()
    },
    **_zenodo_urls,
}

# File names of the options of each fetch_* function
_ISOS = {
    "MIST_1.2_vvcrit0.0": "MIST_1.2_iso_vvcrit0.0.h5",
    "MIST_1.2_vvcrit0.4": "MIST_1.2_iso_vvcrit0.4.h5",
}
_TRACKS = {"MIST_1.2_vvcrit0.0": "MIST_1.2_EEPtrk.h5"}
_DUSTMAPS = {"bayestar19": "bayestar2019_v1.h5"}
_GRIDS = {
    "mist_v9": "grid_mist_v9.h5",
    "mist_v8": "grid_mist_v8.h5",
    "bayestar_v5": "grid_bayestar_v5.h5",
}
_OFFSETS = {
    "mist_v9": "offsets_mist_v9.txt",
    "mist_v8": "offsets_mist_v8.txt",
    "bayestar_v5": "offsets_bs_v9.txt",
}
_NNS = {"c3k": "nn_c3k.h5"}
_FILTERS = {"v1": "filters_v1.h5"}


def _find_data_file(possible_names, fetcher=None):
    """Return the path of the first of `possible_names` found in a data directory.

    The search order is the brutus download directory (`strato.path`, which
    ``ASTRO_BRUTUS_DATA_DIR`` sets), then ``data/DATAFILES`` in the repository.
    `fetcher` names the ``brutus.data`` function that downloads the file, for
    the error message.
    """
    dirs = [
        strato.abspath,
        pathlib.Path(__file__).resolve().parents[3] / "data" / "DATAFILES",
    ]
    for name in possible_names:
        for directory in dirs:
            path = directory / name
            if path.is_file():  # False for a directory or a broken symlink
                return path
    hint = f" Run brutus.data.{fetcher}() to download it." if fetcher else ""
    raise FileNotFoundError(
        f"Could not find any of {list(possible_names)} in the brutus data "
        f"directory {dirs[0]} (strato.path, set by ASTRO_BRUTUS_DATA_DIR) or in "
        f"{dirs[1]}.{hint}"
    )


def _file_name(files, argument, value):
    """Return the file name of option `value` of `argument`."""
    if value not in files:
        raise ValueError(f"{argument} must be one of {list(files)}; got {value!r}.")
    return files[value]


def _fetch(name, symlink_dir):
    """
    Fetch file using Pooch, creating a symlink at symlink_dir.

    This internal helper function downloads the requested file using the
    Pooch registry and creates a symbolic link in the target directory.

    Parameters
    ----------
    name : str
        Name of the file to fetch from the registry.
    symlink_dir : str or pathlib.Path
        Directory where the symlink should be created.

    Returns
    -------
    target_path : pathlib.Path
        Path to the symlinked file in the target directory.
    """
    import os
    import shutil

    # Skip SHA256 verification only when BRUTUS_SKIP_HASH_CHECK=1 is set
    # explicitly, because keying off a generic CI variable would disable
    # integrity checks for downstream packages running in CI.
    if os.environ.get("BRUTUS_SKIP_HASH_CHECK") == "1":
        cache_path = pathlib.Path(strato.path) / name
        if cache_path.exists():
            size_mb = cache_path.stat().st_size / (1024 * 1024)
            print(
                f"    Using cached {name} ({size_mb:.1f} MB) - skipping SHA verification"
            )
            fpath = cache_path
        else:
            print(f"    {name} not in cache - downloading...")
            fpath = pathlib.Path(strato.fetch(name, progressbar=True))
    else:
        fpath = pathlib.Path(strato.fetch(name, progressbar=True))

    target_path = pathlib.Path(symlink_dir).resolve() / name
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove a dangling symlink first because Path.exists() returns False for
    # broken links and symlink_to() would otherwise raise FileExistsError.
    if target_path.is_symlink() and not target_path.exists():
        target_path.unlink()
    # Replace any pre-existing regular file whose size differs from the
    # hash-verified cache copy (such as a truncated leftover from an
    # interrupted copy).
    if target_path.exists() and not target_path.is_symlink():
        try:
            same_file = target_path.samefile(fpath)
        except OSError:
            same_file = False
        if not same_file and target_path.stat().st_size != fpath.stat().st_size:
            target_path.unlink()
    if not target_path.exists() and not target_path.is_symlink():
        try:
            target_path.symlink_to(fpath)
        except OSError:
            # Fall back to an atomic temp-file copy when the filesystem or
            # privilege level does not support symlinks.
            tmp_path = target_path.with_name(f"{target_path.name}.tmp{os.getpid()}")
            try:
                shutil.copy2(fpath, tmp_path)
                os.replace(tmp_path, target_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

    return target_path


def fetch_isos(iso="MIST_1.2_vvcrit0.0", *, target_dir="."):
    """
    Download isochrone files to target directory.

    Parameters
    ----------
    iso : str, optional
        The desired isochrone file. Available options:

        - 'MIST_1.2_vvcrit0.0' (default) : Non-rotating MIST v1.2 isochrones
        - 'MIST_1.2_vvcrit0.4' : Rotating MIST v1.2 isochrones

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded isochrone file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_isos
    >>> iso_path = fetch_isos(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded isochrones to: {iso_path}")

    >>> # Download rotating models
    >>> rotating_path = fetch_isos('MIST_1.2_vvcrit0.4', target_dir='./data/DATAFILES/')
    """
    return _fetch(_file_name(_ISOS, "iso", iso), target_dir)


def fetch_tracks(track="MIST_1.2_vvcrit0.0", *, target_dir="."):
    """
    Download EEP (Equivalent Evolutionary Point) track files to target directory.

    Parameters
    ----------
    track : str, optional
        The desired track file. Available options:

        - 'MIST_1.2_vvcrit0.0' (default) : Non-rotating MIST v1.2 tracks

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded evolutionary track file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_tracks
    >>> track_path = fetch_tracks(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded tracks to: {track_path}")
    """
    return _fetch(_file_name(_TRACKS, "track", track), target_dir)


def fetch_dustmaps(dustmap="bayestar19", *, target_dir="."):
    """
    Download 3D dust extinction map files to target directory.

    Parameters
    ----------
    dustmap : str, optional
        The desired dust map file. Available options:

        - 'bayestar19' (default) : Bayestar dust map from Green et al. (2019)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded dust map file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_dustmaps
    >>> dust_path = fetch_dustmaps(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded dust map to: {dust_path}")
    """
    return _fetch(_file_name(_DUSTMAPS, "dustmap", dustmap), target_dir)


def fetch_grids(grid="mist_v9", *, target_dir="."):
    """
    Download pre-computed stellar model grids to the target directory.

    Parameters
    ----------
    grid : str, optional
        The desired grid file. Available options:

        - 'mist_v9' (default) : MIST v1.2 with empirical corrections (v9)
        - 'mist_v8' : MIST v1.2 with empirical corrections (v8)
        - 'bayestar_v5' : Bayestar models (v5)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded stellar model grid file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_grids
    >>> grid_path = fetch_grids(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded model grid to: {grid_path}")

    >>> # Download older version
    >>> old_grid = fetch_grids('mist_v8', target_dir='./data/DATAFILES/')
    """
    return _fetch(_file_name(_GRIDS, "grid", grid), target_dir)


def fetch_offsets(grid="mist_v9", *, target_dir="."):
    """
    Download empirical photometric offset files to the target directory.

    Parameters
    ----------
    grid : str, optional
        The associated model grid for the offsets. Available options:

        - 'mist_v9' (default) : Offsets for MIST v1.2 with corrections (v9)
        - 'mist_v8' : Offsets for MIST v1.2 with corrections (v8)
        - 'bayestar_v5' : Offsets for Bayestar models (v5)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded photometric offset file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_offsets
    >>> offset_path = fetch_offsets(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded offsets to: {offset_path}")
    """
    return _fetch(_file_name(_OFFSETS, "grid", grid), target_dir)


def fetch_nns(model="c3k", *, target_dir="."):
    """
    Download pre-trained neural network model files (used for fast spectral energy
    distribution prediction) to target directory.

    Parameters
    ----------
    model : str, optional
        The desired neural network model file. Available options:

        - 'c3k' (default) : Network trained on C3K spectral models

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded neural network file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.

    Examples
    --------
    >>> from brutus.data import fetch_nns
    >>> nn_path = fetch_nns(target_dir='./data/DATAFILES/')
    >>> print(f"Downloaded neural network to: {nn_path}")
    """
    return _fetch(_file_name(_NNS, "model", model), target_dir)


def fetch_filters(version="v1", *, target_dir="."):
    """
    Download the filter curves and Vega spectrum used by spectral SED
    predictors to the target directory.

    The file holds the curve of every filter in
    `brutus.data.filters.ALL_FILTERS` and the CALSPEC Vega spectrum, read by
    `brutus.data.load_filters` and `brutus.data.load_vega`.

    Parameters
    ----------
    version : str, optional
        The desired file version. Available options:

        - 'v1' (default) : ``filters_v1.h5`` (88 survey passbands and Vega)

    target_dir : str, optional
        Keyword-only. The directory that gets a link to the downloaded file,
        or a copy where the file system has no links. The file itself is
        stored in the brutus download directory (the Pooch cache, or
        ``$ASTRO_BRUTUS_DATA_DIR`` when set). Default is ".".

    Returns
    -------
    file_path : pathlib.Path
        Path to the downloaded filter file.

    Raises
    ------
    ValueError
        If the option is not one of those listed.
    """
    return _fetch(_file_name(_FILTERS, "version", version), target_dir)
