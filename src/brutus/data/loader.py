"""
Loaders for pre-computed stellar model grids, neural networks, and offsets.
"""

import sys
import warnings
from dataclasses import dataclass

import h5py
import numpy as np

from .download import _FILTERS, _find_data_file
from .filters import ALL_FILTERS, FILTERS

__all__ = [
    "find_nn_file",
    "load_models",
    "load_offsets",
    "Filter",
    "load_filters",
    "load_vega",
]

FILTER_FILE = _FILTERS["v1"]


def find_nn_file(possible_names=("nn_c3k.h5", "nnMIST_BC.h5")):
    """
    Find the neural network model file in the brutus data directories.

    Searches for the neural network HDF5 file used for bolometric correction
    predictions in the brutus download directory (the Pooch cache, or
    ``$ASTRO_BRUTUS_DATA_DIR`` when set), then in ``data/DATAFILES`` in the
    repository.

    Parameters
    ----------
    possible_names : tuple of str, optional
        Filenames to search for, tried in order. Default is
        ``("nn_c3k.h5", "nnMIST_BC.h5")``. The first file found is returned.

    Returns
    -------
    path : pathlib.Path
        Absolute path to the neural network file.

    Raises
    ------
    FileNotFoundError
        If none of the candidate files can be found in any searched location.
    TypeError
        If `possible_names` is a single string.
    """
    if isinstance(possible_names, str):
        raise TypeError(
            "possible_names must be a tuple of file names, not a string; "
            f"use ({possible_names!r},)."
        )
    return _find_data_file(possible_names, "fetch_nns")


def load_models(
    filepath,
    filters=None,
    labels=None,
    include_ms=True,
    include_postms=True,
    include_binaries=False,
    verbose=True,
):
    """
    Load pre-computed stellar model grids and reddening coefficients.

    Parameters
    ----------
    filepath : str
        The filepath of the stellar model file (typically .h5 format).

    filters : iterable of str with length `Nfilt`, optional
        List of filters that will be loaded. If not provided, will default
        to all available filters. See the internally-defined `FILTERS` variable
        for more details on filter names. Any filters that are not available
        will be skipped over (a `UserWarning` listing the skipped names and
        the surviving column order is emitted).

    labels : iterable of str with length `Nlabel`, optional
        List of labels associated with the set of imported stellar models.
        Labels that are not in the file are skipped, with a `UserWarning`
        that lists them; the default set skips its absent labels silently.
        The default set is `['mini', 'feh', 'eep', 'smf', 'afe', 'loga',
        'logl', 'logt', 'logg', 'Mr', 'agewt']`.

    include_ms : bool, optional
        Whether to include objects on the Main Sequence (`eep <= 454`).
        The cut reads the file's `'eep'` column whatever `labels` holds.
        Default is `True`.

    include_postms : bool, optional
        Whether to include objects evolved off the Main Sequence
        (`eep > 454`). The cut reads the file's `'eep'` column whatever
        `labels` holds. Default is `True`.

    include_binaries : bool, optional
        Whether to include unresolved binaries. If `False`, only models with
        secondary mass fraction `smf == 0` are kept, read from the file's
        `'smf'` column whatever `labels` holds. A file without an `'smf'`
        column is taken to hold no binaries. Default is `False`.

    verbose : bool, optional
        Whether to print progress messages. Default is `True`.

    Returns
    -------
    models : `~numpy.ndarray` of shape `(Nmodel, Nfilt, Ncoef)`
        Array of models comprised of coefficients in each band used to
        describe the photometry as a function of reddening, parameterized
        in terms of A_V. Each model contains coefficients for:
        - Unreddened magnitude
        - Reddening vector for R_V = 0
        - Change in reddening vector as function of R_V

    labels : structured `~numpy.ndarray` with dimensions `(Nmodel, Nlabel)`
        A structured array with the labels corresponding to each model.
        Contains stellar parameters like initial mass, metallicity, age, etc.

    label_mask : structured `~numpy.ndarray` with dimensions `(1, Nlabel)`
        A structured array that masks ancillary labels associated with
        predictions (rather than those used to compute the model grid).

    Raises
    ------
    ValueError
        If ``include_ms`` and ``include_postms`` are both ``False``, if
        ``include_ms`` or ``include_postms`` is ``False`` and the file has no
        ``'eep'`` column, or if none of the requested ``filters`` exist in
        ``filepath``.

    Notes
    -----
    Models with non-finite photometric coefficients (invalid grid points
    written by older `GridGenerator` versions) are dropped so the returned
    grid is always safe to fit with `BruteForce`.

    The `label_mask` return value is a boolean structured array that is True
    for the labels used to generate the grid and False for those predicted
    from them. For example, luminosity is predicted from mass, age and
    metallicity, so the mask is False for luminosity. `StarGrid` and
    `BruteForce` do not read the mask; they identify the grid inputs by name.

    Examples
    --------
    Basic usage with default settings:

    >>> from brutus.data import load_models, fetch_grids
    >>> fetch_grids()  # Download data (first time only)
    >>> models, labels, label_mask = load_models('grid_mist_v9.h5')
    >>> print(f"Loaded {len(labels)} stellar models")
    >>> print(f"Available labels: {labels.dtype.names}")

    Loading specific filters only:

    >>> models, labels, mask = load_models(
    ...     'grid_mist_v9.h5',
    ...     filters=['PS_g', 'PS_r', 'PS_i', 'PS_z', 'PS_y']
    ... )

    Loading only main sequence stars:

    >>> models, labels, mask = load_models(
    ...     'grid_mist_v9.h5',
    ...     include_ms=True,
    ...     include_postms=False
    ... )

    Using with StarGrid for fitting:

    >>> from brutus.core import StarGrid
    >>> from brutus.analysis import BruteForce
    >>> models, labels, mask = load_models('grid_mist_v9.h5')
    >>> grid = StarGrid(models, labels)
    >>> fitter = BruteForce(grid)
    """
    if not include_ms and not include_postms:
        raise ValueError(
            "include_ms and include_postms are both False, so no models "
            "would remain."
        )

    # Initialize values.
    if filters is None:
        filters = FILTERS
    labels_defaulted = labels is None
    if labels_defaulted:
        # Every grid input is kept, also a constant one, so that StarGrid
        # can check a query against it as a one-value axis
        labels = [
            "mini",
            "feh",
            "eep",
            "smf",
            "afe",
            "loga",
            "logl",
            "logt",
            "logg",
            "Mr",
            "agewt",
        ]

    # Read in models.
    try:
        f = h5py.File(filepath, "r", libver="latest", swmr=True)
    except (OSError, ValueError):
        f = h5py.File(filepath, "r")
    with f:
        mag_coeffs_dataset = f["mag_coeffs"]

        # Find which requested filters actually exist in the file
        available_filters = list(mag_coeffs_dataset.dtype.names)
        valid_filters = [filt for filt in filters if filt in available_filters]
        missing_filters = [filt for filt in filters if filt not in available_filters]
        if not valid_filters:
            # Raise immediately because a (Nmodel, 0, 3) array would fail later
            # in StarGrid or BruteForce with an opaque shape error.
            raise ValueError(
                f"None of the requested filters {list(filters)} exist in "
                f"'{filepath}'. Available filters: {available_filters}."
            )
        if missing_filters:
            # Warn with the surviving column order so callers do not misalign
            # their original filter list against the returned columns.
            warnings.warn(
                f"Requested filters not found in '{filepath}' and skipped: "
                f"{missing_filters}. The returned model columns correspond "
                f"(in order) to: {valid_filters}.",
                UserWarning,
                stacklevel=2,
            )

        if verbose:
            sys.stderr.write(
                f"Reading entire dataset ({len(available_filters)} filters) once...\n"
            )

        # Read the structured dataset in a single HDF5 slab read before slicing
        # out requested filter fields in memory.
        mag_coeffs = mag_coeffs_dataset[:]

        if verbose:
            sys.stderr.write(
                f"Extracting {len(valid_filters)} requested filters "
                f"from memory: {valid_filters}\n"
            )

        models = np.zeros((len(mag_coeffs), len(valid_filters), 3), dtype="float32")
        for i, filt in enumerate(valid_filters):
            models[:, i] = mag_coeffs[filt]

        filters = valid_filters

        # Read in labels.
        combined_labels = np.full(
            len(models), np.nan, dtype=np.dtype([(n, np.float64) for n in labels])
        )
        label_mask = np.zeros(1, dtype=np.dtype([(n, np.bool_) for n in labels]))
        # The phase and binary cuts read the file's columns, so they apply
        # whatever labels the caller requested.
        cut_columns = {}
        try:
            # Grab "labels" (inputs).
            flabels = f["labels"][:]
            for n in flabels.dtype.names:
                if n in labels:
                    combined_labels[n] = flabels[n]
                    label_mask[n] = True
                if n in ("eep", "smf"):
                    cut_columns[n] = flabels[n]
        except KeyError:
            pass
        try:
            # Grab "parameters" (predictions from labels).
            fparams = f["parameters"][:]
            for n in fparams.dtype.names:
                if n in labels:
                    combined_labels[n] = fparams[n]
                if n in ("eep", "smf"):
                    cut_columns.setdefault(n, fparams[n])
        except KeyError:
            pass

    # Remove extraneous/undefined labels. A label is available if ANY model
    # defines it (all-NaN column = absent from the file); checking only the
    # first row would silently drop every predicted-parameter column when
    # row 0 happens to be an invalid model.
    labels2 = [
        label for label in labels if not np.all(np.isnan(combined_labels[label]))
    ]
    missing_labels = [label for label in labels if label not in labels2]
    if missing_labels and not labels_defaulted:
        warnings.warn(
            f"Requested labels not found in '{filepath}' and skipped: "
            f"{missing_labels}.",
            UserWarning,
            stacklevel=2,
        )

    # Drop rows with non-finite coefficients because grids written by older
    # GridGenerator versions can contain all-NaN rows for invalid grid points.
    sel = np.isfinite(models).all(axis=(1, 2))
    n_nonfinite = len(models) - int(sel.sum())
    if n_nonfinite > 0 and verbose:
        sys.stderr.write(
            f"Dropping {n_nonfinite} models with non-finite "
            f"photometric coefficients...\n"
        )
    eep = cut_columns.get("eep")
    if not (include_ms and include_postms) and eep is None:
        raise ValueError(
            "include_ms=False or include_postms=False needs an 'eep' "
            f"column, which '{filepath}' does not have."
        )
    if not include_ms:
        sel &= eep > 454.0
    elif not include_postms:
        sel &= eep <= 454.0

    if not include_binaries and "smf" in cut_columns:
        sel &= cut_columns["smf"] == 0.0

    # Compile results.
    combined_labels = combined_labels[labels2]
    label_mask = label_mask[labels2]

    return models[sel], combined_labels[sel], label_mask


def load_offsets(filepath, filters=None, verbose=True):
    """
    Load multiplicative photometric flux offsets for a set of filters.

    Parameters
    ----------
    filepath : str
        The filepath of the photometric offsets file (typically .txt format).

    filters : iterable of str with length `Nfilt`, optional
        List of filters that will be loaded. If not provided, will default
        to all available filters. See the internally-defined `FILTERS` variable
        for more details on filter names. A filter that is not in the file
        gets an offset of 1.0, with a `UserWarning` when the name is not in
        `FILTERS` either.

    verbose : bool, optional
        Whether to print a summary of the offsets. Default is `True`.

    Returns
    -------
    offsets : `~numpy.ndarray` of shape `(Nfilt)`
        Array of constants that will be *multiplied* to the *data* to account
        for offsets (i.e. multiplicative flux offsets). Values are typically
        close to 1.0, with deviations indicating systematic differences.

    Notes
    -----
    The offset file should contain two columns: filter names and offset values.

    Examples
    --------
    >>> from brutus.data import load_offsets
    >>> offsets = load_offsets('./data/DATAFILES/offsets_mist_v9.txt')
    >>> print(f"Loaded offsets for {len(offsets)} filters")

    >>> # Load specific filters
    >>> gri_offsets = load_offsets('./data/DATAFILES/offsets_mist_v9.txt',
    ...                            filters=['PS_g', 'PS_r', 'PS_i'])

    >>> # Check which filters have significant offsets
    >>> significant = np.abs(offsets - 1.0) > 0.01
    >>> print(f"Filters with >1% offsets: {np.sum(significant)}")
    """
    # Initialize values.
    if filters is None:
        filters = FILTERS
    Nfilters = len(filters)

    # np.loadtxt collapses a single data row to shape (2,); atleast_2d
    # promotes it back to (Nrows, 2).
    arr = np.atleast_2d(np.loadtxt(filepath, dtype="str"))
    filts, vals = arr[:, 0], arr[:, 1].astype(float)

    unknown_filters = [f for f in filters if f not in FILTERS and f not in filts]
    if unknown_filters:
        warnings.warn(
            f"Filter names {unknown_filters} are neither in brutus.FILTERS nor "
            f"in '{filepath}', so they get an offset of 1.0.",
            UserWarning,
            stacklevel=2,
        )

    # Fill in offsets where appropriate.
    offsets = np.full(Nfilters, np.nan)
    for i, filt in enumerate(filters):
        filt_idx = np.where(filts == filt)[0]  # get filter location
        if len(filt_idx) == 1:
            offsets[i] = vals[filt_idx[0]]  # insert offset
        elif len(filt_idx) == 0:
            offsets[i] = 1.0  # assume no offset if not calibrated
        else:
            raise ValueError(
                "Something went wrong when extracting "
                "offsets for filter {}.".format(filt)
            )

    if verbose:
        for filt, zp in zip(filters, offsets):
            sys.stderr.write("{0} ({1:+.2f}%)\n".format(filt, 100 * (zp - 1.0)))

    return offsets


@dataclass(frozen=True, eq=False)
class Filter:
    """
    A photometric passband, for spectral SED predictors.

    `load_filters` returns the stored ones; build one directly to use any
    other curve.

    Attributes
    ----------
    name : str
        brutus name, such as ``"2MASS_Ks"``, used for grid columns and offsets.
    mag_sys : str
        Magnitude system of the reported magnitudes, ``"AB"`` or ``"Vega"``.
    detector : str
        ``"photon"`` (integrate lambda * T * F_lambda) or ``"energy"``
        (integrate T * F_lambda).
    wavelength : numpy.ndarray
        Vacuum wavelengths of the curve [Angstrom].
    transmission : numpy.ndarray
        Transmission at `wavelength`.
    """

    name: str
    mag_sys: str
    detector: str
    wavelength: np.ndarray
    transmission: np.ndarray


def load_filters(filters=None):
    """
    Load the stored curves of brutus filters.

    The curves of all of `brutus.data.filters.ALL_FILTERS` are stored in
    ``filters_v1.h5`` (see `brutus.data.fetch_filters`).

    Parameters
    ----------
    filters : list of str, optional
        brutus filter names. Default is `brutus.data.filters.FILTERS`.

    Returns
    -------
    curves : list of Filter
        The curves, in the order of `filters`.

    Raises
    ------
    ValueError
        If a name is not in `ALL_FILTERS`, or not in the file (an outdated
        file).
    FileNotFoundError
        If the filter file is not in a brutus data directory.
    """
    if filters is None:
        filters = FILTERS
    unknown = [f for f in filters if f not in ALL_FILTERS]
    if unknown:
        raise ValueError(
            f"{unknown} are not brutus filters (brutus.data.filters.ALL_FILTERS); "
            "build a brutus.data.Filter to use another curve"
        )
    path = _find_data_file((FILTER_FILE,), "fetch_filters")
    with h5py.File(path, "r") as f:
        missing = [name for name in filters if name not in f["filters"]]
        if missing:
            raise ValueError(f"{missing} are not in {path}; the file is outdated")
        groups = [f["filters"][name] for name in filters]
        return [
            Filter(
                name,
                g.attrs["mag_sys"],
                g.attrs["detector"],
                g["wavelength"][:],
                g["transmission"][:],
            )
            for name, g in zip(filters, groups)
        ]


def load_vega():
    """
    Load the stored CALSPEC Vega spectrum ``alpha_lyr_stis_011``.

    Returns
    -------
    wavelength : numpy.ndarray
        Vacuum wavelengths [Angstrom], 900 A - 300 micron.
    flux : numpy.ndarray
        F_lambda [erg s^-1 cm^-2 A^-1].

    Raises
    ------
    FileNotFoundError
        If the filter file is not in a brutus data directory.
    """
    with h5py.File(_find_data_file((FILTER_FILE,), "fetch_filters"), "r") as f:
        return f["vega/wavelength"][:], f["vega/flux"][:]
