"""
Predict stellar bolometric corrections and apparent magnitudes with neural networks.

`FastNN` loads pre-trained 3-layer feedforward neural networks that evaluate
bolometric corrections from stellar atmosphere parameters and extinction
``(Teff, logg, [Fe/H], [alpha/Fe], A(V), R(V))``. `FastNNPredictor` combines
those bolometric corrections with bolometric luminosity and distance modulus to
compute apparent magnitudes across photometric filters.

Examples
--------
Basic usage for SED prediction:

>>> from brutus.core.neural_nets import FastNNPredictor
>>> from brutus.data.filters import FILTERS
>>>
>>> # Initialize predictor for specific filters
>>> predictor = FastNNPredictor(filters=['PS_g', 'PS_r', 'PS_i', 'PS_z'])
>>>
>>> # Predict SED for a solar-type star at 1 kpc
>>> sed = predictor.sed(logt=3.76, logg=4.44, feh_surf=0.0,
...                     logl=0.0, afe=0.0, av=0.1, rv=3.1, dist=1000)
>>> print(f"Predicted magnitudes: {sed}")

Notes
-----
The neural networks require pre-trained model files containing weights, biases,
and input scaling parameters. `brutus.data.fetch_nns` downloads the default
file, and `brutus.data.find_nn_file` finds it.
"""

import os
import sys

import h5py
import numpy as np

from ..data.filters import FILTERS
from ..data.loader import find_nn_file

__all__ = ["FastNN", "FastNNPredictor"]


def _check_predictor_filters(predictor, filters):
    """Return the filters of `predictor`, which `filters` must match."""
    if predictor is None:
        return filters
    pfilt = np.asarray(predictor.filters)
    if filters is not None and not np.array_equal(np.asarray(filters), pfilt):
        raise ValueError(
            f"filters {list(filters)} do not match the provided predictor's "
            f"filters {list(pfilt)}"
        )
    return pfilt


class FastNN:
    """
    Evaluate neural network bolometric corrections from stellar parameters.

    Loads pre-trained neural network weights, biases, and input scaling bounds
    for a set of photometric filters and evaluates bolometric corrections via a
    3-layer feedforward network.

    Parameters
    ----------
    filters : list of str, optional
        The names of filters that photometry should be computed for.
        If not provided, all available filters will be used. Filter names
        should match those defined in `brutus.data.filters.FILTERS`.

    nnfile : str, optional
        Path to the neural network file containing pre-trained weights
        and biases. If not provided, `brutus.data.find_nn_file` looks it up
        in the brutus data directories; `brutus.data.fetch_nns` downloads it.

    verbose : bool, optional
        Whether to print initialization progress messages to stderr.
        Default is `True`.

    Attributes
    ----------
    w1, w2, w3 : numpy.ndarray
        Neural network weight matrices for each layer.

    b1, b2, b3 : numpy.ndarray
        Neural network bias vectors for each layer.

    xmin, xmax : numpy.ndarray
        Minimum and maximum values for input parameter scaling.

    xspan : numpy.ndarray
        Range of input parameters (xmax - xmin).

    Notes
    -----
    The neural network architecture is a 3-layer feedforward network with
    sigmoid activation functions. Input parameters are scaled to [0,1] range
    before evaluation.

    Expected input parameters (in order):

    - Teff : Effective temperature in Kelvin (linear, NOT log10;
      `FastNNPredictor.sed` converts its `logt` argument via `10**logt`
      before calling the network)
    - log g : Surface gravity in cgs units
    - [Fe/H] : Surface metallicity (log scale)
    - [α/Fe] : Alpha enhancement (log scale)
    - Av : V-band extinction in magnitudes
    - Rv : Reddening parameter R(V) = A(V)/E(B-V)

    `encode` and `nneval` perform NO bounds checking: inputs outside the
    training ranges (`xmin`/`xmax`) silently produce extrapolated garbage.
    Use `FastNNPredictor.sed`/`sed_batch`, which validate bounds and return
    NaN for out-of-range parameters.
    """

    def __init__(self, filters=None, nnfile=None, verbose=True):

        # Initialize values.
        if filters is None:
            filters = np.array(FILTERS)
        if nnfile is None:
            nnfile = find_nn_file()
        # nnMIST_BC.h5 is the earlier name of the nn_c3k.h5 network.
        name = os.path.splitext(os.path.basename(nnfile))[0]
        self.sed_model = "nn_c3k" if name == "nnMIST_BC" else name

        # Read in NN data.
        if verbose:
            sys.stderr.write("Initializing FastNN predictor...")
        self._load_NN(filters, nnfile)
        if verbose:
            sys.stderr.write("done!\n")

    def _load_NN(self, filters, nnfile):
        """
        Load neural network weights and biases from HDF5 file.

        This method reads the pre-trained neural network parameters for each
        specified filter from the HDF5 file. Each filter has its own trained
        network with identical architecture but different weights.

        Parameters
        ----------
        filters : array-like
            List of filter names to load networks for.

        nnfile : str, optional
            Path to HDF5 file containing neural network data.

        Raises
        ------
        ValueError
            If a filter is not in `nnfile`, or if the neural networks have
            inconsistent input parameter ranges across different filters.

        Notes
        -----
        The HDF5 file is expected to have the following structure:
        - /{filter}/w1, w2, w3 : weight matrices for layers 1, 2, 3
        - /{filter}/b1, b2, b3 : bias vectors for layers 1, 2, 3
        - /{filter}/xmin, xmax : input parameter scaling bounds
        """
        with h5py.File(nnfile, "r") as f:
            missing = [fltr for fltr in filters if fltr not in f]
            if missing:
                raise ValueError(f"filters {missing} are not in {nnfile}")

            # Store weights and bias for each layer and filter
            self.w1 = np.array([f[fltr]["w1"] for fltr in filters])
            self.b1 = np.array([f[fltr]["b1"] for fltr in filters])
            self.w2 = np.array([f[fltr]["w2"] for fltr in filters])
            self.b2 = np.array([f[fltr]["b2"] for fltr in filters])
            self.w3 = np.array([f[fltr]["w3"] for fltr in filters])
            self.b3 = np.array([f[fltr]["b3"] for fltr in filters])

            # Load input parameter scaling bounds
            xmin = np.array([f[fltr]["xmin"] for fltr in filters])
            xmax = np.array([f[fltr]["xmax"] for fltr in filters])

            # Verify all networks share the same per-parameter bounds.
            # (Counting unique scalar values across the flattened arrays
            # would wrongly reject valid files where two different
            # parameters share a bound value, and wrongly accept files
            # whose per-filter bounds are permutations of the same values.)
            if np.all(xmin == xmin[0]) and np.all(xmax == xmax[0]):
                self.xmin = xmin[0]
                self.xmax = xmax[0]
                self.xspan = self.xmax - self.xmin
            else:
                raise ValueError(
                    "Some of the neural networks have different "
                    "`xmin` and `xmax` ranges for parameters."
                )

    def encode(self, x):
        """
        Rescale input parameters to [0,1] range for neural network evaluation.

        The neural networks are trained on scaled inputs where each parameter
        is normalized to the range [0,1] based on the training data bounds.

        Parameters
        ----------
        x : numpy.ndarray of shape (6,) or (6, Nsamples)
            Input parameters ``[Teff, logg, feh_surf, afe, av, rv]`` with
            ``Teff`` in linear K (not ``log10(Teff)``), ``logg`` in
            log10(cm/s^2), ``feh_surf`` and ``afe`` in dex, ``av`` in mag, and
            ``rv`` dimensionless. No bounds checking is performed; see the class
            Notes.

        Returns
        -------
        xp : numpy.ndarray of shape (Ninput, 1) or (Ninput, Nsamples)
            Scaled input parameters ready for neural network evaluation.

        Notes
        -----
        The scaling is applied as: x_scaled = (x - xmin) / (xmax - xmin)
        where xmin and xmax are the bounds from the training data.
        """
        # Dispatch on input dimensionality explicitly: a (6, 6) batch, 6
        # samples of 6 parameters, broadcasts against xmin[None, :] without
        # error, so dispatching on a broadcasting error would normalize it
        # along the wrong axis.
        x = np.asarray(x)
        if x.ndim == 1:
            # 1D input of shape (Ninput,) -> (Ninput, 1)
            xp = (x - self.xmin) / self.xspan
            return xp[:, None]
        # 2D input of shape (Ninput, Nsamples) -> (Ninput, Nsamples)
        xp = (x - self.xmin[:, None]) / self.xspan[:, None]
        return xp

    def sigmoid(self, a):
        """
        Apply sigmoid activation function.

        Computes the logistic sigmoid function: f(a) = 1 / (1 + exp(-a))

        Parameters
        ----------
        a : numpy.ndarray
            Input array to apply sigmoid transformation to.

        Returns
        -------
        a_t : numpy.ndarray
            Output after applying sigmoid activation, same shape as input.

        Notes
        -----
        The sigmoid function maps any real number to the range (0, 1),
        providing smooth activation for the neural network hidden layers.
        """
        return 1.0 / (1.0 + np.exp(-a))

    def nneval(self, x):
        """
        Evaluate the neural network for given input parameters.

        Performs forward propagation through the 3-layer neural network
        to predict bolometric corrections for all filters.

        Parameters
        ----------
        x : numpy.ndarray of shape (6,) or (6, Nsamples)
            Input parameters ``[Teff, logg, feh_surf, afe, av, rv]`` with
            ``Teff`` in linear K (not ``log10(Teff)``), ``logg`` in
            log10(cm/s^2), ``feh_surf`` and ``afe`` in dex, ``av`` in mag, and
            ``rv`` dimensionless. No bounds checking is performed; see the class
            Notes.

        Returns
        -------
        y : numpy.ndarray of shape (Nfilt,) or (Nfilt, Nsamples)
            Predicted bolometric corrections in magnitudes for each filter
            (squeezed along singleton axes).

        Notes
        -----
        The network architecture is:
        - Input layer: 6 parameters
        - Hidden layer 1: with sigmoid activation
        - Hidden layer 2: with sigmoid activation
        - Output layer: linear activation (bolometric corrections)
        """
        # Forward propagation through the network
        a1 = self.sigmoid(np.matmul(self.w1, self.encode(x)) + self.b1)
        a2 = self.sigmoid(np.matmul(self.w2, a1) + self.b2)
        y = np.matmul(self.w3, a2) + self.b3

        return np.squeeze(y)


class FastNNPredictor(FastNN):
    """
    Predict apparent magnitudes across photometric filters using neural networks.

    Extends `FastNN` by combining predicted bolometric corrections with
    bolometric luminosity and distance modulus to return apparent magnitudes.

    Parameters
    ----------
    filters : list of str, optional
        The names of filters that photometry should be computed for.
        If not provided, all available filters will be used. Must be
        a subset of filters available in the neural network file.

    nnfile : str, optional
        Path to the neural network file containing pre-trained weights.
        If not provided, `brutus.data.find_nn_file` looks it up in the brutus
        data directories; `brutus.data.fetch_nns` downloads it.

    verbose : bool, optional
        Whether to print initialization progress messages. Default is `True`.

    Attributes
    ----------
    filters : numpy.ndarray
        Array of filter names for which predictions are made.

    NFILT : int
        Number of filters for which predictions are made.

    Examples
    --------
    Predict SED for a solar analog:

    >>> predictor = FastNNPredictor(filters=['PS_g', 'PS_r', 'PS_i'])
    >>> sed = predictor.sed(logt=3.76, logg=4.44, feh_surf=0.0,
    ...                     logl=0.0, dist=1000.)
    >>> print(f"g-r color: {sed[0] - sed[1]:.3f}")

    Predict for a red giant with extinction:

    >>> sed = predictor.sed(logt=3.60, logg=2.5, feh_surf=-0.5,
    ...                     logl=1.5, av=0.5, rv=3.1, dist=2000.)

    Notes
    -----
    The neural networks provide bolometric corrections which are combined
    with luminosity and distance to produce apparent magnitudes:

    m = -2.5 * log10(L/L_sun) + 4.74 - BC + distance_modulus

    where BC is the bolometric correction predicted by the neural network.
    """

    def __init__(self, filters=None, nnfile=None, verbose=True):

        # Initialize filter selection
        if filters is None:
            filters = np.array(FILTERS)
        self.filters = filters
        self.NFILT = len(filters)

        # Initialize parent class with neural network
        # (file discovery is handled by FastNN.__init__)
        super().__init__(filters=filters, nnfile=nnfile, verbose=verbose)

    def sed(
        self,
        logt=3.8,
        logg=4.4,
        feh_surf=0.0,
        logl=0.0,
        afe=0.0,
        av=0.0,
        rv=3.3,
        dist=1000.0,
        filt_idxs=slice(None),
    ):
        """
        Generate SED predictions for specified stellar parameters.

        Returns predicted apparent magnitudes in the specified filters
        for a star with the given physical parameters, distance, and
        extinction. Uses neural network bolometric corrections combined
        with standard photometric transformations.

        The network inputs (Teff, logg, feh_surf, afe, av, rv) must lie
        within the training bounds `xmin` and `xmax`; otherwise the SED is
        NaN. The ranges below are those of the default file `nn_c3k.h5`.

        Parameters
        ----------
        logt : float, optional
            Base-10 logarithm of effective temperature in Kelvin.
            Range: [3.40, 4.70] (Teff from 2500 to 50000 K).
            Default is 3.8 (6300K, solar-type).

        logg : float, optional
            Base-10 logarithm of surface gravity in cgs units (cm/s^2).
            Range: [-1, 5.5].
            Default is 4.4 (solar value).

        feh_surf : float, optional
            Surface metallicity [Fe/H] in logarithmic units relative to solar.
            Range: [-4, 0.5]. Default is 0.0 (solar).

        logl : float, optional
            Base-10 logarithm of luminosity in solar luminosities. It is not
            a network input and has no range. Default is 0.0 (solar
            luminosity).

        afe : float, optional
            Alpha element enhancement [alpha/Fe] in logarithmic units relative
            to solar abundance ratios. Range: [-0.2, 0.6].
            Default is 0.0 (solar ratios).

        av : float, optional
            V-band extinction in magnitudes. Range: [0, 6] mag.
            Default is 0.0 (no extinction).

        rv : float, optional
            Reddening parameter R(V) = A(V)/E(B-V), describing the
            extinction curve shape. Range: [2, 5].
            Default is 3.3 (Milky Way average).

        dist : float, optional
            Distance to the star in parsecs. Must be positive.
            Default is 1000 pc.

        filt_idxs : slice or array-like, optional
            Indices or slice object specifying which subset of filters
            to return predictions for. Default is slice(None) (all filters).

        Returns
        -------
        sed : numpy.ndarray of shape (Nfilt_subset,)
            Predicted apparent magnitudes in the specified filter subset.
            Magnitudes are in each survey's native photometric system and
            include distance modulus and extinction corrections.

        Notes
        -----
        The computation follows these steps:

        1. Compute distance modulus: mu = 5 * log10(dist) - 5
        2. Evaluate neural network for bolometric corrections: BC = NN(params)
        3. Convert to apparent magnitudes: m = -2.5 * logl + 4.74 - BC + mu

        Examples
        --------
        Solar analog at various distances:

        >>> predictor = FastNNPredictor(['Bessell_V', '2MASS_Ks'])
        >>> for d in [100, 1000, 10000]:  # pc
        ...     sed = predictor.sed(dist=d)
        ...     print(f"{d:5d} pc: V={sed[0]:.2f}, K={sed[1]:.2f}")

        Effect of extinction:

        >>> sed_clean = predictor.sed(av=0.0)
        >>> sed_dusty = predictor.sed(av=1.0, rv=3.1)
        >>> extinction = sed_dusty - sed_clean
        >>> print(f"V-band extinction: {extinction[0]:.2f} mag")
        """
        # Compute distance modulus
        mu = 5.0 * np.log10(dist) - 5.0

        # Prepare input parameters for neural network
        x = np.array([10.0**logt, logg, feh_surf, afe, av, rv])

        # Check if parameters are within neural network bounds
        if np.all(np.isfinite(x)) and np.all((x >= self.xmin) & (x <= self.xmax)):
            # Parameters are valid - compute bolometric corrections
            BC = self.nneval(x)

            # Convert to apparent magnitudes
            # m = M_bol + BC + distance_modulus
            # where M_bol = -2.5*log10(L/L_sun) + M_bol_sun
            # and M_bol_sun = 4.74
            m = -2.5 * logl + 4.74 - BC + mu
        else:
            # Parameters are out of bounds - return NaN values
            m = np.full(self.NFILT, np.nan)

        # Return specified subset of filters
        return np.atleast_1d(m)[filt_idxs]

    def sed_batch(
        self,
        logt,
        logg,
        feh_surf,
        logl,
        afe,
        av,
        rv,
        dist,
        filt_idxs=slice(None),
    ):
        r"""
        Generate SED predictions for an array of stellar parameters.

        Vectorized version of :meth:`sed` that evaluates the neural network
        once for all stars, providing significant speedup over looping.

        Parameters
        ----------
        logt : numpy.ndarray of shape (N,)
            Base-10 logarithm of effective temperature in K for each star.
        logg : numpy.ndarray of shape (N,)
            Base-10 logarithm of surface gravity in cm/s^2 for each star.
        feh_surf : numpy.ndarray of shape (N,)
            Surface metallicity ``[Fe/H]`` in dex for each star.
        logl : numpy.ndarray of shape (N,)
            Base-10 logarithm of bolometric luminosity in :math:`L_\odot` for
            each star.
        afe : numpy.ndarray of shape (N,)
            Surface alpha enhancement ``[alpha/Fe]`` in dex for each star.
        av : float or numpy.ndarray of shape (N,)
            V-band extinction :math:`A(V)` in magnitudes.
        rv : float or numpy.ndarray of shape (N,)
            Total-to-selective extinction ratio :math:`R(V)` (dimensionless).
        dist : float
            Distance in parsecs (pc), shared by all stars.
        filt_idxs : slice or array-like, optional
            Filter subset to return. Default is ``slice(None)`` (all filters).

        Returns
        -------
        seds : numpy.ndarray of shape (N, Nfilt_subset)
            Predicted apparent magnitudes in each filter. Stars with parameters
            outside the neural network training bounds receive NaN rows.
        """
        logt = np.asarray(logt)
        logg = np.asarray(logg)
        feh_surf = np.asarray(feh_surf)
        logl = np.asarray(logl)
        afe = np.asarray(afe)
        N = len(logt)

        # Distance modulus (constant for all stars)
        mu = 5.0 * np.log10(dist) - 5.0

        # Build input array: shape (6, N)
        x = np.array([10.0**logt, logg, feh_surf, afe, np.full(N, av), np.full(N, rv)])

        # Determine which stars have valid (in-bounds, finite) parameters
        valid = (
            np.all(np.isfinite(x), axis=0)
            & np.all(x >= self.xmin[:, None], axis=0)
            & np.all(x <= self.xmax[:, None], axis=0)
        )  # shape (N,)

        # Initialize output with NaN
        seds = np.full((N, self.NFILT), np.nan)

        n_valid = np.sum(valid)
        if n_valid > 0:
            # Evaluate NN for all valid stars at once. nneval's np.squeeze
            # drops the filter axis when NFILT == 1 (and the sample axis
            # when n_valid == 1), so restore the (NFILT, n_valid) shape
            # explicitly before broadcasting against logl.
            BC = self.nneval(x[:, valid]).reshape(self.NFILT, -1)

            # Convert to apparent magnitudes
            seds[valid] = -2.5 * logl[valid, None] + 4.74 - BC.T + mu

        return seds[:, filt_idxs]
