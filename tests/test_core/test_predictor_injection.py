#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Tests for the `predictor` argument of StarEvolTrack, StellarPop and
GridGenerator, which lets a user supply their own SED predictor in place of
the default `FastNNPredictor` built from `nnfile`.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_data

from brutus.core.grid_generation import GridGenerator
from brutus.core.individual import StarEvolTrack
from brutus.core.neural_nets import FastNNPredictor
from brutus.core.populations import StellarPop

FILTERS = ["SDSS_g", "SDSS_r", "2MASS_Ks"]


class OffsetPredictor(FastNNPredictor):
    """FastNNPredictor whose bolometric corrections are shifted by +1 mag,
    so every magnitude it produces is exactly 1 mag brighter."""

    def nneval(self, x):
        return super().nneval(x) + 1.0


class GreyExtinctionPredictor:
    """Only the interface a predictor needs, with A(V) mag of extinction in
    every filter."""

    filters, NFILT, sed_model = np.array(FILTERS), len(FILTERS), "nn_c3k"

    def sed(self, logl, av, **kwargs):
        return np.full(self.NFILT, -2.5 * logl + av)

    def sed_batch(self, logl, av, **kwargs):
        return np.repeat((-2.5 * logl + av)[:, None], self.NFILT, axis=1)


@pytest.fixture(scope="module")
def nnfile():
    return requires_data("nn_c3k.h5")


@pytest.fixture(scope="module")
def offset_predictor(nnfile):
    return OffsetPredictor(filters=FILTERS, nnfile=nnfile, verbose=False)


class TestInjectedPredictorIsUsed:
    def test_star_track_seds_come_from_the_injected_predictor(
        self, eep_tracks, nnfile, offset_predictor
    ):
        kw = dict(mini=1.0, eep=350, feh=0.0, afe=0.0, av=0.2, rv=3.3)
        ref, _, _ = StarEvolTrack(
            eep_tracks, filters=FILTERS, nnfile=nnfile, verbose=False
        ).get_seds(**kw)
        st = StarEvolTrack(
            eep_tracks,
            nnfile="not_loaded.h5",
            verbose=False,
            predictor=offset_predictor,
        )
        sed, _, _ = st.get_seds(**kw)
        assert st.predictor is offset_predictor
        assert np.all(np.isfinite(ref))
        np.testing.assert_allclose(sed, ref - 1.0, atol=1e-10)

    def test_stellar_pop_seds_come_from_the_injected_predictor(
        self, real_isochrone, nnfile, offset_predictor
    ):
        kw = dict(feh=0.0, loga=9.0, av=0.2, rv=3.3, dist=1000.0)
        ref, _, _ = StellarPop(
            real_isochrone, filters=FILTERS, nnfile=nnfile, verbose=False
        ).get_seds(**kw)
        pop = StellarPop(real_isochrone, verbose=False, predictor=offset_predictor)
        seds, _, _ = pop.get_seds(**kw)
        assert pop.predictor is offset_predictor
        ok = np.isfinite(ref)
        assert ok.any()
        np.testing.assert_array_equal(np.isfinite(seds), ok)
        np.testing.assert_allclose(seds[ok], ref[ok] - 1.0, atol=1e-10)

    def test_grid_generator_seds_come_from_the_injected_predictor(
        self, eep_tracks, nnfile, offset_predictor
    ):
        grid = dict(
            mini_grid=np.array([1.0]),
            eep_grid=np.array([350.0]),
            feh_grid=np.array([0.0]),
            afe_grid=np.array([0.0]),
            smf_grid=np.array([0.0]),
            verbose=False,
        )
        ref = GridGenerator(eep_tracks, filters=FILTERS, nnfile=nnfile, verbose=False)
        ref.make_grid(**grid)
        gen = GridGenerator(eep_tracks, verbose=False, predictor=offset_predictor)
        gen.make_grid(**grid)
        assert gen.predictor is offset_predictor
        assert gen.star_track.predictor is offset_predictor
        c_ref = np.array([ref.grid_seds[0][f] for f in FILTERS])
        c_new = np.array([gen.grid_seds[0][f] for f in FILTERS])
        assert np.all(np.isfinite(c_ref))
        # unreddened magnitudes shift by -1; reddening coefficients unchanged
        np.testing.assert_allclose(c_new[:, 0], c_ref[:, 0] - 1.0, atol=1e-5)
        np.testing.assert_allclose(c_new[:, 1:], c_ref[:, 1:], atol=1e-5)

    def test_grid_reddening_comes_from_the_injected_predictor(self, eep_tracks):
        gen = GridGenerator(
            eep_tracks, verbose=False, predictor=GreyExtinctionPredictor()
        )
        gen.make_grid(
            mini_grid=np.array([1.0]),
            eep_grid=np.array([350.0]),
            feh_grid=np.array([0.0]),
            afe_grid=np.array([0.0]),
            smf_grid=np.array([0.0]),
            verbose=False,
        )
        coeffs = np.array([gen.grid_seds[0][f] for f in FILTERS])
        np.testing.assert_allclose(coeffs[:, 1], 1.0, atol=1e-5)
        np.testing.assert_allclose(coeffs[:, 2], 0.0, atol=1e-5)


class TestFilterReconciliation:
    def test_filters_are_taken_from_the_predictor_when_omitted(
        self, eep_tracks, real_isochrone
    ):
        stub = SimpleNamespace(filters=FILTERS)
        assert list(StarEvolTrack(eep_tracks, predictor=stub).filters) == FILTERS
        assert list(StellarPop(real_isochrone, predictor=stub).filters) == FILTERS
        gen = GridGenerator(eep_tracks, verbose=False, predictor=stub)
        assert list(gen.filters) == FILTERS

    @pytest.mark.parametrize(
        "filters", [["SDSS_r", "SDSS_g", "2MASS_Ks"], ["SDSS_g", "SDSS_r"]]
    )
    def test_filters_that_differ_from_the_predictors_raise(
        self, eep_tracks, real_isochrone, filters
    ):
        stub = SimpleNamespace(filters=FILTERS)
        with pytest.raises(ValueError, match="do not match"):
            StarEvolTrack(eep_tracks, filters=filters, predictor=stub)
        with pytest.raises(ValueError, match="do not match"):
            StellarPop(real_isochrone, filters=filters, predictor=stub)
        with pytest.raises(ValueError, match="do not match"):
            GridGenerator(eep_tracks, filters=filters, verbose=False, predictor=stub)
