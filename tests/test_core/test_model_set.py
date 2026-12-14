#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Empirical corrections come from the calibration of the models and SEDs used."""

import h5py
import numpy as np
import pytest

from brutus.core import (
    EEPTracks,
    FastNNPredictor,
    Isochrone,
    StarEvolTrack,
    StellarPop,
    individual,
)

LABEL = [0.9, 20, -0.25, 0.0]  # below 1 Msun on the main sequence
CALIB = (0.2, -0.2, 30.0, 0.5)


def _write_tracks(path, model_set=None):
    """A tiny track file in the MIST layout."""
    cols = ["initial_mass", "EEP", "initial_[Fe/H]", "initial_[a/Fe]", "star_mass"]
    cols += ["[Fe/H]", "[a/Fe]", "log_age", "log_Teff", "log_g", "log_L", "log_R"]
    with h5py.File(path, "w") as f:
        for feh in (-0.5, 0.0):
            rows = [
                (
                    m,
                    e,
                    feh,
                    0,
                    m,
                    feh,
                    0,
                    6 + 0.1 * e,
                    3.75,
                    4.4 - 0.01 * e,
                    0.01 * e,
                    0,
                )
                for m in (0.8, 0.9, 1.2)
                for e in range(1, 41)
            ]
            f[f"{feh:.2f}/0.00/0.00"] = np.array(rows, dtype=[(c, "f8") for c in cols])
        f["index"] = np.array([b"-0.50/0.00/0.00", b"0.00/0.00/0.00"])
        if model_set is not None:
            f.attrs["model_set"] = model_set
    return path


def _write_isochrones(path, model_set=None):
    """A tiny isochrone file in the MIST layout."""
    labels = ["mini", "mass", "logl", "logt", "logr", "logg", "feh_surf", "afe_surf"]
    pred = np.zeros((2, 1, 2, 6, len(labels)))
    pred[..., 0] = pred[..., 1] = np.linspace(0.6, 0.95, 6)
    pred[..., 3], pred[..., 5] = 3.7, 4.5
    with h5py.File(path, "w") as f:
        f["feh"], f["afe"], f["loga"] = [-0.5, 0.0], [0.0], [9.0, 9.5]
        f["eep"] = np.arange(200.0, 460.0, 50.0)
        f["predictions"] = pred
        f["predictions"].attrs["labels"] = np.array(labels, dtype="S")
        if model_set is not None:
            f.attrs["model_set"] = model_set
    return path


@pytest.fixture
def calibration(monkeypatch, tmp_path):
    """Calibration files are looked up in tmp_path only."""

    def find(possible_names, fetcher=None):
        path = tmp_path / possible_names[0]
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    monkeypatch.setattr(individual, "_find_data_file", find)
    return tmp_path


class _Predictor:
    """A predictor whose one-band "SED" is the log Teff it is given."""

    filters, NFILT = np.array(["PS_g"]), 1

    def __init__(self, sed_model):
        self.sed_model = sed_model

    def sed(self, logt, **kwargs):
        return np.array([logt])

    def sed_batch(self, logt, **kwargs):
        return logt[:, None]


def _tracks(path):
    return EEPTracks(mistfile=path, verbose=False, use_cache=False)


def test_mist_uses_its_default_calibration(calibration):
    tracks = _tracks(_write_tracks(calibration / "t.h5"))
    assert tracks.model_set == "MIST"
    expected = tracks.get_predictions(LABEL, corr_params=individual.DEFAULT_CORR_PARAMS)
    np.testing.assert_array_equal(tracks.get_predictions(LABEL), expected)
    assert not np.allclose(expected, tracks.get_predictions(LABEL, apply_corr=False))


def test_models_without_a_calibration_file_are_not_corrected(calibration):
    tracks = _tracks(_write_tracks(calibration / "t.h5", model_set="PARSEC v1.2S"))
    with pytest.warns(
        UserWarning, match="corrections_parsec_v1.2s_nn_c3k.txt does not exist"
    ):
        corrected = tracks.get_predictions(LABEL)
    np.testing.assert_array_equal(
        corrected, tracks.get_predictions(LABEL, apply_corr=False)
    )
    explicit = tracks.get_predictions(
        LABEL, corr_params=CALIB
    )  # explicit parameters apply
    assert not np.allclose(explicit, corrected)


def test_models_with_a_calibration_file_are_corrected_like_mist(calibration):
    (calibration / "corrections_parsec_v1.2s_nn_c3k.txt").write_text(
        "dtdm 0.2\ndrdm -0.2\nmsto_smooth 30.0\nfeh_scale 0.5\n"
    )
    tracks = _tracks(_write_tracks(calibration / "t.h5", model_set="PARSEC v1.2S"))
    np.testing.assert_array_equal(
        tracks.get_predictions(LABEL), tracks.get_predictions(LABEL, corr_params=CALIB)
    )


def test_model_set_survives_the_track_cache(calibration):
    path = _write_tracks(calibration / "t.h5", model_set="PARSEC v1.2S")
    EEPTracks(mistfile=path, verbose=False)
    assert EEPTracks(mistfile=path, verbose=False).model_set == "PARSEC v1.2S"


def test_isochrones_follow_the_same_calibration(calibration):
    kw = dict(feh=-0.25, loga=9.2, eep=np.array([250.0, 300.0]))
    mist = Isochrone(mistfile=_write_isochrones(calibration / "m.h5"), verbose=False)
    assert not np.allclose(
        mist.get_predictions(**kw), mist.get_predictions(**kw, apply_corr=False)
    )
    other = Isochrone(
        mistfile=_write_isochrones(calibration / "p.h5", model_set="PARSEC v1.2S"),
        verbose=False,
    )
    with pytest.warns(UserWarning, match="does not exist"):
        corrected = other.get_predictions(**kw)
    np.testing.assert_array_equal(
        corrected, other.get_predictions(**kw, apply_corr=False)
    )


def test_seds_use_the_calibration_of_their_predictor(calibration):
    tracks = _tracks(_write_tracks(calibration / "t.h5"))
    kw = dict(mini=LABEL[0], eep=LABEL[1], feh=LABEL[2])
    logt = tracks.get_predictions(LABEL)[tracks.logt_idx]
    sed = StarEvolTrack(tracks, predictor=_Predictor("nn_c3k")).get_seds(**kw)[0]
    np.testing.assert_allclose(sed, logt)

    other = StarEvolTrack(tracks, predictor=_Predictor("bosz2024_r2000"))
    with pytest.warns(UserWarning, match="corrections_mist_bosz2024_r2000.txt"):
        sed = other.get_seds(**kw)[0]
    raw = tracks.get_predictions(LABEL, apply_corr=False)[tracks.logt_idx]
    np.testing.assert_allclose(sed, raw)

    (calibration / "corrections_mist_bosz2024_r2000.txt").write_text(
        "dtdm 0.2\ndrdm -0.2\nmsto_smooth 30.0\nfeh_scale 0.5\n"
    )
    tracks = _tracks(_write_tracks(calibration / "t.h5"))
    other = StarEvolTrack(tracks, predictor=_Predictor("bosz2024_r2000"))
    calibrated = tracks.get_predictions(LABEL, corr_params=CALIB)[tracks.logt_idx]
    np.testing.assert_allclose(other.get_seds(**kw)[0], calibrated)


def test_population_seds_use_the_calibration_of_their_predictor(calibration):
    iso = Isochrone(mistfile=_write_isochrones(calibration / "m.h5"), verbose=False)
    kw = dict(feh=-0.25, loga=9.2, mini_bound=0.0)

    def seds(sed_model, **kwargs):
        pop = StellarPop(iso, predictor=_Predictor(sed_model))
        one = pop.get_seds(**kw, binary_fraction=0.8, **kwargs)[0]
        grid = pop.get_seds_smf_grid([0.8], **kw, **kwargs)[0][0]
        np.testing.assert_array_equal(grid, one)
        return one

    raw = seds("nn_c3k", apply_corr=False)
    assert np.all(np.isfinite(raw))
    assert raw.min() < 3.0 < raw.max()  # only some stars have a companion
    assert not np.allclose(seds("nn_c3k"), raw)
    with pytest.warns(UserWarning, match="corrections_mist_bosz2024_r2000.txt"):
        uncorrected = seds("bosz2024_r2000")
    np.testing.assert_array_equal(uncorrected, raw)


@pytest.mark.parametrize(
    "file_name, sed_model", [("nnMIST_BC.h5", "nn_c3k"), ("nn_other.h5", "nn_other")]
)
def test_network_file_name_sets_the_sed_model(tmp_path, file_name, sed_model):
    path = tmp_path / file_name
    with h5py.File(path, "w") as f:
        g = f.create_group("PS_g")
        for k, shape in dict(w1=(16, 6), b1=(16, 1), w2=(16, 16), b2=(16, 1)).items():
            g[k] = np.zeros(shape)
        g["w3"], g["b3"] = np.zeros((1, 16)), np.zeros((1, 1))
        g["xmin"], g["xmax"] = np.zeros(6), np.ones(6)
    nn = FastNNPredictor(filters=["PS_g"], nnfile=str(path), verbose=False)
    assert nn.sed_model == sed_model
