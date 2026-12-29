"""
Build the filter file ``filters_v1.h5`` read by `brutus.data.load_filters`.

The curves of `brutus.data.filters.ALL_FILTERS` are downloaded from the SVO
Filter Profile Service (Rodrigo et al. 2012, 2020) and the Vega spectrum from
CALSPEC (Bohlin et al. 2014, 2020). brutus itself never queries either; run
``write_filter_file(path)`` to rebuild the file.
"""

import io
import tempfile
from datetime import date
from urllib.request import urlopen

import h5py
import numpy as np
import pooch
from astropy.io import fits
from astropy.io.votable import parse_single_table

from . import filters

SVO_FPS_URL = "https://svo2.cab.inta-csic.es/theory/fps/fps.php"
VEGA_URL = (
    "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/calspec/"
    "alpha_lyr_stis_011.fits"
)
VEGA_SHA256 = "60aebf5c193223f69061cd176d6309730c3210051fffad0dd6ad44475199ceaa"

# brutus name -> (SVO Filter Profile Service id, magnitude system).
# The systems of the names in FILTERS match the default neural network's.
SVO_IDS = {
    "Gaia_G_MAW": ("GAIA/Gaia2m.G", "Vega"),
    "Gaia_BP_MAWf": ("GAIA/Gaia2m.Gbp_faint", "Vega"),
    "Gaia_RP_MAW": ("GAIA/Gaia2m.Grp", "Vega"),
    "Tycho_B": ("TYCHO/TYCHO.B", "Vega"),
    "Tycho_V": ("TYCHO/TYCHO.V", "Vega"),
    "Hipparcos_Hp": ("Hipparcos/Hipparcos.Hp", "Vega"),
    "Kepler_D51": ("KPNO/Mosaic.D51", "Vega"),
    "Kepler_Kp": ("Kepler/Kepler.K", "Vega"),
    "TESS": ("TESS/TESS.Red", "Vega"),
    "Gaia_G_DR3": ("GAIA/GAIA3.G", "Vega"),
    "Gaia_BP_DR3": ("GAIA/GAIA3.Gbp", "Vega"),
    "Gaia_RP_DR3": ("GAIA/GAIA3.Grp", "Vega"),
    "Euclid_VIS": ("Euclid/VIS.vis", "AB"),
}
SVO_IDS.update({f: ("SLOAN/SDSS." + f[5:], "AB") for f in filters.sdss})
SVO_IDS.update({f: ("PAN-STARRS/PS1." + f[3:], "AB") for f in filters.ps})
SVO_IDS.update({f: ("CTIO/DECam." + f[6:], "AB") for f in filters.decam})
SVO_IDS.update({f: ("Generic/Bessell." + f[8:], "Vega") for f in filters.bessell})
SVO_IDS.update({f: ("2MASS/2MASS." + f[6:], "Vega") for f in filters.tmass})
SVO_IDS.update({f: ("Paranal/VISTA." + f[6:], "Vega") for f in filters.vista})
SVO_IDS.update({f: ("UKIRT/UKIDSS." + f[7:], "Vega") for f in filters.ukidss})
SVO_IDS.update({f: ("WISE/WISE." + f[5:], "Vega") for f in filters.wise})
SVO_IDS.update({f: ("GALEX/GALEX." + f[6:], "AB") for f in filters.galex})
SVO_IDS.update({f: ("LSST/LSST." + f[5:], "AB") for f in filters.lsst})
SVO_IDS.update({f: ("Euclid/NISP." + f[7:], "AB") for f in filters.euclid[1:]})
SVO_IDS.update({f: ("Roman/WFI." + f[6:], "AB") for f in filters.roman})
SVO_IDS.update({f: ("Spitzer/IRAC.I" + f[5:], "Vega") for f in filters.irac})
SVO_IDS.update({f: ("JWST/MIRI." + f[5:], "AB") for f in filters.miri})
# MIRI is AB, as in the JWST pipeline's source catalogues. HST and NIRCam
# photometry, such as DOLPHOT's, is usually Vega; WFC3 UVIS uses chip 2's curves.
SVO_IDS.update({f: ("HST/WFC3_UVIS2." + f[5:], "Vega") for f in filters.hst[:2]})
SVO_IDS.update({f: ("HST/ACS_WFC." + f[4:], "Vega") for f in filters.hst[2:]})
SVO_IDS.update({f: ("JWST/NIRCam." + f[7:], "Vega") for f in filters.nircam})


def _parse_votable(xml_bytes):
    """(params, wavelength, transmission) from an SVO ``PhotCalID`` VOTable."""
    table = parse_single_table(io.BytesIO(xml_bytes))
    params = {p.name: str(p.value) for p in table.params}
    return (
        params,
        np.asarray(table.array["Wavelength"], dtype=float),
        np.asarray(table.array["Transmission"], dtype=float),
    )


def download_curve(name):
    """(wavelength, transmission, detector) of filter `name` from SVO."""
    svo_id, mag_sys = SVO_IDS[name]
    url = f"{SVO_FPS_URL}?PhotCalID={svo_id}/{mag_sys}"
    with urlopen(url, timeout=60) as resp:
        params, wave, trans = _parse_votable(resp.read())
    if params.get("MagSys") != mag_sys:
        raise ValueError(f"unexpected SVO calibration for {svo_id}: {params}")
    if params.get("DetectorType") not in ("0", "1"):
        raise ValueError(f"SVO gives no detector type for {svo_id}: {params}")
    return wave, trans, "photon" if params["DetectorType"] == "1" else "energy"


def download_vega():
    """(wavelength, flux) of the CALSPEC Vega spectrum (SHA256-checked)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = pooch.retrieve(
            VEGA_URL, f"sha256:{VEGA_SHA256}", path=tmp, progressbar=False
        )
        with fits.open(path) as hdul:
            data = hdul[1].data
            return (
                np.asarray(data["WAVELENGTH"], dtype=float),
                np.asarray(data["FLUX"], dtype=float),
            )


def write_filter_file(path, names=None):
    """Download the curves of `names` (default `ALL_FILTERS`) and Vega."""
    with h5py.File(path, "w") as f:
        f.attrs["description"] = (
            "brutus filter curves (from the SVO Filter Profile Service) and the "
            "CALSPEC Vega spectrum alpha_lyr_stis_011"
        )
        f.attrs["retrieved"] = date.today().isoformat()
        for name in sorted(filters.ALL_FILTERS if names is None else names):
            wave, trans, detector = download_curve(name)
            g = f.create_group(f"filters/{name}")
            g["wavelength"], g["transmission"] = wave, trans
            g.attrs["mag_sys"], g.attrs["detector"] = SVO_IDS[name][1], detector
            g.attrs["source"] = f"SVO Filter Profile Service {SVO_IDS[name][0]}"
        vega = f.create_group("vega")
        vega["wavelength"], vega["flux"] = download_vega()
        vega.attrs["source"] = VEGA_URL
