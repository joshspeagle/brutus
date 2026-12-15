"""
Filter names supported by the pre-computed MIST and Bayestar model grids.
"""

# Define the set of filters available for the provided MIST models.
# The Bayestar models are only defined for PanSTARRS `grizy` and 2MASS.
gaia = ["Gaia_G_MAW", "Gaia_BP_MAWf", "Gaia_RP_MAW"]
sdss = ["SDSS_{}".format(b) for b in "ugriz"]
ps = ["PS_{}".format(b) for b in ["g", "r", "i", "z", "y", "w", "open"]]
decam = ["DECam_{}".format(b) for b in "ugrizY"]
tycho = ["Tycho_B", "Tycho_V"]
bessell = ["Bessell_{}".format(b) for b in "UBVRI"]
tmass = ["2MASS_{}".format(b) for b in ["J", "H", "Ks"]]
ukidss = ["UKIDSS_{}".format(b) for b in "ZYJHK"]
vista = ["VISTA_{}".format(b) for b in ["Z", "Y", "J", "H", "Ks"]]
wise = ["WISE_W{}".format(b) for b in "1234"]
hipp = ["Hipparcos_Hp"]
kepler = ["Kepler_D51", "Kepler_Kp"]
tess = ["TESS"]

FILTERS = (
    gaia
    + sdss
    + ps
    + decam
    + bessell
    + tmass
    + vista
    + ukidss
    + wise
    + tycho
    + hipp
    + kepler
    + tess
)

# Further surveys, for spectral SED predictors only.
galex = ["GALEX_FUV", "GALEX_NUV"]
gaia_dr3 = ["Gaia_G_DR3", "Gaia_BP_DR3", "Gaia_RP_DR3"]
lsst = ["LSST_{}".format(b) for b in "ugrizy"]
euclid = ["Euclid_VIS", "Euclid_Y", "Euclid_J", "Euclid_H"]
roman = [
    "Roman_{}".format(b)
    for b in ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]
]
irac = ["IRAC_{}".format(b) for b in "1234"]
miri = ["MIRI_{}".format(b) for b in ["F560W", "F1000W", "F1500W", "F2100W", "F2550W"]]
hst = ["WFC3_F275W", "WFC3_F336W", "ACS_F475W", "ACS_F814W"]
nircam = ["NIRCam_{}".format(b) for b in ["F115W", "F150W", "F300M"]]

# Every filter whose curve brutus stores, for spectral SED predictors
# (`brutus.data.load_filters`). The curves were downloaded from the SVO Filter
# Profile Service (Rodrigo et al. 2012, 2020) into ``filters_v1.h5``.
ALL_FILTERS = (
    FILTERS + galex + gaia_dr3 + lsst + euclid + roman + irac + miri + hst + nircam
)

__all__ = [
    "FILTERS",
    "ALL_FILTERS",
    "gaia",
    "sdss",
    "ps",
    "decam",
    "tycho",
    "bessell",
    "tmass",
    "ukidss",
    "vista",
    "wise",
    "hipp",
    "kepler",
    "tess",
    "galex",
    "gaia_dr3",
    "lsst",
    "euclid",
    "roman",
    "irac",
    "miri",
    "hst",
    "nircam",
]
