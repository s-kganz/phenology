from dataclasses import dataclass
import numpy as np

# Grassland sites used in AK Post SOS paper
post_gr_sites = "ahwahnee, bozeman, butte, coaloilpoint, cperuvb, forbes, freemangrass, gatesofthemountains, grandrivergrass, hartprairie, ibp, jasperridge, kansas, kendall, konza, lethbridge, marena, monture, nationalelkrefuge, NEON.D06.KONZ.DP1.00033, NEON.D09.DCFS.DP1.00033, NEON.D09.NOGP.DP1.00033, NEON.D09.WOOD.DP1.00033, NEON.D10.CPER.DP1.00033, NEON.D11.OAES.DP1.00033, NEON.D13.MOAB.DP1.00033, NEON.D14.JORN.DP1.00033, NEON.D15.ONAQ.DP1.00033, ninemileprairie, oakville, segaarboretummeadow, segablackpoint, segabluechute, segahartprairie, segawhitepockets, sevilletanewgrass, srm, teddy, tonzi, tuckerprairie, uiefprairie, usgseros, vaira".split(", ")

# Water-year definition
WATER_YEAR_START_YDAY = 264 # Sep 21

@dataclass
class ParamSpec:
    """
    Definition of a forcing model parameter. Previously I was using different link
    functions for some of these but now that everything is a scaled sigmoid this
    just holds the bounds/naming convention.
    """
    name: str
    bounds: tuple[float, float]


POST_SOS_THETA0 = np.array([
    47,
    3.57,
    1.38,
    20.17,
    -10.14,
    4.03,
    192
])

POST_EOS_THETA0 = np.array([
    20.78,
    0.99,
    167.22,
    12.76,
    33,
    63
])

SOS_MODEL_SPEC: list[ParamSpec] = [
    ParamSpec("dt",     (0,     200)),
    ParamSpec("b",      (1e-3,   10)),
    ParamSpec("c",      (0,      50)),
    ParamSpec("Preq",   (1e-2,  200)),
    ParamSpec("Tthres", (-20,    10)),
    ParamSpec("Tb",     (-10,    10)),
    ParamSpec("Fcrit",  (1.0,  2000))
]

EOS_MODEL_SPEC: list[ParamSpec] = [
    ParamSpec("Tbase", (-10, 30)),
    ParamSpec("alpha", (0.5, 1.0)),
    ParamSpec("Fcrit", (1.0, 2000)),
    ParamSpec("Pcrit", (0,   60)),
    ParamSpec("dp",    (0,   100)),
    ParamSpec("dt",    (0,   180))
]