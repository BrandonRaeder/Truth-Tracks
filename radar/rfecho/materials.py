"""Radar backscatter material library for rfecho.

Overview
--------
Each material is a :class:`MaterialSpec`.  The mean normalised radar cross
section sigma0(theta_local) is the sum of up to four physically motivated
terms, evaluated at the LOCAL incidence angle (angle between the line of
sight and the facet normal, so terrain/roof slope is handled by the caller):

1. ``spec``  - geometric-optics (Kirchhoff, stationary phase) specular lobe of
   the large-scale smooth facets, Gaussian slope distribution
       sigma0 = w_spec * Gamma(0) * exp(-tan^2 t / (2 s^2)) / (2 s^2 cos^4 t)
   with Gamma(0) the normal-incidence Fresnel reflectivity from eps_r and s
   the rms facet slope.  Bright near normal incidence, very dark beyond a few
   s.  Polarisation independent, no cross-pol.  (Ulaby, Moore & Fung vol. II
   ch. 12; Ulaby & Long 2014 sec. 10.5.)
2. ``oh``    - small-scale rough-surface term, semi-empirical Oh/Sarabandi/
   Ulaby (1992) model: uses eps_r (Fresnel Gamma_v, Gamma_h, Gamma_0) and
   k*s_rms; gives VV, HH, HV and the correct trend with moisture and roughness.
   Valid ~0.1 < ks < 6 (ks is clipped to that range).
3. ``diff``  - generic diffuse term  L40 * (cos t / cos 40deg)^n  for
   unresolved structure that no simple surface model captures (seams,
   fasteners, joints, clutter on roofs, whitecaps/Bragg on water, stacked
   containers...).  L40 is the X-band VV level at 40 deg.  Explicit HH/HV
   offsets, frequency scaling (f/9.8 GHz)^p.  These levels are the main place
   where values are *calibrated estimates* (see ``source``/``confidence``).
4. ``vol``   - water-cloud model (Attema & Ulaby 1978) for canopies / snow:
       sigma0 = gamma cos t (1 - exp(-2 tau / cos t)) + exp(-2 tau/cos t) * (oh + diff)
   so the ground terms are attenuated by the two-way canopy loss.

Bands: "X" (9.8 GHz, Umbra), "C" (5.405 GHz), "L" (1.27 GHz).  The X-band
parameters are the primary calibration target (Umbra VV ~40 deg); C and L are
derived physically (k*s, eps_r(f)) plus simple power-law scaling of the
empirical terms - treat C/L as indicative only.

Curves are pre-tabulated per (band, pol) on a 0.02 deg grid in dB and looked up
with linear interpolation; large inputs are processed in 1M-cell chunks on a
thread pool (bit-identical to single-threaded): ~1.6 s for 1e7 cells with xy
noise + colour + texture on 4 cores (~1 s without randomisation).

Per-cell randomisation (all deterministic, hash based - same inputs, same
outputs, independent of array order or cropping when xy is given):

* patch offset in dB, N(0, patch_std_db^2):
    - xy given: Gaussian value noise on a lattice of spacing patch_corr_m
      (material specific), salted by material id (and seed_field if given);
    - else seed_field given: one offset per (seed_field value, material);
    - else: one iid offset per (cell index, material).
* texture: unit-mean Gamma(nu) RCS modulation (the K-distribution texture;
  coherent speckle is NOT applied here - it emerges in synthesis from the
  random phases of the scatterers).  Cell identity is xy quantised to 1 cm if
  xy is given, else the flat cell index.
* optical colour: within-class offset in dB from luminance / redness /
  greenness of an RGB orthophoto, coefficients per material, clipped to
  +-colour_cap_db, scaled globally by ``colour_strength`` (0 disables).

Sign conventions of colour modulation (heuristics, documented per material):
  soils, sand, concrete : darker -> wetter -> higher eps -> brighter at X.
  asphalt              : lighter grey = aged/ravelled, aggregate exposed ->
                         rougher -> brighter; fresh black bitumen -> darker.
  vegetation           : greener / darker -> more biomass & water -> brighter;
                         yellow/brown (dry, senescent) -> darker.
  rock                 : dark (mafic, higher eps, e.g. basalt) -> brighter;
                         red/brown (oxidised, weathered, rougher) -> brighter;
                         light (limestone/sandstone, smoother) -> darker.
  metal roofs          : rusty (red) -> corroded/rough -> more diffuse ->
                         brighter off-specular.
  water                : brighter (foam/whitecaps/turbid wake) -> rougher ->
                         brighter (sun-glint confounds; keep strength low).
  painted steel, glass, vehicles, ships : colour ~ irrelevant (coef 0).

Hard targets: materials flagged ``hard_target`` (containers, cranes, rails,
ships, vehicles, riprap) are dominated by discrete dihedral/trihedral returns
that the scene/synth code should add explicitly (see `dihedral_rcs`); their
sigma0 here is the distributed clutter level that remains.
"""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

C0 = 299_792_458.0
BANDS_HZ = {"L": 1.27e9, "C": 5.405e9, "X": 9.8e9}
POLS = ("VV", "HH", "HV", "VH")
_DEG40 = np.deg2rad(40.0)
FLOOR_DB = -80.0
_TAB_STEP_DEG = 0.02
_TAB_THETA_DEG = np.arange(0.0, 90.0 + _TAB_STEP_DEG / 2, _TAB_STEP_DEG)


# ---------------------------------------------------------------------------
# permittivity helpers
# ---------------------------------------------------------------------------
def itu_p2040_eps(a, b, c, d, f_hz):
    """Complex relative permittivity from ITU-R P.2040-1 Table 3 coefficients:
    eps' = a f^b, sigma = c f^d [S/m], eps'' = 17.98 sigma / f  (f in GHz)."""
    f = f_hz / 1e9
    sig = c * f ** d
    return complex(a * f ** b, -17.98 * sig / f)


# ITU-R P.2040-1 Table 3 (valid ranges roughly 1-100 GHz; ground 1-10 GHz)
ITU = {
    "concrete": (5.24, 0.0, 0.0462, 0.7822),
    "brick": (3.91, 0.0, 0.0238, 0.16),
    "plasterboard": (2.73, 0.0, 0.0085, 0.9395),
    "wood": (1.99, 0.0, 0.0047, 1.0718),
    "glass": (6.31, 0.0, 0.0036, 1.3394),
    "metal": (1.0, 0.0, 1e7, 0.0),
    "very_dry_ground": (3.0, 0.0, 0.00015, 2.52),
    "medium_dry_ground": (15.0, -0.1, 0.035, 1.63),
    "wet_ground": (30.0, -0.4, 0.15, 1.30),
}


def _eps_for(spec: "MaterialSpec", band: str) -> complex:
    e = spec.eps_r
    if isinstance(e, tuple) and len(e) == 2 and isinstance(e[0], str):  # ("itu", key)
        return itu_p2040_eps(*ITU[e[1]], BANDS_HZ[band])
    if isinstance(e, dict):
        return complex(e.get(band, e.get("X")))
    return complex(e)


# Sea water (Klein & Swift 1977 / Meissner & Wentz, 20 C, 35 psu), approx.
SEAWATER = {"L": complex(72, -59), "C": complex(64, -36), "X": complex(53, -37)}
FRESHWATER = {"L": complex(80, -5), "C": complex(73, -21), "X": complex(62, -33)}
ICE = complex(3.15, -0.003)


# ---------------------------------------------------------------------------
# material spec
# ---------------------------------------------------------------------------
@dataclass
class MaterialSpec:
    name: str
    category: str
    eps_r: object = complex(5.0, -0.3)   # complex, {band: complex}, or ("itu", key)
    rms_height_m: float = 0.002          # small-scale roughness for Oh term
    corr_len_m: float = 0.02             # small-scale correlation length (informative)
    oh_w: float = 1.0                    # weight of Oh term (0 = off)
    spec_w: float = 0.0                  # area fraction acting as smooth specular facets
    spec_slope: float = 0.1              # rms facet slope (tan) of specular lobe
    diff_db40: float | None = None       # X VV diffuse level at 40 deg [dB]
    diff_n: float = 2.0                  # cos^n falloff of diffuse term
    diff_hh_db: float = -1.0             # HH - VV for diffuse term
    diff_hv_db: float = -10.0            # HV - VV for diffuse term
    diff_band_p: float = 1.0             # linear scaling (f/fX)^p
    vol_db: float | None = None          # water-cloud gamma (X, VV) [dB]
    tau: float = 0.0                     # one-way nadir optical depth (X)
    vol_hh_db: float = 0.0
    vol_hv_db: float = -7.0
    vol_band_p: float = 0.5
    tau_band_p: float = 1.0
    patch_std_db: float = 1.0            # patch-to-patch variation std [dB]
    patch_corr_m: float = 20.0           # correlation length of patch variation [m]
    nu: float = np.inf                   # K-distribution texture shape (inf = none)
    coherence_time_s: float = np.inf
    hard_target: bool = False
    colour: tuple = (0.0, 0.0, 0.0, 0.5)  # (dB per unit luminance, dB per redness, dB per greenness, lum0)
    colour_cap_db: float = 2.0
    confidence: str = "estimate"         # "literature" | "semi-empirical" | "estimate"
    source: str = ""
    aliases: tuple = ()


def _m(name, category, **kw):
    return MaterialSpec(name=name, category=category, **kw)


_SRC_OH = "Oh, Sarabandi & Ulaby 1992 (IEEE TGRS 30(2)) surface model; eps per Ulaby & Long 2014 / ITU-R P.2040"
_SRC_UD = "Levels checked against Ulaby & Dobson 1989 'Handbook of Radar Scattering Statistics for Terrain' X-band VV"
_SRC_URB = "Estimate calibrated to typical X-band VHR (TerraSAR-X/ICEYE/Umbra) urban/port image statistics"
_SRC_VOL = "Water-cloud model (Attema & Ulaby 1978); gamma/tau from Ulaby & Dobson 1989 and Ulaby & Long 2014 ch. 11"
_SRC_SEA = "NRL sea clutter model (Gregers-Hansen & Mital 2012) X-band VV ~40 deg, sheltered fetch reduced; K-dist nu from Ward/Tough/Watts"

_COL_SOIL = (-6.0, 1.0, 0.0, 0.40)
_COL_ASPH = (6.0, 0.0, 0.0, 0.30)
_COL_CONC = (-3.0, 0.0, 0.0, 0.65)
_COL_VEG = (-3.0, -2.0, 8.0, 0.30)
_COL_ROCK = (-4.0, 3.0, 0.0, 0.50)
_COL_ROOFM = (-1.0, 6.0, 0.0, 0.60)
_COL_WATER = (5.0, 0.0, 0.0, 0.20)
_COL_NONE = (0.0, 0.0, 0.0, 0.5)

_LIST = [
    # ---------------- paved / transport -----------------------------------
    _m("asphalt_new", "paved", eps_r=complex(4.5, -0.15), rms_height_m=0.0010, spec_w=0.02, spec_slope=0.05,
       patch_std_db=1.0, patch_corr_m=30, nu=40, colour=_COL_ASPH, confidence="semi-empirical",
       source=_SRC_OH + "; asphalt eps 4-6 (estimate from pavement GPR literature); fresh smooth bitumen, ks~0.2",
       aliases=("asphalt", "road", "highway", "paved road", "street", "tarmac", "blacktop", "parking lot asphalt")),
    _m("asphalt_aged", "paved", eps_r=complex(4.8, -0.2), rms_height_m=0.0018, spec_w=0.01, spec_slope=0.07,
       diff_db40=-24.0, patch_std_db=1.5, patch_corr_m=25, nu=30, colour=_COL_ASPH, confidence="semi-empirical",
       source=_SRC_OH + "; weathered/ravelled asphalt ks~0.35, small crack/patch diffuse term (estimate)",
       aliases=("old asphalt", "weathered asphalt", "worn road", "pavement")),
    _m("asphalt_rough", "paved", eps_r=complex(5.0, -0.2), rms_height_m=0.0035, diff_db40=-20.0,
       patch_std_db=1.5, patch_corr_m=20, nu=25, colour=_COL_ASPH, confidence="semi-empirical",
       source=_SRC_OH + "; chip-seal / open-graded / damaged asphalt ks~0.7",
       aliases=("chip seal", "damaged asphalt", "rough asphalt", "runway grooved")),
    _m("concrete_smooth", "paved", eps_r=("itu", "concrete"), rms_height_m=0.0012, spec_w=0.02, spec_slope=0.05,
       diff_db40=-24.0, patch_std_db=1.0, patch_corr_m=40, nu=40, colour=_COL_CONC, confidence="semi-empirical",
       source=_SRC_OH + "; ITU-R P.2040 concrete eps; trowelled/polished slab",
       aliases=("smooth concrete", "concrete floor", "polished concrete", "sidewalk", "pavement concrete",
                "bridge_deck", "bridge deck")),
    _m("concrete_rough", "paved", eps_r=("itu", "concrete"), rms_height_m=0.003, diff_db40=-19.0,
       patch_std_db=1.2, patch_corr_m=30, nu=30, colour=_COL_CONC, confidence="semi-empirical",
       source=_SRC_OH + "; broom-finished / weathered concrete ks~0.6",
       aliases=("concrete", "rough concrete", "concrete yard", "concrete pad", "cement")),
    _m("concrete_apron", "paved", eps_r=("itu", "concrete"), rms_height_m=0.0025, diff_db40=-14.0, diff_n=1.5,
       patch_std_db=1.5, patch_corr_m=50, nu=12, colour=_COL_CONC, confidence="estimate",
       source=_SRC_OH + "; jointed port/airport apron: slab joints, tie-downs, rail embeds, markings add diffuse (estimate)",
       aliases=("apron", "container yard", "terminal yard", "port apron", "wharf", "quay", "dock", "pier deck",
                "concrete apron", "marshalling yard", "hardstand")),
    _m("pavers", "paved", eps_r=("itu", "brick"), rms_height_m=0.004, diff_db40=-15.0, patch_std_db=1.2,
       patch_corr_m=20, nu=20, colour=_COL_CONC, confidence="estimate",
       source=_SRC_OH + "; interlocking pavers / cobbles, joint grooves (estimate)",
       aliases=("paving stones", "cobblestone", "brick paving", "plaza", "paved plaza")),
    _m("gravel", "paved", eps_r=complex(4.5, -0.1), rms_height_m=0.010, diff_db40=-14.0, patch_std_db=1.5,
       patch_corr_m=15, nu=15, colour=_COL_ROCK, confidence="semi-empirical",
       source=_SRC_OH + "; " + _SRC_UD + " (gravel/rocky ground ~-10..-14 dB)",
       aliases=("gravel road", "gravel lot", "aggregate", "crushed stone", "unpaved road gravel")),
    _m("rail_ballast", "transport", eps_r=complex(5.0, -0.2), rms_height_m=0.015, diff_db40=-11.0, patch_std_db=1.5,
       patch_corr_m=10, nu=10, colour=_COL_ROCK, confidence="semi-empirical",
       source=_SRC_OH + "; 30-60 mm ballast stones, very rough at X",
       aliases=("ballast", "railbed", "track bed")),
    _m("rail_track", "transport", eps_r=complex(5.0, -0.2), rms_height_m=0.015, diff_db40=-5.0, diff_n=1.0,
       diff_hv_db=-12.0, patch_std_db=2.5, patch_corr_m=8, nu=1.5, hard_target=True, colour=_COL_NONE,
       confidence="estimate",
       source=_SRC_URB + "; ballast + steel rails/sleepers/fastenings: strongly aspect-dependent lines (hard target)",
       aliases=("rail", "railway", "railroad", "rail yard", "rails", "train tracks", "tracks", "railyard")),
    _m("dirt_road", "soil", eps_r={"X": complex(5.5, -0.8), "C": complex(6, -0.8), "L": complex(6.5, -0.7)},
       rms_height_m=0.006, patch_std_db=1.5, patch_corr_m=20, nu=25, colour=_COL_SOIL, confidence="semi-empirical",
       source=_SRC_OH + "; compacted soil, ~8% vol moisture",
       aliases=("unpaved road", "dirt", "track dirt", "compacted soil", "earth road", "dirt lot")),
    # ---------------- bare soils ----------------------------------------------
    _m("bare_soil_dry", "soil", eps_r=("itu", "very_dry_ground"), rms_height_m=0.006, patch_std_db=1.5,
       patch_corr_m=30, nu=30, colour=_COL_SOIL, confidence="literature",
       source=_SRC_OH + "; " + _SRC_UD + " (bare soil dry X VV 40deg ~-13..-17)",
       aliases=("bare soil", "soil", "bare ground", "barren", "bare land", "dry soil", "construction site", "fallow")),
    _m("bare_soil_moist", "soil", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.006, patch_std_db=1.5,
       patch_corr_m=30, nu=30, colour=_COL_SOIL, confidence="literature", source=_SRC_OH,
       aliases=("moist soil", "damp soil", "field soil")),
    _m("bare_soil_wet", "soil", eps_r=("itu", "wet_ground"), rms_height_m=0.006, patch_std_db=1.5,
       patch_corr_m=30, nu=30, colour=_COL_SOIL, confidence="literature", source=_SRC_OH,
       aliases=("wet soil", "saturated soil", "irrigated soil")),
    _m("ploughed_field", "soil", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.030, diff_db40=-12.0,
       patch_std_db=2.0, patch_corr_m=60, nu=8, colour=_COL_SOIL, confidence="semi-empirical",
       source=_SRC_OH + "; furrows give azimuth-dependent extra term (estimate)",
       aliases=("plowed field", "tilled", "furrowed", "harrowed")),
    _m("sand_dry", "soil", eps_r=complex(2.6, -0.02), rms_height_m=0.002, diff_db40=-24.0, patch_std_db=1.5,
       patch_corr_m=50, nu=40, colour=(-5.0, 1.0, 0.0, 0.65), confidence="semi-empirical",
       source=_SRC_OH + "; dry quartz sand eps~2.5-3 (Ulaby & Long); dune/beach sand X VV ~-18..-25",
       aliases=("sand", "beach", "dune", "desert", "sandy")),
    _m("sand_wet", "soil", eps_r={"X": complex(14, -4), "C": complex(16, -3), "L": complex(18, -3)},
       rms_height_m=0.002, spec_w=0.02, spec_slope=0.08, patch_std_db=1.5, patch_corr_m=30, nu=30,
       colour=(-5.0, 1.0, 0.0, 0.45), confidence="semi-empirical", source=_SRC_OH,
       aliases=("wet sand", "intertidal sand", "foreshore")),
    _m("mud_flat", "soil", eps_r={"X": complex(20, -12), "C": complex(25, -10), "L": complex(30, -8)},
       rms_height_m=0.001, spec_w=0.05, spec_slope=0.05, diff_db40=-24.0, patch_std_db=2.0, patch_corr_m=40,
       nu=20, coherence_time_s=5.0, colour=(3.0, 0.0, 0.0, 0.35), confidence="semi-empirical",
       source=_SRC_OH + "; smooth saturated sediment: mostly specular, dark off-nadir; film of water",
       aliases=("mudflat", "mud", "tidal flat", "silt", "intertidal")),
    _m("clay_dry", "soil", eps_r=complex(4.0, -0.4), rms_height_m=0.006, diff_db40=-20.0, patch_std_db=1.5,
       patch_corr_m=30, nu=25, colour=_COL_SOIL, confidence="semi-empirical",
       source=_SRC_OH + "; cracked dry clay pan",
       aliases=("clay", "playa", "salt pan", "dry lake bed")),
    # ---------------- vegetation ----------------------------------------------
    _m("grass_short", "vegetation", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.006, vol_db=-11.0,
       tau=0.25, vol_hv_db=-8.0, patch_std_db=1.5, patch_corr_m=20, nu=20, coherence_time_s=0.8,
       colour=_COL_VEG, confidence="literature", source=_SRC_VOL + "; grass X VV 40deg ~-11..-13",
       aliases=("grass", "lawn", "turf", "meadow", "park", "grassland", "herbaceous", "low vegetation")),
    _m("grass_tall", "vegetation", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.008, vol_db=-8.5,
       tau=0.6, vol_hv_db=-7.5, patch_std_db=1.5, patch_corr_m=25, nu=15, coherence_time_s=0.4,
       colour=_COL_VEG, confidence="literature", source=_SRC_VOL,
       aliases=("tall grass", "prairie", "pasture", "weeds", "rangeland")),
    _m("grass_dry", "vegetation", eps_r=("itu", "very_dry_ground"), rms_height_m=0.008, vol_db=-14.0,
       tau=0.15, vol_hv_db=-9.0, patch_std_db=1.5, patch_corr_m=25, nu=20, coherence_time_s=1.0,
       colour=_COL_VEG, confidence="semi-empirical", source=_SRC_VOL + "; senescent/dry grass, low water content",
       aliases=("dry grass", "brown grass", "dead grass", "annual grassland", "scrubland dry")),
    _m("shrub", "vegetation", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.01, vol_db=-7.5, tau=1.0,
       vol_hv_db=-7.0, patch_std_db=0.8, patch_corr_m=15, nu=6, coherence_time_s=0.4,
       colour=_COL_VEG, confidence="literature", source=_SRC_VOL + "; shrubland X VV ~-7..-9",
       aliases=("shrubs", "bush", "scrub", "chaparral", "hedge", "shrubland")),
    _m("crop_low", "vegetation", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.01, vol_db=-10.0, tau=0.5,
       vol_hv_db=-8.0, patch_std_db=2.0, patch_corr_m=80, nu=15, coherence_time_s=0.5,
       colour=_COL_VEG, confidence="literature", source=_SRC_VOL + "; wheat/soy/lettuce",
       aliases=("crops", "cropland", "agriculture", "wheat", "soybean", "farmland", "field")),
    _m("crop_tall", "vegetation", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.015, vol_db=-8.0, tau=1.2,
       vol_hv_db=-7.0, patch_std_db=2.0, patch_corr_m=80, nu=10, coherence_time_s=0.4,
       colour=_COL_VEG, confidence="literature", source=_SRC_VOL + "; corn/sugarcane",
       aliases=("corn", "maize", "sugarcane", "orchard row crop")),
    _m("deciduous_canopy", "vegetation", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.02, vol_db=-6.5,
       tau=3.0, vol_hv_db=-7.0, patch_std_db=1.5, patch_corr_m=10, nu=4, coherence_time_s=0.3,
       colour=_COL_VEG, confidence="literature",
       source=_SRC_VOL + "; " + _SRC_UD + " (trees X VV ~-6..-8, weak angle dependence)",
       aliases=("trees", "tree", "forest", "woodland", "canopy", "deciduous", "broadleaf", "tree canopy",
                "street trees")),
    _m("conifer_canopy", "vegetation", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.02, vol_db=-6.0,
       tau=4.0, vol_hv_db=-6.5, patch_std_db=1.5, patch_corr_m=10, nu=4, coherence_time_s=0.5,
       colour=_COL_VEG, confidence="literature", source=_SRC_VOL,
       aliases=("conifer", "pine", "evergreen forest", "needleleaf", "spruce", "fir")),
    _m("palm_trees", "vegetation", eps_r=("itu", "medium_dry_ground"), rms_height_m=0.01, vol_db=-6.0, tau=1.5,
       vol_hv_db=-7.5, patch_std_db=2.5, patch_corr_m=6, nu=2, coherence_time_s=0.3,
       colour=_COL_VEG, confidence="estimate", source=_SRC_VOL + "; sparse palms, trunk-ground dihedral (estimate)",
       aliases=("palm", "palms", "palm tree")),
    _m("wetland_marsh", "vegetation", eps_r=SEAWATER, rms_height_m=0.003, spec_w=0.02, spec_slope=0.05,
       vol_db=-7.0, tau=0.8, diff_db40=-6.0, diff_n=0.5, diff_hh_db=2.0, diff_hv_db=-12.0,
       patch_std_db=2.5, patch_corr_m=20, nu=5, coherence_time_s=0.2, colour=_COL_VEG, confidence="estimate",
       source=_SRC_VOL + "; stem-water double bounce modelled as diffuse term with HH>VV (estimate)",
       aliases=("marsh", "wetland", "reeds", "swamp", "salt marsh", "flooded vegetation")),
    # ---------------- rock -----------------------------------------------------
    _m("granite", "rock", eps_r=complex(5.5, -0.15), rms_height_m=0.009, diff_db40=-14.0, patch_std_db=2.0,
       patch_corr_m=25, nu=8, colour=_COL_ROCK, confidence="semi-empirical",
       source=_SRC_OH + "; granite eps 5-6 (Ulaby, Bengal & Dobson 1990 rock dielectric); outcrop roughness estimate",
       aliases=("granitic", "igneous rock", "bedrock", "rock outcrop", "rock", "rocks", "boulders", "exposed rock")),
    _m("basalt", "rock", eps_r=complex(8.0, -0.6), rms_height_m=0.015, diff_db40=-12.0, patch_std_db=2.0,
       patch_corr_m=25, nu=6, colour=_COL_ROCK, confidence="semi-empirical",
       source=_SRC_OH + "; basalt eps 7-9 (Ulaby et al. 1990); rough lava/flows brighter",
       aliases=("lava", "volcanic rock", "mafic")),
    _m("limestone", "rock", eps_r=complex(7.5, -0.3), rms_height_m=0.005, diff_db40=-17.0, patch_std_db=2.0,
       patch_corr_m=30, nu=10, colour=_COL_ROCK, confidence="semi-empirical",
       source=_SRC_OH + "; limestone eps ~7-8; karst/weathered smoother surfaces",
       aliases=("karst", "chalk", "carbonate", "dolomite", "marble")),
    _m("sandstone", "rock", eps_r=complex(4.5, -0.15), rms_height_m=0.005, diff_db40=-18.0, patch_std_db=2.0,
       patch_corr_m=30, nu=10, colour=_COL_ROCK, confidence="semi-empirical",
       source=_SRC_OH + "; dry sandstone eps 4-5",
       aliases=("sedimentary rock", "red rock", "slickrock")),
    _m("shale", "rock", eps_r=complex(7.0, -0.8), rms_height_m=0.009, diff_db40=-16.0, patch_std_db=2.0,
       patch_corr_m=20, nu=10, colour=_COL_ROCK, confidence="semi-empirical",
       source=_SRC_OH + "; clay-rich shale eps 6-9, platy fragments",
       aliases=("mudstone", "slate", "schist")),
    _m("scree_talus", "rock", eps_r=complex(5.5, -0.2), rms_height_m=0.05, diff_db40=-8.0, diff_n=1.0,
       patch_std_db=2.0, patch_corr_m=15, nu=4, colour=_COL_ROCK, confidence="semi-empirical",
       source=_SRC_OH + "; " + _SRC_UD + "; dm-scale blocks: multiple bounce, ~-5..-8 dB",
       aliases=("scree", "talus", "rock debris", "moraine", "rubble", "boulder field")),
    _m("riprap", "rock", eps_r=complex(6.0, -0.3), rms_height_m=0.1, diff_db40=-3.0, diff_n=0.5,
       diff_hh_db=0.0, diff_hv_db=-8.0, patch_std_db=2.0, patch_corr_m=10, nu=1.5, hard_target=True,
       colour=_COL_ROCK, confidence="estimate",
       source=_SRC_URB + "; breakwater armour stone: block-block and block-water dihedrals (estimate)",
       aliases=("breakwater", "jetty", "armour stone", "seawall rock", "revetment", "rip rap")),
    # ---------------- snow / ice -----------------------------------------------
    _m("snow_dry", "snow", eps_r=complex(1.6, -0.0005), rms_height_m=0.005, vol_db=-9.0, tau=0.3,
       vol_hv_db=-9.0, vol_band_p=2.0, tau_band_p=2.0, patch_std_db=2.0, patch_corr_m=50, nu=20,
       coherence_time_s=60.0, colour=(4.0, 0.0, 0.0, 0.85), confidence="semi-empirical",
       source=_SRC_VOL + "; dry snowpack volume scattering ~-8..-12 at X, strongly freq dependent",
       aliases=("snow", "snowfield", "fresh snow")),
    _m("snow_wet", "snow", eps_r=complex(2.2, -0.4), rms_height_m=0.004, spec_w=0.01, spec_slope=0.1,
       patch_std_db=2.0, patch_corr_m=50, nu=30, coherence_time_s=10.0, colour=(4.0, 0.0, 0.0, 0.7),
       confidence="semi-empirical", source=_SRC_OH + "; wet snow absorbs: X VV ~-18..-22",
       aliases=("wet snow", "melting snow", "slush")),
    _m("glacier_ice", "snow", eps_r=ICE, rms_height_m=0.01, vol_db=-11.0, tau=0.5, vol_hv_db=-9.0,
       patch_std_db=2.0, patch_corr_m=60, nu=10, colour=(4.0, 0.0, 0.0, 0.7), confidence="estimate",
       source=_SRC_VOL + "; bubbly glacier/firn ice (estimate)", aliases=("glacier", "ice sheet", "firn", "ice")),
    _m("lake_ice", "snow", eps_r=ICE, rms_height_m=0.001, spec_w=0.1, spec_slope=0.03, diff_db40=-22.0,
       patch_std_db=2.0, patch_corr_m=50, nu=20, colour=(4.0, 0.0, 0.0, 0.6), confidence="estimate",
       source="Smooth floating ice over water; bubbles/cracks give weak diffuse (estimate)",
       aliases=("sea ice", "river ice", "frozen lake")),
    # ---------------- water ----------------------------------------------------
    _m("water_calm", "water", oh_w=0.0, eps_r=SEAWATER, rms_height_m=0.0003, spec_w=0.6, spec_slope=0.03,
       diff_db40=-35.0, diff_n=6.0, diff_hh_db=-6.0, diff_hv_db=-20.0, patch_std_db=2.0, patch_corr_m=100,
       nu=3, coherence_time_s=0.05, colour=_COL_WATER, confidence="semi-empirical",
       source=_SRC_SEA + "; <2 m/s wind: near noise floor at 40deg, strong nadir glint",
       aliases=("calm water", "still water", "pond", "basin", "slip", "marina water")),
    _m("water_harbour", "water", oh_w=0.0, eps_r=SEAWATER, rms_height_m=0.001, spec_w=0.3, spec_slope=0.06,
       diff_db40=-28.0, diff_n=5.0, diff_hh_db=-5.0, diff_hv_db=-18.0, patch_std_db=2.5, patch_corr_m=150,
       nu=2, coherence_time_s=0.02, colour=_COL_WATER, confidence="semi-empirical",
       source=_SRC_SEA + "; ~3-4 m/s, short fetch, ship wakes",
       aliases=("water", "harbour", "harbor", "port water", "channel", "estuary", "bay", "river", "canal")),
    _m("water_rough", "water", oh_w=0.0, eps_r=SEAWATER, rms_height_m=0.003, spec_w=0.15, spec_slope=0.12,
       diff_db40=-20.0, diff_n=4.0, diff_hh_db=-4.0, diff_hv_db=-15.0, patch_std_db=2.5, patch_corr_m=200,
       nu=1.0, coherence_time_s=0.01, colour=_COL_WATER, confidence="semi-empirical",
       source=_SRC_SEA + "; open sea 7-10 m/s (sea state 3-4)",
       aliases=("sea", "ocean", "open water", "rough water", "waves", "surf")),
    _m("freshwater_lake", "water", oh_w=0.0, eps_r=FRESHWATER, rms_height_m=0.0005, spec_w=0.5, spec_slope=0.04,
       diff_db40=-32.0, diff_n=6.0, diff_hh_db=-6.0, diff_hv_db=-20.0, patch_std_db=2.0, patch_corr_m=100,
       nu=3, coherence_time_s=0.04, colour=_COL_WATER, confidence="semi-empirical", source=_SRC_SEA,
       aliases=("lake", "reservoir", "fresh water", "pool", "swimming pool")),
    # ---------------- roofs / built -------------------------------------------
    _m("metal_roof_flat", "roof", eps_r=("itu", "metal"), oh_w=0.0, spec_w=0.8, spec_slope=0.03,
       diff_db40=-24.0, diff_n=2.0, diff_hv_db=-12.0, patch_std_db=2.0, patch_corr_m=30, nu=3,
       colour=_COL_ROOFM, confidence="estimate",
       source=_SRC_URB + "; PEC Fresnel (ITU-R P.2040 metal); seams/fasteners/HVAC diffuse (estimate)",
       aliases=("flat metal roof", "metal roof", "standing seam roof", "steel roof", "tin roof",
                "industrial roof", "warehouse roof")),
    _m("metal_roof_corrugated", "roof", eps_r=("itu", "metal"), oh_w=0.0, spec_w=0.3, spec_slope=0.15,
       diff_db40=-8.0, diff_n=1.0, diff_hv_db=-14.0, patch_std_db=3.0, patch_corr_m=25, nu=1.5,
       colour=_COL_ROOFM, confidence="estimate",
       source=_SRC_URB + "; 76 mm corrugation ~2.5 lambda: grating lobes, strongly aspect dependent -> large variance",
       aliases=("corrugated roof", "corrugated metal", "corrugated iron", "shed roof", "sheet metal roof")),
    _m("tile_roof", "roof", eps_r=("itu", "brick"), rms_height_m=0.01, diff_db40=-7.0, diff_n=1.5,
       diff_hv_db=-10.0, patch_std_db=2.0, patch_corr_m=15, nu=4, colour=(-2.0, 1.0, 0.0, 0.45),
       confidence="estimate", source=_SRC_URB + "; clay/concrete tiles, cm-scale steps act as facets",
       aliases=("tiles", "clay tile roof", "shingle roof", "residential roof", "pitched roof", "roof tiles",
                "asphalt shingles")),
    _m("membrane_roof", "roof", eps_r=complex(3.0, -0.05), rms_height_m=0.0008, spec_w=0.4, spec_slope=0.04,
       diff_db40=-20.0, diff_n=2.0, patch_std_db=2.0, patch_corr_m=30, nu=3, colour=_COL_NONE,
       confidence="estimate",
       source=_SRC_URB + "; EPDM/TPO/tar flat roof, smooth dielectric; diffuse from rooftop equipment (estimate)",
       aliases=("flat roof", "tar roof", "bitumen roof", "epdm", "tpo roof", "commercial roof", "roof",
                "built-up roof", "rooftop")),
    _m("gravel_roof", "roof", eps_r=complex(4.5, -0.1), rms_height_m=0.008, diff_db40=-16.0, patch_std_db=1.5,
       patch_corr_m=25, nu=8, colour=_COL_ROCK, confidence="estimate", source=_SRC_OH + "; ballasted flat roof",
       aliases=("ballasted roof", "pebble roof")),
    _m("solar_panel", "roof", eps_r=("itu", "glass"), oh_w=0.0, spec_w=0.9, spec_slope=0.01,
       diff_db40=-16.0, diff_n=1.0, diff_hv_db=-12.0, patch_std_db=2.0, patch_corr_m=20, nu=2,
       colour=_COL_NONE, confidence="estimate",
       source=_SRC_URB + "; glass over metal frame/backsheet: specular + frame edges (estimate)",
       aliases=("solar", "pv panel", "photovoltaic", "solar farm")),
    _m("glass", "built", eps_r=("itu", "glass"), oh_w=0.0, spec_w=0.95, spec_slope=0.005, diff_db40=-28.0,
       patch_std_db=1.5, patch_corr_m=10, nu=10, colour=_COL_NONE, confidence="semi-empirical",
       source="ITU-R P.2040 glass eps; mirror-like, curtain-wall mullions add weak diffuse",
       aliases=("glass facade", "window", "curtain wall", "greenhouse", "skylight")),
    _m("brick_wall", "built", eps_r=("itu", "brick"), rms_height_m=0.006, diff_db40=-14.0, patch_std_db=1.5,
       patch_corr_m=10, nu=8, colour=_COL_NONE, confidence="estimate",
       source=_SRC_OH + "; ITU-R P.2040 brick; mortar grooves (estimate)", aliases=("brick", "masonry", "wall")),
    _m("concrete_wall", "built", eps_r=("itu", "concrete"), rms_height_m=0.002, spec_w=0.05, spec_slope=0.03,
       diff_db40=-18.0, patch_std_db=1.5, patch_corr_m=15, nu=10, colour=_COL_NONE, confidence="estimate",
       source=_SRC_OH + "; ITU-R P.2040 concrete; formwork panels act as specular facets",
       aliases=("facade", "concrete facade", "retaining wall", "seawall", "quay wall")),
    _m("building_generic", "built", eps_r=("itu", "concrete"), rms_height_m=0.005, spec_w=0.1, spec_slope=0.05,
       diff_db40=-4.0, diff_n=0.5, diff_hh_db=1.0, diff_hv_db=-10.0, patch_std_db=3.0, patch_corr_m=20, nu=1.0,
       hard_target=True, colour=_COL_NONE, confidence="estimate",
       source=_SRC_URB + "; unresolved dense urban (layover + dihedrals) used when no geometry",
       aliases=("building", "buildings", "urban", "built-up", "structure", "house", "warehouse", "industrial",
                "commercial")),
    _m("painted_steel", "metal", eps_r=("itu", "metal"), oh_w=0.0, spec_w=0.3, spec_slope=0.05,
       diff_db40=2.0, diff_n=0.5, diff_hh_db=1.0, diff_hv_db=-10.0, patch_std_db=3.0, patch_corr_m=12, nu=0.7,
       hard_target=True, colour=_COL_NONE, confidence="estimate",
       source=_SRC_URB + "; stacked ISO containers: corrugated walls + inter-box dihedrals, ~0..+5 dB; colour ignored",
       aliases=("container", "containers", "container stack", "shipping container", "intermodal", "steel",
                "painted metal", "tank", "storage tank", "metal")),
    _m("steel_structure", "metal", eps_r=("itu", "metal"), oh_w=0.0, diff_db40=5.0, diff_n=0.0,
       diff_hh_db=1.0, diff_hv_db=-8.0, patch_std_db=3.0, patch_corr_m=8, nu=0.5, hard_target=True,
       colour=_COL_NONE, confidence="estimate",
       source=_SRC_URB + "; lattice cranes, gantries, pylons, pipe racks: many dihedrals/trihedrals",
       aliases=("crane", "gantry", "ship to shore crane", "sts crane", "rtg", "pylon", "tower", "bridge steel",
                "pipe rack", "lattice")),
    _m("ship_hull", "metal", eps_r=("itu", "metal"), oh_w=0.0, spec_w=0.3, spec_slope=0.03, diff_db40=0.0,
       diff_n=0.5, diff_hv_db=-10.0, patch_std_db=3.0, patch_corr_m=15, nu=0.7, hard_target=True,
       coherence_time_s=2.0, colour=_COL_NONE, confidence="estimate",
       source=_SRC_URB + "; moored vessels: hull-water dihedral + superstructure; slow motion (estimate)",
       aliases=("ship", "vessel", "boat", "tanker", "container ship", "tug", "barge")),
    _m("vehicles", "metal", eps_r=("itu", "metal"), oh_w=0.0, spec_w=0.2, spec_slope=0.1, diff_db40=-2.0,
       diff_n=0.5, diff_hv_db=-9.0, patch_std_db=3.0, patch_corr_m=10, nu=0.8, hard_target=True,
       colour=_COL_NONE, confidence="estimate",
       source=_SRC_URB + "; parked cars/trucks as distributed clutter (car RCS ~10-20 dBsm, ~10 m^2 each)",
       aliases=("car", "cars", "parking", "parking lot", "truck", "trucks", "vehicle", "chassis")),
    _m("rubber", "other", eps_r=complex(3.0, -0.1), rms_height_m=0.001, spec_w=0.05, spec_slope=0.05, diff_db40=-22.0,
       patch_std_db=1.0, patch_corr_m=20, nu=30, colour=_COL_NONE, confidence="estimate",
       source=_SRC_OH + "; rubber eps ~3 (estimate); running tracks, playgrounds, tyre piles differ",
       aliases=("tyre", "tire", "running track", "playground surface", "track surface")),
    _m("artificial_turf", "other", eps_r=complex(2.5, -0.05), rms_height_m=0.004, diff_db40=-19.0,
       patch_std_db=1.0, patch_corr_m=40, nu=30, colour=_COL_NONE, confidence="estimate",
       source=_SRC_OH + "; plastic blades + rubber infill (estimate)",
       aliases=("astroturf", "synthetic turf", "sports field", "pitch")),
    _m("wood_deck", "other", eps_r=("itu", "wood"), rms_height_m=0.003, diff_db40=-15.0, diff_n=1.5,
       patch_std_db=1.5, patch_corr_m=10, nu=10, colour=(-2.0, 0.0, 0.0, 0.45), confidence="estimate",
       source=_SRC_OH + "; ITU-R P.2040 wood; plank gaps add diffuse (estimate)",
       aliases=("wood", "timber", "boardwalk", "wooden pier", "deck", "lumber", "pallets")),
    _m("unknown", "other", eps_r=complex(5.0, -0.3), rms_height_m=0.006, diff_db40=-14.0, patch_std_db=2.0,
       patch_corr_m=20, nu=10, colour=_COL_NONE, confidence="estimate",
       source="Generic fallback: median land clutter X VV ~-12 dB at 40 deg (estimate)",
       aliases=("unclassified", "other", "default", "background", "no data", "misc")),
]

MATERIALS: dict[str, MaterialSpec] = {m.name: m for m in _LIST}
MATERIAL_NAMES: list[str] = list(MATERIALS)
MATERIAL_IDS: dict[str, int] = {n: i for i, n in enumerate(MATERIAL_NAMES)}
N_MATERIALS = len(MATERIAL_NAMES)
UNKNOWN_ID = MATERIAL_IDS["unknown"]


# ---------------------------------------------------------------------------
# physics
# ---------------------------------------------------------------------------
def fresnel(eps, theta):
    """|R_v|^2, |R_h|^2 for a half-space of complex permittivity eps."""
    eps = complex(eps)
    c = np.cos(theta)
    s2 = np.sin(theta) ** 2
    root = np.sqrt(eps - s2 + 0j)
    rh = (c - root) / (c + root)
    rv = (eps * c - root) / (eps * c + root)
    return np.abs(rv) ** 2, np.abs(rh) ** 2


def _oh_model(eps, ks, theta):
    """Oh, Sarabandi & Ulaby (1992). Returns (vv, hh, hv) linear."""
    ks = float(np.clip(ks, 0.05, 6.0))
    eps = complex(eps)
    g0 = abs((1 - np.sqrt(eps)) / (1 + np.sqrt(eps))) ** 2
    gv, gh = fresnel(eps, theta)
    c3 = np.cos(theta) ** 3
    p = (1.0 - (2.0 * theta / np.pi) ** (1.0 / (3.0 * g0)) * np.exp(-ks)) ** 2
    q = 0.23 * np.sqrt(g0) * (1.0 - np.exp(-ks))
    g = 0.7 * (1.0 - np.exp(-0.65 * ks ** 1.8))
    vv = g * c3 / np.sqrt(np.maximum(p, 1e-12)) * (gv + gh)
    hh = g * np.sqrt(p) * c3 * (gv + gh)
    return vv, hh, q * vv


def _go_lobe(eps, slope, theta):
    eps = complex(eps)
    g0 = abs((1 - np.sqrt(eps)) / (1 + np.sqrt(eps))) ** 2
    c = np.maximum(np.cos(theta), 1e-6)
    t2 = np.tan(np.minimum(theta, np.pi / 2 - 1e-6)) ** 2
    s2 = slope ** 2
    return g0 * np.exp(-t2 / (2 * s2)) / (2 * s2 * c ** 4)


def sigma0_components(name_or_id, theta_rad, band="X", pol="VV"):
    """Exact (untabulated) mean sigma0 components for one material.

    Returns dict of linear arrays: spec, surface (oh+diff, after canopy loss), vol, total.
    """
    spec = _spec(name_or_id)
    band = band.upper()
    pol = pol.upper()
    if pol == "VH":
        pol = "HV"
    th = np.clip(np.asarray(theta_rad, dtype=np.float64), 0.0, np.pi / 2)
    f = BANDS_HZ[band]
    fr = f / BANDS_HZ["X"]
    k = 2 * np.pi * f / C0
    eps = _eps_for(spec, band)
    cos_t = np.maximum(np.cos(th), 1e-6)

    out_spec = np.zeros_like(th)
    if spec.spec_w > 0 and pol != "HV":
        out_spec = spec.spec_w * _go_lobe(eps, spec.spec_slope, th)

    surf = np.zeros_like(th)
    if spec.oh_w > 0:
        vv, hh, hv = _oh_model(eps, k * spec.rms_height_m, th)
        surf = surf + spec.oh_w * (1 - spec.spec_w) * {"VV": vv, "HH": hh, "HV": hv}[pol]
    if spec.diff_db40 is not None:
        lvl = 10 ** (spec.diff_db40 / 10) * fr ** spec.diff_band_p
        lvl *= 10 ** ({"VV": 0.0, "HH": spec.diff_hh_db, "HV": spec.diff_hv_db}[pol] / 10)
        surf = surf + lvl * (cos_t / np.cos(_DEG40)) ** spec.diff_n

    vol = np.zeros_like(th)
    if spec.vol_db is not None:
        tau = spec.tau * fr ** spec.tau_band_p
        att = np.exp(-2 * tau / cos_t)
        gam = 10 ** (spec.vol_db / 10) * fr ** spec.vol_band_p
        gam *= 10 ** ({"VV": 0.0, "HH": spec.vol_hh_db, "HV": spec.vol_hv_db}[pol] / 10)
        vol = gam * cos_t * (1 - att)
        surf = surf * att
        out_spec = out_spec * att
    total = out_spec + surf + vol
    return {"spec": out_spec, "surface": surf, "vol": vol, "total": total}


# Empirical per-material corrections [dB] by band, measured against real images (scripts/calib_sigma0.py).
# Empty by default; set_calibration() or RFECHO_CALIB=<json {"X": {"material": dB}}> turns them on.
CALIB_DB: dict = {}


def set_calibration(table):
    """Install per-band material offsets {band: {material name: dB}} and clear the cached tables."""
    CALIB_DB.clear()
    for b, d in (table or {}).items():
        CALIB_DB[b.upper()] = {_spec(k).name: float(v) for k, v in d.items()}
    _table_db.cache_clear()


def calibration_offset_db(name_or_id, band="X"):
    return CALIB_DB.get(band.upper(), {}).get(_spec(name_or_id).name, 0.0)


def sigma0_curve(name_or_id, theta_rad, band="X", pol="VV", db=False):
    """Mean sigma0(theta) of one material (no randomisation), including any calibration offset. Linear unless db=True."""
    t = sigma0_components(name_or_id, theta_rad, band, pol)["total"]
    off = calibration_offset_db(name_or_id, band)
    if off:
        t = t * 10 ** (off / 10)
    return 10 * np.log10(np.maximum(t, 10 ** (FLOOR_DB / 10))) if db else t


@lru_cache(maxsize=None)
def _table_db(band="X", pol="VV"):
    th = np.deg2rad(_TAB_THETA_DEG)
    tab = np.empty((N_MATERIALS, th.size + 1), dtype=np.float32)  # +1 pad for idx+1 at 90 deg
    for i, n in enumerate(MATERIAL_NAMES):
        tab[i, :-1] = sigma0_curve(n, th, band, pol, db=True)
    tab[:, -1] = tab[:, -2]
    tab.setflags(write=False)
    return tab


def _param_array(attr, dtype=np.float32):
    return np.array([getattr(MATERIALS[n], attr) for n in MATERIAL_NAMES], dtype=dtype)


@lru_cache(maxsize=None)
def _params():
    col = np.array([MATERIALS[n].colour for n in MATERIAL_NAMES], dtype=np.float32)
    return dict(
        patch_std=_param_array("patch_std_db"),
        patch_corr=_param_array("patch_corr_m", np.float64),
        nu=_param_array("nu"),
        coh=_param_array("coherence_time_s", np.float64),
        spec_w=_param_array("spec_w"),
        hard=_param_array("hard_target", bool),
        col=col,
        col_cap=_param_array("colour_cap_db"),
    )


# ---------------------------------------------------------------------------
# hashing / deterministic noise
# ---------------------------------------------------------------------------
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_GOLD = np.uint64(0x9E3779B97F4A7C15)


def _mix(x):
    """splitmix64 finaliser on uint64 arrays (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        x = x + _GOLD
        x = (x ^ (x >> np.uint64(30))) * _M1
        x = (x ^ (x >> np.uint64(27))) * _M2
        return x ^ (x >> np.uint64(31))


def hash64(*keys, salt=0):
    """Stable 64-bit hash of integer arrays (broadcast)."""
    h = _mix(np.uint64(salt & 0xFFFFFFFFFFFFFFFF) + np.zeros(1, np.uint64))
    for k in keys:
        k = np.asarray(k)
        if k.dtype.kind == "f":
            k = np.floor(k).astype(np.int64)
        h = _mix(h ^ k.astype(np.int64).view(np.uint64) if k.dtype != np.uint64 else h ^ k)
    return h


def _u01(h, hi=False):
    """Uniform (0,1) float32 from 24 bits of the hash (hi or lo half)."""
    b = (h >> np.uint64(40)) if hi else ((h >> np.uint64(8)) & np.uint64(0xFFFFFF))
    return (b.astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 16777216.0)


def _gauss(h):
    """Standard normal (float32) from one 64-bit hash (Box-Muller on two 24-bit fields)."""
    u1 = _u01(h, False)
    u2 = _u01(h, True)
    return np.sqrt(np.float32(-2.0) * np.log(u1)) * np.cos(np.float32(2 * np.pi) * u2)


def value_noise(x, y, corr_m, key, salt=0):
    """Unit-variance Gaussian value noise, smooth on scale corr_m [m].

    x, y float arrays (metres), corr_m scalar or array, key int array (e.g. material id).
    Exact unit variance everywhere (bilinear weights renormalised)."""
    gx = np.asarray(x, np.float64) / corr_m
    gy = np.asarray(y, np.float64) / corr_m
    ix = np.floor(gx)
    iy = np.floor(gy)
    fx = (gx - ix).astype(np.float32)
    fy = (gy - iy).astype(np.float32)
    ix = ix.astype(np.int64)
    iy = iy.astype(np.int64)
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    acc = np.zeros(fx.shape, np.float32)
    wsum = np.zeros(fx.shape, np.float32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
        acc += w * _gauss(hash64(ix + dx, iy + dy, key, salt=salt))
        wsum += w * w
    return acc / np.sqrt(wsum)


def gamma_texture(h, nu):
    """Unit-mean Gamma(nu, 1/nu) deviates from a hash, vectorised.

    Wilson-Hilferty for shape nu+1, then Marsaglia boost U^(1/nu) for shape nu.
    nu=inf -> 1."""
    nu = np.broadcast_to(np.asarray(nu, np.float32), np.shape(h))
    inf = ~np.isfinite(nu)
    nf = np.where(inf, np.float32(1e6), nu)
    a = nf + np.float32(1.0)
    c = np.float32(1.0 / 9.0) / a
    g = a * np.maximum(np.float32(1.0) - c + _gauss(h) * np.sqrt(c), np.float32(1e-3)) ** 3
    u = _u01(_mix(h), False)
    g *= np.exp(np.log(u) / nf)
    g /= nf
    if inf.any():
        g[inf] = 1.0
    return g


# ---------------------------------------------------------------------------
# colour modulation
# ---------------------------------------------------------------------------
def colour_features(rgb):
    """Luminance [0,1], redness, greenness (chromaticity differences ~[-1,1])."""
    rgb = np.asarray(rgb)
    f = rgb.astype(np.float32)
    if rgb.dtype == np.uint8 or f.max(initial=0) > 1.0:
        f = f / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    s = r + g + b + 1e-3
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return lum, (r - g) / s, (g - 0.5 * (r + b)) / s


def colour_offset_db(material_ids, rgb, strength=1.0):
    """Within-class dB offset from optical colour (see module docstring for signs)."""
    mids = np.asarray(material_ids)
    if strength == 0 or rgb is None:
        return np.zeros(mids.shape, np.float32)
    p = _params()
    lum, red, grn = colour_features(rgb)
    c = p["col"][mids]
    off = c[..., 0] * (lum - c[..., 3]) + c[..., 1] * red + c[..., 2] * grn
    cap = p["col_cap"][mids]
    return (strength * np.clip(off, -cap, cap)).astype(np.float32)


# ---------------------------------------------------------------------------
# main API
# ---------------------------------------------------------------------------
def _spec(name_or_id) -> MaterialSpec:
    if isinstance(name_or_id, MaterialSpec):
        return name_or_id
    if isinstance(name_or_id, (int, np.integer)):
        return MATERIALS[MATERIAL_NAMES[int(name_or_id)]]
    return MATERIALS[MATERIAL_NAMES[resolve_material(name_or_id)]]


def as_material_ids(material_ids):
    """Accept int ids, or names/legend strings (resolved via `resolve_material`)."""
    a = np.asarray(material_ids)
    if a.dtype.kind in "iu":
        if a.size and (a.min() < 0 or a.max() >= N_MATERIALS):
            raise ValueError("material id out of range")
        return a.astype(np.int16, copy=False)
    uniq, inv = np.unique(a.astype(str), return_inverse=True)
    lut = np.array([resolve_material(u) for u in uniq], np.int16)
    return lut[inv].reshape(a.shape)


_CHUNK = 1 << 20


def sigma0(material_ids, local_incidence_rad, rgb=None, seed_field=None, band="X", pol="VV", *,
           xy=None, cell_index=None, seed=0, colour_strength=1.0, patch_variation=True,
           texture=True, return_db=False, n_threads=None):
    """Per-cell sigma0 (linear, float32) with deterministic randomisation.

    material_ids        : int array (ids into MATERIAL_NAMES) or array of names/legend strings.
    local_incidence_rad : same shape; local incidence vs facet normal. >pi/2 (back-facing) -> 0.
    rgb                 : optional (...,3) uint8 or float [0,1] optical colour, same leading shape.
    seed_field          : optional int array, e.g. segment/patch id; one offset per (value, material).
    xy                  : optional (x, y) tuple or (...,2) array in metres -> spatially correlated
                          patch offsets (value noise at material patch_corr_m) and crop-stable
                          per-cell texture (cell key = xy quantised to 1 cm).
    cell_index          : optional int array used as per-cell key when xy is None (default flat index).
    seed                : global int seed (salt) for all randomisation.
    colour_strength     : multiplier on colour offsets (0 disables).
    patch_variation / texture : switch the two random components.
    n_threads           : worker threads for large inputs (numpy releases the GIL); default os.cpu_count().
    Results are bit-identical regardless of chunking/threading.
    """
    mids = as_material_ids(material_ids)
    shape = mids.shape
    n = mids.size
    if n <= 2 * _CHUNK or n_threads == 1:
        return _sigma0_impl(mids, local_incidence_rad, rgb, seed_field, band, pol, xy, cell_index, seed,
                            colour_strength, patch_variation, texture, return_db)
    import os
    from concurrent.futures import ThreadPoolExecutor
    mids = mids.reshape(-1)
    th = np.asarray(local_incidence_rad, np.float32).reshape(-1)
    if th.size == 1:
        th = np.full(n, th[0], np.float32)
    rgb_f = None if rgb is None else np.asarray(rgb).reshape(-1, 3)
    sf = None if seed_field is None else np.asarray(seed_field).reshape(-1)
    if xy is not None:
        xy = (np.stack([np.asarray(xy[0]).reshape(-1), np.asarray(xy[1]).reshape(-1)], -1)
              if isinstance(xy, tuple) else np.asarray(xy).reshape(-1, 2))
    ci = np.arange(n) if cell_index is None else np.asarray(cell_index).reshape(-1)
    out = np.empty(n, np.float32)

    def work(i):
        sl = slice(i, min(i + _CHUNK, n))
        out[sl] = _sigma0_impl(mids[sl], th[sl], None if rgb_f is None else rgb_f[sl],
                               None if sf is None else sf[sl], band, pol,
                               None if xy is None else xy[sl], ci[sl], seed, colour_strength,
                               patch_variation, texture, return_db)

    _table_db(band.upper(), pol.upper().replace("VH", "HV"))
    _params()
    with ThreadPoolExecutor(n_threads or os.cpu_count() or 1) as ex:
        list(ex.map(work, range(0, n, _CHUNK)))
    return out.reshape(shape)


def _sigma0_impl(mids, local_incidence_rad, rgb, seed_field, band, pol, xy, cell_index, seed,
                 colour_strength, patch_variation, texture, return_db):
    shape = mids.shape
    mids = mids.reshape(-1)
    n = mids.size
    th = np.abs(np.asarray(local_incidence_rad, np.float32).reshape(-1))
    if th.size == 1 and n > 1:
        th = np.full(n, th[0], np.float32)
    pol = pol.upper().replace("VH", "HV")
    tab = _table_db(band.upper(), pol)

    # mean curve lookup, linear interpolation in dB
    pos = np.minimum(th, np.float32(np.pi / 2)) * np.float32(180.0 / np.pi / _TAB_STEP_DEG)
    i0 = pos.astype(np.int32)
    w = pos - i0
    flat = tab.reshape(-1)
    base = mids.astype(np.int32) * np.int32(tab.shape[1]) + i0
    db = flat[base] * (1 - w) + flat[base + 1] * w

    p = _params()
    if xy is not None:
        xy = np.asarray(xy, np.float64) if not isinstance(xy, tuple) else np.stack(
            [np.asarray(xy[0], np.float64).reshape(-1), np.asarray(xy[1], np.float64).reshape(-1)], -1)
        xy = xy.reshape(-1, 2)
        x, y = xy[:, 0], xy[:, 1]
    sf = None if seed_field is None else np.asarray(seed_field).reshape(-1).astype(np.int64)

    if patch_variation:
        std = p["patch_std"][mids]
        if xy is not None:
            key = mids.astype(np.int64)
            g = value_noise(x, y, p["patch_corr"][mids], key, salt=seed * 7919 + 1)
            if sf is not None:
                g = np.float32(np.sqrt(0.5)) * (g + _gauss(hash64(sf, key, salt=seed * 7919 + 2)))
        elif sf is not None:
            g = _gauss(hash64(sf, mids, salt=seed * 7919 + 2))
        else:
            ci = np.arange(n) if cell_index is None else np.asarray(cell_index).reshape(-1)
            g = _gauss(hash64(ci, mids, salt=seed * 7919 + 3))
        db = db + std * g

    if rgb is not None and colour_strength:
        db = db + colour_offset_db(mids, np.asarray(rgb).reshape(-1, 3), colour_strength)

    if return_db:
        out = db
        out[th > np.pi / 2] = -np.inf
    else:
        out = np.power(np.float32(10.0), db * np.float32(0.1), dtype=np.float32)
        if texture:
            if xy is not None:
                ck = (np.round(x * 100).astype(np.int64), np.round(y * 100).astype(np.int64))
            else:
                ck = (np.arange(n) if cell_index is None else np.asarray(cell_index).reshape(-1),)
            out *= gamma_texture(hash64(*ck, mids, salt=seed * 7919 + 4), p["nu"][mids])
        out[th > np.pi / 2] = 0.0
    return out.reshape(shape)


def specular_fraction(material_ids, local_incidence_rad=None, band="X", pol="VV"):
    """Fraction of mean sigma0 due to the specular (GO) lobe at the given local incidence.
    With local_incidence_rad=None returns the material's specular area fraction spec_w."""
    mids = as_material_ids(material_ids)
    if local_incidence_rad is None:
        return _params()["spec_w"][mids]
    th = np.broadcast_to(np.asarray(local_incidence_rad, np.float64), mids.shape)
    out = np.zeros(mids.shape, np.float64)
    for m in np.unique(mids):
        sel = mids == m
        c = sigma0_components(int(m), th[sel], band, pol)
        out[sel] = c["spec"] / np.maximum(c["total"], 1e-30)
    return out


def coherence_time_s(material_ids):
    """Decorrelation time of the scatterers [s] (inf for static). Water ~10-50 ms, vegetation 0.2-1 s."""
    return _params()["coh"][as_material_ids(material_ids)]


def texture_shape(material_ids):
    """K-distribution texture shape nu (inf = no texture)."""
    return _params()["nu"][as_material_ids(material_ids)]


def is_hard_target(material_ids):
    return _params()["hard"][as_material_ids(material_ids)]


# ---------------------------------------------------------------------------
# canonical scatterers
# ---------------------------------------------------------------------------
def plate_rcs(area_m2, wavelength_m, misalignment_rad=0.0, length_m=None):
    """Flat plate broadside RCS 4 pi A^2 / lambda^2, with sinc^2 pattern over length_m."""
    s = 4 * np.pi * np.asarray(area_m2) ** 2 / wavelength_m ** 2
    if length_m is not None:
        s = s * np.sinc(2 * np.asarray(length_m) * np.sin(misalignment_rad) / wavelength_m) ** 2
    return s


def dihedral_rcs(h_m, len_m, wavelength_m, misalignment_rad=0.0):
    """Right-angle dihedral (wall-ground) peak RCS 8 pi h^2 L^2 / lambda^2 [m^2], times the
    sinc^2 azimuth pattern of an aperture of length L for rotation about the vertical axis
    (misalignment from broadside), with cos^2 obliquity.  Elevation dependence of the
    90-deg dihedral is weak (retro-reflecting in that plane) and ignored."""
    h = np.asarray(h_m, np.float64)
    L = np.asarray(len_m, np.float64)
    a = np.asarray(misalignment_rad, np.float64)
    peak = 8 * np.pi * h ** 2 * L ** 2 / wavelength_m ** 2
    return peak * np.sinc(2 * L * np.sin(a) / wavelength_m) ** 2 * np.cos(a) ** 2


def trihedral_rcs(edge_m, wavelength_m):
    """Triangular trihedral corner reflector peak RCS 4 pi a^4 / (3 lambda^2)."""
    return 4 * np.pi * np.asarray(edge_m) ** 4 / (3 * wavelength_m ** 2)


# ---------------------------------------------------------------------------
# legend-name resolution
# ---------------------------------------------------------------------------
def _norm(s):
    s = str(s).lower()
    s = s.split(":")[-1] if ":" in s else s
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    # singularise trivially
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in s.split())


@lru_cache(maxsize=1)
def _alias_index():
    idx = {}
    for n, m in MATERIALS.items():
        for a in (n, n.replace("_", " ")) + tuple(m.aliases):
            idx.setdefault(_norm(a), MATERIAL_IDS[n])
    return idx


_KEYWORDS = [  # (token, material) priority order for partial matches
    ("container", "painted_steel"), ("crane", "steel_structure"), ("gantry", "steel_structure"),
    ("ship", "ship_hull"), ("vessel", "ship_hull"), ("boat", "ship_hull"),
    ("rail", "rail_track"), ("track", "rail_track"), ("solar", "solar_panel"),
    ("corrugated", "metal_roof_corrugated"), ("tile", "tile_roof"), ("shingle", "tile_roof"),
    ("membrane", "membrane_roof"), ("tar", "membrane_roof"),
    ("metal roof", "metal_roof_flat"), ("industrial roof", "metal_roof_flat"), ("roof", "membrane_roof"),
    ("glass", "glass"), ("window", "glass"), ("brick", "brick_wall"),
    ("apron", "concrete_apron"), ("yard", "concrete_apron"), ("quay", "concrete_apron"),
    ("wharf", "concrete_apron"), ("concrete", "concrete_rough"), ("cement", "concrete_rough"),
    ("asphalt", "asphalt_aged"), ("road", "asphalt_aged"), ("street", "asphalt_aged"),
    ("parking", "vehicles"), ("car", "vehicles"), ("vehicle", "vehicles"), ("truck", "vehicles"),
    ("gravel", "gravel"), ("ballast", "rail_ballast"),
    ("harbour", "water_harbour"), ("harbor", "water_harbour"), ("sea", "water_rough"),
    ("ocean", "water_rough"), ("lake", "freshwater_lake"), ("water", "water_harbour"), ("river", "water_harbour"),
    ("marsh", "wetland_marsh"), ("wetland", "wetland_marsh"), ("mud", "mud_flat"),
    ("palm", "palm_trees"), ("conifer", "conifer_canopy"), ("pine", "conifer_canopy"),
    ("forest", "deciduous_canopy"), ("tree", "deciduous_canopy"), ("canopy", "deciduous_canopy"),
    ("shrub", "shrub"), ("bush", "shrub"), ("crop", "crop_low"), ("grass", "grass_short"),
    ("vegetation", "grass_tall"), ("veg", "grass_tall"),
    ("sand", "sand_dry"), ("beach", "sand_dry"), ("snow", "snow_dry"), ("ice", "glacier_ice"),
    ("granite", "granite"), ("basalt", "basalt"), ("limestone", "limestone"), ("sandstone", "sandstone"),
    ("shale", "shale"), ("scree", "scree_talus"), ("talus", "scree_talus"), ("riprap", "riprap"),
    ("breakwater", "riprap"), ("rock", "granite"), ("stone", "granite"),
    ("soil", "bare_soil_dry"), ("dirt", "dirt_road"), ("ground", "bare_soil_dry"), ("bare", "bare_soil_dry"),
    ("wood", "wood_deck"), ("rubber", "rubber"), ("turf", "artificial_turf"),
    ("steel", "painted_steel"), ("metal", "painted_steel"), ("tank", "painted_steel"),
    ("building", "building_generic"), ("urban", "building_generic"), ("house", "building_generic"),
    ("warehouse", "metal_roof_flat"), ("structure", "building_generic"), ("pavement", "asphalt_aged"),
    ("paved", "asphalt_aged"),
]


@lru_cache(maxsize=4096)
def resolve_material(name, fallback="unknown") -> int:
    """Map an arbitrary legend / class string (or id / exact name) to a material id.

    Order: exact name/alias (normalised: lower case, prefix before ':' dropped, punctuation->space,
    trivial plural strip) -> keyword containment (ordered priority list) -> difflib fuzzy match
    against names+aliases (cutoff 0.75) -> fallback."""
    if isinstance(name, (int, np.integer)):
        return int(name)
    raw = str(name)
    if raw in MATERIAL_IDS:
        return MATERIAL_IDS[raw]
    s = _norm(raw)
    idx = _alias_index()
    if s in idx:
        return idx[s]
    padded = f" {s} "
    for kw, mat in _KEYWORDS:
        if f" {kw}" in padded:
            return MATERIAL_IDS[mat]
    m = difflib.get_close_matches(s, list(idx), n=1, cutoff=0.75)
    if m:
        return idx[m[0]]
    return MATERIAL_IDS[fallback]


def material_table(theta_deg=42.0, band="X"):
    """List of (name, VV dB, HH dB, HV dB, confidence) at a given incidence, for reports."""
    th = np.deg2rad(theta_deg)
    rows = []
    for n in MATERIAL_NAMES:
        rows.append((n, *(float(sigma0_curve(n, th, band, p, db=True)) for p in ("VV", "HH", "HV")),
                     MATERIALS[n].confidence))
    return rows


__all__ = [
    "MaterialSpec", "MATERIALS", "MATERIAL_NAMES", "MATERIAL_IDS", "N_MATERIALS", "BANDS_HZ",
    "sigma0", "sigma0_curve", "sigma0_components", "resolve_material", "as_material_ids",
    "dihedral_rcs", "trihedral_rcs", "plate_rcs", "specular_fraction", "coherence_time_s",
    "texture_shape", "is_hard_target", "colour_offset_db", "colour_features", "value_noise",
    "gamma_texture", "hash64", "fresnel", "itu_p2040_eps", "material_table",
]


if os.environ.get("RFECHO_CALIB"):
    import json as _json
    with open(os.environ["RFECHO_CALIB"]) as _f:
        set_calibration(_json.load(_f))
