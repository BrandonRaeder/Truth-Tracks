"""Original deterministic building appearance priors shared by core/context.

This module does not modify geometry, native assets or existing scene fields.
Its CLI writes a separate, hash-bound preview sidecar. Architectural details are
inferred unless a supported mapped tag exists; climate is not architecture.
See tools/BUILDING_ARCHETYPES_LICENSE for the scoped MIT grant.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PALETTE = ROOT / "data/assets/buildings/archetype_palette_v1.json"
VERSION = "building_archetypes_v1"
WALL_MATERIALS = {"brick": "brick", "bricks": "brick", "plaster": "plaster",
                  "stucco": "plaster", "concrete": "concrete", "wood": "timber",
                  "timber": "timber", "metal": "metal", "steel": "metal", "glass": "glass"}
ROOF_MATERIALS = {"slate": "slate", "metal": "metal", "metal_sheet": "metal", "steel": "metal",
                  "roofing_felt": "membrane", "asphalt": "shingle", "shingle": "shingle",
                  "glass": "glass", "grass": "grass"}
ROOF_SHAPES = {"flat", "gabled", "hipped", "half-hipped", "pyramidal", "skillion", "gambrel",
               "mansard", "dome", "round", "onion", "saltbox", "sawtooth", "conical"}
COLOURS = {"white": "#eeeeea", "grey": "#808080", "gray": "#808080", "red": "#993f32",
           "brown": "#73533a", "beige": "#d6c8a9", "yellow": "#d5c074", "blue": "#55758a",
           "green": "#6c7960", "black": "#252729", "orange": "#c47e45"}
KOPPEN = {"unknown", "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc",
          "Cwa", "Cwb", "Cwc", "Cfa", "Cfb", "Cfc", "Dsa", "Dsb", "Dsc", "Dsd", "Dwa",
          "Dwb", "Dwc", "Dwd", "Dfa", "Dfb", "Dfc", "Dfd", "ET", "EF"}
ATTRIBUTE_NAMES = {"use", "family", "height_m", "wall_material", "roof_material", "wall_color_linear", "roof_color_linear",
                   "roof_shape", "floors", "floor_height_m", "bay_width_m", "window_width_m", "window_height_m",
                   "window_sill_m", "rhythm", "trim", "entry"}
FAMILIES = {"dwelling_lowrise", "residential_multistorey", "commercial_lowrise", "commercial_tall", "industrial_large",
            "ancillary", "parking", "canopy", "generic_lowrise"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _number(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", str(value))
    if not match:
        return None
    return float(match[1])


def colour(value):
    """Return linear RGB for the supported mapped sRGB colour vocabulary."""
    value = str(value).strip().lower()
    value = COLOURS.get(value, value)
    if re.fullmatch(r"#[0-9a-f]{3}", value):
        value = "#" + "".join(c * 2 for c in value[1:])
    if not re.fullmatch(r"#[0-9a-f]{6}", value):
        return None
    def linear(v):
        return v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
    return [linear(int(value[i:i + 2], 16) / 255) for i in (1, 3, 5)]


def _attribute(value, status, source, raw=None, note=None):
    result = {"value": value, "status": status, "source": source}
    if raw is not None:
        result["raw"] = raw
    if note:
        result["note"] = note
    return result


def _unit(identity, channel):
    # Independent channels keep a future added choice from shifting old ones.
    integer = int.from_bytes(hashlib.sha256(f"{VERSION}/{identity}/{channel}".encode()).digest()[:8], "big")
    return integer / 18446744073709551616


def _pick(identity, channel, values):
    return values[min(len(values) - 1, int(_unit(identity, channel) * len(values)))]


def _between(identity, channel, bounds):
    return round(bounds[0] + _unit(identity, channel) * (bounds[1] - bounds[0]), 6)


def footprint_metrics(footprint):
    """Translation/rotation/order-independent area/perimeter, not a roof survey.

    Upstream must supply a valid simple outer ring. Courtyard area is not
    subtracted here: callers with holes must provide footprint_area_m2 below.
    """
    if not isinstance(footprint, (list, tuple)) or not 3 <= len(footprint) <= 20000:
        raise ValueError("Building needs a bounded footprint ring")
    points = []
    for p in footprint:
        if not isinstance(p, (list, tuple)) or len(p) < 2 or any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in p[:2]):
            raise ValueError("Invalid footprint coordinate")
        points.append((float(p[0]), float(p[1])))
    if points[0] == points[-1]:
        points.pop()
    if len(points) < 3:
        raise ValueError("Degenerate footprint ring")
    # Subtract the anchor before products to avoid large-ENU cancellation.
    x0, y0 = points[0]
    local = [(x - x0, y - y0) for x, y in points]
    area = abs(math.fsum(a[0] * b[1] - b[0] * a[1] for a, b in zip(local, local[1:] + local[:1]))) * .5
    perimeter = math.fsum(math.dist(a, b) for a, b in zip(local, local[1:] + local[:1]))
    if area < .5 or not math.isfinite(area) or not math.isfinite(perimeter) or perimeter <= 0:
        raise ValueError("Degenerate footprint area")
    return {"outer_area_m2": round(area, 6), "perimeter_m": round(perimeter, 6),
            "compactness": round(min(1., 4 * math.pi * area / perimeter ** 2), 6), "vertices": len(points)}


def load_palette(path=PALETTE):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    expected = {"dwelling_lowrise", "residential_multistorey", "commercial_lowrise", "commercial_tall",
                "industrial_large", "ancillary", "parking", "canopy", "generic_lowrise"}
    if value.get("schema_version") != 1 or set(value.get("profiles", {})) != expected:
        raise ValueError("Unsupported building archetype palette")
    curtain = value.get("curtain_wall_bay_width_m", [])
    if len(curtain) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in curtain) or not .65 <= curtain[0] <= curtain[1] <= 3:
        raise ValueError("Invalid curtain-wall bay dimensions")
    for p in value["profiles"].values():
        if not 0 <= p["pitched_probability"] <= 1:
            raise ValueError("Invalid roof prior")
        for k in ("wall_srgb", "roof_srgb"):
            if not p[k] or any(colour(c) is None for c in p[k]):
                raise ValueError("Invalid palette colour")
        if not p["wall_roles"] or set(p["wall_roles"]) - set(WALL_MATERIALS.values()):
            raise ValueError("Unsupported palette wall role")
        for k in ("bay_width_m", "floor_height_m", "window_width_m", "window_height_m", "window_sill_m"):
            bounds = p[k]
            if len(bounds) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in bounds) or not 0 < bounds[0] <= bounds[1] < 20:
                raise ValueError("Invalid facade dimensions")
    return value


def _use(tags, height, area):
    groups = {"residential": {"house", "detached", "semidetached_house", "terrace", "residential", "apartments", "bungalow", "dormitory"},
              "commercial": {"commercial", "retail", "office", "hotel", "civic", "public", "school", "university", "hospital"},
              "industrial": {"industrial", "warehouse", "manufacture", "factory"},
              "garage": {"garage", "garages", "shed", "outbuilding", "barn", "stable"},
              "parking": {"parking", "parking_garage"}, "canopy": {"roof", "carport"}}
    for key in ("building:use", "building", "building:part"):
        raw = str(tags.get(key, "")).strip().lower()
        for use, kinds in groups.items():
            if raw in kinds:
                return _attribute(use, "mapped", "osm:" + key, raw,
                                  "Mapped semantic category, not independently surveyed occupancy.")
    raw = {key: tags[key] for key in ("building:use", "building", "building:part") if key in tags}
    # Do not invent residential occupancy from a small footprint alone.
    return _attribute("unknown", "inferred", "no_supported_mapped_use", raw or None,
                      "Height and area condition the generic form; occupancy remains unknown.")


def _family(use, height, area):
    if use == "residential":
        return "dwelling_lowrise" if height <= 11 and area <= 500 else "residential_multistorey"
    if use == "commercial":
        return "commercial_tall" if height >= 24 else "commercial_lowrise"
    if use == "industrial":
        return "industrial_large" if area >= 200 else "ancillary"
    if use == "garage":
        return "ancillary"
    if use in {"parking", "canopy"}:
        return use
    return "commercial_tall" if height >= 24 else "generic_lowrise"


def _environment(value):
    if value is None:
        return {"status": "unavailable", "construction_prior": "neutral", "regional_architecture": "unavailable"}
    result = copy.deepcopy(value)
    if result.get("koppen") not in KOPPEN or result.get("lookup") not in {"native_cell", "nearest_land_cell_within_2km", "unresolved"}:
        raise ValueError("Unsupported prepared climate evidence")
    if not re.fullmatch(r"[0-9a-f]{64}", str(result.get("source_sha256", ""))):
        raise ValueError("Climate evidence needs its source crop hash")
    code = result["koppen"]
    prior = "cold_shedding" if code.startswith("D") or code in {"ET", "EF"} else "wet_shedding" if code in {"Af", "Am", "Cfa", "Cfb", "Cfc"} else "neutral"
    result.update({"status": "prepared_climate", "construction_prior": prior, "regional_architecture": "unavailable",
                   "scope": "Broad climate conditions only. Roof preference remains an uncalibrated construction prior, not local architectural evidence."})
    return result


def profile(building, environment=None, palette=None):
    """Return a stable profile; do not change the input or mapped envelope.

    ``environment`` must come from prepared climate evidence, normally through
    ``scene_profiles``. No latitude, country, city or scene-name style branches.
    """
    identity = building.get("id")
    if not isinstance(identity, str) or not identity or len(identity) > 512:
        raise ValueError("Stable building ID is required")
    height = building.get("height_m")
    if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height) or not .5 <= height <= 1000:
        raise ValueError("Invalid authoritative building height")
    metrics = footprint_metrics(building["footprint"])
    area = building.get("footprint_area_m2", metrics["outer_area_m2"])
    if isinstance(area, bool) or not isinstance(area, (int, float)) or not math.isfinite(area) or not .5 <= area <= metrics["outer_area_m2"] + 1e-5:
        raise ValueError("Invalid net footprint area")
    metrics["net_area_m2"] = area
    tags = building.get("tags", {})
    if not isinstance(tags, dict):
        raise ValueError("Invalid mapped building tags")
    env = _environment(environment)
    palette = load_palette() if palette is None else palette
    use = _use(tags, height, area)
    family = _family(use["value"], height, area)
    options = palette["profiles"][family]
    attrs = {"use": use, "family": _attribute(family, "inferred", "mapped_use_and_authoritative_height_footprint",
                                             note="Procedural form family, not an observed architectural style."),
             "height_m": _attribute(height, "derived", building.get("height_source", "prepared_scene_height"),
                                    note="Authoritative input retained; this module never changes height or terrain support.")}
    for field, key, mapping, fallback in (
        ("wall_material", "building:material", WALL_MATERIALS, _pick(identity, "wall_role", options["wall_roles"])),
        ("roof_material", "roof:material", ROOF_MATERIALS, None),
    ):
        raw = str(tags.get(key, "")).strip().lower()
        attrs[field] = _attribute(mapping[raw] if raw in mapping else fallback,
                                 "mapped" if raw in mapping else "unsupported" if raw else "inferred",
                                 "osm:" + key if raw else "archetype_palette", raw or None)
    for field, key, choices in (("wall_color_linear", "building:colour", options["wall_srgb"]),
                                 ("roof_color_linear", "roof:colour", options["roof_srgb"])):
        raw = tags.get(key)
        mapped = colour(raw)
        attrs[field] = _attribute(mapped if mapped is not None else colour(_pick(identity, field, choices)),
                                 "mapped" if mapped is not None else "unsupported" if raw is not None else "inferred",
                                 "osm:" + key if raw is not None else "archetype_palette", raw,
                                 "Linear conversion of mapped sRGB or uncalibrated original palette; not measured albedo.")
    requested = str(tags.get("roof:shape", "")).strip().lower()
    probability = options["pitched_probability"]
    if probability and env["construction_prior"] != "neutral":
        probability = min(.9, probability + .1)
    shape = requested if requested in ROOF_SHAPES else "gabled" if _unit(identity, "roof_shape") < probability else "flat"
    attrs["roof_shape"] = _attribute(shape, "mapped" if requested in ROOF_SHAPES else "unsupported" if requested else "inferred",
                                     "osm:roof:shape" if requested else "archetype_and_broad_climate_prior", requested or None)
    if attrs["roof_material"]["value"] is None:
        attrs["roof_material"]["value"] = "shingle" if shape in {"gabled", "hipped", "half-hipped", "gambrel", "mansard", "saltbox"} else "metal" if family in {"industrial_large", "ancillary", "canopy"} else "membrane"
        if attrs["roof_material"]["status"] == "inferred":
            attrs["roof_material"]["source"] = "inferred_from_roof_form_and_use"
    eaves = building.get("roof_detail", {}).get("eaves_height_m", height)
    if isinstance(eaves, bool) or not isinstance(eaves, (float, int)) or not math.isfinite(eaves) or not .5 <= eaves <= 1500:
        raise ValueError("Invalid prepared eaves height")
    preferred_floor = _between(identity, "storey", options["floor_height_m"])
    raw_levels = tags.get("building:levels")
    levels = _number(raw_levels)
    valid_levels = levels is not None and levels.is_integer() and 1 <= levels <= 100 and eaves / levels >= 2.2
    floors = int(levels) if valid_levels else min(100, max(1, round(eaves / preferred_floor)))
    attrs["floors"] = _attribute(floors, "mapped" if valid_levels else "unsupported" if raw_levels is not None else "inferred",
                                 "osm:building:levels" if valid_levels else "prepared_eaves_and_archetype_storey", raw_levels,
                                 None if valid_levels else "Missing, unsupported or inconsistent levels do not change the authoritative building envelope.")
    attrs["floor_height_m"] = _attribute(eaves / floors, "derived", "prepared_eaves_divided_by_layout_floors")
    for field, key in (("bay_width_m", "bay_width_m"), ("window_width_m", "window_width_m"),
                       ("window_height_m", "window_height_m"), ("window_sill_m", "window_sill_m")):
        attrs[field] = _attribute(_between(identity, field, options[key]), "inferred", "archetype_palette")
    if attrs["wall_material"]["value"] == "glass" and use["value"] not in {"canopy", "garage"}:
        attrs["bay_width_m"] = _attribute(_between(identity, "curtain_bay_width_m", palette["curtain_wall_bay_width_m"]),
                                           "inferred", "archetype_curtain_wall_palette")
    attrs["rhythm"] = _attribute(_pick(identity, "rhythm", options["rhythms"]), "inferred", "archetype_palette")
    attrs["trim"] = _attribute(_pick(identity, "trim", options["trim_roles"]), "inferred", "archetype_palette")
    attrs["entry"] = _attribute(options["entry"], "inferred", "archetype_palette")
    result = {"schema_version": 1, "generator": VERSION, "building_id": identity,
              "palette_id": palette["id"], "palette_sha256": hashlib.sha256(_canonical(palette)).hexdigest(),
              "input_sha256": hashlib.sha256(_canonical({"id": identity, "height_m": height, "height_source": building.get("height_source"),
                                                          "tags": tags, "metrics": metrics, "eaves_m": eaves, "environment": env})).hexdigest(),
              "footprint_metrics": metrics, "environment": env, "attributes": attrs,
              "render_support": {"roof_geometry": "available" if shape in {"flat", "gabled"} else "not_implemented",
                                 "current_roof_fallback": shape if shape in {"flat", "gabled"} else "flat",
                                 "facade_detail": "existing_core_kit", "context_detail": "existing_shared_facade_shader",
                                 "rhythm_trim_entry": "staged_hooks_not_active"},
              "limitations": ["Profile preview only; existing scene geometry/materials are unchanged until explicit integration.",
                              "Mapped tags are preserved evidence, not independently measured building attributes.",
                              "Openings, roof fallback and untagged appearance are procedural inference; no local architectural survey.",
                              "Existing core textures apply a tint; matching a mapped paint colour is not calibrated reflectance.",
                              "Outer ring must already be topologically valid; courtyard callers supply net footprint_area_m2."]}
    validate_profile(result)
    return result


def validate_profile(value):
    if not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("generator") != VERSION:
        raise ValueError("Unsupported building profile")
    if not isinstance(value.get("building_id"), str) or not value["building_id"] or len(value["building_id"]) > 512:
        raise ValueError("Invalid building identity")
    for key in ("palette_sha256", "input_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(value.get(key, ""))):
            raise ValueError("Invalid building profile digest")
    attrs = value.get("attributes")
    if not isinstance(attrs, dict) or set(attrs) != ATTRIBUTE_NAMES:
        raise ValueError("Missing or unknown building attribute")
    for name, item in attrs.items():
        if not isinstance(item, dict) or set(item) - {"value", "status", "source", "raw", "note"} or "value" not in item or item.get("status") not in {"mapped", "derived", "inferred", "unsupported"} or not isinstance(item.get("source"), str) or not item["source"]:
            raise ValueError("Unattributed building attribute: " + name)
    if attrs["family"]["value"] not in FAMILIES or attrs["use"]["value"] not in {"residential", "commercial", "industrial", "garage", "parking", "canopy", "unknown"}:
        raise ValueError("Invalid building form or use")
    if attrs["roof_shape"]["value"] not in ROOF_SHAPES:
        raise ValueError("Invalid roof form")
    if attrs["wall_material"]["value"] not in set(WALL_MATERIALS.values()) or attrs["roof_material"]["value"] not in set(ROOF_MATERIALS.values()):
        raise ValueError("Unsupported render material role")
    for name in ("wall_color_linear", "roof_color_linear"):
        rgb = attrs[name]["value"]
        if not isinstance(rgb, list) or len(rgb) != 3 or any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or not 0 <= x <= 1 for x in rgb):
            raise ValueError("Invalid render colour")
    for name in ("bay_width_m", "floor_height_m", "window_width_m", "window_height_m", "window_sill_m"):
        v = attrs[name]["value"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError("Invalid facade layout dimensions")
    floors = attrs["floors"]["value"]
    if isinstance(floors, bool) or not isinstance(floors, int) or not 1 <= floors <= 100:
        raise ValueError("Invalid floor layout")
    if attrs["rhythm"]["value"] not in {"regular", "paired", "alternating_width", "wide_ground_storey", "sparse_service", "none"} or attrs["trim"]["value"] not in {"light", "dark", "wall_related"}:
        raise ValueError("Invalid facade variation")
    return value


def render_record(value):
    """Compact optional identity for scene rows; verbose evidence stays offline.

    The preparation product must also retain shared source_proof() and the raw
    mapped-source reference. This digest alone is not replay verification.
    """
    a = validate_profile(value)["attributes"]
    return {"version": 1, "family": a["family"]["value"],
            "profile_sha256": hashlib.sha256(_canonical(value)).hexdigest(),
            "mapped": sorted(k for k, v in a.items() if v["status"] == "mapped"),
            "unsupported": sorted(k for k, v in a.items() if v["status"] == "unsupported")}


def source_proof():
    """Current original generator/palette/schema identities, no asset claim."""
    return {"version": 1, "generator": VERSION,
            "files": {p: sha256(ROOT / p) for p in ("tools/building_archetypes.py", "data/assets/buildings/archetype_palette_v1.json",
                                                  "data/schemas/building_archetype_v1.schema.json")},
            "scope": "Original inferred building profiles; mapped evidence retains its own source license. No native-render acceptance."}


def core_parameters(value):
    """Existing facade-generator inputs; apply BEFORE opening/room generation.

    This is not a post-hoc rewrite of openings, floors or room compartments.
    """
    a = validate_profile(value)["attributes"]
    use = a["use"]["value"]
    return copy.deepcopy({"use": "commercial" if use == "unknown" else use, "material": a["wall_material"]["value"],
            "material_source": "building_archetype:" + a["wall_material"]["status"],
            "tint": a["wall_color_linear"]["value"], "tint_source": "building_archetype:" + a["wall_color_linear"]["status"],
            "roof_material": a["roof_material"]["value"], "roof_material_source": "building_archetype:" + a["roof_material"]["status"],
            "roof_color_linear": a["roof_color_linear"]["value"], "roof_color_source": "building_archetype:" + a["roof_color_linear"]["status"],
            "floors": a["floors"]["value"], "floor_height_m": a["floor_height_m"]["value"],
            "bay_width_m": a["bay_width_m"]["value"], "window_width_m": a["window_width_m"]["value"],
            "window_height_m": a["window_height_m"]["value"], "window_sill_m": a["window_sill_m"]["value"],
            "rhythm": a["rhythm"]["value"], "entry_style": a["entry"]["value"], "trim_role": a["trim"]["value"]})


def context_parameters(value):
    """Same profile identity/appearance, reduced to existing distant facade API."""
    a = validate_profile(value)["attributes"]
    return copy.deepcopy({"wall_colour": a["wall_color_linear"]["value"], "roof_colour": a["roof_color_linear"]["value"],
            "floor_height_m": a["floor_height_m"]["value"], "bay_width_m": a["bay_width_m"]["value"]})


class PreparedEnvironment:
    """One shared climate sampler per prepared core/context generation pass.

    The local ENU inversion matches prepare_scene.local_point's WGS84 radii.
    This consumes existing data only; it performs no network request.
    """
    def __init__(self, scene):
        self.reference = copy.deepcopy(scene.get("ecology"))
        self.sampler = None
        if self.reference:
            from ecology import ClimateSampler, CODES
            self.sampler = ClimateSampler(self.reference)  # verifies path, SHA, classes and cell scale
            self.codes = CODES
            self.lat, self.lon = scene["origin"]["latitude"], scene["origin"]["longitude"]
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (self.lat, self.lon)) or not -90 < self.lat < 90 or not -180 <= self.lon <= 180:
                raise ValueError("Invalid climate lookup origin")
            phi = math.radians(self.lat); e2 = 6.69437999014e-3; a = 6378137.
            self.n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
            self.m = a * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5

    def at_xy(self, x, y):
        if self.sampler is None:
            return None
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)):
            raise ValueError("Invalid climate lookup point")
        code, lookup = self.sampler.at(self.lon + math.degrees(x / (self.n * math.cos(math.radians(self.lat)))), self.lat + math.degrees(y / self.m))
        ref = self.reference
        return {"koppen": self.codes[code], "lookup": lookup, "source_file": ref["file"],
                "source_sha256": ref["sha256"], "climate_period": ref.get("climate_period"),
                "classification_resolution": ref.get("classification_resolution")}

    def at_building(self, building):
        points = building["footprint"]
        footprint_metrics(points)
        if points[0][:2] == points[-1][:2]:
            points = points[:-1]
        # A reproducible lookup point, not an observed architectural centroid.
        return self.at_xy(math.fsum(v[0] for v in points) / len(points), math.fsum(v[1] for v in points) / len(points))


def scene_profiles(scene):
    """Preview profiles using existing hash-verified climate data when present."""
    environment = PreparedEnvironment(scene)
    palette = load_palette()
    result = []
    for b in scene["buildings"]:
        result.append(profile(b, environment.at_building(b), palette))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--output", required=True, type=Path, help="New preview sidecar; never the source scene")
    args = p.parse_args()
    if args.scene.resolve() == args.output.resolve() or args.output.exists():
        raise ValueError("Refuse to overwrite a scene or an existing preview")
    scene = json.loads(args.scene.read_text(encoding="utf-8-sig"))
    profiles = scene_profiles(scene)
    result = {"schema_version": 1, "mode": "preview_only", "source_scene": str(args.scene.resolve()),
              "source_scene_sha256": sha256(args.scene), "palette_file_sha256": sha256(PALETTE),
              "generator_sha256": sha256(__file__), "buildings": profiles}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({"output": str(args.output), "profiles": len(profiles), "mode": "preview_only"}))


if __name__ == "__main__":
    main()
