import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from building_archetypes import (PreparedEnvironment, colour, context_parameters, core_parameters,
                                 footprint_metrics, load_palette, profile, render_record, scene_profiles, validate_profile)


def building(identity="test_42", tags=None, height=6.2, width=12, depth=9):
    return {"id": identity, "tags": tags or {"building": "house"}, "height_m": height, "height_source": "inferred",
            "footprint": [[0, 0, 0], [width, 0, 0], [width, depth, 0], [0, depth, 0]]}


class BuildingArchetypeTests(unittest.TestCase):
    def test_mapped_attributes_win_over_family_climate_and_seed(self):
        tags = {"building": "house", "building:use": "office", "building:material": "glass",
                "building:colour": "#3a7", "roof:shape": "hipped", "roof:material": "slate",
                "roof:colour": "red", "building:levels": "4"}
        env = {"koppen": "Dfc", "lookup": "native_cell", "source_sha256": "a" * 64}
        for identity in ("a", "b"):
            b = building(identity, tags, 16); before = copy.deepcopy(b); p = profile(b, env); a = p["attributes"]
            self.assertEqual(b, before)
            for name, expected in (("use", "commercial"), ("wall_material", "glass"), ("roof_shape", "hipped"),
                                   ("roof_material", "slate"), ("floors", 4), ("wall_color_linear", colour("#3a7"))):
                self.assertEqual(a[name]["value"], expected); self.assertEqual(a[name]["status"], "mapped")
            self.assertEqual(p["render_support"]["roof_geometry"], "not_implemented")
            self.assertEqual(p["render_support"]["current_roof_fallback"], "flat")

    def test_shared_core_context_decisions_ignore_location_names_and_local_origin(self):
        b = building(tags={"building": "apartments"}, height=15)
        p = profile(b); moved = copy.deepcopy(b)
        for point in moved["footprint"]:
            point[0] += 100000; point[1] -= 250000
        self.assertEqual(p, profile(moved))
        reversed_ring = copy.deepcopy(b); reversed_ring["footprint"].reverse()
        self.assertEqual(p, profile(reversed_ring))
        rotated = copy.deepcopy(b)
        for point in rotated["footprint"]:
            x, y = point[:2]; point[0] = x * math.cos(.7) - y * math.sin(.7); point[1] = x * math.sin(.7) + y * math.cos(.7)
        self.assertEqual(p, profile(rotated))
        for scene in ({"name": "Denver", "buildings": [b]}, {"name": "Alki", "buildings": [b]}):
            self.assertEqual(scene_profiles(scene), [p])
        core, distant = core_parameters(p), context_parameters(p)
        self.assertEqual(core["tint"], distant["wall_colour"])
        self.assertEqual(core["floor_height_m"], distant["floor_height_m"])
        self.assertEqual(core["bay_width_m"], distant["bay_width_m"])
        core["tint"][0] = 0
        self.assertEqual(p, profile(b))  # adapters never alias mutable evidence

    def test_seeded_variation_preserves_bounds_and_requested_use(self):
        profiles = [profile(building(str(i))) for i in range(64)]
        self.assertGreaterEqual(len({p["attributes"]["wall_material"]["value"] for p in profiles}), 3)
        self.assertGreaterEqual(len({p["attributes"]["rhythm"]["value"] for p in profiles}), 3)
        self.assertEqual({p["attributes"]["family"]["value"] for p in profiles}, {"dwelling_lowrise"})
        self.assertEqual(profiles, [profile(building(str(i))) for i in range(64)])
        for p in profiles:
            a = p["attributes"]; self.assertTrue(2.3 <= a["bay_width_m"]["value"] <= 3.4)
            self.assertEqual(a["height_m"]["value"], 6.2)

    def test_unknown_and_inconsistent_mapped_values_remain_explicit(self):
        b = building(tags={"building": "yes", "building:material": "unobtainium", "building:colour": "not-a-colour",
                           "roof:shape": "unknown_curve", "roof:material": "tiles", "building:levels": "100"})
        a = profile(b)["attributes"]
        self.assertEqual(a["use"]["value"], "unknown")
        for name in ("wall_material", "wall_color_linear", "roof_shape", "roof_material", "floors"):
            self.assertEqual(a[name]["status"], "unsupported"); self.assertIn("raw", a[name])
        self.assertLess(a["floors"]["value"], 100)
        self.assertEqual(a["height_m"]["value"], b["height_m"])
        b["tags"]["building:levels"] = "2 ft"
        # Length units are not a valid storey-count representation.
        self.assertEqual(profile(b)["attributes"]["floors"]["status"], "unsupported")

    def test_prepared_climate_hash_lookup_and_missing_evidence(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory, patch("ecology.ROOT", Path(directory)):
            folder = Path(directory) / "data/ecology"; folder.mkdir(parents=True)
            path = folder / "climate.json"
            data = {"grid": {"width": 2, "height": 2, "bounds_lon_lat": [0, 0, 1 / 60, 1 / 60], "classes": [[26, 26], [26, 26]]}}
            payload = json.dumps(data).encode(); path.write_bytes(payload)
            scene = {"origin": {"latitude": .008, "longitude": .008}, "ecology": {"file": "data/ecology/climate.json", "sha256": hashlib.sha256(payload).hexdigest()}, "buildings": [building()]}
            p = scene_profiles(scene)[0]
            self.assertEqual(p["environment"]["koppen"], "Dfb")
            self.assertEqual(p["environment"]["construction_prior"], "cold_shedding")
            self.assertEqual(p["environment"]["regional_architecture"], "unavailable")
            self.assertEqual(p["environment"]["source_sha256"], scene["ecology"]["sha256"])
            path.write_bytes(payload + b" ")
            with self.assertRaisesRegex(ValueError, "hash mismatch"): PreparedEnvironment(scene)
        self.assertEqual(profile(building())["environment"]["status"], "unavailable")
        with self.assertRaises(ValueError): profile(building(), {"koppen": "Cfb", "lookup": "native_cell"})

    def test_invalid_geometry_palette_and_corrupt_profile_refuse(self):
        for mutate in (lambda b: b.update(height_m=float("nan")), lambda b: b["footprint"].__setitem__(0, [float("inf"), 0]),
                       lambda b: b.update(footprint=[[0, 0], [1, 0], [2, 0]]), lambda b: b.update(footprint_area_m2=1000)):
            b = building(); mutate(b)
            with self.assertRaises(ValueError): profile(b)
        p = profile(building()); p["attributes"]["wall_color_linear"]["value"][0] = 1.5
        with self.assertRaises(ValueError): context_parameters(p)
        palette = load_palette(); palette["profiles"]["dwelling_lowrise"]["bay_width_m"] = [-1, 2]
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
            path = Path(directory) / "bad.json"; path.write_text(json.dumps(palette))
            with self.assertRaises(ValueError): load_palette(path)

    def test_all_family_profiles_match_declared_fields_and_render_contracts(self):
        schema = json.loads((ROOT / "data/schemas/building_archetype_v1.schema.json").read_text())
        cases = [("house", 6, 12, 9), ("apartments", 21, 25, 20), ("retail", 8, 30, 20),
                 ("office", 40, 30, 20), ("warehouse", 8, 60, 40), ("garage", 3, 8, 6),
                 ("parking", 15, 40, 30), ("roof", 4, 10, 10), ("yes", 6, 12, 9)]
        for use, height, width, depth in cases:
            p = profile(building(use, {"building": use}, height, width, depth))
            self.assertEqual(set(p), set(schema["required"]))
            self.assertEqual(set(p["attributes"]), set(schema["properties"]["attributes"]["required"]))
            self.assertIs(validate_profile(p), p)
            self.assertGreater(core_parameters(p)["bay_width_m"], 0)
            self.assertEqual(len(context_parameters(p)["wall_colour"]), 3)

    def test_compact_records_bind_verbose_profiles_without_duplicating_them(self):
        p = profile(building()); record = render_record(p)
        self.assertLess(len(json.dumps(record)), 512)
        self.assertIn("use", record["mapped"])
        changed = copy.deepcopy(p); changed["attributes"]["bay_width_m"]["value"] += .1
        self.assertNotEqual(record["profile_sha256"], render_record(changed)["profile_sha256"])
        for name, value in (("family", "invented_style"), ("floors", True), ("roof_shape", "fake_roof")):
            changed = copy.deepcopy(p); changed["attributes"][name]["value"] = value
            with self.assertRaises(ValueError): core_parameters(changed)


if __name__ == "__main__":
    unittest.main()
