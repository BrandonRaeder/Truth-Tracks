"""Downloaded visuals require an explicit, immutable pressure-hull approximation."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import hydrodynamic_hull as hulls
import marine_hull_profiles as profiles


class ProxyBinding(unittest.TestCase):
    def test_visual_deck_envelope_is_distinct_from_pressure_hull(self):
        with tempfile.TemporaryDirectory(dir=profiles.ROOT/'Saved/Diagnostics', prefix='proxy_binding_') as directory:
            root = Path(directory)
            with patch.object(hulls, 'ROOT', root), patch.object(profiles, 'ROOT', root):
                fbx = root/'prepared.fbx'; fbx.write_bytes(b'isolated-test-prepared-visual')
                proxy = profiles.write_proxy('Carrier', fbx, root/'proxy.json',
                    dict(length_m=317, beam_m=40.8, draft_m=11.3,
                         block_coefficient=.7, longitudinal_panels=32, vertical_panels=8),
                    accept_scenario_proxy=True)
                row = dict(length_m=333, beam_m=80.6, draft_m=11.3,
                    parts=dict(Body=dict(file='prepared.fbx', sha256=hulls.digest(fbx))),
                    hydrodynamic_hull=dict(geometry_match='parametric_scenario_proxy', file='proxy.json',
                        sha256=hulls.digest(proxy), allow_scenario_proxy=True, operating_mode='surface_displacement'))
                catalog = root/'data/assets/vehicles/fleet_catalog.json'
                catalog.parent.mkdir(parents=True)
                catalog.write_text(json.dumps(dict(models=dict(Carrier=row))))
                loaded = hulls.load_motion_hull('Carrier', row)
                self.assertEqual(loaded['beam_m'], 40.8)
                self.assertEqual(row['beam_m'], 80.6)
                self.assertEqual(loaded['geometry_match'], 'parametric_scenario_proxy')
                unregistered = copy.deepcopy(row)
                unregistered['hydrodynamic_hull']['allow_scenario_proxy'] = False
                with self.assertRaises(ValueError): hulls.load_motion_hull('Carrier', unregistered)
                fbx.write_bytes(b'a different converted source')
                with self.assertRaises(ValueError): hulls.load_motion_hull('Carrier', row)

    def test_unknown_ship_does_not_get_an_implicit_box_hull(self):
        with self.assertRaises(ValueError):
            hulls.load_motion_hull('Definitely_Unregistered_Ship')


if __name__ == '__main__': unittest.main()
