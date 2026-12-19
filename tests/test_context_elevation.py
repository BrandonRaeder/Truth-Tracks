import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from context_elevation import us_source


class CatalogCache:
    def __init__(self, root, items, truncated=False, limit=10):
        self.root = root
        (root / 'service.json').write_text(json.dumps({'maxMosaicImageCount': limit}))
        (root / 'catalog.json').write_text(json.dumps({'exceededTransferLimit': truncated,
                                                     'features': [{'attributes': x} for x in items]}))

    def fetch(self, url):
        kind = 'catalog' if '/query?' in url else 'service'
        return self.root / (kind + '.json'), {'sha256': kind + '-hash'}


class ElevationCollarTests(unittest.TestCase):
    def item(self, identity, spacing=1, datum='North American Vertical Datum of 1988 (NAVD 88)'):
        return {'OBJECTID': identity, 'LowPS': spacing, 'VerticalDatum': datum, 'EndDate': '20200501'}

    def test_finest_sources_and_source_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            cache = CatalogCache(Path(d), [self.item(1, 10), self.item(2), self.item(3)])
            spacing, items, evidence = us_source([-106, 39, -105, 40], cache)
            self.assertEqual(spacing, 1)
            self.assertEqual([i['OBJECTID'] for i in items], [3, 2])
            self.assertEqual(evidence['catalog_sha256'], 'catalog-hash')
            self.assertEqual(evidence['max_mosaic_image_count'], 10)

    def test_incomplete_catalog_or_over_budget_fails(self):
        with tempfile.TemporaryDirectory() as d:
            for truncated, limit in ((True, 10), (False, 1)):
                with self.assertRaises(ValueError):
                    us_source([-106, 39, -105, 40], CatalogCache(Path(d), [self.item(2), self.item(3)], truncated, limit))

    def test_mixed_or_missing_datums_fail(self):
        with tempfile.TemporaryDirectory() as d:
            for datum in (None, 'EGM2008'):
                with self.assertRaises(ValueError):
                    us_source([-106, 39, -105, 40], CatalogCache(Path(d), [self.item(2), self.item(3, datum=datum)]))


if __name__ == '__main__':
    unittest.main()
