"""Acquisition priority must improve source choice without losing resolution."""
import datetime
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_rasters import select_dem_sources,acquisition_time,catalog_date


class DemPriorityTests(unittest.TestCase):
    def item(self,identifier,spacing=1,acquired=None,published=None,end=None):
        return {'OBJECTID':identifier,'LowPS':spacing,'AcquisitionDate':acquired,'pubdate':published,'EndDate':end}

    def test_finest_before_newest_and_input_order_independent(self):
        older=self.item(10,1,1468108800000,20200330)
        newer=self.item(20,1,1615593600000,20220210)
        coarse=self.item(30,10,1750000000000,20260101)
        for items in ([older,newer,coarse],[coarse,newer,older]):
            spacing,selected=select_dem_sources(items)
            self.assertEqual(spacing,1)
            self.assertEqual([x['OBJECTID'] for x in selected],[20,10])

    def test_unknown_acquisition_never_wins_from_publication_alone(self):
        known=self.item(1,acquired=1468108800000,published=20170101)
        unknown=self.item(2,published=20261012)
        self.assertEqual(select_dem_sources([unknown,known])[1],[known,unknown])

    def test_end_date_fallback_and_deterministic_ties(self):
        fallback=self.item(4,acquired=float('nan'),published=20220210,end='20210313')
        older=self.item(3,acquired=1468108800000)
        same=self.item(5,acquired=float('inf'),published=20220210,end=20210313)
        self.assertEqual(select_dem_sources([fallback,older,same])[1],[same,fallback,older])
        self.assertEqual(acquisition_time(fallback),datetime.datetime(2021,3,13,tzinfo=datetime.timezone.utc).timestamp())

    def test_invalid_resolution_ids_and_dates(self):
        for value in (None,0,-1,float('nan'),float('inf'),'1',True):
            with self.assertRaises(ValueError):select_dem_sources([self.item(1,value)])
        for items in ([self.item(1),self.item(1)],[self.item(None)],[self.item(True)]):
            with self.assertRaises(ValueError):select_dem_sources(items)
        for value in (None,0,'20210230','unknown'):
            self.assertIsNone(catalog_date(value))
        self.assertIsNone(acquisition_time(self.item(1,acquired=float('inf'))))


if __name__=='__main__':unittest.main()
