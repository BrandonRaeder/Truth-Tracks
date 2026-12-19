import datetime as dt
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import prepare_tides as tides

class Blob:
    def __init__(self,obj):self.obj=obj
    def read_bytes(self):return json.dumps(self.obj).encode()

class TideProviderTests(unittest.TestCase):
    def setUp(self):
        self.utc=tides.parse_utc('2026-06-21T19:00:00Z');self.urls=[]
        self.stations=[{'id':'9447130','type':'R','lat':47.60,'lng':-122.34,'name':'Reference'}]
        self.datum={'units':'meters','OrthometricDatum':'NAVD88','datums':[{'name':'NAVD88','value':3.134}]}
        self.rows=[{'t':(self.utc+dt.timedelta(minutes=6*i)).strftime('%Y-%m-%d %H:%M'),'v':str(-.6+i*.1)} for i in range(11)]
    def run_fetch(self,lat=47.58,lon=-122.41):
        def fetch(url):
            self.urls.append(url)
            obj={'stations':self.stations} if 'stations.json?' in url else self.datum if 'datums.json?' in url else {'predictions':self.rows}
            return Blob(obj),{'sha256':'a'*64,'fetched_unix_s':1}
        with patch.object(tides,'DownloadCache') as Cache:
            Cache.return_value.fetch.side_effect=fetch
            result=tides.fetch(lat,lon,self.utc)
            self.assertEqual(Cache.call_args.args[1],2*1024**3)
            return result
    def test_navd_prediction_without_double_datum_conversion(self):
        result=self.run_fetch();self.assertEqual(result['status'],'ready')
        self.assertEqual(result['samples'][0],[int(self.utc.timestamp()),-.6])
        self.assertIn('datum=NAVD&',self.urls[-1]);self.assertIn('time_zone=gmt&units=metric&interval=6',self.urls[-1])
        self.assertIn('begin_date=20260620&end_date=20260623',self.urls[-1])
        self.assertLess(result['station']['distance_m'],25000)
    def test_no_datum_or_wrong_units_does_not_use_mllw(self):
        for datum in [{'units':'meters','OrthometricDatum':'MSL','datums':[{'name':'MLLW'}]}, {'units':'feet','OrthometricDatum':'NAVD88','datums':[{'name':'NAVD88'}]}]:
            self.datum=datum;self.urls=[];result=self.run_fetch()
            self.assertEqual(result['status'],'unavailable');self.assertEqual(len(self.urls),2)
    def test_distant_or_subordinate_stations_are_not_used(self):
        self.assertEqual(self.run_fetch(39.7,-104.9)['status'],'unavailable');self.assertEqual(len(self.urls),1)
        self.stations[0]['type']='S';self.urls=[]
        self.assertEqual(self.run_fetch()['status'],'unavailable');self.assertEqual(len(self.urls),1)
    def test_malformed_or_short_prediction_window_fails(self):
        original=list(self.rows)
        for rows in [original[:2],original[:3]+original[4:],original+[original[-1]]]:
            self.rows=rows
            with self.assertRaises(ValueError):self.run_fetch()
        self.rows=original;self.rows[1]['v']='NaN'
        with self.assertRaises(ValueError):self.run_fetch()
    def test_utc_and_input_bounds(self):
        for value in ['2026-06-21T19:00:00','1800-06-21T19:00:00Z']:
            with self.assertRaises(ValueError):tides.parse_utc(value)
        with self.assertRaises(ValueError):tides.fetch(float('nan'),0,self.utc)
        with self.assertRaises(ValueError):tides.fetch(0,0,self.utc,0)

if __name__=='__main__':unittest.main()
