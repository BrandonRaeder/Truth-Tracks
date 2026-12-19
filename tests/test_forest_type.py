import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_forest_type import crop
from ecology import ForestTypeSampler,forest_conifer_fraction
from generate_vegetation import generate


class ForestTypeTests(unittest.TestCase):
    def test_native_crop_preserves_classes_and_missing(self):
        with MemoryFile() as memory:
            with memory.open(driver='GTiff',width=3,height=2,count=1,dtype='uint8',crs='EPSG:4326',transform=from_origin(0,1,.001,.001),nodata=255) as source:
                source.write(np.array([[[1,2,3],[4,5,255]]],dtype=np.uint8))
            grid=crop(memory.name,[.0001,.9981,.0029,.9999])
            self.assertEqual(grid['classes'],[[1,2,3],[4,5,255]])
            self.assertEqual(grid['width'],3)

    def test_sampling_boundaries_missing_and_hash(self):
        with tempfile.TemporaryDirectory() as directory,patch('ecology.ROOT',Path(directory)):
            path=Path(directory)/'data/ecology/test.json';path.parent.mkdir(parents=True)
            payload=json.dumps({'grid':{'bounds_lon_lat':[0,0,2,2],'width':2,'height':2,'classes':[[1,2],[5,255]]}}).encode();path.write_bytes(payload)
            ref={'file':'data/ecology/test.json','sha256':hashlib.sha256(payload).hexdigest()};s=ForestTypeSampler(ref)
            self.assertEqual(s.at(.5,1.5),1);self.assertEqual(s.at(1,2),2)
            self.assertEqual(s.at(.5,.5),5);self.assertEqual(s.at(2,1),255)
            path.write_bytes(payload+b' ')
            with self.assertRaises(ValueError):ForestTypeSampler(ref)

    def test_functional_type_override_keeps_positions_and_canopy(self):
        scene={'origin':{'latitude':0,'longitude':0},'radius_m':50,'buildings':[],'roads':[],
               'landcover_raster':{'west_m':-50,'east_m':50,'south_m':-50,'north_m':50,'source':{}}}
        classes=Image.new('L',(10,10),10);old=generate(scene,classes)
        scene.update(forest_type={'file':'fixture'},canopy_evidence={'tiles':[]})
        with patch('generate_vegetation.ForestTypeSampler') as forest,patch('generate_vegetation.CanopySampler') as canopy:
            canopy.return_value.at.return_value=19
            for code,kind in [(1,'conifer'),(2,'broadleaf'),(3,'conifer'),(4,'broadleaf')]:
                forest.return_value.at.return_value=code;new=generate(scene,classes)
                self.assertEqual([(t['id'],t['position']) for t in old['instances']],[(t['id'],t['position']) for t in new['instances']])
                self.assertTrue(all(t['kind']==kind and t['height_m']==19 for t in new['instances']))
                self.assertEqual(new,generate(scene,classes))
        for code in [0,5,255]:self.assertEqual(forest_conifer_fraction(code,.37),.37)
        with self.assertRaises(ValueError):forest_conifer_fraction(6,.5)


if __name__=='__main__':unittest.main()
