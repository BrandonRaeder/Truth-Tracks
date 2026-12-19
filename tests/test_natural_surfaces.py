import copy
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from natural_surfaces import classify_natural


class NaturalSurfaceTests(unittest.TestCase):
    def scene(self,slope=0,altitude=0):
        x=np.arange(11)*np.tan(np.radians(slope))+altitude
        return {'terrain':{'width':11,'height':11,'west_m':0,'east_m':10,'south_m':0,'north_m':10,'heights_m':np.tile(x,(11,1)).ravel().tolist()},
                'landcover_raster':{'west_m':0,'east_m':10,'south_m':0,'north_m':10},'landcover':[]}

    def test_altitude_does_not_create_snow_or_rock(self):
        for cover in (10,20,30,50,60,80,100):
            image,_=classify_natural(self.scene(altitude=7000),np.full((10,10),cover),(10,10),np.zeros((10,10),bool))
            self.assertFalse(image[:,:,:2].any())

    def test_steep_bare_only_and_explicit_rock(self):
        for cover in (10,30,50,60):
            image,_=classify_natural(self.scene(50),np.full((10,10),cover),(10,10),np.zeros((10,10),bool))
            self.assertEqual(bool(image[:,:,0].any()),cover==60)
            self.assertFalse(image[:,:,1].any())
        scene=self.scene();scene['landcover']=[{'tags':{'natural':'bare_rock'},'footprint':[[1,1,0],[9,1,0],[9,9,0],[1,9,0]]}]
        image,_=classify_natural(scene,np.full((10,10),50),(10,10),np.zeros((10,10),bool))
        self.assertEqual(image[5,5,0],255)

    def test_snow_mask_exclusions_and_geometry_preserved(self):
        scene=self.scene(30);before=copy.deepcopy(scene);blocked=np.zeros((10,10),bool);blocked[:,4:6]=True
        image,_=classify_natural(scene,np.full((10,10),70),(10,10),blocked)
        self.assertTrue(image[:,:,1].any());self.assertFalse(image[blocked].any())
        self.assertFalse(image[:,:,0].any());self.assertEqual(scene,before)
        self.assertTrue((image[:,:,:2].astype(int).sum(axis=2)<=255).all())

    def test_missing_landcover_extent_cannot_create_surface(self):
        scene=self.scene(50);scene['landcover_raster'].update(west_m=100,east_m=110)
        image,_=classify_natural(scene,np.full((10,10),60),(10,10),np.zeros((10,10),bool))
        self.assertFalse(image.any())

    def test_same_acquisition_snow_overrides_annual_cover(self):
        blocked=np.zeros((10,10),bool);scene=self.scene(50)
        image,_=classify_natural(scene,np.full((10,10),60),(10,10),blocked,np.full((10,10),11))
        self.assertTrue((image[:,:,1]==255).all());self.assertFalse(image[:,:,0].any())
        image,_=classify_natural(scene,np.full((10,10),70),(10,10),blocked,np.full((10,10),5))
        self.assertFalse(image.any())
        image,_=classify_natural(scene,np.full((10,10),70),(10,10),blocked,np.full((10,10),7))
        self.assertTrue((image[:,:,1]==255).all())


if __name__=='__main__':unittest.main()
