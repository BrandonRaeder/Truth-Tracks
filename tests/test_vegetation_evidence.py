import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_vegetation_evidence import ratio
from prepare_surface_mask import classify,sample_proxy

class VegetationEvidenceTests(unittest.TestCase):
    def scene(self):
        extent={'west_m':0,'east_m':40,'south_m':0,'north_m':40}
        return {'terrain':extent,'landcover_raster':extent,'landcover':[],'roads':[],'buildings':[]}

    def test_ratio_avoids_uint8_overflow_and_zero_division(self):
        red=np.array([200,100,0],dtype=np.uint8);nir=np.array([100,200,0],dtype=np.uint8)
        np.testing.assert_allclose(ratio(red,nir),[-1/3,1/3,0],atol=1e-7)

    def test_pixel_centres_orientation_and_outside_support(self):
        evidence={'extent_m':{'west_m':0,'east_m':2,'south_m':0,'north_m':2},'confidence':np.array([[1.,0.],[0.,1.]])}
        np.testing.assert_allclose(sample_proxy(evidence,np.array([.5,1.5]),np.array([1.5,.5])),evidence['confidence'])
        self.assertEqual(sample_proxy(evidence,np.array([1.]),np.array([1.]))[0,0],.5)
        self.assertFalse(sample_proxy(evidence,np.array([-10.]),np.array([1.])).any())

    def test_proxy_only_supplements_unknown_built_up_ground(self):
        scene=self.scene();evidence={'extent_m':scene['terrain'],'confidence':np.ones((4,4))}
        for code in (40,70,80,95,100):
            image,_=classify(scene,np.full((4,4),code),evidence=evidence)
            self.assertFalse(image.any())
        wetland,counts=classify(scene,np.full((4,4),90),evidence=evidence)
        baseline,_=classify(scene,np.full((4,4),90))
        np.testing.assert_array_equal(wetland,baseline)
        self.assertEqual(counts['inferred_urban_vegetation'],0)
        image,counts=classify(scene,np.full((4,4),50),evidence=evidence)
        self.assertTrue((image[:,:,0]==255).all());self.assertEqual(counts['inferred_urban_vegetation'],400)

    def test_pavement_buildings_water_excluded_after_softening(self):
        scene=self.scene();evidence={'extent_m':scene['terrain'],'confidence':np.ones((4,4))}
        scene['buildings']=[{'footprint':[[0,0],[10,0],[10,10],[0,10]]}]
        scene['coast']={'water_polygons':[[[0,30],[40,30],[40,40],[0,40]]]}
        scene['road_surfaces']={'asphalt':{'vertices':[[0,18,0],[40,18,0],[40,22,0],[0,22,0]],'triangles':[0,1,2,0,2,3]}}
        image,_=classify(scene,np.full((4,4),50),spacing_m=1,evidence=evidence)
        self.assertFalse(image[18:22,:,:].any())
        self.assertFalse(image[31:,0:9,:].any())
        self.assertFalse(image[:10,:,:].any())
        self.assertGreater(image[13,30,0],250)

    def test_explicit_wood_remains_soil_despite_urban_proxy(self):
        scene=self.scene();scene['landcover']=[{'tags':{'natural':'wood'},'footprint':[[0,0],[40,0],[40,40],[0,40]]}]
        image,counts=classify(scene,np.full((4,4),50),evidence={'extent_m':scene['terrain'],'confidence':np.ones((4,4))})
        self.assertEqual(counts['inferred_urban_vegetation'],0);self.assertTrue((image[:,:,1]==255).all())
