import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_surface_mask import classify, inspection_points


class SurfaceMaskTests(unittest.TestCase):
    def scene(self):
        extent=dict(west_m=0,east_m=40,south_m=0,north_m=40)
        return dict(terrain=extent,landcover_raster=extent,landcover=[],roads=[],buildings=[])

    def test_unmeasured_urban_crop_snow_water_stay_unknown(self):
        for code in [0,40,50,70,80,95,100]:
            image,counts=classify(self.scene(),np.full((4,4),code))
            self.assertFalse(image.any())
            self.assertEqual(counts['unknown'],400)

    def test_herbaceous_wetland_support_respects_open_water_and_woody_wetlands(self):
        scene=self.scene()
        scene['landcover']=[{'tags':{'natural':'water'},'footprint':[[0,0],[20,0],[20,40],[0,40]]}]
        image,counts=classify(scene,np.full((4,4),90))
        self.assertFalse(image[:,:10].any());self.assertTrue((image[:,-3:,0]==255).all())
        for code in [10,95]:
            image,_=classify(self.scene(),np.full((4,4),code));self.assertFalse(image[:,:,0].any())
        for kind,expected in [('marsh',True),('reedbed',True),('swamp',False),('mangrove',False),('bog',False)]:
            scene=self.scene();scene['landcover']=[{'tags':{'natural':'wetland','wetland':kind},'footprint':[[0,0],[40,0],[40,40],[0,40]]}]
            image,_=classify(scene,np.zeros((4,4)))
            self.assertEqual(bool(image[:,:,0].any()),expected)

    def test_bare_ground_does_not_imply_sand(self):
        image,counts=classify(self.scene(),np.full((4,4),60))
        self.assertEqual(counts['sand'],0)
        self.assertTrue((image[:,:,1]==255).all())
        self.assertFalse(image[:,:,2].any())

    def test_explicit_beach_overrides_forest_only_inside_polygon(self):
        scene=self.scene()
        scene['landcover']=[dict(tags={'natural':'beach'},footprint=[[0,20],[20,20],[20,40],[0,40]])]
        image,counts=classify(scene,np.full((4,4),10))
        self.assertEqual(counts,dict(unknown=0,grass=0,soil=300,sand=100,gravel=0))
        self.assertEqual(image[0,0,2],255)
        self.assertEqual(image[-1,-1,1],255)
        self.assertTrue((abs(image[:,:,:3].astype(int).sum(axis=2)-image[:,:,3])<=1).all())

    def test_outside_landcover_extent_remains_unassigned(self):
        scene=self.scene();scene['landcover_raster']={**scene['terrain'],'east_m':20}
        image,counts=classify(scene,np.full((4,4),30))
        self.assertEqual(counts['unknown'],200)
        self.assertFalse(image[:,-3:,:].any())

    def test_closeup_points_avoid_buildings_and_roads(self):
        scene=self.scene();scene['buildings']=[dict(footprint=[[0,0],[15,0],[15,15],[0,15]])]
        scene['roads']=[dict(points=[[0,20],[40,20]],width_m=6)]
        image,_=classify(scene,np.full((4,4),30));points=inspection_points(scene,image)
        x,y,_=points['grass']
        self.assertGreater(abs(y-20),6)
        self.assertTrue(x>20 or y>20)
        self.assertNotIn('sand',points)

    def test_preparation_is_bounded(self):
        with self.assertRaises(ValueError):classify(self.scene(),np.ones((2,2)),spacing_m=.001)
        with self.assertRaises(ValueError):classify(self.scene(),np.ones((2,2)),spacing_m=0)

    def test_inspection_stays_clear_of_mapped_water(self):
        scene=self.scene();scene['coast']={'water_polygons':[[[0,0],[40,0],[40,25],[0,25]]]}
        image,_=classify(scene,np.full((4,4),30))
        self.assertGreater(inspection_points(scene,image)['grass'][1],30)

    def test_inland_lake_suppresses_stale_land_and_snow_classification(self):
        from natural_surfaces import classify_natural
        from prepare_surface_mask import ground_exclusions
        from rasterio.features import rasterize
        from rasterio.transform import from_bounds
        scene=self.scene();scene['landcover']=[{'tags':{'natural':'water','water':'lake'},'footprint':[[0,0],[20,0],[20,40],[0,40]]}]
        image,_=classify(scene,np.full((4,4),30))
        self.assertFalse(image[:,:10,:].any());self.assertTrue(image[:,-3:,0].any())
        blocked=rasterize([(p,1) for p in ground_exclusions(scene)],out_shape=(20,20),transform=from_bounds(0,0,40,40,20,20))>0
        scene['terrain'].update(width=3,height=3,heights_m=[0]*9)
        snow,_=classify_natural(scene,np.full((4,4),70),(20,20),blocked)
        self.assertFalse(snow[:,:10,:].any());self.assertTrue(snow[:,-3:,1].any())


if __name__=='__main__':unittest.main()
