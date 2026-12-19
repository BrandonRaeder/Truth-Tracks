import copy
import sys
from pathlib import Path
import unittest
import numpy as np
import shapely
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_coastal_surface import prepare,domains
from prepare_surface_mask import classify

class CoastalSurfaceTests(unittest.TestCase):
    def scene(self):
        bounds=dict(west_m=-20,east_m=20,north_m=20,south_m=-20)
        return {'name':'generic','terrain':dict(bounds,width=41,height=41,heights_m=[0]*1681),
            'coast':{'status':'resolved','water_surface_local_m':0,'water_polygons':[[[0,-20,0],[20,-20,0],[20,20,0],[0,20,0]]]},
            'landcover_raster':bounds,'terrain_bathymetry':{'vertex_overrides':[[100,0]]},
            'landcover':[{'id':'beach','tags':{'natural':'beach','surface':'gravel'},'footprint':[[-4,-12],[12,-12],[12,12],[-4,12]]}],
            'roads':[],'buildings':[]}
    def test_domain_uses_connected_mapped_beach_and_preserves_terrain(self):
        scene=self.scene();before=copy.deepcopy(scene);result=prepare(scene)
        self.assertEqual(result['terrain'],before['terrain']);self.assertEqual(result['coast'],before['coast'])
        self.assertAlmostEqual(result['coastal_surface']['water_extension_area_m2'],96)
        self.assertGreater(len(result['water_surfaces']['triangles']),0)
        excluded=set()
        for start,count in result['water_surfaces']['terrain_quad_exclusions']['runs']:excluded.update(range(start,start+count))
        # At y=0, terrain through x=12 (the beach) must stay; far water can be excluded.
        for x in range(0,32):self.assertNotIn(20*40+x,excluded)
        self.assertIn(20*40+38,excluded)
    def test_no_flood_extension_into_buildings_roads_or_disconnected_cover(self):
        scene=self.scene();scene['buildings']=[{'footprint':[[-4,-2],[-1,-2],[-1,2],[-4,2]]}]
        scene['roads']=[{'points':[[-2,-20],[-2,20]],'width_m':2}]
        scene['landcover'].append({'id':'inland','tags':{'natural':'beach','surface':'sand'},'footprint':[[-18,-4],[-12,-4],[-12,4],[-18,4]]})
        original,water,retained,bounds,features=domains(scene)
        self.assertEqual([f['id'] for f in features],['beach'])
        self.assertFalse(water.contains(shapely.Point(-2,0)));self.assertFalse(water.contains(shapely.Point(-15,0)))
        self.assertTrue(original.within(water))
    def test_no_bathymetry_does_not_invent_intertidal_support(self):
        scene=self.scene();scene.pop('terrain_bathymetry');result=prepare(scene)
        self.assertNotIn('coastal_surface',result);self.assertEqual(result['coastal_surface_status']['status'],'requires_bathymetry')
    def test_gravel_is_not_sand_and_mapped_underwater_cover_survives(self):
        scene=prepare(self.scene());image,counts=classify(scene,np.full((4,4),80),spacing_m=1)
        self.assertEqual(counts['sand'],0);self.assertGreater(counts['gravel'],350)
        self.assertEqual(image[20,25,3],255);self.assertEqual(image[20,25,:3].sum(),0)
        self.assertEqual(image[20,38].sum(),0)
    def test_unsupported_rock_beach_does_not_become_sand_or_soil(self):
        scene=self.scene();scene['coast']={};scene['landcover'][0]['tags']['surface']='rock'
        image,counts=classify(scene,np.full((4,4),10),spacing_m=1)
        self.assertEqual(counts['sand'],0);self.assertEqual(counts['gravel'],0);self.assertEqual(image[20,20].sum(),0)

    def test_submillimetre_boundary_slivers_serialize_as_valid_rings(self):
        scene=self.scene();scene['terrain'].update(west_m=-20.00004,east_m=20.00004,north_m=20.00004,south_m=-20.00004)
        coastal=prepare(scene)['coastal_surface']
        for ring in coastal['land_polygons']:
            points=np.asarray(ring);self.assertTrue(shapely.Polygon(points[:,:2]).is_valid)
            self.assertTrue(np.all(np.linalg.norm(points-np.roll(points,1,axis=0),axis=1)>0))
        for region in coastal['water_regions']+coastal['retained_terrain_regions']:
            self.assertTrue(shapely.Polygon([p[:2] for p in region['exterior']],[[p[:2] for p in h] for h in region['holes']]).is_valid)

if __name__=='__main__':unittest.main()
