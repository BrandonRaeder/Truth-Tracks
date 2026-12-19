import copy
import math
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_bathymetry import grid,terrain_layer
from grade_roads import render_terrain

class BathymetryTests(unittest.TestCase):
    def scene(self):
        return {'origin':{'latitude':47.5,'longitude':-122.4},
                'terrain':{'width':61,'height':61,'west_m':-30,'east_m':30,'south_m':-30,'north_m':30,
                           'heights_m':[0.]*61**2,'origin_source_elevation_m':0,'vertical_datum':'NAVD88'},
                'coast':{'status':'resolved','water_polygons':[[[0,-30,0],[30,-30,0],[30,30,0],[0,30,0],[0,-30,0]]]},
                'roads':[],'buildings':[]}

    def test_land_nodata_and_source_preservation(self):
        scene=self.scene();original=copy.deepcopy(scene);depth=np.full((61,61),-12.);depth[28:33,43:48]=np.nan
        layer=terrain_layer(scene,depth);self.assertEqual(scene,original)
        rendered=render_terrain(dict(scene,terrain_bathymetry=layer));z=np.array(rendered['heights_m']).reshape(61,61)
        self.assertTrue(np.all(z[:,:33]==0));self.assertTrue(np.all(z[28:33,43:48]==0))
        self.assertEqual(z[20,50],-12);self.assertEqual(layer['missing_source_vertices'],25)

    def test_protected_roads_and_buildings(self):
        scene=self.scene();scene['roads']=[{'width_m':4,'points':[[18,-30,0],[18,30,0]]}]
        scene['buildings']=[{'footprint':[[5,-5,0],[8,-5,0],[8,5,0],[5,5,0]]}]
        layer=terrain_layer(scene,np.full((61,61),-12.))
        for index,z in layer['vertex_overrides']:
            y=30-index//61;x=index%61-30
            self.assertGreater(abs(x-18),10)
            self.assertGreaterEqual(math.hypot(max(5-x,0,x-8),max(abs(y)-5,0)),4.99)

    def test_grid_centres_and_layer_priority(self):
        scene=self.scene();transform,_=grid(scene)
        lon,lat=transform*(30.5,30.5);self.assertAlmostEqual(lon,-122.4);self.assertAlmostEqual(lat,47.5)
        scene.update(terrain_bathymetry={'vertex_overrides':[[0,-2],[1,-3]]},terrain_grading={'vertex_overrides':[[1,4]]})
        self.assertEqual(render_terrain(scene)['heights_m'][:2],[-2,4])
        scene['terrain_bathymetry']['vertex_overrides']=[[2,1],[1,2]]
        with self.assertRaises(ValueError):render_terrain(scene)

    def test_unknown_vertical_datum_rejected(self):
        scene=self.scene();scene['terrain']['vertical_datum']='ellipsoidal'
        with self.assertRaises(ValueError):terrain_layer(scene,np.full((61,61),-12.))

    def test_open_water_tile_edges_do_not_become_artificial_coasts(self):
        scene=self.scene();layer=terrain_layer(scene,np.full((61,61),-12.))
        rendered=render_terrain(dict(scene,terrain_bathymetry=layer))
        z=np.asarray(rendered['heights_m']).reshape(61,61)
        self.assertTrue(np.all(z[:,38:]==-12.))
        self.assertTrue(np.all(z[:,:33]==0.))
        self.assertTrue(np.all((z[:,33:38]<0)&(z[:,33:38]>-12)))

    def test_all_water_tile_has_no_invented_transition(self):
        scene=self.scene();scene['coast']['water_polygons']=[[[x,y,0] for x,y in [(-30,-30),(30,-30),(30,30),(-30,30)]]]
        layer=terrain_layer(scene,np.full((61,61),-12.))
        self.assertEqual(len(layer['vertex_overrides']),61**2)
        self.assertTrue(all(value==-12 for _,value in layer['vertex_overrides']))

    def test_rounded_coast_rectangle_still_covers_grid_boundary(self):
        scene=self.scene();scene['terrain'].update(east_m=30.00004,north_m=30.00004,south_m=-30.00004)
        layer=terrain_layer(scene,np.full((61,61),-12.))
        z=np.asarray(render_terrain(dict(scene,terrain_bathymetry=layer))['heights_m']).reshape(61,61)
        self.assertTrue(np.all(z[:,38:]==-12.))
