import sys
from pathlib import Path
import unittest
import hashlib
import struct
import tempfile
from unittest.mock import patch
import numpy as np
import shapely
from shapely.geometry import Polygon,box
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from context_features import buildings,structure,SurfaceSampler
from rendered_terrain_height import RenderedHeight

def geo(points):return [{'lat':y/110574.2758,'lon':x/111319.4908} for x,y in points]
def way(identity,points,tags):return {'type':'way','id':identity,'tags':tags,'geometry':geo(points)}
class Plane:
    def sample(self,points):return np.full(len(points),5.)

class ContextFeatureTests(unittest.TestCase):
    def test_quantized_line_triangle_cannot_mask_valid_surface(self):
        vertices=np.array([[0,0,0,0],[1,0,2,0],[0,1,4,0],[0,.5,2,0]],dtype='<f4')
        faces=np.array([[0,3,2],[0,1,2]],dtype='<u4')
        payload=struct.pack('<4sIII',b'TTC1',1,4,6)+vertices.tobytes()+faces.tobytes()
        terrain={'width':2,'height':2,'west_m':-100,'east_m':-90,'south_m':-100,'north_m':-90,'heights_m':[0]*4}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'mesh.bin').write_bytes(payload)
            scene={'surroundings':{'core_bounds_m':[-100,-100,-90,-90],
                    'meshes':{'land':{'file':'mesh.bin','sha256':hashlib.sha256(payload).hexdigest()}}}}
            with patch('context_features.ROOT',root),patch('context_features.render_terrain',return_value=terrain):
                sampler=SurfaceSampler(scene)
            self.assertEqual(len(sampler.triangles),1)
            np.testing.assert_allclose(sampler.sample([[0,.5],[.25,.25]]),[2,1.5])

    def test_split_relation_preserves_courtyard_and_deduplicates_outer(self):
        outer=[(0,0),(10,0),(10,10),(0,10),(0,0)];hole=[(3,3),(7,3),(7,7),(3,7),(3,3)]
        relation={'type':'relation','id':12,'tags':{'type':'multipolygon','building':'yes'},'members':[
            {'type':'way','ref':1,'role':'outer','geometry':geo(outer[:3])},
            {'type':'way','ref':2,'role':'outer','geometry':geo(outer[2:])},
            {'type':'way','ref':3,'role':'inner','geometry':geo(hole)}]}
        result,omitted=buildings({'elements':[way(1,outer,{'building':'yes'}),relation]},0,0)
        self.assertEqual(len(result),1);self.assertEqual(len(result[0]['geometry'].interiors),1)
        self.assertAlmostEqual(result[0]['geometry'].area,84,places=3);self.assertFalse(omitted)
        relation['members'].pop(1)
        result,omitted=buildings({'elements':[relation]},0,0)
        self.assertFalse(result);self.assertEqual(len(omitted),1)

    def test_parts_replace_outline_and_keep_height_interval(self):
        ring=[(0,0),(10,0),(10,10),(0,10),(0,0)]
        result,omitted=buildings({'elements':[way(10,ring,{'building':'yes','height':'40'}),way(11,ring,{'building:part':'yes','height':'13','min_height':'10','roof:shape':'flat'})]},0,0)
        self.assertEqual([x['id'] for x in result],['osm_way_11'])
        item=structure(result[0],result[0]['geometry'],Plane())
        self.assertEqual(item['parent_id'],'osm_way_10');self.assertEqual(item['height_m'],13)
        self.assertTrue(all(p[2]==15 and p[3]==18 for ring in item['wall_rings'] for p in ring))
        self.assertTrue(all(p[2]==18 for p in item['roof_vertices']));self.assertTrue(item['underside_vertices'])
        self.assertIn('replaced',omitted[0]['reason'])

    def test_tagged_total_height_is_not_inflated_by_gable(self):
        polygon=box(0,0,12,8)
        record={'id':'roof','geometry':polygon,'tags':{'building':'house','height':'10','roof:shape':'gabled','roof:height':'3'},'part':False}
        item=structure(record,polygon,Plane())
        self.assertEqual(item['height_source'],'osm_height');self.assertEqual(item['roof_shape'],'gabled')
        self.assertAlmostEqual(max(p[2] for p in item['roof_vertices']),15)
        self.assertAlmostEqual(min(p[2] for p in item['roof_vertices']),12)

    def test_roof_hole_has_no_filled_triangles(self):
        polygon=box(0,0,10,10).difference(box(3,3,7,7))
        item=structure({'id':'court','geometry':polygon,'tags':{'building':'yes','height':'8'},'part':False},polygon,Plane())
        vertices=np.array(item['roof_vertices']);faces=np.array(item['roof_triangles']).reshape(-1,3)
        triangles=shapely.polygons(vertices[faces,:2]);self.assertAlmostEqual(float(shapely.area(triangles).sum()),84)
        self.assertTrue(np.all(shapely.covers(polygon,triangles)));self.assertEqual(len(item['wall_rings']),2)

    def test_sampler_uses_rendered_triangle_not_bilinear_dem_or_sea_fill(self):
        sampler=SurfaceSampler.__new__(SurfaceSampler)
        sampler.bounds=[-100,-100,-90,-90];sampler.terrain={'width':2,'height':2,'west_m':-100,'east_m':-90,'south_m':-100,'north_m':-90,'heights_m':np.array([4,4,4,4])}
        sampler.triangles=np.array([[[0,0,0],[1,0,0],[0,1,0]],[[1,0,0],[1,1,10],[0,1,0]]],dtype=float)
        sampler.polygons=shapely.polygons(sampler.triangles[:,:,:2]);sampler.tree=shapely.STRtree(sampler.polygons)
        # __new__ bypasses __init__: mirror its core height model and the water
        # interiors that native BuildTerrain removes from the core triangles.
        sampler.core_height=RenderedHeight(sampler.terrain,native=False);sampler.core_water=box(-94,-94,-92,-92)
        values=sampler.sample([[.25,.25],[.8,.8],[2,2],[-95,-95],[-93,-93]])
        self.assertEqual(values[0],0);self.assertAlmostEqual(values[1],6);self.assertTrue(np.isnan(values[2]));self.assertEqual(values[3],4)
        self.assertTrue(np.isnan(values[4]))
        # The crease x+y=1 must split a wall crossing it, eliminating both
        # floating chord segments and unnecessary uniform wall subdivisions.
        np.testing.assert_allclose(sampler.edge_parameters([.1,.6],[.9,.6]),[0,.375,1])

    def test_unsupported_support_or_height_is_rejected(self):
        polygon=box(0,0,10,10);record={'id':'bad','geometry':polygon,'tags':{'height':'5','min_height':'10'},'part':True}
        with self.assertRaises(ValueError):structure(record,polygon,Plane())
        record['tags']={'height':'5'}
        class Missing:
            def sample(self,points):return np.full(len(points),np.nan)
        with self.assertRaises(ValueError):structure(record,polygon,Missing())

    def test_thin_elevated_part_does_not_get_invented_gable(self):
        polygon=box(0,0,10,10);record={'id':'canopy','geometry':polygon,'tags':{'height':'9','min_height':'8'},'part':True}
        item=structure(record,polygon,Plane());self.assertEqual(item['roof_shape'],'flat')
        self.assertTrue(all(p[3]>p[2] for ring in item['wall_rings'] for p in ring))
        record['tags'].update({'roof:shape':'gabled','roof:height':'3'})
        with self.assertRaises(ValueError):structure(record,polygon,Plane())

if __name__=='__main__':unittest.main()
