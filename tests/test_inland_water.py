import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import shapely
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_inland_water import prepare,mapped_regions
from prepare_scene import local_point

def way(identity,x0,x1,y0=-.00025,y1=.00025,**tags):
    return {'type':'way','id':identity,'tags':{'natural':'water','water':'lake',**tags},
            'geometry':[{'lon':x,'lat':y} for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)]]}

def scene():
    return {'origin':{'latitude':0,'longitude':0,'altitude_m':1000},'terrain':{'width':201,'height':201,'west_m':-100,'east_m':100,'north_m':100,'south_m':-100,'heights_m':[7.]*(201*201)}}

class InlandWaterTests(unittest.TestCase):
    def test_flat_mapped_lake_preserves_source_and_has_shore_fade(self):
        s=scene();before=copy.deepcopy(s['terrain']);result=prepare(s,{'elements':[way(1,-.0003,.0003)]})
        self.assertEqual(s['terrain'],before);self.assertEqual(len(result['bodies']),1)
        b=result['bodies'][0];self.assertEqual(b['estimated_level_local_m'],7);self.assertGreater(max(b['shore_fade']),.99);self.assertEqual(min(b['shore_fade']),0)
        self.assertTrue(all(p[2]==b['estimated_level_local_m']+b['render_surface_offset_m'] for p in b['vertices']));self.assertGreater(sum(n for _,n in result['terrain_node_holes']['runs']),100)

    def test_separate_lakes_keep_separate_levels(self):
        s=scene();z=np.full((201,201),7.);z[:,100:]=24.;s['terrain']['heights_m']=z.ravel().tolist()
        result=prepare(s,{'elements':[way(1,-.0007,-.0002),way(2,.0002,.0007)]})
        self.assertEqual([b['estimated_level_local_m'] for b in result['bodies']],[7,24])

    def test_elevation_alone_does_not_create_water(self):
        self.assertEqual(prepare(scene(),{'elements':[]})['bodies'],[])

    def test_northern_lake_holes_use_north_first_dem_rows(self):
        s=scene();result=prepare(s,{'elements':[way(1,-.0003,.0003,.0003,.0007)]})
        holes=np.zeros(201*201,bool)
        for start,count in result['terrain_node_holes']['runs']:holes[start:start+count]=True
        holes=holes.reshape(201,201)
        self.assertTrue(holes[45,100]);self.assertFalse(holes[155,100])
        self.assertEqual(np.count_nonzero(holes[100:]),0)

    def test_lower_bed_values_are_not_hidden_as_surface_fill(self):
        s=scene();s['terrain']['heights_m'][100*201+100]=3
        result=prepare(s,{'elements':[way(1,-.0003,.0003)]})
        self.assertFalse(any(start<=100*201+100<start+count for start,count in result['terrain_node_holes']['runs']))

    def test_nonflat_dem_and_rivers_are_omitted(self):
        s=scene();s['terrain']['heights_m']=np.tile(np.linspace(0,20,201),201).tolist()
        result=prepare(s,{'elements':[way(1,-.0003,.0003),way(2,-.0003,.0003,water='river')]})
        self.assertEqual(result['bodies'],[]);self.assertIn('flat lake',result['skipped'][0]['reason'])

    def test_multipolygon_island_is_not_meshed_or_hidden(self):
        outer=way(1,-.0005,.0005,-.0005,.0005);inner=way(2,-.0001,.0001,-.0001,.0001)
        relation={'type':'relation','id':3,'tags':{'type':'multipolygon','natural':'water','water':'lake'},'members':[{'type':'way','ref':1,'role':'outer'},{'type':'way','ref':2,'role':'inner'}]}
        s=scene();result=prepare(s,{'elements':[outer,inner,relation]});self.assertEqual(len(result['bodies']),1)
        b=result['bodies'][0];v=np.asarray(b['vertices']);faces=np.asarray(b['triangles']).reshape(-1,3)
        self.assertFalse(any(p.contains(shapely.Point(0,0)) for p in shapely.polygons(v[faces,:2])))
        self.assertFalse(any(start<=100*201+100<start+count for start,count in result['terrain_node_holes']['runs']))
        from prepare_surface_mask import ground_exclusions
        s['landcover']=[{'id':'1','tags':outer['tags'],'footprint':[local_point(p['lat'],p['lon'],0,0) for p in outer['geometry']]}]
        self.assertFalse(any(p.covers(shapely.Point(0,0)) for p in ground_exclusions(s)))

    def test_incomplete_island_relation_never_falls_back_to_outer_way(self):
        outer=way(1,-.0005,.0005)
        relation={'type':'relation','id':3,'tags':{'natural':'water','water':'lake'},'members':[{'type':'way','ref':1,'role':'outer'},{'type':'way','ref':999,'role':'inner'}]}
        regions,skipped=mapped_regions({'elements':[outer,relation]},scene()['origin'])
        self.assertEqual(regions,[]);self.assertEqual(len(skipped),1)

    def test_high_dem_island_is_retained(self):
        s=scene();s['terrain']['heights_m'][100*201+100]=10
        result=prepare(s,{'elements':[way(1,-.0003,.0003)]})
        self.assertFalse(any(start<=100*201+100<start+count for start,count in result['terrain_node_holes']['runs']))

    def test_relation_without_islands_is_supported(self):
        outer=way(1,-.0003,.0003)
        relation={'type':'relation','id':3,'tags':{'natural':'water','water':'lake'},'members':[{'type':'way','ref':1,'role':'outer'}]}
        regions,skipped=mapped_regions({'elements':[outer,relation]},scene()['origin']);self.assertEqual(len(regions),1);self.assertEqual(skipped,[])

    def test_duplicate_regions_are_not_layered(self):
        result=prepare(scene(),{'elements':[way(1,-.0003,.0003),way(2,-.0003,.0003)]})
        self.assertEqual(len(result['bodies']),1);self.assertEqual(len(result['skipped']),1)

if __name__=='__main__':unittest.main()
