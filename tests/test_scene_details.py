import copy
import sys
from pathlib import Path
import unittest
from PIL import Image
from shapely.geometry import Point, Polygon, LineString
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_building_details import detail
from generate_vegetation import generate


class BuildingTests(unittest.TestCase):
    def test_gable_preserves_measured_total_height_and_projected_area(self):
        building={'id':'house','height_m':9,'height_source':'osm_height','footprint':[[0,0,0],[12,0,0],[12,8,0],[0,8,0]],'tags':{'building':'house','roof:shape':'gabled','roof:height':'2'}}
        roof=detail(building)['roof_detail']
        self.assertAlmostEqual(max(p[2] for p in roof['vertices']),9)
        self.assertAlmostEqual(min(p[2] for p in roof['wall_ring']),7)
        self.assertEqual(len(roof['wall_ring']),6)
        area=0
        for i in range(0,len(roof['triangles']),3):
            triangle=[roof['vertices'][j][:2] for j in roof['triangles'][i:i+3]]
            area+=Polygon(triangle).area
        self.assertAlmostEqual(area,96)

    def test_inferred_roof_does_not_reduce_storey_height(self):
        building={'id':'inferred','height_m':6.2,'height_source':'inferred','footprint':[[0,0,0],[12,0,0],[12,8,0],[0,8,0]],'tags':{'building':'house'}}
        first=detail(copy.deepcopy(building));second=detail(copy.deepcopy(building))
        self.assertEqual(first,second)
        self.assertAlmostEqual(first['roof_detail']['eaves_height_m'],6.2)
        self.assertGreater(max(p[2] for p in first['roof_detail']['vertices']),6.2)


class VegetationTests(unittest.TestCase):
    def test_repeatability_and_spatial_exclusions(self):
        building=[[0,0,0],[15,0,0],[15,15,0],[0,15,0]]
        road=[[30,-60,0],[30,60,0]]
        water=[[-60,35,0],[60,35,0],[60,60,0],[-60,60,0]]
        scene={'origin':{'latitude':47.5,'longitude':-122.4},'radius_m':50,'buildings':[{'footprint':building}],'roads':[{'points':road,'width_m':8}],'coast':{'water_polygons':[water]},'landcover_raster':{'west_m':-60,'east_m':60,'south_m':-60,'north_m':60,'source':{'test':True}}}
        classes=Image.new('L',(12,12),10)
        a=generate(scene,classes);b=generate(scene,classes)
        self.assertEqual(a,b);self.assertGreater(len(a['instances']),30)
        for tree in a['instances']:
            point=Point(tree['position'][:2])
            self.assertFalse(Polygon([p[:2] for p in building]).buffer(1.5).covers(point))
            self.assertFalse(LineString([p[:2] for p in road]).buffer(6).covers(point))
            self.assertFalse(Polygon([p[:2] for p in water]).covers(point))
        self.assertEqual(generate(scene,Image.new('L',(12,12),30))['instances'],[])
