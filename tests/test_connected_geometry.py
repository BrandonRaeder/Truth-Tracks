import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from shapely.geometry import LineString
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from smooth_sumo_network import round_corners,smooth,expand_collapsed_links
from road_elevation import RoadElevation,prepare
from refine_terrain_surface import refine


class ConnectedGeometryTests(unittest.TestCase):
    def test_collapsed_crossing_transfers_geometry_without_losing_controls(self):
        shapes={'a':np.array([[0.,0.],[10.,0.]]),':cross':np.array([[10.,0.],[10.,0.]]),'b':np.array([[10.,0.],[20.,0.]])}
        links=[('a',':cross'),(':cross','b')]
        repairs=expand_collapsed_links(shapes,links)
        self.assertEqual(len(repairs),1)
        self.assertAlmostEqual(sum(LineString(p).length for p in shapes.values()),20.)
        for a,b in links:np.testing.assert_array_equal(shapes[a][-1],shapes[b][0])
        self.assertAlmostEqual(LineString(shapes[':cross']).length,2.)

    def test_collapsed_crossing_retains_signal_links_in_serialized_network(self):
        source='''<net><edge id="a"><lane id="a_0" length="10" speed="10" shape="0,0 10,0"/></edge><edge id=":j"><lane id=":j_0" length="0.1" speed="10" shape="10,0 10,0"/></edge><edge id="b"><lane id="b_0" length="10" speed="10" shape="10,0 20,0"/></edge><tlLogic id="signal" type="static" programID="0" offset="0"><phase duration="20" state="G"/><phase duration="20" state="r"/></tlLogic><connection from="a" fromLane="0" to="b" toLane="0" via=":j_0" tl="signal" linkIndex="0"/><connection from=":j" fromLane="0" to="b" toLane="0"/></net>'''
        with tempfile.TemporaryDirectory() as directory:
            a=Path(directory)/'source.xml';b=Path(directory)/'out.xml';a.write_text(source)
            report=smooth(a,b);root=ET.parse(b).getroot()
            self.assertEqual(len(report['collapsed_link_repairs']),1)
            self.assertEqual(root.find('connection').get('tl'),'signal')
            self.assertEqual(root.find('connection').get('linkIndex'),'0')
            self.assertEqual([p.get('state') for p in root.find('tlLogic')],['G','r'])

    def test_corner_offset_bounded_with_long_unequal_segments(self):
        points=np.array([[0.,0.],[100.,0.],[100.,20.]])
        p,k=round_corners(points,np.array([1.,0.]),np.array([0.,1.]))
        self.assertLessEqual(LineString(points).hausdorff_distance(LineString(p)),.50001)
        self.assertTrue(np.isfinite(k).all());self.assertGreater(k.max(),0)
        np.testing.assert_allclose(p[[0,-1]],points[[0,-1]])

    def test_connected_tangent_and_preserved_graph(self):
        source='''<net><edge id="a"><lane id="a_0" length="10" speed="10" shape="0,0 10,0"/></edge><edge id=":j"><lane id=":j_0" length="7" speed="10" shape="10,0 12,2 12,5"/></edge><edge id="b"><lane id="b_0" length="10" speed="10" shape="12,5 12,15"/></edge><connection from="a" fromLane="0" to="b" toLane="0" via=":j_0"/><connection from=":j" fromLane="0" to="b" toLane="0"/></net>'''
        with tempfile.TemporaryDirectory() as directory:
            a=Path(directory)/'source.xml';b=Path(directory)/'out.xml';a.write_text(source)
            report=smooth(a,b);root=ET.parse(b).getroot()
            self.assertEqual(len(root.findall('connection')),2)
            lanes=[np.array([list(map(float,p.split(','))) for p in l.get('shape').split()]) for e in root.findall('edge') for l in e.findall('lane')]
            for left,right in zip(lanes[:-1],lanes[1:]):
                np.testing.assert_allclose(left[-1],right[0],atol=1e-9)
                u=left[-1]-left[-2];v=right[1]-right[0]
                self.assertGreater(u@v/np.linalg.norm(u)/np.linalg.norm(v),.99999)
            self.assertLess(report['lanes'][':j_0']['curvature_speed_mps'],10)

    def terrain(self):
        x,y=np.meshgrid(np.arange(31.),np.arange(30.,-1.,-1.))
        return {'width':31,'height':31,'west_m':0,'east_m':30,'south_m':0,'north_m':30,'heights_m':(2+.1*x+.2*y).ravel().tolist()}

    def test_grade_preserves_planar_slope_and_source(self):
        terrain=self.terrain();before=json.dumps(terrain);grade=RoadElevation(prepare(terrain))
        p=np.array([[15.,15.],[14.99,15.01],[12.1,11.3]])
        np.testing.assert_allclose(grade.height(p),2+.1*p[:,0]+.2*p[:,1],atol=1e-9)
        self.assertEqual(json.dumps(terrain),before)

    def test_grade_is_smooth_at_dem_cell_boundaries(self):
        terrain=self.terrain();z=np.asarray(terrain['heights_m']).reshape(31,31);z[15,15]+=1;terrain['heights_m']=z.ravel().tolist()
        grade=RoadElevation(prepare(terrain));epsilon=1e-3
        p=np.array([[15+i*epsilon,15.] for i in range(-3,4)])
        h=grade.height(p);first=np.diff(h)/epsilon;second=np.diff(first)/epsilon
        self.assertLess(np.ptp(first),.001);self.assertLess(np.ptp(second),.001)

    def test_refined_mesh_bakes_exact_shared_height(self):
        terrain=self.terrain();grade=RoadElevation(prepare(terrain))
        mesh={'vertices':[[12.,12.,0],[18.,12.,0],[12.,18.,0]],'triangles':[0,1,2]}
        result=refine(mesh,terrain,height_sampler=grade.height)
        self.assertTrue(result['baked_terrain_height']);v=np.array(result['vertices'])
        np.testing.assert_allclose(v[:,2],grade.height(v),atol=1e-10)


if __name__=='__main__':unittest.main()
