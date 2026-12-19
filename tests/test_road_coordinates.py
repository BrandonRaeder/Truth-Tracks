from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from road_coordinates import RoadCoordinates,LaneCurve


class RoadCoordinateTests(unittest.TestCase):
    def ribbon(self):
        lanes=[]
        for i,width in enumerate([3.,3.2,3.4]):
            points=[[0.,i*3.2],[50.,i*3.2+.007*i],[100.,i*3.2+.009*i]]
            lanes.append(SimpleNamespace(getID=lambda i=i:f'road_{i}',getLength=lambda:100.,getWidth=lambda width=width:width,getShape=lambda points=points:points))
        edge=SimpleNamespace(getID=lambda:'road',getLanes=lambda:lanes)
        return RoadCoordinates(SimpleNamespace(getEdges=lambda:[edge]))

    def test_lane_ownership_does_not_change_world_position(self):
        road=self.ribbon();centres=road.edges['road'][1]
        for distance in [0,3.2,52.155,99.9,100]:
            for absolute in np.linspace(1.,9.,21):
                positions=[road.position(f'road_{i}',distance,absolute-centres[i]) for i in range(3)]
                np.testing.assert_allclose(positions, np.broadcast_to(positions[0],(3,2)),atol=1e-12)

    def test_lane_switch_does_not_inject_acceleration(self):
        road=self.ribbon();centres=road.edges['road'][1];t=np.arange(1000)*.01
        absolute=3.+.5*np.sin(t*.4);positions=[]
        for time,lateral in zip(t,absolute):
            index=0 if lateral<3. else 1
            positions.append(road.position(f'road_{index}',10+5*time,lateral-centres[index]))
        acceleration=np.gradient(np.gradient(positions,.01,axis=0),.01,axis=0)
        self.assertLess(np.max(np.linalg.norm(acceleration[2:-2],axis=1)),.1)

    def test_curve_preserves_endpoints_and_straight_derivative(self):
        curve=LaneCurve([[3.,4.],[9.,12.]])
        for f in [0,.2,.5,1]:
            p,t=curve.at(f);np.testing.assert_allclose(p,[3+6*f,4+8*f],atol=1e-12);np.testing.assert_allclose(t,[.6,.8],atol=1e-12)

    def test_fanning_connectors_are_not_treated_as_parallel_lanes(self):
        lanes=[]
        for i,points in enumerate([[[0.,0.],[1.,0.],[10.,0.]],[[0.,0.],[1.,0.],[10.,3.2]]]):
            lanes.append(SimpleNamespace(getID=lambda i=i:f':fork_{i}',getLength=lambda i=i:10.+i,getShape=lambda points=points:points))
        edge=SimpleNamespace(getID=lambda:':fork',getLanes=lambda:lanes)
        road=RoadCoordinates(SimpleNamespace(getEdges=lambda:[edge]))
        for lane in [':fork_0',':fork_1']:
            np.testing.assert_allclose(road.position(lane,0,-.924),[0,-.924],atol=1e-12)

    def test_different_lane_lengths_have_unit_boundary_speed(self):
        lanes=[]
        for i,length in enumerate([90.,110.]):
            lanes.append(SimpleNamespace(getID=lambda i=i:f'road_{i}',getLength=lambda:100.,getWidth=lambda:3.2,getShape=lambda i=i,length=length:[[0.,3.2*i],[length,3.2*i]]))
        edge=SimpleNamespace(getID=lambda:'road',getLanes=lambda:lanes)
        road=RoadCoordinates(SimpleNamespace(getEdges=lambda:[edge]));h=1e-3
        for i in range(2):
            for a,b in [(0,h),(100-h,100)]:
                speed=np.linalg.norm(road.position(f'road_{i}',b,0)-road.position(f'road_{i}',a,0))/h
                self.assertAlmostEqual(speed,1.,places=6)


if __name__=='__main__':unittest.main()
