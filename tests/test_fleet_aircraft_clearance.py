"""MIT. Analytic/constructed box and bilinear maximum checks, no GPU proof."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from validate_fleet_aircraft_clearance import LENGTHS,partition_points,maximum_waves,model_boxes,separation_lower_bound

class FleetAircraftClearance(unittest.TestCase):
    def field(self,points,grid):
        result=np.zeros(points.shape[:-1])
        for c,period in enumerate(LENGTHS):
            x=(points[...,0]/period*grid)%grid;y=(points[...,1]/period*grid)%grid
            ix=np.floor(x).astype(int);iy=np.floor(y).astype(int);fx=x-ix;fy=y-iy
            def value(a,b):return np.sin(a*1.7+c)+np.cos(b*1.3-c)+.15*np.sin(a+b)
            result+=(1-fx)*(1-fy)*value(ix,iy)+fx*(1-fy)*value((ix+1)%grid,iy)+(1-fx)*fy*value(ix,(iy+1)%grid)+fx*fy*value((ix+1)%grid,(iy+1)%grid)
        return result

    def test_partition_maximum_includes_interior_crests_and_packet_padding(self):
        rectangles=np.array([[-20.,-19.,21.,20.],[-2.,-1.,3.,4.]])
        expected=np.array([self.field(partition_points(r,128),128).max()for r in rectangles])
        def fake(times,positions,**params):
            values=np.zeros((*positions.shape[:2],3));values[:,:,0]=self.field(positions,params['grid'])
            return values,dict(build=dict(fixture='constructed_bilinear_fields'))
        forcing=dict(model='truthtracks_deep_water_jonswap_fft_v2',spatial_sampling='fft_nodes_iL_over_N_bilinear_periodic',grid=128,wind_u10_mps=33,fetch_m=500000,wind_from_deg=270,seed=42)
        maxima,proof=maximum_waves([0.,.01],rectangles,forcing,query_function=fake)
        np.testing.assert_array_equal(maxima,expected);self.assertGreater(proof['query_calls'],1)
        for r,maximum in zip(rectangles,maxima):
            x,y=np.meshgrid(np.linspace(r[0],r[2],301),np.linspace(r[1],r[3],301))
            self.assertLessEqual(float(self.field(np.stack([x,y],axis=-1),128).max()),maximum+1e-12)
        with self.assertRaises(ValueError):partition_points([50000,0,50001,1],128)

    def test_obb_separation_rotated_contact_and_overlap(self):
        def box(centre,angle=0):return (np.asarray([centre],float),Rotation.from_euler('Z',angle).as_matrix()[None],np.ones(3),None)
        self.assertAlmostEqual(float(separation_lower_bound(box([0,0,0]),box([3,0,0]))[0]),1.)
        self.assertLessEqual(float(separation_lower_bound(box([0,0,0]),box([1.5,0,0]))[0]),0.)
        self.assertAlmostEqual(float(separation_lower_bound(box([0,0,0]),box([3,0,0],np.pi/4))[0]),2-np.sqrt(2))

    def test_native_axes_and_rotor_envelope(self):
        p=dict(bounds_origin_cm=[100,200,300],bounds_extent_cm=[10,20,30],position_flu_m=[1,2,3],motion='static')
        centre,extent=model_boxes(dict(parts=dict(Body=p)))[0]
        np.testing.assert_allclose(centre,[2,0,6]);np.testing.assert_allclose(extent,[.1,.2,.3])
        p['motion']='rotor';centre,extent=model_boxes(dict(parts=dict(Rotor=p)))[0]
        np.testing.assert_allclose(centre,[1,2,3]);self.assertTrue((extent==extent[0]).all());self.assertGreater(extent[0],3)

if __name__=='__main__':unittest.main()
