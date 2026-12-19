import sys
import unittest
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon,box
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from coastal_terrain_cuts import shore_cuts


class CoastalCutTests(unittest.TestCase):
    def terrain(self):return dict(width=3,height=3,west_m=0,east_m=20,south_m=0,north_m=20)

    def triangles(self,result,t):
        for cut in result['cuts']:
            row,col=divmod(cut['quad'],t['width']-1)
            uv=np.asarray(cut['uv']);dx=(t['east_m']-t['west_m'])/(t['width']-1);dy=(t['north_m']-t['south_m'])/(t['height']-1)
            xy=np.column_stack((t['west_m']+(col+uv[:,0])*dx,t['north_m']-(row+uv[:,1])*dy))
            for face in np.asarray(cut['triangles']).reshape(-1,3):
                values=uv[face].sum(axis=1)
                self.assertTrue(np.all(values<=1+1e-10) or np.all(values>=1-1e-10),'Must preserve original diagonal')
                yield Polygon(xy[face])

    def test_diagonal_coast_preserves_land_area_and_exact_boundary(self):
        t=self.terrain();water=Polygon([(3,0),(20,0),(20,20),(17,20)])
        result=shore_cuts(t,water);triangles=list(self.triangles(result,t))
        expected=box(0,0,20,20).difference(water)
        # The NW cell is wholly land and intentionally keeps its original mesh.
        triangles.append(box(0,10,10,20))
        actual=shapely.union_all(triangles)
        self.assertLess(actual.symmetric_difference(expected).area,1e-8)
        self.assertAlmostEqual(sum(p.area for p in triangles),actual.area,places=8)
        self.assertTrue(all(p.intersection(water).area<1e-9 for p in triangles))

    def test_small_island_and_inland_hole_survive_inside_one_dem_cell(self):
        t=dict(width=2,height=2,west_m=0,east_m=20,south_m=0,north_m=20)
        island=box(4,4,16,16).difference(box(8,8,12,12))
        water=box(0,0,20,20).difference(island)
        result=shore_cuts(t,water);actual=shapely.union_all(list(self.triangles(result,t)))
        self.assertLess(actual.symmetric_difference(island).area,1e-8)

    def test_new_vertices_stay_on_existing_nonplanar_triangle_surface(self):
        t=dict(width=2,height=2,west_m=0,east_m=20,south_m=0,north_m=20)
        result=shore_cuts(t,Polygon([(3,0),(20,0),(20,20),(17,20)]))
        z=np.array([0.,2.,4.,25.])
        for cut in result['cuts']:
            uv=np.asarray(cut['uv']);u,v=uv.T
            height=np.where(u+v<=1,z[0]*(1-u-v)+z[1]*u+z[2]*v,z[1]*(1-v)+z[2]*(1-u)+z[3]*(u+v-1))
            for indices in np.asarray(cut['triangles']).reshape(-1,3):
                centre=uv[indices].mean(axis=0);a,b=centre
                expected=z[0]*(1-a-b)+z[1]*a+z[2]*b if a+b<=1 else z[1]*(1-b)+z[2]*(1-a)+z[3]*(a+b-1)
                self.assertAlmostEqual(float(height[indices].mean()),expected,places=9)

    def test_full_water_and_boundary_contact_do_not_add_replacements(self):
        t=self.terrain()
        self.assertEqual(shore_cuts(t,box(0,0,20,20))['cuts'],[])
        self.assertEqual(shore_cuts(t,box(20,0,30,20))['cuts'],[])


if __name__=='__main__':unittest.main()
