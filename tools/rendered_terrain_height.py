"""Exact height and segment breakpoints for the two rendered LOD0 grids."""
import math
import numpy as np
from refine_terrain_surface import terrain_heights
from landscape_height_encoding import height_scale,quantize

class RenderedHeight:
    def __init__(self,terrain,native=False):
        self.terrain=terrain;self.native=native
        self.w,self.h=terrain['width'],terrain['height']
        if native:self.w=self.h=63*max(1,min(32,math.ceil((max(self.w,self.h)-1)/63)))+1
        self.z=np.asarray(terrain['heights_m']).reshape(terrain['height'],terrain['width'])
        self.scale=height_scale(self.z) if native else None

    def grid(self,points):
        p=np.asarray(points);t=self.terrain
        return np.column_stack(((p[:,0]-t['west_m'])/(t['east_m']-t['west_m'])*(self.w-1),
                                (t['north_m']-p[:,1])/(t['north_m']-t['south_m'])*(self.h-1)))

    def height(self,points):
        uv=self.grid(points);u=np.clip(uv[:,0],0,self.w-1);v=np.clip(uv[:,1],0,self.h-1)
        x=np.minimum(u.astype(int),self.w-2);y=np.minimum(v.astype(int),self.h-2);a=u-x;b=v-y
        corners=[];t=self.terrain
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            if self.native:
                p=np.column_stack((t['west_m']+(x+dx)/(self.w-1)*(t['east_m']-t['west_m']),
                                   t['north_m']-(y+dy)/(self.h-1)*(t['north_m']-t['south_m'])))
                corners.append(quantize(terrain_heights(t,p),self.scale))
            else:corners.append(self.z[y+dy,x+dx])
        z00,z10,z01,z11=corners
        if self.native:return np.where(a>=b,z00+a*(z10-z00)+b*(z11-z10),z00+b*(z01-z00)+a*(z11-z01))
        return np.where(a+b<=1,z00+a*(z10-z00)+b*(z01-z00),z11+(1-a)*(z01-z11)+(1-b)*(z10-z11))

    def segment_probes(self,segments):
        """All crossings of cell boundaries and the active triangle diagonal.

        Between crossings both the mesh edge and terrain are linear, so these
        points include the continuous clearance extrema along every segment.
        """
        segments=np.asarray(segments);uv=self.grid(segments[:,:,:2].reshape(-1,2)).reshape(-1,2,2);samples=[]
        for edge,grid in zip(segments,uv):
            families=[grid[:,0],grid[:,1],grid[:,0]-grid[:,1] if self.native else grid[:,0]+grid[:,1]]
            parameters=[0.,1.]
            for a,b in families:
                if abs(b-a)<1e-12:continue
                for crossing in range(math.floor(min(a,b))+1,math.ceil(max(a,b))):
                    q=(crossing-a)/(b-a)
                    if 0<q<1:parameters.append(q)
            q=np.unique(parameters)
            samples.append(edge[0]+q[:,None]*(edge[1]-edge[0]))
        return np.concatenate(samples) if samples else np.empty((0,3))

    def edge_clearance(self,segments):
        points=self.segment_probes(segments)
        if not len(points):raise ValueError('No support boundary')
        return self.height(points[:,:2])-points[:,2],len(points)
