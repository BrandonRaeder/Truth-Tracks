"""Inferred road grading from a bounded DEM, preserving the source scene.

Gaussian coefficients plus a cubic B-spline basis provide a C2 height field.
The exact same sampler is used for road meshes and vehicle trajectories. This
does not infer bridge decks, surveyed road engineering, crossfall or drainage.
"""
import math
import numpy as np


class RoadElevation:
    def __init__(self,data):
        self.data=data;self.z=np.asarray(data['heights_m']).reshape(data['height'],data['width'])
        self.dx=(data['east_m']-data['west_m'])/(data['width']-1)
        self.dy=(data['north_m']-data['south_m'])/(data['height']-1)

    @staticmethod
    def weights(t):
        return np.stack(((1-t)**3,3*t**3-6*t**2+4,-3*t**3+3*t**2+3*t+1,t**3),axis=-1)/6

    def height(self,points):
        points=np.asarray(points);shape=points.shape[:-1];p=points.reshape(-1,points.shape[-1])
        x=(p[:,0]-self.data['west_m'])/self.dx;y=(self.data['north_m']-p[:,1])/self.dy
        x=np.clip(x,0,self.data['width']-1);y=np.clip(y,0,self.data['height']-1)
        ix=np.floor(x).astype(int);iy=np.floor(y).astype(int);wx=self.weights(x-ix);wy=self.weights(y-iy)
        value=np.zeros(len(p))
        for j in range(4):
            yy=np.clip(iy+j-1,0,self.data['height']-1)
            for i in range(4):value+=self.z[yy,np.clip(ix+i-1,0,self.data['width']-1)]*wy[:,j]*wx[:,i]
        return value.reshape(shape)


def prepare(terrain,sigma_m=2.):
    if sigma_m<=0 or not math.isfinite(sigma_m):raise ValueError('Invalid grade smoothing scale')
    grid=np.asarray(terrain['heights_m'],dtype=float).reshape(terrain['height'],terrain['width'])
    for axis,spacing in [(0,(terrain['north_m']-terrain['south_m'])/(terrain['height']-1)),(1,(terrain['east_m']-terrain['west_m'])/(terrain['width']-1))]:
        sigma=sigma_m/spacing;radius=math.ceil(sigma*3);offset=np.arange(-radius,radius+1)
        kernel=np.exp(-.5*(offset/sigma)**2);kernel/=kernel.sum()
        padding=[(0,0),(0,0)];padding[axis]=(radius,radius);padded=np.pad(grid,padding,mode='edge')
        result=np.zeros_like(grid)
        for i,weight in enumerate(kernel):
            section=[slice(None),slice(None)];section[axis]=slice(i,i+grid.shape[axis]);result+=weight*padded[tuple(section)]
        grid=result
    return {**{k:terrain[k] for k in ('width','height','west_m','east_m','south_m','north_m')},'heights_m':grid.ravel().tolist(),'schema_version':1,'basis':'cubic_uniform_bspline','gaussian_sigma_m':sigma_m,'source':'Inferred grading from source DEM; not surveyed road levels'}
