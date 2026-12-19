"""MIT. Independent box-mip reference for rendered ocean geometry only.

Full physical FFT and incident-pressure samples are never modified here.
The mesh supplies its maximum incident edge, not an inferred camera distance.
"""
import math
import numpy as np


def geometry_mip(edge_m,period_m,grid):
    edge=np.asarray(edge_m,float)
    if (not math.isfinite(period_m) or period_m<=0 or type(grid)is not int or grid<2 or grid&(grid-1)
        or not np.isfinite(edge).all() or (edge<0).any()):raise ValueError('Invalid geometry footprint')
    return np.clip(np.log2(np.maximum(1.,2*edge*grid/period_m)),0,math.log2(grid))


def height_mips(field):
    """Exact original nodal box averages, without changing the source array."""
    field=np.asarray(field,float)
    if field.ndim!=2 or field.shape[0]!=field.shape[1] or len(field)<2 or len(field)&(len(field)-1) or not np.isfinite(field).all():raise ValueError('Expected a finite square power-of-two height field')
    result=[field.copy()]
    while len(result[-1])>1:
        p=result[-1];result.append((p[::2,::2]+p[1::2,::2]+p[::2,1::2]+p[1::2,1::2])*.25)
    return result


def sample_height(mips,period_m,points_enu_m,edges_m,enabled=True):
    """Hardware wrap/bilinear/trilinear sampling with the BASE node anchor."""
    points=np.asarray(points_enu_m,float);edges=np.asarray(edges_m,float)
    if points.ndim!=2 or points.shape[1]!=2 or edges.shape!=(len(points),) or not np.isfinite(points).all():raise ValueError('Expected Nx2 positions and N edges')
    grid=len(mips[0]);lod=geometry_mip(edges,period_m,grid) if enabled else geometry_mip(np.zeros_like(edges),period_m,grid)
    uv=points/period_m+.5/grid
    lo=np.floor(lod).astype(int);hi=np.minimum(lo+1,len(mips)-1);weight=lod-lo
    output=np.zeros(len(points))
    for index in np.unique(np.r_[lo,hi]):
        field=np.asarray(mips[index]);size=grid>>int(index)
        if field.shape!=(size,size):raise ValueError('Mip dimensions differ from base field')
        use=(lo==index)|(hi==index);q=uv[use]*size-.5;base=np.floor(q).astype(np.int64);f=q-base
        x=base[:,0]%size;y=base[:,1]%size
        value=(1-f[:,1])*((1-f[:,0])*field[y,x]+f[:,0]*field[y,(x+1)%size])+f[:,1]*((1-f[:,0])*field[(y+1)%size,x]+f[:,0]*field[(y+1)%size,(x+1)%size])
        contribution=np.where(lo[use]==index,1-weight[use],0)+np.where(hi[use]==index,weight[use],0)
        output[use]+=contribution*value
    return output
