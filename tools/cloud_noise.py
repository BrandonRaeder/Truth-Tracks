"""Generate original periodic cloud noise, bounded to 9.286 MiB with RGBA8 mips.

No imported textures or copied third-party noise implementation. The caches are
shared by every scene; the native geographic/seed phase offsets select regions.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from cloud_material import ROOT,TEXTURES


def fade(t):return t*t*t*(t*(t*6-15)+10)


def gradient_noise(size,cells,seed):
    """Periodic unit-gradient lattice, evaluated at texel centres."""
    rng=np.random.default_rng(seed)
    gradients=rng.normal(size=(cells,cells,cells,3)).astype(np.float32)
    gradients/=np.linalg.norm(gradients,axis=-1,keepdims=True)
    axis=(np.arange(size,dtype=np.float32)+.5)*(cells/size)
    z,y,x=np.meshgrid(axis,axis,axis,indexing='ij');pos=np.stack((x,y,z),axis=-1)
    cell=np.floor(pos).astype(np.int32);f=pos-cell;weights=fade(f)
    out=np.zeros((size,size,size),np.float32)
    for dx,dy,dz in itertools.product((0,1),repeat=3):
        offset=np.array([dx,dy,dz]);idx=(cell+offset)%cells
        dot=np.sum(gradients[idx[...,2],idx[...,1],idx[...,0]]*(f-offset),axis=-1)
        weight=np.prod(np.where(offset,weights,1-weights),axis=-1)
        out+=dot*weight
    return np.clip(.5+out*.9,0,1)


def worley(size,cells,seed):
    """Periodic jittered-cell nearest point distance, inverted for billows."""
    rng=np.random.default_rng(seed);points=rng.uniform(.1,.9,(cells,cells,cells,3)).astype(np.float32)
    axis=(np.arange(size,dtype=np.float32)+.5)*(cells/size)
    z,y,x=np.meshgrid(axis,axis,axis,indexing='ij');pos=np.stack((x,y,z),axis=-1)
    cell=np.floor(pos).astype(np.int32);local=pos-cell
    best=np.full((size,size,size),np.inf,np.float32)
    for offset in itertools.product((-1,0,1),repeat=3):
        offset=np.array(offset);idx=(cell+offset)%cells
        delta=offset+points[idx[...,2],idx[...,1],idx[...,0]]-local
        best=np.minimum(best,np.sum(delta*delta,axis=-1))
    return np.clip(1-np.sqrt(best)/1.15,0,1)


def generate(size,kind,seed=64013):
    if kind=='shape':
        perlin=sum(w*gradient_noise(size,c,seed+17*c) for w,c in [(.53,4),(.27,8),(.13,16),(.07,32)])
        coarse=worley(size,8,seed+1);medium=worley(size,16,seed+2);fine=worley(size,32,seed+3)
        # Broad, connected interior with cellular rounded boundaries. Stored
        # channels remain raw density controls rather than final cloud opacity.
        body=np.clip((perlin*.62+coarse*.38-.18)/.66,0,1)
        return np.stack((body,coarse,medium,fine),axis=-1)
    if kind=='erosion':
        return np.stack([worley(size,c,seed+100+c) for c in (4,8,16,8)],axis=-1)
    raise ValueError(kind)


def mip_bytes(size):return sum(max(1,size>>level)**3*4 for level in range(size.bit_length()))


def generate_files():
    rows={}
    for name,record in TEXTURES.items():
        size=record['dimensions'][0];kind='shape' if size==128 else 'erosion'
        data=generate(size,kind);rgba=np.rint(data*255).astype(np.uint8)
        # UE's source format is BGRA8; NumPy volume order is Z,Y,X,channel.
        raw=rgba[...,[2,1,0,3]].tobytes();path=ROOT/record['raw_file'];path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists() or path.read_bytes()!=raw:path.write_bytes(raw)
        rows[name]=dict(raw_file=record['raw_file'],dimensions=[size]*3,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
            gpu_bytes_with_mips=mip_bytes(size),rgba_channel_mean=[float(v) for v in rgba.mean(axis=(0,1,2))/255])
    total=sum(row['gpu_bytes_with_mips'] for row in rows.values());assert total<=10*1024**2
    result=dict(passed=True,algorithm='original_periodic_gradient_cellular_v1',seed=64013,textures=rows,
                total_gpu_bytes_with_mips=total,source_license='MIT',source_imagery=False,
                scope='Deterministic original noise cache generation; not rendered cloud or meteorological validation.')
    (ROOT/'reports/cloud_noise_generation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':print(json.dumps(generate_files()))
