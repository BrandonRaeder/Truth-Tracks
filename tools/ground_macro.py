"""Independent numerical reference for surface-aware five-tap macro colours."""
import numpy as np
KERNEL=np.array([.4,.15,.15,.15,.15])

def coverage(base,natural=None,gravel=True):
    base=np.asarray(base,dtype=float);rgb=base[...,:3]
    residual=np.clip(base[...,3]-rgb.sum(axis=-1),0,1)*(1 if gravel else 0)
    weights=np.concatenate([rgb,residual[...,None]],axis=-1)
    weights=weights/np.maximum(1,weights.sum(axis=-1,keepdims=True))
    natural=np.zeros((*base.shape[:-1],2)) if natural is None else np.asarray(natural,dtype=float)[...,:2]
    total=natural.sum(axis=-1,keepdims=True)
    return np.concatenate([weights*(1-np.clip(total,0,1)),natural/np.maximum(1,total)],axis=-1)

def filter_taps(colours,weights,fade=1):
    colours=np.asarray(colours,dtype=float);weights=np.asarray(weights,dtype=float)
    if colours.shape!=(5,3) or weights.shape!=(5,6):raise ValueError('Five RGB samples with six surface weights required')
    if not np.isfinite(colours).all() or not np.isfinite(weights).all() or np.any(weights<0):raise ValueError('Finite nonnegative weights required')
    support=KERNEL[:,None]*weights
    result=(support.T@colours+colours[0]*1e-6)/(support.sum(axis=0)[:,None]+1e-6)
    return colours[0]*(1-fade)+result*fade
