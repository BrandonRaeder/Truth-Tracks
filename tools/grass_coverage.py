"""Resolve grass against the natural layers which replace its ground material."""
import numpy as np

def compose(ground,natural=None):
    ground=np.asarray(ground)
    if ground.dtype!=np.uint8 or ground.ndim!=3 or ground.shape[2]!=4:
        raise ValueError('Expected RGBA8 ground mask')
    if natural is None:return ground[:,:,0].copy()
    natural=np.asarray(natural)
    if natural.shape!=ground.shape or natural.dtype!=np.uint8:
        raise ValueError('Natural coverage must share the ground mask grid and RGBA8 format')
    remaining=np.maximum(0.,1.-natural[:,:,:2].astype(float).sum(axis=2)/255.)
    return np.rint(ground[:,:,0].astype(float)*remaining).astype(np.uint8)
