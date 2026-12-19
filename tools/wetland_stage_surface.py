"""Convert orthometric stage into the existing scene's display coordinates.

Core heights use the local planar approximation. Surroundings use directional
WGS84 curvature, with explicit seam/collar blends. This remains a display
approximation, not an ellipsoidal/geoid transformation or training truth.
"""
import numpy as np
from eden_stage import Sampler
from prepare_surroundings import curvature

def smooth(value):
    value=np.clip(value,0,1);return value*value*(3-2*value)

def offset(scene,points):
    p=np.asarray(points,dtype=float).reshape(-1,2);context=scene.get('surroundings')
    if not context:return np.zeros(len(p))
    if context.get('coordinate_model')!='Core local east/north approximation; WGS84 directional second-order curvature outside a 120 m seam blend. Orthometric datum/geoid approximation; not geodetic ground truth.':
        raise ValueError('Unsupported context coordinate model for dated water')
    bounds=context['core_bounds_m'];edge=np.clip(p,bounds[:2],bounds[2:]);distance=abs(p-edge).max(axis=1)
    result=-smooth(distance/120)*curvature(p,scene['origin']['latitude'])
    collar=context.get('fine_elevation_collar')
    if collar:
        if collar['outer_blend_m']!=180 or collar['core_offset_blend_m']!=20:raise ValueError('Unsupported fine-collar coordinate model')
        radius=collar['patch_radius_m'];weight=smooth((radius-abs(p).max(axis=1))/180)
        target=-curvature(p,scene['origin']['latitude'])+(1-smooth(distance/20))*curvature(edge,scene['origin']['latitude'])
        result=(1-weight)*result+weight*target
    result[distance==0]=0
    return result

def height(scene,points,sampler=None):
    p=np.asarray(points,dtype=float).reshape(-1,2);sampler=sampler or Sampler(scene['wetland_hydrology'],scene['origin'])
    return sampler.sample(p)-scene['origin']['altitude_m']+offset(scene,p)
