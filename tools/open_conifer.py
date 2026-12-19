"""Conservative functional shape inference from existing vegetation evidence.

WorldCover tree-class fraction is a landscape proxy, not measured crown closure.
No scene names, preset coordinates, species inventory or new placement RNG.
"""
import math
import numpy as np

FORM='open_evergreen_needleleaf'
class CoarseNeighborhood(ValueError):pass

class Neighborhood:
    def __init__(self,classes,raster,radius_m=30.):
        values=np.asarray(classes)
        if values.ndim!=2:raise ValueError('Expected categorical landcover image')
        self.height,self.width=values.shape
        dx=(raster['east_m']-raster['west_m'])/self.width;dy=(raster['north_m']-raster['south_m'])/self.height
        if not math.isfinite(dx) or not math.isfinite(dy) or dx<=0 or dy<=0:raise ValueError('Invalid landcover pixel dimensions')
        if dx>20 or dy>20:raise CoarseNeighborhood('Open-conifer neighborhood needs <=20 m categorical pixels')
        self.rx=max(1,math.ceil(radius_m/dx));self.ry=max(1,math.ceil(radius_m/dy))
        self.tree=np.pad((values==10).cumsum(axis=0,dtype=np.int32).cumsum(axis=1,dtype=np.int32),((1,0),(1,0)))
        self.valid=np.pad((values!=0).cumsum(axis=0,dtype=np.int32).cumsum(axis=1,dtype=np.int32),((1,0),(1,0)))
    def at(self,u,v):
        if not 0<=u<1 or not 0<=v<1:return None
        x=int(u*self.width);y=int(v*self.height);x0=x-self.rx;x1=x+self.rx+1;y0=y-self.ry;y1=y+self.ry+1
        if x0<0 or y0<0 or x1>self.width or y1>self.height:return None
        def count(a):return int(a[y1,x1]-a[y0,x1]-a[y1,x0]+a[y0,x0])
        n=(x1-x0)*(y1-y0);valid=count(self.valid)
        return dict(tree_fraction=count(self.tree)/valid if valid else 0.,valid_fraction=valid/n,full_neighborhood=True)

def supports(tree):
    evidence=tree.get('open_conifer_evidence',{})
    height=tree.get('height_m',math.nan);fraction=evidence.get('tree_fraction',math.nan);valid=evidence.get('valid_fraction',math.nan)
    return (tree.get('visual_form')==FORM and tree.get('kind')=='conifer' and tree.get('forest_type_code')==1
            and math.isfinite(height) and 10<=height<=22 and evidence.get('full_neighborhood') is True
            and math.isfinite(fraction) and 0<=fraction<=.65 and math.isfinite(valid) and .95<=valid<=1)

def form(tree,evidence):
    if evidence is None or tree.get('visual_form'):return None
    candidate={**tree,'visual_form':FORM,'open_conifer_evidence':evidence}
    if not supports(candidate):return None
    return dict(visual_form=FORM,open_conifer_evidence=evidence,
                form_inference='Open-grown evergreen-needleleaf shape prior from CGLS leaf type, height and local WorldCover tree-class fraction; not a measured pine species or crown closure')
