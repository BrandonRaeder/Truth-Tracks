"""Original conservative inferred-only height variation, staged and opt-in.

Mapped height/levels and existing non-inferred records are immutable. Missing
heights use type/covered mapped landuse and, when supported, a bounded nearby
mapped-height distribution. This is a visual prior, never a measured height.
"""
import copy,hashlib,math,json
import numpy as np
import shapely
from shapely.geometry import Point,Polygon
from prepare_scene import number

VERSION='building_height_prior_v1'
GROUPS={'dwelling':{'house','detached','semidetached_house','terrace','bungalow','residential'},
    'apartments':{'apartments','dormitory','hotel'},'service':{'garage','garages','shed','outbuilding','barn','stable'},
    'industrial':{'industrial','warehouse','factory','manufacture'},'commercial':{'commercial','office','retail','school','civic','public','hospital'}}
POLICY={'dwelling':dict(floors=[1,2,3],weights=[.25,.65,.1],storey=[2.7,3.2]),
    'apartments':dict(floors=[3,4,5],weights=[.35,.5,.15],storey=[2.8,3.25]),
    'service':dict(floors=[1],weights=[1.],storey=[2.5,3.6]),
    'industrial':dict(floors=[1,2],weights=[.9,.1],storey=[4.5,6.]),
    'commercial':dict(floors=[1,2,3,4],weights=[.15,.5,.3,.05],storey=[3.2,3.8]),
    'unknown':dict(floors=[1,2,3],weights=[.35,.55,.1],storey=[2.8,3.3]),
    'canopy':dict(floors=[1],weights=[1.],storey=[2.5,3.5])}


def unit(identity,seed,channel):
    return int.from_bytes(hashlib.sha256(f'{VERSION}/{seed}/{identity}/{channel}'.encode()).digest()[:8],'big')/2**64


def group(tags):
    for key in ('building:use','building','building:part'):
        value=str(tags.get(key,'')).lower()
        for name,values in GROUPS.items():
            if value in values:return name,'osm:'+key
        if value in ('roof','carport'):return 'canopy','osm:'+key
    return 'unknown','unsupported_or_missing_mapped_type'


class Prior:
    def __init__(self,scene,seed=42,radius_m=250.):
        if type(seed) is not int or not 50<=radius_m<=1000:raise ValueError('Bounded seed/neighborhood radius required')
        self.seed=seed;self.radius=float(radius_m);self.neighbors=[];self.landuse=[];self.landuse_tags=[]
        for b in scene['buildings']:
            tags=b.get('tags',{});height=number(tags.get('height'),math.nan);levels=number(tags.get('building:levels'),math.nan)
            if not math.isfinite(height) and math.isfinite(levels) and levels.is_integer() and 1<=levels<=100:height=levels*3.1
            if not math.isfinite(height) or not .5<=height<=400:continue
            p=Polygon([v[:2] for v in b['footprint']]);centre=np.array(p.centroid.coords[0])
            self.neighbors.append(dict(id=b['id'],height_m=float(height),centre=centre,group=group(tags)[0]))
        self.centres=np.asarray([n['centre'] for n in self.neighbors]).reshape(-1,2)
        self.tree=shapely.STRtree(shapely.points(self.centres))
        fields=scene.get('landcover',[])
        if isinstance(fields,list):
            for field in fields:
                tags=field.get('tags',{});kind=tags.get('landuse');points=field.get('footprint',[])
                if kind not in {'residential','industrial','commercial','retail'} or len(points)<3:continue
                p=Polygon([v[:2] for v in points])
                if p.is_valid and p.area>0:self.landuse.append(p);self.landuse_tags.append(kind)
        self.landuse_tree=shapely.STRtree(self.landuse)
        # Both core and context receive this exact same mapped-core support.
        corpus=[{**n,'centre':n['centre'].tolist()} for n in self.neighbors]
        self.corpus_sha256=hashlib.sha256(json.dumps(corpus,sort_keys=True,separators=(',',':')).encode()).hexdigest()

    def apply(self,building):
        b=copy.deepcopy(building);tags=b.get('tags',{});identity=b['id']
        # Existing mapped or externally supplied geometry is never overwritten.
        if b.get('height_source')!='inferred' or 'height' in tags or 'building:levels' in tags:return b
        # Elevated parts need mapped vertical dimensions; preserve their old
        # fallback rather than lowering them through their minimum-height plane.
        if 'min_height' in tags or 'building:min_level' in tags:return b
        family,evidence=group(tags);p=Polygon([v[:2] for v in b['footprint']]);centre=np.array(p.centroid.coords[0])
        landuse=None
        if family=='unknown':
            indices=self.landuse_tree.query(Point(*centre),predicate='covered_by')
            if len(indices):
                index=min(indices,key=lambda i:self.landuse[int(i)].area);landuse=self.landuse_tags[int(index)]
                family='industrial' if landuse=='industrial' else 'commercial' if landuse in {'commercial','retail'} else 'dwelling'
                evidence='mapped_landuse_conditioned_generic_form; occupancy_still_unknown'
        policy=POLICY[family];u=unit(identity,self.seed,'floors');cumulative=0.;floors=policy['floors'][-1]
        for value,weight in zip(policy['floors'],policy['weights']):
            cumulative+=weight
            if u<cumulative:floors=value;break
        h0,h1=policy['storey'];storey=h0+(h1-h0)*unit(identity,self.seed,'storey_height')
        candidates=[]
        for index in self.tree.query(Point(*centre).buffer(self.radius)):
            neighbor=self.neighbors[int(index)];distance=float(np.linalg.norm(neighbor['centre']-centre))
            if distance>self.radius or neighbor['id']==identity:continue
            if family not in ('unknown','commercial') and neighbor['group']!=family:continue
            if family=='commercial' and neighbor['group'] not in ('commercial','apartments'):continue
            candidates.append((distance,neighbor))
        candidates=sorted(candidates,key=lambda item:(item[0],item[1]['id']))[:64]
        conditioned=False;quantiles=None
        if len(candidates)>=5:
            values=np.asarray([n['height_m'] for _,n in candidates]);lo,hi=np.quantile(values,[.25,.75]);quantiles=[float(lo),float(hi)]
            target=lo+(hi-lo)*unit(identity,self.seed,'neighbor_quantile')
            floors=int(np.clip(round(target/storey),min(policy['floors']),max(policy['floors'])))
            conditioned=True
        b['height_m']=round(floors*storey,6);b['height_source']='inferred_building_diversity_v1'
        b['height_inference']=dict(version=1,generator=VERSION,seed=self.seed,original_height_m=building['height_m'],
            original_height_source='inferred',form_family=family,type_evidence=evidence,mapped_landuse=landuse,
            prior_storeys=floors,prior_storey_height_m=storey,policy_floor_bounds=[min(policy['floors']),max(policy['floors'])],
            local_distribution_applied=conditioned,local_mapped_support_count=len(candidates),local_height_iqr_m=quantiles,
            local_mapped_support_ids=[n['id'] for _,n in candidates],neighborhood_radius_m=self.radius,
            scope='Unmeasured wall-storey height prior. Mapped nearby total/level-derived heights condition only bounded generic floor counts; roof is prepared separately. No country/city/climate architectural or population-frequency claim.')
        assert b.get('tags',{})==building.get('tags',{}) and b['footprint']==building['footprint']
        return b
