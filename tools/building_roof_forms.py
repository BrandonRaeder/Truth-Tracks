"""Original staged roof geometry for existing native roof/wall-ring consumers.

Convex hipped roofs use the lower envelope of inward edge-distance planes.
Pyramidal roofs use a convex centroid fan; skillions use a directional plane.
Complex hips/pyramids explicitly fall back. No mapped tags are rewritten.
"""
import copy,hashlib,math
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from geometry import triangulate
from prepare_scene import number
from generate_building_details import detail as legacy_detail

VERSION='building_roof_forms_v1'
COMPASS={'N':0.,'NNE':22.5,'NE':45.,'ENE':67.5,'E':90.,'ESE':112.5,'SE':135.,'SSE':157.5,
    'S':180.,'SSW':202.5,'SW':225.,'WSW':247.5,'W':270.,'WNW':292.5,'NW':315.,'NNW':337.5}


def _clip(points,normal,threshold):
    """Convex clipping against dot(normal,p)<=threshold, in local metres."""
    result=[]
    for a,b in zip(points,np.roll(points,-1,axis=0)):
        da,db=float(normal@a-threshold),float(normal@b-threshold)
        ina,inb=da<=1e-10,db<=1e-10
        if ina:result.append(a)
        if ina!=inb:result.append(a+(b-a)*(da/(da-db)))
    if len(result)<3:return np.empty((0,2))
    clean=[]
    for p in result:
        if not clean or np.linalg.norm(p-clean[-1])>1e-8:clean.append(p)
    if len(clean)>1 and np.linalg.norm(clean[0]-clean[-1])<1e-8:clean.pop()
    return np.asarray(clean) if len(clean)>=3 else np.empty((0,2))


def _hip_regions(points):
    edge=np.roll(points,-1,axis=0)-points;length=np.linalg.norm(edge,axis=1)
    if np.any(length<1e-6):raise ValueError('Duplicate/degenerate mapped roof edge')
    normal=np.column_stack((-edge[:,1],edge[:,0]))/length[:,None]
    constant=np.sum(normal*points,axis=1);regions=[];maximum=0.
    for i in range(len(points)):
        region=points.copy()
        for j in range(len(points)):
            if i==j:continue
            region=_clip(region,normal[i]-normal[j],constant[i]-constant[j])
            if len(region)<3:break
        if len(region)<3 or Polygon(region).area<1e-10:continue
        distance=region@normal[i]-constant[i]
        maximum=max(maximum,float(distance.max()));regions.append((region,distance))
    if not regions or maximum<=1e-6:raise ValueError('Degenerate inward roof planes')
    return regions,maximum


def _direction(tags,polygon,identity):
    raw=tags.get('roof:direction');bearing=COMPASS.get(str(raw).upper())
    if bearing is None:bearing=number(raw,math.nan)
    if math.isfinite(bearing) and 0<=bearing<=360:
        angle=math.radians(bearing);return np.array([math.sin(angle),math.cos(angle)]),'mapped_roof_direction_downslope'
    rectangle=np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:-1]
    edges=np.roll(rectangle,-1,axis=0)-rectangle;length=np.linalg.norm(edges,axis=1)
    # Slope across the short dimension; sign is a stable labelled inference.
    direction=edges[int(np.argmin(length))]/float(length.min())
    if hashlib.sha256((identity+'/skillion_direction').encode()).digest()[0]&1:direction=-direction
    return direction,'unsupported_roof_direction_fallback' if raw is not None else 'inferred_short_footprint_axis_downslope'


def _rise(building,width,shape):
    tags=building.get('tags',{});height=float(building['height_m'])
    explicit_total=building.get('height_source')=='osm_height'
    raw=number(tags.get('roof:height'),math.nan)
    if math.isfinite(raw) and (0<raw<=100 and not (explicit_total and raw>=height-.5)):
        return raw,'mapped_roof_height'
    # A mapped roof:height that conflicts with the bounded total/wall height (common in dense city OSM) falls through to the
    # bounded inference below instead of failing the whole location.
    angle=number(tags.get('roof:angle'),math.nan)
    if math.isfinite(angle) and not 1<=angle<=65:raise ValueError('Unsupported mapped roof angle')
    if not math.isfinite(angle):angle=12. if shape=='skillion' else 27.
    rise=max(.3,width*math.tan(math.radians(angle)))
    # Bound inference without changing an explicit mapped total height.
    rise=min(rise,30.,max(.3,height*.45))
    if explicit_total:rise=min(rise,height-.5)
    return rise,'mapped_roof_angle_with_inferred_form_extent' if 'roof:angle' in tags else 'inferred_pitch_and_footprint'


def detail(building,shape_override=None):
    """Return a copy in the current native schema; height_m and tags preserved."""
    original=copy.deepcopy(building);result=copy.deepcopy(building);tags=result.get('tags',{})
    requested=str(tags.get('roof:shape','')).strip().lower()
    chosen=requested or shape_override
    if chosen not in {'hipped','pyramidal','skillion'}:
        # Existing flat/gabled behavior stays byte-identical when not overridden.
        temporary=copy.deepcopy(result)
        if shape_override and not requested:temporary.setdefault('tags',{})['roof:shape']=shape_override
        legacy_detail(temporary);temporary['tags']=copy.deepcopy(tags)
        if shape_override and not requested:temporary['roof_detail']['source']='inferred_form_prior'
        if requested and requested not in {'flat','gabled'}:
            temporary['roof_detail'].update(requested_shape=requested,fallback_reason='Mapped form unsupported by this bounded adapter; legacy flat fallback retained',generator=VERSION)
        return temporary
    polygon=Polygon([p[:2] for p in result['footprint']])
    if not polygon.is_valid or polygon.area<.5:raise ValueError('Invalid source roof footprint')
    if result.get('footprint_holes'):raise ValueError('Courtyards require existing hole-aware flat fallback')
    polygon=orient(polygon,1);world=np.asarray(polygon.exterior.coords)[:-1]
    anchor=world.mean(axis=0);points=world-anchor
    convex=abs(polygon.convex_hull.area-polygon.area)<=1e-7*max(1.,polygon.area)
    if chosen in {'hipped','pyramidal'} and (not convex or len(points)>32):
        fallback=copy.deepcopy(result);fallback.setdefault('tags',{})['roof:shape']='flat';legacy_detail(fallback);fallback['tags']=copy.deepcopy(tags)
        fallback['roof_detail'].update(source='explicit_complex_footprint_fallback',requested_shape=chosen,
            fallback_reason='Convex<=32-edge hip/pyramid implementation only; concave/large/courtyard forms not guessed',generator=VERSION)
        return fallback
    regions=None;direction_source=None
    if chosen=='hipped':regions,width=_hip_regions(points)
    elif chosen=='pyramidal':
        centre=np.asarray(polygon.centroid.coords[0])-anchor
        width=min(float(((b[0]-a[0])*(centre[1]-a[1])-(b[1]-a[1])*(centre[0]-a[0]))/np.linalg.norm(b-a)) for a,b in zip(points,np.roll(points,-1,axis=0)))
    else:
        direction,direction_source=_direction(tags,polygon,result['id']);projection=points@direction
        width=float(np.ptp(projection))
    if width<=1e-6:raise ValueError('Degenerate roof extent')
    rise,rise_source=_rise(result,width,chosen);height=float(result['height_m'])
    eaves=height-rise if result.get('height_source')=='osm_height' else height
    vertices=[];indices=[]
    def face(xy,z):
        offset=len(vertices);vertices.extend([[float(p[0]+anchor[0]),float(p[1]+anchor[1]),float(h)] for p,h in zip(xy,z)])
        for j in range(1,len(xy)-1):indices.extend([offset,offset+j,offset+j+1])
    if chosen=='hipped':
        for region,distance in regions:face(region,eaves+rise*np.clip(distance/width,0,1))
        wall=[[float(p[0]),float(p[1]),eaves] for p in world]
    elif chosen=='pyramidal':
        for a,b in zip(points,np.roll(points,-1,axis=0)):face(np.array([a,b,centre]),[eaves,eaves,eaves+rise])
        wall=[[float(p[0]),float(p[1]),eaves] for p in world]
    else:
        z=eaves+rise*(projection.max()-projection)/width
        vertices=[[float(p[0]),float(p[1]),float(h)] for p,h in zip(world,z)];indices=triangulate(vertices)
        wall=copy.deepcopy(vertices)
    result['roof_detail']=dict(shape=chosen,source='osm_roof_shape' if requested else 'inferred_form_prior',generator=VERSION,
        requested_shape=requested or None,eaves_height_m=eaves,roof_height_m=rise,roof_height_source=rise_source,
        total_envelope_height_m=max(p[2] for p in vertices),height_semantics='mapped_total_including_roof' if result.get('height_source')=='osm_height' else 'wall_height_plus_roof',
        vertices=vertices,triangles=indices,wall_ring=wall,
        limits='Original piecewise-planar geometry from mapped footprint; no surveyed overhang, gutters, roof fixtures or complex straight-skeleton decomposition.')
    if direction_source:result['roof_detail']['direction_source']=direction_source
    if chosen=='hipped':
        unsupported=[key for key in ('roof:orientation','roof:direction') if key in tags]
        if unsupported:result['roof_detail']['unsupported_parameters']=unsupported
    if 'facade_style' not in result:
        temporary=copy.deepcopy(original);legacy_detail(temporary);result['facade_style']=temporary['facade_style']
    assert result['height_m']==original['height_m'] and result.get('tags',{})==original.get('tags',{})
    return result
