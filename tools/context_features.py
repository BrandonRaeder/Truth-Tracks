"""Location-independent OSM structures and support on the rendered context mesh."""
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import urllib.parse
import numpy as np
import shapely
from shapely.geometry import Polygon,LineString
from shapely.geometry.polygon import orient
from shapely.ops import polygonize,unary_union
from download_cache import DownloadCache
from prepare_scene import local_point,number
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights
from rendered_terrain_height import RenderedHeight
from generate_building_details import detail as roof_detail
from generate_facades import colour
from PIL import Image
from prepare_rasters import download

ROOT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def imagery_mosaic(bbox,cache):
    """Four aligned 2048 exports respect the public service's image-size cap."""
    key='truthtracks://context-imagery-v1/'+hashlib.sha256(json.dumps(bbox).encode()).hexdigest();hit=cache.get(key)
    if hit:return hit
    west,south,east,north=bbox;mx=(west+east)/2;my=(south+north)/2
    result=Image.new('RGB',(4096,4096));sources=[]
    for x,y,bounds in [(0,0,[west,my,mx,north]),(1,0,[mx,my,east,north]),(0,1,[west,south,mx,my]),(1,1,[mx,south,east,my])]:
        path,meta=download('imagery',bounds,2048,cache);extent=meta['response']['extent']
        actual=[extent[k] for k in ('xmin','ymin','xmax','ymax')]
        if not np.allclose(actual,bounds,rtol=0,atol=1e-8):raise ValueError('Imagery tile extent changed; mosaic would not align')
        with Image.open(path) as tile:
            if tile.size!=(2048,2048):raise ValueError('Unexpected imagery tile dimensions')
            result.paste(tile.convert('RGB'),(x*2048,y*2048))
        sources.append(meta)
    output=io.BytesIO();result.save(output,format='JPEG',quality=93,subsampling=0)
    return cache.put(key,output.getvalue(),{'provider':'USGS NAIP imagery service','license':'US government public-domain data; source attribution retained','tiles':sources,'resolution_policy':'Bounded display mosaic, not native-resolution near-field imagery; no source pixels synthesized.', 'response':{'extent':{'xmin':west,'ymin':south,'xmax':east,'ymax':north},'width':4096,'height':4096}})

def acquire(scene,radius,cache_gib=2):
    lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
    dy=radius/111000;dx=dy/math.cos(math.radians(lat));bbox=','.join(map(str,[lat-dy,lon-dx,lat+dy,lon+dx]))
    query='[out:json][timeout:45];('+''.join(kind+'["'+tag+'"]('+bbox+');' for tag in ('building','building:part') for kind in ('way','relation'))+'way["highway"]('+bbox+'););out geom;'
    cache=DownloadCache(ROOT/'data/cache/http',int(cache_gib*1024**3));errors=[]
    from osm_context_fallback import location_key
    fallback=cache.get(location_key(lat,lon,radius))
    if fallback:return json.loads(fallback[0].read_bytes()),fallback[1]
    for endpoint in ('https://overpass-api.de/api/interpreter','https://overpass.private.coffee/api/interpreter'):
        try:
            path,metadata=cache.fetch(endpoint+'?'+urllib.parse.urlencode({'data':query}),max_bytes=32*1024**2)
            raw=json.loads(path.read_bytes())
            if raw.get('remark') or not isinstance(raw.get('elements'),list):raise ValueError('Incomplete OSM geometry response')
            return raw,{**metadata,'provider':'OpenStreetMap contributors','license':'ODbL-1.0','attribution_url':'https://www.openstreetmap.org/copyright','query':query}
        except Exception as error:errors.append(str(error))
    from osm_context_fallback import acquire as map_fallback
    print('CONTEXT FEATURES Overpass unavailable; checking bounded map API fallback',flush=True)
    return map_fallback(lat,lon,radius,cache,errors)

def buildings(raw,lat,lon):
    records=[];member_ids=set();omitted=[]
    def points(geometry):return [local_point(p['lat'],p['lon'],lat,lon)[:2] for p in geometry]
    ordered=sorted(raw['elements'],key=lambda e:(e['type']!='relation',e['id']))
    for element in ordered:
        tags=element.get('tags',{});part=tags.get('building:part','no')!='no'
        if not part and tags.get('building','no')=='no':continue
        identity='osm_'+element['type']+'_'+str(element['id'])
        if element['type']=='way' and element['id'] in member_ids:continue
        try:
            if element['type']=='relation':
                if tags.get('type')!='multipolygon':
                    omitted.append({'id':identity,'reason':'Non-multipolygon grouping; separately queried parts retained'});continue
                lines={'outer':[],'inner':[]};members=[]
                for member in element.get('members',[]):
                    role=member.get('role') or 'outer'
                    if member.get('type')!='way' or role not in lines:continue
                    p=points(member.get('geometry',[]))
                    if len(p)<2:raise ValueError('Missing relation member geometry')
                    lines[role].append(LineString(p))
                    if role=='outer':members.append(member['ref'])
                outer=list(polygonize(unary_union(lines['outer'])));inner=list(polygonize(unary_union(lines['inner'])))
                if not outer:raise ValueError('Unclosed outer relation ring')
                shape=unary_union(outer).difference(unary_union(inner))
                # Do not silently close dangling relation members.
                for role,polygons in [('outer',outer),('inner',inner)]:
                    line=unary_union(lines[role]);boundary=unary_union([p.boundary for p in polygons])
                    if line.difference(boundary.buffer(.0002)).length>.001:raise ValueError('Incomplete relation ring')
                member_ids.update(members)
            elif element['type']=='way':
                p=points(element.get('geometry',[]))
                if len(p)<4 or p[0]!=p[-1]:raise ValueError('Open building ring')
                shape=Polygon(p)
            else:continue
            if not shape.is_valid or shape.is_empty:raise ValueError('Invalid footprint topology')
            if tags.get('location')=='underground' or number(tags.get('height'),1)==0:
                omitted.append({'id':identity,'reason':'Underground or zero-height structure'});continue
            records.append({'id':identity,'geometry':shape,'tags':tags,'part':part})
        except (ValueError,shapely.errors.GEOSException) as error:omitted.append({'id':identity,'reason':str(error)})
    parts=[r for r in records if r['part']];tree=shapely.STRtree([r['geometry'] for r in parts]);result=[]
    for record in records:
        # OSM S3DB: the outline is not rendered when mapped parts describe it.
        if not record['part'] and parts:
            matches=[parts[i] for i in tree.query(record['geometry'],predicate='intersects') if record['geometry'].buffer(.02).covers(parts[i]['geometry'].representative_point())]
            if matches:
                for part in matches:
                    part.setdefault('parent_id',record['id']);part.setdefault('parent_tags',record['tags'])
                omitted.append({'id':record['id'],'reason':'Outline replaced by mapped building parts'});continue
        result.append(record)
    return result,omitted

class SurfaceSampler:
    """Barycentric heights on actual float32 context triangles, not DEM resampling."""
    def __init__(self,scene):
        self.terrain=render_terrain(scene);self.terrain['heights_m']=np.asarray(self.terrain['heights_m'],dtype=float)
        self.bounds=scene['surroundings']['core_bounds_m']
        # Core uses the runtime procedural grid here, including its cell diagonal.
        # Native Landscape quantization/interpolation is a separate mode.
        self.core_height=RenderedHeight(self.terrain,native=False)
        # Rectangular elevation coverage is not proof of displayed ground:
        # native BuildTerrain removes coastal/lake interiors from core triangles.
        water=[Polygon(np.asarray(p)[:,:2]) for p in scene.get('coast',{}).get('water_polygons',[])]
        water.extend(Polygon(region['exterior'],region['holes']) for body in scene.get('inland_water',{}).get('bodies',[]) for region in body.get('regions',[]))
        self.core_water=unary_union(water)
        item=scene['surroundings']['meshes']['land'];path=ROOT/item['file'];assert digest(path)==item['sha256']
        data=path.read_bytes();magic,version,count,length=struct.unpack('<4sIII',data[:16]);assert magic==b'TTC1' and version==1
        v=np.frombuffer(data,dtype='<f4',offset=16,count=count*4).reshape(-1,4)[:,:3].astype(float)
        f=np.frombuffer(data,dtype='<u4',offset=16+count*16).reshape(-1,3);self.triangles=v[f]
        # Quantization can collapse tiny seam triangles into lines. Such
        # triangles have no rendered surface and must not win a boundary
        # query over an adjacent valid triangle (division by zero below).
        a=self.triangles[:,1,:2]-self.triangles[:,0,:2];b=self.triangles[:,2,:2]-self.triangles[:,0,:2]
        self.triangles=self.triangles[(a[:,0]*b[:,1]-a[:,1]*b[:,0])!=0]
        self.polygons=shapely.polygons(self.triangles[:,:,:2]);self.tree=shapely.STRtree(self.polygons)
    def edge_parameters(self,a,b):
        a=np.asarray(a[:2],dtype=float);b=np.asarray(b[:2],dtype=float);delta=b-a;length2=float(delta@delta)
        if length2<1e-12:return np.array([0.,1.])
        line=LineString([a,b]);hit=self.tree.query(line,predicate='intersects');values=[0.,1.]
        if len(hit):
            points=shapely.get_coordinates(shapely.intersection(shapely.boundary(self.polygons[hit]),line))
            if len(points):values.extend(((points-a)@delta/length2).tolist())
        # A structure straddling the seam can also meet the near DEM. Keep its
        # grid crossings; far foundations need only actual triangle crossings.
        west,south,east,north=self.bounds
        if line.intersects(shapely.box(west,south,east,north)):
            for axis,start,end,count in [(0,west,east,self.terrain['width']),(1,south,north,self.terrain['height'])]:
                if abs(delta[axis])>1e-10:
                    grid=np.linspace(start,end,count);t=(grid-a[axis])/delta[axis];values.extend(t[(t>0)&(t<1)].tolist())
            uv=self.core_height.grid(np.stack((a,b)));diagonal=uv[:,0]+uv[:,1]
            if abs(diagonal[1]-diagonal[0])>1e-10:
                grid=np.arange(math.floor(min(diagonal))+1,math.ceil(max(diagonal)))
                t=(grid-diagonal[0])/(diagonal[1]-diagonal[0]);p=a+t[:,None]*delta
                inside=(t>0)&(t<1)&(p[:,0]>=west)&(p[:,0]<=east)&(p[:,1]>=south)&(p[:,1]<=north)
                values.extend(t[inside].tolist())
        if not self.core_water.is_empty:
            points=shapely.get_coordinates(line.intersection(self.core_water.boundary))
            if len(points):values.extend(((points-a)@delta/length2).tolist())
        return np.unique(np.round(np.clip(values,0,1),10))
    def sample(self,points):
        points=np.asarray(points,dtype=float).reshape(-1,2);z=np.full(len(points),np.nan);b=self.bounds
        near=(points[:,0]>=b[0])&(points[:,0]<=b[2])&(points[:,1]>=b[1])&(points[:,1]<=b[3])
        if near.any():
            supported=near.copy()
            if not self.core_water.is_empty:supported[near]=~shapely.covered_by(shapely.points(points[near]),self.core_water)
            z[supported]=self.core_height.height(points[supported])
        indices=np.flatnonzero(~near)
        if len(indices):
            p,t=self.tree.query(shapely.points(points[indices]),predicate='covered_by')
            if len(p):
                p,first=np.unique(p,return_index=True);tri=self.triangles[t[first]];delta=points[indices[p]]-tri[:,0,:2]
                a=tri[:,1,:2]-tri[:,0,:2];c=tri[:,2,:2]-tri[:,0,:2];den=a[:,0]*c[:,1]-a[:,1]*c[:,0]
                u=(delta[:,0]*c[:,1]-delta[:,1]*c[:,0])/den;v=(a[:,0]*delta[:,1]-a[:,1]*delta[:,0])/den
                z[indices[p]]=tri[:,0,2]+u*(tri[:,1,2]-tri[:,0,2])+v*(tri[:,2,2]-tri[:,0,2])
        return z

def _structure(record,polygon,sampler,building_prior=None):
    polygon=orient(polygon,1);tags=record['tags'];height_tags=tags
    raw_levels=number(height_tags.get('building:levels'),math.nan);raw_height=number(height_tags.get('height'),math.nan)
    levels=raw_levels if math.isfinite(raw_levels) else 2; height=raw_height if math.isfinite(raw_height) else max(3,levels*3.1)
    minimum=number(height_tags.get('min_height'),number(height_tags.get('building:min_level'),0)*3.1)
    if not 0<=minimum<height<=1000:raise ValueError('Unsupported height interval')
    source='osm_height' if math.isfinite(raw_height) else 'osm_levels' if math.isfinite(raw_levels) else 'inferred'
    ring=[[*p,0] for p in list(polygon.exterior.coords)[:-1]]
    building={'id':record['id'],'footprint':ring,'tags':{**height_tags,'building':height_tags.get('building',height_tags.get('building:part','yes'))},'height_m':height,'height_source':source}
    if building_prior is not None:
        building=building_prior.apply(building);height=building['height_m'];source=building['height_source']
        if not minimum<height:raise ValueError('Inferred height conflicts with mapped minimum height')
    if minimum and 'roof:shape' not in building['tags']:building['tags']['roof:shape']='flat'
    if polygon.interiors:
        vertices=[];indices=[]
        for triangle in shapely.constrained_delaunay_triangles(polygon).geoms:
            p=list(orient(triangle,1).exterior.coords)[:3];indices.extend(range(len(vertices),len(vertices)+3));vertices.extend([[x,y,height] for x,y in p])
        roof={'shape':'flat','vertices':vertices,'triangles':indices,'wall_ring':[[x,y,height] for x,y,_ in ring]}
    else:
        if building_prior is None:roof_detail(building)
        else:
            from building_roof_forms import detail as diverse_roof
            building=diverse_roof(building)
        roof=building['roof_detail']
    rings=[roof['wall_ring']]+[[[x,y,height] for x,y in list(r.coords)[:-1]] for r in polygon.interiors]
    if min(p[2] for ring in rings for p in ring)<=minimum:raise ValueError('Roof eaves conflict with tagged minimum height')
    dense=[]
    for points in rings:
        rows=[]
        for a,b in zip(points,points[1:]+points[:1]):
            values=sampler.edge_parameters(a,b) if hasattr(sampler,'edge_parameters') else np.array([0.,1.])
            rows.extend([[a[j]+(b[j]-a[j])*t for j in range(3)] for t in values[:-1]])
        dense.append(rows)
    support=sampler.sample([p[:2] for ring in dense for p in ring])
    if not np.isfinite(support).all():raise ValueError('Footprint leaves rendered land coverage')
    base=float(support.min())
    if support.max()>base+min(p[2] for ring in dense for p in ring)-.2:raise ValueError('Terrain variation exceeds structure height')
    walls=[];offset=0
    for rows in dense:
        walls.append([[x,y,base+minimum if minimum else float(support[offset+i])-.08,base+h] for i,(x,y,h) in enumerate(rows)])
        offset+=len(rows)
    palette=[[.48,.43,.34],[.34,.38,.36],[.53,.52,.46],[.32,.18,.12],[.20,.23,.25],[.43,.36,.26]]
    variant=int(hashlib.sha256(record['id'].encode()).hexdigest()[:8],16)
    tint=colour(tags.get('building:colour')) or palette[variant%len(palette)]
    roof_colour=colour(tags.get('roof:colour')) or [[.09,.10,.11],[.16,.13,.11],[.19,.20,.18]][variant%3]
    roofs=[[x,y,base+z] for x,y,z in roof['vertices']]
    underside=[]
    if minimum:
        for tri in shapely.constrained_delaunay_triangles(polygon).geoms:
            underside.extend([[x,y,base+minimum] for x,y in list(orient(tri,1).exterior.coords)[:3][::-1]])
    result={'id':record['id'],'parent_id':record.get('parent_id'),'is_part':record['part'],'height_m':height,'min_height_m':minimum,'height_source':source,'base_m':base,'roof_shape':roof['shape'],'wall_rings':walls,'roof_vertices':roofs,'roof_triangles':roof['triangles'],'underside_vertices':underside,'wall_colour':tint,'roof_colour':roof_colour,'floor_height_m':height/building['height_inference']['prior_storeys'] if building.get('height_inference',{}).get('generator')=='building_height_prior_v1' else height/max(1,round(levels)) if 1<=levels<=150 else 3.1,'bay_width_m':2.8 if height<12 else 3.2}

    if building_prior is not None:
        result['building_diversity_generation']={'version':1,'seed':building_prior.seed,'mapped_core_support_sha256':building_prior.corpus_sha256,'height_inference':building.get('height_inference'),'roof_source':roof.get('source'),'roof_requested_shape':roof.get('requested_shape'),'roof_fallback_reason':roof.get('fallback_reason')}
    return result


def structure(record,polygon,sampler,building_prior=None):
    try:return _structure(record,polygon,sampler,building_prior)
    except ValueError as error:
        supported_fallbacks={'Terrain variation exceeds structure height','Roof eaves conflict with tagged minimum height','Mapped roof height conflicts with bounded total/wall height'}
        if building_prior is None or str(error) not in supported_fallbacks:raise
        # The unchanged legacy envelope must itself pass the same source and
        # terrain checks; otherwise the original refusal still propagates.
        baseline=_structure(record,polygon,sampler,None)
        baseline['building_diversity_generation']={'version':1,'seed':building_prior.seed,'mapped_core_support_sha256':building_prior.corpus_sha256,
            'geometry_unchanged_reason':str(error),'fallback_basis':'Legacy geometry from identical mapped source and actual terrain support; no new roof/height inference admitted.'}
        return baseline
