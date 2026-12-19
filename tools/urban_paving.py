"""Original MIT evidence-first urban paving preparation.

Mapped surfaces and explicitly labelled surface-parking priors only. Aerial
brightness never establishes paving. Existing terrain/mask bytes are immutable.
"""
import argparse
import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.parse

import numpy as np
from PIL import Image
import shapely
from shapely.geometry import Polygon, LineString, box
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.ndimage import gaussian_filter

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').is_file())
MAX_PIXELS = 4_000_000
MAX_FEATURE_AREA_M2 = 50_000
CHANNELS = {'r': 'concrete', 'g': 'asphalt', 'b': 'reserved_zero', 'a': 'assigned_coverage'}
COVERAGE_POLICY = 'remaining_unknown_fraction_compatible_footways_v3'


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def paving_query(bbox):
    """One source query may cover core and near-context masks in the same datum."""
    return (f'[out:json][timeout:40];(nwr["amenity"="parking"]({bbox});'
            f'way["surface"]({bbox});relation["surface"]({bbox});way["highway"]({bbox});'
            f'way["building"]({bbox});relation["building"]({bbox});'
            f'way["natural"~"^(water|wood|scrub|wetland)$"]({bbox});'
            f'relation["natural"~"^(water|wood|scrub|wetland)$"]({bbox}););out geom;')


def _non_ground(tags):
    if tags.get('building', 'no') != 'no' or tags.get('building:part', 'no') != 'no': return True
    if tags.get('indoor', 'no') != 'no' or tags.get('covered', 'no') != 'no': return True
    if tags.get('bridge', 'no') != 'no' or tags.get('tunnel', 'no') != 'no': return True
    if tags.get('location') in ('underground', 'roof', 'rooftop', 'overground', 'bridge', 'underwater', 'indoor'): return True
    if tags.get('man_made') == 'bridge': return True
    if tags.get('parking') in ('underground', 'multi-storey', 'rooftop', 'garage_boxes'): return True
    for key in ('layer', 'level'):
        if key in tags:
            try:
                if float(tags[key]) != 0: return True
            except (ValueError, TypeError): return True
    return False


def material_decision(tags, allow_parking_prior=True, allow_unspecified_parking=False, allow_mapped_proxy=False):
    """Surface=paved is a material proxy, not proof that concrete was surveyed."""
    if _non_ground(tags): return None, 'non_ground_or_covered'
    if tags.get('natural') in ('water', 'wood', 'scrub', 'wetland', 'beach', 'sand'): return None, 'natural_conflict'
    # Closed linear highway loops are still lines unless explicitly mapped as
    # an area or independently designated parking/pitch/square ground.
    area_context = (tags.get('area')=='yes' or 'area:highway' in tags or tags.get('type')=='multipolygon'
                    or tags.get('amenity')=='parking' or tags.get('leisure')=='pitch' or tags.get('place')=='square')
    if 'highway' in tags and not area_context: return None, 'linear_highway_not_an_area'
    surface = tags.get('surface', '')
    context = (tags.get('amenity') == 'parking' or tags.get('highway') in ('service', 'footway', 'pedestrian', 'path')
               or 'area:highway' in tags or tags.get('service') in ('driveway', 'parking_aisle')
               or tags.get('leisure') == 'pitch' or tags.get('place') == 'square')
    if not context: return None, 'no_explicit_ground_use_context'
    if surface == 'asphalt': return 'asphalt', 'mapped_surface_asphalt'
    if surface in ('concrete', 'concrete:plates', 'concrete:lanes'): return 'concrete', 'mapped_surface_concrete'
    if surface == 'paved': return 'asphalt' if tags.get('amenity') == 'parking' else 'concrete', 'generic_paved_material_proxy'
    if allow_mapped_proxy and surface in ('paving_stones','bricks'):
        from mapped_ground_surfaces import decision
        assignment,basis=decision(tags)
        if assignment==('concrete',255):return 'concrete',basis
    if surface: return None, 'unsupported_or_unpaved_surface'
    if allow_parking_prior and tags.get('amenity') == 'parking':
        if tags.get('parking') in ('surface', 'street_side', 'layby'):
            return 'asphalt', 'mapped_ground_parking_asphalt_appearance_prior'
        if allow_unspecified_parking and 'parking' not in tags:
            return 'asphalt', 'parking_ground_level_and_asphalt_appearance_prior'
    return None, 'surface_unspecified_without_permitted_prior'


def _join_rings(lines):
    """Join exact source endpoints; refuse branches/gaps instead of repairing."""
    remaining = [list(line) for line in lines]
    rings = []
    while remaining:
        chain = remaining.pop(0)
        while chain[-1] != chain[0]:
            hits = [(i, line[0] == chain[-1]) for i, line in enumerate(remaining)
                    if line[0] == chain[-1] or line[-1] == chain[-1]]
            if len(hits) != 1: raise ValueError('Open or branched source ring')
            i, forward = hits[0]; line = remaining.pop(i)
            chain.extend((line if forward else list(reversed(line)))[1:])
        p = Polygon(chain)
        if len(chain) < 4 or not p.is_valid or p.area <= 0: raise ValueError('Invalid source ring')
        rings.append(chain)
    return rings


def _regions(element, ways, latitude, longitude):
    from prepare_scene import local_point
    def geometry(record):
        points = record.get('geometry', [])
        if not 2 <= len(points) <= 100_000: raise ValueError('Missing/oversized member geometry')
        result = []
        for point in points:
            lat, lon = float(point['lat']), float(point['lon'])
            if not math.isfinite(lat+lon) or not -85 <= lat <= 85 or not -180 <= lon <= 180:
                raise ValueError('Nonfinite/out-of-range source coordinate')
            result.append(tuple(local_point(lat, lon, latitude, longitude, digits=None)[:2]))
        return result
    outer, inner = [], []
    if element['type'] == 'way':
        outer = _join_rings([geometry(element)])
    elif element['type'] == 'relation' and element.get('tags', {}).get('type') == 'multipolygon':
        lines = {'outer': [], 'inner': []}
        for member in element.get('members', []):
            role = member.get('role', '')
            if member.get('type') != 'way' or role not in ('outer', 'inner', ''):
                raise ValueError('Unsupported multipolygon member/role')
            record = member if member.get('geometry') else ways.get(int(member['ref']), {})
            lines[role or 'outer'].append(geometry(record))
        if not lines['outer']: raise ValueError('Multipolygon lacks exterior')
        outer = _join_rings(lines['outer']); inner = _join_rings(lines['inner'])
    else: raise ValueError('Only closed ways/multipolygons represent areas')
    outers = [Polygon(ring) for ring in outer]; holes = [[] for _ in outer]
    for ring in inner:
        p = Polygon(ring); owners = [i for i, exterior in enumerate(outers) if exterior.contains(p)]
        if len(owners) != 1: raise ValueError('Hole not contained in exactly one exterior')
        holes[owners[0]].append(ring)
    regions = []
    for exterior, voids in zip(outer, holes):
        p = Polygon(exterior, voids)
        if not p.is_valid: raise ValueError('Crossing/overlapping source rings')
        regions.append({'exterior': [list(x) for x in exterior], 'holes': [[list(x) for x in ring] for ring in voids]})
    if not shapely.union_all([Polygon(r['exterior'], r['holes']) for r in regions]).is_valid:
        raise ValueError('Invalid source multipolygon union')
    return regions


def retain_ground_surface_areas(raw, latitude, longitude, source=None):
    """Retain full tags/IDs/holes, including held candidates for explicit audit."""
    elements = raw.get('elements', [])
    if len(elements) > 200_000: raise ValueError('Too many bounded OSM source records')
    if raw.get('remark'): raise ValueError('Incomplete source response: '+str(raw['remark']))
    ways = {int(x['id']): x for x in elements if x.get('type') == 'way'}
    areas, exclusions, highways, unsupported = [], [], [], {}
    for element in sorted(elements, key=lambda x: (x.get('type', ''), int(x.get('id', 0)))):
        tags = element.get('tags', {})
        if element.get('type') not in ('way', 'relation'): continue
        if element['type']=='way' and 'highway' in tags and tags.get('area')!='yes' and not _non_ground(tags):
            from prepare_scene import local_point, number
            geometry=element.get('geometry',[])
            if 2<=len(geometry)<=100_000:
                points=[local_point(float(p['lat']),float(p['lon']),latitude,longitude,digits=None)[:2] for p in geometry]
                if not np.isfinite(points).all(): raise ValueError('Nonfinite fresh highway geometry')
                width=number(tags.get('width'),0)
                prior=2.0 if tags['highway'] in ('footway','path','cycleway','steps') else 12.0
                highways.append({'id':f"osm_way_{int(element['id'])}",'tags':dict(tags),'points':points,
                                 'exclusion_width_m':width if 0<width<=40 else prior,
                                 'width_basis':'explicit_osm_width' if 0<width<=40 else 'conservative_exclusion_width_prior'})
        exclusion_kind = ('building' if tags.get('building', 'no') != 'no' or tags.get('building:part', 'no') != 'no'
                          else 'water' if tags.get('natural') == 'water' or 'water' in tags
                          else 'vegetation' if tags.get('natural') in ('wood', 'scrub', 'wetland') else None)
        candidate = 'surface' in tags or tags.get('amenity') == 'parking'
        if not candidate and not exclusion_kind: continue
        identifier = f"osm_{element['type']}_{int(element['id'])}"
        try: regions = _regions(element, ways, latitude, longitude)
        except (ValueError, KeyError, TypeError) as error:
            reason = str(error); unsupported[reason] = unsupported.get(reason, 0)+1
            continue
        row = {'id': identifier, 'source_type': element['type'], 'source_id': int(element['id']),
               'tags': dict(tags), 'regions': regions}
        if element['type'] == 'relation':
            row['members'] = [{k: m[k] for k in ('type', 'ref', 'role') if k in m} for m in element.get('members', [])]
        if exclusion_kind: exclusions.append(dict(row, exclusion_kind=exclusion_kind))
        if candidate: areas.append(row)
    return areas, {'schema_version': 1, 'source': source, 'unsupported': unsupported, 'exclusion_areas': exclusions, 'highway_exclusions':highways,
                   'coordinate_frame': 'same scene local east,north metres; WGS84 curvature at scene origin'}


def acquire_paving(scene, extent_m, output_dir, cache, endpoint='https://overpass-api.de/api/interpreter'):
    """Preserve one immutable raw response. No terrain or scene mutation."""
    from prepare_scene import local_point, from_xml
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    east_scale = local_point(lat, lon+1e-3, lat, lon, digits=None)[0]/1e-3
    north_scale = local_point(lat+1e-3, lon, lat, lon, digits=None)[1]/1e-3
    w,e,s,n = [float(extent_m[k]) for k in ('west_m','east_m','south_m','north_m')]
    if not all(map(math.isfinite,(w,e,s,n))) or not 0<e-w<=8000 or not 0<n-s<=8000 or (e-w)*(n-s)>32e6:
        raise ValueError('Paving source rectangle exceeds bounded8km/32km2 extent')
    bounds = [lat+s/north_scale,lon+w/east_scale,lat+n/north_scale,lon+e/east_scale]
    query = paving_query(','.join(map(str,bounds)))
    url = endpoint+'?'+urllib.parse.urlencode({'data':query})
    path, metadata = cache.fetch(url,max_bytes=32*1024**2)
    payload = path.read_bytes()
    raw = from_xml(payload) if payload.lstrip().startswith(b'<') else json.loads(payload)
    if raw.get('remark'): raise ValueError('Incomplete OSM response')
    out = Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    extension = '.xml' if payload.lstrip().startswith(b'<') else '.json'
    preserved = out/(digest(payload)+extension)
    if preserved.exists() and preserved.read_bytes()!=payload: raise ValueError('Immutable source collision')
    if not preserved.exists(): preserved.write_bytes(payload)
    source = {'provider':'OpenStreetMap contributors','license':'ODbL-1.0','attribution_url':'https://www.openstreetmap.org/copyright',
              'file':preserved.relative_to(ROOT).as_posix(),'sha256':digest(payload),'bytes':len(payload),'request_url':url,
              'query':query,'bbox_south_west_north_east':bounds,'extent_m':dict(extent_m),
              'origin':{'latitude':lat,'longitude':lon},
              'fetched_utc':datetime.datetime.fromtimestamp(metadata['fetched_unix_s'],datetime.timezone.utc).isoformat()}
    areas, evidence = retain_ground_surface_areas(raw,lat,lon,source)
    return {'ground_surface_areas':areas,'ground_surface_evidence':evidence}


def _extent(extent):
    w,e,s,n = [float(extent[k]) for k in ('west_m','east_m','south_m','north_m')]
    if not all(map(math.isfinite,(w,e,s,n))) or not w<e or not s<n: raise ValueError('Invalid paving grid extent')
    return w,e,s,n


def _image(root, file, expected_sha, width, height):
    path = (root/file).resolve()
    if not path.is_relative_to(root.resolve()) or path.stat().st_size>32*1024**2: raise ValueError('Mask path/size invalid')
    payload = path.read_bytes()
    if digest(payload)!=expected_sha: raise ValueError('Mask/source hash mismatch: '+str(file))
    with Image.open(io.BytesIO(payload)) as im:
        if im.size!=(width,height): raise ValueError('Mask dimensions mismatch')
        return np.asarray(im.convert('RGBA')).copy()


def _verify_retained_source(scene, root):
    evidence=scene.get('ground_surface_evidence',{});areas=scene.get('ground_surface_areas',[])
    if not areas:return
    source=evidence.get('source')
    if not isinstance(source,dict) or not source.get('file') or not source.get('sha256'):
        raise ValueError('Retained paving requires a preserved raw source receipt')
    path=(root/source['file']).resolve()
    if not path.is_relative_to(root) or path.stat().st_size>32*1024**2:raise ValueError('Paving source path/size invalid')
    payload=path.read_bytes()
    if digest(payload)!=source['sha256'] or source.get('bytes',len(payload))!=len(payload):raise ValueError('Paving raw source hash/size mismatch')
    from prepare_scene import from_xml
    raw=from_xml(payload) if payload.lstrip().startswith(b'<') else json.loads(payload)
    expected,audit=retain_ground_surface_areas(raw,scene['origin']['latitude'],scene['origin']['longitude'],source)
    if areas!=expected or evidence.get('exclusion_areas',[])!=audit['exclusion_areas'] or evidence.get('highway_exclusions',[])!=audit['highway_exclusions']:
        raise ValueError('Retained paving geometry/tags/exclusions differ from raw source')


def _raster(shapes, shape, transform):
    valid = [s for s in shapes if not s.is_empty]
    return rasterize([(s,1) for s in valid],out_shape=shape,transform=transform,fill=0,dtype='uint8')>0 if valid else np.zeros(shape,bool)


def _aligned_coverage(values, width, height):
    """Bilinear pixel-centre alignment, clamped like the mask sampler.

    Coverage channels only: forest G/B/A describe composition/habitat, rather
    than coverage. The coarser forest grid is intentionally not up-relabelled.
    """
    sh,sw=values.shape
    x=np.clip((np.arange(width)+.5)/width*sw-.5,0,sw-1)
    y=np.clip((np.arange(height)+.5)/height*sh-.5,0,sh-1)
    ix=np.floor(x).astype(int);iy=np.floor(y).astype(int);jx=np.minimum(ix+1,sw-1);jy=np.minimum(iy+1,sh-1)
    fx=x-ix;fy=y-iy
    top=values[iy[:,None],ix[None,:]]*(1-fx)+values[iy[:,None],jx[None,:]]*fx
    bottom=values[jy[:,None],ix[None,:]]*(1-fx)+values[jy[:,None],jx[None,:]]*fx
    return top*(1-fy[:,None])+bottom*fy[:,None]


def _regions_polygons(rows):
    return [Polygon(r['exterior'],r.get('holes',[])) for row in rows for r in row.get('regions',[])]


def _highway_exclusions(rows, candidate, shape, transform):
    """Only compatible named paving may share an unrendered footway footprint.

    Three grouped raster passes preserve intersecting incompatible highways;
    removing a global union wherever *any* footway matches would lose crossings.
    Actual submitted road/sidewalk geometry remains independently protected.
    """
    groups={'other':[],'concrete':[],'asphalt':[]};compatible=[]
    for row in rows:
        tags=row['tags'];surface=tags.get('surface');role='other'
        if tags.get('highway') in ('footway','pedestrian') and not _non_ground(tags):
            if surface in ('concrete','concrete:plates','concrete:lanes'):role='concrete'
            elif surface=='asphalt':role='asphalt'
        groups[role].append(LineString(row['points']).buffer(row['exclusion_width_m']/2+.5))
        if role!='other':compatible.append({'id':row['id'],'material':role,'surface':surface})
    other=_raster(groups['other'],shape,transform)
    concrete=_raster(groups['concrete'],shape,transform)
    asphalt=_raster(groups['asphalt'],shape,transform)
    matches=(concrete&(candidate==1))|(asphalt&(candidate==2))
    blocked=other|(concrete&(candidate!=1))|(asphalt&(candidate!=2))
    return blocked,{'policy':'Named concrete/asphalt linear footway/pedestrian surface must match selected paving class; actual submitted geometry and crossing incompatible highways stay protected.',
                    'source_features':compatible,'compatible_source_corridor_pixels':int(matches.sum()),
                    'exempted_from_fresh_highway_only_pixels':int(np.count_nonzero(matches&~blocked)),
                    'crossing_other_highway_still_blocked_pixels':int(np.count_nonzero(matches&other))}


def fraction_reference(base, natural, forest, urban):
    """CPU material-weight reference, not GPU radiometry or a new material law.

    Natural has the existing final priority. Forest suppresses urban admission
    inside the unknown remainder; its existing soil appearance is unchanged.
    Urban mask weights are NOT pre-multiplied by these available fractions.
    """
    base,natural,forest,urban=[np.clip(np.asarray(x,dtype=float),0,1) for x in (base,natural,forest,urban)]
    original_base=base*(1-natural);original_natural=natural
    original_unknown=(1-base)*(1-natural)
    urban_weight=original_unknown*(1-forest)*urban
    return original_base,original_natural,urban_weight,original_unknown-urban_weight


def classify(scene, *, root=ROOT, allow_parking_prior=True, allow_unspecified_parking=False):
    """Return RGBA+audit; never overwrite existing coverage, source or geometry."""
    from prepare_surface_mask import ground_exclusions, vegetation_proxy, sample_proxy
    from grade_roads import render_terrain
    from refine_terrain_surface import terrain_heights
    root = Path(root).resolve(); ground = scene['ground_materials']; w,h = int(ground['mask_width']),int(ground['mask_height'])
    _verify_retained_source(scene,root)
    if min(w,h)<1 or w*h>MAX_PIXELS: raise ValueError('Paving mask grid exceeds4M pixels')
    extent=ground['extent_m']; west,east,south,north=_extent(extent); transform=from_bounds(west,south,east,north,w,h)
    shape=(h,w); base=_image(root,ground['mask_file'],ground['mask_sha256'],w,h)
    receipts=[{'role':'base_surface_mask','file':ground['mask_file'],'sha256':ground['mask_sha256']}]
    # Assigned alpha remains protective even on old/v1 packs. Quantized RGB can
    # sum slightly above alpha, so use the conservative actual base fraction.
    base_fraction=np.minimum(255,np.maximum(base[:,:,3].astype(float),base[:,:,:3].astype(float).sum(axis=2)))/255
    natural_fraction=np.zeros(shape);forest_fraction=np.zeros(shape)
    masks={'existing_ground_coverage':base_fraction>=1}
    for key in ('natural_surfaces','forest_floor'):
        spec=ground.get(key)
        if not spec: continue
        if spec.get('extent_m',extent)!=extent: raise ValueError('Protected mask extent mismatch')
        sw,sh=int(spec['width']),int(spec['height'])
        if min(sw,sh)<1 or sw*sh>MAX_PIXELS:raise ValueError('Protected mask dimensions exceed bound')
        file=spec.get('mask_file',spec.get('file')); image=_image(root,file,spec['sha256'],sw,sh)
        values=image[:,:,0].astype(float)
        if key=='natural_surfaces':values+=image[:,:,1].astype(float)
        fraction=np.clip(_aligned_coverage(values,w,h)/255,0,1)
        if key=='natural_surfaces':natural_fraction=fraction
        else:forest_fraction=fraction
        masks[key]=fraction>=1
        receipts.append({'role':key,'file':file,'sha256':spec['sha256'],'width':sw,'height':sh,
                         'coverage_channels':'R' if key=='forest_floor' else 'R+G','resampling':'clamped_bilinear_pixel_centres_full_coverage_only_v3'})
    support=ground.get('display_support')
    if support:
        if support.get('extent_m',extent)!=extent:raise ValueError('Display support extent mismatch')
        sw,sh=int(support['width']),int(support['height'])
        if min(sw,sh)<1 or sw*sh>MAX_PIXELS:raise ValueError('Display support grid exceeds bound')
        image=_image(root,support['file'],support['sha256'],sw,sh)
        masks['unsupported_display_geometry']=_aligned_coverage(image[:,:,0].astype(float),w,h)<=0
        receipts.append({'role':'display_support','file':support['file'],'sha256':support['sha256'],'width':sw,'height':sh,
                         'resampling':'clamped_bilinear_pixel_centres_zero_is_unsupported'})
    # Cooked/context buildings may have measured courtyard rings; the shared
    # legacy helper drops those holes, so preserve them in this optional layer.
    obstacles=ground_exclusions(dict(scene,buildings=[]))
    for building in scene.get('buildings',[]):
        outer=np.asarray(building['footprint'])[:,:2]
        holes=[np.asarray(ring)[:,:2] for ring in building.get('footprint_holes',[])]
        polygon=Polygon(outer,holes)
        if not polygon.is_valid:raise ValueError('Invalid building exclusion rings')
        obstacles.append(polygon.buffer(.5))
    masks['mapped_scene_obstacles']=_raster(obstacles,shape,transform)
    # Fresh source exclusions also protect unmodelled/new roofs and water.
    evidence=scene.get('ground_surface_evidence',{})
    fresh=[]
    for row in evidence.get('exclusion_areas',[]):
        for p in _regions_polygons([row]):fresh.append(p.buffer(.75) if row['exclusion_kind']=='building' else p)
    masks['fresh_osm_building_water_vegetation']=_raster(fresh,shape,transform)
    # Existing renderer canopy/understory footprints remain protected even if
    # their old SurfaceMask did not classify them.
    vegetation=[]
    for row in scene.get('landcover',[]):
        tags=row.get('tags',{})
        if tags.get('natural') in ('wood','scrub','wetland','grassland') or tags.get('landuse') in ('forest','grass','meadow','flowerbed'):
            vegetation.append(Polygon(np.asarray(row['footprint'])[:,:2]))
    masks['mapped_vegetation']=_raster(vegetation,shape,transform)
    xs=west+(np.arange(w)+.5)/w*(east-west);ys=north-(np.arange(h)+.5)/h*(north-south)
    proxy=vegetation_proxy(scene)
    if proxy is not None:
        masks['nir_vegetation']=sample_proxy(proxy,xs,ys)>=.2
        receipts.append({'role':'vegetation_evidence','file':scene['vegetation_evidence']['file'],'sha256':scene['vegetation_evidence']['sha256']})
    candidate=np.zeros(shape,np.uint8); selected=[]; held=[]; footprint=box(west,south,east,north)
    mapped_proxy=False
    if scene.get('mapped_ground_surfaces') is not None:
        from mapped_ground_surfaces import enabled
        mapped_proxy=enabled(scene)
    # Exact mapped surfaces win over material priors; deterministic ID tie break.
    proposals=[]
    for row in scene.get('ground_surface_areas',[]):
        material,basis=material_decision(row['tags'],allow_parking_prior,allow_unspecified_parking,mapped_proxy)
        polys=_regions_polygons([row]); area=float(sum(p.area for p in polys))
        if any(not p.is_valid for p in polys): raise ValueError('Invalid retained source polygon')
        if material is None or area<=0 or area>MAX_FEATURE_AREA_M2:
            held.append({'id':row['id'],'reason':basis if material is None else 'feature_area_outside_0_to50000m2','area_m2':area});continue
        rank=0 if basis.startswith('mapped_surface_') else 1 if basis=='generic_paved_material_proxy' else 2
        proposals.append((rank,row['id'],row,material,basis,polys,area))
    for rank,identifier,row,material,basis,polys,area in sorted(proposals,reverse=True,key=lambda x:(x[0],x[1])):
        coverage=_raster([p.intersection(footprint) for p in polys],shape,transform)
        candidate[coverage]=1 if material=='concrete' else 2
        selected.append({'id':identifier,'material':material,'basis':basis,'tags':row['tags'],'regions':row['regions'],
                         'source_type':row['source_type'],'source_id':row['source_id'],'area_m2':area,'mapped_pixel_count':int(coverage.sum())})
    masks['fresh_osm_highways'],footway_audit=_highway_exclusions(evidence.get('highway_exclusions',[]),candidate,shape,transform)
    # Compute expensive physical evidence only at mapped candidates, not the world.
    iy,ix=np.nonzero(candidate)
    if len(ix):
        xy=np.column_stack((xs[ix],ys[iy])); terrain=render_terrain(scene)
        dx=(terrain_heights(terrain,xy+[.5,0])-terrain_heights(terrain,xy-[.5,0]))
        dy=(terrain_heights(terrain,xy+[0,.5])-terrain_heights(terrain,xy-[0,.5]))
        steep=np.zeros(shape,bool);steep[iy,ix]=(dx*dx+dy*dy)>.25**2;masks['slope_over25percent']=steep
        canopy=scene.get('canopy_evidence')
        if canopy and canopy.get('status')=='ready':
            from ecology import CanopySampler
            from prepare_scene import local_point
            sampler=CanopySampler(canopy); lat=scene['origin']['latitude'];lon=scene['origin']['longitude']
            sx=local_point(lat,lon+.001,lat,lon,digits=None)[0]/.001;sy=local_point(lat+.001,lon,lat,lon,digits=None)[1]/.001
            mx,my=sampler.transformer.transform(lon+xy[:,0]/sx,lat+xy[:,1]/sy);high=np.zeros(len(ix),bool)
            for tr,z,valid in sampler.tiles:
                a,b,c,d,e,f=tr
                if b or d or a<=0 or e>=0:raise ValueError('Unsupported canopy transform')
                cols=np.floor((mx-c)/a).astype(int);rows=np.floor((my-f)/e).astype(int);inside=(cols>=0)&(rows>=0)&(cols<z.shape[1])&(rows<z.shape[0]);take=np.nonzero(inside)[0]
                high[take]|=valid[rows[take],cols[take]] & (z[rows[take],cols[take]]>2)
            mask=np.zeros(shape,bool);mask[iy,ix]=high;masks['canopy_above2m']=mask
            receipts.extend({'role':'canopy','file':x['file'],'sha256':x['sha256']} for x in canopy['tiles'])
    blocked=np.logical_or.reduce(list(masks.values()))
    allowed=(candidate>0)&~blocked
    # Soften inside each exact source class only. Outside/hole/protected pixels
    # are hard-zero after filtering; no paving ever grows beyond source support.
    weights=[]
    for code in (1,2):
        raw=(candidate==code)&allowed
        weights.append(gaussian_filter(raw.astype(float),sigma=.5,mode='constant',truncate=2)*raw)
    rgba=np.zeros((h,w,4),np.uint8);rgba[:,:,0]=np.rint(weights[0]*255).astype(np.uint8);rgba[:,:,1]=np.rint(weights[1]*255).astype(np.uint8)
    rgba[:,:,3]=rgba[:,:,0]+rgba[:,:,1]
    if np.any(rgba[blocked]):raise ValueError('Internal paving exclusion failure')
    fractions=fraction_reference(base_fraction,natural_fraction,forest_fraction,rgba[:,:,3].astype(float)/255)
    closure=np.max(np.abs(sum(fractions)-1))
    audit={'schema_version':1,'source':evidence.get('source'),'selected':selected,'held':held,
           'coverage_policy':COVERAGE_POLICY,'compatible_footways':footway_audit,
           'fraction_accounting':{'mask_is_premultiplied_by_unknown':False,
               'base_fraction':'saturate(max(assigned_alpha,sum(base_RGB))); existing material contributions unchanged',
               'natural_fraction':'saturate(R+G), final existing priority',
               'forest_fraction':'R, suppresses urban only in remaining unknown; metadata G/B/A ignored',
               'urban_fraction':'mask_coverage * (1-base) * (1-natural) * (1-forest)',
               'partial_base_output_pixels':int(np.count_nonzero((rgba[:,:,3]>0)&(base_fraction>0)&(base_fraction<1))),
               'partial_natural_output_pixels':int(np.count_nonzero((rgba[:,:,3]>0)&(natural_fraction>0)&(natural_fraction<1))),
               'partial_forest_output_pixels':int(np.count_nonzero((rgba[:,:,3]>0)&(forest_fraction>0)&(forest_fraction<1))),
               'effective_urban_weight_sum_grid_pixels':float(fractions[2].sum()),
               'max_cpu_weight_closure_error':float(closure),
               'scope':'Pixel-centre CPU material-weight accounting; not actual per-pixel GPU sampled coverage or radiometric validation.'},
           'source_unsupported':evidence.get('unsupported',{}),'protected_inputs':receipts,
           'exclusions':{name:{'pixels':int(mask.sum()),'mapped_candidate_pixels':int(np.count_nonzero(mask&(candidate>0))),
                               'sha256_boolean_grid':digest(np.packbits(mask).tobytes())} for name,mask in masks.items()},
           'mapped_candidate_pixels':int(np.count_nonzero(candidate)),'output_pixels':int(np.count_nonzero(rgba[:,:,3])),
           'concrete_pixels':int(np.count_nonzero(rgba[:,:,0])),'asphalt_pixels':int(np.count_nonzero(rgba[:,:,1])),
           'rules':{'allow_parking_prior':allow_parking_prior,'allow_unspecified_parking':allow_unspecified_parking,'slope_max':.25,'canopy_exclude_above_m':2,'nir_support_exclude_at':.2,'smoothing_sigma_pixels':.5,'max_feature_area_m2':MAX_FEATURE_AREA_M2},
           'limits':['Mapped explicit paved surfaces or labelled ground-level parking material priors only; not measured albedo or current pavement survey.',
                     'No image-only paving inference. Ambiguous parking subtype is held by default. Missing vegetation/canopy evidence is explicitly recorded.',
                     'Partial existing coverage is preserved by unchanged shader fractions; supported paving may fill only remaining unknown. Full natural/forest/base and strong vegetation/obstacle exclusions remain.',
                     'Ambiguous roof/canopy footprints remain excluded; layer and total height do not prove ground clearance.',
                     'Mask does not alter source imagery, existing ground/natural/forest masks, terrain geometry, road materials or traffic contact.']}
    return rgba,audit


def prepare(scene, output_dir, *, root=ROOT, allow_parking_prior=True, allow_unspecified_parking=False):
    """Return optional child plus audit. Empty coverage deliberately has no child."""
    root=Path(root).resolve();out=Path(output_dir).resolve()
    if not out.is_relative_to(root):raise ValueError('Paving products must remain inside project')
    out.mkdir(parents=True,exist_ok=True)
    rgba,audit=classify(scene,root=root,allow_parking_prior=allow_parking_prior,allow_unspecified_parking=allow_unspecified_parking)
    if not audit['output_pixels']:
        audit['empty_reason']='No eligible mapped paving remains after protected surface/obstacle/vegetation/slope exclusions'
        return None,audit
    payload=io.BytesIO();Image.fromarray(rgba).save(payload,format='PNG');binary=payload.getvalue();path=out/('urban_paving_'+digest(binary)[:20]+'.png')
    if path.exists() and path.read_bytes()!=binary:raise ValueError('Immutable paving product collision')
    if not path.exists():path.write_bytes(binary)
    audit_bytes=(json.dumps(audit,sort_keys=True,indent=2)+'\n').encode();proof=out/('urban_paving_evidence_'+digest(audit_bytes)[:20]+'.json')
    if proof.exists() and proof.read_bytes()!=audit_bytes:raise ValueError('Immutable evidence collision')
    if not proof.exists():proof.write_bytes(audit_bytes)
    ground=scene['ground_materials'];child={'schema_version':1,'enabled':True,'mask_file':path.relative_to(root).as_posix(),'sha256':digest(binary),
          'width':ground['mask_width'],'height':ground['mask_height'],'extent_m':dict(ground['extent_m']),'channels':dict(CHANNELS),
          'source':audit['source'],'evidence':{'file':proof.relative_to(root).as_posix(),'sha256':digest(audit_bytes)},
          'counts':{key:audit[key] for key in ('mapped_candidate_pixels','output_pixels','concrete_pixels','asphalt_pixels')},
          'coverage_policy':COVERAGE_POLICY,'generator_sha256':digest(Path(__file__).read_bytes()),'limitations':audit['limits']}
    return child,audit


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--output-scene',type=Path,required=True);p.add_argument('--allow-unspecified-parking',action='store_true');args=p.parse_args()
    if args.output_scene.exists():raise ValueError('Preserve previous scene output')
    scene=json.loads(args.scene.read_text());child,audit=prepare(scene,args.output_dir,allow_unspecified_parking=args.allow_unspecified_parking)
    if child:scene['ground_materials']['urban_paving']=child
    else:scene['ground_materials'].pop('urban_paving',None)
    args.output_scene.parent.mkdir(parents=True,exist_ok=True);args.output_scene.write_text(json.dumps(scene,separators=(',',':')))
    print(json.dumps({'output':str(args.output_scene),'urban_paving':child,'audit_counts':{k:v for k,v in audit.items() if k.endswith('pixels')}}))


if __name__=='__main__': main()
