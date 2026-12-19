"""Inferred low woody cover on supported woodland and surrounding scrub.

Geographic candidates and source classifications are reproducible. Plant
identity, abundance and shade response are appearance priors, not observations.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.spatial import cKDTree
from context_features import ROOT,SurfaceSampler,digest
from ecology import ClimateSampler,CODES
from prepare_scene import local_point
from grade_roads import render_terrain
from rendered_terrain_height import RenderedHeight
import shapely


def sample(image,extent,points):
    """Conservative nearest classification; off-raster points are unsupported."""
    h,w=image.shape[:2]
    x=np.floor((points[...,0]-extent['west_m'])/(extent['east_m']-extent['west_m'])*w).astype(int)
    y=np.floor((extent['north_m']-points[...,1])/(extent['north_m']-extent['south_m'])*h).astype(int)
    valid=(x>=0)&(x<w)&(y>=0)&(y<h)
    result=image[np.clip(y,0,h-1),np.clip(x,0,w-1)].copy()
    result[~valid]=0
    return result


def profile(code,woodland):
    if code in (4,5,6,7):return .035 if woodland else .18,'arid_sparse_proxy'
    if code in (19,20,23,24,27,28,29,30):return .10 if woodland else .35,'cold_low_proxy'
    if code in (1,2,3):return .20 if woodland else .45,'warm_low_proxy'
    return .14 if woodland else .40,'mixed_low_proxy'


def form_weights(code,woodland):
    """Uncalibrated structural mix: small woody, larger woody, fern-like.

    Climate classes condition appearance, not botanical species occurrence.
    Keep polar/arid sites free of inferred ferns. Unknown climate is explicit.
    """
    if not woodland:return (.65,.35,0.) if code in (19,20,23,24,27,28,29,30) else (.35,.65,0.)
    if code in (29,30):return .90,.10,0.
    if code in (4,5,6,7):return .70,.30,0.
    if code in (19,20,23,24,27,28):return .55,.30,.15
    if code in (1,2):return .15,.35,.50
    if code in (3,8,9,10,11,12,13,17,18,21,22):return .35,.45,.20
    if code==0:return .50,.40,.10
    return .20,.40,.40


def choose_form(code,woodland,draw):
    weights=form_weights(code,woodland)
    if draw<weights[0]:return 'small_woody'
    if draw<weights[0]+weights[1]:return 'woody'
    return 'fern'


def candidate(gx,gy,epsg,seed=719):
    key=f'understory:{epsg}:{gx}:{gy}:{seed}'
    hashed=hashlib.sha256(key.encode()).digest()
    rng=random.Random(int.from_bytes(hashed[:8],'big'))
    return hashed.hex()[:16],rng


def root_footprints(catalog):
    """Compiled lowest 2% of each mesh, not the much wider leaf envelope."""
    result=[]
    for asset in catalog:
        path=Path(asset['uv_audit']+'.positions.f32')
        positions=np.fromfile(path,dtype='<f4').reshape(-1,3).astype(float)*.01
        if not np.isfinite(positions).all() or abs(np.ptp(positions[:,2])-asset['height_m'])>1e-5:
            raise ValueError('Understory compiled mesh bounds mismatch')
        roots=positions[positions[:,2]<=positions[:,2].min()+asset['height_m']*.02]
        result.append({'radius_m':float(np.linalg.norm(roots[:,:2],axis=1).max()),
                       'compiled_positions_sha256':digest(path),'root_vertices':len(roots)})
    return result


def stem_embed(relative_root_z,relative_ground_z,height):
    """Small downward fit; reject excessive burial instead of floating roots."""
    gaps=np.asarray(relative_root_z)-np.asarray(relative_ground_z)
    if not np.isfinite(gaps).all():return None
    embed=max(min(.03,height*.03),float(gaps.max())+.003)
    if embed>min(.15,height*.20) or float(gaps.min())-embed < -min(.22,height*.30):return None
    return embed


def fit_stems(items,catalog,scene,sampler,reasons):
    """Fit compiled low stems against both native and runtime core surfaces."""
    meshes=[]
    for asset in catalog:
        p=np.fromfile(asset['uv_audit']+'.positions.f32',dtype='<f4').reshape(-1,3).astype(float)*.01
        p[:,2]-=p[:,2].min();meshes.append(p[p[:,2]<=asset['height_m']*.02])
    surface=render_terrain(scene)
    native=RenderedHeight(surface,True);runtime=RenderedHeight(surface,False)
    accepted=[]
    for owner in ('core','context'):
        owned=[p for p in items if p['surface']==owner]
        for start in range(0,len(owned),2048):
            batch=owned[start:start+2048];vertices=[];lengths=[]
            for item in batch:
                p=meshes[item['variant']]*item['scale'];angle=math.radians(item['yaw_deg']);c,s=math.cos(angle),math.sin(angle)
                e,n=item['position_enu_m'][:2]
                vertices.append(np.column_stack((e+c*p[:,0]-s*p[:,1],n-s*p[:,0]-c*p[:,1],p[:,2])))
                lengths.append(len(p))
            if not batch:continue
            vertices=np.vstack(vertices);xy=np.array([p['position_enu_m'][:2] for p in batch])
            samplers=(native.height,runtime.height) if owner=='core' else (sampler.sample,)
            relative_ground=[fn(vertices[:,:2])-np.repeat(fn(xy),lengths) for fn in samplers]
            offset=0
            for item,count in zip(batch,lengths):
                end=offset+count;z=np.tile(vertices[offset:end,2],len(samplers))
                ground=np.concatenate([g[offset:end] for g in relative_ground]);offset=end
                embed=stem_embed(z,ground,item['height_m'])
                if embed is None:reasons['compiled_stem_fit']+=1;continue
                item['embed_m']=embed
                item['fitted_root_gap_range_m']=[float((z-ground-embed).min()),float((z-ground-embed).max())]
                accepted.append(item)
    return accepted


def pack_instance(item):
    """Compact v3 row; terrain fitting is completed before serialization."""
    return [item['id'],*item['position_enu_m'],item['variant'],item['scale'],item['yaw_deg'],
            item['wind_phase'],item['embed_m'],0 if item['surface']=='core' else 1]


def prepare(original,spacing=3.,limit=50000,dense=False):
    if not math.isfinite(spacing) or not 2<=spacing<=8:raise ValueError('Understory spacing must be 2–8 m')
    if not isinstance(limit,int) or not 1<=limit<=(300000 if dense else 50000):raise ValueError('Understory instance limit outside bounded mode')
    scene=copy.deepcopy(original);context=scene.get('surroundings',{});features=context.get('features',{})
    ground=features.get('ground_materials')
    if not ground:return scene
    def read_image(spec):
        path=ROOT/spec['file']
        if digest(path)!=spec['sha256']:raise ValueError('Understory raster hash mismatch')
        return np.asarray(Image.open(path))
    if digest(ROOT/features['file'])!=features['sha256']:raise ValueError('Understory feature hash mismatch')
    data=json.loads((ROOT/features['file']).read_bytes());cover=data['source']['landcover']
    classes=read_image({'file':cover['file'],'sha256':cover['source']['sha256']})
    base=read_image(ground['masks']['base']);natural=read_image(ground['masks']['natural'])
    core=scene['ground_materials'];core_base=read_image({'file':core['mask_file'],'sha256':core['mask_sha256']})
    ns=core.get('natural_surfaces');core_natural=read_image({'file':ns['mask_file'],'sha256':ns['sha256']}) if ns else np.zeros_like(core_base)
    catalog_path=ROOT/'data/assets/understory_catalog.json';catalog=json.loads(catalog_path.read_bytes())
    if len(catalog)!=12 or any(row['license']!='CC0-1.0' for row in catalog):raise ValueError('Unsupported understory shape catalog')
    roots=root_footprints(catalog)
    bounds=np.array(context['core_bounds_m']);extent=ground['extent_m']
    radius=min(features['radius_m'],max(map(abs,bounds))+400)
    if dense:radius=min(radius,1300) # Keep the 2 m candidate lattice below 1.8 million cells.
    lat,lon=scene['origin']['latitude'],scene['origin']['longitude'];zone=min(60,math.floor((lon+180)/6)+1);epsg=(32600 if lat>=0 else 32700)+zone
    to_utm=Transformer.from_crs(4326,epsg,always_xy=True);to_geo=Transformer.from_crs(epsg,4326,always_xy=True)
    cx,cy=to_utm.transform(lon,lat)
    climate=ClimateSampler(scene['ecology']) if scene.get('ecology') else None
    trees=data['trees']+scene.get('vegetation',{}).get('instances',[])
    tree_points=[t['position'][:2] for t in trees]
    # forest floor v1 (tools/prepare_forest_floor_v1.py): rendered canopy trunks for clearance, crown cover (light) and
    # moss / humidity potential over the core class extent. Absent: the v2/v3 behaviour is unchanged.
    ffv=scene.get('forest_floor_v1');ffm=None
    if ffv:
        import prepare_forest_floor_v1 as FF
        if digest(ROOT/ffv['mask']['file'])!=ffv['mask']['sha256']:raise ValueError('Forest floor v1 mask hash mismatch')
        ffm=np.asarray(Image.open(ROOT/ffv['mask']['file'])).astype(np.float32)/255.;ffext=ffv['extent_m']
        tree_points+=[list(p) for p in FF.trees(scene,ffext)[:,:2]]
    tree_index=cKDTree(tree_points) if tree_points else None
    existing=scene.get('shrubs',{}).get('instances',[])
    shrubs_index=cKDTree([p['position_enu_m'][:2] for p in existing]) if existing else None
    shrubs_max=max((p['footprint_radius_m'] for p in existing),default=0)
    deadwood=shapely.STRtree([shapely.Polygon(p['footprint_enu_m']) for p in scene.get('deadwood',{}).get('instances',[])])
    selected=[];reasons=Counter()
    # Classification first on a bounded geographic lattice; no dense JSON grid.
    candidates=[];coordinates=[]
    for gx in range(math.floor((cx-radius-10)/spacing),math.ceil((cx+radius+10)/spacing)):
        for gy in range(math.floor((cy-radius-10)/spacing),math.ceil((cy+radius+10)/spacing)):
            identity,rng=candidate(gx,gy,epsg)
            ux=(gx+.5+rng.uniform(-.3,.3))*spacing;uy=(gy+.5+rng.uniform(-.3,.3))*spacing
            candidates.append((gx,gy,identity));coordinates.append((ux,uy))
    if len(candidates)>1800000:raise ValueError('Understory candidate budget exceeded')
    longitude,latitude=to_geo.transform(*np.asarray(coordinates).T)
    points=np.asarray([local_point(y,x,lat,lon)[:2] for x,y in zip(longitude,latitude)])
    cover_values=sample(classes,cover,points)
    inside=((points>=bounds[:2])&(points<=bounds[2:])).all(axis=1)
    eligible=(np.abs(points).max(axis=1)<radius)&((cover_values==10)|((cover_values==20)&~inside))
    ids=np.flatnonzero(eligible)
    for i in ids:
        gx,gy,identity=candidates[i];_,rng=candidate(gx,gy,epsg);rng.uniform(-.3,.3);rng.uniform(-.3,.3)
        code,evidence=climate.at(float(longitude[i]),float(latitude[i])) if climate else (0,'unresolved')
        woodland=cover_values[i]==10;keep,model=profile(code,woodland)
        if dense and woodland:
            keep=min(.8,keep*(4. if ffm is not None else 2.5))  # forest floor v1: light-modulated below, so the base can be higher
            model+=':dense_near_view_prior'
        # Stable 24 m patches make inferred cover uneven rather than a carpet.
        _,patch_rng=candidate(math.floor(coordinates[i][0]/24),math.floor(coordinates[i][1]/24),epsg,seed=720)
        keep*=.3+1.4*patch_rng.random()
        ffs=sample(ffm,ffext,points[i][None,:])[0] if ffm is not None else None
        if ffs is not None and ffs.any():
            # Light: denser in gaps and along edges (more light reaches the floor), sparse under closed canopy.
            keep*=1.7-1.15*float(ffs[2])
        if rng.random()>keep:reasons['inferred_density_gaps']+=1;continue
        # Independent form stream keeps density and geographic candidates stable.
        _,form_rng=candidate(gx,gy,epsg,seed=721)
        form=choose_form(code,woodland,form_rng.random())
        if ffs is not None and woodland and form!='fern' and code not in (4,5,6,7,29,30) and form_rng.random()<max(0.,float(ffs[1])-.45)*.9:
            form='fern'  # moist shaded floor (forest floor v1 moss potential): ferns replace part of the woody forms
        variant=rng.randrange(4)+{'woody':0,'small_woody':4,'fern':8}[form];asset=catalog[variant]
        scale=rng.uniform(.8,1.35)*(.7 if form=='woody' and code in (19,20,23,24,27,28,29,30) else 1.)
        if dense and form=='fern' and code not in (19,20,23,24,27,28,29,30):
            scale*=2.0
        footprint=asset['footprint_radius_m']*scale+.05
        point=points[i]
        if tree_index and tree_index.query(point)[0]<footprint+1.2:reasons['tree_base_clearance']+=1;continue
        if shrubs_index and shrubs_index.query(point)[0]<footprint+shrubs_max:reasons['existing_shrub_clearance']+=1;continue
        if len(deadwood.query(shapely.Point(point).buffer(footprint),predicate='intersects')):reasons['fallen_log_clearance']+=1;continue
        selected.append({'id':'understory_'+identity,'position_enu_m':[float(point[0]),float(point[1]),0.],
            'variant':variant,'scale':scale,'height_m':asset['height_m']*scale,'footprint_radius_m':footprint,
            'yaw_deg':rng.uniform(0,360),'wind_phase':rng.random(),'surface':'core' if inside[i] else 'context',
            'evidence':'worldcover_10_woodland_prior' if woodland else 'worldcover_20_scrub_prior',
            'climate_class':CODES[code],'climate_evidence':evidence,'profile':model,'form':form})
    offsets=np.vstack([[0,0],np.column_stack((np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)))])
    sampler=SurfaceSampler(scene);instances=[]
    for start in range(0,len(selected),4096):
        items=selected[start:start+4096];xy=np.array([p['position_enu_m'][:2] for p in items]);r=np.array([p['footprint_radius_m'] for p in items])
        probes=xy[:,None,:]+offsets[None,:,:]*r[:,None,None]
        in_core=((probes>=bounds[:2])&(probes<=bounds[2:])).all(axis=2)
        core_rows=np.array([p['surface']=='core' for p in items])
        same_owner=np.where(core_rows,in_core.all(axis=1),~in_core.any(axis=1))
        b=sample(base,extent,probes);n=sample(natural,extent,probes)
        b[core_rows]=sample(core_base,core['extent_m'],probes[core_rows]);n[core_rows]=sample(core_natural,core['extent_m'],probes[core_rows])
        supported=(b[:,:,1]>=230).all(axis=1)&(n[:,:,:2].astype(int).sum(axis=2)<=25).all(axis=1)
        classes_at_probes=sample(classes,cover,probes)
        cover_ok=np.isin(classes_at_probes,[10,20]).all(axis=1)
        z=sampler.sample(probes.reshape(-1,2)).reshape(len(items),9)
        relief=np.ptp(z,axis=1)
        root_r=np.array([roots[p['variant']]['radius_m']*p['scale']+.005 for p in items])
        root_probes=xy[:,None,:]+offsets[None,:,:]*root_r[:,None,None]
        root_z=sampler.sample(root_probes.reshape(-1,2)).reshape(len(items),9)
        root_relief=np.ptp(root_z,axis=1)
        for j,item in enumerate(items):
            if not same_owner[j]:reasons['core_interface']+=1;continue
            if not supported[j] or not cover_ok[j]:reasons['unsupported_ground_or_natural_cover']+=1;continue
            if not np.isfinite(z[j]).all():reasons['missing_display_land']+=1;continue
            # Constrain the actual woody base separately from the leaf spread.
            # A tiny upright stem can fit a slope that a flat grass patch cannot.
            if not np.isfinite(root_z[j]).all() or root_relief[j]>min(.30,item['height_m']*.4):
                reasons['root_relief']+=1;continue
            if relief[j]>item['footprint_radius_m']*1.4:reasons['steep_crown_envelope']+=1;continue
            item['position_enu_m'][2]=float(z[j,0]);item['footprint_relief_m']=float(relief[j])
            item['root_support_radius_m']=float(root_r[j]);item['root_relief_m']=float(root_relief[j]);instances.append(item)
    instances=fit_stems(instances,catalog,scene,sampler,reasons)
    if len(instances)>limit:
        # Independent ID score, recorded budget thinning; no order-dependent cut.
        # forest floor v1: the core (where cameras stand) keeps its plants; the context ring is thinned first
        instances.sort(key=lambda p:(ffm is not None and p['surface']!='core',hashlib.sha256(('budget:'+p['id']).encode()).digest()))
        reasons['instance_budget_thinning']=len(instances)-limit;instances=instances[:limit]
    instances.sort(key=lambda p:p['id'])
    version=3 if dense else 2
    layer={'schema_version':version,'instances':[pack_instance(p) for p in instances] if dense else instances,'radius_m':radius,'seed':719,'spacing_m':spacing,
        'rejections':dict(reasons),'counts':dict(Counter(p['evidence'] for p in instances)),
        'form_counts':dict(Counter(p['form'] for p in instances)),
        'root_fit':'Lowest 2% of compiled vertices, upright yaw/scale; bounded downward fit against both rendered core grids or actual context triangles. At most 15 cm / 20% height offset and 22 cm / 30% height lower-stem burial.',
        'asset_catalog_sha256':digest(catalog_path),'source_features_sha256':features['sha256'],
        'source_land_mesh_sha256':context['meshes']['land']['sha256'],'source_context_base_sha256':ground['masks']['base']['sha256'],
        'source_context_natural_sha256':ground['masks']['natural']['sha256'],'source_core_base_sha256':core['mask_sha256'],
        'source_core_natural_sha256':ns['sha256'] if ns else None,'source_landcover_sha256':cover['source']['sha256'],
        'generator_sha256':digest(__file__),'climate_source':scene.get('ecology'),'root_footprints':roots,
        'scope':'Inferred low woody appearance in woodland plus surrounding scrub; no new collision or simulated targets.',
        'limitations':['Three reusable CC0 plant families, not surveyed species or regional botanical reconstruction. Climate-conditioned form weights are uncalibrated appearance priors.',
            'Woodland does not measure understory abundance; climate-scaled density and 24 m patchiness are visual priors, not measured shade or succession.',
            'Nine leaf-envelope coverage/slope probes plus nine actual-base-footprint terrain probes and conservative trunk clearance limit obvious intersections; they do not prove contact at every deformed vertex.',
            'Core anchors are recomputed on the actual native/runtime terrain at load. Context anchors retain verified display-triangle heights.',
            'No inferred cover on cropland, urban unknown ground, bare rock, snow, water or unsupported land; existing core scrub remains in its original layer.']}
    if dense:
        layer['packed_columns']=['id','east_m','north_m','up_m','variant','scale','yaw_deg','wind_phase','embed_m','surface_0_core_1_context']
        layer['streaming']={'radius_m':180,'selection_step_m':16,'max_active_instances':20000}
        layer['limitations'].append('Schema 3 increases inferred woodland density and warm/mild fern scale. These are appearance priors, not measured abundance or species. Preparation is bounded to a 1300 m square half-width. Runtime loads nearby candidates with a fixed 20000-instance cap; distant understory is omitted.')
    payload=json.dumps(layer,separators=(',',':')).encode();sha=hashlib.sha256(payload).hexdigest()
    if len(payload)>48*1024**2:raise ValueError('Understory payload exceeds 48 MiB')
    path=ROOT/'data/surroundings'/('understory_'+sha[:20]+'.json');path.write_bytes(payload)
    features['understory']={'schema_version':version,'file':path.relative_to(ROOT).as_posix(),'sha256':sha,'bytes':len(payload),'instances':len(instances)}
    return scene


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);p.add_argument('--dense',action='store_true');a=p.parse_args()
    scene=prepare(json.loads(a.scene.read_bytes()),spacing=2 if a.dense else 3,limit=300000 if a.dense else 50000,dense=a.dense);target=a.output or a.scene;tmp=target.with_suffix('.understory.tmp')
    tmp.write_text(json.dumps(scene,separators=(',',':')));tmp.replace(target)
    print(json.dumps(scene.get('surroundings',{}).get('features',{}).get('understory',{})))
