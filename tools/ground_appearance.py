"""Original MIT. Generated residual built-up appearance, never a ground class.

WorldCover context and matching observations gate a visual prior. No source,
physical vegetation mask, terrain, actor or measured material label is edited.
"""
import hashlib,json,math,os
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter,maximum_filter
import shapely
from ground_albedo import ROOT,LUMA,linear,sample,scan_contracts,source_references

MODEL='scan_anchored_urban_appearance_v2'
def need(ok,message):
    if not ok:raise ValueError(message)
def path(name):
    p=Path(os.path.abspath(name if Path(name).is_absolute() else ROOT/name))
    need(p.is_relative_to(ROOT),'Appearance path leaves project');return p
def receipt(name,expected=None,limit=256*1024**2):
    p=path(name);need(p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized appearance source: '+str(name))
    b=p.read_bytes();h=hashlib.sha256(b).hexdigest();need(expected is None or h==expected,'Appearance source SHA changed: '+str(name))
    return dict(file=p.relative_to(ROOT).as_posix(),sha256=h,bytes=len(b))
def checked(name,h):receipt(name,h);return path(name)
def canonical(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def categorical(image,extent,points):
    h,w=image.shape[:2];q=np.asarray(points)
    x=np.floor((q[:,0]-extent['west_m'])/(extent['east_m']-extent['west_m'])*w).astype(int)
    y=np.floor((extent['north_m']-q[:,1])/(extent['north_m']-extent['south_m'])*h).astype(int)
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)
    return image[np.clip(y,0,h-1),np.clip(x,0,w-1)],inside
def scan_prior():
    stats=json.loads((ROOT/'data/assets/surfaces/palette_stats.json').read_bytes());palette=json.loads((ROOT/'data/assets/surfaces/provenance.json').read_bytes())
    means={}
    for role in ('concrete','asphalt'):
        r=palette['materials'][role]['files']['color'];receipt(r['path'],r['sha256']);need(stats['materials'][role]['sha256']==r['sha256'],'Scan mean input differs')
        means[role]=float(np.asarray(stats['materials'][role]['mean_linear_rgb'])@LUMA)
    detail=palette['materials']['concrete'];textures={k:receipt(r['path'],r['sha256']) for k,r in detail['files'].items()}
    return dict(anchor_luminance=math.sqrt(means['concrete']*means['asphalt']),luminance_bounds=[.035,.28],detail_role='concrete',detail_mean_luminance=means['concrete'],detail_dimensions_m=detail['dimensions_m'],textures=textures,
        interpretation='Generated neutral mineral appearance mixture, not observed concrete/asphalt or calibrated reflectance.',license='CC0-1.0')
def remap(rgb,profile,confidence,normalization=1.,micro=0.,detail_luminance_ratio=1.):
    c=np.asarray(rgb,dtype=float);need(c.shape[-1]==3 and np.isfinite(c).all() and (c>=0).all(),'Nonnegative finite RGB required')
    need(0<=normalization<=1 and 0<=micro<=1,'Appearance strengths outside [0,1]')
    a=np.clip(np.asarray(confidence),0,1);l=c@LUMA;r=profile['reference_luminance'];p=profile['prior'];lo,hi=p['luminance_bounds']
    target=np.minimum(l,np.clip(p['anchor_luminance']*np.sqrt(np.clip(l/max(r,1e-6),.25,4)),lo,hi))
    base=l+(target-l)*a*normalization
    detail=1+(np.clip(detail_luminance_ratio,.5,1.5)-1)*a*micro*.35
    out=np.minimum(l,base*detail)
    return np.where((l>0)[...,None],c*(out/np.maximum(l,1e-6))[...,None],c)
def confidence(scene,max_dimension=768,pedestrian_payload=None):
    """Bounded centre-sampled confidence with conservative support erosion.

    Core evidence only; context uses the same world-anchored gate and remains
    unchanged outside it. No extrapolation into unobserved context/horizon.
    """
    need(type(max_dimension) is int and 64<=max_dimension<=1024,'Confidence size outside64..1024')
    g=scene['ground_materials'];t=scene['terrain'];e=g['extent_m'];dx=e['east_m']-e['west_m'];dy=e['north_m']-e['south_m']
    w=max(2,round(max_dimension*dx/max(dx,dy)));h=max(2,round(max_dimension*dy/max(dx,dy)));sx=dx/w;sy=dy/h
    x=e['west_m']+(np.arange(w)+.5)*sx;y=e['north_m']-(np.arange(h)+.5)*sy;xx,yy=np.meshgrid(x,y);points=np.column_stack([xx.ravel(),yy.ravel()]);deps=[]
    def ref(f,s):
        r=receipt(f,s);deps.append(r);return path(f)
    wc=scene['landcover_raster'];classes=np.asarray(Image.open(ref(wc['file'],wc['source']['sha256'])));need(classes.shape==(wc['height'],wc['width']),'WorldCover grid mismatch')
    category,inside=categorical(classes,wc,points);built=(inside&(category==50)).reshape(h,w)
    # Half a source cell plus one bilinear output pixel on all boundaries.
    cell=max((wc['east_m']-wc['west_m'])/wc['width'],(wc['north_m']-wc['south_m'])/wc['height'])
    radius=max(2,math.ceil((cell*.5+max(sx,sy))/min(sx,sy)));built=minimum_filter(built,size=2*radius+1,mode='constant',cval=0)
    colors=np.asarray(Image.open(ref(t['imagery_file'],t['imagery_source']['sha256'])).convert('RGB'));rgb=sample(colors,t.get('imagery_extent_m',t),points);lum=linear(rgb)@LUMA
    _,image_inside=categorical(colors,t.get('imagery_extent_m',t),points)
    valid=image_inside&(rgb.min(axis=1)>2)&(rgb.max(axis=1)<250)&(lum>1e-4)
    # Bright low-chroma unknowns may be seasonal snow or clipping, not paving.
    valid &= ~((lum>.75)&((rgb.max(axis=1)-rgb.min(axis=1))<45))
    from pedestrian_ground_roles import read as role_read
    aliases=role_read(scene);masks=aliases['core']['masks'] if aliases else None
    known=np.zeros(len(points),bool)
    for key,fk,kind in [('base','mask_file','base'),('natural_surfaces','mask_file','natural'),('forest_floor','file','forest')]:
        s=g if key=='base' else g.get(key)
        if s is None:continue
        r=masks[kind] if masks else dict(file=s[fk],sha256=s['mask_sha256'] if key=='base' else s['sha256'])
        a=sample(np.asarray(Image.open(ref(r['file'],r['sha256'])).convert('RGBA'))/255.,s.get('extent_m',e),points)
        known|=(a[:,3]>.01) if kind=='base' else (a[:,:2].sum(axis=1)>.01) if kind=='natural' else (a[:,0]>.01)
    urban=g.get('urban_paving')
    if urban:
        a=sample(np.asarray(Image.open(ref(urban['mask_file'],urban['sha256'])).convert('RGBA'))/255.,urban['extent_m'],points);known|=a[:,3]>.01
    from prepare_surface_mask import ground_exclusions,vegetation_proxy
    no_clearance=dict(scene);no_clearance.pop('pedestrian_ground_exclusions',None)
    shapes=ground_exclusions(no_clearance)
    from people_context_obstacles import context_building_obstacles
    buildings,context_proof=context_building_obstacles(scene,root=ROOT);shapes+=buildings
    for k in ('features','land_mesh'):
        if context_proof.get(k):deps.append(context_proof[k])
    # No broad physical footway guard: exact visible final/proposal polygons only.
    corridor=pedestrian_payload or scene.get('pedestrian_surfaces')
    if corridor:
        p=json.loads(ref(corridor['file'],corridor['sha256']).read_bytes())
        for mesh in p['meshes'].values():
            v=np.asarray(mesh['vertices']);tri=np.asarray(mesh['triangles']).reshape(-1,3)
            if len(tri):shapes.append(shapely.union_all(shapely.polygons(v[tri,:2])))
    blocked=shapely.intersects(shapely.points(points),shapely.union_all(shapes)) if shapes else np.zeros(len(points),bool)
    from grade_roads import render_terrain
    from refine_terrain_surface import terrain_heights
    terrain=render_terrain(scene);z=terrain_heights(terrain,points)
    gx=(terrain_heights(terrain,points+[.5,0])-terrain_heights(terrain,points-[.5,0]))
    gy=(terrain_heights(terrain,points+[0,.5])-terrain_heights(terrain,points-[0,.5]))
    valid &= np.isfinite(z)&np.isfinite(gx)&np.isfinite(gy)&(gx*gx+gy*gy<=.25)
    out=built.ravel().astype(float);out[~valid|known|blocked]=0;tier='held_missing_source_validity';level=0.
    ve=scene.get('vegetation_evidence');scl=t['imagery_source'].get('scene_classification')
    if ve and ve.get('status')=='ready':
        ref(ve['file'],ve['sha256']);proxy=vegetation_proxy(scene);positive,vin=categorical(proxy['confidence'],proxy['extent_m'],points)
        out[(positive>0)|~vin]=0
        matching=ve['source']['rgb_sha256']==t['imagery_source']['sha256'];level=.65 if matching else .45;tier='matching_rgb_nir' if matching else 'explicit_independent_nir_reference'
        if not matching:deps.append(receipt(ve['reference_imagery']['file'],ve['reference_imagery']['sha256']))
    if scl:
        sc=np.asarray(Image.open(ref(scl['file'],scl['sha256'])));sv,si=categorical(sc,t.get('imagery_extent_m',t),points);out[~si|~np.isin(sv,[4,5])]=0
        if level==0:level=.35;tier='same_acquisition_clear_scl_land'
    if level==0:out[:]=0
    ce=scene.get('canopy_evidence')
    if ce and ce.get('tiles'):
        from pyproj import Transformer
        phi=math.radians(scene['origin']['latitude']);den=1-6.69437999014e-3*math.sin(phi)**2
        meridian=6378137*(1-6.69437999014e-3)/den**1.5;prime=6378137/math.sqrt(den)
        lon=scene['origin']['longitude']+points[:,0]/(prime*math.cos(phi))*180/math.pi;lat=scene['origin']['latitude']+points[:,1]/meridian*180/math.pi
        mx,my=Transformer.from_crs(4326,3857,always_xy=True).transform(lon,lat);canopy=np.zeros(len(points),bool)
        for tile in ce['tiles']:
            f=ref(tile['file'],tile['sha256'])
            with np.load(f,allow_pickle=False) as data:
                z=data['height_m'];v=data['valid'];need(list(z.shape)==tile['shape'] and v.shape==z.shape,'Canopy evidence dimensions')
                a,b,c,d,ee,ff=tile['transform'];need(b==0 and d==0 and a>0 and ee<0,'Canopy transform unsupported')
                col=np.floor((mx-c)/a).astype(int);row=np.floor((my-ff)/ee).astype(int);ok=(row>=0)&(col>=0)&(row<z.shape[0])&(col<z.shape[1]);idx=np.flatnonzero(ok)
                canopy[idx]|=v[row[idx],col[idx]]&(z[row[idx],col[idx]]>=2.)
        canopy=maximum_filter(canopy.reshape(h,w),size=3,mode='constant',cval=0).ravel();out[canopy]=0
    # Confidence never reaches past an invalid geometry/data boundary through
    # bilinear lookup. This also avoids pretending sub-cell support is exact.
    safe=minimum_filter((out>0).reshape(h,w),size=3,mode='constant',cval=0);out=(out.reshape(h,w)*safe*level)
    selected=lum[out.ravel()>0];enabled=len(selected)>=64
    reference=float(np.median(selected)) if enabled else scan_prior()['anchor_luminance']
    if not enabled:out[:]=0
    rgba=np.zeros((h,w,4),np.uint8);rgba[:,:,0]=np.rint(out*255).astype(np.uint8);rgba[:,:,3]=rgba[:,:,0]
    report=dict(width=w,height=h,extent_m=e,confidence_tier=tier,maximum_confidence=level,eligible_pixels=int(np.count_nonzero(rgba[:,:,0])),eligible_area_m2=float(np.count_nonzero(rgba[:,:,0])*sx*sy),cohort_samples=len(selected),reference_luminance=reference,enabled=enabled,
        holds='No matching NIR or same-acquisition clear SCL; or <64 supported samples.' if not enabled else None,
        source_cell_boundary_erosion_m=radius*max(sx,sy),geometry_exclusions='Actual core roads/water/buildings plus validated context building solids; exact final path triangles if supplied. Known displayed role/paving support excluded.',
        scope='Core-observed confidence only. Context/horizon outside this extent remains unchanged. Confidence is generated appearance, not a measured material class.',context_building_proof=context_proof)
    return rgba,report,list({r['file']:r for r in deps}.values())
