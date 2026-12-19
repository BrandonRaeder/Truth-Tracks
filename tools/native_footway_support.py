"""Original MIT. Exact, bounded native Landscape mip0 footway support.

Expected source encoding is compared with an independent editor readback tied
to saved asset bytes. A regenerated recipe alone is never an admission proof.
"""
import copy,hashlib,json,math,re,sys
from pathlib import Path
import numpy as np
from refine_terrain_surface import terrain_heights
from landscape_height_encoding import height_scale
from rendered_terrain_height import RenderedHeight

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
MODEL='native_landscape_mip0_footway_support_v1'


def need(ok,message):
    if not ok:raise ValueError(message)


def read(ref,limit):
    name=ref['file'];need(isinstance(name,str) and name and not Path(name).is_absolute() and '\\' not in name and '..' not in Path(name).parts,'Unsafe native support path')
    p=(ROOT/name).resolve();need(p.is_relative_to(ROOT) and p.is_file() and 0<p.stat().st_size<=limit,'Native support artifact missing/oversized')
    b=p.read_bytes();need(re.fullmatch('[0-9a-f]{64}',ref['sha256']) and hashlib.sha256(b).hexdigest()==ref['sha256'],'Native support artifact SHA mismatch');return b


def recipe(terrain):
    """Mirror author + game grid, including the game's float32 centimetres."""
    w,h=terrain['width'],terrain['height'];need(2<=w<=2048 and 2<=h<=2048,'Source grid bound')
    n=63*max(1,min(32,math.ceil((max(w,h)-1)/63)))+1;scale=height_scale(terrain['heights_m'])
    # Match C++ coordinate operation order without ENU->UV round-trip noise.
    u=np.arange(n,dtype='float64')*(w-1)/(n-1);v=np.arange(n,dtype='float64')*(h-1)/(n-1)
    ix=np.minimum(u.astype(int),w-2);iy=np.minimum(v.astype(int),h-2);a=u-ix;b=v-iy;source=np.asarray(terrain['heights_m']).reshape(h,w)
    A,B=source[iy[:,None],ix],source[iy[:,None],ix+1];C,D=source[iy[:,None]+1,ix],source[iy[:,None]+1,ix+1]
    top=A+a*(B-A);bottom=C+a*(D-C)
    z=top+b[:,None]*(bottom-top);encoded=np.floor(32768+z*100*128/scale+.5)
    need(np.isfinite(z).all() and np.all((encoded>=0)&(encoded<=65535)),'Native encoding overflow')
    u16=encoded.astype('<u2');cm=((u16.astype('float64')-32768)*(scale/128)).astype('<f4')
    grid={k:copy.deepcopy(terrain[k]) for k in ('west_m','east_m','south_m','north_m')};grid.update(width=n,height=n,heights_m=(cm.astype('float64')/100).ravel().tolist())
    transform=dict(origin_cm=[terrain['west_m']*100,-terrain['north_m']*100,0.],scale=[(terrain['east_m']-terrain['west_m'])*100/(n-1),(terrain['north_m']-terrain['south_m'])*100/(n-1),scale])
    return grid,u16,cm,transform


class NativeHeight(RenderedHeight):
    """Already-read-back float grid, native diagonal, no second quantization."""
    def __init__(self,grid):
        super().__init__(grid,native=False)
        self.native=True

    def height(self,points):
        uv=self.grid(points);u=np.clip(uv[:,0],0,self.w-1);v=np.clip(uv[:,1],0,self.h-1);x=np.minimum(u.astype(int),self.w-2);y=np.minimum(v.astype(int),self.h-2);a=u-x;b=v-y
        A,B,C,D=self.z[y,x],self.z[y,x+1],self.z[y+1,x],self.z[y+1,x+1]
        return np.where(a>=b,A*(1-a)+B*(a-b)+D*b,A*(1-b)+C*(b-a)+D*a)


def validate(terrain,proof_file,*,verify_packages=True):
    proof_path=Path(proof_file);proof_path=proof_path if proof_path.is_absolute() else ROOT/proof_path;proof_path=proof_path.resolve()
    need(proof_path.is_relative_to(ROOT) and proof_path.is_file() and proof_path.stat().st_size<2*1024**2,'Native support receipt bound')
    data=proof_path.read_bytes();proof=json.loads(data);need(proof['schema_version']==1 and proof['model']==MODEL and proof['actual_mip0_readback'] is True,'Actual editor native readback required')
    grid,expected,cm,transform=recipe(terrain);n=grid['width'];need(proof['width']==proof['height']==n and proof['non_nanite'] is True,'Actual native dimensions/Nanite path differ')
    need(np.allclose(proof['origin_cm'],transform['origin_cm'],rtol=0,atol=1e-8) and np.allclose(proof['scale'],transform['scale'],rtol=0,atol=1e-8),'Actual native actor transform differs')
    actual=read(proof['height_u16'],9*1024**2);actual_cm=read(proof['grid_f32_cm'],17*1024**2);visibility=read(proof['visibility_u8'],5*1024**2)
    need(actual==expected.tobytes() and actual_cm==cm.tobytes(),'Actual native mip0 heights differ from current source/encoding')
    need(len(visibility)==n*n and sum(v>0 for v in visibility)==proof['hidden_nodes'],'Native visibility dimensions/count differ')
    # Existing marine cuts have a separate runtime triangle topology. Native
    # BuildTerrain itself refuses shore cuts; do not silently support them here.
    need(isinstance(proof.get('packages'),list) and 1<=len(proof['packages'])<=2049,'Actual saved packages missing')
    package_names=set();total=0
    for p in proof['packages']:
        name=p['package'];need(name.startswith('/Game/') and '..' not in name and name not in package_names,'Native package identity');package_names.add(name)
        stem='Content/'+name[len('/Game/'):];need(p['file'] in (stem+'.umap',stem+'.uasset'),'Native package/file mismatch')
        if verify_packages:
            total+=len(read(p,512*1024**2));need(total<=1024**3,'Native package aggregate exceeds1GiB')
    expected_sections={(x,y) for y in range(0,n-1,63) for x in range(0,n-1,63)};actual_sections=set()
    for c in proof['components']:
        key=c['section_x'],c['section_y'];need(key in expected_sections and key not in actual_sections and c['quads']==63,'Native component topology differs');actual_sections.add(key)
        need(c['heightmap'].split('.')[0] in package_names and all(t.split('.')[0] in package_names for t in c['weightmaps']),'Native texture outer package missing')
        expected_location=[transform['origin_cm'][0]+key[0]*transform['scale'][0],transform['origin_cm'][1]+key[1]*transform['scale'][1],0.]
        need(np.allclose(c['world_location_cm'],expected_location,rtol=0,atol=1e-5) and np.allclose(c['world_scale'],transform['scale'],rtol=0,atol=1e-8),'Native component transform differs')
    need(actual_sections==expected_sections and math.isfinite(proof['max_world_vertex_error_cm']) and 0<=proof['max_world_vertex_error_cm']<=1e-4,'Incomplete native data readback')
    ref=dict(file=proof_path.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    sources={}
    for name in ('native_footway_support','landscape_height_encoding','rendered_terrain_height'):
        module=sys.modules.get(name);file=Path(module.__file__).resolve() if module else Path(__file__).resolve()
        sources[name]=dict(file=file.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    return grid,NativeHeight(grid),np.frombuffer(visibility,dtype='u1').reshape(n,n),dict(proof=ref,model=MODEL,quantum_m=transform['scale'][2]/12800,diagonal='A_B_D__A_D_C',lod_policy='scene_owned_max_and_forced_lod0',generator_sources=sources,package_binding_scope='uncooked saved source packages; actual editor mip0 source data, not per-pixel GPU depth or Pak identity')
