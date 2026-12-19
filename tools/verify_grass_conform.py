"""Validate terrain texture bytes and compiled grass-root inputs independently.

The numerical model emulates float32 vertex sampling and compares it with
triangle-plane evaluation. It is not GPU readback or sensor validation.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import numpy as np
from grade_roads import render_terrain
from landscape_height_encoding import height_scale,quantize
from refine_terrain_surface import terrain_heights
from audit_graded_clearance import height
ROOT=Path(__file__).resolve().parents[1]

def shader_height(grid,extent,xy,native):
    """Float32 operations/texel loads used by the material custom expression."""
    h,w=grid.shape;xy=np.asarray(xy,dtype=np.float32)
    origin=np.array([extent['west_m']*100,-extent['north_m']*100],dtype=np.float32)
    size=np.array([(extent['east_m']-extent['west_m'])*100,(extent['north_m']-extent['south_m'])*100],dtype=np.float32)
    world=xy*np.array([100,-100],dtype=np.float32)
    uv=np.clip((world-origin)/size,0,1)*np.array([w-1,h-1],dtype=np.float32)
    ij=np.minimum(np.floor(uv).astype(int),[w-2,h-2]);f,g=(uv-ij.astype(np.float32)).T;x,y=ij.T
    a,b,c,d=grid[y,x],grid[y,x+1],grid[y+1,x],grid[y+1,x+1]
    if native:z=np.where(g<=f,a*(1-f)+b*(f-g)+d*g,a*(1-g)+c*(g-f)+d*f)
    else:z=np.where(f+g<=1,a*(1-f-g)+b*f+c*g,b*(1-g)+c*(1-f)+d*(f+g-1))
    return z/np.float32(100)

def triangle_height(grid,extent,xy,native):
    """Construct actual terrain triangles, then solve their planes in float64."""
    h,w=grid.shape;xy=np.asarray(xy,dtype=float)
    u=(xy[:,0]-extent['west_m'])/(extent['east_m']-extent['west_m'])*(w-1)
    v=(extent['north_m']-xy[:,1])/(extent['north_m']-extent['south_m'])*(h-1)
    ix=np.minimum(np.floor(u).astype(int),w-2);iy=np.minimum(np.floor(v).astype(int),h-2)
    assert np.all((ix>=0)&(iy>=0)&(ix<w-1)&(iy<h-1))
    if native:offsets=np.where(((v-iy)<=(u-ix))[:,None,None],np.array([[0,0],[1,0],[1,1]]),np.array([[0,0],[0,1],[1,1]]))
    else:offsets=np.where(((u-ix)+(v-iy)<=1)[:,None,None],np.array([[0,0],[1,0],[0,1]]),np.array([[1,0],[0,1],[1,1]]))
    x=ix[:,None]+offsets[:,:,0];y=iy[:,None]+offsets[:,:,1]
    triangles=np.stack((extent['west_m']+x/(w-1)*(extent['east_m']-extent['west_m']),
                        extent['north_m']-y/(h-1)*(extent['north_m']-extent['south_m']),grid[y,x].astype(float)/100),axis=2)
    return height(triangles,xy)

def audit(case,geometry,batch=None):
    scene=json.loads((ROOT/'data/scenes'/(case['scene']+'.json')).read_text());run=Path(case['runs'][0]['run'])
    audit=batch if batch is not None else json.loads((run/'grass_capture.json').read_text());assert 'exact triangle height texture' in audit['root_model']
    if 'mesh' in geometry:assert audit.get('mesh')==geometry['mesh'],'Geometry audit does not match the rendered mesh'
    radius=audit['selection_radius_m'];end=audit['cull_end_m']
    assert 18<=end<=96 and abs(radius-end-6)<1e-8
    budget=(math.ceil(2*radius/.6)+3)**2
    if 'candidate_budget' in audit:assert audit['candidate_budget']==budget
    native=audit['native_terrain'];terrain=render_terrain(scene);w,h=terrain['width'],terrain['height']
    if native:
        w=h=63*max(1,min(32,math.ceil((max(w,h)-1)/63)))+1
        xx,yy=np.meshgrid(np.linspace(terrain['west_m'],terrain['east_m'],w),np.linspace(terrain['north_m'],terrain['south_m'],h))
        z=quantize(terrain_heights(terrain,np.column_stack((xx.ravel(),yy.ravel()))),height_scale(terrain['heights_m']))
    else:z=np.asarray(terrain['heights_m'])
    grid=(z*100).astype('<f4').reshape(h,w)
    assert (audit['terrain_width'],audit['terrain_height'])==(w,h)
    assert hashlib.sha256(grid.tobytes()).hexdigest()==audit['height_grid_sha256']
    roots=np.array([p for blade in geometry['geometry'] for p in blade['vertices_cm'] if abs(p[2])<1e-5])/100
    assert len(roots)==2*geometry['blades']
    max_error=0;max_displacement=0;tested=0;instances=audit['instances'];cells=set()
    for item in instances:
        key=item['cell_x'],item['cell_y'];assert key not in cells;cells.add(key)
        assert .84999<=item['scale']<=1.15001
        assert math.hypot(item['east_m']-audit['selection_east_m'],item['north_m']-audit['selection_north_m'])<=radius+.001
        qx,qy,qz,qw=item['quaternion_unreal_xyzw'];assert abs(qx)+abs(qy)<1e-6
        rotation=np.array([[1-2*qz*qz,-2*qw*qz],[2*qw*qz,1-2*qz*qz]])
        xy=roots[:,:2]@rotation.T*item['scale']+np.array([item['east_m'],-item['north_m']]);xy[:,1]*=-1
        expected=triangle_height(grid,terrain,xy,native);sampled=shader_height(grid,terrain,xy,native)
        max_error=max(max_error,float(abs(expected-sampled).max()))
        max_displacement=max(max_displacement,float(abs(sampled-item['up_m']).max()))
        tested+=len(roots)
    errors=[]
    if max_error>.0005:errors.append('Float32 terrain sample error exceeds 0.5 mm')
    if max_displacement>.49:errors.append('Conformed root exceeds mesh vertical bounds')
    if len(instances)>budget:errors.append('Candidate budget exceeded')
    if audit['enabled'] and not instances and batch is None:errors.append('No grass at benchmark view')
    times=[float(x) for x in re.findall(r'TRUTHTRACKS_GRASS .*?rebuild_ms=([0-9.]+)',Path(case['log']).read_text())]
    return {'scene':case['scene'],'run':str(run),'form':audit.get('form',0),'native_terrain':native,'instances':len(instances),'root_vertices_checked':tested,
            'maximum_shader_reference_error_m':max_error,'root_embed_m':.002,'maximum_vertical_displacement_m':max_displacement,
            'height_texture_bytes':grid.nbytes,'texture_sha256_matches':True,'maximum_observed_rebuild_ms':max(times) if times else None,
            'errors':errors,'passed':not errors}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('render_reports',nargs='+',type=Path);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--geometry',type=Path,help='Override auto-selected mesh audit');a=p.parse_args()
    results=[];hashes={};compiled={}
    for path in a.render_reports:
        report=json.loads(path.read_text());assert report['passed']
        for case in report['results']:
            captured=json.loads((Path(case['runs'][0]['run'])/'grass_capture.json').read_text())
            batches=captured.get('batches',[captured])
            assert any(b['instances'] for b in batches),'No grass at benchmark view'
            for batch in batches:
                mesh=batch.get('mesh','/Game/Vegetation/Grass/SM_GrassClump.SM_GrassClump')
                filenames={'/Game/Vegetation/Grass/SM_GrassClump.SM_GrassClump':'grass_import_geometry.json',
                    '/Game/Vegetation/Grass/SM_GrassTufts.SM_GrassTufts':'grass_tufts_import_geometry.json'}
                filenames.update({f'/Game/Vegetation/Grass/SM_Grass_{form}.SM_Grass_{form}':f'grass_{form}_import_geometry.json' for form in ('fine','low','low_dense','meadow')})
                geometry=json.loads((a.geometry or ROOT/'reports'/filenames[mesh]).read_text())
                assert geometry['built_root_wind_weight_max']==0 and geometry['built_root_vertices_checked']==2*geometry['blades']
                assert geometry['built_offset_error_cm']<.0001 and geometry['built_height_weight_error']<1e-5
                compiled[mesh]={k:v for k,v in geometry.items() if k!='geometry'}
                if not batch['instances']:continue
                result=audit(case,geometry,batch);run=Path(result['run'])
                for filename in ('tracks.csv','vehicle_poses.csv'):
                    digest=hashlib.sha256((run/filename).read_bytes()).hexdigest();key=case['scene'],filename
                    if key in hashes and hashes[key]!=digest:result['errors'].append(filename+' changed');result['passed']=False
                    hashes[key]=digest
                results.append(result)
    output={'results':results,'passed':all(x['passed'] for x in results),'compiled_mesh_checks':compiled,
            'scope':'Actual compiled UV buffers and source texture bytes; CPU float32 shader reference against terrain triangle planes. GPU positions/velocity are not read back; visual checks remain separate.'}
    a.report.write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2));raise SystemExit(0 if output['passed'] else 1)
