"""Capture UI-free geographic demos using generic terrain/shore camera rules."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import math
import numpy as np
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights

ROOT=Path(__file__).resolve().parents[1]


def overview_camera(height,radius):
    """Retain the usual view unless terrain obstructs its centre sightline."""
    centre=height(0,0);target=[0,0,centre]
    original=[-radius*.8,-radius*.8,max(height(-radius*.8,-radius*.8),centre)+radius*.6]
    samples=np.linspace(.02,.98,97)
    def required_height(x,y,aim):
        return max((height(x*(1-t),y*(1-t))+min(5.,(1-t)*50)-t*aim)/(1-t) for t in samples)
    if original[2]>=required_height(*original[:2],centre):return original,target
    # Try all headings at the same range, then raise the least obstructed one.
    # No scene names, climate classes or POIs affect this visibility rule.
    aim=centre+10;distance=radius*.8*math.sqrt(2);options=[]
    for i in range(16):
        angle=i*math.tau/16;x,y=distance*math.cos(angle),distance*math.sin(angle)
        baseline=max(height(x,y),centre)+radius*.6
        z=max(baseline,required_height(x,y,aim)+5)
        options.append((z,x,y))
    z,x,y=min(options,key=lambda row:row[0])
    return [x,y,z],[0,0,aim]


def cameras(scene):
    terrain=render_terrain(scene);r=scene['radius_m']
    # Camera searches sample many points; retain one numeric grid rather than
    # converting the full JSON height list for every candidate/sightline.
    terrain={**terrain,'heights_m':np.asarray(terrain['heights_m'],dtype=float)}
    def height(x,y):return float(terrain_heights(terrain,np.array([[x,y,0.]]))[0])
    centre=height(0,0)
    result={'overview':overview_camera(height,r)}
    patches=scene.get('ground_materials',{}).get('inspection_points',{})
    patch=next((patches[k] for k in ('grass','soil','sand','gravel') if k in patches),[0,0,centre])
    x,y=patch[:2];z=height(x,y);position=[x,y,z+1.8]
    # Choose a terrain-clear view instead of pointing horizontally into the
    # uphill side of a volcano or mountain. This rule has no location branches.
    def obstruction(angle):
        return max((height(x+math.cos(angle)*d,y+math.sin(angle)*d)-position[2])/d for d in (5,10,20,40,80))
    angle=min((i*math.tau/16 for i in range(16)),key=obstruction)
    result['ground']=(position,[x+40*math.cos(angle),y+40*math.sin(angle),z-2.2])
    natural=scene.get('ground_materials',{}).get('natural_surfaces',{}).get('inspection_points',{})
    if 'rock' in natural:
        x,y=natural['rock'][:2];z=height(x,y);position=[x,y,z+1.8]
        angle=min((i*math.tau/16 for i in range(16)),key=obstruction)
        # Inspect the supported patch itself. Looking downhill from its centre
        # can point beyond an entire small mountain scene and show mostly sky.
        target=[x,y,z+.1];candidates=[]
        for a in (i*math.tau/16 for i in range(16)):
            cx,cy=x+6*math.cos(a),y+6*math.sin(a)
            camera=[cx,cy,height(cx,cy)+1.8]
            if all(camera[2]*(1-t)+target[2]*t>height(cx*(1-t)+x*t,cy*(1-t)+y*t)+.08 for t in (.2,.4,.6,.8)):
                candidates.append(camera)
        eye=min(candidates,key=lambda p:abs(p[2]-z-1.8)) if candidates else [x,y,z+6]
        result['rock']=(eye,target)
        cx=x+100*math.cos(angle);cy=y+100*math.sin(angle)
        result['rock_overview']=([cx,cy,max(height(cx,cy),z)+100],[x,y,z])
    if 'snow' in natural:
        x,y=natural['snow'][:2];z=height(x,y);position=[x,y,z+1.8]
        angle=min((i*math.tau/16 for i in range(16)),key=obstruction)
        result['snow']=(position,[x+40*math.cos(angle),y+40*math.sin(angle),z+1.3])
        cx=x+150*math.cos(angle);cy=y+150*math.sin(angle)
        result['snow_overview']=([cx,cy,max(height(cx,cy),z)+180],[x,y,z])
    forms=scene.get('ground_materials',{}).get('grass_forms')
    if forms:
        from PIL import Image
        from scipy.ndimage import minimum_filter
        field=np.asarray(Image.open(ROOT/forms['file']))[:,:,0]
        interior=minimum_filter((field==4).astype(np.uint8),size=5,mode='constant')
        rows,cols=np.where(interior)
        e=forms['extent_m'];h,w=field.shape
        ex=e['west_m']+(cols+.5)/w*(e['east_m']-e['west_m'])
        ny=e['north_m']-(rows+.5)/h*(e['north_m']-e['south_m'])
        for i in np.argsort(ex*ex+ny*ny):
            x,y=float(ex[i]),float(ny[i]);z=height(x,y)
            if max(abs(height(x+dx,y+dy)-z) for dx,dy in [(2,0),(-2,0),(0,2),(0,-2)])>.5:continue
            position=[x,y,z+1.8]
            angle=min((i*math.tau/16 for i in range(16)),key=obstruction)
            result['wetland']=(position,[x+30*math.cos(angle),y+30*math.sin(angle),z+1.1]);break
    trees=np.array([t['position'][:2] for t in scene.get('vegetation',{}).get('instances',[])],dtype=float).reshape(-1,2)
    if len(trees)>=20:
        from scipy.spatial import cKDTree
        tree=cKDTree(trees)
        # Find a walkable gap near the requested coordinate inside mapped forest.
        candidates=[(x,y) for x in range(-120,121,8) for y in range(-120,121,8)]
        candidates.sort(key=lambda p:p[0]**2+p[1]**2)
        point=next((p for p in candidates if 2.5<=tree.query(p)[0]<=10 and len(tree.query_ball_point(p,40))>=20 and max(abs(height(p[0]+dx,p[1]+dy)-height(*p)) for dx,dy in [(2,0),(-2,0),(0,2),(0,-2)])<1.2),None)
        if point:
            x,y=point;z=height(x,y)
            nearby=trees[tree.query_ball_point(point,60)]-np.asarray(point)
            angles=[i*math.tau/16 for i in range(16)]
            def forest_view(a):
                forward=nearby@np.array([math.cos(a),math.sin(a)]);side=abs(nearby@np.array([-math.sin(a),math.cos(a)]))
                return int(((forward>5)&(side<forward*.6)).sum())-30*max(0,(height(x+20*math.cos(a),y+20*math.sin(a))-z)/20)
            angle=max(angles,key=forest_view)
            result['forest']=([x,y,z+1.8],[x+20*math.cos(angle),y+20*math.sin(angle),z+1.3])
    bodies=scene.get('inland_water',{}).get('bodies',[])
    wet_trees=np.asarray([t['position'][:2] for t in scene.get('vegetation',{}).get('instances',[]) if t.get('visual_form')=='warm_needleleaf_wetland'],dtype=float).reshape(-1,2)
    if len(wet_trees)>=10:
        from scipy.spatial import cKDTree
        all_trees=np.asarray([t['position'][:2] for t in scene['vegetation']['instances']],dtype=float)
        index=cKDTree(all_trees);wet_index=cKDTree(wet_trees);options=[]
        for centre in wet_trees[np.argsort(np.sum(wet_trees**2,axis=1))[:150]]:
            for a in (i*math.tau/8 for i in range(8)):
                x,y=centre+np.array([math.cos(a),math.sin(a)])*4
                if max(abs(x),abs(y))>r*.95 or index.query([x,y])[0]<2.5:continue
                z=height(x,y)
                if max(abs(height(x+dx,y+dy)-z) for dx,dy in [(2,0),(-2,0),(0,2),(0,-2)])>.5:continue
                count=len(wet_index.query_ball_point([x,y],35))
                if count>=10:options.append((x*x+y*y-100*count,float(x),float(y),z))
        if options:
            _,x,y,z=min(options);nearby=wet_trees[wet_index.query_ball_point([x,y],40)]-np.array([x,y])
            def view_score(a):
                forward=nearby@np.array([math.cos(a),math.sin(a)]);side=abs(nearby@np.array([-math.sin(a),math.cos(a)]))
                return int(((forward>5)&(side<forward*.6)).sum())
            angle=max((i*math.tau/16 for i in range(16)),key=view_score)
            result['wetland_forest']=([x,y,z+1.8],[x+20*math.cos(angle),y+20*math.sin(angle),z+1.3])
    inspected=next((b['inspection'] for b in bodies if 'inspection' in b),None)
    if inspected:result['shore']=(inspected['camera_enu_m'],inspected['look_at_enu_m'])
    # Keep the original diagnostic camera stable, and expose the largest
    # mapped lake for a recognizable geographic demo. Provider feature order
    # otherwise selects a small neighboring pond before the principal lake.
    principal=max((b for b in bodies if 'inspection' in b),key=lambda b:b.get('area_m2',0),default=None)
    if principal:
        inspected=principal['inspection'];result['main_shore']=(inspected['camera_enu_m'],inspected['look_at_enu_m'])
    wood=scene.get('deadwood',{}).get('inspection')
    if wood:result['deadwood']=(wood['camera_enu_m'],wood['look_at_enu_m'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--names',nargs='+',required=True);p.add_argument('--views',nargs='+',default=['overview','ground']);p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--iso',type=float);a=p.parse_args()
    spec=json.loads((ROOT/'data/validation/biome_demo_locations.json').read_text());locations={x['name']:x for x in spec['locations']}
    for name in a.names:
        index=ROOT/'reports'/f'{name}_stills.json'
        results=json.loads(index.read_text()) if index.exists() else []
        scene=json.loads((ROOT/'data/scenes'/f'{name}.json').read_text());views=cameras(scene);location=locations[name]
        for view in a.views:
            if view not in views:continue
            position,look=views[view];report=ROOT/'reports'/f'{name}_{view}_still.json'
            iso=a.iso if a.iso is not None else 400 if view=='forest' else 100
            command=[sys.executable,str(ROOT/'tools/run_dataset_export.py'),'--scene',name,'--map','/Game/Maps/TruthTracks','--count','0','--view','2','--duration','.1','--fps','10','--samples','8','--exposure','.002','--iso',str(iso),'--aperture','8','--width',str(a.width),'--height',str(a.height),'--utc',location['utc'],'--camera-position',*map(str,position),'--camera-look-at',*map(str,look),'--report',str(report)]
            child=subprocess.run(command,cwd=ROOT)
            if child.returncode:raise RuntimeError(f'{name} {view} render failed')
            run=Path(json.loads(report.read_text())['runs'][0]);image=run/'images/rgb/000000.png'
            result=dict(scene=name,biome=location['biome'],view=view,image=str(image),report=str(report),camera_position_enu_m=position,look_at_enu_m=look,iso=iso)
            results=[r for r in results if r['view']!=view]
            results.append(result);print(json.dumps(result),flush=True)
            (ROOT/'reports'/f'{name}_stills.json').write_text(json.dumps(results,indent=2))
