"""Exercise repeated live scene rebuilds in one real GPU process."""
from tt_paths import UE_EDITOR  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import subprocess
import time
from PIL import Image
from render_diagnostics import overlay_warnings,material_warnings
from run_coastal_optical_checks import processes,reap_owned_workers

ROOT=Path(__file__).resolve().parents[1]

def switch_build_states(text):
    """Scope build observations to each load, including the initial scene."""
    current=None;states=[]
    for line in text.splitlines():
        loaded=re.search(r'TruthTracks: Loaded (\S+):',line)
        if loaded:current={'scene':loaded[1],'outcrops':0,'shore_outcrops':0,'deadwood':0,'wind':0,'appearance':False,'wet_field':False,'wet_film':False,'horizon':False,'wetland_trees':0,'open_conifers':0,'wetland_water_triangles':0,'terrain_mode':None}
        if current is not None:
            terrain=re.search(r'TRUTHTRACKS_TERRAIN_MODE mode=(native|runtime)',line)
            if terrain:current['terrain_mode']=terrain[1]
            outcrops=re.search(r'TRUTHTRACKS_OUTCROPS instances=(\d+)',line)
            wind=re.search(r'TRUTHTRACKS_NATIVE_WIND instances=(\d+)',line)
            if outcrops:current['outcrops']=int(outcrops[1])
            shore=re.search(r'TRUTHTRACKS_SHORE_OUTCROPS instances=(\d+)',line)
            if shore:current['shore_outcrops']=int(shore[1])
            deadwood=re.search(r'TRUTHTRACKS_DEADWOOD_READY instances=(\d+)',line)
            if deadwood:current['deadwood']=int(deadwood[1])
            if wind:current['wind']=int(wind[1])
            if 'TRUTHTRACKS_GRASS_APPEARANCE width=' in line:current['appearance']=True
            if 'TRUTHTRACKS_HORIZON_READY' in line:current['horizon']=True
            wetland=re.search(r'TRUTHTRACKS_WETLAND_TREES instances=(\d+)',line)
            if wetland:current['wetland_trees']=int(wetland[1])
            pine=re.search(r'TRUTHTRACKS_OPEN_CONIFERS instances=(\d+)',line)
            if pine:current['open_conifers']=int(pine[1])
            flood=re.search(r'TRUTHTRACKS_WETLAND_WATER_READY vertices=\d+ triangles=(\d+)',line)
            if flood:current['wetland_water_triangles']=int(flood[1])
            wet=re.search(r'TRUTHTRACKS_LAKE_WETNESS loaded=1 width=\d+ height=\d+ supported=\d+ film=(\d+)',line)
            if wet:current['wet_field']=True;current['wet_film']=wet[1]=='1'
        marker=re.search(r'TRUTHTRACKS_SWITCH_LOADED case=(\d+) scene=(\S+)',line)
        if marker:
            if current is None or current['scene']!=marker[2] or int(marker[1])!=len(states)+1:raise ValueError('Switch build has no matching scene load')
            states.append(dict(current));current=None
    return states

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cycles',type=int,default=2);p.add_argument('--candidate',action='store_true');p.add_argument('--cases',type=Path);p.add_argument('--report',type=Path)
    p.add_argument('--map',default='/Game/Maps/Generated/online_alki');p.add_argument('--initial-scene',default='online_alki');p.add_argument('--native-wind',action='store_true')
    p.add_argument('--wetland-voxel',action='store_true')
    p.add_argument('--wetland-area',action='store_true')
    p.add_argument('--spectral-ocean',action='store_true')
    p.add_argument('--substrate',action='store_true');p.add_argument('--wet-film',action='store_true');a=p.parse_args()
    assert not processes(),'Finish existing Unreal work before a scene-switch test'
    if a.wet_film and not a.substrate:p.error('Experimental wet film requires --substrate')
    if not 1<=a.cycles<=10:p.error('cycles must be 1..10')
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S')
    cases=[]
    for _ in range(a.cycles):
        for name,view in [('online_denver',3),('online_alki',10),('online_denver',7),('online_suburb',4)]:
            cases.append({'scene':f'data/scenes/{"experimental_feedback_" if a.candidate else ""}{name}.json','view':view,'utc':'2026-06-20T08:03:00Z'})
    if a.cases:cases=json.loads(a.cases.read_text())['cases']
    spec=ROOT/f'Saved/switch_{stamp}.json';spec.write_text(json.dumps({'cases':cases}))
    log=ROOT/f'Saved/Logs/switch_{stamp}.log';start=time.monotonic()
    command=[str(UE_EDITOR),str(ROOT/'TruthTracks.uproject'),a.map,'-game','-windowed','-ResX=1440','-ResY=900','-unattended','-nosound','-TTUtc=2026-06-20T08:03:00Z',f'-TTScene={ROOT}/data/scenes/{a.initial_scene}.json',f'-TTSceneSwitchTest={spec}',f'-abslog={log}']
    if a.native_wind:command.append('-TTNativeWind')
    if a.spectral_ocean:command+=['-TTSpectralOcean','-TTShips=0','-TTLargeShips=0','-TTAircraft=0']
    if a.wetland_voxel:command.append('-TTWetlandVoxel')
    if a.wetland_area:command.append('-TTWetlandArea')
    command.append('-noxgeshadercompile')
    if a.substrate:command+=['-ini:Engine:[/Script/Engine.RendererSettings]:r.Substrate=1','-ini:Engine:[/Script/Engine.RendererSettings]:r.Substrate.ProjectGBufferFormat=1']
    if a.wet_film:command.append('-TTWetFilm')
    child=subprocess.Popen(command,cwd=ROOT);errors=[]
    try:child.wait(timeout=180+len(cases)*90)
    except subprocess.TimeoutExpired:
        child.terminate();child.wait(timeout=30);errors.append('Scene switch test timed out')
    text=log.read_text(errors='replace') if log.exists() else ''
    settled=re.findall(r'TRUTHTRACKS_SWITCH_SETTLED case=(\d+) scene=(\S+) frames=(\d+) seconds=([\d.]+)',text)
    if len(settled)!=len(cases):errors.append(f'Only {len(settled)}/{len(cases)} cases settled')
    if f'TRUTHTRACKS_SWITCH_COMPLETE cases={len(cases)}' not in text:errors.append('Missing completion marker')
    for index,case in enumerate(cases,1):
        if case.get('check_camera_path_reset') and f'TRUTHTRACKS_CAMERA_PATH_RESET case={index} cleared=1' not in text:errors.append('Camera path was not cleared on scene change')
    states=switch_build_states(text)
    if [s['horizon'] for s in states]!=[bool(json.loads((ROOT/case['scene']).read_bytes()).get('distant_horizon')) for case in cases]:errors.append('Distant horizon did not follow scene changes')
    if 'TRUTHTRACKS_HORIZON_INVALID' in text:errors.append('Invalid distant horizon')
    expected_wetlands=[sum(t.get('visual_form')=='warm_needleleaf_wetland' for t in json.loads((ROOT/case['scene']).read_bytes()).get('vegetation',{}).get('instances',[])) for case in cases]
    if [s['wetland_trees'] for s in states]!=expected_wetlands:errors.append('Wetland tree palette did not follow scene changes')
    from open_conifer import supports as supports_open_conifer
    expected_pines=[sum(supports_open_conifer(t) for t in json.loads((ROOT/case['scene']).read_bytes()).get('vegetation',{}).get('instances',[])) for case in cases]
    if [s['open_conifers'] for s in states]!=expected_pines:errors.append('Open-conifer tree palette did not follow scene changes')
    if any(s['terrain_mode'] is None for s in states):errors.append('Missing actual terrain implementation proof')
    for state,case in zip(states,cases):
        if case.get('expect_terrain_mode') and state['terrain_mode']!=case['expect_terrain_mode']:errors.append('Terrain implementation did not follow scene change')
    expected_water=[json.loads((ROOT/case['scene']).read_bytes()).get('wetland_water',{}).get('meshes',{}).get(state['terrain_mode'],{}).get('triangles',0) for state,case in zip(states,cases)]
    if [s['wetland_water_triangles'] for s in states]!=expected_water or 'TRUTHTRACKS_WETLAND_WATER_INVALID' in text:errors.append('Dated wetland water did not validate/reset across scene changes')
    if [s['scene'] for s in states]!=[json.loads((ROOT/case['scene']).read_text())['name'] for case in cases]:errors.append('Loaded scene identities do not match switch cases')
    outcrop_counts=[s['outcrops'] for s in states]
    expected_counts=[len(json.loads((ROOT/case['scene']).read_text()).get('outcrops',{}).get('instances',[])) for case in cases]
    if outcrop_counts!=expected_counts:errors.append('Live outcrop counts do not match scene cases')
    shore_counts=[s['shore_outcrops'] for s in states]
    expected_shore=[len(json.loads((ROOT/case['scene']).read_text()).get('shore_outcrops',{}).get('instances',[])) for case in cases]
    if shore_counts!=expected_shore:errors.append('Live shoreline outcrop counts do not match scene cases')
    deadwood_counts=[s['deadwood'] for s in states]
    expected_deadwood=[len(json.loads((ROOT/case['scene']).read_text()).get('deadwood',{}).get('instances',[])) for case in cases]
    if deadwood_counts!=expected_deadwood:errors.append('Live deadwood counts do not match scene cases')
    if 'TRUTHTRACKS_DEADWOOD_INVALID' in text:errors.append('Invalid fallen log layer')
    wind_counts=[s['wind'] for s in states]
    if a.native_wind:
        from open_conifer import supports as supports_open_conifer
        expected_native=[sum(t.get('visual_form')!='warm_needleleaf_wetland' and not supports_open_conifer(t) for t in json.loads((ROOT/case['scene']).read_bytes()).get('vegetation',{}).get('instances',[])) for case in cases]
        if wind_counts!=expected_native:errors.append('Native wind tree count mismatch')
    if 'TRUTHTRACKS_NATIVE_WIND_INVALID' in text:errors.append('Native wind initialization failed')
    if 'TRUTHTRACKS_VEGETATION_ASSET_INVALID' in text:errors.append('Core tree asset invalid')
    errors.extend(material_warnings(text))
    for needle in ['GPU crash detected','Fatal error:','Assertion failed','Failed to compile Material','Default Material will be used','Non-Nanite Marking Job Queue overflow','TRUTHTRACKS_NATURAL_SURFACE_MASK_MISSING','TRUTHTRACKS_INLAND_WATER_MATERIAL_MISSING','TRUTHTRACKS_ROCK_ASSET_MISSING','TRUTHTRACKS_OUTCROP_ASSET_INVALID']:
        if needle in text:errors.append(needle)
    appearance_states=[s['appearance'] for s in states]
    expected_appearance=[bool(json.loads((ROOT/case['scene']).read_text()).get('ground_materials',{}).get('grass_appearance')) for case in cases]
    if appearance_states!=expected_appearance:errors.append('Grass appearance state mismatch across scene rebuilds')
    if 'TRUTHTRACKS_GRASS_APPEARANCE_INVALID' in text:errors.append('Invalid grass appearance')
    if 'TRUTHTRACKS_GRASS_COVERAGE_INVALID' in text:errors.append('Invalid grass natural coverage')
    if 'TRUTHTRACKS_GRASS_FORMS_INVALID' in text:errors.append('Invalid grass forms')
    if 'TRUTHTRACKS_FOREST_FLOOR_INVALID' in text:errors.append('Invalid forest floor')
    if 'TRUTHTRACKS_CONTEXT_INVALID' in text or 'TRUTHTRACKS_CONTEXT_FEATURES_INVALID' in text:errors.append('Invalid surrounding terrain/features')
    if 'TRUTHTRACKS_IMAGERY_MIPS_INVALID' in text:errors.append('Invalid photographic mip data')
    if 'TRUTHTRACKS_SHRUBS_INVALID' in text:errors.append('Invalid shrub layer')
    if 'TRUTHTRACKS_UNDERSTORY_INVALID' in text:errors.append('Invalid understory layer')
    if 'TRUTHTRACKS_FOREST_GRASS_INVALID' in text:errors.append('Invalid forest grass layer')
    wet_fields=[s['wet_field'] for s in states];wet_films=[s['wet_film'] for s in states]
    fields=[json.loads((ROOT/case['scene']).read_text()).get('lake_wetness',{}) for case in cases]
    expected_wet=[bool(field) for field in fields]
    expected_film=[bool(field) and (a.wet_film or bool(field.get('enable_material'))) for field in fields]
    if wet_fields!=expected_wet or wet_films!=expected_film:errors.append('Lake wetness state did not follow scene changes')
    if 'TRUTHTRACKS_LAKE_WETNESS_INVALID' in text or 'TRUTHTRACKS_LAKE_WETNESS_REQUIRES_SUBSTRATE' in text:errors.append('Invalid lake wetness or unsupported renderer')
    grass_ranges=[float(x) for x in re.findall(r'TRUTHTRACKS_SWITCH_GRASS_RANGE end_m=([\d.]+)',text)]
    expected_ranges=[];current_range=64.
    for case in cases:
        current_range=float(case.get('grass_range_m',current_range));expected_ranges.append(current_range)
    if grass_ranges!=expected_ranges:errors.append('Grass range did not apply or persist across rebuilds')
    partitions=re.findall(r'TRUTHTRACKS_MESH_PARTITION source_triangles=(\d+) output_triangles=(\d+) components=(\d+) max_triangles=(\d+)',text)
    if not partitions or any(a!=b for a,b,_,_ in partitions):errors.append('Missing or inconsistent mesh partition audit')
    captures=re.findall(r'TRUTHTRACKS_SWITCH_CAPTURE path=([^\r\n]+)',text)
    # Unreal logs paths relative to Engine/Binaries/Win64, not this script's cwd.
    screenshots=[str(ROOT/'Saved/SceneSwitch'/Path(s).parent.name/Path(s).name) for s in captures]
    if len(screenshots)!=len(cases):errors.append('Missing scene-switch screenshots')
    for path in screenshots:
        try:
            errors.extend('Visible '+warning+': '+path for warning in overlay_warnings(path))
            with Image.open(path) as im:
                im.load();assert im.width==1440 and im.height==900
                # UE renders exposure-cache clipping diagnostics as red overlay
                # text without necessarily writing that warning to its log.
                rgb=im.convert('RGB');band=rgb.crop((340,100,1440,165))
                for row in range(band.height):
                    if sum(r>180 and g<85 and b<85 for r,g,b in [band.getpixel((x,row)) for x in range(band.width)])>220:
                        errors.append('Visible red engine diagnostic overlay: '+path);break
        except Exception as e:errors.append(f'Invalid screenshot {path}: {e}')
    report={'passed':not errors,'errors':errors,'process_id':child.pid,'log':str(log),'elapsed_s':time.monotonic()-start,'returncode':child.returncode,'cases':cases,'settled':settled,'partitions':partitions,'scope':'One GPU process, production LoadScene/BuildScene, 12 rendered seconds and at least 120 frames after each rebuild. Mitigation evidence, not a proof against all driver hangs.'}
    report['screenshots']=screenshots
    report['live_outcrop_counts']=outcrop_counts
    report['live_shore_outcrop_counts']=shore_counts
    report['live_deadwood_counts']=deadwood_counts
    report['grass_appearance_states']=appearance_states
    report['grass_ranges_m']=grass_ranges
    report['lake_wetness_fields']=wet_fields;report['lake_wet_film_states']=wet_films
    report['distant_horizons']=[s['horizon'] for s in states]
    report['wetland_tree_counts']=[s['wetland_trees'] for s in states]
    report['open_conifer_counts']=[s['open_conifers'] for s in states]
    report['terrain_modes']=[s['terrain_mode'] for s in states]
    if a.native_wind:report['native_wind_tree_counts']=wind_counts
    destination=a.report or ROOT/f'reports/scene_switch_feedback{"_candidate" if a.candidate else ""}.json';destination.write_text(json.dumps(report,indent=2));print(json.dumps({'passed':report['passed'],'errors':errors,'report':str(destination)}))
    reap_owned_workers(child.pid)
    raise SystemExit(bool(errors))
