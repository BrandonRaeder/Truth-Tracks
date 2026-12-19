"""Online preparation transaction used by the Unreal location panel.

Publishes a scene only after OSM, elevation, imagery and geometry processing pass.
Errors retain the previous scene; status and diagnostic logs remain inspectable.
"""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from prepare_tides import parse_utc
from global_rasters import conus,validate_bbox

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent  # this tool's own directory (benchmark snapshots run a frozen copy)
# Core radius cap: the native 1 m core DEM / surface mask span ~2 x 1.25 x radius (+0.3 % geodetic); the runtime terrain /
# grass / footway grids allow 63 x 32 + 1 = 2017 samples and prepare_surface_mask.py 4 M cells at 1 m, so 795 m
# (~1994 x 1994 m core) is the largest core the chain accepts.
MAX_RADIUS_M = 795
# Network-bound v2 acquisition steps (paged Overpass, multi-date Sentinel mosaics of the 20 km ring) need longer.
STEP_TIMEOUT_S = {'location_imagery_v1.py': 1800, 'prepare_surroundings_v2.py': 2400, 'prepare_context_features_v2.py': 3600, 'imagery_deghost_v1.py': 5400}


def replace_with_retry(source,target):
    # Windows indexers/sync clients can briefly deny an otherwise valid atomic
    # replacement. Keep the existing published file and retry the same payload.
    for attempt in range(20):
        try:
            os.replace(source,target);return
        except PermissionError:
            if attempt==19:raise
            time.sleep(.1)


def preparation_steps(args, staging, catalog):
    cache = ['--cache-gib', str(args.cache_gib)]
    steps = [('Fetching OpenStreetMap geometry', ['prepare_scene.py', '--name', args.name, '--latitude', str(args.latitude), '--longitude', str(args.longitude), '--radius', str(args.radius), '--osm-api', *cache, '--output', str(staging)])]
    if not conus(args.latitude,args.longitude):
        steps.append(('Reading global baseline DSM and locally cloud-screened Sentinel imagery', ['prepare_global_rasters.py',str(staging),*cache]))
        steps.append(('Checking finer Swiss imagery and elevation with consistent surrounding datum', ['prepare_swiss_rasters.py',str(staging),'--context-radius',str(args.context_radius_km*1000),'--feature-radius',str(args.feature_radius_km*1000),*cache]))
        steps.append(('Checking finer Spanish terrain with explicit height-model alignment', ['prepare_spain_elevation.py',str(staging),'--context-radius',str(args.context_radius_km*1000),'--feature-radius',str(args.feature_radius_km*1000),*cache]))
        steps.append(('Checking open Spanish aerial imagery with full annual-layer coverage', ['prepare_spain_imagery.py',str(staging),*cache]))
    elif args.quality == 'native':
        steps += [
            ('Comparing open elevation and imagery catalogs', ['inspect_sources.py', '--latitude', str(args.latitude), '--longitude', str(args.longitude), '--radius', str(args.radius*1.25), '--output', str(catalog), *cache]),
            ('Downloading source-resolution USGS elevation', ['prepare_rasters.py', str(staging), '--elevation-only', '--native-dem', '--catalog', str(catalog), *cache]),
            ('Reading source-resolution NAIP imagery blocks', ['prepare_cog_imagery.py', str(staging), '--catalog', str(catalog), *cache]),
            ('Reading matching near-infrared vegetation evidence', ['prepare_vegetation_evidence.py', str(staging), *cache]),
            ('Checking finer open regional imagery while retaining independent vegetation evidence', ['prepare_best_imagery.py',str(staging),'--catalog',str(catalog),*cache]),
        ]
    else:
        steps.append(('Fetching preview elevation and imagery', ['prepare_rasters.py', str(staging), '--dem-size', '257', '--image-size', str(args.image_size), *cache]))
    legacy=bool(getattr(args,'legacy_acquisition',False))
    if not legacy:
        # Best open imagery and season before ANY imagery-bound dependent (lake appearance, surface masks, grass
        # appearance, observed snow reference, rocks/outcrops, forest grass) is built. Global-baseline scenes only;
        # regional pipelines (NAIP/DRAPP/SWISSIMAGE/PNOA) are recorded as kept.
        season=['--utc',args.utc] if getattr(args,'utc_explicit',False) else []
        steps.append(('Selecting the best open imagery source and season', ['location_imagery_v1.py',str(staging),'--context-radius',str(args.context_radius_km*1000),*season,*cache]))
        # Best open bare-earth DTM (+ DSM -> nDSM) before ANY terrain-dependent layer (coast/water meshes, inland water
        # levels, grading, buildings, vegetation, rocks, surroundings). Registry choice by coverage metadata only.
        steps.append(('Selecting the best open bare-earth elevation', ['location_elevation_v1.py',str(staging),*(['--us-opr'] if getattr(args,'us_opr',False) else []),*cache]))
    steps += [
        ('Resolving feature bounds and coastline', ['enrich_geography.py', str(staging)]),
        ('Meshing mapped coastal water', ['generate_water_surfaces.py', str(staging)]),
        ('Deriving driving speeds from road tags and local context', ['prepare_traffic.py', str(staging)]),
    ]
    if not legacy:
        # Before grading: mapped lakes/rivers/ponds carve unsupported coarse-DEM nodes, so grading and every later
        # hash bind to the final heights.
        steps.append(('Preparing mapped lakes, rivers and small water bodies from OSM geometry', ['prepare_inland_water_v2.py',str(staging),*cache]))
    steps.append(('Grading roads and blending terrain cuts/fills', ['grade_roads.py', str(staging)]))
    if legacy:
        steps.append(('Preparing mapped lakes with independent DEM-supported levels', ['prepare_inland_water.py',str(staging)]))
    steps += [
        ('Inferring regional lake appearance from interior imagery', ['inland_water_appearance.py',str(staging)]),
        ('Checking open coastal bathymetry coverage', ['prepare_bathymetry.py', str(staging), *cache]),
        ('Checking datum-compatible coastal tide predictions', ['prepare_tides.py', '--scene', str(staging), '--utc', args.utc, *cache]),
        ('Preserving intertidal terrain and mapped natural shoreline coverage', ['prepare_coastal_surface.py', str(staging)]),
        ('Generating building roofs and facade styles', ['generate_building_details.py', str(staging)]),
        ('Generating building materials and facade openings', ['generate_facades.py', str(staging)]),
        ('Generating glazing and inferred room compartments', ['generate_facade_interiors.py', str(staging)]),
        ('Generating roof appearance and inferred rooftop equipment', ['generate_roof_furnishings.py', str(staging)]),
        ('Reading land-cover classes', ['prepare_landcover.py', str(staging), *cache]),
        ('Reading corrected regional climate evidence for vegetation', ['prepare_ecology.py',str(staging),'--radius',str(max(args.radius*1.3,args.feature_radius_km*1300)),*cache]),
        ('Reading bounded annual and dry-month precipitation normals', ['prepare_precipitation.py',str(staging),'--radius',str(max(args.radius*1.3,args.feature_radius_km*1300)),*cache]),
        ('Reading native canopy-height evidence for treelines and tree sizes', ['prepare_canopy.py',str(staging),'--radius',str(max(args.radius*1.3,args.feature_radius_km*1300)),*cache]),
        ('Reading regional forest leaf-type evidence', ['prepare_forest_type.py',str(staging),'--radius',str(max(args.radius*1.3,args.feature_radius_km*1300)),*cache]),
        ('Reading bounded wetland classification and mapping-date evidence', ['prepare_wetlands.py',str(staging),'--radius',str(max(args.radius*1.3,args.feature_radius_km*1000)),*cache]),
        ('Placing vegetation within mapped tree cover', ['generate_vegetation.py', str(staging)]),
        ('Classifying close-up ground materials', ['prepare_surface_mask.py', str(staging)]),
        ('Placing shrubs within mapped scrub and shrubland', ['generate_shrubs.py',str(staging)]),
        ('Placing terrain-supported boulders and stone clusters', ['generate_rocks.py',str(staging)]),
        ('Fitting varied exposed-rock outcrops to the rendered terrain', ['generate_outcrops.py',str(staging),'--diverse']),
        ('Fitting smaller rock patches beside supported lake shores', ['generate_shore_outcrops.py',str(staging)]),
        ('Fitting fallen logs to mapped woodland and terrain', ['prepare_deadwood.py',str(staging)]),
        ('Generating mapped and explicitly inferred street lighting', ['generate_urban_lighting.py', str(staging)]),
        ('Building mapped and evidence-anchored inferred overhead utilities', ['generate_utilities.py', str(staging)]),
    ]
    if args.context_radius_km:
        steps.append(('Preparing distant terrain, imagery and mapped marine water', ['prepare_surroundings.py' if legacy else 'prepare_surroundings_v2.py','--scene',str(staging),'--output-scene',str(staging),'--radius',str(args.context_radius_km*1000),*cache]))
        steps.append(('Refining eligible surrounding terrain from finer elevation', ['prepare_best_context.py',str(staging),'--quality',args.quality,*cache]+(['--feature-radius-m',str(args.feature_radius_km*1000)] if args.feature_radius_km else [])))
        if args.feature_radius_km:
            steps.append(('Preparing surrounding buildings, tree cover and sharper imagery', ['prepare_context_features.py' if legacy else 'prepare_context_features_v2.py','--scene',str(staging),'--output-scene',str(staging),'--radius',str(args.feature_radius_km*1000),'--tree-spacing',str(args.tree_spacing),*cache]+([] if legacy or getattr(args,'feature_budget','standard')=='standard' else ['--feature-budget',args.feature_budget])))
            steps.append(('Extending physical ground materials into the nearby surroundings', ['prepare_context_ground.py',str(staging)]))
            steps.append(('Preparing bounded, nearby woodland and scrub detail', ['prepare_understory.py',str(staging),'--dense']))
            steps.append(('Preparing camera-local forest and surrounding grass support', ['prepare_forest_grass.py',str(staging),'--output',str(staging)]))
    # Decide basin geometry before vegetation/ground/rock anchors are fitted.
    # Wetness then binds to the final rendered heights and classification.
    basin=bool(getattr(args,'generated_lakebeds',False))
    index=next(i for i,(_,command) in enumerate(steps) if command[0]=='generate_building_details.py')
    script='prepare_lake_bed.py' if basin else 'prepare_lake_visibility.py'
    steps.insert(index,('Generating explicitly estimated lakebeds' if basin else 'Keeping lake cutouts beneath water', [script,str(staging),'--output',str(staging)]))
    if bool(getattr(args,'wet_banks',False)):
        steps.append(('Preparing continuous wet shores and submerged ground', ['prepare_lake_wetness.py',str(staging),'--output',str(staging),'--enable-material']))
    steps.append(('Checking dated wetland water-stage evidence where datum and coverage agree', ['prepare_eden_stage.py',str(staging),'--utc',args.utc,'--radius',str(min(5000,max(args.radius*1.3,args.feature_radius_km*1000))),*cache]))
    steps.append(('Meshing supported potential wetland inundation above display terrain', ['prepare_wetland_water.py',str(staging),'--output',str(staging)]))
    if bool(getattr(args,'wet_banks',False)):
        steps.append(('Preparing dated wet-ground appearance where natural-ground evidence supports it', ['prepare_stage_wetness.py',str(staging),'--output',str(staging)]))
    if getattr(args,'horizon_radius_km',0):
        steps.append(('Preparing the extended skyline', ['prepare_horizon_auto.py',str(staging),'--radius-km',str(args.horizon_radius_km),*cache]))
    if getattr(args,'building_diversity',False):
        for _,command in steps:
            if command[0] in ('generate_building_details.py','prepare_context_features.py','prepare_context_features_v2.py'):
                command+=['--building-diversity','--building-seed',str(args.building_seed)]
    if getattr(args,'wall_appearance',False):
        wall_index=next((i+1 for i,(_,command) in enumerate(steps) if command[0] in ('prepare_context_features.py','prepare_context_features_v2.py')),len(steps))
        steps.insert(wall_index,('Preparing detailed building wall appearance', ['prepare_building_walls.py',str(staging)]))
    if getattr(args,'roof_appearance',False):
        # Context structures/walls first; roof source must settle before any
        # context ground, understory, forest grass or final appearance proofs.
        predecessors={'generate_roof_furnishings.py','prepare_context_features.py','prepare_context_features_v2.py','prepare_building_walls.py'}
        roof_index=max(i+1 for i,(_,command) in enumerate(steps) if command[0] in predecessors)
        steps.insert(roof_index,('Preparing shared building roof surfaces', ['prepare_building_roofs.py',str(staging)]))
    if not getattr(args,'legacy_urban_ground',False):
        steps.append(('Preparing mapped urban paving with preserved surface evidence', ['prepare_urban_ground.py',str(staging),*cache]))
    if getattr(args,'urban_canopy',False):
        steps.append(('Adding source-supported extra trees where maps and imagery agree', ['prepare_urban_canopy_optional.py',str(staging),'--profiles',args.urban_canopy_profiles]))
    if getattr(args,'pedestrian_surfaces',False):
        steps.append(('Preparing mapped footways and final ground-cover exclusions for runtime terrain', ['prepare_pedestrian_optional.py',str(staging),'--terrain-mode','runtime']))
    if getattr(args,'ground_albedo',False):
        steps.append(('Preparing natural ground shading from the final surface materials', ['prepare_ground_albedo_optional.py',str(staging),'--terrain-mode','runtime']))
    # last: every water / road / apron geometry exists; the original imagery stays the provenance and hash-bound input
    # Photographed vehicles / aircraft / vessels removed from the imagery (de-ghosting): the core area by default; the
    # surrounding rings (features collar ~1.1 m/px, seam collar, horizon) only on request - a parked car there is a
    # 4 x 2 pixel speck seen from the core, while its OWL pass and inpainting were the longest step of dense places.
    if getattr(args,'deghost','core')!='off':
        steps.append(('Removing photographed vehicles, aircraft and vessels from the core'+(' and surrounding' if args.deghost=='all' else '')+' imagery',
                      ['imagery_deghost_v1.py',str(staging),*(['--rings'] if args.deghost=='all' else []),'--write']))
    return steps


# network-bound location steps (and the steps their inputs need): what --prefetch-only runs
PREFETCH_STEPS = {'prepare_scene.py', 'inspect_sources.py', 'prepare_rasters.py', 'prepare_cog_imagery.py', 'location_imagery_v1.py',
                  'location_elevation_v1.py', 'enrich_geography.py', 'prepare_best_imagery.py', 'prepare_vegetation_evidence.py',
                  'prepare_ecology.py', 'prepare_precipitation.py', 'prepare_canopy.py', 'prepare_forest_type.py', 'prepare_wetlands.py',
                  'prepare_landcover.py', 'generate_building_details.py', 'prepare_surroundings_v2.py', 'prepare_best_context.py',
                  'prepare_context_features_v2.py', 'prepare_eden_stage.py'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--utc', default=None, help='Scene UTC; when given it also selects the imagery season (default: now, representative imagery season)')
    parser.add_argument('--legacy-acquisition',action='store_true',help='Reproduce pre-v2 acquisition (v1 surroundings/context features/inland water, baseline imagery)')
    parser.add_argument('--us-opr',action='store_true',help='CONUS: replace the 3DEP core with USGS OPR bare earth (the fine context collar is then retained coarse)')
    parser.add_argument('--latitude', type=float, required=True)
    parser.add_argument('--longitude', type=float, required=True)
    parser.add_argument('--radius', type=float, default=500)
    parser.add_argument('--context-radius-km', type=float, default=10)
    parser.add_argument('--horizon-radius-km',type=float,default=0)
    parser.add_argument('--feature-radius-km', type=float, default=2)
    parser.add_argument('--feature-budget', choices=('standard','city'), default='standard', help='Opt-in city: a 4x display budget for the surrounding-building collar (3-4 km around a dense downtown); tools/context_budget_v1.py')
    parser.add_argument('--tree-spacing', type=float, default=12)
    parser.add_argument('--cache-gib', type=float, default=64)  # persistent download cache shared by builds (was 2: LRU evicted neighbouring tiles)
    parser.add_argument('--image-size', type=int, default=1024)
    parser.add_argument('--quality', choices=['native', 'preview'], default='native')
    parser.add_argument('--generated-lakebeds',action='store_true',help='Generate explicitly unmeasured basin depths where a mapped lake has only DEM surface fill')
    parser.add_argument('--wet-banks',action='store_true',help='Prepare wet ground materials; requires the enhanced renderer')
    parser.add_argument('--building-diversity',action='store_true',help='Opt-in piecewise-planar roof forms and bounded inferred-only wall heights')
    parser.add_argument('--legacy-urban-ground',action='store_true',help='Keep the previous imagery fallback for unclassified urban ground; skip optional mapped paving')
    parser.add_argument('--building-seed',type=int,default=42)
    parser.add_argument('--wall-appearance',action='store_true',help='Opt-in audited building wall roles and linear albedo; requires accepted source/material receipts')
    parser.add_argument('--roof-appearance',action='store_true',help='Opt-in audited shared core/context roof material roles and intended colour; preserve geometry')
    parser.add_argument('--urban-canopy',action='store_true',help='Optional extra trees from maps and independent vegetation imagery; retain original scene when evidence is unavailable')
    parser.add_argument('--urban-canopy-profiles',default='data/assets/vegetation/wall_appearance_v1_profiles/sway_v1.json')
    parser.add_argument('--pedestrian-surfaces',action='store_true',help='Opt-in mapped concrete/asphalt footways with runtime terrain only; reuse the acquired paving source')
    parser.add_argument('--deghost',choices=('off','core','all'),default='core',help='Remove photographed vehicles / aircraft / vessels from the imagery: '
                        'off; core (the detailed area, default); all (also the surrounding rings - slow on dense places)')
    parser.add_argument('--prefetch-only',action='store_true',help='Warm the download caches for this place (network-bound steps only, low priority); no scene is published')
    parser.add_argument('--ground-albedo',action='store_true',help='Opt-in natural grass/soil shading for runtime terrain; preserve geographic colour and existing surface classes')
    args = parser.parse_args()
    if getattr(args,'deghost','core')!='all':os.environ['TT_OWL_AHEAD']='0'  # the features-collar OWL pass serves ring de-ghosting only
    args.utc_explicit=args.utc is not None
    if args.utc is None:args.utc=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    if args.pedestrian_surfaces and args.legacy_urban_ground:parser.error('Mapped footways require the retained paving source; remove --legacy-urban-ground or disable --pedestrian-surfaces')
    if not -(2**31)<=args.building_seed<2**31:parser.error('Building seed must be signed32-bit')
    try:parse_utc(args.utc)
    except ValueError as error:parser.error(str(error))
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.name):
        parser.error('Invalid scene name')
    if not all(math.isfinite(v) for v in (args.latitude,args.longitude,args.radius,args.cache_gib)) or not 50<=args.radius<=MAX_RADIUS_M or args.cache_gib<=0:
        parser.error('Require finite coordinates, radius 50â€“%g m and a positive cache budget' % MAX_RADIUS_M)
    if abs(args.latitude)>85 or abs(args.longitude)>180:
        parser.error('Coordinates must lie within Â±85 latitude and Â±180 longitude')
    if not math.isfinite(args.context_radius_km) or (args.context_radius_km!=0 and not 2<=args.context_radius_km<=20):
        parser.error('Distant scenery radius must be 0 (off), or 2â€“20 km')
    if not math.isfinite(args.horizon_radius_km) or (args.horizon_radius_km!=0 and not 20<=args.horizon_radius_km<=150):
        parser.error('Skyline radius must be 0 (off), or 20â€“150 km')
    if args.horizon_radius_km and (not args.context_radius_km or args.horizon_radius_km<args.context_radius_km+2):
        parser.error('Enable nearby scenery and keep the skyline at least 2 km beyond it')
    if not math.isfinite(args.feature_radius_km) or (args.feature_radius_km!=0 and not 1<=args.feature_radius_km<=5):
        parser.error('Surrounding buildings/trees radius must be 0 (off), or 1â€“5 km')
    if not math.isfinite(args.tree_spacing) or not 8<=args.tree_spacing<=30:
        parser.error('Surrounding tree spacing must be 8â€“30 m')
    if not args.context_radius_km:args.feature_radius_km=0
    if args.feature_radius_km and args.feature_radius_km>args.context_radius_km-.1:
        parser.error('Keep surrounding buildings/trees at least 0.1 km inside distant terrain')
    radius=max(args.radius*1.25,args.context_radius_km*1000)
    dy=radius/111000;dx=dy/math.cos(math.radians(args.latitude))
    try:validate_bbox([args.longitude-dx,args.latitude-dy,args.longitude+dx,args.latitude+dy])
    except ValueError as error:parser.error(str(error))
    directory = ROOT/'data/scenes'
    directory.mkdir(parents=True, exist_ok=True)
    state_dir = ROOT/'data/preparation'
    state_dir.mkdir(parents=True, exist_ok=True)
    status_path = state_dir/(args.name+'.status.json')
    log_path = state_dir/(args.name+'.log')
    def status(state, message):
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'state': state, 'message': message, 'updated_unix_s': time.time()}), encoding='utf-8')
        replace_with_retry(temporary, status_path)
    fd, filename = tempfile.mkstemp(prefix=args.name+'_', suffix='.json', dir=directory)
    os.close(fd)
    staging = Path(filename)
    steps = preparation_steps(args, staging, state_dir/(args.name+'.catalog.json'))
    if args.prefetch_only:
        # cache warm-up for a place the demo may build next (tools/demo_prefetch_v1.py): only the steps that download (and
        # the ones they need), at low priority; nothing is published and the staging copy is removed
        steps=[(m,c) for m,c in steps if c[0] in PREFETCH_STEPS]
        try:
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # inherited by the step processes
        except Exception:
            pass
        os.environ.setdefault('TT_SPECULATE','0'); os.environ.setdefault('TT_GRAPH_WORKERS','4')
    try:
        from speedlog_v1 import SpeedLog
        speed=SpeedLog.from_env()   # TT_SPEEDLOG: per-step timing (tools/speedlog_v1.py)
        trace=os.environ.get('TT_SCENE_TRACE')   # dependency tracing: keys each step reads / writes (tools/scene_trace_v1.py)
        from scene_io_v1 import key_hashes
        with log_path.open('a', encoding='utf-8') as log:  # retries (smaller distant rings) keep earlier attempts' logs
            log.write('\n==== prepare_location %s context %s km feature %s km\n'%(time.strftime('%Y-%m-%dT%H:%M:%S'),args.context_radius_km,args.feature_radius_km))
            # Dependency-graph execution of the same steps (tools/scene_dag_v1.py: independent steps overlap, each on its
            # own snapshot; validated against serial semantics). TT_BUILD_GRAPH=0, or a graph violation, runs serially.
            graph=os.environ.get('TT_BUILD_GRAPH','1')!='0' and not trace
            if graph:
                from scene_dag_v1 import run_graph,GraphViolation
                for attempt in range(2):  # a violation teaches the dependency table (and downloads are cached): retry once
                    try:
                        # location_imagery_v1 walks the whole scene (baseline-reference check) only when it replaces global
                        # baseline imagery; a CONUS chain has no global raster step, so it keeps the regional pipeline at once
                        run_graph(steps,staging,log,status,lambda tool:STEP_TIMEOUT_S.get(tool,600),speed=speed,
                                  not_star=('location_imagery_v1.py',) if conus(args.latitude,args.longitude) else ())
                        steps=[];break
                    except GraphViolation as violation:
                        log.write('\n==== graph violation (attempt %d): %s\n'%(attempt+1,violation));log.flush()
                        staging.write_bytes(b'')
            for message, command in steps:
                status('preparing', message)
                runner=([str(TOOLS/'scene_trace_v1.py'),trace] if trace else [])+[str(TOOLS/'perf_shim_v1.py')]
                before={}
                if trace and staging.exists() and staging.stat().st_size:
                    before=key_hashes(json.loads(staging.read_bytes()))
                with (speed.step(command[0],message,'location') if speed else open(os.devnull)) as rec:
                    result = subprocess.run([sys.executable, *runner, str(TOOLS/command[0]), *command[1:]], stdout=log, stderr=subprocess.STDOUT, timeout=STEP_TIMEOUT_S.get(command[0],600), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    if speed:rec['exit']=result.returncode
                if trace and staging.exists() and staging.stat().st_size:
                    after=key_hashes(json.loads(staging.read_bytes()))
                    with open(trace,'a',encoding='utf-8') as fh:
                        fh.write(json.dumps({'tool':command[0],'writes':sorted(k for k in after if after[k]!=before.get(k)),'removes':sorted(k for k in before if k not in after)})+'\n')
                if result.returncode:
                    raise RuntimeError(message+' failed; see '+str(log_path))
        if args.prefetch_only:
            staging.unlink(missing_ok=True); status('complete','Prefetched downloads for this place'); return
        ground_message=''
        if args.ground_albedo:
            from prepare_ground_albedo_optional import requested_cache_ready
            ground_scene=json.loads(staging.read_bytes())
            if not requested_cache_ready(ground_scene):raise RuntimeError('Natural ground shading did not complete; previous cached scene retained')
            profile=json.loads((ROOT/ground_scene['ground_albedo']['file']).read_bytes())
            ground_message=' Natural ground shading prepared.' if any(r['enabled'] for r in profile['roles'].values()) else ' Natural ground shading checked; source imagery retained.'
        if args.roof_appearance:
            from prepare_building_roofs import requested_cache_ready as roofs_ready
            if not roofs_ready(json.loads(staging.read_bytes())):
                raise RuntimeError('Roof surfaces did not complete; previous cached scene retained')
        replace_with_retry(staging, directory/(args.name+'.json'))
        prepared=json.loads((directory/(args.name+'.json')).read_text())
        imagery=prepared['terrain']['imagery_source']
        regional=imagery.get('provider')=='DRCOG DRAPP 2022'
        quality=('USGS elevation / DRAPP regional imagery'+(' (runtime texture resolution capped)' if imagery.get('runtime_resolution_capped') else '') if regional else ('source-resolution USGS/NAIP rasters' if args.quality=='native' else 'preview rasters')) if conus(args.latitude,args.longitude) else ('swissALTI3D / SWISSIMAGE regional rasters; output resolution caps and source accuracy recorded' if prepared.get('raster_profile',{}).get('id')=='swiss_open' else 'global baseline 30 m DSM / 10 m Sentinel-2; regional high-resolution discovery pending')
        relief=prepared.get('surroundings',{}).get('fine_elevation_status',{}).get('message','')
        if prepared.get('raster_profile',{}).get('regional_imagery',{}).get('id')=='ign_pnoa':
            height='aligned IGN 5 m terrain' if prepared.get('raster_profile',{}).get('regional_elevation',{}).get('id')=='ign_mdt05_egm2008' else 'global 30 m DSM'
            quality=height+' / open PNOA aerial imagery; sampled acquisition GSD and capped display spacing recorded separately'
        skyline=prepared.get('distant_horizon_status',{}).get('message','')
        urban_status=prepared.get('urban_paving_preparation',{}).get('status')
        urban_message=''
        if urban_status=='source_unavailable':
            urban_message=' Mapped paving unavailable; source imagery retained.'
        elif urban_status=='ready':
            core_paving=prepared.get('ground_materials',{}).get('urban_paving')
            context_paving=prepared.get('surroundings',{}).get('features',{}).get('ground_materials',{}).get('urban_paving')
            urban_message=' Mapped paving prepared.' if core_paving or context_paving else ' Mapped paving checked; no supported coverage.'
        wall_message=' Detailed buildings prepared.' if args.wall_appearance and prepared.get('building_wall_appearance') else ''
        roof_message=' Roof surfaces prepared.' if args.roof_appearance and prepared.get('building_roof_surface') else ''
        canopy_message=(' '+prepared.get('urban_canopy_preparation',{}).get('message','')) if args.urban_canopy else ''
        footway_message=''
        if args.pedestrian_surfaces:
            paths=prepared.get('pedestrian_surfaces')
            footway_message=(' Prepared '+str(paths['ways'])+' mapped footways (runtime terrain).') if paths else ' '+prepared.get('pedestrian_surface_preparation',{}).get('message','Mapped footway result missing.')
        chosen=prepared.get('location_imagery_v1',{})
        if chosen.get('status')=='replaced':
            quality=('global 30 m DSM / '+chosen['core_provider']+(' (season: '+chosen['season']['policy']['rule'].split(':')[0]+')' if not chosen.get('core_provider_id') else ''))
        elevation=prepared.get('location_elevation_v1',{})
        if elevation.get('status')=='replaced':
            quality=quality.replace('global 30 m DSM',elevation['provider']+' bare-earth DTM')
        status('complete', 'Scene ready: '+quality+', inferred roofs and tree cover. '+relief+' '+skyline+urban_message+wall_message+roof_message+canopy_message+footway_message+ground_message+' Regional source discovery and ecology remain under development.')
    except Exception as error:
        status('failed', str(error))
        raise
    finally:
        staging.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
