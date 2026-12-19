"""Run a bounded real-engine RGB export; keep its exact run and log paths."""
from tt_paths import UE_EDITOR  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import argparse
import datetime
import json
import math
from pathlib import Path
import os
import subprocess
from render_diagnostics import material_warnings,stable_sampling_audit
ROOT=Path(__file__).resolve().parents[1]
_SCENES={}
def load_scene(path):
    """Parse a prepared scene once per process (large scenes take seconds to parse; the file is not modified during a run)."""
    key=str(path)
    if key not in _SCENES:_SCENES[key]=json.loads(Path(path).read_bytes())
    return _SCENES[key]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',default='online_suburb');p.add_argument('--scene-directory',type=Path,default=ROOT/'data/scenes',help='Prepared scene directory, including isolated review fixtures');p.add_argument('--runtime',action='store_true');p.add_argument('--duration',type=float,default=.4)
    p.add_argument('--width',type=int,default=640);p.add_argument('--height',type=int,default=400);p.add_argument('--fps',type=int,default=30);p.add_argument('--samples',type=int,default=8)
    p.add_argument('--count',type=int,default=4);p.add_argument('--view',type=int,default=7);p.add_argument('--exposure',type=float,default=.002);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--iso',type=float,default=200);p.add_argument('--aperture',type=float,default=8)
    p.add_argument('--timeout',type=int,default=600,help='Bounded native export timeout in seconds,30–3600')
    p.add_argument('--focal-length',type=float);p.add_argument('--focus-distance',type=float)
    p.add_argument('--native-wind',action='store_true');p.add_argument('--tree-wind-strength',type=float,default=15)
    p.add_argument('--tree-root-audit',action='store_true');p.add_argument('--shrub-clock',type=float);p.add_argument('--shrub-wind-off',action='store_true')
    p.add_argument('--legacy-wetland',action='store_true')
    p.add_argument('--wetland-voxel',action='store_true')
    p.add_argument('--wetland-area',action='store_true',help='Retain the previous area-preserving wetland crowns')
    p.add_argument('--stable-render-sampling',action='store_true',help='Repeat stochastic shader samples within each shutter; diagnostic, not sensor noise')
    p.add_argument('--independent-render-sampling',action='store_true',help='Use the previous advancing MRQ stochastic sample sequence')
    p.add_argument('--expect-terrain-mode',choices=['native','runtime'],help='Require the recorded terrain implementation, independently of wind mode')
    p.add_argument('--nanite-max-pixels-per-edge',type=float,help='Diagnostic geometric-error control, process only')
    p.add_argument('--motion-blur-quality',type=int,choices=range(0,5),help='Diagnostic: r.MotionBlurQuality (0 = no motion blur), process only')
    p.add_argument('--cvar',action='append',default=[],help='Diagnostic console variable "name value" (repeatable), process only')
    p.add_argument('--grass-tufts',action='store_true')
    p.add_argument('--grass-range',type=float)
    p.add_argument('--camera-position',nargs=3,type=float);p.add_argument('--camera-look-at',nargs=3,type=float)
    p.add_argument('--camera-path',type=Path,help='Version 1 two-pose ENU camera path JSON')
    p.add_argument('--tracks-only',action='store_true');p.add_argument('--cancel-after',type=float)
    p.add_argument('--radar-geometry',type=Path,help='Shape labels v1: radar position per time (radar_geometry.json, scene ENU) for the radar line-of-sight label pass (-TTRadarGeometry); needs --labels')
    p.add_argument('--labels',action='store_true',help='Dataset labels v1: after the RGB pass render semantic stencil/depth/normals/velocity + instance registry (labels/; tools/labels_v1.py)')
    p.add_argument('--raw-optics',action='store_true',help='Dataset optics v2: vignette / grain / bloom / fringe / lens flare / eye adaptation / tone curve off; RGB as linear half-float EXR')
    p.add_argument('--ortho-camera',type=Path,help='Dataset optics v2: JSON {center_e_m, center_n_m, height_m, width_m, px}; third pass = nadir orthographic RGB (images/ortho)')
    p.add_argument('--utc');p.add_argument('--static-water',action='store_true');p.add_argument('--map')
    p.add_argument('--lake-wind',type=float);p.add_argument('--lake-wind-from',type=float);p.add_argument('--lake-clock',type=float)
    p.add_argument('--substrate',action='store_true');p.add_argument('--wet-film',action='store_true')
    p.add_argument('--repeat',type=int,default=1,choices=[1,2,3],help='Diagnostic consecutive exports without rebuilding the scene')
    p.add_argument('--fleet',type=Path);p.add_argument('--ships',type=int);p.add_argument('--large-ships',type=int);p.add_argument('--aircraft',type=int)
    p.add_argument('--aircraft-model');p.add_argument('--boat-model');p.add_argument('--large-ship-model')
    p.add_argument('--aircraft-paint',choices=['Source','Varied','White','Blue','Red','Yellow','Gray'],default='Source')
    p.add_argument('--human-clip',type=Path,help='Prepared scene-bound explicit-clock human landmark clip')
    p.add_argument('--human-skeletal',type=Path,help='Actual imported normal-human skeletal proof')
    p.add_argument('--people',type=int,default=0,help='Prepare this many seeded adults on verified routes in the selected scene')
    p.add_argument('--people-seed',type=int,default=42)
    p.add_argument('--human-height-range',nargs=2,type=float,metavar=('MIN_M','MAX_M'),default=(1.55,1.9))
    p.add_argument('--people-surface',choices=['auto','mixed','sidewalk','terrain'],default='auto')
    p.add_argument('--people-terrain-mode',choices=['runtime','native'],default='runtime',help='Required actual terrain implementation; independently checked in the run')
    p.add_argument('--people-radius',type=float,default=250,help='Route-centre placement radius around scene origin, metres')
    p.add_argument('--people-focus',help='Frame this prepared person with a cleared 28mm camera; other people remain active')
    p.add_argument('--crowd',type=Path,help='Prepared crowd_navigation_v1 file (tools/prepare_crowd_v1.py)')
    p.add_argument('--crowd-count',type=int,help='Midday crowd size before the time-of-day factor (default: file recommendation)')
    p.add_argument('--crowd-seed',type=int);p.add_argument('--crowd-time-of-day',type=int,choices=[0,1])
    p.add_argument('--crowd-assets',choices=['v5','v7'],help='crowd asset set (default: the runtime default v7 = Rocketbox avatars + mocap; v5: MakeHuman set, -TTCrowdAssetsV5)')
    p.add_argument('--crowd-locomotion',help='crowd v5 locomotion rate multipliers, e.g. "jog=3,sneak=200,crawl=200" (scenario flags)');p.add_argument('--crowd-jaywalk',type=float)
    p.add_argument('--wildlife',type=Path,help='Prepared wildlife_v1 file (tools/prepare_wildlife_v1.py)');p.add_argument('--wildlife-seed',type=int)
    p.add_argument('--wildlife-all-groups',action='store_true',help='Ignore the activity (time of day / season) thinning of prepared groups')
    p.add_argument('--ground-catalog',type=Path);p.add_argument('--ground-model');p.add_argument('--ground-paint',choices=['Source','Varied','White','Blue','Red','Yellow','Gray','Black','Green'])
    p.add_argument('--aircraft-wind',action='store_true',help='Prepared powered fixed-wing clips with explicit weather inputs')
    p.add_argument('--aircraft-wind-u10',type=float);p.add_argument('--aircraft-wind-from',type=float)
    p.add_argument('--aircraft-wind-roughness',type=float);p.add_argument('--aircraft-turbulence-rms',type=float)
    p.add_argument('--aircraft-wind-seed',type=int);p.add_argument('--aircraft-wind-warmup',type=float);p.add_argument('--aircraft-max-crab',type=float)
    p.add_argument('--fleet-ui-audit',action='store_true',help='Construct the actual model/paint controls during the native diagnostic')
    p.add_argument('--no-ship-wakes',action='store_true');p.add_argument('--legacy-vessel-water',action='store_true')
    p.add_argument('--kelvin-dir',type=Path,help='folder of kelvin_<fleet id>.json/.bin ship-wave fields (tools/ocean_mesh/wake_field.py) bound to the spectral water')
    p.add_argument('--linear-ship-seakeeping',action='store_true',help='Experimental external hull-based steady wave response; offline preparation can be slow')
    p.add_argument('--coastal-macro-slopes-off',action='store_true',help='Diagnostic only: omit resolved coastal macro-wave normals, preserving displacement and roughness')
    p.add_argument('--coastal-optical-audit',action='store_true',help='Read back coastal normal-control parameters at every shutter sample')
    p.add_argument('--spectral-ocean',action='store_true',help='Generated coastal spectrum; ships require matching pressure-driven prepared clips')
    p.add_argument('--ocean-grid',type=int,choices=[64,128,256,512])
    p.add_argument('--ocean-wind',type=float,help='10 m scenario wind speed, metres/second, 0..35')
    p.add_argument('--ocean-fetch',type=float,help='Deep-water JONSWAP scenario fetch, metres, 100..1000000')
    p.add_argument('--ocean-wind-from',type=float,help='Meteorological wind-from bearing, 0 inclusive to 360 exclusive')
    p.add_argument('--ocean-seed',type=int)
    p.add_argument('--ocean-foam-strength',type=float,help='Optical whitecap coverage multiplier, 0..2; not a force control')
    p.add_argument('--ocean-foam-threshold',type=float,help='Artistic crest/steepness threshold, .05..1')
    p.add_argument('--ocean-micro-detail',type=float,help='Optical capillary detail multiplier, 0..2')
    p.add_argument('--ocean-water-darkening',type=float,help='Optical water absorption/scattering darkening ratio, 1..8; does not alter waves')
    p.add_argument('--ocean-breakers',type=float,help='Optical crest/spray appearance strength, 0..2; does not solve nonlinear breaking forces')
    p.add_argument('--ocean-controls-audit',action='store_true',help='Exercise actual ocean controls and one apply/rebuild before capture')
    p.add_argument('--coastal-detail-off',action='store_true',help='Diagnostic: retain the original coarse runtime coastal mesh')
    p.add_argument('--coastal-detail-radius',type=float,help='Runtime coastal refinement radius, metres,128..4096')
    p.add_argument('--coastal-edge-pixels',type=float,help='Runtime coastal projected edge target,2..32 pixels')
    p.add_argument('--coastal-triangle-budget',type=int,help='Additional coastal triangles,64000..4000000')
    p.add_argument('--coastal-contact-scale',type=float,help='Ship-contact tessellation target multiplier,.5..2')
    p.add_argument('--ocean-geometry-lod-off',action='store_true',help='Diagnostic: omit mesh-footprint height filtering')
    p.add_argument('--water-reflections',type=int,choices=[0,1,2,3],help='Diagnostic Single Layer Water reflection path: disabled/default/captures/SSR')
    p.add_argument('--water-reflection-denoising',type=int,choices=[0,1],help='Process-only Single Layer Water reflection denoising diagnostic')
    p.add_argument('--water-reflection-reconstruction',type=int,choices=[0,1],help='Process-only Single Layer Water screen-space reflection reconstruction diagnostic')
    p.add_argument('--water-distance-field-shadow',type=int,choices=[0,1],help='Diagnostic water distance-field shadow switch,process only')
    p.add_argument('--water-vsm-filtering',type=int,choices=[0,1],help='Diagnostic separated water directional-light filtering switch,process only')
    p.add_argument('--cloud-shadow-map',type=int,choices=[0,1],help='Diagnostic native cloud shadow map switch,process only')
    p.add_argument('--cloud-preset',choices=['off','clear','cumulus','stratus','storm','cirrus','fair','broken','overcast','auto'],help="'auto': deterministic climate/season/solar-hour scenario (tools/sky_presets_v2.py; needs --utc)")
    p.add_argument('--cloud-model',choices=['v1','v2','v3','v4'],help='Cloud density model: v4 (default, except the accepted storm which stays v1: eroded cumulus + uncinus/fibratus cirrus), v3 previous; v2 older procedural model; v1 for legacy/diagnostics')
    p.add_argument('--cloud-quality',choices=['fast','balanced','high'])
    p.add_argument('--cloud-sampling-max',type=int,choices=[192,768],help='Bounded diagnostic clone: fixed78.125m filter, primary ray budget only')
    p.add_argument('--cloud-lattice-orientation',type=int,choices=[0,1],help='Diagnostic-only 3D noise orientation; requires cumulus and sampling-max768')
    p.add_argument('--cloud-weather-depth',type=int,choices=[0,1],help='Diagnostic-only altitude shear of2D weather; requires cumulus and sampling-max768, no lattice option')
    p.add_argument('--cloud-volume-weather',type=int,choices=[0,1],help='Diagnostic-only existing Shape128.G broad3D weather; requires cumulus and sampling-max768, no other field diagnostic')
    p.add_argument('--cloud-sky-ao-off',action='store_true',help='Diagnostic: disable cloud ambient occlusion of skylight')
    p.add_argument('--cloud-seed',type=int)
    p.add_argument('--cloud-coverage',type=float);p.add_argument('--cloud-base',type=float);p.add_argument('--cloud-thickness',type=float)
    p.add_argument('--cloud-extinction',type=float);p.add_argument('--cloud-wind',type=float);p.add_argument('--cloud-wind-from',type=float)
    p.add_argument('--cirrus-coverage',type=float);p.add_argument('--cirrus-base',type=float);p.add_argument('--cirrus-thickness',type=float)
    p.add_argument('--fog-off',action='store_true')
    p.add_argument('--fog-range',type=float);p.add_argument('--fog-reference',type=float);p.add_argument('--fog-height',type=float)
    p.add_argument('--fog-albedo',type=float);p.add_argument('--fog-phase',type=float);p.add_argument('--fog-distance',type=float)
    p.add_argument('--storm-effects',action='store_true');p.add_argument('--lightning',action='store_true')
    p.add_argument('--rain-amount',type=float);p.add_argument('--rain-seed',type=int);p.add_argument('--rain-wind',type=float);p.add_argument('--rain-wind-from',type=float);p.add_argument('--lightning-rate',type=float)
    p.add_argument('--lumen-reflection-screen-traces',type=int,choices=[0,1],help='Diagnostic Lumen screen tracing control, process only')
    p.add_argument('--ssr-quality',type=int,choices=[0,1,2,3,4],help='Diagnostic SSR quality, process only; zero disables SSR')
    p.add_argument('--wake-reset-test',action='store_true',help='Diagnostic three-run ships / no ships / ships source reset')
    p.add_argument('--refresh-tides',action='store_true',help='Exercise the same asynchronous download/validation path as the UI')
    p.add_argument('--filesystem-ddc',type=Path,help='Diagnostic private filesystem derived-data cache under Saved/DerivedDataCache; process only')
    p.add_argument('--fog-solar-shader-cache',type=Path,help='Opt-in verified local incident-fog shader profile under Saved')
    # dataset v2 (tools/run_dataset_v2.py): multi-clip sessions and fast fixed-step recording
    p.add_argument('--fast-record',action='store_true',help='Step the fixed 30 Hz recording faster than real time (-TTFastRecord; identical tracks)')
    p.add_argument('--dataset-session',type=Path,help='Session file (truthtracks_dataset_session_v1) this clip belongs to (-TTDatasetSession)')
    p.add_argument('--emit-command',type=Path,help='Resolve every input, write the Unreal command line (JSON) and exit without rendering')
    p.add_argument('--validate-run',type=Path,help='Validate an existing run directory (rendered by a session) instead of launching Unreal')
    p.add_argument('--validate-log',type=Path,help='The log of --validate-run (its session slice)')
    import seasons_v1 as SEAS;SEAS.add_arguments(p)  # seasons v1: --seasons auto|off, --seasonal-snow auto|off (docs/SEASONS_V1.md)
    import weather_conditions_v1 as WX;WX.add_arguments(p)  # weather v1: --weather auto|<scenario>, --time-of-day, surface overrides
    # night v1 (tools/night_v1.py, docs/NIGHT_V1.md): automatic whenever --utc puts the sun below +3 deg
    p.add_argument('--night',choices=['auto','off'],default='auto',help='Night v1 inputs (regional VIIRS sky glow, lamp-type priors, site lighting, lit-window shares) when the sun is below +3 deg')
    p.add_argument('--night-exposure',action='store_true',help='Night v1 camera program: shutter / ISO / aperture from the night illuminance prior and the sensor class limits')
    p.add_argument('--sensor-noise',choices=['auto','on','off'],default='auto',help='Photon-transfer sensor noise into <run>/sensor/rgb (tools/sensor_noise_v1.py); auto = on for night v1 runs')
    p.add_argument('--sensor-model',default='auto',help='Camera model for the night camera program and sensor noise (data/dataset/camera_models_v1.json, or virtual_36mm); auto by camera height')
    p.add_argument('--place-removed-objects',choices=['on','off'],default='on',help='static labelled 3D objects where imagery de-ghosting removed photographed ones (removed_objects_3d_v1)')
    a=p.parse_args()
    if a.place_removed_objects=='off':os.environ['TT_PLACE_REMOVED']='0'
    scene_path=(a.scene_directory/f'{a.scene}.json').resolve();stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%f');log=ROOT/'Saved/Logs'/('dataset_'+a.scene+'_'+stamp+'.log')
    SEAS.choose_weather(a,lambda:load_scene(scene_path))   # seasons v1: climatological snowpack when no weather scenario is given
    weather_state=WX.resolve_cli(a,scene_path,stamp,p)
    night_state=None
    if a.night=='auto' and a.utc and not a.tracks_only:
        import night_v1
        origin=load_scene(scene_path)['origin']
        if night_v1.celestial(origin['latitude'],origin['longitude'],datetime.datetime.fromisoformat(a.utc.replace('Z','+00:00')))['sun_altitude_deg']<3:
            cloud=a.cloud_preset if a.cloud_preset in night_v1.CLOUD_AMP else ((weather_state or {}).get('labels') or {}).get('cloud')
            weather_state,night_state=night_v1.resolve(scene_path,a.utc,cloud,a.fps,a.sensor_model,a.camera_position[2] if a.camera_position else 2.,weather_state,stamp,scene=load_scene(scene_path))
            if a.night_exposure:
                cam=night_state['camera'];a.exposure,a.iso,a.aperture=cam['exposure_s'],cam['render_iso'],cam['aperture']   # render headroom; sensor stage scales back
    people_preparation=None;people_camera_preparation=None
    if not 0<=a.people<=64:p.error('People count must be between 0 and 64')
    if a.people_focus and not a.people:p.error('--people-focus requires automatic --people')
    if a.people:
        if a.human_clip:p.error('Choose automatic --people or a prepared --human-clip')
        a.human_skeletal=a.human_skeletal or ROOT/'data/assets/humans/runtime_asset.json'
        if not a.human_skeletal.is_file():p.error('Import and publish a normal-human skeletal model before using --people, or supply --human-skeletal')
        if a.expect_terrain_mode and a.expect_terrain_mode!=a.people_terrain_mode:p.error('People and expected terrain modes disagree')
        from prepare_scene_people import prepare as prepare_people
        try:
            people_preparation=prepare_people(scene_path,ROOT/'Saved/Diagnostics'/('scene_people_export_'+stamp),
                count=a.people,seed=a.people_seed,duration=a.duration,hz=60,surface=a.people_surface,
                terrain_mode=a.people_terrain_mode,placement_radius=a.people_radius,
                min_stature=a.human_height_range[0],max_stature=a.human_height_range[1])
        except (ValueError,OSError,KeyError) as error:p.error('Cannot prepare safe people: '+str(error))
        a.human_clip=ROOT/people_preparation['clip_file']
        if a.people_focus:
            if a.camera_path or a.camera_position or a.camera_look_at:p.error('Choose --people-focus or an explicit camera')
            if a.focal_length is not None and a.focal_length!=28:p.error('--people-focus uses a verified 28 mm camera; supply an explicit camera for other optics')
            from prepare_people_camera import write as prepare_people_camera
            try:
                people_camera_preparation=prepare_people_camera(scene_path,a.human_clip,
                    ROOT/'Saved/Diagnostics'/('scene_people_camera_export_'+stamp),[a.people_focus],a.people_terrain_mode)
            except (ValueError,OSError,KeyError) as error:p.error('Cannot frame the requested person safely: '+str(error))
            a.camera_path=ROOT/people_camera_preparation['camera_file'];a.focal_length=28
            selected=people_camera_preparation['selected']
            if a.focus_distance is None:a.focus_distance=math.dist(selected['position_enu_m'],selected['look_at_enu_m'])
        a.tree_root_audit=True;a.expect_terrain_mode=a.people_terrain_mode
    before=set((ROOT/'Saved/Runs').glob('*'))
    if (a.coastal_optical_audit or a.coastal_macro_slopes_off) and (a.tracks_only or a.cancel_after is not None or a.repeat!=1):p.error('Coastal optical diagnostics require one completed RGB export')
    if a.expect_terrain_mode and not a.tree_root_audit:p.error('Terrain-mode verification requires --tree-root-audit')
    command=[str(UE_EDITOR),str(ROOT/'TruthTracks.uproject'),a.map or ('/Game/Maps/TruthTracks' if a.runtime else '/Game/Maps/Generated/'+a.scene),
             '-game','-windowed','-ResX=960','-ResY=600','-unattended','-nosplash','-nosound','-TTDatasetTest',f'-TTView={a.view}',f'-TTCount={a.count}',f'-TTDuration={a.duration}',f'-TTImageWidth={a.width}',f'-TTImageHeight={a.height}',f'-TTImageFPS={a.fps}',f'-TTTemporalSamples={a.samples}',f'-TTExposureS={a.exposure}',
             '-TTScene='+scene_path.as_posix(),'-abslog='+log.as_posix()]
    if a.tracks_only:command[command.index('-TTDatasetTest')]='-TTTest'
    if a.labels:
        if a.tracks_only or a.cancel_after is not None or a.repeat!=1:p.error('--labels requires one completed RGB export')
        command.append('-TTLabels')
        if a.radar_geometry:command.append('-TTRadarGeometry='+a.radar_geometry.resolve().as_posix())  # shape labels v1: radar line of sight
    if a.raw_optics:command.append('-TTRawOptics')   # dataset optics v2 (TruthDatasetOptics.cpp): no lens effects, linear EXR RGB
    if a.ortho_camera:command.append('-TTOrthoCamera='+a.ortho_camera.resolve().as_posix())   # dataset optics v2: nadir ortho pass
    from fog_solar_profile import prepare_profile,native_arguments,verify_native_profile
    try:fog_solar_profile=prepare_profile(a.fog_solar_shader_cache,project_root=ROOT)
    except (ValueError,OSError,KeyError) as error:p.error(str(error))
    command+=native_arguments(fog_solar_profile)
    command.append('-noxgeshadercompile');exec_commands=[]
    if a.wet_film and not a.substrate:p.error('Experimental wet film requires --substrate')
    if sum([a.wetland_voxel,a.wetland_area,a.legacy_wetland])>1:p.error('Choose one wetland representation')
    if a.stable_render_sampling and a.independent_render_sampling:p.error('Choose one stochastic sampling sequence')
    if a.substrate:command+=['-ini:Engine:[/Script/Engine.RendererSettings]:r.Substrate=1','-ini:Engine:[/Script/Engine.RendererSettings]:r.Substrate.ProjectGBufferFormat=1']
    if a.wet_film:command.append('-TTWetFilm')
    sky_choice=None
    if a.cloud_preset=='auto':
        if not a.utc:p.error('--cloud-preset auto requires --utc')
        from sky_presets_v2 import choose_for_scene
        a.cloud_model=a.cloud_model if a.cloud_model in ('v2','v3','v4') else 'v4';sky_choice=choose_for_scene(scene_path,a.utc,a.cloud_seed or 0,int(a.cloud_model[1]));a.cloud_preset=sky_choice['preset']
        for option,key in [('cloud_coverage','coverage'),('cloud_base','base_m'),('cloud_wind','wind_mps'),('cloud_wind_from','wind_from_deg'),('cirrus_coverage','cirrus_coverage'),('cloud_seed','seed')]:
            if getattr(a,option) is None:setattr(a,option,sky_choice[key])
    if a.cloud_preset=='clear':a.cloud_preset='off'
    diagnostics=any(v is not None for v in (a.cloud_sampling_max,a.cloud_lattice_orientation,a.cloud_weather_depth,a.cloud_volume_weather))
    if a.cloud_preset is not None and a.cloud_model is None:a.cloud_model='v1' if diagnostics or a.cloud_preset=='storm' else 'v4'
    if a.cloud_model=='v1' and a.cloud_preset in ('fair','broken','overcast'):p.error('fair/broken/overcast presets need --cloud-model v2 or v3')
    if a.cloud_model in ('v2','v3','v4') and diagnostics:p.error('Cloud field/sampling diagnostics are v1-only')
    if a.cloud_model in ('v2','v3','v4') and a.cloud_preset not in (None,'off') and a.cloud_base is None:
        # V2 preset bases are heights above the scene origin, not sea level (mountain scenes).
        defaults={'cumulus':1300,'stratus':900,'storm':800,'cirrus':1100,'fair':1100,'broken':1300,'overcast':600}
        origin=load_scene(scene_path)['origin'];a.cloud_base=round(defaults[a.cloud_preset]+max(0.,float(origin.get('altitude_m',0.) or 0.)),1)
    if a.cloud_sampling_max is not None:
        if a.tracks_only or a.repeat!=1 or a.cloud_preset in (None,'off') or a.duration>1:p.error('Cloud sampling diagnostic requires one short RGB export and an explicit active cloud preset')
        command.append('-TTCloudSamplingMax='+str(a.cloud_sampling_max))
    if a.cloud_lattice_orientation is not None:
        if a.cloud_sampling_max!=768 or a.cloud_preset!='cumulus':p.error('Cloud lattice diagnostic requires cumulus and --cloud-sampling-max768')
        command.append('-TTCloudLatticeOrientation='+str(a.cloud_lattice_orientation))
    if a.cloud_weather_depth is not None:
        if a.cloud_sampling_max!=768 or a.cloud_preset!='cumulus' or a.cloud_lattice_orientation is not None:p.error('Weather-depth diagnostic requires cumulus and --cloud-sampling-max768 without lattice orientation')
        command.append('-TTCloudWeatherDepth='+str(a.cloud_weather_depth))
    if a.cloud_volume_weather is not None:
        if a.cloud_sampling_max!=768 or a.cloud_preset!='cumulus' or a.cloud_lattice_orientation is not None or a.cloud_weather_depth is not None:p.error('Volume-weather diagnostic requires cumulus and --cloud-sampling-max768 without another field diagnostic')
        command.append('-TTCloudVolumeWeather='+str(a.cloud_volume_weather))
    if a.utc:command.append('-TTUtc='+a.utc)
    seasons_state=SEAS.native(a,lambda:load_scene(scene_path),stamp,weather_state)   # seasons v1 tables (-TTSeasons)
    if seasons_state:command.append('-TTSeasons='+seasons_state['file'])
    command += [f'-TTISO={a.iso}',f'-TTAperture={a.aperture}']
    for value,name,low,high in [(a.focal_length,'TTFocalMm',10,200),(a.focus_distance,'TTFocusM',.1,100000)]:
        if value is not None:
            if not math.isfinite(value) or not low<=value<=high:p.error('Invalid camera option '+name)
            command.append('-'+name+'='+str(value))
    if a.native_wind:command+=['-TTNativeWind','-TTWindDispatchAudit',f'-TTTreeWindStrength={a.tree_wind_strength}']
    if a.tree_root_audit:command.append('-TTTreeRootAudit')
    if a.legacy_wetland:command.append('-TTLegacyWetland')
    if a.wetland_voxel:command.append('-TTWetlandVoxel')
    if a.wetland_area:command.append('-TTWetlandArea')
    if a.stable_render_sampling:command.append('-TTStableRenderSampling')
    if a.independent_render_sampling:command.append('-TTIndependentRenderSampling')
    if a.nanite_max_pixels_per_edge is not None:
        if not math.isfinite(a.nanite_max_pixels_per_edge) or not .05<=a.nanite_max_pixels_per_edge<=4:p.error('Nanite edge budget must be .05..4 pixels')
        exec_commands.append(f'r.Nanite.MaxPixelsPerEdge {a.nanite_max_pixels_per_edge}')
    if a.motion_blur_quality is not None:exec_commands.append(f'r.MotionBlurQuality {a.motion_blur_quality}')
    for cv in a.cvar:exec_commands.append(cv)
    if a.shrub_clock is not None:
        if not math.isfinite(a.shrub_clock) or a.shrub_clock<0:p.error('Shrub clock must be finite and nonnegative')
        command.append(f'-TTShrubClock={a.shrub_clock}')
    if a.shrub_wind_off:command.append('-TTShrubWindOff')
    if a.grass_tufts:command.append('-TTGrassTufts')
    if a.grass_range is not None:command.append(f'-TTGrassRange={a.grass_range}')
    if bool(a.camera_position)!=bool(a.camera_look_at):p.error('Supply both camera vectors')
    if a.camera_position:command+=['-TTCustomCamera']+[f'-TT{prefix}{axis}={value}' for prefix,vector in [('Camera',a.camera_position),('Look',a.camera_look_at)] for axis,value in zip('ENU',vector)]
    if a.camera_path:command.append('-TTCameraPath='+a.camera_path.resolve().as_posix())
    if a.static_water:command.append('-TTStaticWater')
    command.append('-TTAircraftPaint='+a.aircraft_paint)
    for flag,value in [('TTHumanClip',a.human_clip),('TTHumanSkeletal',a.human_skeletal),('TTGroundCatalog',a.ground_catalog)]:
        if value is not None:
            if not value.is_file():p.error('Missing prepared asset/motion file '+str(value))
            command.append('-'+flag+'='+value.resolve().as_posix())
    if a.ground_model:command.append('-TTGroundModel='+a.ground_model)
    if a.crowd is not None:
        if not a.crowd.is_file():p.error('Missing crowd file '+str(a.crowd))
        command.append('-TTCrowd='+a.crowd.resolve().as_posix())
        for flag,value in [('TTCrowdCount',a.crowd_count),('TTCrowdSeed',a.crowd_seed),('TTCrowdTimeOfDay',a.crowd_time_of_day),('TTCrowdLocomotion',a.crowd_locomotion),('TTCrowdJaywalk',a.crowd_jaywalk)]:
            if value is not None:command.append(f'-{flag}={value}')
        if a.crowd_assets=='v5':command.append('-TTCrowdAssetsV5')
    if a.wildlife is not None:   # wildlife v1 (Source/TruthTracks/TruthWildlife.cpp)
        if not a.wildlife.is_file():p.error('Missing wildlife file '+str(a.wildlife))
        command.append('-TTWildlife='+a.wildlife.resolve().as_posix())
        if a.wildlife_seed is not None:command.append(f'-TTWildlifeSeed={a.wildlife_seed}')
        if a.wildlife_all_groups:command.append('-TTWildlifeAllGroups')
    if a.ground_paint:command.append('-TTGroundPaint='+a.ground_paint)
    aircraft_options=[('TTAircraftWindU10',a.aircraft_wind_u10,0,60),('TTAircraftWindFrom',a.aircraft_wind_from,0,360),
        ('TTAircraftWindRoughness',a.aircraft_wind_roughness,1e-5,1),('TTAircraftTurbulenceRMS',a.aircraft_turbulence_rms,0,10),
        ('TTAircraftWindWarmup',a.aircraft_wind_warmup,5,120),('TTAircraftMaxCrab',a.aircraft_max_crab,5,60)]
    if not a.aircraft_wind and (a.aircraft_wind_seed is not None or any(value is not None for _,value,_,_ in aircraft_options)):
        p.error('Aircraft wind parameters require --aircraft-wind')
    if a.aircraft_wind:command.append('-TTAircraftWind')
    if a.aircraft_wind_seed is not None:
        if not -(2**31)<=a.aircraft_wind_seed<2**31:p.error('Aircraft wind seed must be a signed32-bit integer')
        command.append(f'-TTAircraftWindSeed={a.aircraft_wind_seed}')
    for name,value,low,high in aircraft_options:
        if value is not None:
            if not math.isfinite(value) or not low<=value<=high or (name=='TTAircraftWindFrom' and value==360):p.error('Invalid aircraft wind option '+name)
            command.append(f'-{name}={value}')
    if a.fleet_ui_audit:command.append('-TTFleetUIAudit')
    if a.no_ship_wakes:command.append('-TTNoShipWakes')
    if a.kelvin_dir:command.append('-TTKelvinDir='+str(a.kelvin_dir.resolve()).replace('\\','/'))
    if a.linear_ship_seakeeping:command.append('-TTLinearShipSeakeeping')
    if a.coastal_macro_slopes_off:command.append('-TTCoastalMacroSlopesOff')
    if a.coastal_optical_audit:command.append('-TTCoastalOpticalAudit')
    if a.spectral_ocean:command.append('-TTSpectralOcean')
    if a.spectral_ocean and a.linear_ship_seakeeping:p.error('Spectral water requires matching pressure-driven ship clips; legacy BEM clips use another wave model')
    if a.ocean_controls_audit and (not a.spectral_ocean or a.tracks_only):p.error('Ocean control audit requires a spectral RGB export')
    for option,value,low,high in [('ocean_wind',a.ocean_wind,0,35),('ocean_fetch',a.ocean_fetch,100,1e6),('ocean_wind_from',a.ocean_wind_from,0,360),('ocean_foam_strength',a.ocean_foam_strength,0,2),('ocean_foam_threshold',a.ocean_foam_threshold,.05,1),('ocean_micro_detail',a.ocean_micro_detail,0,2),('ocean_water_darkening',a.ocean_water_darkening,1,8),('ocean_breakers',a.ocean_breakers,0,2)]:
        if value is not None and (not math.isfinite(value) or value<low or value>high or (option=='ocean_wind_from' and value==high)):p.error(f'Invalid --{option.replace("_","-")}')
    if a.ocean_seed is not None and not -(2**31)<=a.ocean_seed<2**31:p.error('Ocean seed must be a signed 32-bit integer')
    ocean_options=[('TTOceanGrid',a.ocean_grid),('TTOceanWindU10',a.ocean_wind),('TTOceanFetchM',a.ocean_fetch),('TTOceanWindFrom',a.ocean_wind_from),('TTOceanSeed',a.ocean_seed),('TTOceanFoamStrength',a.ocean_foam_strength),('TTOceanFoamThreshold',a.ocean_foam_threshold),('TTOceanMicroDetail',a.ocean_micro_detail),('TTOceanWaterDarkening',a.ocean_water_darkening),('TTOceanBreakers',a.ocean_breakers)]
    if not a.spectral_ocean and any(value is not None for _,value in ocean_options):p.error('Ocean parameters require --spectral-ocean')
    for name,value in ocean_options:
        if value is not None:command.append(f'-{name}={value}')
    if a.ocean_controls_audit:command.append('-TTOceanControlsAudit')
    if a.cloud_preset is not None:command.append('-TTCloudPreset='+str(['off','cumulus','stratus','storm','cirrus','fair','broken','overcast'].index(a.cloud_preset)))
    if a.cloud_model is not None:command.append('-TTCloudModel='+a.cloud_model[1])
    if a.cloud_quality is not None:command.append('-TTCloudQuality='+str(['fast','balanced','high'].index(a.cloud_quality)))
    if a.cloud_sky_ao_off:command.append('-TTSkyCloudAOOff')
    if a.storm_effects:command.append('-TTStormEffects')
    if a.lightning:command.append('-TTLightning')
    command+=WX.native_args(weather_state,crowd=a.crowd is not None)
    if night_state:command+=night_v1.native_args(weather_state)
    if not a.storm_effects and (a.lightning or any(v is not None for v in (a.rain_amount,a.rain_seed,a.rain_wind,a.rain_wind_from,a.lightning_rate))):p.error('Rain and lightning controls require --storm-effects')
    if a.rain_seed is not None:
        if not -(2**31)<=a.rain_seed<2**31:p.error('Rain seed must be a signed 32-bit integer')
        command.append('-TTRainSeed='+str(a.rain_seed))
    for value,name,low,high in [(a.rain_amount,'TTRainAmount',0,1),(a.rain_wind,'TTRainWindMps',0,60),(a.rain_wind_from,'TTRainWindFrom',0,360),(a.lightning_rate,'TTLightningRateHz',0,1)]:
        if value is not None:
            if not math.isfinite(value) or not low<=value<=high:p.error('Invalid storm control '+name)
            command.append('-'+name+'='+str(value))
    if a.cloud_seed is not None:
        if not -(2**31)<=a.cloud_seed<2**31:p.error('Cloud seed must be a signed 32-bit integer')
        command.append('-TTCloudSeed='+str(a.cloud_seed))
    for option,name,low,high in [('cloud_coverage','TTCloudCoverage',0,1),('cloud_base','TTCloudBaseM',0,20000),('cloud_thickness','TTCloudThicknessM',100,20000),
        ('cloud_extinction','TTCloudExtinction',0,.15),('cloud_wind','TTCloudWind',0,100),('cloud_wind_from','TTCloudWindFrom',0,360),
        ('cirrus_coverage','TTCirrusCoverage',0,1),('cirrus_base','TTCirrusBaseM',1000,24000),('cirrus_thickness','TTCirrusThicknessM',100,10000),
        ('fog_range','TTFogRangeM',20,200000),('fog_reference','TTFogReferenceM',-500,20000),('fog_height','TTFogHeightM',10,20000),
        ('fog_albedo','TTFogAlbedo',0,1),('fog_phase','TTFogPhase',-.9,.9),('fog_distance','TTFogDistanceM',100,50000)]:
        value=getattr(a,option)
        if value is not None:
            if not math.isfinite(value) or not low<=value<=high:p.error('Invalid --'+option.replace('_','-'))
            command.append(f'-{name}={value}')
    if a.fog_off:command.append('-TTFogOff')
    if a.coastal_detail_off:command.append('-TTCoastalDetailOff')
    if a.ocean_geometry_lod_off:command.append('-TTOceanGeometryLodOff')
    for name,value,low,high in [('TTCoastalDetailRadiusM',a.coastal_detail_radius,128,4096),('TTCoastalEdgePixels',a.coastal_edge_pixels,2,32),
        ('TTCoastalTriangleBudget',a.coastal_triangle_budget,64000,4000000),('TTCoastalContactScale',a.coastal_contact_scale,.5,2)]:
        if value is not None:
            if not math.isfinite(value) or not low<=value<=high:p.error('Invalid coastal geometry option '+name)
            command.append(f'-{name}={value}')
    # Apply capture settings natively before provenance/track startup. Unreal's
    # ExecCmds can run after BeginPlay; retain its queries as separate evidence.
    if a.water_reflections is not None:
        command.append(f'-TTWaterReflectionMode={a.water_reflections}')
        exec_commands += [f'r.Water.SingleLayer.Reflection {a.water_reflections}','r.Water.SingleLayer.Reflection']
    for flag,name,value in [('TTWaterDFShadow','r.Water.SingleLayer.DistanceFieldShadow',a.water_distance_field_shadow),('TTWaterVSMFiltering','r.Water.SingleLayer.VSMFiltering',a.water_vsm_filtering),('TTCloudShadowMap','r.VolumetricCloud.ShadowMap',a.cloud_shadow_map)]:
        if value is not None:
            command.append(f'-{flag}={value}');exec_commands += [f'{name} {value}',name]
    if a.water_reflection_denoising is not None:exec_commands += [f'r.Water.SingleLayer.Reflection.Denoising {a.water_reflection_denoising}','r.Water.SingleLayer.Reflection.Denoising']
    if a.water_reflection_reconstruction is not None:exec_commands += [f'r.Water.SingleLayer.Reflection.ScreenSpaceReconstruction {a.water_reflection_reconstruction}','r.Water.SingleLayer.Reflection.ScreenSpaceReconstruction']
    if a.lumen_reflection_screen_traces is not None:exec_commands += [f'r.Lumen.Reflections.ScreenTraces {a.lumen_reflection_screen_traces}','r.Lumen.Reflections.ScreenTraces']
    if a.ssr_quality is not None:exec_commands += [f'r.SSR.Quality {a.ssr_quality}','r.SSR.Quality']
    if a.legacy_vessel_water:command.append('-TTLegacyVesselWater')
    if a.wake_reset_test:
        if a.repeat!=3:p.error('Wake reset check requires --repeat 3')
        command.append('-TTWakeResetTest')
    if a.lake_clock is not None:
        if not math.isfinite(a.lake_clock) or a.lake_clock<0:p.error('Lake clock must be finite and nonnegative')
        command.append(f'-TTLakeTime={a.lake_clock}')
    if a.repeat!=1:
        if a.tracks_only or a.cancel_after is not None:p.error('Repeat checks require completed RGB exports')
        command.append(f'-TTDatasetRepeat={a.repeat}')
    for name,value in [('TTLakeWind',a.lake_wind),('TTLakeWindFrom',a.lake_wind_from)]:
        if value is not None:command.append(f'-{name}={value}')
    if a.fleet:command.append('-TTFleet='+a.fleet.resolve().as_posix())
    for name,value in [('TTShips',a.ships),('TTLargeShips',a.large_ships),('TTAircraft',a.aircraft)]:
        if value is not None:command.append(f'-{name}={value}')
    for name,value in [('TTBoatModel',a.boat_model),('TTLargeShipModel',a.large_ship_model),('TTAircraftModel',a.aircraft_model)]:
        if value is not None:
            import re
            if not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}',value):p.error('Invalid fleet model ID')
            command.append(f'-{name}={value}')
    if a.refresh_tides:command.append('-TTRefreshTides')
    if a.cancel_after is not None:
        if a.tracks_only or a.cancel_after<0 or a.cancel_after>=a.duration:p.error('Cancellation requires RGB and a time within the recording.')
        command.append(f'-TTDatasetCancelAfter={a.cancel_after}')
    if exec_commands:command.append('-ExecCmds='+','.join(exec_commands))
    if a.filesystem_ddc is not None:
        cache=a.filesystem_ddc.resolve();allowed=(ROOT/'Saved/DerivedDataCache').resolve()
        if not cache.is_relative_to(allowed):p.error('Filesystem DDC must stay under Saved/DerivedDataCache')
        cache.mkdir(parents=True,exist_ok=True)
        # UE 5.8's inline graph syntax. Command-line LocalDataCachePath takes
        # precedence over global editor/environment paths; no shared/Zen/Cloud
        # node is selected and no existing cache is removed.
        command+=['-DDC=(ProjectPak,EnginePak=InstalledEnginePak,Local)',
                  '-LocalDataCachePath='+cache.as_posix()]
    if not 30<=a.timeout<=3600:p.error('Export timeout must be30–3600 seconds')
    if a.fast_record:command.append('-TTFastRecord')
    if a.dataset_session is not None:command.append('-TTDatasetSession='+a.dataset_session.resolve().as_posix())
    if a.emit_command is not None:
        a.emit_command.write_text(json.dumps(dict(command=command,log=str(log),weather_conditions=weather_state,sky_choice=sky_choice),indent=1));raise SystemExit(0)
    if a.validate_run is not None:
        # session clip: the run was rendered by a multi-clip process (tools/run_dataset_v2.py); validate it as if this
        # process had rendered it, against its own log slice (scene start-up + this clip's segment)
        class _Done:pid=None;returncode=0
        process=_Done();log=a.validate_log;runs=[str(a.validate_run)];text=log.read_text(errors='replace') if log.exists() else ''
    else:
        process=subprocess.Popen(command,cwd=ROOT)
        try:process.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            process.terminate();process.wait(timeout=30)
        runs=[str(path) for path in set((ROOT/'Saved/Runs').glob('*'))-before];text=log.read_text(errors='replace') if log.exists() else ''
    result={'sky_choice':sky_choice,'process_id':process.pid,'exit_code':process.returncode,'runs':sorted(runs),'log':str(log),'command':command,'passed':process.returncode==0 and len(runs)==a.repeat and text.count('TRUTHTRACKS_IMAGES_FINISHED success=1')==a.repeat}
    result['weather_conditions']=weather_state
    result['seasons_v1']=seasons_state
    if a.labels:
        result['labels_passed']='TRUTHTRACKS_LABELS_FINISHED success=1' in text and all((Path(r)/'labels/labels_manifest.json').is_file() for r in runs)
        result['passed']=result['passed'] and result['labels_passed']
    try:result['fog_solar_shader_profile']=verify_native_profile(text,fog_solar_profile,project_root=ROOT)
    except (ValueError,OSError,KeyError) as error:
        result['fog_solar_shader_profile']={'passed':False,'error':str(error)};result['passed']=False
    if a.filesystem_ddc is not None:
        result['derived_data_cache']=dict(requested_backend='private_filesystem',directory=cache.relative_to(ROOT).as_posix(),
            graph='(ProjectPak,EnginePak=InstalledEnginePak,Local)',global_settings_modified=False,
            scope='Requested process-only backend; actual engine activation must be checked in this run log. This is not proof the observed DevHttp assertion is fixed.')
    missing_manifests=[directory for directory in runs if not (Path(directory)/'manifest.json').is_file()]
    if missing_manifests:
        result['runs_missing_manifest']=missing_manifests;result['passed']=False
    if len(runs)==1 and not missing_manifests:
        manifest=json.loads((Path(runs[0])/'manifest.json').read_text(encoding='utf-8-sig'))
        if a.tracks_only:result['passed']=process.returncode==0 and manifest['status']=='complete' and 'image_export' not in manifest
        if a.cancel_after is not None:
            # Unreal's normal Windows shutdown may return zero after a requested
            # nonzero exit. Completion comes from the manifest and render marker.
            result['passed']=process.returncode in (0,3) and manifest['status']=='image_render_cancelled' and manifest['image_export']['status']=='cancelled' and 'TRUTHTRACKS_IMAGES_FINISHED success=0' in text
            result['expected_cancellation']=True
        if manifest.get('inferred_rocks',{}).get('version')==2:
            from collections import Counter
            for variant,count in Counter(i['variant'] for i in manifest['inferred_rocks']['instances']).items():
                if f'TRUTHTRACKS_ROCK_VARIANT variant={variant} instances={count}' not in text:result['passed']=False
        expected=load_scene(scene_path).get('outcrops')
        if expected is not None:
            if manifest.get('inferred_outcrops')!=expected:result['passed']=False
            count=len(expected['instances'])
            if count and f'TRUTHTRACKS_OUTCROPS instances={count}' not in text:result['passed']=False
    for message in ['GPU Crash','Fatal error','One Pass Projection max lights overflow','Non-Nanite Marking Job Queue overflow','Failed to compile Material','Default Material will be used','missing usage flag','TRUTHTRACKS_FACADE_KIT_MISSING','TRUTHTRACKS_NATURAL_SURFACE_MASK_MISSING','TRUTHTRACKS_INLAND_WATER_MATERIAL_MISSING','TRUTHTRACKS_ROCK_ASSET_MISSING','TRUTHTRACKS_OUTCROP_ASSET_INVALID','TRUTHTRACKS_NATIVE_WIND_INVALID']:
        if message in text:result['passed']=False
    if 'TRUTHTRACKS_VEGETATION_ASSET_INVALID' in text:result['passed']=False
    if 'TRUTHTRACKS_GRASS_COVERAGE_INVALID' in text:result['passed']=False
    if 'TRUTHTRACKS_GRASS_FORMS_INVALID' in text:result['passed']=False
    if 'TRUTHTRACKS_FOREST_FLOOR_INVALID' in text:result['passed']=False
    if 'TRUTHTRACKS_IMAGERY_MIPS_INVALID' in text:result['passed']=False
    if 'TRUTHTRACKS_SHRUBS_INVALID' in text:result['passed']=False
    if 'TRUTHTRACKS_HORIZON_INVALID' in text:result['passed']=False
    expected_horizon=load_scene(scene_path).get('distant_horizon')
    if expected_horizon is not None and 'TRUTHTRACKS_HORIZON_READY' not in text:result['passed']=False
    for marker in ['TRUTHTRACKS_DEADWOOD_INVALID','TRUTHTRACKS_UNDERSTORY_INVALID','TRUTHTRACKS_FOREST_GRASS_INVALID']:
        if marker in text:result['passed']=False
    scene=load_scene(scene_path)
    if 'TRUTHTRACKS_WETLAND_WATER_INVALID' in text:result['passed']=False
    expected_wet=a.wet_film or bool(scene.get('lake_wetness',{}).get('enable_material'))
    if expected_wet and ('TRUTHTRACKS_LAKE_WETNESS loaded=1' not in text or 'TRUTHTRACKS_LAKE_WETNESS_INVALID' in text or 'TRUTHTRACKS_LAKE_WETNESS_REQUIRES_SUBSTRATE' in text):result['passed']=False
    for directory in runs:
        if directory in missing_manifests:continue
        manifest=json.loads((Path(directory)/'manifest.json').read_text(encoding='utf-8-sig'))
        if a.spectral_ocean and not a.tracks_only:
            import csv
            from spectral_ocean_replay import validate_samples as validate_ocean_samples
            try:
                with (Path(directory)/'image_samples.csv').open(encoding='utf-8-sig',newline='') as stream:ocean_samples=list(csv.DictReader(stream))
                result['spectral_ocean_audit']=validate_ocean_samples(text,manifest,ocean_samples,directory)
            except (AssertionError,KeyError,OSError,ValueError,TypeError) as error:
                result['spectral_ocean_audit']={'passed':False,'error':str(error) or type(error).__name__};result['passed']=False
        if a.coastal_optical_audit or a.coastal_macro_slopes_off:
            import csv
            from coastal_optical_replay import validate_samples as validate_coastal_samples
            with (Path(directory)/'image_samples.csv').open(encoding='utf-8-sig',newline='') as stream:coastal_samples=list(csv.DictReader(stream))
            result['coastal_optical_audit']=validate_coastal_samples(text,manifest['coastal_optical_control'],coastal_samples)
        if not a.tracks_only and not a.independent_render_sampling:
            frames=manifest.get('image_export',{}).get('actual_frames',0) if a.cancel_after is not None else math.ceil(a.duration*a.fps-1e-8)
            result['stable_sampling_audit']=stable_sampling_audit(text.split('TRUTHTRACKS_LABELS_STARTED')[0],frames,a.samples,a.repeat)  # label pass logs its own single-sample views
            if not result['stable_sampling_audit']['passed']:result['passed']=False
            if not manifest.get('image_export',{}).get('stochastic_sampling_sequence','').startswith('Repeat shutter-sample'):result['passed']=False
        if not a.legacy_wetland and not a.wetland_area:
            for key in ('core_tree_runtime','context_tree_runtime'):
                proof=manifest.get(key,{})
                rows=[r for r in proof.get('assets',[]) if 'SM_WetlandCrown' in r.get('mesh','') and r.get('instances',0)>0]
                if proof.get('wetland_form_active') and not rows:result['passed']=False
                if any('_Voxel.' not in r['mesh'] or not r.get('compiled_voxels') or r.get('compiled_voxel_material_mask')=='0' for r in rows):result['passed']=False
                if any(not r.get('materials') or any(m['voxel_required'] and not m['used_with_voxels'] for m in r['materials']) for r in rows):result['passed']=False
        audit=json.loads((Path(directory)/'tree_roots.json').read_bytes()) if a.tree_root_audit else None
        actual_mode=('native' if audit['native_terrain'] else 'runtime') if audit is not None else None
        if a.expect_terrain_mode and actual_mode!=a.expect_terrain_mode:result['passed']=False
        if scene.get('wetland_water'):
            proof=manifest.get('wetland_water_runtime',{});mode=proof.get('terrain_mode')
            if mode not in ('native','runtime') or (actual_mode is not None and mode!=actual_mode):
                result['passed']=False
                continue
            mesh=scene['wetland_water']['meshes'][mode]
            if mesh['status']=='ready' and (proof.get('prepared')!=scene['wetland_water'] or proof.get('stage')!=scene.get('wetland_hydrology') or proof.get('mesh_sha256')!=mesh['sha256'] or 'TRUTHTRACKS_WETLAND_WATER_READY' not in text):result['passed']=False
        elif manifest.get('wetland_water_runtime'):result['passed']=False
        if expected_wet and (not manifest.get('lake_wetness_enabled') or manifest.get('inferred_lake_wetness')!=scene.get('lake_wetness')):result['passed']=False
        if scene.get('inland_bathymetry'):
            expected={k:v for k,v in scene['inland_bathymetry'].items() if k!='vertex_overrides'}
            if manifest.get('synthetic_inland_bathymetry')!=expected:result['passed']=False
    # A completed PNG can still omit geometry when Nanite exhausts its buffers.
    # Keep the run for diagnosis, but do not promote it as a successful RGB check.
    resource_warnings=[line for line in text.splitlines() if 'overflow' in line.lower() and ('Nanite' in line or 'Virtual Shadow Map' in line)]
    shader_warnings=material_warnings(text)
    result['render_resource_warnings']=resource_warnings
    result['render_material_warnings']=shader_warnings
    result['render_integrity_passed']=not resource_warnings and not shader_warnings
    if not a.tracks_only and (resource_warnings or shader_warnings):result['passed']=False
    if night_state:
        result['night_v1']={k:v for k,v in night_state.items() if k!='skyglow'};result['night_v1']['skyglow']={k:v for k,v in night_state['skyglow'].items() if k!='provenance'}
    if not a.tracks_only and process.returncode==0 and (a.sensor_noise=='on' or (a.sensor_noise=='auto' and night_state)):
        from sensor_noise_v1 import apply as sensor_noise
        result['sensor_noise']=[]
        for directory in runs:
            try:
                bias,iso_max,model=night_v1.ae_params(night_state) if night_state else (None,None,a.sensor_model)
                meta=sensor_noise(directory,model,log=lambda *x:None,ae_bias_ev=bias,iso_max=iso_max,headroom_ev=night_state['camera']['render_headroom_ev'] if night_state and a.night_exposure else 0.,curve='video' if night_state else 'ue')
                result['sensor_noise'].append({k:v for k,v in (meta or {}).items() if k not in ('frames','limitations')})
            except (OSError,ValueError,KeyError) as error:result['sensor_noise'].append({'error':str(error)})
    if result['passed']:
        # Child has exited and validation is finished. Share only immutable
        # snapshots; preserve every image, track, manifest and capture path.
        from run_storage import deduplicate
        try:result['storage_maintenance']=deduplicate(ROOT/'Saved/Runs',runs)
        except (OSError,ValueError) as error:result['storage_maintenance']={'passed':False,'error':str(error),'recording_preserved':True}
    if people_preparation is not None:result['people_preparation']=people_preparation
    if people_camera_preparation is not None:result['people_camera_preparation']=people_camera_preparation
    a.report.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 1)
