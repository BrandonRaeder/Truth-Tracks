"""Render/validate the admitted fleet in one original storm scene. MIT.

Root coordinator only: --execute launches one bounded Unreal process. The
12-second preview retains final scene/camera/shutter, using fewer frames and
samples; --final produces 1280x720,24FPS,8 shutter samples and an MP4 copy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def scene_for_clip(folder,fleet,scene=None,scene_directory=None):
    """Use the clip's exact scene; never silently substitute a named location."""
    directory=(scene_directory or ROOT/'data/scenes').resolve();directory.relative_to(ROOT)
    expected=fleet['scene_sha256']
    def matches(path):
        path=path.resolve();path.relative_to(ROOT)
        if not path.is_file():return False
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
        return h.hexdigest()==expected
    if scene:
        path=directory/(scene if str(scene).endswith('.json') else str(scene)+'.json')
        if not matches(path):raise ValueError('Selected scene is missing or differs from the prepared fleet scene hash')
        return path.resolve()
    hints=[folder/'scene.json']
    for key in ['scene_file','scene_path']:
        if fleet.get(key):hints.append(ROOT/fleet[key])
    for path in hints:
        if matches(path):return path.resolve()
    # Avoid an unbounded scan of large global terrain packs. Most recently
    # prepared scenes are tried first; an explicit --scene has no search cost.
    budget=256*1024**2
    for path in sorted(directory.glob('*.json'),key=lambda item:item.stat().st_mtime_ns,reverse=True):
        size=path.stat().st_size
        if size>budget:continue
        budget-=size
        if matches(path):return path.resolve()
    raise ValueError('No exact fleet scene found within bounded discovery; pass --scene and optionally --scene-directory')


def build_plan(a):
    """Pure command preparation; no UE, encoding, registry or asset writes."""
    if not a.tag.replace('_','').isalnum():raise ValueError('Tag must contain only letters,digits,underscores')
    for name,value,low,high in [('iso',a.iso,1,102400),('aperture',a.aperture,1,32),
        ('fog-range',a.fog_range,20,200000),('fog-height',a.fog_height,10,20000),
        ('ocean-water-darkening',a.ocean_water_darkening,1,8),('ocean-breakers',a.ocean_breakers,0,2)]:
        if not math.isfinite(value) or not low<=value<=high:raise ValueError('Invalid --'+name)
    reflection=getattr(a,'water_reflections',None);micro=getattr(a,'ocean_micro_detail',None)
    from fog_solar_profile import prepare_profile
    solar_cache=getattr(a,'fog_solar_shader_cache',None)
    solar_profile=prepare_profile(solar_cache,project_root=ROOT)
    if reflection is not None and (type(reflection) is not int or reflection not in (0,1,2,3)):
        raise ValueError('Invalid --water-reflections')
    if micro is not None and (not math.isfinite(micro) or not 0<=micro<=2):
        raise ValueError('Invalid --ocean-micro-detail')
    kind='final' if a.final else 'preview';prefix=f'thunderstorm_{a.tag}_{kind}'
    output=ROOT/'reports'/(prefix+'_rgb.json')
    folder=a.fleet_folder.resolve();folder.relative_to(ROOT)
    fleet=json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
    scene_path=scene_for_clip(folder,fleet,a.scene,a.scene_directory)
    aircraft=fleet['aircraft']
    if type(aircraft) is not int or not 0<=aircraft<=32:raise ValueError('Invalid prepared aircraft count')
    planes=[actor for actor in fleet['actors'] if actor.get('class')=='aircraft']
    if len(planes)!=aircraft:raise ValueError('Prepared aircraft count differs from actual actor membership')
    aircraft_model=None
    if planes:
        models={actor['visual_model'] for actor in planes}
        if len(models)!=1:raise ValueError('Current native aircraft selector requires one shared aircraft model per prepared clip')
        aircraft_model=next(iter(models))
        requested=fleet.get('requested_models',{}).get('aircraft')
        if requested is not None and requested!=aircraft_model:raise ValueError('Requested aircraft model differs from prepared actor membership')
    camera=(folder/a.camera).resolve();camera.relative_to(folder)
    camera_spec=json.loads(camera.read_text(encoding='utf-8-sig'));forcing=fleet['ocean_forcing']
    focal=camera_spec.get('camera_model',{}).get('focal_length_mm',28)
    if not math.isfinite(float(fleet['duration_s'])) or float(fleet['duration_s'])<12:raise ValueError('A12-second prepared clip is required')
    fps,samples,width,height=(24,8,1280,720) if a.final else (12,4,960,540)
    command=[sys.executable,str(ROOT/'tools/run_dataset_export.py'),'--scene',scene_path.stem,'--scene-directory',str(scene_path.parent),'--runtime',
        '--duration','12','--fps',str(fps),'--samples',str(samples),'--width',str(width),'--height',str(height),
        '--count','0','--ships',str(fleet['ships']),'--large-ships',str(fleet['large_ships']),'--aircraft',str(aircraft),'--fleet',str(folder/'manifest.json'),
        '--camera-path',str(camera),'--focal-length',str(focal),'--focus-distance','200',
        '--utc',fleet['utc'],'--iso',str(a.iso),'--aperture',str(a.aperture),'--exposure',str(1/48),
        '--spectral-ocean','--ocean-grid',str(forcing['grid']),'--ocean-wind',str(forcing['wind_u10_mps']),'--ocean-fetch',str(forcing['fetch_m']),
        '--ocean-wind-from',str(forcing['wind_from_deg']),'--ocean-seed',str(forcing['seed']),
        '--ocean-water-darkening',str(a.ocean_water_darkening),'--ocean-breakers',str(a.ocean_breakers),
        '--ocean-foam-strength','1.3','--ocean-foam-threshold','.22','--cloud-preset','storm','--cloud-quality','high',
        '--cloud-seed',str(forcing['seed']),'--cloud-wind',str(forcing['wind_u10_mps']),'--cloud-wind-from',str(forcing['wind_from_deg']),'--cirrus-coverage','0',
        '--fog-range',str(a.fog_range),'--fog-reference','0','--fog-height',str(a.fog_height),'--fog-distance','6000',
        '--storm-effects','--lightning','--rain-amount','.9','--rain-seed',str(forcing['seed']),'--rain-wind',str(forcing['wind_u10_mps']),
        '--rain-wind-from',str(forcing['wind_from_deg']),'--lightning-rate','.2',
        '--timeout','1500','--report',str(output)]
    if aircraft_model:command+=['--aircraft-model',aircraft_model]
    if reflection is not None:command+=['--water-reflections',str(reflection)]
    vsm=getattr(a,'water_vsm_filtering',None)
    if vsm is not None:
        if type(vsm) is not int or vsm not in (0,1):raise ValueError('Invalid water VSM filtering')
        command+=['--water-vsm-filtering',str(vsm)]
    if micro is not None:command+=['--ocean-micro-detail',str(micro)]
    if solar_profile is not None:command+=['--fog-solar-shader-cache',str(Path(solar_cache).resolve())]
    if 'aircraft_wind' in fleet:
        wind=fleet['aircraft_wind'];command.append('--aircraft-wind')
        for key,flag in [('u10_mps','--aircraft-wind-u10'),('from_deg','--aircraft-wind-from'),('roughness_m','--aircraft-wind-roughness'),
            ('turbulence_rms_mps','--aircraft-turbulence-rms'),('seed','--aircraft-wind-seed'),('warmup_s','--aircraft-wind-warmup'),('max_crab_deg','--aircraft-max-crab')]:
            command+=[flag,str(wind[key])]
    if fleet['static_water']:command.append('--static-water')
    for key in ['coastal_detail_off','ocean_geometry_lod_off','cloud_sky_ao_off']:
        if getattr(a,key,False):command.append('--'+key.replace('_','-'))
    for key in ['coastal_detail_radius','coastal_edge_pixels','coastal_triangle_budget','coastal_contact_scale']:
        value=getattr(a,key,None)
        if value is not None:command+=['--'+key.replace('_','-'),str(value)]
    return dict(command=command,scene=scene_path.stem,scene_file=scene_path.relative_to(ROOT).as_posix(),scene_sha256=fleet['scene_sha256'],
        utc=fleet['utc'],aircraft=aircraft,aircraft_model=aircraft_model,
        models=[actor['visual_model'] for actor in fleet['actors']],duration_s=12,fps=fps,samples=samples,resolution=[width,height],
        render_settings=dict(water_reflections=reflection,water_vsm_filtering=vsm,ocean_micro_detail=micro,fog_solar_shader_profile=solar_profile,
            ocean_water_darkening=a.ocean_water_darkening,ocean_breakers=a.ocean_breakers,
            ocean_foam_strength=1.3,ocean_foam_threshold=.22,fog_range_m=a.fog_range,fog_height_m=a.fog_height,
            iso=a.iso,aperture=a.aperture,exposure_s=1/48,
            coastal_triangle_budget=getattr(a,'coastal_triangle_budget',None),coastal_contact_scale=getattr(a,'coastal_contact_scale',None)),
        ocean_forcing=forcing,aircraft_wind=fleet.get('aircraft_wind'),sea_state='Prescribed deep-water JONSWAP storm scenario; not historical/measured weather',
        limitations='Incident-pressure ship model and optical rain/lightning/crest spray; no nonlinear breaking/slamming/capsize/drop or discharge microphysics. Model list is the exact saved clip; newly downloaded models are included only after admission and clip preparation.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--final',action='store_true');p.add_argument('--tag',default='storm_v1')
    p.add_argument('--scene',help='Prepared scene name; default discovers the exact scene hash from the supplied fleet')
    p.add_argument('--scene-directory',type=Path,default=ROOT/'data/scenes')
    p.add_argument('--fleet-folder',type=Path,default=ROOT/'Saved/Diagnostics/thunderstorm_fleet')
    p.add_argument('--camera',default='camera_all_ships_low.json')
    p.add_argument('--iso',type=float,default=100);p.add_argument('--aperture',type=float,default=22)
    p.add_argument('--fog-range',type=float,default=1800);p.add_argument('--fog-height',type=float,default=350)
    p.add_argument('--ocean-water-darkening',type=float,default=3);p.add_argument('--ocean-breakers',type=float,default=1.4)
    p.add_argument('--water-reflections',type=int,choices=[0,1,2,3],help='Single Layer Water reflection path: disabled/default/captures/SSR; omitted preserves engine selection')
    p.add_argument('--water-vsm-filtering',type=int,choices=[0,1],help='Optional filtered virtual shadows on water')
    p.add_argument('--ocean-micro-detail',type=float,help='Optical capillary detail multiplier,0..2; omitted preserves material/runtime default')
    p.add_argument('--fog-solar-shader-cache',type=Path,help='Opt-in verified local incident-fog shader profile under Saved')
    p.add_argument('--coastal-detail-off',action='store_true');p.add_argument('--ocean-geometry-lod-off',action='store_true')
    p.add_argument('--cloud-sky-ao-off',action='store_true')
    p.add_argument('--coastal-detail-radius',type=float);p.add_argument('--coastal-edge-pixels',type=float)
    p.add_argument('--coastal-triangle-budget',type=int);p.add_argument('--coastal-contact-scale',type=float)
    a=p.parse_args()
    kind='final' if a.final else 'preview';prefix=f'thunderstorm_{a.tag}_{kind}'
    output=ROOT/'reports'/(prefix+'_rgb.json');summary=ROOT/'reports'/(prefix+'.json')
    try:plan=build_plan(a)
    except (ValueError,KeyError,OSError) as error:p.error(str(error))
    command=plan['command'];fps=plan['fps'];samples=plan['samples'];width,height=plan['resolution']
    if not a.execute:print(json.dumps(plan,indent=2));return
    from run_coastal_optical_checks import processes,reap_owned_workers
    from validate_image_dataset import validate
    assert not processes(),'Finish existing Unreal work first'
    assert not output.exists() and not summary.exists(),'Choose a fresh tag to retain previous evidence'
    log=ROOT/'Saved/Logs'/(prefix+'_capture.log');start=time.monotonic()
    with log.open('w',encoding='utf-8') as stream:result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
    export=json.loads(output.read_text())
    if 'process_id' in export:reap_owned_workers(export['process_id'])
    assert result.returncode==0 and export['passed'] and len(export['runs'])==1,f'Native storm export failed; see {log}'
    run=Path(export['runs'][0]);check=validate(run)
    assert check['passed'] and check['clouds']['passed'] and check['storm_effects']['passed']
    if a.ocean_breakers>0:assert check['sea_spray']['applicable'] and check['sea_spray']['passed']
    report=dict(passed=True,plan=plan,run=str(run),validation=check,elapsed_s=time.monotonic()-start,
        source_rgb_frames_preserved=True,visual_review_pending=True,scope='Actual native RGB/shutter, fleet/forcing/camera and weather/material/light readbacks. Functional acceptance is separate from visual/photorealism review.')
    summary.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    ffmpeg=Path('<HOME>/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-7.1.1-full_build/bin/ffmpeg.exe')
    assert ffmpeg.is_file(),'Use the configured real FFmpeg binary; no Panda3D wrapper'
    video=ROOT/'reports/screenshots'/(prefix+'.mp4');assert not video.exists()
    subprocess.run([str(ffmpeg),'-hide_banner','-loglevel','error','-framerate',str(fps),'-i',str(run/'images/rgb/%06d.png'),
        '-frames:v',str(12*fps),'-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True,timeout=180)
    probe=subprocess.check_output([str(ffmpeg.with_name('ffprobe.exe')),'-v','error','-show_streams','-show_format','-of','json',str(video)],text=True)
    metadata=json.loads(probe);stream=next(s for s in metadata['streams'] if s['codec_type']=='video')
    assert int(stream['nb_frames'])==12*fps and stream['width']==width and stream['height']==height and abs(float(stream['duration'])-12)<.001
    report['video']=dict(file=str(video),sha256=hashlib.sha256(video.read_bytes()).hexdigest(),bytes=video.stat().st_size,
        frames=int(stream['nb_frames']),duration_s=float(stream['duration']),width=width,height=height,framerate=stream['r_frame_rate'],
        conversion='Entire original native RGB frames; H264/yuv420p viewing copy, no crop, retouch, grading or added weather/audio. Raw PNGs remain authoritative.')
    summary.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(passed=True,report=str(summary),video=str(video),run=str(run))))


if __name__=='__main__':main()
