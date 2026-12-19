"""Independent bounded validation of preserved actual JSBSim wind inputs."""
from dataclasses import asdict
import datetime as dt
import hashlib
import math
from pathlib import Path
import re
import struct
import numpy as np
from flight_wind import FlightWind,WindConfig,HISTORY_COLUMNS,VERSION


def validate(folder,spec,values=None):
    folder=Path(folder);actors=spec['actors'];aircraft=[(i,a) for i,a in enumerate(actors) if a['class']=='aircraft']
    if 'aircraft_wind' not in spec:
        if any('wind_environment' in actor for actor in actors):raise ValueError('Unexpected aircraft wind history without enabled forcing')
        return dict(enabled=False,scope='Legacy calm motion; no atmospheric wind coupling claimed')
    settings=WindConfig(**spec['aircraft_wind']);field=FlightWind(settings)
    if spec['aircraft_wind']!=asdict(settings) or not aircraft:raise ValueError('Incomplete aircraft wind configuration')
    if any('wind_environment' in actor for actor in actors if actor['class']!='aircraft'):raise ValueError('Wind stream attached to a non-aircraft actor')
    epoch=dt.datetime.fromisoformat(spec['utc'].replace('Z','+00:00')).timestamp();reports=[]
    for actor_index,actor in aircraft:
        proof=actor['wind_environment'];history=proof['history'];relative=history['file']
        if proof['kind']!=VERSION or proof['parameters']!=asdict(settings) or proof['mode_sha256']!=field.mode_sha256 or proof['utc_epoch_s']!=epoch:raise ValueError('Aircraft wind field/UTC binding differs')
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}',actor['id']) or relative!='flight_wind/'+actor['id']+'.bin':raise ValueError('Aircraft wind history path')
        path=folder/relative
        if path.stat().st_size>256*1024**2:raise ValueError('Aircraft wind history oversized')
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=history['sha256'] or len(payload)<12:raise ValueError('Aircraft wind history checksum')
        magic,rows,columns=struct.unpack('<4sII',payload[:12])
        if magic!=b'TFW1' or columns!=len(HISTORY_COLUMNS) or rows<2 or rows>1000000 or len(payload)!=12+rows*columns*8 or history['columns']!=HISTORY_COLUMNS or history['samples']!=rows or history['sample_hz']!=120:raise ValueError('Aircraft wind history layout')
        data=np.frombuffer(payload,dtype='<f8',offset=12).reshape(rows,columns);times=np.arange(rows)/120
        if not np.isfinite(data).all() or not np.array_equal(data[:,0],times) or not np.array_equal(data[:,1],epoch+times):raise ValueError('Aircraft wind state clock/coverage')
        if abs(times[-1]-spec['clip_duration_s'])>1e-12 or values is not None and len(values)!=rows:raise ValueError('Aircraft wind clip duration')
        # Subtracting independently rounded epoch timestamps loses at most one
        # ulp per operand; the relative120Hz clock has a tiny accumulation term.
        clock_bound=2*abs(np.spacing(epoch))+rows*np.finfo(float).eps*(settings.warmup_s+times[-1]+1)
        if abs(data[:,1]-data[:,2]-1/120).max()>clock_bound:raise ValueError('Aircraft wind integration/sample clock offset')
        if abs(data[:,7:10]-data[:,10:13]).max()>2e-12 or abs(data[:,13:16]+data[:,16:19]-data[:,7:10]).max()>2e-12:raise ValueError('JSBSim wind readback or mean/gust sum')
        expected=[]
        for row in data:
            sample=field.sample(row[2],row[3],row[4],row[5],row[6]);enu=sample['total_enu_mps']
            expected.append([enu[1],enu[0],-enu[2]])
        if not np.array_equal(data[:,7:10],np.asarray(expected)):raise ValueError('Preserved wind differs from deterministic world field')
        closure=abs(np.linalg.norm(data[:,19:22]-data[:,10:13],axis=1)-data[:,22])
        if closure.max()>1e-6 or abs(closure-data[:,27]).max()>1e-12 or abs(np.linalg.norm(data[:,19:22],axis=1)-data[:,23]).max()>1e-10:raise ValueError('Aircraft actual air/ground/wind vector closure')
        if abs(data[:,26]).max()>math.radians(settings.max_crab_deg)+1e-12:raise ValueError('Aircraft wind crab envelope')
        if values is not None:
            if abs(data[1:,3:5]-values[:-1,actor_index,:2]).max()>1e-9:raise ValueError('Wind input field position does not match actual previous120Hz pose')
            plan=actor['altitude_plan'];origin_asl=plan['clearance_baseline_asl_m']-plan['clearance_baseline_local_m']
            if abs(data[1:,5]-(values[:-1,actor_index,2]+origin_asl)).max()>1e-9:raise ValueError('Wind input altitude does not match actual previous120Hz pose')
        reports.append(dict(actor_id=actor['id'],samples=rows,mode_sha256=field.mode_sha256,maximum_air_ground_closure_error_mps=float(closure.max()),
            clock_bound_s=float(clock_bound),minimum_airspeed_mps=float(data[:,22].min()),maximum_airspeed_mps=float(data[:,22].max()),
            minimum_groundspeed_mps=float(data[:,23].min()),maximum_groundspeed_mps=float(data[:,23].max())))
    return dict(enabled=True,passed=True,actors=reports,scope='Actual preserved JSBSim wind property vectors and120Hz poses; deterministic CPU field/clock/airspeed closure. No rendered, measured-weather or manufacturer calibration proof.')
