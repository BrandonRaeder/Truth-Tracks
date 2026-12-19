"""Original spectral surface queries for future offline ship preparation.

Returned base-level bilinear height/slopes match centred GPU texture coordinates.
This is surface sampling, not a vessel dynamics model.
"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EXE=ROOT/'artifacts/tests/ocean_surface.exe'
BUILD=ROOT/'artifacts/tests/ocean_reference_build.json'


def provenance():
    record=json.loads(BUILD.read_bytes())
    for file,digest in record['sha256'].items():
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest()!=digest:raise ValueError('Rebuild stale ocean query executable: '+file)
    return record


def query(times,positions,*,grid=128,wind_u10_mps=5,fetch_m=20000,wind_from_deg=270,seed=42):
    times=np.asarray(times,dtype='<f8');positions=np.asarray(positions,dtype='<f8')
    if times.ndim!=1 or not 1<=len(times)<=500000 or not np.isfinite(times).all() or np.max(np.abs(times))>86400:raise ValueError('Invalid ocean query times')
    if positions.ndim!=3 or positions.shape[0]!=len(times) or positions.shape[2]!=2 or not 1<=positions.shape[1]<=4096 or positions.shape[0]*positions.shape[1]>2000000:raise ValueError('Invalid ocean query position shape/budget')
    if not np.isfinite(positions).all() or np.max(np.abs(positions))>50000:raise ValueError('Invalid local ENU query positions')
    if type(grid) is not int or not 64<=grid<=256 or grid&(grid-1):raise ValueError('CPU query grid must be 64, 128 or 256')
    if type(seed) is not int or not -(2**31)<=seed<2**31:raise ValueError('Seed outside int32')
    if not 0<=wind_u10_mps<=35 or not 100<=fetch_m<=1e6 or not 0<=wind_from_deg<360:raise ValueError('Invalid ocean scenario parameters')
    build=provenance();folder=ROOT/'Saved/Temp/ocean_queries';folder.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        request=Path(temporary)/'request.bin';answer=Path(temporary)/'answer.bin'
        data=bytearray(struct.pack('<8sIIdddII',b'TTOSQRY2',grid,seed&0xffffffff,wind_u10_mps,fetch_m,wind_from_deg,len(times),positions.shape[1]))
        for t,points in zip(times,positions,strict=True):data+=struct.pack('<d',t)+points.tobytes()
        request.write_bytes(data);started=time.monotonic()
        subprocess.run([str(EXE),str(request),str(answer)],check=True,cwd=ROOT,capture_output=True,timeout=600)
        elapsed=time.monotonic()-started;raw=answer.read_bytes()
    assert raw[:8]==b'TTOSANS2' and struct.unpack_from('<II',raw,8)==positions.shape[:2]
    values=np.frombuffer(raw,dtype='<f8',offset=16).reshape(*positions.shape[:2],3).copy();assert np.isfinite(values).all()
    return values,dict(model='truthtracks_deep_water_jonswap_fft_v2',spatial_sampling='fft_nodes_iL_over_N_bilinear_periodic',
                       elapsed_process_s=elapsed,surface_frames=len(times),sample_points=int(np.prod(positions.shape[:2])),
                       temporary_request_bytes=len(data),response_bytes=len(raw),build=build)
