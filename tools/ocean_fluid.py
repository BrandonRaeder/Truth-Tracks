"""Original external deep-water pressure/velocity sampler for ship forces.

Depth is relative to the still-water plane. Output columns are surface height,
dynamic pressure head in metres, and ENU water-particle velocity in m/s.
No hull diffraction, radiation, current, breaking or vessel response is implied.
"""
import ctypes
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/'artifacts/tests/ocean_fluid_build.json'


def provenance():
    record=json.loads(BUILD.read_bytes())
    for file,digest in record['sha256'].items():
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest()!=digest:raise ValueError('Rebuild stale ocean fluid library: '+file)
    return record


def depth_profile(max_depth=20,initial_step=.025,growth=1.22):
    if not 0<max_depth<=100 or not .001<=initial_step<=.1 or not 1.05<=growth<=1.4:raise ValueError('Invalid fluid depth profile')
    values=[0.];step=initial_step
    while values[-1]>-max_depth:
        values.append(max(-max_depth,values[-1]-step));step*=growth
        if len(values)>64:raise ValueError('Fluid depth profile exceeds layer bound')
    return np.asarray(values,dtype=np.float64)


class OceanFluid:
    def __init__(self,*,grid=128,wind_u10_mps=5,fetch_m=20000,wind_from_deg=270,seed=42,depths=None,field_hz=30,pressure_only=False):
        self.handle=None;self.build=provenance()
        if type(grid) is not int or type(seed) is not int or not -(2**31)<=seed<2**31:raise ValueError('Invalid grid or int32 seed')
        self.depths=np.ascontiguousarray(depth_profile() if depths is None else depths,dtype=np.float64)
        if self.depths.ndim!=1:raise ValueError('Depth profile must be one-dimensional')
        lib=ctypes.CDLL(str(ROOT/'artifacts/tests/truth_ocean_fluid.dll'));self.lib=lib
        vector=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS');matrix=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
        lib.ttfluid_create.argtypes=[ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int,vector,ctypes.c_int,ctypes.c_double];lib.ttfluid_create.restype=ctypes.c_void_p
        lib.ttfluid_create_pressure.argtypes=lib.ttfluid_create.argtypes;lib.ttfluid_create_pressure.restype=ctypes.c_void_p
        lib.ttfluid_destroy.argtypes=[ctypes.c_void_p];lib.ttfluid_destroy.restype=None
        lib.ttfluid_advance.argtypes=[ctypes.c_void_p,ctypes.c_double];lib.ttfluid_advance.restype=ctypes.c_int
        lib.ttfluid_sample.argtypes=[ctypes.c_void_p,matrix,ctypes.c_int,matrix];lib.ttfluid_sample.restype=ctypes.c_int
        lib.ttfluid_interval.argtypes=[ctypes.c_void_p,vector];lib.ttfluid_interval.restype=ctypes.c_int
        lib.ttfluid_error.argtypes=[];lib.ttfluid_error.restype=ctypes.c_char_p
        creator=lib.ttfluid_create_pressure if pressure_only else lib.ttfluid_create
        self.handle=creator(grid,wind_u10_mps,fetch_m,wind_from_deg,seed,self.depths,len(self.depths),field_hz)
        if not self.handle:raise ValueError(self._error())
        self.parameters=dict(grid=grid,wind_u10_mps=wind_u10_mps,fetch_m=fetch_m,wind_from_deg=wind_from_deg,seed=seed,depths_m=self.depths.tolist(),field_hz=field_hz,pressure_only=pressure_only)

    def _error(self):return self.lib.ttfluid_error().decode('utf-8',errors='replace')

    def advance(self,time):
        if not self.handle:raise ValueError('Fluid sampler closed')
        if self.lib.ttfluid_advance(self.handle,time):raise ValueError(self._error())

    def sample(self,points):
        p=np.ascontiguousarray(points,dtype=np.float64)
        if not self.handle or p.ndim!=2 or p.shape[1]!=3 or not 1<=len(p)<=200000:raise ValueError('Invalid fluid sample shape or closed sampler')
        output=np.empty((len(p),5),dtype=np.float64)
        if self.lib.ttfluid_sample(self.handle,p,len(p),output):raise ValueError(self._error())
        if not np.isfinite(output).all():raise ValueError('Nonfinite native fluid output')
        return output

    def interval(self):
        values=np.empty(3,dtype=np.float64)
        if not self.handle or self.lib.ttfluid_interval(self.handle,values):raise ValueError('Fluid interval unavailable: '+self._error())
        return dict(requested_time_s=values[0],lower_time_s=values[1],upper_time_s=values[2])

    def close(self):
        if self.handle:self.lib.ttfluid_destroy(self.handle);self.handle=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
