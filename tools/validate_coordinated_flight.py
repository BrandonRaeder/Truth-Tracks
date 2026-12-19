"""Sustained-turn kinematics and altitude checks for the selected aircraft prior.

Unlike a heading step that ends in straight flight, this keeps turning for a
minute. A named manufacturer flight-model calibration is not asserted.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from flight_dynamics import Aircraft,G
from flight_profiles import load,FILE
import hashlib

def run_case(name,altitude,speed,controller):
    profile=load('hale_jet_prior_v1');profile['controller']=controller
    aircraft=Aircraft(47.5,-122.4,altitude,speed_mps=speed,profile=profile)
    rate=G*math.tan(math.radians(20))/speed;states=[]
    for i in range(14400):
        t=i/120;heading=rate*max(0,t-20)+(math.radians(20)/1.3 if t>=20 else 0)
        states.append(aircraft.step(heading_rad=heading))
    aircraft.close();steady=states[7200:];phi=np.array([s['rpy_rad'][0] for s in steady]);v=np.array([s['airspeed_mps'] for s in steady])
    yaw=np.unwrap([s['rpy_rad'][2] for s in steady]);heading_rate=np.gradient(yaw,1/120);expected=G*np.tan(phi)/v
    height=np.array([s['altitude_m'] for s in steady]);alpha=np.array([s['alpha_rad'] for s in states])
    beta=np.array([s['beta_rad'] for s in steady]);bank=np.array([s['rpy_rad'][0] for s in states])
    return dict(case=name,controller=controller,altitude_m=altitude,command_speed_mps=speed,seconds=120,
        steady_bank_range_deg=np.rad2deg([phi.min(),phi.max()]).tolist(),steady_height_error_max_m=float(abs(height-altitude).max()),
        steady_turn_rate_relative_error=float(np.mean(abs(heading_rate-expected))/np.mean(abs(expected))),
        steady_maximum_absolute_sideslip_deg=float(np.rad2deg(abs(beta).max())),
        maximum_absolute_alpha_rad=float(abs(alpha).max()),maximum_absolute_bank_deg=float(np.rad2deg(abs(bank).max())),
        steady_turn_radius_m=float(np.median(v/abs(heading_rate))))

def main():
    old=run_case('low_level_before',500,120,'legacy_v1')
    cases=[run_case('low_level_after',500,120,'coordinated_body_rates_v2'),
           run_case('high_level_after',10000,150,'coordinated_body_rates_v2'),
           run_case('high_altitude_after',16764,172.34444444444443,'coordinated_body_rates_v2')]
    for case in cases:
        assert case['steady_height_error_max_m']<2,case
        assert case['steady_turn_rate_relative_error']<.04,case
        assert case['steady_maximum_absolute_sideslip_deg']<.25,case
        assert case['maximum_absolute_alpha_rad']<.15 and case['maximum_absolute_bank_deg']<35,case
    assert cases[0]['steady_height_error_max_m']<old['steady_height_error_max_m']*.1
    assert cases[0]['steady_turn_rate_relative_error']<old['steady_turn_rate_relative_error']*.3
    result=dict(passed=True,profile_id='hale_jet_prior_v1',profile_library_sha256=hashlib.sha256(FILE.read_bytes()).hexdigest(),
        before=old,after=cases,scope='Uncalibrated prior sustained-turn regression. Checks coordinated-turn kinematics, sideslip and altitude control, not manufacturer performance.',
        reference='https://jsbsim-team.github.io/jsbsim-reference-manual/user/concepts/frames-of-reference/',
        generator_sources={name:hashlib.sha256((ROOT/'tools'/name).read_bytes()).hexdigest() for name in ['flight_dynamics.py','flight_profiles.py','validate_coordinated_flight.py']})
    (ROOT/'reports/coordinated_flight_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
