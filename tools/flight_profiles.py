"""Validate explicit SI flight priors before either physics or asset selection."""
import copy,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FILE=ROOT/'data/dynamics/flight_profiles.json'

def validate(profile):
    if not isinstance(profile,dict):raise ValueError('Flight profile must be an object')
    if profile.get('integration')=='multirotor_powered_v1':
        from multirotor_dynamics import validate as validate_multirotor
        result=validate_multirotor(profile)
        for key,lo,hi in [('reference_length_m',.1,10),('wing_span_m',.1,10),('minimum_clearance_m',100,10000),('nominal_speed_mps',0,profile['maximum_speed_mps'])]:
            value=profile.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:raise ValueError('Invalid multirotor registry '+key)
        if profile.get('accepted_speed_range_mps')!=[0,profile['maximum_speed_mps']]:raise ValueError('Multirotor replay range must include hover and match powered limit')
        return result
    if profile.get('integration')=='rotorcraft_powered_v1':
        from rotorcraft_dynamics import validate as validate_rotorcraft
        result=validate_rotorcraft(profile)
        # Common registry fields describe the prepared visual envelope. The
        # legacy wing_span_m key stores visual beam, not rotor aerodynamic area.
        for key,lo,hi in [('reference_length_m',2,300),('wing_span_m',1,128),('minimum_clearance_m',100,10000),('nominal_speed_mps',0,profile['maximum_speed_mps'])]:
            v=profile.get(key)
            if type(v) not in [int,float] or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid rotorcraft registry '+key)
        if profile.get('accepted_speed_range_mps')!=[0,profile['maximum_speed_mps']]:raise ValueError('Rotorcraft replay range must include hover and match the powered speed limit')
        return result
    if profile.get('integration') not in ['legacy_generic_v1','parametric_generic_v1']:raise ValueError('Unknown flight integration')
    if profile.get('controller','legacy_v1') not in ['legacy_v1','coordinated_body_rates_v2','coordinated_body_rates_v3','coordinated_energy_v4','coordinated_glide_v1']:raise ValueError('Unknown flight controller')
    if profile['integration']=='legacy_generic_v1' and profile.get('controller','legacy_v1')!='legacy_v1':raise ValueError('Legacy controller cannot silently change')
    def number(key,lo,hi):
        value=profile.get(key)
        if type(value) not in [int,float] or not math.isfinite(value) or not lo<=value<=hi:raise ValueError('Invalid flight profile '+key)
    for key,lo,hi in [('reference_length_m',2,300),('wing_span_m',1,128),('wing_area_m2',1,10000),('mass_kg',10,1e6),
        ('lift_alpha_per_rad',1,10),('induced_drag_k',.001,.3),('nominal_speed_mps',5,400),('minimum_clearance_m',100,10000)]:number(key,lo,hi)
    inertia=profile.get('inertia_kg_m2');envelope=profile.get('accepted_speed_range_mps')
    if not isinstance(inertia,list) or len(inertia)!=3 or any(type(v) not in [int,float] or not math.isfinite(v) or not 1<=v<=1e9 for v in inertia):raise ValueError('Invalid inertia')
    if any(inertia[i]>sum(inertia)-inertia[i]+1e-8 for i in range(3)):raise ValueError('Inertia violates principal-moment triangle inequality')
    if not isinstance(envelope,list) or len(envelope)!=2 or any(type(v) not in [int,float] or not math.isfinite(v) for v in envelope) or not 5<=envelope[0]<profile['nominal_speed_mps']<envelope[1]<=500:raise ValueError('Invalid accepted speed envelope')
    if profile.get('propulsion')=='power_prior':number('power_w',1000,1e8);number('propulsive_efficiency',.1,1)
    elif profile.get('propulsion')=='jet_thrust_prior':number('maximum_thrust_n',100,2e6);number('density_lapse_exponent',0,2)
    elif profile.get('propulsion')=='mixed_power_thrust_prior':
        if profile.get('controller')!='coordinated_energy_v4':raise ValueError('Mixed propulsion requires energy control for independent jet compensation')
        for key,lo,hi in [('power_w',1000,1e8),('propulsive_efficiency',.1,1),('maximum_thrust_n',100,2e6),
                          ('density_lapse_exponent',0,2),('initial_jet_throttle',0,1),('jet_throttle_slew_per_s',.01,1)]:number(key,lo,hi)
    elif profile.get('propulsion')=='unpowered_glider':
        if profile.get('controller')!='coordinated_glide_v1':raise ValueError('Unpowered flight requires the explicit glide controller')
        if any(k in profile for k in ['power_w','propulsive_efficiency','maximum_thrust_n','density_lapse_exponent']):raise ValueError('Unpowered profiles cannot contain an engine prior')
    else:raise ValueError('Unknown propulsion prior')
    if profile.get('controller')=='coordinated_glide_v1' and profile.get('propulsion')!='unpowered_glider':raise ValueError('Glide controller requires unpowered propulsion')
    if 'zero_alpha_lift_coefficient' in profile:number('zero_alpha_lift_coefficient',0,1)
    if 'zero_lift_drag_coefficient' in profile:number('zero_lift_drag_coefficient',.003,.2)
    for key in ['maximum_climb_mps','maximum_descent_mps']:
        if key in profile:
            if profile['integration']!='parametric_generic_v1' or profile['propulsion']=='unpowered_glider':raise ValueError('Powered custom vertical limits require a powered parametric profile')
            number(key,.1,30.)
    if profile['integration']=='legacy_generic_v1':
        expected=dict(reference_length_m=8.,wing_span_m=11.,wing_area_m2=16.,mass_kg=1200.,inertia_kg_m2=[1300.,1800.,2500.],
            propulsion='power_prior',power_w=180000.,propulsive_efficiency=.8,lift_alpha_per_rad=5.,induced_drag_k=.045,nominal_speed_mps=58.,minimum_clearance_m=180.)
        if any(profile.get(k)!=v for k,v in expected.items()) or profile.get('zero_lift_drag_coefficient',.025)!=.025:raise ValueError('Legacy profile cannot silently override the fixed legacy integrator')
    return copy.deepcopy(profile)

def load(profile_id):
    data=FILE.read_bytes()
    if len(data)>1024*1024:raise ValueError('Flight profile file exceeds bounds')
    library=json.loads(data)
    if library.get('schema_version')!=1 or not isinstance(library.get('profiles'),dict) or not 1<=len(library['profiles'])<=512 or profile_id not in library['profiles']:raise ValueError('Unknown flight profile')
    result=validate(library['profiles'][profile_id]);result['id']=profile_id
    result['library_sha256']=hashlib.sha256(data).hexdigest()
    return result
