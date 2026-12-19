"""Original four-motor camera-quad prior; external JSBSim six-DOF integration.

Forces, arm moments, aero reaction torque, rotor acceleration reaction and
gyroscopic moments all derive from actual motor states. There is no direct
attitude/position override. FLU motor geometry is reflected to JSBSim FRD.
Coefficients and mass properties are unmeasured scenario priors, not a named
manufacturer model. No ground effect, propwash, blade-element or stall model.
"""
import copy
import hashlib
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import jsbsim
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from motor_dynamics import advance

ROOT = Path(__file__).resolve().parents[1]
G = 9.80665
FT = .3048
LBF = 4.4482216152605
LBFT = 1.3558179483314
NED_TO_ENU = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
FLU_TO_FRD = np.diag([1., -1., -1.])


def validate(profile):
    if not isinstance(profile, dict) or profile.get('integration') != 'multirotor_powered_v1':
        raise ValueError('Explicit multirotor profile required')
    limits = dict(mass_kg=(.1, 25), rotor_radius_m=(.03, 1), maximum_omega_rad_s=(100, 1047),
                  thrust_coefficient_n_s2=(1e-8, .01), torque_thrust_ratio_m=(.001, .2),
                  motor_tau_s=(.005, .5), motor_acceleration_rad_s2=(100, 50000),
                  rotor_inertia_kg_m2=(1e-8, .005), motor_efficiency=(.5, 1),
                  maximum_electrical_power_w=(20, 100000), battery_energy_wh=(1, 5000),
                  maximum_speed_mps=(1, 40), maximum_climb_mps=(.1, 5), maximum_descent_mps=(.1, 2),
                  maximum_tilt_deg=(5, 35), maximum_horizontal_acceleration_mps2=(.1, 4),
                  maximum_jerk_mps3=(.1, 10))
    for key, (lo, hi) in limits.items():
        value = profile.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError('Invalid multirotor '+key)
    for key in ('inertia_kg_m2', 'drag_area_body_m2'):
        vector = profile.get(key)
        if not isinstance(vector, list) or len(vector) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in vector):
            raise ValueError('Invalid multirotor '+key)
    inertia = profile['inertia_kg_m2']
    if any(v > sum(inertia)-v+1e-12 for v in inertia): raise ValueError('Principal inertia triangle inequality')
    motors = profile.get('motors')
    if not isinstance(motors, list) or len(motors) != 4: raise ValueError('Exactly four explicit motors required')
    import re
    names = set()
    for motor in motors:
        if not isinstance(motor, dict) or not isinstance(motor.get('part_name'), str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,31}', motor['part_name']) or motor['part_name'].lower() in names:
            raise ValueError('Invalid or duplicate motor part')
        names.add(motor['part_name'].lower())
        if type(motor.get('spin')) != int or motor['spin'] not in (-1, 1): raise ValueError('Explicit opposite motor handedness required')
        position = motor.get('position_flu_m')
        if not isinstance(position, list) or len(position) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 3 for v in position): raise ValueError('Invalid motor arm')
    if sum(m['spin'] for m in motors) != 0: raise ValueError('Balanced opposing rotor directions required')
    matrix = allocation_matrix(profile)
    if np.linalg.matrix_rank(matrix) != 4 or np.linalg.cond(matrix) > 1000: raise ValueError('Uncontrollable motor geometry')
    hover = np.linalg.solve(matrix, np.array([profile['mass_kg']*G, 0., 0., 0.]))
    if np.min(hover) <= 0 or np.max(hover) >= profile['thrust_coefficient_n_s2']*profile['maximum_omega_rad_s']**2*.85:
        raise ValueError('Insufficient motor reserve for hover')
    # Conservative bound for all four motors at maximum speed, rho=1.6kg/m3,
    # and maximum positive acceleration simultaneously. No hidden power source.
    aero = 4*profile['thrust_coefficient_n_s2']*profile['torque_thrust_ratio_m']*profile['maximum_omega_rad_s']**3*1.6/1.225
    kinetic = 4*profile['rotor_inertia_kg_m2']*profile['maximum_omega_rad_s']*profile['motor_acceleration_rad_s2']
    if (aero+kinetic)/profile['motor_efficiency'] > profile['maximum_electrical_power_w']:
        raise ValueError('Motor speed/acceleration exceed declared electrical power envelope')
    return copy.deepcopy(profile)


def allocation_matrix(profile):
    positions = np.array([m['position_flu_m'] for m in profile['motors']])
    spins = np.array([m['spin'] for m in profile['motors']])
    return np.vstack((np.ones(4), positions[:, 1], -positions[:, 0], -spins*profile['torque_thrust_ratio_m']))


def motor_wrench(profile, omega, derivative, body_rates_flu, density=1.225):
    """Independent SI force/moment evaluation about the declared rigid-body CG."""
    omega = np.asarray(omega); derivative = np.asarray(derivative)
    rates = np.asarray(body_rates_flu); spins = np.array([m['spin'] for m in profile['motors']])
    if omega.shape != (4,) or derivative.shape != (4,) or rates.shape != (3,) or not np.isfinite(np.r_[omega, derivative, rates, density]).all() or np.min(omega) < 0 or not 0 < density <= 1.6:
        raise ValueError('Invalid motor wrench state')
    thrust = profile['thrust_coefficient_n_s2']*(density/1.225)*omega**2
    wrench = allocation_matrix(profile)@thrust
    acceleration_reaction = -float(spins@derivative)*profile['rotor_inertia_kg_m2']
    momentum = np.array([0., 0., float(spins@omega)*profile['rotor_inertia_kg_m2']])
    moments = wrench[1:]+np.array([0., 0., acceleration_reaction])-np.cross(rates, momentum)
    return np.array([0., 0., wrench[0]]), moments, thrust


class Multirotor:
    def __init__(self, latitude, longitude, altitude_m, heading_rad=0., speed_mps=0., dt=1/120, profile=None):
        self.profile = p = validate(profile)
        if not all(math.isfinite(v) for v in (latitude, longitude, altitude_m, heading_rad, speed_mps, dt)) or not -85 < latitude < 85 or not -180 <= longitude <= 180 or not 0 < dt <= 1/60 or not 0 <= speed_mps <= p['maximum_speed_mps']:
            raise ValueError('Invalid multirotor initial state')
        self.dt = dt; self.heading = heading_rad; self.altitude = altitude_m; self.speed = speed_mps
        self.origin = (latitude, longitude, altitude_m); self.position_target_ned = None
        self.acceleration_enu = np.zeros(3); self.altitude_integral = 0.; self.energy_used_j = 0.
        self.spin = np.array([m['spin'] for m in p['motors']]); self.angle = np.zeros(4)
        self.inertia = np.array(p['inertia_kg_m2']); self.matrix = allocation_matrix(p)
        self.substeps = max(1, math.ceil(dt*480-1e-10)); self.inner_dt = dt/self.substeps
        self._model_dir = None; self.fdm = None
        self._initialize_rigid_body(latitude, longitude, altitude_m, heading_rad, speed_mps)
        density = self.fdm['atmosphere/rho-slugs_ft3']*14.59390294/FT**3
        hover = np.linalg.solve(self.matrix, [p['mass_kg']*G, 0., 0., 0.])
        self.omega = np.sqrt(hover/(p['thrust_coefficient_n_s2']*density/1.225))
        if max(self.omega) >= p['maximum_omega_rad_s']*.95:
            self.close(); raise ValueError('Insufficient hover reserve at this density')
        self.command = self.omega.copy(); self.last_command = self.command.copy(); self.telemetry = {}
        self._forces(np.zeros(4))

    def _initialize_rigid_body(self, latitude, longitude, altitude, heading, speed):
        p = self.profile; folder = ROOT/'Saved/FlightProfiles'; folder.mkdir(parents=True, exist_ok=True)
        self._model_dir = tempfile.TemporaryDirectory(prefix='tt_multirotor_', dir=folder); root = Path(self._model_dir.name)
        tree = ET.parse(ROOT/'data/dynamics/aircraft/tt_generic/tt_generic.xml'); doc = tree.getroot(); doc.set('name', 'tt_multirotor')
        doc.find('fileheader/description').text = 'Original uncalibrated four-motor rigid body; actual motor forces and reaction moments.'
        for name, value in [('wingarea', 4*math.pi*p['rotor_radius_m']**2), ('wingspan', p['wing_span_m']), ('chord', p['reference_length_m'])]: doc.find('metrics/'+name).text = str(value)
        for name, value in zip(('ixx', 'iyy', 'izz'), p['inertia_kg_m2']): doc.find('mass_balance/'+name).text = str(value)
        doc.find('mass_balance/emptywt').text = str(p['mass_kg'])
        external = doc.find('external_reactions'); external.clear()
        for axis in ('x', 'y', 'z'):
            prop = 'truth/force_'+axis+'_lbs'; ET.SubElement(external, 'property').text = prop
            force = ET.SubElement(external, 'force', name='multirotor_'+axis, frame='BODY')
            ET.SubElement(ET.SubElement(force, 'function'), 'property').text = prop
            location = ET.SubElement(force, 'location', unit='M'); direction = ET.SubElement(force, 'direction')
            for key in ('x', 'y', 'z'):
                ET.SubElement(location, key).text = '0'; ET.SubElement(direction, key).text = '1' if key == axis else '0'
        aero = doc.find('aerodynamics'); aero.clear()
        for axis in ('roll', 'pitch', 'yaw'):
            prop = 'truth/'+axis+'-lbft'; ET.SubElement(aero, 'property').text = prop
            ET.SubElement(ET.SubElement(ET.SubElement(aero, 'axis', name=axis.upper()), 'function', name='truth/'+axis), 'property').text = prop
        dest = root/'aircraft/tt_multirotor'; dest.mkdir(parents=True); tree.write(dest/'tt_multirotor.xml', encoding='utf-8', xml_declaration=True)
        self.model_xml = (dest/'tt_multirotor.xml').read_bytes(); self.model_xml_sha256 = hashlib.sha256(self.model_xml).hexdigest()
        f = self.fdm = jsbsim.FGFDMExec(str(root)); f.set_debug_level(0); f.set_dt(self.inner_dt)
        if not f.load_model('tt_multirotor'): self.close(); raise RuntimeError('Multirotor rigid-body load failed')
        for key, value in {'ic/lat-geod-deg':latitude, 'ic/long-gc-deg':longitude, 'ic/h-sl-ft':altitude/FT, 'ic/psi-true-rad':heading, 'ic/vt-fps':speed/FT}.items(): f[key] = value
        if not f.run_ic(): self.close(); raise RuntimeError('Multirotor initialization failed')

    def close(self):
        self.fdm = None
        if self._model_dir: self._model_dir.cleanup(); self._model_dir = None

    def set_wind(self, north, east, down=0.):
        if not all(math.isfinite(v) and abs(v) <= 20 for v in (north, east, down)): raise ValueError('Invalid multirotor wind')
        for key, value in zip(('north', 'east', 'down'), (north, east, down)): self.fdm['atmosphere/wind-'+key+'-fps'] = value/FT

    def _attitude(self):
        f = self.fdm
        return NED_TO_ENU@Rotation.from_euler('ZYX', [f['attitude/psi-rad'], f['attitude/theta-rad'], f['attitude/phi-rad']]).as_matrix()@FLU_TO_FRD

    def _forces(self, acceleration):
        p, f = self.profile, self.fdm
        density = f['atmosphere/rho-slugs_ft3']*14.59390294/FT**3
        rates = FLU_TO_FRD@np.array([f['velocities/'+a+'-rad_sec'] for a in ('p', 'q', 'r')])
        force, moment, thrust = motor_wrench(p, self.omega, acceleration, rates, density)
        air = FLU_TO_FRD@np.array([f['velocities/'+a+'-aero-fps']*FT for a in ('u', 'v', 'w')])
        drag = -.5*density*np.array(p['drag_area_body_m2'])*np.linalg.norm(air)*air
        force += drag
        for axis, value in zip(('x', 'y', 'z'), FLU_TO_FRD@force): f['truth/force_'+axis+'_lbs'] = float(value/LBF)
        for axis, value in zip(('roll', 'pitch', 'yaw'), FLU_TO_FRD@moment): f['truth/'+axis+'-lbft'] = float(value/LBFT)
        power = p['thrust_coefficient_n_s2']*p['torque_thrust_ratio_m']*density/1.225*self.omega**3
        power += p['rotor_inertia_kg_m2']*self.omega*acceleration
        electrical = float(np.maximum(0., power).sum()/p['motor_efficiency'])
        if electrical > p['maximum_electrical_power_w']+1e-7: raise ValueError('Multirotor electrical power envelope exceeded')
        self.telemetry = dict(thrust_n=float(thrust.sum()), motor_thrust_n=thrust.copy(), body_force_flu_n=force.copy(),
                              body_moment_flu_nm=moment.copy(), body_drag_flu_n=drag.copy(), density_kg_m3=density,
                              electrical_power_w=electrical, available_power_w=p['maximum_electrical_power_w'])

    def _control(self):
        p, f = self.profile, self.fdm; rotation = self._attitude()
        vn, ve, vd = [f['velocities/v-'+a+'-fps']*FT for a in ('north', 'east', 'down')]
        desired_ned = np.array([self.speed*math.cos(self.heading), self.speed*math.sin(self.heading), 0.])
        error = self.altitude-f['position/h-sl-ft']*FT
        if self.position_target_ned is not None:
            lat, lon, alt = self.origin
            position = np.array([(f['position/lat-geod-deg']-lat)*math.pi/180*6378137,
                                 (f['position/long-gc-deg']-lon)*math.pi/180*6378137*math.cos(math.radians(lat)), alt-f['position/h-sl-ft']*FT])
            target = np.asarray(self.position_target_ned, dtype=float)
            if target.shape != (3,) or not np.isfinite(target).all() or max(abs(target)) > 10000: raise ValueError('Invalid quad position target')
            desired_ned = .8*(target-position)
            horizontal = np.linalg.norm(desired_ned[:2])
            if horizontal > p['maximum_speed_mps']: desired_ned[:2] *= p['maximum_speed_mps']/horizontal
            error = position[2]-target[2]
        self.altitude_integral = float(np.clip(self.altitude_integral+error*self.dt, -5, 5))
        desired_ned[2] = -float(np.clip(.8*error+.08*self.altitude_integral, -p['maximum_descent_mps'], p['maximum_climb_mps']))
        acceleration = NED_TO_ENU@(1.5*(desired_ned-[vn, ve, vd]))
        acceleration -= rotation@self.telemetry['body_drag_flu_n']/p['mass_kg']
        horizontal = np.linalg.norm(acceleration[:2])
        if horizontal > p['maximum_horizontal_acceleration_mps2']: acceleration[:2] *= p['maximum_horizontal_acceleration_mps2']/horizontal
        acceleration[2] = np.clip(acceleration[2], -2., 2.)
        delta = acceleration-self.acceleration_enu; maximum = p['maximum_jerk_mps3']*self.dt
        if np.linalg.norm(delta) > maximum: delta *= maximum/np.linalg.norm(delta)
        self.acceleration_enu += delta
        desired_force = p['mass_kg']*(self.acceleration_enu+[0., 0., G])
        max_horizontal_force = max(0., desired_force[2])*math.tan(math.radians(p['maximum_tilt_deg']))
        if np.linalg.norm(desired_force[:2]) > max_horizontal_force: desired_force[:2] *= max_horizontal_force/np.linalg.norm(desired_force[:2])
        z = desired_force/np.linalg.norm(desired_force); heading = np.array([math.sin(self.heading), math.cos(self.heading), 0.])
        y = np.cross(z, heading); y /= np.linalg.norm(y); x = np.cross(y, z)
        desired_rotation = np.column_stack((x, y, z))
        attitude_error = Rotation.from_matrix(rotation.T@desired_rotation).as_rotvec()
        rates = FLU_TO_FRD@np.array([f['velocities/'+a+'-rad_sec'] for a in ('p', 'q', 'r')])
        moments = self.inertia*(16.*attitude_error-6.*rates)+np.cross(rates, self.inertia*rates)
        wrench = np.r_[max(0., desired_force@rotation[:, 2]), moments]
        maximum = p['thrust_coefficient_n_s2']*self.telemetry['density_kg_m3']/1.225*p['maximum_omega_rad_s']**2
        allocation = np.linalg.solve(self.matrix, wrench)
        if min(allocation) < 0 or max(allocation) > maximum:
            # Bounded allocation retains actual achievable wrench; attitude/yaw
            # demands do not bypass motor saturation as injected free moments.
            weights = np.array([1., 2., 2., .5])
            allocation = lsq_linear(self.matrix*weights[:, None], wrench*weights, bounds=(0., maximum), method='bvls').x
        self.command = np.sqrt(np.clip(allocation, 0., maximum)/(p['thrust_coefficient_n_s2']*self.telemetry['density_kg_m3']/1.225))

    def step(self, heading_rad=None, altitude_m=None, speed_mps=None):
        p = self.profile
        if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in (heading_rad, altitude_m, speed_mps)): raise ValueError('Nonfinite multirotor command')
        if speed_mps is not None and not 0 <= speed_mps <= p['maximum_speed_mps']: raise ValueError('Quad speed outside envelope')
        if heading_rad is not None: self.heading = heading_rad
        if altitude_m is not None: self.altitude = altitude_m
        if speed_mps is not None: self.speed = speed_mps
        self._control(); self.last_command = self.command.copy()
        for _ in range(self.substeps):
            old = self.omega.copy(); original_angles = self.angle.copy()
            full = np.array([advance(a, w, c, p['motor_tau_s'], p['motor_acceleration_rad_s2'], self.inner_dt) for a, w, c in zip(original_angles, old, self.command)])
            midpoint = np.array([advance(a, w, c, p['motor_tau_s'], p['motor_acceleration_rad_s2'], self.inner_dt/2) for a, w, c in zip(original_angles, old, self.command)])
            self.omega = midpoint[:, 1]; derivative = (full[:, 1]-old)/self.inner_dt
            self._forces(derivative); self.energy_used_j += self.telemetry['electrical_power_w']*self.inner_dt
            if self.energy_used_j > p['battery_energy_wh']*3600: raise ValueError('Quad battery scenario energy exhausted; shorten the clip')
            if not self.fdm.run(): raise RuntimeError('Multirotor rigid-body integration failed')
            self.angle = full[:, 0]; self.omega = full[:, 1]
        self._forces(np.clip((self.command-self.omega)/p['motor_tau_s'], -p['motor_acceleration_rad_s2'], p['motor_acceleration_rad_s2']))
        return self.state()

    def state(self):
        f = self.fdm
        return dict(time_s=f.get_sim_time(), latitude=f['position/lat-geod-deg'], longitude=f['position/long-gc-deg'], altitude_m=f['position/h-sl-ft']*FT,
                    velocity_ned_mps=np.array([f['velocities/v-'+a+'-fps']*FT for a in ('north', 'east', 'down')]),
                    rpy_rad=np.array([f['attitude/'+a+'-rad'] for a in ('phi', 'theta', 'psi')]),
                    rates_body_rad_s=np.array([f['velocities/'+a+'-rad_sec'] for a in ('p', 'q', 'r')]), airspeed_mps=f['velocities/vtrue-fps']*FT,
                    motor_angles_rad=self.spin*self.angle, motor_omega_rad_s=self.spin*self.omega,
                    last_motor_command_rad_s=self.spin*self.last_command, energy_used_j=self.energy_used_j,
                    battery_remaining_j=self.profile['battery_energy_wh']*3600-self.energy_used_j, **self.telemetry)
