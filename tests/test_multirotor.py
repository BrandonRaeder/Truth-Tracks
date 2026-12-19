import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'tools'))
from motor_dynamics import advance
from motor_replay import write, load, at, load_manifest
from multirotor_dynamics import motor_wrench, validate, allocation_matrix


def profile(): return json.loads((ROOT/'data/dynamics/candidate_flight_profiles/camera_quad_powered_prior_v1.json').read_bytes())


class MultirotorTests(unittest.TestCase):
    def test_motor_analytic_against_independent_numerical_ode(self):
        for angle, omega, command, seconds in ((0., 0., 900., .3), (1., 700., 400., .15), (-2., -100., -800., .2), (20., 650., 650., .0125)):
            result = solve_ivp(lambda t, y:[y[1], np.clip((command-y[1])/.025, -6000., 6000.)], [0., seconds], [angle, omega], rtol=1e-11, atol=1e-11, max_step=.0002)
            np.testing.assert_allclose(advance(angle, omega, command, .025, 6000., seconds), result.y[:, -1], atol=2e-7, rtol=0)

    def test_motor_semigroup_and_cw(self):
        a = advance(0., 100., 900., .025, 6000., .157)
        b = advance(0., 100., 900., .025, 6000., .08)
        b = advance(*b, 900., .025, 6000., .077)
        np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(advance(0., -100., -900., .025, 6000., .157), -np.array(a), atol=1e-12)
        for bad in ((0., 0., 900., 0., 6000., .1), (0., 0., 900., .025, 0., .1), (0., math.nan, 1., .025, 6000., .1)):
            with self.assertRaises(ValueError): advance(*bad)

    def test_wrench_matches_independent_arm_cross_products(self):
        p = profile(); w = np.array([600., 650., 700., 750.]); d = np.zeros(4)
        force, moment, thrust = motor_wrench(p, w, d, np.zeros(3))
        independent = np.zeros(3)
        for motor, t in zip(p['motors'], thrust):
            independent += np.cross(motor['position_flu_m'], [0., 0., t])
            independent[2] -= motor['spin']*t*p['torque_thrust_ratio_m']
        np.testing.assert_allclose(force, [0., 0., sum(thrust)], atol=1e-14)
        np.testing.assert_allclose(moment, independent, atol=1e-14)

    def test_internal_spinup_reaction_conserves_angular_momentum(self):
        p = profile(); p['torque_thrust_ratio_m'] = 0.
        d = np.array([1000., 0., 0., 0.]); w = np.zeros(4)
        _, moment, _ = motor_wrench(p, w, d, np.zeros(3))
        rotor_momentum_rate = p['rotor_inertia_kg_m2']*sum(m['spin']*v for m, v in zip(p['motors'], d))
        self.assertAlmostEqual(moment[2]+rotor_momentum_rate, 0., places=14)

    def test_gyroscopic_coupling_and_balanced_hover(self):
        p = profile(); w = np.array([680., 650., 650., 680.]); rates = np.array([.2, .3, .4])
        _, moving, _ = motor_wrench(p, w, np.zeros(4), rates)
        _, stationary, _ = motor_wrench(p, w, np.zeros(4), np.zeros(3))
        momentum = p['rotor_inertia_kg_m2']*sum(m['spin']*v for m, v in zip(p['motors'], w))
        np.testing.assert_allclose(moving-stationary, [-rates[1]*momentum, rates[0]*momentum, 0.], atol=1e-14)
        hover = np.linalg.solve(allocation_matrix(p), [1.5*9.80665, 0., 0., 0.])
        _, moment, _ = motor_wrench(p, np.sqrt(hover/p['thrust_coefficient_n_s2']), np.zeros(4), np.zeros(3))
        np.testing.assert_allclose(moment, 0., atol=1e-14)

    def test_profile_rejects_uncontrollable_duplicate_and_insufficient_power(self):
        validate(profile())
        for mutation in ('geometry', 'duplicate', 'spin', 'power', 'hover'):
            p = profile()
            if mutation == 'geometry':
                for m in p['motors']: m['position_flu_m'] = [0., 0., .1]
            if mutation == 'duplicate': p['motors'][1]['part_name'] = p['motors'][0]['part_name']
            if mutation == 'spin': p['motors'][1]['spin'] = p['motors'][0]['spin']
            if mutation == 'power': p['maximum_electrical_power_w'] = 20.
            if mutation == 'hover': p['mass_kg'] = 25.
            with self.assertRaises(ValueError, msg=mutation): validate(p)

    def test_stream_roundtrip_subframe_negative_controls_and_profile_binding(self):
        laws = [[.025, 6000., 1.], [.025, 6000., -1.]]
        records = []; angles = [0., 0.]; omega = [300., -400.]
        for tick in range(16):
            commands = [900. if tick < 8 else 400., -800. if tick < 5 else -200.]
            records.append([[angles[j], omega[j], commands[j]] for j in range(2)])
            for j in range(2): angles[j], omega[j] = advance(angles[j], omega[j], commands[j], *laws[j][:2], 1/120)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'motors.bin'; stream = write(path, records, laws)
            replay = load(path, stream['binary_sha256'])
            np.testing.assert_allclose(at(*replay, 1, .0031), advance(0., -400., -800., .025, 6000., .0031))
            original = path.read_bytes(); bad = bytearray(original)
            # First next-tick angle changed; remains finite but violates dynamics.
            import struct
            struct.pack_into('<d', bad, 24+2*24+2*24, 0.)
            path.write_bytes(bad)
            with self.assertRaises(ValueError): load(path)
            with self.assertRaises(ValueError): load(path, stream['binary_sha256'])
            path.write_bytes(original)
            spec = dict(actors=[dict(id='quad', flight_profile=dict(integration='multirotor_powered_v1', motor_tau_s=.025, motor_acceleration_rad_s2=6000., motors=[dict(part_name='A', spin=1), dict(part_name='B', spin=-1)]))],
                        motor_stream=dict(stream, bindings=[dict(actor_id='quad', part_name='A', track_index=0), dict(actor_id='quad', part_name='B', track_index=1)]))
            load_manifest(folder, spec)
            bad_spec = copy.deepcopy(spec); bad_spec['motor_stream']['bindings'][1]['track_index'] = 0
            with self.assertRaises(ValueError): load_manifest(folder, bad_spec)
            bad_spec = copy.deepcopy(spec); bad_spec.pop('motor_stream')
            with self.assertRaises(ValueError): load_manifest(folder, bad_spec)


if __name__ == '__main__': unittest.main()
