import copy, json, math, sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rotorcraft_dynamics import ROOT, G, Rotorcraft, induced_velocity, rotor_power, power_limited_thrust, hover_thrust_capacity, validate, coaxial_rotor_powers, coaxial_operating_point

def profile():
    return json.loads((ROOT/'data/dynamics/candidate_rotorcraft_profiles/r44_powered_prior_v1.json').read_bytes())

class RotorcraftPhysicsTests(unittest.TestCase):
    def test_analytic_hover_capacity_matches_power_solution(self):
        for coaxial in (False,True):
            p=profile()
            if coaxial:p.update(tail_arm_m=0.,reaction_torque_sign=0,maximum_coaxial_thrust_split=.2)
            for density in (.8,1.225):
                numerical,_=power_limited_thrust(p,density)
                self.assertAlmostEqual(hover_thrust_capacity(p,density),numerical,delta=.002)

    def test_low_power_margin_braking_retains_altitude(self):
        p=profile();p.update(mass_kg=4300,rotor_radius_m=7.,main_rpm=324,maximum_continuous_power_w=790000,
            profile_power_w=110000,drag_area_body_m2=[2.5,6,6],tail_arm_m=8.6358,inertia_kg_m2=[10535,17964,28362])
        a=Rotorcraft(47.5,-122.4,500,profile=p)
        try:
            maximum_error=0.;limited=False
            for i in range(14400):
                speed=30 if 2400<=i<8400 else 0
                state=a.step(speed_mps=speed);maximum_error=max(maximum_error,abs(state['altitude_m']-500))
                limited|=state['power_limited_tilt_fraction']<.99
                self.assertLessEqual(state['shaft_power_w'],state['available_power_w']+1e-5)
            self.assertTrue(limited);self.assertLess(maximum_error,3.)
            self.assertLess(abs(state['altitude_m']-500),1.)
            self.assertLess(np.linalg.norm(state['velocity_ned_mps'][:2]),1.)
        finally:a.close()

    def test_coaxial_power_cost_and_limited_yaw(self):
        p=profile();p.update(tail_arm_m=0.,reaction_torque_sign=0,maximum_coaxial_thrust_split=.2)
        weight=p['mass_kg']*G;rho=1.225;omega=p['main_rpm']*2*math.pi/60
        balanced=coaxial_rotor_powers(p,weight,0.,rho)
        np.testing.assert_allclose(balanced[0],balanced[1])
        single=profile()
        self.assertAlmostEqual(sum(balanced),rotor_power(single,weight,rho),places=3)
        differential=coaxial_rotor_powers(p,weight,.15,rho)
        self.assertGreater(sum(differential),sum(balanced))
        available=sum(balanced)*1.1
        a=coaxial_operating_point(p,weight,rho,available,1e6)
        b=coaxial_operating_point(p,weight,rho,available,-1e6)
        self.assertLessEqual(max(a['upper_power_w'],a['lower_power_w']),available/2+1e-5)
        self.assertLess(a['split'],p['maximum_coaxial_thrust_split'])
        self.assertAlmostEqual(a['yaw_moment_nm'],-b['yaw_moment_nm'])
        self.assertAlmostEqual(a['yaw_moment_nm'],(a['lower_power_w']-a['upper_power_w'])/omega)
        stopped=coaxial_operating_point(p,0,rho,available,1e6)
        self.assertEqual(stopped['yaw_moment_nm'],0.)

    def test_inclined_coaxial_hover_axis(self):
        p=profile();p.update(tail_arm_m=0.,reaction_torque_sign=0,maximum_coaxial_thrust_split=.2,shaft_forward_tilt_deg=5.)
        a=Rotorcraft(47.5,-122.4,500,profile=p)
        try:
            state=a.state();angle=math.radians(5)
            self.assertGreater(state['body_force_n'][0],0.)
            self.assertAlmostEqual(state['body_force_n'][0]/-state['body_force_n'][2],math.tan(angle),places=6)
            self.assertEqual(state['tail_force_n'],0.)
            for _ in range(1200):state=a.step()
            self.assertLess(np.linalg.norm(state['velocity_ned_mps']),.2)
            self.assertLess(abs(state['altitude_m']-500),.3)
            self.assertLess(abs(state['rpy_rad'][1]-angle),.01)
        finally:a.close()

    def test_momentum_hover_and_axial_analytic_solutions(self):
        thrust,rho,area=9000.,1.1,75.
        for climb in [0.,3.,-1.]:
            expected=-climb/2+math.sqrt((climb/2)**2+thrust/(2*rho*area))
            self.assertAlmostEqual(induced_velocity(thrust,rho,area,0.,climb),expected,places=7)
        v=induced_velocity(thrust,rho,area,25.,0.)
        self.assertAlmostEqual(2*rho*area*v*math.hypot(25.,v),thrust,places=4)
        v=induced_velocity(thrust,rho,area,45.,-1.5)
        self.assertAlmostEqual(2*rho*area*v*math.hypot(45.,v-1.5),thrust,places=4)

    def test_power_lapse_and_translation(self):
        p=profile();weight=p['mass_kg']*G
        self.assertLess(rotor_power(p,weight,1.225,25),rotor_power(p,weight,1.225,0))
        low,_=power_limited_thrust(p,.8);sea,_=power_limited_thrust(p,1.225)
        self.assertLess(low,sea)
        for rho in [.8,1.225]:
            t,power=power_limited_thrust(p,rho)
            self.assertLessEqual(rotor_power(p,t,rho),power+1e-5)

    def test_profile_and_command_rejection(self):
        for key,value in [('mass_kg',float('nan')),('rotor_radius_m',True),('tail_arm_m',0),('reaction_torque_sign',.5),('inertia_kg_m2',[1,1,10]),('shaft_forward_tilt_deg',float('nan'))]:
            p=profile();p[key]=value
            with self.assertRaises(ValueError):validate(p)
        a=Rotorcraft(47.5,-122.4,500,profile=profile())
        try:
            for kwargs in [dict(speed_mps=100),dict(altitude_m=float('nan')),dict(heading_rad=True)]:
                with self.assertRaises(ValueError):a.step(**kwargs)
        finally:a.close()

    def test_weight_tail_reaction_and_vertical_lift(self):
        a=Rotorcraft(47.5,-122.4,500,profile=profile())
        try:
            s=a.state();p=a.profile
            self.assertAlmostEqual(s['thrust_n'],p['mass_kg']*G,places=4)
            self.assertAlmostEqual(s['body_force_n'][2],-p['mass_kg']*G,places=4)
            self.assertGreater(s['tail_force_n'],0)
            self.assertAlmostEqual(s['net_yaw_moment_nm'],0,places=8)
            self.assertAlmostEqual(s['tail_force_n']*p['tail_arm_m'],s['reaction_torque_nm'],places=6)
        finally:a.close()

    def test_replay_deterministic_and_failed_hover_cleanup(self):
        outputs=[]
        for _ in range(2):
            a=Rotorcraft(47.5,-122.4,500,profile=profile())
            try:
                for i in range(240):s=a.step(speed_mps=10,heading_rad=.2)
                outputs.append(np.concatenate([s['velocity_ned_mps'],s['rpy_rad'],s['controls']]))
            finally:a.close()
        np.testing.assert_array_equal(*outputs)
        p=profile();p['mass_kg']=4000
        before=set((ROOT/'Saved/FlightProfiles').glob('tt_rotor_*'))
        with self.assertRaises(ValueError):Rotorcraft(47.5,-122.4,500,profile=p)
        self.assertEqual(before,set((ROOT/'Saved/FlightProfiles').glob('tt_rotor_*')))

    def test_step_convergence_and_fleet_pose_bridge(self):
        from flight_dynamics import create_aircraft
        from flight_profiles import validate as validate_flight
        from prepare_fleet import aircraft_states, samples_from_poses
        finals=[]
        for dt in [1/60,1/120]:
            a=create_aircraft(47.5,-122.4,500,dt=dt,profile=profile())
            try:
                for i in range(round(15/dt)):
                    s=a.step(speed_mps=12,heading_rad=.5,altitude_m=510)
                finals.append(s)
            finally:a.close()
        self.assertLess(abs(finals[0]['altitude_m']-finals[1]['altitude_m']),.1)
        self.assertLess(np.linalg.norm(finals[0]['velocity_ned_mps']-finals[1]['velocity_ned_mps']),.05)
        self.assertLess(np.linalg.norm(finals[0]['rpy_rad']-finals[1]['rpy_rad']),.005)
        # Synthetic metadata tests the real fleet projection/pose route. This
        # does not register an unreviewed downloaded helicopter in the catalog.
        p=profile();p.update(reference_length_m=9.,wing_span_m=10.,minimum_clearance_m=300.,
                             nominal_speed_mps=0.,accepted_speed_range_mps=[0,45])
        validate_flight(p)
        scene=json.loads((ROOT/'data/scenes/online_alki.json').read_bytes())
        poses,meta=aircraft_states(scene,np.arange(121)/120,0,1,np.random.default_rng(42),profile=p)
        replay=samples_from_poses(poses)
        self.assertEqual(meta['motion_family'],'powered_rotorcraft')
        self.assertIsNone(meta['max_abs_alpha_rad'])
        self.assertTrue(np.isfinite(replay).all())
        np.testing.assert_allclose(np.linalg.norm(replay[:,6:10],axis=1),1.,atol=1e-12)
