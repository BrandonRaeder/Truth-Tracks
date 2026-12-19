"""Exercise a proposed flight prior before admitting its visual model to playback."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from flight_dynamics import Aircraft, angle
from flight_profiles import validate

ROOT = Path(__file__).resolve().parents[1]


def bounded_speed_change(profile):
    """Exercise acceleration while leaving half the upper-envelope margin."""
    return min(7.5, .5*(profile['accepted_speed_range_mps'][1]-profile['nominal_speed_mps']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    profile = validate(json.loads(args.profile.read_bytes()))
    nominal = profile['nominal_speed_mps']
    cases = [('level', 500, nominal, 0, 0, 0), ('turn', 500, nominal, 45, 0, 0),
             ('climb', 500, nominal, 0, min(150,profile.get('maximum_climb_mps',3.)*50), 0),
             ('descent', 1500, nominal, 0, -min(100,profile.get('maximum_descent_mps',3.)*50), 0),
             ('speed_change', 500, nominal, 0, 0, bounded_speed_change(profile))]
    results = []
    passed = True
    for name, altitude, speed, turn, climb, speed_change in cases:
        aircraft = Aircraft(47.5, -122.4, altitude, speed_mps=speed, profile=profile)
        states = []
        try:
            for index in range(14400):
                active = index >= 2400
                states.append(aircraft.step(heading_rad=math.radians(turn) if active else 0,
                                           altitude_m=altitude + (climb if active else 0),
                                           speed_mps=speed + (speed_change if active else 0)))
            xml_sha = aircraft.model_xml_sha256
        finally:
            aircraft.close()
        heights = np.array([s['altitude_m'] for s in states])
        speeds = np.array([s['airspeed_mps'] for s in states])
        alpha = np.array([s['alpha_rad'] for s in states])
        beta = np.array([s['beta_rad'] for s in states])
        bank = np.array([s['rpy_rad'][0] for s in states])
        controls = np.array([s['controls'] for s in states])
        altitude_error = abs(heights[-1] - (altitude + climb))
        heading_error = abs(angle(states[-1]['rpy_rad'][2] - math.radians(turn)))
        speed_error = abs(speeds[-1] - (speed + speed_change))
        checks = dict(finite=all(np.isfinite(a).all() for a in [heights, speeds, alpha, beta, bank, controls]),
                      within_speed_envelope=profile['accepted_speed_range_mps'][0] < speeds.min() <= speeds.max() < profile['accepted_speed_range_mps'][1],
                      bounded_angles=abs(alpha).max() < .15 and abs(beta).max() < .1 and abs(bank).max() < math.radians(35),
                      final_altitude=altitude_error < 5, final_heading=heading_error < math.radians(2), final_speed=speed_error < 3,
                      actuator_slew=bool(np.all(np.max(abs(np.diff(controls, axis=0)), axis=0) <= np.array([.8,.6,.6,.25])/120 + 1e-8)))
        if name == 'level':
            checks['level_altitude'] = abs(heights-altitude).max() < 2
        if profile.get('controller') in ['coordinated_body_rates_v3','coordinated_energy_v4']:
            bank_commands=np.array([s['bank_command_rad'] for s in states])
            checks['bank_command_slew']=abs(np.diff(bank_commands)).max()<=math.radians(10)/120+1e-10
        checks = {k: bool(v) for k, v in checks.items()}
        case_passed = all(checks.values())
        passed &= case_passed
        results.append(dict(case=name, passed=case_passed, checks=checks, seconds=120, samples=len(states),
                            requested_speed_change_mps=speed_change,requested_altitude_change_m=climb,
                            altitude_range_m=[float(heights.min()),float(heights.max())], airspeed_range_mps=[float(speeds.min()),float(speeds.max())],
                            maximum_alpha_rad=float(abs(alpha).max()),maximum_beta_rad=float(abs(beta).max()),maximum_bank_deg=float(np.rad2deg(abs(bank).max())),
                            final_altitude_error_m=float(altitude_error),final_heading_error_deg=float(math.degrees(heading_error)),final_speed_error_mps=float(speed_error),model_xml_sha256=xml_sha))
        print(name + ' ' + ('PASS' if case_passed else 'FAIL') + ' ' + json.dumps(checks), flush=True)
    result = dict(passed=passed, profile_file=str(args.profile), profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
                  cases=results, scope='Bounded cruise/controller validation of a declared unmeasured prior; not manufacturer flight-model or takeoff/landing validation.')
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
