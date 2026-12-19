"""MIT. Ocean dataset v2 fleet preparation: tools/prepare_fleet.py plus per-ship manoeuvres and kinematic planing.

    prepare_fleet_v2.py --ship-manoeuvres <json list, one per --ship-fleet model> <every prepare_fleet.py argument>

The hashed v1 sources (prepare_fleet.py, spectral_seakeeping.py, marine_dynamics.py, hydrodynamic_hull.py,
ocean_fluid.py) are NOT modified, so Unreal's provenance checks of other prepared clips stay valid. This module
extends them at import time (also inside the spawn workers, which import it to unpickle `ship_job`):
  * NavigableWater.route(..., manoeuvre=): recorded-window route whose 10 s path follows the manoeuvre (ideal
    kinematics; tools/ship_manoeuvres_v2.py). The pre-roll stays straight upstream. Fit, shore safety and
    collision separation are checked on that path.
  * displacement hulls: the Clarke83 autopilot / thrust controller is commanded per tick (heading offset, speed
    ramp), and the incident-pressure half steps use the vessel's actual velocity.
  * kinematic_planing_v1 craft (Froude > the displacement guard): prescribed path and attitude, with no force
    history. Unreal accepts these actors per actor (TruthFleet.cpp, ocean v2 patch).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import prepare_fleet as PF                # noqa: E402
import spectral_seakeeping as SS          # noqa: E402
import ship_manoeuvres_v2 as SM           # noqa: E402

MANOEUVRES = []   # request-order list, set by main() in the parent; carried to workers inside `visual`
ROUTE_RNG = [None]   # --route-seed: per-clip route placement stream (the manifest / Unreal seed stays prepare_fleet's --seed)
V2_SOURCES = ('tools/prepare_fleet_v2.py', 'tools/ship_manoeuvres_v2.py')


def _digest(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------ routing
_route_v1 = PF.NavigableWater.route


def route_v2(self, length, beam, draft, duration, rng, occupied, motion_reserve=.3, speed_mps=3., recorded_s=None, manoeuvre=None):
    if manoeuvre is None:
        return _route_v1(self, length, beam, draft, duration, rng, occupied, motion_reserve, speed_mps, recorded_s)
    planing = manoeuvre.get('motion_model') == SM.MODEL
    rng = ROUTE_RNG[0] if ROUTE_RNG[0] is not None else rng
    if not (math.isfinite(speed_mps) and .1 <= speed_mps <= 20 and math.isfinite(length) and length > 0):
        raise ValueError('Route speed outside .1-20 m/s')
    if not planing and speed_mps / math.sqrt(9.80665 * length) > self.froude_cap + 1e-12:
        raise ValueError('Route speed exceeds bounded low-speed displacement prior (Froude<=%.2f)' % self.froude_cap)
    if not (self.fit_recorded_only and recorded_s is not None and 0 < recorded_s < duration):
        raise ValueError('v2 manoeuvres need --route-fit recorded')
    self.for_hull(draft, motion_reserve)
    radius = math.hypot(length, beam) * .5 + 4
    candidates = np.argwhere(self.clearance > radius + 10)
    if len(candidates) == 0:
        raise ValueError(f'No depth/shore clearance for {length:g} m vessel')
    t = self.terrain
    speed = float(speed_mps)
    pre = speed * (duration - recorded_s)
    rel = SM.recorded_points(manoeuvre, speed, recorded_s)
    m0 = rel.mean(0)
    reach = float(np.linalg.norm(rel - m0, axis=1).max())
    centres = np.column_stack((t['west_m'] + candidates[:, 1] * self.dx, t['north_m'] - candidates[:, 0] * self.dy))
    if self.placement_radius is not None:
        candidates = candidates[np.linalg.norm(centres, axis=1) + radius + reach <= self.placement_radius]
    if not len(candidates):
        raise ValueError('No route fits the requested placement radius and full-hull extent')
    for attempt in range(4000):
        iy, ix = candidates[rng.integers(len(candidates))]
        centre = np.array([t['west_m'] + ix * self.dx, t['north_m'] - iy * self.dy])
        yaw = float(rng.uniform(-math.pi, math.pi))
        c, s = math.cos(yaw), math.sin(yaw)
        path = centre + (rel - m0) @ np.array([[c, s], [-s, c]])
        d = np.array([c, s])
        rec0 = path[0]
        start = rec0 - d * pre
        probes = np.vstack([start + np.linspace(0, pre, max(2, math.ceil(pre) + 1))[:, None] * d, path])
        if not self.safe(probes, radius).all():
            continue
        corridor = shapely.LineString(path)
        if any(corridor.distance(other) < radius + other_radius + 5 for other, other_radius in occupied):
            continue
        occupied.append((corridor, radius))
        return start, yaw, speed, radius
    raise ValueError(f'Cannot fit a collision-separated {duration:g} s route for {length:g} m ship; reduce duration/count or increase scene size')


# ------------------------------------------------------------------------------------------ planning
_plan_v1 = SS.plan_vessel_context


def plan_vessel_context_v2(water, times, visual, model_id, rng, occupied, hz, forcing):
    m = visual.get('manoeuvre')
    if m is None:
        return _plan_v1(water, times, visual, model_id, rng, occupied, hz, forcing)
    data = SS.load_motion_hull(model_id, visual)
    proxy = data.get('geometry_match') == 'parametric_scenario_proxy'
    spacing = max(.15, min(10., data['length_m'] / 48., data['beam_m'] / 4.)) if proxy else None
    hull = SS.PressureHull(data, spacing)
    visual_corners = None
    navigation_draft = hull.draft
    if proxy:
        import itertools
        corners = []
        for part in visual['parts'].values():
            origin = np.asarray(part['bounds_origin_cm'], float)
            extent = np.asarray(part['bounds_extent_cm'], float)
            position = np.asarray(part['position_flu_m'], float)
            for signs in itertools.product((-1, 1), repeat=3):
                corners.append((origin + extent * np.asarray(signs)) * [.01, -.01, .01] + position)
        visual_corners = np.asarray(corners)
        navigation_draft = max(hull.draft, float(-visual_corners[:, 2].min()))
    planing = m.get('motion_model') == SM.MODEL
    # planing craft replay a prescribed path: no hydrodynamic pre-roll beyond a short straight run-in
    warmup = 2.0 if planing else math.ceil(max(20., 3 * max(2 * math.pi / hull.omega)) * hz) / hz
    if warmup > 120:
        raise ValueError('Hull pre-roll exceeds bounded offline preparation budget')
    reserve = min(20., max(1., float(forcing['wind_u10_mps']) ** 2 / SS.G * .2 + 1.))
    speed = float(visual.get('transit_speed_override_mps', m['v0']))
    start, yaw, speed, radius = water.route(visual['length_m'], visual['beam_m'], navigation_draft, times[-1] + warmup, rng,
                                            occupied, motion_reserve=reserve, speed_mps=speed, recorded_s=float(times[-1]),
                                            manoeuvre=dict(m, v0=speed))
    return dict(version=1, model_id=model_id, hz=hz, duration_s=float(times[-1]), forcing=dict(forcing),
                visual_dimensions_m=[visual['length_m'], visual['beam_m']], hull_state=dict(hull.__dict__),
                proxy=proxy, visual_corners=visual_corners, navigation_draft=navigation_draft,
                warmup=warmup, reserve=reserve, start=start, yaw=yaw, speed=speed, radius=radius,
                speed_bounds=None, froude_limit=None, manoeuvre=dict(m, v0=speed))


# ------------------------------------------------------------------------------------------ motion
_states_v1 = SS.vessel_states


def _planing_states(scene, water, levels, times, visual, model_id, hz, forcing, context):
    hull = SS.restore_planned_hull(context)
    m = context['manoeuvre']
    yaw, speed, start, radius = context['yaw'], context['speed'], context['start'], context['radius']
    rec0 = np.asarray(start) + np.array([math.cos(yaw), math.sin(yaw)]) * speed * context['warmup']
    t = np.asarray(times, float)
    e, n, psi, v, r, a = SM.ideal_path(m, yaw, t)
    e, n = e + rec0[0], n + rec0[1]
    # fetch-limited JONSWAP Hs / Tp of the clip's sea (same formula as ocean_dataset_v1.jonswap_stats)
    u10, fetch = max(float(forcing['wind_u10_mps']), 0.5), float(forcing['fetch_m'])
    x = SS.G * fetch / u10 ** 2
    hs = min(0.0016 * math.sqrt(x) * u10 ** 2 / SS.G, 0.21 * u10 ** 2 / SS.G)
    tp = max(1.0, min(0.286 * x ** (1 / 3) * u10 / SS.G, 7.69 * u10 / SS.G))
    seed = int(hashlib.sha256((model_id + repr(round(yaw, 9))).encode()).hexdigest()[:8], 16)
    heave, roll, pitch = SM.planing_attitude(hull.length, hull.beam, hull.draft, v, r, a, t, hs, tp,
                                             math.radians(float(forcing['wind_from_deg'])), float(psi[0]), seed)
    states = []
    for j in range(len(t)):
        q = np.array([heave[j], roll[j], pitch[j]])
        _, rotation, cg = hull.geometry(q, e[j], n[j], psi[j])
        root = cg - rotation.apply(hull.cg)
        root[2] += levels[j] - scene['origin']['altitude_m']
        states.append([*root, *rotation.as_quat()])
    states = np.asarray(states)
    if not water.safe(states[:, :2], radius).all():
        raise ValueError('Planing craft leaves its checked shore reserve')
    planing = dict(model=SM.MODEL, scope=SM.__doc__.split('\n\n')[0].strip(),
                   froude_length=[float((v / math.sqrt(SS.G * hull.length)).min()), float((v / math.sqrt(SS.G * hull.length)).max())],
                   trim_deg_range=[float(np.degrees(-pitch).min()), float(np.degrees(-pitch).max())],
                   bank_deg_max=float(np.degrees(np.abs(roll)).max()), rise_m_max=float(heave.max()), sea_hs_m=hs, sea_tp_s=tp,
                   source_sha256={p: _digest(p) for p in V2_SOURCES})
    meta = dict(length_m=visual['length_m'], beam_m=visual['beam_m'], draft_m=hull.draft, speed_command_mps=speed,
                clearance_disc_radius_m=radius, model='kinematic planing path + prescribed attitude (no hydrodynamics)',
                visual='selected_prepared_asset', seakeeping_mode=SM.MODEL, motion_model=SM.MODEL, planing=planing,
                manoeuvre=m, speed_profile_mps=[float(v.min()), float(v.max())],
                yaw_rate_deg_s_max=float(np.degrees(np.abs(r)).max()))
    return states, meta


def vessel_states_v2(scene, water, levels, times, visual, model_id, rng, occupied, hz, forcing, planned_context=None):
    m = visual.get('manoeuvre')
    if m is None:
        return _states_v1(scene, water, levels, times, visual, model_id, rng, occupied, hz, forcing, planned_context)
    context = planned_context or plan_vessel_context_v2(water, times, visual, model_id, rng, occupied, hz, forcing)
    if planned_context is not None:
        water.for_hull(context['navigation_draft'], context['reserve'])
    if context['manoeuvre'].get('motion_model') == SM.MODEL:
        return _planing_states(scene, water, levels, times, visual, model_id, hz, forcing, context)
    return _displacement_states(scene, water, levels, times, visual, model_id, hz, forcing, context)


def _displacement_states(scene, water, levels, times, visual, model_id, hz, forcing, context):
    """spectral_seakeeping.vessel_states with per-tick heading / speed commands (identical otherwise)."""
    from marine_dynamics import Vessel
    from ocean_fluid import OceanFluid
    started = time.monotonic()
    hull = SS.restore_planned_hull(context)
    m = context['manoeuvre']
    proxy = context['proxy']
    visual_corners = context['visual_corners']
    navigation_draft = context['navigation_draft']
    warmup, reserve, start, yaw, speed, radius = (context[k] for k in ('warmup', 'reserve', 'start', 'yaw', 'speed', 'radius'))
    cb = hull.mass / (SS.RHO * hull.length * hull.beam * hull.draft)
    vessel = Vessel(hull.length, hull.beam, hull.draft, start, yaw, speed, block_coefficient=cb)
    params = {k: forcing[k] for k in ('grid', 'wind_u10_mps', 'fetch_m', 'wind_from_deg', 'seed')}
    max_depth = min(100., max(8., hull.draft + reserve * 2 + 5))
    q = np.zeros(3)
    velocity = np.zeros(3)
    states, history, responses, cmds = [], [], [], []
    consumed = 0.
    warmup_ticks = round(warmup * hz)
    total = warmup_ticks + len(times)
    step = 1 / hz
    with OceanFluid(**params, depths=SS.depth_profile(max_depth, .075, 1.35), field_hz=30, pressure_only=True) as fluid:
        for i in range(total):
            clock = (i - warmup_ticks) / hz
            if i:
                hcmd = yaw + float(SM.heading_offset(m, clock))
                vcmd = float(SM.speed_command(m, clock))
                vessel.step(step, hcmd, vcmd)
                east, north, heading, *_ = vessel.state
                ve, vn, _ = Vessel.velocity(vessel.state)
                fluid.advance(clock - step)
                amplitude = min(1., max(0., (clock + warmup) / 5))
                acc, _ = hull.acceleration(q, velocity, east - ve * step, north - vn * step, heading, fluid, amplitude)
                midpoint = q + .5 * step * velocity
                midvelocity = velocity + .5 * step * acc
                fluid.advance(clock - .5 * step)
                amid, _ = hull.acceleration(midpoint, midvelocity, east - ve * step * .5, north - vn * step * .5, heading, fluid, amplitude)
                q = q + step * midvelocity
                velocity = velocity + step * amid
            east, north, heading, *_ = vessel.state
            if not np.isfinite(q).all() or abs(q[0]) > reserve or abs(q[1:]).max() > math.radians(35):
                raise ValueError('Ship exceeds incident-pressure scenario envelope; reduce sea state or select a larger hull')
            if i < warmup_ticks:
                continue
            j = i - warmup_ticks
            vertices, rotation, cg = hull.geometry(q, east, north, heading)
            root = cg - rotation.apply(hull.cg)
            root[2] += levels[j] - scene['origin']['altitude_m']
            states.append([*root, *rotation.as_quat()])
            responses.append(q.copy())
            cmds.append([clock, yaw + float(SM.heading_offset(m, clock)), float(SM.speed_command(m, clock)), heading, vessel.state[3]])
            fluid.advance(clock)
            acc, load = hull.acceleration(q, velocity, east, north, heading, fluid)
            history.append([clock, *q, *velocity, *acc, *load])
            if proxy:
                visual_world = rotation.apply(visual_corners) + cg - rotation.apply(hull.cg)
                consumed = max(consumed, float(-navigation_draft - visual_world[:, 2].min()))
            else:
                consumed = max(consumed, float(-hull.draft - vertices[:, 2].min()))
            if j % 1200 == 0:
                print('SPECTRAL_SHIP_PROGRESS', model_id, round(clock, 2), flush=True)
        fluid_metadata = fluid.parameters
    states = np.asarray(states)
    history = np.asarray(history)
    cmds = np.asarray(cmds)
    if consumed > reserve or not water.safe(states[:, :2], radius).all():
        raise ValueError('Spectral ship leaves its checked keel/shore reserve')
    herr = np.degrees(np.abs(np.angle(np.exp(1j * (cmds[:, 3] - cmds[:, 1])))))
    meta = dict(length_m=visual['length_m'], beam_m=visual['beam_m'], draft_m=hull.draft, speed_command_mps=speed,
                clearance_disc_radius_m=radius, model='Clarke83 planar (commanded manoeuvre) + incident-pressure wetted-hull heave/roll/pitch',
                visual='selected_prepared_asset', seakeeping_mode='spectral_pressure', motion_model='clarke83_spectral_pressure',
                manoeuvre=m, manoeuvre_tracking=dict(heading_error_deg_max=float(herr.max()), heading_error_deg_mean=float(herr.mean()),
                                                     surge_mps=[float(cmds[:, 4].min()), float(cmds[:, 4].max())]),
                maximum_underkeel_reserve_consumed_m=consumed, vertical_motion_reserve_m=reserve,
                maximum_absolute_response=np.abs(responses).max(axis=0).tolist(),
                _spectral_history=history,
                _spectral_proof=dict(model='incident_pressure_hull_v1', ocean_forcing=forcing, **hull.metadata(), fluid_sampler=fluid_metadata,
                                     warmup_s=warmup, integration_hz=hz,
                                     integrator='explicit midpoint with separate half-step incident pressure (v2: half steps at the actual vessel velocity)',
                                     source_sha256={p: SS.digest(SS.ROOT / p) for p in SS.SOURCES},
                                     v2_source_sha256={p: _digest(p) for p in V2_SOURCES}, manoeuvre=m,
                                     audit=dict(passed=True, finite_samples=len(history), maximum_absolute_response=np.abs(responses).max(axis=0).tolist(),
                                                maximum_abs_velocity=np.abs(history[:, 4:7]).max(axis=0).tolist(), elapsed_s=time.monotonic() - started),
                                     limitations=['Scenario loading, added mass and damping are explicit priors, not measured ship identification.',
                                                  'Incident deep-water pressure only: no diffraction, radiation memory, slamming, flooding or breaking forces.',
                                                  'Manoeuvres are generic Clarke83 autopilot / thrust responses to commanded heading and speed profiles.',
                                                  'Finite hull quadrature and spatial/depth/time interpolation approximate the represented GPU field.']))
    if proxy:
        meta.update(geometry_match='parametric_scenario_proxy', hydrodynamic_dimensions_m=[hull.length, hull.beam, hull.draft],
                    navigation_draft_m=navigation_draft, clearance_geometry_match='conservative_visual_mesh_boxes',
                    transit_froude_number=speed / math.sqrt(SS.G * hull.length))
    return states, meta


def ship_job(job):
    """Spawn entry point (replaces prepare_fleet.spectral_ship_job): v2-aware worker."""
    index, scene, levels, times, visual, model_id, forcing, context, placement_radius = job
    water = PF.NavigableWater(scene, float(levels.min()), placement_radius)
    water.fit_recorded_only = True
    try:
        poses, metadata = vessel_states_v2(scene, water, levels, times, visual, model_id, None, None, PF.HZ, forcing, planned_context=context)
    except Exception as error:
        raise ValueError(f'Spectral ship {model_id} failed: {error}') from error
    return index, poses, metadata


def install():
    PF.NavigableWater.route = route_v2
    SS.plan_vessel_context = plan_vessel_context_v2
    SS.vessel_states = vessel_states_v2
    PF.spectral_ship_job = ship_job
    sel = PF.ship_fleet_selection

    def selection_v2(catalog, ship_fleet):
        items = sel(catalog, ship_fleet)
        if MANOEUVRES:
            if len(MANOEUVRES) != len(items):
                raise ValueError('--ship-manoeuvres needs one entry per --ship-fleet model')
            for it in items:
                it['visual'] = copy.deepcopy(it['visual'])
                it['visual']['manoeuvre'] = dict(MANOEUVRES[it['request_index']])
        return items
    if not getattr(PF.ship_fleet_selection, '_v2', False):
        selection_v2._v2 = True
        PF.ship_fleet_selection = selection_v2


install()


def main():
    argv = sys.argv[1:]
    if '--ship-manoeuvres' in argv:
        k = argv.index('--ship-manoeuvres')
        MANOEUVRES[:] = json.loads(Path(argv[k + 1]).read_text())
        del argv[k:k + 2]
    if '--route-seed' in argv:
        k = argv.index('--route-seed')
        ROUTE_RNG[0] = np.random.default_rng(int(argv[k + 1]))
        del argv[k:k + 2]
    sys.argv = [sys.argv[0]] + argv
    PF.main()
    # provenance of the v2 extension next to the v1 generator sources (not part of Unreal's checked set)
    out = Path(argv[argv.index('--output') + 1]) if '--output' in argv else None
    if out and (out / 'manifest.json').is_file():
        man = json.loads((out / 'manifest.json').read_text())
        man['v2_generator_sources'] = {p: _digest(p) for p in V2_SOURCES}
        man['v2_manoeuvres'] = MANOEUVRES
        (out / 'manifest.json').write_text(json.dumps(man, indent=1))


if __name__ == '__main__':
    main()
