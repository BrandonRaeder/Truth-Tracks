"""Original opt-in marine scenario hulls, MIT; never an artist-hull extraction.

This module does not change the exact-FBX Workboat/CargoShip loader or register
assets. A proxy can be written only with explicit acceptance, numeric scenario
dimensions and a hash-checked prepared visual FBX. The visual binding proves
which artwork accompanies the proxy, not that its submerged shape was measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'truthtracks_parametric_displacement_proxy_v1'
LOADING = dict(cg_z_over_draft=.1, gyration_roll_over_beam=.35,
               gyration_pitch_over_length=.25, added_mass_fraction=[.6, .25, .75],
               modal_damping_ratio=.25)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finite(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be finite in [{low}, {high}]')
    return float(value)


def make_proxy(length_m, beam_m, draft_m, *, block_coefficient=.6,
               freeboard_m=None, longitudinal_panels=64, vertical_panels=16,
               cg_z_over_draft=.1):
    """Make a symmetric, closed original hull in +X forward/+Y port/+Z up.

    The still-water plane is z=0. Below it, half-breadth is
    B/2 * (1-|2x/L|**p) * (1-|-z/T|**p), with
    p=sqrt(Cb)/(1-sqrt(Cb)). Its continuous displaced volume is L*B*T*Cb.
    An untapered vertical extension closes above water; this is a scenario
    reserve-buoyancy shape, never a claim about the downloaded ship's bow/deck.
    All forces must use the emitted triangulation, not the continuous formula.
    """
    length = _finite(length_m, 'length_m', 1, 450)
    beam = _finite(beam_m, 'beam_m', .3, 90)
    draft = _finite(draft_m, 'draft_m', .05, 25)
    cb = _finite(block_coefficient, 'block_coefficient', .25, .85)
    cg_fraction = _finite(cg_z_over_draft, 'cg_z_over_draft', -.9, .5)
    if not 2 < length/beam < 12:
        raise ValueError('Proxy must also fit the current displacement manoeuvring L/B envelope (2,12)')
    freeboard = _finite(max(.3, .6*draft) if freeboard_m is None else freeboard_m,
                        'freeboard_m', .05, 25)
    for value, name, low, high in [(longitudinal_panels, 'longitudinal_panels', 8, 256),
                                    (vertical_panels, 'vertical_panels', 4, 64)]:
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{name} must be an integer in [{low}, {high}]')
    if longitudinal_panels % 2:
        raise ValueError('longitudinal_panels must be even for fore/aft triangulation symmetry')
    exponent = math.sqrt(cb)/(1-math.sqrt(cb))
    xs = np.linspace(-length/2, length/2, longitudinal_panels+1)
    zs = np.r_[np.linspace(-draft, 0, vertical_panels+1), freeboard]
    vertices = []; lookup = {}; sides = []

    def index(point):
        key = tuple(round(float(c), 12) for c in point)
        if key not in lookup:
            lookup[key] = len(vertices); vertices.append(list(key))
        return lookup[key]

    for side in (-1, 1):
        grid = []
        for x in xs:
            fore = max(0., 1-abs(2*x/length)**exponent)
            grid.append([index((x, side*beam*.5*fore*(1-abs(z/draft)**exponent if z < 0 else 1), z)) for z in zs])
        sides.append(grid)
    faces = []

    def triangle(a, b, c):
        if len({a, b, c}) < 3:
            return
        # At each keel/end intersection one grid half-cell is an interior,
        # zero-width centreplane plate duplicated by both sides. Omit it.
        if all(vertices[i][1] == 0 for i in (a, b, c)):
            return
        if np.linalg.norm(np.cross(np.subtract(vertices[b], vertices[a]), np.subtract(vertices[c], vertices[a]))) <= 1e-12:
            raise ValueError('Unexpected degenerate proxy face')
        faces.append([a, b, c])

    for side, grid in zip((-1, 1), sides, strict=True):
        for ix in range(longitudinal_panels):
            for iz in range(len(zs)-1):
                a, b, c, d = grid[ix][iz], grid[ix+1][iz], grid[ix+1][iz+1], grid[ix][iz+1]
                pair = [(a, b, c), (a, c, d)] if ix < longitudinal_panels//2 else [(a, b, d), (b, c, d)]
                for face in pair:
                    triangle(*(face if side < 0 else face[::-1]))
    negative, positive = sides
    for ix in range(longitudinal_panels):
        a, b, c, d = negative[ix][-1], negative[ix+1][-1], positive[ix+1][-1], positive[ix][-1]
        triangle(a, b, c); triangle(a, c, d)
    vertices = np.asarray(vertices, float); faces = np.asarray(faces, int)
    edges = Counter(tuple(sorted((int(a), int(b)))) for f in faces for a, b in zip(f, np.roll(f, -1)))
    if set(edges.values()) != {2}:
        raise ValueError('Proxy is not a closed two-manifold')
    # Horizontal waterline closure contributes zero about the z=0 origin.
    wet = faces[(vertices[faces, 2] <= 0).all(axis=1)]
    volume = float(np.einsum('ij,ij->i', vertices[wet[:, 0]],
                            np.cross(vertices[wet[:, 1]], vertices[wet[:, 2]])).sum()/6)
    if volume <= 0:
        raise ValueError('Proxy is not outward oriented')
    theoretical = length*beam*draft*cb
    relative_error = abs(volume/theoretical-1)
    if relative_error > .025:
        raise ValueError('Proxy tessellation misses its continuous displacement by more than2.5%; refine it')
    return dict(schema_version=1, geometry_model=MODEL, geometry_match='parametric_scenario_proxy',
                reference='still water plane; +X forward, +Y port, +Z up',
                length_m=length, beam_m=beam, draft_m=draft, freeboard_m=freeboard,
                vertices_m=vertices.tolist(), triangles=faces.tolist(),
                scenario_loading=dict(LOADING,cg_z_over_draft=cg_fraction),
                proxy_definition=dict(block_coefficient_continuous=cb, shape_exponent=exponent,
                    longitudinal_panels=longitudinal_panels, vertical_panels=vertical_panels,
                    continuous_displacement_m3=theoretical, triangulated_displacement_m3=volume,
                    triangulated_block_coefficient=volume/(length*beam*draft),
                    tessellation_displacement_relative_error=relative_error,
                    mass_basis='1025kg/m3 times actual triangulated displaced volume; not published ship mass',
                    center_of_mass_basis=f'horizontal centre of buoyancy, z={cg_fraction:g}draft; uncalibrated loading prior'),
                limitations=['Original parametric proxy, not extracted or matched underwater artwork geometry.',
                    'Displacement low-speed motion only; no planing, submarine diving/ballast, slamming, flooding or capsize claim.',
                    'CG, inertia, added mass and damping are scenario priors, not named-vessel identification.'])


def write_proxy(model_id, prepared_fbx, output, dimensions, *, accept_scenario_proxy=False):
    """Persist a candidate only after conversion, without overwriting any hull."""
    if not accept_scenario_proxy:
        raise ValueError('Explicit opt-in acceptance of an uncalibrated scenario proxy is required')
    if not isinstance(model_id, str) or not model_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_' for c in model_id):
        raise ValueError('Invalid model identifier')
    source = Path(prepared_fbx).resolve(); source.relative_to(ROOT)
    if source.suffix.lower() != '.fbx' or not source.is_file():
        raise ValueError('A prepared visual FBX inside the project is required')
    output = Path(output).resolve(); output.relative_to(ROOT)
    if output.exists():
        raise FileExistsError('Candidate hull output already exists; no existing hull is overwritten')
    data = make_proxy(**dimensions)
    data.update(model_id=model_id, source_fbx=source.relative_to(ROOT).as_posix(),
                source_fbx_sha256=digest(source),
                source_binding_scope='Prepared visual only; the original parametric physics hull is a separate approximation')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False); stream.write('\n')
    return output


def load_proxy(path, *, allow_scenario_proxy=False):
    """Opt-in loader for a future per-model registry; no fleet registration here."""
    if not allow_scenario_proxy:
        raise ValueError('Scenario proxy loading is opt-in')
    path = Path(path).resolve(); path.relative_to(ROOT)
    data = json.loads(path.read_bytes())
    if data.get('geometry_model') != MODEL or data.get('geometry_match') != 'parametric_scenario_proxy':
        raise ValueError('Unsupported scenario proxy provenance')
    source = (ROOT/data['source_fbx']).resolve(); source.relative_to(ROOT)
    if source.suffix.lower() != '.fbx' or digest(source) != data['source_fbx_sha256']:
        raise ValueError('Prepared visual FBX binding is stale')
    expected = make_proxy(data['length_m'], data['beam_m'], data['draft_m'],
        block_coefficient=data['proxy_definition']['block_coefficient_continuous'],
        freeboard_m=data['freeboard_m'],
        longitudinal_panels=data['proxy_definition']['longitudinal_panels'],
        vertical_panels=data['proxy_definition']['vertical_panels'],
        cg_z_over_draft=data['scenario_loading']['cg_z_over_draft'])
    for key in ('vertices_m', 'triangles', 'scenario_loading', 'proxy_definition'):
        if data[key] != expected[key]:
            raise ValueError(f'Scenario proxy {key} no longer matches its recorded generator')
    data.update(hull_file=path.relative_to(ROOT).as_posix(), hull_sha256=digest(path))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-id', required=True); parser.add_argument('--prepared-fbx', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    for name in ('length-m', 'beam-m', 'draft-m'):
        parser.add_argument('--'+name, required=True, type=float)
    parser.add_argument('--block-coefficient', type=float, default=.6)
    parser.add_argument('--freeboard-m', type=float)
    parser.add_argument('--cg-z-over-draft', type=float, default=.1)
    parser.add_argument('--accept-scenario-proxy', action='store_true')
    args = parser.parse_args()
    print(write_proxy(args.model_id, args.prepared_fbx, args.output,
        dict(length_m=args.length_m, beam_m=args.beam_m, draft_m=args.draft_m,
             block_coefficient=args.block_coefficient, freeboard_m=args.freeboard_m,
             cg_z_over_draft=args.cg_z_over_draft),
        accept_scenario_proxy=args.accept_scenario_proxy))


if __name__ == '__main__':
    main()
