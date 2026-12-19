"""Stage explicit original pressure proxies for a completed converted ship batch.

MIT. Never edits the live fleet catalog, imported assets or force helpers.
The output is a reviewable admission patch, not asset/runtime admission.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

import numpy as np

from marine_hull_profiles import ROOT, digest, write_proxy

GENERATED_LICENSE = '''MIT License

Copyright (c) 2026 TruthTracks contributors

Scope: the original generated parametric geometry in hulls/*.json and original
TruthTracks metadata prose only. Downloaded artwork/FBXs, retained third-party
credits/notices, external source material and Unreal Engine retain their own
terms. A source-FBX binding does not relicense or claim an extracted hull.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''


def project_file(value):
    path = (ROOT/value).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
        raise ValueError('Missing or outside-project input: '+str(value))
    return path


def number(value, name, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'Invalid {name}')
    return float(value)


def plan(report_path, profiles_path):
    """Resolve every final manifest before writing any proxy output."""
    report_path = project_file(report_path); profiles_path = project_file(profiles_path)
    report = json.loads(report_path.read_bytes()); profiles = json.loads(profiles_path.read_bytes())
    if report.get('complete') is not True or report.get('errors'):
        raise ValueError('Conversion batch is incomplete or has errors; wait for the final corrected batch')
    results = report.get('results')
    if not isinstance(results, list) or not 1 <= len(results) <= 32:
        raise ValueError('Expected1-32 final ship conversion records')
    candidates = {r['asset_id']: r for r in profiles['models']}
    output = []; seen = set()
    for result in results:
        model_id = result.get('id')
        if not isinstance(model_id, str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}', model_id) or model_id in seen or result.get('passed') is not True:
            raise ValueError('Invalid, repeated or unsuccessful converted model')
        seen.add(model_id)
        manifest_path = project_file(result['manifest']['file'])
        if digest(manifest_path) != result['manifest']['sha256']:
            raise ValueError('Conversion report no longer binds final manifest: '+model_id)
        manifest = json.loads(manifest_path.read_bytes())
        if (manifest.get('id') != model_id or manifest.get('asset_class') != 'ship' or manifest.get('passed') is not True or
            manifest.get('runtime_admission_allowed') is not True or set(manifest.get('parts', {})) != {'Body'}):
            raise ValueError('Converted model is not a permitted reviewed static ship: '+model_id)
        rights = manifest.get('rights', {}); decision = manifest.get('pack_decision', {})
        if (rights.get('license_id') not in ('CC0-1.0', 'CC-BY-3.0', 'CC-BY-4.0') or
            rights.get('conflicting_terms') is not False or rights.get('third_party_rights_pending') is not False or
            decision.get('allowed') is not True or decision.get('commercial_use') is not True):
            raise ValueError('Ship grant/rights review is not complete: '+model_id)
        if rights['license_id'].startswith('CC-BY') and (not rights.get('author') or not rights.get('source_url')):
            raise ValueError('Ship attribution is incomplete: '+model_id)
        body = manifest['parts']['Body']; fbx = project_file(body['file'])
        if fbx.suffix.lower() != '.fbx' or digest(fbx) != body['sha256']:
            raise ValueError('Final prepared FBX checksum differs: '+model_id)
        reference = manifest.get('ship_reference', {}); candidate = candidates.get(reference.get('candidate_profile_asset_id'))
        if not candidate or candidate.get('proposed_runtime_model_id') != model_id:
            raise ValueError('Converted ship does not match the reviewed candidate identity: '+model_id)
        if reference.get('waterline_flu_m') != 0 or not reference.get('source_hull_reference'):
            raise ValueError('Explicit source hull selection/waterline origin missing: '+model_id)
        draft = number(reference.get('draft_m'), 'draft', .05, 20)
        if not math.isclose(draft, candidate['scenario_hull']['draft_m'], abs_tol=1e-9, rel_tol=0):
            raise ValueError('Converted waterline draft differs from current candidate; correct conversion first: '+model_id)
        hull_loa = number(reference.get('hull_length_m'), 'selected source hull length', 2, 450)
        if not math.isclose(hull_loa, candidate['visual_scale']['length_overall_m'], abs_tol=1e-6, rel_tol=0):
            raise ValueError('Converted selected-hull length differs from candidate scale: '+model_id)
        # Published verified beam can be narrower than an aircraft-carrier deck.
        # Generic artwork uses its selected hull beam; neither is an extracted
        # underwater hull or a manufacturer-identified pressure geometry.
        published_beam = 'beam' in candidate['verified_fields']
        beam_mode = candidate['scenario_hull'].get('beam_mode', 'published_hull_beam' if published_beam else 'selected_visual_hull_beam')
        if beam_mode not in ('published_hull_beam', 'selected_visual_hull_beam', 'explicit_underwater_prior') or (beam_mode == 'published_hull_beam' and not published_beam):
            raise ValueError('Unsupported/unverified explicit pressure-hull beam choice: '+model_id)
        use_profile_beam = beam_mode != 'selected_visual_hull_beam'
        beam = number(candidate['scenario_hull']['beam_m'] if use_profile_beam else reference.get('hull_beam_measured_m'), 'proxy hull beam', .3, 90)
        if beam_mode == 'explicit_underwater_prior' and not candidate['scenario_hull'].get('beam_basis'):
            raise ValueError('Explicit underwater beam prior requires a recorded basis: '+model_id)
        length = number(candidate['scenario_hull']['length_m'], 'proxy waterline length', 2, 450)
        cb = number(candidate['scenario_hull']['block_coefficient'], 'block coefficient prior', .25, .85)
        cg_fraction = number(candidate.get('loading_priors',{}).get('cg_z_over_draft',.1), 'CG z/draft scenario prior', -.9, .5)
        transit_speed = number(candidate['initial_speed_command_mps'], 'proposed transit speed', .1, 3.)
        speed_bounds = [.1, min(3., .25*math.sqrt(9.80665*length))]
        if transit_speed > speed_bounds[1]:
            raise ValueError('Proposed low-speed displacement transit exceeds explicit Froude prior: '+model_id)
        geometry = manifest['geometry']; bounds = np.asarray(geometry['reference_bounds_flu_m'], float)
        full = np.asarray(geometry['dimensions_flu_m'], float)
        if (bounds.shape != (2,3) or full.shape != (3,) or not np.isfinite(bounds).all() or not np.isfinite(full).all() or
            (full <= 0).any() or full[0] > 450 or full[1] > 128 or full[2] > 120):
            raise ValueError('Converted full envelope/reference bounds invalid: '+model_id)
        if reference.get('waterline_mode') == 'explicit_source_plane':
            visual_keel = number(reference.get('reference_visual_keel_depth_m'), 'explicit visual keel depth', .01, 20)
            if (reference.get('truncated_visual_hull') is not True or reference.get('source_waterline_up_units') != 0 or
                not reference.get('origin_basis') or not 0 < visual_keel < draft or
                not math.isclose(bounds[0,2], -visual_keel, abs_tol=2e-5)):
                raise ValueError('Explicit truncated visual hull/waterline proof invalid: '+model_id)
        elif (reference.get('waterline_mode', 'keel_plus_scenario_draft') != 'keel_plus_scenario_draft' or
              reference.get('truncated_visual_hull', False) is not False or
              not math.isclose(bounds[0,2], -draft, abs_tol=2e-5)):
            raise ValueError('Converted keel-plus-draft waterline bounds invalid: '+model_id)
        freeboard = max(.3, min(25., float(bounds[1,2])))
        nx, nz = (32, 8) if length < 50 else (64, 16)
        output.append(dict(model_id=model_id, display_name=rights.get('title',model_id)+' (surface proxy)', manifest_file=manifest_path.relative_to(ROOT).as_posix(), manifest_sha256=digest(manifest_path),
            prepared_fbx=fbx.relative_to(ROOT).as_posix(), prepared_fbx_sha256=body['sha256'],
            candidate_asset_id=candidate['asset_id'], vessel_class=candidate['vessel_class'],
            motion_scope='surface_displacement', motion_limitations=[
                candidate['motion_gate'],
                'Explicit original pressure-hull approximation, not actual submerged artwork or calibrated named-vessel loading.',
                'No high-speed planing, submarine diving/ballast, sail propulsion or crew rowing calibration.',
                'Requested sea state must pass actual solver/clearance envelopes; no response clamp or size-based automatic exclusion.'],
            transit_speed_mps=transit_speed,transit_speed_bounds_mps=speed_bounds,maximum_froude_prior=.25,
            speed_command_scope='Explicit low-speed scenario command applied by the spectral proxy controller after this catalog entry is merged',
            dimensions=dict(length_m=length, beam_m=beam, draft_m=draft, block_coefficient=cb, freeboard_m=freeboard,
                            longitudinal_panels=nx, vertical_panels=nz,cg_z_over_draft=cg_fraction),
            dimension_basis=dict(length=candidate['scenario_hull']['length_basis'],beam_mode=beam_mode,
                beam=candidate['scenario_hull']['beam_basis'] if use_profile_beam else 'Actual selected source hull aspect ratio after uniform scale; waterline beam remains a proxy prior',
                draft=candidate['scenario_hull']['draft_basis'],freeboard='Selected hull reference upper bound, bounded0.3..25m as explicit solid reserve-buoyancy prior',
                center_of_mass=candidate.get('loading_priors',{}).get('center_of_mass','Default horizontal buoyancy centre,z0.1draft scenario loading prior')),
            visual_envelope_m=full.tolist(), ship_reference=reference, credits=manifest['credits'],
            physical_vs_visual_scope='Proxy dimensions drive approximate pressure response; unchanged full visual horizontal envelope and below-water appendage bounds drive conservative route/obstacle and underkeel clearance. Explicit truncated source art can end above the separate physical proxy keel.'))
    return output


def stage(report_path, profiles_path, output, *, accept_scenario_proxies=False, clip=None):
    if not accept_scenario_proxies:
        raise ValueError('Explicit acceptance of original uncalibrated scenario proxies is required')
    output = (ROOT/output).resolve()
    if not output.is_relative_to(ROOT.resolve()) or output.exists():
        raise ValueError('Use a new output directory inside the project; no previous staging is overwritten')
    rows = plan(report_path, profiles_path)
    output.mkdir(parents=True, exist_ok=False); records = []; patch = {}; entries = []
    (output/'profiles').mkdir()
    for row in rows:
        model_id = row['model_id']; path = output/'hulls'/(model_id+'.json')
        write_proxy(model_id, row['prepared_fbx'], path, row['dimensions'], accept_scenario_proxy=True)
        if path.stat().st_size > 1024*1024:
            raise ValueError('Proxy exceeds native1MiB bound: '+model_id)
        hull = json.loads(path.read_bytes())
        binding = dict(geometry_match='parametric_scenario_proxy',file=path.relative_to(ROOT).as_posix(),
                       sha256=digest(path),allow_scenario_proxy=True,operating_mode='surface_displacement',
                       transit_speed_mps=row['transit_speed_mps'],transit_speed_bounds_mps=row['transit_speed_bounds_mps'],
                       maximum_froude_prior=row['maximum_froude_prior'])
        patch[model_id] = dict(expected_body=dict(file=row['prepared_fbx'],sha256=row['prepared_fbx_sha256']),
            expected_visual_envelope_m=row['visual_envelope_m'],expected_waterline_draft_m=row['dimensions']['draft_m'],
            hydrodynamic_hull=binding)
        record=dict(row,hydrodynamic_hull=binding,proxy_bytes=path.stat().st_size,
            vertices=len(hull['vertices_m']),triangles=len(hull['triangles']),loading_priors=hull['scenario_loading'],
            geometry_displacement_relative_error=hull['proxy_definition']['tessellation_displacement_relative_error'])
        profile_path=output/'profiles'/(model_id+'.json')
        profile=dict(schema_version=1,id=model_id,passed=True,runtime_admitted=False,
            validation_scope='Generated geometry/staging consistency only; actual prepared-clip pressure convergence/native rendering pending',**record)
        profile_path.write_text(json.dumps(profile,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        entries.append(dict(id=model_id,display_name=row['display_name'],manifest=row['manifest_file'],
            hydrodynamic_hull=binding,marine_profile_file=profile_path.relative_to(ROOT).as_posix(),candidate_id=row['candidate_asset_id']))
        records.append(dict(record,marine_profile_file=profile_path.relative_to(ROOT).as_posix(),marine_profile_sha256=digest(profile_path)))
    # The existing validator already performs exactly three actual clip states
    # per ship, with independent coarse/fine subdivision and degree5 quadrature.
    convergence = dict(tool='tools/validate_spectral_pressure.py', pressure_probes=True,
        invocation=['.venv/Scripts/python.exe','tools/validate_spectral_pressure.py',str(clip or '<actual-prepared-mixed-fleet-clip>'),'--pressure-probes','--report',str(output/'pressure_verification.json')],
        sample_indices='first, middle, final actual120Hz force/pose records per ship; all proxies in one invocation',
        panel_spacings='recorded preparation spacing and half spacing',
        maximum_saved_load_discrepancy=.05,maximum_refinement_discrepancy=.025,
        normalization='Per DOF max(abs(recorded load),1%displacement-weight*[1,beam,length])',
        status='not_run; actual prepared clip required',
        scope='Independent pressure quadrature on the preserved actual field realization, not a separate ocean solution or measured ship calibration')
    if clip is not None:
        from validate_spectral_pressure import validate
        verification = validate(project_file(Path(clip)/'manifest.json').parent, pressure_probes=True)
        (output/'pressure_verification.json').write_text(json.dumps(verification,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        convergence['status']='passed' if verification['passed'] else 'failed'
    result = dict(schema_version=1,created_utc=datetime.now(timezone.utc).isoformat(),passed=True,runtime_admitted=False,
        scope='Original opt-in scenario pressure proxies staged for explicit later catalog merge; source art/license grants unchanged',
        conversion_report=dict(file=str(report_path),sha256=digest(project_file(report_path))),
        candidate_profiles=dict(file=str(profiles_path),sha256=digest(project_file(profiles_path))),
        helper_sha256=digest(ROOT/'tools/marine_hull_profiles.py'),generator_sha256=digest(Path(__file__)),
        models=records,force_verification=convergence)
    (output/'LICENSE').write_text(GENERATED_LICENSE,encoding='utf-8')
    (output/'motion_profiles.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    admission = dict(schema_version=1,apply_scope='Only hydrodynamic_hull for listed models after exact finalBody/visualwaterline checks; no direct live catalog write',
                     runtime_admitted=False,models=patch)
    (output/'admission_patch.json').write_text(json.dumps(admission,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (output/'shared_marine_entries.json').write_text(json.dumps(dict(schema_version=1,entries=entries),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conversion-report',type=Path,required=True)
    parser.add_argument('--candidate-profiles',type=Path,default=Path('data/dynamics/candidate_marine_profiles/downloads_20261017.json'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--accept-scenario-proxies',action='store_true')
    parser.add_argument('--clip',type=Path,help='Optional actual prepared clip; validate all ships with three pressure probes in one batch')
    args = parser.parse_args()
    result = stage(args.conversion_report,args.candidate_profiles,args.output,
                   accept_scenario_proxies=args.accept_scenario_proxies,clip=args.clip)
    print(json.dumps(dict(passed=result['passed'],models=len(result['models']),runtime_admitted=False,
                         pressure_verification=result['force_verification']['status']),indent=2))


if __name__=='__main__':
    main()
