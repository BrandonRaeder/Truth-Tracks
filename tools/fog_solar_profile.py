"""Original MIT opt-in fog-solar cache/startup provenance, not GPU proof.

Native startup performs the complete installed/mirrored shader-tree validation.
This helper bounds the CLI cache, fingerprints its manifest and critical sources,
and requires the actual startup marker to match that exact requested profile.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
VERSION = 'truthtracks_fog_solar_profile_descriptor_v1'
MANIFEST_VERSION = 'truthtracks_local_fog_solar_shader_mirror_v1'
PATCHES = {
    'BasePassPixelShader.usf': '283745007d8dae1faee1f1e9440858cd0c0ff9cce00e6c5c6b6e3e6321a51f49',
    'ForwardLightingCommon.ush': 'af448274e3ae92219eb41271ac88a3efa77c520f225268581e7dfbc5d714c84a',
    'VolumetricFog.usf': 'd91eaf99ebddaa3f8da06fc1a7b5868a2c4cf89e800d0357ff4b024d8a32fd13',
    'TruthFogSolar.ush': '3415163dfa508018f30544acbdbbc23de383d029205ad51ba2b15e362edb42f1',
}
MARKER = re.compile(
    r'^.*?LogTemp: Display: TruthFogSolar profile=(\d+) manifest_sha256=([0-9a-f]{64}) '
    r'cache=(.+?) matched_extinction_scale=([0-9.eE+\-]+); radiometric acceptance pending\s*$', re.MULTILINE)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path, maximum):
    require(path.is_file() and 0 < path.stat().st_size <= maximum, 'Missing/oversized fog-solar profile file: ' + str(path))
    data = path.read_bytes()
    require(0 < len(data) <= maximum, 'Fog-solar file changed during read')
    return data


def _object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate fog-solar manifest key')
        result[key] = value
    return result


def prepare_profile(cache, project_root=ROOT):
    """Return the explicit requested profile; None preserves default rendering."""
    if cache is None:
        return None
    require(isinstance(cache, (str, Path)) and str(cache).strip() and not any(c in str(cache) for c in '\r\n"'), 'Invalid fog-solar cache argument')
    root = Path(project_root).resolve()
    saved = (root / 'Saved').resolve()
    candidate = Path(cache)
    candidate = (candidate if candidate.is_absolute() else root / candidate).resolve()
    require(candidate != saved and candidate.is_relative_to(saved), 'Fog-solar cache escapes this project Saved directory')
    require(candidate.is_dir(), 'Fog-solar cache directory missing')
    manifest_file = candidate / 'manifest.json'
    data = _read(manifest_file, 4 * MIB)
    manifest = json.loads(data, object_pairs_hook=_object, parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite manifest number')))
    require(manifest.get('version') == MANIFEST_VERSION and manifest.get('generation_passed') is True, 'Unknown/incomplete fog-solar cache manifest')
    require(manifest.get('mapped') is False and manifest.get('activated') is False, 'Cache manifest must be the immutable unactivated generation record')
    build = manifest.get('engine_build', {})
    require(all(type(build.get(key)) is int and build[key] == value for key, value in
                dict(MajorVersion=5, MinorVersion=8, PatchVersion=3, Changelist=58210709).items()), 'Unreviewed fog-solar engine profile')
    require(manifest.get('proposed_virtual_mapping') == '/Engine/Private', 'Unexpected fog-solar virtual mapping')
    mirror = (candidate / 'Private').resolve()
    require(mirror.is_relative_to(candidate) and Path(manifest.get('generated_private_directory', '')).resolve() == mirror, 'Fog-solar mirror path mismatch/escape')
    records = manifest.get('generated_files')
    require(isinstance(records, dict) and 3 <= len(records) <= 8192, 'Unbounded/missing fog-solar shader records')
    for name, sha in PATCHES.items():
        record = records.get(name, {})
        require(record.get('sha256') == sha and type(record.get('bytes')) is int and 0 < record['bytes'] <= 4 * MIB, 'Unreviewed critical fog-solar shader record')
        target = (mirror / name).resolve()
        require(target.is_relative_to(mirror), 'Critical shader escapes cache')
        payload = _read(target, 4 * MIB)
        require(len(payload) == record['bytes'] and hashlib.sha256(payload).hexdigest() == sha, 'Fog-solar critical shader hash mismatch')
    helper = root / 'Plugins/TruthFogSolar/Shaders/TruthFogSolar.ush'
    helper_sha = hashlib.sha256(_read(helper, MIB)).hexdigest()
    require(helper_sha == PATCHES['TruthFogSolar.ush'] == manifest.get('original_helper_sha256'), 'Fog-solar plugin helper hash mismatch')
    return dict(version=VERSION, enabled=True, requested_profile=1, cache_directory=candidate.as_posix(),
                manifest_file=manifest_file.as_posix(), manifest_sha256=hashlib.sha256(data).hexdigest(),
                helper_sha256=helper_sha, generated_critical_shader_sha256=PATCHES.copy(),
                engine_build={key: build[key] for key in ('MajorVersion', 'MinorVersion', 'PatchVersion', 'Changelist')},
                native_startup_verified=False, radiometry_verified=False,
                scope='Explicit opt-in cache fingerprint. Native startup must independently verify all installed/mirrored files before mapping; no shader compilation or rendering claim.')


def native_arguments(profile):
    """Arguments for subprocess list use; no shell escaping or default activation."""
    if profile is None:
        return []
    require(profile.get('version') == VERSION and profile.get('enabled') is True and profile.get('requested_profile') == 1, 'Invalid requested fog-solar descriptor')
    return ['-TTFogSolarShaderCache=' + profile['cache_directory']]


def verify_native_profile(log_text, profile, project_root=ROOT):
    """Require exact native activation and current manifest identity, or fail."""
    require(isinstance(log_text, str) and len(log_text.encode('utf-8')) <= 64 * MIB, 'Missing/oversized native fog-solar log')
    require('TruthFogSolar profile rejected:' not in log_text, 'Native rejected the fog-solar cache')
    matches = list(MARKER.finditer(log_text))
    if profile is None:
        require(not matches and not re.search(r'LogTemp: Display: TruthFogSolar profile=1\b', log_text), 'Unexpected native fog-solar activation without requested cache')
        return dict(version=VERSION, enabled=False, requested_profile=0, actual_profile=0,
                    native_startup_verified=False, radiometry_verified=False,
                    scope='No opt-in requested and no native activation marker; default renderer retained.')
    require(profile.get('version') == VERSION and profile.get('enabled') is True, 'Invalid requested fog-solar profile')
    current = prepare_profile(profile['cache_directory'], project_root)
    require(current['manifest_sha256'] == profile.get('manifest_sha256'), 'Fog-solar manifest changed after launch request')
    require(len(matches) == 1, 'Missing or duplicate native fog-solar activation marker')
    match = matches[0]
    require(int(match.group(1)) == 1 and match.group(2) == current['manifest_sha256'], 'Native fog-solar profile/manifest SHA mismatch')
    actual_cache = prepare_profile(match.group(3), project_root)
    require(actual_cache['cache_directory'] == current['cache_directory'] and actual_cache['manifest_sha256'] == current['manifest_sha256'], 'Native activated a different fog-solar cache')
    scale = float(match.group(4))
    require(math.isfinite(scale) and scale == 2 * math.log(2.) ** 2, 'Native fog-solar matched-scale invariant mismatch')
    result = dict(current)
    result.update(actual_profile=1, native_startup_verified=True,
                  native_log_sha256=hashlib.sha256(log_text.encode('utf-8')).hexdigest(),
                  native_activation_line=match.group(0).strip(),
                  scope='Actual startup marker matches the exact current requested cache/manifest. Full native source verification precedes that marker. GPU compilation, HDR attenuation and scene acceptance require separate evidence.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--log', type=Path)
    parser.add_argument('--project-root', type=Path, default=ROOT)
    args = parser.parse_args()
    result = prepare_profile(args.cache, args.project_root)
    if args.log:
        result = verify_native_profile(_read(args.log, 64 * MIB).decode('utf-8-sig', errors='replace'), result, args.project_root)
    print(json.dumps(result, indent=2))
