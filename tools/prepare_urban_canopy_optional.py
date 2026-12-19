"""Original MIT. Optional online tree additions with a retained immutable parent.

No evidence or no admitted additions keeps every existing scene object. The
optional status is separate from the active generation declaration. Products
live outside prepare_location's temporary scene filename and survive publication.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').is_file())
sys.path.insert(0, str(ROOT/'tools'))
DEFAULT_PROFILES = 'data/assets/vegetation/wall_appearance_v1_profiles/sway_v1.json'


def path(value):
    result = Path(os.path.abspath(value if Path(value).is_absolute() else ROOT/value))
    if not result.is_relative_to(ROOT):
        raise ValueError('Project-local canopy paths required')
    return result


def receipt(value):
    source = path(value)
    if not 0 < source.stat().st_size <= 256*1024**2:
        raise ValueError('Canopy input exceeds the 256 MiB bound')
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return dict(file=source.relative_to(ROOT).as_posix(), sha256=digest.hexdigest())


def snapshot(source, target):
    """Link only frozen inputs; publication replaces the link, never edits it."""
    try:
        os.link(source, target)
        return 'hardlink'
    except OSError:
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1024**2)
        return 'copy'


def unchanged_objects(parent, child, additions):
    # Source geometry, water, buildings, existing trees and other metadata are
    # authoritative. Only new tree rows and the admitted declaration may differ.
    if set(child) != set(parent) | {'urban_canopy_generation'}:
        raise ValueError('Canopy producer changed unrelated scene fields')
    if any(child[key] != value for key, value in parent.items() if key != 'vegetation'):
        raise ValueError('Canopy producer changed an existing scene object')
    old = parent['vegetation']; new = child['vegetation']
    if set(old) != set(new) or any(new[key] != value for key, value in old.items() if key != 'instances'):
        raise ValueError('Canopy producer changed existing vegetation settings')
    before, after = old['instances'], new['instances']
    if after[:len(before)] != before or len(after) != len(before)+additions:
        raise ValueError('Canopy producer changed existing tree rows or count')


def apply(scene_file, *, profiles=DEFAULT_PROFILES, output_dir=None,
          raw_file=None, raw_sha256=None, acquire_missing=True):
    scene_path = path(scene_file)
    original = receipt(scene_path)
    with scene_path.open('r', encoding='utf-8') as stream:
        scene = json.load(stream)
    folder = path(output_dir or ('data/preparation/urban_canopy/'+uuid.uuid4().hex))
    if folder.exists() or not folder.resolve().is_relative_to(ROOT):
        raise ValueError('Fresh project-local canopy products directory required')
    folder.mkdir(parents=True)
    parent = folder/'source_scene.json'
    mode = snapshot(scene_path, parent)
    source = receipt(parent)
    if source['sha256'] != original['sha256']:
        raise ValueError('Scene changed while retaining the canopy parent')
    status = dict(schema_version=1, source_scene=source, producer=receipt(__file__),
                  snapshot_mode=mode, additions=0)
    if scene.get('urban_canopy_generation'):
        status.update(status='already_prepared', message='Existing extra tree preparation retained.')
    else:
        try:
            evidence = scene.get('vegetation_evidence', {})
            if evidence.get('status') != 'ready':
                raise ValueError('Independent near-infrared vegetation evidence unavailable')
            from prepare_urban_canopy_sway import prepare
            result = prepare(parent, folder/'products', profiles, terrain_mode='runtime',
                             raw_file=raw_file, raw_sha256=raw_sha256,
                             acquire_missing=acquire_missing)
            if result.get('passed') is not True or type(result.get('additions')) is not int or not 0 <= result['additions'] <= 512:
                raise ValueError('Canopy producer returned an invalid admission result')
            status['report'] = receipt(folder/'products/preparation.json')
            if result['additions']:
                child_ref = result['scene']
                if receipt(child_ref['file']) != child_ref:
                    raise ValueError('Canopy result scene hash changed')
                with path(child_ref['file']).open('r', encoding='utf-8') as stream:
                    child = json.load(stream)
                unchanged_objects(scene, child, result['additions'])
                scene = child
                status.update(status='ready', additions=result['additions'],
                              message=f"Added {result['additions']} trees from maps and imagery.")
            else:
                # Retain the parent rather than publishing an enabled empty
                # generation declaration, including when the producer emits one.
                status.update(status='no_supported_additions',
                              message='Extra tree evidence checked; existing tree cover retained.')
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
            status.update(status='unavailable', reason=type(error).__name__+': '+str(error),
                          message='Extra tree evidence unavailable; existing tree cover retained.')
    scene['urban_canopy_preparation'] = status
    # Only this new payload is written. Never modify a hardlinked source parent.
    accepted = folder/'accepted_scene.json'
    accepted.write_text(json.dumps(scene, separators=(',', ':'))+'\n', encoding='utf-8')
    (folder/'optional_preparation.json').write_text(json.dumps(status, indent=2)+'\n', encoding='utf-8')
    temporary = scene_path.with_name(scene_path.name+'.canopy-'+uuid.uuid4().hex+'.tmp')
    try:
        snapshot(accepted, temporary)
        if receipt(scene_path) != original or receipt(parent) != source:
            raise ValueError('Scene changed during optional canopy preparation')
        os.replace(temporary, scene_path)
    finally:
        temporary.unlink(missing_ok=True)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene')
    parser.add_argument('--profiles', default=DEFAULT_PROFILES)
    parser.add_argument('--output-dir')
    parser.add_argument('--raw-file')
    parser.add_argument('--raw-sha256')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    print(json.dumps(apply(args.scene, profiles=args.profiles, output_dir=args.output_dir,
                           raw_file=args.raw_file, raw_sha256=args.raw_sha256,
                           acquire_missing=not args.offline)))
