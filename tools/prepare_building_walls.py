"""Original MIT. Strict wall preparation within the online scene transaction.

The retained parent and producer output stay immutable. Downstream preparation
can write its staging scene in place, so publication copies the new payload
instead of hardlinking it to the hash-bound wall producer output.
"""
import argparse
import json
import os
import shutil
import uuid
from prepare_urban_canopy_optional import path, receipt, snapshot, ROOT


def apply(scene_file, *, output_dir=None):
    scene = path(scene_file)
    original = receipt(scene)
    folder = path(output_dir or ('data/preparation/building_walls/'+uuid.uuid4().hex))
    if folder.exists() or not folder.resolve().is_relative_to(ROOT):
        raise ValueError('Fresh project-local wall products directory required')
    folder.mkdir(parents=True)
    parent = folder/'source_scene.json'
    mode = snapshot(scene, parent)
    source = receipt(parent)
    if source['sha256'] != original['sha256']:
        raise ValueError('Scene changed while retaining the wall parent')
    # The canonical producer verifies its catalog, palette, geometry invariants
    # and source receipts. Missing/invalid contracts fail the whole transaction;
    # there is no silently accepted legacy fallback when the option is selected.
    from building_wall_appearance import prepare
    result = prepare(parent, folder/'products', publish_context=True)
    if result.get('passed') is not True or result.get('native_ready') is not True:
        raise ValueError('Wall producer did not return an admitted scene')
    child = result['scene']
    if receipt(child['file']) != child:
        raise ValueError('Prepared wall scene hash changed')
    temporary = scene.with_name(scene.name+'.walls-'+uuid.uuid4().hex+'.tmp')
    try:
        with path(child['file']).open('rb') as incoming, temporary.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1024**2)
        if receipt(temporary)['sha256'] != child['sha256']:
            raise ValueError('Wall scene publication copy differs')
        if receipt(scene) != original or receipt(parent) != source:
            raise ValueError('Scene changed during wall preparation')
        os.replace(temporary, scene)
    finally:
        temporary.unlink(missing_ok=True)
    report = dict(passed=True, source_scene=source, snapshot_mode=mode,
                  producer_report=receipt(folder/'products/preparation.json'),
                  published_scene=receipt(scene),
                  message='Detailed buildings prepared.')
    (folder/'transaction.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene')
    parser.add_argument('--output-dir')
    args = parser.parse_args()
    print(json.dumps(apply(args.scene, output_dir=args.output_dir)))
