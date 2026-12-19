"""Solid exterior paint on explicitly neutral, untextured aircraft materials.

These original color values are dedicated to the public domain under CC0 1.0.
This is not a texture/livery generator or a grant for publisher artwork.
"""
import copy
import hashlib
import json
from pathlib import Path

from asset_materials import validate, texture_fields

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data/assets/vehicles/aircraft_paint_catalog.json'
NEUTRAL = [.7, .73, .75]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible_materials(recipe):
    """Only the reviewed neutral placeholder or its original paint replacement.

    A white material name, average image color, or a light-looking material is
    insufficient: glass, instruments, textures and arbitrary source finishes
    must remain intact.
    """
    result = {}
    neutral = recipe.get('appearance_variants', {}).get('source_neutral', {}).get('materials', {})
    for name, spec in recipe['materials'].items():
        validate(spec)
        if texture_fields(spec) or spec.get('alpha_mode', 'opaque') != 'opaque' or spec.get('opacity', 1.) != 1.:
            continue
        if any(spec.get('emissive_color', [0, 0, 0])):
            continue
        base = neutral.get(name, spec)
        validate(base)
        if base.get('base_color') != NEUTRAL or texture_fields(base) or base.get('alpha_mode', 'opaque') != 'opaque' or base.get('opacity', 1.) != 1. or any(base.get('emissive_color', [0, 0, 0])):
            continue
        # Restrict automatic eligibility to the material produced by the
        # neutral-exterior review pipeline, plus its reviewed Navion equivalent.
        if name not in ('TT_Review_be5859a59efc', 'Navion_Finish_0') and not neutral:
            continue
        result[name] = copy.deepcopy(spec)
    return result


def apply_catalog(models):
    """Bind native slot receipts to the exact unchanged preparation revision."""
    if not CATALOG.exists():
        return
    catalog = json.loads(CATALOG.read_bytes())
    assert catalog['passed'] and catalog['schema_version'] == 1
    for identifier, appearance in catalog['models'].items():
        assert identifier in models
        row = models[identifier]
        manifest_path = ROOT / row['preparation_manifest']
        manifest = json.loads(manifest_path.read_bytes())
        recipe_path = ROOT / manifest['recipe_file']
        assert appearance['preparation_sha256'] == digest(manifest_path)
        assert appearance['recipe_sha256'] == manifest['recipe_sha256'] == digest(recipe_path)
        assert appearance['import_sha256'] == digest(manifest_path.with_name('unreal_fleet.json'))
        assert appearance['parts'] and set(appearance['parts']) <= set(row['parts'])
        for name, slots in appearance['parts'].items():
            assert slots and len({s['slot'] for s in slots}) == len(slots)
            assert appearance['mesh_paths'][name] == row['parts'][name]['path']
            for slot in slots:
                assert type(slot['slot']) is int and 0 <= slot['slot'] < 256
                assert slot['source_material'].startswith('/Game/Vehicles/Shared/' + identifier + '/Materials/')
                assert slot['template'] == '/Game/Vehicles/Paint/M_AircraftPaint_' + ('TwoSided' if slot['two_sided'] else 'OneSided')
                for field in ('metallic', 'roughness', 'specular'):
                    assert 0 <= slot[field] <= 1
        row['solid_paint'] = copy.deepcopy(appearance)
