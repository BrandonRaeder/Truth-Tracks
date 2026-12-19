"""MIT. Assign biome-appropriate species meshes to prepared broadleaf tree instances (field mesh_v1).

Conifers keep the existing fir/pine palette. A broadleaf instance gets a species from the scene biome's
list only when that species' natural height range fits the instance height (within a tolerance);
otherwise it keeps the original proxy. Deterministic per instance id. Appearance only: species are
plausible regional choices, not mapped botanical identifications.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPORTS = ROOT / 'data/assets/vegetation_procedural_v1/ue_imports_v1.json'
IMPORTS_SF = ROOT / 'data/assets/sketchfab_v1/normalized/ue_imports_sf_v1.json'
# Ordered species preferences per biome (broadleaf only).
BIOME_SPECIES = {
    'temperate': ['oak', 'birch'], 'boreal': ['birch'], 'mediterranean': ['olive', 'oak'], 'tropical_savanna': ['acacia', 'acacia', 'baobab'],
    'arid_desert': ['acacia'], 'tropical_rainforest': ['tropical_shrub'], 'wetland': ['mangrove'], 'alpine': ['birch'], 'arctic_tundra': [],
}  # Palms are placed by position (coast distance / OSM plantation tags) in tools/canopy_trees_v1.py, not biome-wide here.
# canopy_trees_v1.py runs this first and then remaps every core tree onto the CanopyV1 (Nanite Foliage) proxies.
TOLERANCE = 1.8  # instance height may be up to 1.8x above/below the species' generated range


def pick(instance_id, choices):
    h = int(hashlib.sha256(instance_id.encode()).hexdigest()[:8], 16)
    return choices[h % len(choices)]


def assign(scene, biome):
    if not IMPORTS.exists():
        return 0
    assets = dict(json.loads(IMPORTS.read_text())['assets'])
    if IMPORTS_SF.exists():
        assets.update(json.loads(IMPORTS_SF.read_text())['assets'])
    by_species = {}
    for asset_id, a in assets.items():
        by_species.setdefault(a['species'], []).append(a)
    species = BIOME_SPECIES.get(biome, [])
    count = 0
    for tree in (scene.get('vegetation') or {}).get('instances') or []:
        tree.pop('mesh_v1', None)
        if tree.get('kind') != 'broadleaf' or not species:
            continue
        height = float(tree.get('height_m') or 0)
        fits = [s for s in species if s in by_species and any(a['height_m'] / TOLERANCE <= height <= a['height_m'] * TOLERANCE for a in by_species[s])]
        if not fits:
            continue
        s = pick(tree['id'], fits)
        variant = pick(tree['id'] + ':v', sorted(by_species[s], key=lambda a: a['mesh']))
        tree['mesh_v1'] = variant['mesh']; count += 1
    veg = scene.get('vegetation')
    if veg is not None:
        veg['biome_species_v1'] = dict(biome=biome, species=species, assigned=count, source=IMPORTS.relative_to(ROOT).as_posix(),
                                       scope='Plausible regional broadleaf forms by biome and height; not mapped botanical species.')
    return count
