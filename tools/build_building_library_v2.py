"""Build the regional building material library v1 from the verified downloads.

Reads tools/fetch_building_library_v2.py output (manifest + API cache) plus hash-verified read-only reuse of
data/assets/buildings/* (v1 locked provenance) and data/assets/surfaces_v3/* (library_v3.json hashes).
Writes ONLY:
  data/assets/buildings_v2/library_v1.json
  data/assets/buildings_v2/ATTRIBUTION.md
  reports/screenshots/progress/building_library_v2.png
  reports/building_material_v2_plan.json
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = 20000 * 20000
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import fetch_building_library_v2 as F  # noqa: E402
import building_library_v2 as R  # noqa: E402
from build_surface_library_v3 import albedo_stats  # noqa: E402  (read-only reuse of the v3 statistic)

OUT = F.OUT
KEYMAP = {'albedo': 'color', 'normal': 'normal', 'roughness': 'roughness', 'ao': 'ao', 'displacement': 'height',
          'metalness': 'metalness', 'emission': 'emission', 'opacity': 'opacity'}
REGIONS = list(R.REGIONS)
WALL, ROOF = list(R.WALL_ROLES), list(R.ROOF_ROLES)

# ---------------------------------------------------------------------------------------------------------- palette
# palette[region][use or '*']['wall:<role>' | 'roof:<role>'] = ordered asset ids (first = most typical).
G = {  # global default: defines every role
    'wall:brick': ['large_red_bricks', 'red_bricks_04', 'brick_wall_001', 'Bricks101'],
    'wall:stucco': ['Plaster001', 'white_stucco', 'beige_wall_002', 'painted_plaster_wall', 'plaster_grey_04'],
    'wall:wood_siding': ['WoodSiding009', 'white_planks_clean', 'brown_planks_04', 'brown_planks_07'],
    'wall:concrete': ['concrete_wall_008', 'concrete_slab_wall', 'Concrete046', 'concrete'],
    'wall:stone': ['sandstone_blocks_04', 'stone_tile_wall', 'granite_wall'],
    'wall:metal_corrugated': ['corrugated_iron_02', 'CorrugatedSteel005', 'factory_wall', 'box_profile_metal_sheet'],
    'wall:glass_curtain': ['Facade001', 'Facade005', 'Facade018A'],
    'wall:adobe': ['clay_plaster', 'patterned_clay_plaster'],
    'wall:tile_cladding': ['rectangular_facade_tiles_02', 'Tiles025', 'concrete_tile_facade'],
    'roof:asphalt_shingle': ['RoofingTiles003', 'roof_slates_03'],
    'roof:wood_shingle': ['WoodSiding013'],
    'roof:clay_tile': ['clay_roof_tiles_02', 'roof_tiles', 'RoofingTiles014A', 'RoofingTiles013A'],
    'roof:concrete_tile': ['grey_roof_01', 'RoofingTiles006', 'RoofingTiles009'],
    'roof:slate': ['roof_slates_02', 'roof_slates_03', 'grey_roof_tiles_02'],
    'roof:metal_corrugated': ['corrugated_iron_02', 'CorrugatedSteel005', 'corrugated_iron'],
    'roof:membrane_flat': ['bitumen', 'gravel_stones', 'Concrete034'],
    'roof:green_roof': ['Moss001', 'Grass004', 'sparse_grass'],
    'roof:thatch': ['reed_roof_04', 'reed_roof_03', 'ThatchedRoof001A'],
}
PALETTE = {
    'global': {'*': G, 'industrial': {'wall:metal_corrugated': ['factory_wall', 'corrugated_iron_02', 'box_profile_metal_sheet', 'CorrugatedSteel005'],
                                       'wall:concrete': ['concrete_block_wall', 'concrete_panels', 'concrete_wall_008']}},
    'north_america_suburban': {
        '*': {'wall:brick': ['large_red_bricks', 'Bricks052', 'Bricks072', 'PaintedBricks004', 'whitewashed_brick'],
              'wall:wood_siding': ['WoodSiding009', 'white_planks_clean', 'PaintedWood009C', 'WoodSiding011', 'brown_planks_04'],
              'wall:stucco': ['Plaster001', 'white_stucco', 'beige_wall_002'],
              'wall:stone': ['stone_tile_wall', 'sandstone_blocks_04', 'stone_wall'],
              'wall:concrete': ['concrete_block_wall', 'Concrete046'],
              'wall:metal_corrugated': ['box_profile_metal_sheet', 'CorrugatedSteel003', 'corrugated_iron_02'],
              'roof:asphalt_shingle': ['RoofingTiles003', 'roof_slates_03'],
              'roof:wood_shingle': ['WoodSiding013'],
              'roof:concrete_tile': ['RoofingTiles010', 'RoofingTiles006', 'grey_roof_01'],
              'roof:clay_tile': ['RoofingTiles014A', 'roof_09'],
              'roof:metal_corrugated': ['corrugated_iron_02', 'CorrugatedSteel003', 'box_profile_metal_sheet'],
              'roof:membrane_flat': ['Concrete034', 'bitumen', 'gravel_stones']},
        'industrial': {'wall:concrete': ['concrete_block_wall', 'precast_concrete_wall'], 'wall:brick': ['Bricks052', 'brick_wall_02']},
    },
    'north_america_downtown': {
        '*': {'wall:brick': ['Bricks052', 'brick_wall_02', 'Bricks101', 'large_red_bricks'],
              'wall:concrete': ['precast_concrete_wall', 'Concrete045', 'Concrete046', 't_concrete_wall_002'],
              'wall:stone': ['stone_tile_wall', 'large_sandstone_blocks', 'red_sandstone_wall', 'medieval_blocks_05'],
              'wall:glass_curtain': ['Facade001', 'Facade005', 'Facade018A', 'Facade019A', 'Facade020A'],
              'wall:tile_cladding': ['rectangular_facade_tiles', 'rectangular_facade_tiles_02'],
              'roof:membrane_flat': ['Concrete034', 'gravel_stones', 'bitumen'],
              'roof:slate': ['RoofingTiles001', 'roof_slates_02']},
        'highrise': {'wall:glass_curtain': ['Facade018A', 'Facade020A', 'Facade019A', 'Facade001', 'Facade005']},
    },
    'latin_america': {
        '*': {'wall:stucco': ['white_stucco', 'yellow_plaster', 'blue_plaster_weathered', 'PaintedPlaster003', 'PaintedPlaster005',
                              'red_plaster_weathered', 'PaintedPlaster018', 'PaintedPlaster006'],
              'wall:brick': ['Bricks086', 'red_bricks_04', 'white_bricks', 'whitewashed_brick'],
              'wall:concrete': ['concrete_block_wall', 'concrete', 'concrete_wall_008'],
              'wall:adobe': ['patterned_clay_plaster', 'clay_plaster', 'yellow_plaster_02'],
              'wall:metal_corrugated': ['worn_corrugated_iron', 'rusty_corrugated_iron', 'CorrugatedSteel007A'],
              'wall:stone': ['stone_wall', 'sandstone_blocks_04'],
              'roof:clay_tile': ['roof_09', 'clay_roof_tiles', 'RoofingTiles011A', 'clay_roof_tiles_03', 'clay_roof_tiles_02'],
              'roof:concrete_tile': ['RoofingTiles007', 'RoofingTiles006'],
              'roof:metal_corrugated': ['asbestos_sheet', 'corrugated_iron', 'CorrugatedSteel002', 'rusty_corrugated_iron', 'worn_corrugated_iron'],
              'roof:membrane_flat': ['concrete', 'Concrete034', 'bitumen', 'concrete_floor_painted'],
              'roof:thatch': ['thatch_roof_angled', 'ThatchedRoof002A']},
    },
    'western_europe': {
        '*': {'wall:brick': ['red_bricks_04', 'yellow_bricks', 'Bricks075A', 'brick_wall_001', 'yellow_brick', 'Bricks034', 'white_bricks'],
              'wall:stucco': ['PaintedPlaster017', 'beige_wall_002', 'white_stucco', 'PaintedPlaster004', 'plaster_grey_04', 'painted_plaster_wall'],
              'wall:stone': ['medieval_blocks_05', 'large_sandstone_blocks', 'sandstone_blocks_04', 'granite_wall', 'stone_tile_wall'],
              'wall:concrete': ['concrete_slab_wall', 'concrete_panels', 't_concrete_wall_002', 'exterior_wall_cladding_03'],
              'wall:wood_siding': ['weathered_plank_siding', 'white_planks_clean', 'brown_planks_07'],
              'roof:clay_tile': ['clay_roof_tiles_02', 'clay_roof_tiles_03', 'ceramic_roof_01', 'RoofingTiles013A', 'roof_tiles'],
              'roof:concrete_tile': ['grey_roof_01', 'RoofingTiles009', 'RoofingTiles006'],
              'roof:slate': ['roof_slates_02', 'grey_roof_tiles_02', 'RoofingTiles001', 'red_slate_roof_tiles_01'],
              'roof:thatch': ['reed_roof_04', 'riet_01', 'reed_roof_03'],
              'roof:membrane_flat': ['bitumen', 'gravel_stones', 'Concrete034'],
              'roof:green_roof': ['Moss001', 'Grass004']},
        'apartments': {'wall:concrete': ['concrete_panels', 'concrete_slab_wall', 'exterior_wall_cladding_03']},
    },
    'mediterranean_europe': {
        '*': {'wall:stucco': ['white_stucco', 'yellow_plaster', 'PaintedPlaster004', 'red_plaster_weathered', 'beige_wall_002', 'Plaster001',
                              'blue_plaster_weathered', 'PaintedPlaster005'],
              'wall:stone': ['medieval_blocks_05', 'Bricks099', 'sandstone_blocks_04', 'white_sandstone_bricks', 'stone_wall'],
              'wall:brick': ['whitewashed_brick', 'red_bricks_04', 'Bricks086'],
              'wall:concrete': ['concrete_slab_wall', 'concrete_wall_008'],
              'wall:adobe': ['patterned_clay_plaster'],
              'roof:clay_tile': ['roof_09', 'roof_tiles', 'RoofingTiles014A', 'clay_roof_tiles_02', 'RoofingTiles011A'],
              'roof:membrane_flat': ['Concrete034', 'concrete', 'bitumen', 'concrete_floor_painted'],
              'roof:green_roof': ['sparse_grass', 'Moss001']},
    },
    'nordic_arctic': {
        '*': {'wall:wood_siding': ['white_planks_clean', 'Planks014', 'PaintedWood009C', 'PaintedWood008A', 'weathered_plank_siding', 'brown_planks_04'],
              'wall:brick': ['Bricks034', 'yellow_brick', 'red_bricks_04', 'PaintedBricks004', 'Bricks072'],
              'wall:stucco': ['plaster_grey_04', 'PaintedPlaster017', 'Plaster001', 'PaintedPlaster004'],
              'wall:stone': ['granite_wall', 'stone_wall'],
              'wall:concrete': ['concrete_panels', 'concrete_slab_wall', 'Concrete046'],
              'wall:metal_corrugated': ['box_profile_metal_sheet', 'CorrugatedSteel003', 'corrugated_iron_02'],
              'roof:concrete_tile': ['RoofingTiles009', 'grey_roof_01', 'RoofingTiles006'],
              'roof:metal_corrugated': ['box_profile_metal_sheet', 'CorrugatedSteel002', 'corrugated_iron_02'],
              'roof:clay_tile': ['clay_roof_tiles_02', 'RoofingTiles013A'],
              'roof:slate': ['grey_roof_tiles_02', 'roof_slates_02', 'red_slate_roof_tiles_01'],
              'roof:asphalt_shingle': ['RoofingTiles003'],
              'roof:wood_shingle': ['WoodSiding013'],
              'roof:thatch': ['riet_01'],
              'roof:green_roof': ['Moss001', 'Grass004', 'sparse_grass']},
    },
    'middle_east_north_africa': {
        '*': {'wall:stucco': ['beige_wall_002', 'white_stucco', 'plastered_wall_02', 'Plaster001'],
              'wall:stone': ['sandstone_blocks_04', 'white_sandstone_bricks', 'Bricks099', 'stone_tile_wall', 'coral_stone_wall'],
              'wall:concrete': ['concrete_slab_wall', 'concrete_block_wall', 'concrete_wall_008'],
              'wall:adobe': ['patterned_clay_plaster', 'clay_block_wall', 'patterned_clay_wall', 'clay_plaster'],
              'wall:brick': ['Bricks086', 'sandstone_blocks_04'],
              'wall:glass_curtain': ['Facade005', 'Facade001', 'Facade018A'],
              'roof:membrane_flat': ['Concrete034', 'concrete', 'bitumen', 'concrete_floor_painted'],
              'roof:clay_tile': ['roof_09', 'RoofingTiles014A'],
              'roof:concrete_tile': ['RoofingTiles010'],
              'roof:green_roof': ['sparse_grass']},
    },
    'sub_saharan_africa': {
        '*': {'wall:stucco': ['plastered_wall_02', 'PaintedPlaster006', 'PaintedPlaster005', 'white_stucco', 'Plaster001'],
              'wall:brick': ['Bricks086', 'red_bricks_04', 'brick_wall_001'],
              'wall:concrete': ['concrete_block_wall', 'concrete', 'concrete_wall_008'],
              'wall:adobe': ['clay_plaster', 'clay_block_wall', 'yellow_plaster_02'],
              'wall:metal_corrugated': ['rusty_corrugated_iron', 'corrugated_iron', 'worn_corrugated_iron'],
              'wall:stone': ['coral_stone_wall', 'stone_wall'],
              'wall:wood_siding': ['bamboo_wall', 'weathered_plank_siding'],
              'roof:metal_corrugated': ['corrugated_iron', 'rusty_corrugated_iron', 'CorrugatedSteel002', 'CorrugatedSteel006A', 'asbestos_sheet', 'corrugated_iron_02'],
              'roof:clay_tile': ['clay_roof_tiles', 'RoofingTiles011A'],
              'roof:concrete_tile': ['RoofingTiles007', 'RoofingTiles006'],
              'roof:thatch': ['thatch_roof_angled', 'ThatchedRoof001A', 'ThatchedRoof002A', 'reed_roof_03'],
              'roof:membrane_flat': ['concrete', 'Concrete034', 'bitumen', 'concrete_floor_painted']},
    },
    'south_asia': {
        '*': {'wall:stucco': ['plastered_wall_02', 'PaintedPlaster006', 'PaintedPlaster018', 'PaintedPlaster003', 'PaintedPlaster017', 'white_stucco'],
              'wall:concrete': ['concrete', 'concrete_wall_008', 'concrete_block_wall'],
              'wall:brick': ['Bricks086', 'red_bricks_04'],
              'wall:stone': ['red_sandstone_wall', 'stone_wall', 'sandstone_blocks_04'],
              'wall:tile_cladding': ['Tiles054', 'Tiles049', 'Tiles025', 'square_tiled_wall'],
              'wall:adobe': ['clay_plaster', 'patterned_clay_wall', 'yellow_plaster_02'],
              'wall:wood_siding': ['bamboo_wall'],
              'wall:metal_corrugated': ['rusty_corrugated_iron', 'corrugated_iron', 'CorrugatedSteel007A'],
              'wall:glass_curtain': ['Facade001', 'Facade005', 'Facade018A'],
              'roof:membrane_flat': ['concrete', 'Concrete034', 'bitumen', 'concrete_floor_painted'],
              'roof:metal_corrugated': ['asbestos_sheet', 'corrugated_iron', 'rusty_corrugated_iron', 'CorrugatedSteel002', 'CorrugatedSteel006A'],
              'roof:clay_tile': ['clay_roof_tiles_03', 'clay_roof_tiles', 'roof_tiles'],
              'roof:thatch': ['thatch_roof_angled', 'ThatchedRoof001A', 'reed_roof_04']},
    },
    'east_asia': {
        '*': {'wall:tile_cladding': ['Tiles025', 'exterior_wall_cladding_02', 'Tiles010', 'rectangular_facade_tiles_02', 'Tiles049', 'exterior_wall_cladding'],
              'wall:concrete': ['concrete_panels', 'exterior_wall_cladding_03', 'Concrete046', 'precast_concrete_wall'],
              'wall:stucco': ['PaintedPlaster017', 'plaster_grey_04', 'plastered_wall_02'],
              'wall:wood_siding': ['japanese_cedar_planks', 'weathered_plank_siding'],
              'wall:metal_corrugated': ['CorrugatedSteel003', 'CorrugatedSteel007A', 'corrugated_iron_02'],
              'wall:stone': ['japanese_stone_wall', 'stone_tile_wall'],
              'wall:brick': ['Bricks101', 'Bricks072', 'exterior_wall_cladding_02'],
              'wall:glass_curtain': ['Facade018A', 'Facade001', 'Facade005', 'Facade020A'],
              'roof:clay_tile': ['grey_roof_tiles', 'RoofingTiles015A', 'ceramic_roof_01'],
              'roof:concrete_tile': ['RoofingTiles009', 'grey_roof_01'],
              'roof:metal_corrugated': ['CorrugatedSteel007A', 'corrugated_iron_02', 'asbestos_sheet'],
              'roof:membrane_flat': ['Concrete034', 'bitumen', 'gravel_stones']},
    },
}
REGION_PARENT = {'north_america_downtown': 'north_america_suburban', 'north_america_suburban': 'global',
                 'latin_america': 'mediterranean_europe', 'mediterranean_europe': 'western_europe', 'western_europe': 'global',
                 'nordic_arctic': 'western_europe', 'middle_east_north_africa': 'mediterranean_europe',
                 'south_asia': 'global', 'east_asia': 'global', 'sub_saharan_africa': 'global'}
ROLE_FALLBACK = {'wall:adobe': 'wall:stucco', 'wall:tile_cladding': 'wall:concrete', 'wall:glass_curtain': 'wall:concrete',
                 'wall:stone': 'wall:concrete', 'wall:wood_siding': 'wall:stucco', 'wall:metal_corrugated': 'wall:concrete',
                 'wall:brick': 'wall:stucco', 'roof:wood_shingle': 'roof:asphalt_shingle', 'roof:asphalt_shingle': 'roof:slate',
                 'roof:thatch': 'roof:clay_tile', 'roof:green_roof': 'roof:membrane_flat', 'roof:concrete_tile': 'roof:clay_tile',
                 'roof:slate': 'roof:concrete_tile'}

# ---------------------------------------------------------------------------------------------------------- priors
def P(wall, pp, pitched, flat):
    return {'wall': wall, 'pitched_probability': pp, 'roof_pitched': pitched, 'roof_flat': flat}


MEM = {'membrane_flat': .9, 'metal_corrugated': .1}
PRIORS = {
    'global': {
        '*': P({'brick': .3, 'stucco': .3, 'concrete': .25, 'wood_siding': .05, 'metal_corrugated': .05, 'stone': .05}, .45,
               {'clay_tile': .3, 'concrete_tile': .25, 'metal_corrugated': .2, 'slate': .1, 'asphalt_shingle': .15}, {'membrane_flat': .85, 'green_roof': .05, 'metal_corrugated': .1}),
        'industrial': P({'metal_corrugated': .6, 'concrete': .3, 'brick': .1}, .2, {'metal_corrugated': 1.}, {'membrane_flat': .7, 'metal_corrugated': .3}),
        'highrise': P({'glass_curtain': .45, 'concrete': .35, 'stone': .1, 'brick': .1}, 0., {'metal_corrugated': 1.}, {'membrane_flat': .9, 'green_roof': .1}),
        'outbuilding': P({'wood_siding': .4, 'metal_corrugated': .35, 'concrete': .15, 'brick': .1}, .7,
                         {'metal_corrugated': .6, 'asphalt_shingle': .2, 'clay_tile': .2}, {'metal_corrugated': .5, 'membrane_flat': .5}),
    },
    'north_america_suburban': {
        'house': P({'wood_siding': .45, 'brick': .3, 'stucco': .15, 'stone': .05, 'concrete': .05}, .92,
                   {'asphalt_shingle': .82, 'wood_shingle': .04, 'metal_corrugated': .08, 'clay_tile': .03, 'concrete_tile': .03}, MEM),
        'apartments': P({'wood_siding': .3, 'brick': .35, 'stucco': .25, 'concrete': .1}, .55, {'asphalt_shingle': .85, 'metal_corrugated': .15}, {'membrane_flat': 1.}),
        'commercial': P({'brick': .3, 'concrete': .3, 'stucco': .25, 'metal_corrugated': .1, 'glass_curtain': .05}, .15,
                        {'asphalt_shingle': .6, 'metal_corrugated': .4}, {'membrane_flat': .95, 'metal_corrugated': .05}),
        'outbuilding': P({'wood_siding': .5, 'metal_corrugated': .4, 'concrete': .1}, .8, {'asphalt_shingle': .5, 'metal_corrugated': .5}, MEM),
    },
    'north_america_downtown': {
        '*': P({'glass_curtain': .35, 'brick': .25, 'concrete': .25, 'stone': .15}, .05, {'slate': .5, 'metal_corrugated': .5}, {'membrane_flat': .85, 'green_roof': .15}),
        'highrise': P({'glass_curtain': .55, 'concrete': .25, 'stone': .15, 'brick': .05}, 0., {'metal_corrugated': 1.}, {'membrane_flat': .88, 'green_roof': .12}),
    },
    'latin_america': {
        'house': P({'stucco': .55, 'brick': .25, 'concrete': .15, 'adobe': .05}, .45, {'clay_tile': .5, 'metal_corrugated': .35, 'concrete_tile': .15}, MEM),
        'apartments': P({'stucco': .5, 'concrete': .3, 'brick': .2}, .1, {'clay_tile': .6, 'metal_corrugated': .4}, {'membrane_flat': .95, 'metal_corrugated': .05}),
        'commercial': P({'stucco': .45, 'concrete': .35, 'brick': .1, 'glass_curtain': .1}, .15, {'clay_tile': .5, 'metal_corrugated': .5}, MEM),
        'outbuilding': P({'metal_corrugated': .4, 'brick': .3, 'adobe': .3}, .7, {'metal_corrugated': .7, 'clay_tile': .2, 'thatch': .1}, {'metal_corrugated': .6, 'membrane_flat': .4}),
    },
    'western_europe': {
        'house': P({'brick': .5, 'stucco': .4, 'stone': .05, 'wood_siding': .05}, .9,
                   {'clay_tile': .45, 'concrete_tile': .3, 'slate': .2, 'thatch': .02, 'metal_corrugated': .03}, {'membrane_flat': .8, 'green_roof': .2}),
        'apartments': P({'stucco': .4, 'brick': .35, 'concrete': .25}, .55, {'clay_tile': .5, 'concrete_tile': .2, 'slate': .3}, {'membrane_flat': .75, 'green_roof': .25}),
        'commercial': P({'stucco': .3, 'brick': .3, 'concrete': .2, 'glass_curtain': .15, 'stone': .05}, .35,
                        {'clay_tile': .4, 'slate': .4, 'metal_corrugated': .2}, {'membrane_flat': .8, 'green_roof': .2}),
    },
    'mediterranean_europe': {
        'house': P({'stucco': .75, 'stone': .15, 'brick': .1}, .7, {'clay_tile': .95, 'concrete_tile': .05}, {'membrane_flat': 1.}),
        'apartments': P({'stucco': .65, 'concrete': .2, 'stone': .1, 'brick': .05}, .35, {'clay_tile': 1.}, {'membrane_flat': 1.}),
        'commercial': P({'stucco': .5, 'stone': .2, 'concrete': .2, 'glass_curtain': .1}, .3, {'clay_tile': 1.}, {'membrane_flat': .95, 'green_roof': .05}),
    },
    'nordic_arctic': {
        'house': P({'wood_siding': .6, 'brick': .2, 'stucco': .15, 'concrete': .05}, .93,
                   {'concrete_tile': .3, 'metal_corrugated': .3, 'clay_tile': .2, 'slate': .1, 'asphalt_shingle': .1}, {'membrane_flat': .7, 'green_roof': .3}),
        'apartments': P({'brick': .35, 'stucco': .3, 'concrete': .3, 'wood_siding': .05}, .5,
                        {'concrete_tile': .4, 'metal_corrugated': .4, 'clay_tile': .2}, {'membrane_flat': .8, 'green_roof': .2}),
        'outbuilding': P({'wood_siding': .8, 'metal_corrugated': .2}, .9, {'metal_corrugated': .6, 'asphalt_shingle': .2, 'green_roof': .2}, MEM),
    },
    'middle_east_north_africa': {
        'house': P({'stucco': .55, 'stone': .2, 'concrete': .15, 'adobe': .1}, .08, {'clay_tile': .6, 'metal_corrugated': .4}, {'membrane_flat': .95, 'metal_corrugated': .05}),
        'apartments': P({'stucco': .5, 'stone': .25, 'concrete': .25}, .03, {'clay_tile': 1.}, {'membrane_flat': 1.}),
        'commercial': P({'stucco': .3, 'stone': .3, 'concrete': .2, 'glass_curtain': .2}, .03, {'clay_tile': 1.}, {'membrane_flat': 1.}),
        'outbuilding': P({'adobe': .5, 'concrete': .3, 'metal_corrugated': .2}, .1, {'metal_corrugated': 1.}, {'membrane_flat': .7, 'metal_corrugated': .3}),
    },
    'sub_saharan_africa': {
        'house': P({'stucco': .35, 'brick': .2, 'concrete': .2, 'adobe': .2, 'metal_corrugated': .05}, .75,
                   {'metal_corrugated': .7, 'clay_tile': .1, 'thatch': .12, 'concrete_tile': .08}, {'membrane_flat': .7, 'metal_corrugated': .3}),
        'apartments': P({'stucco': .5, 'concrete': .35, 'brick': .15}, .3, {'metal_corrugated': .7, 'clay_tile': .2, 'concrete_tile': .1}, {'membrane_flat': .9, 'metal_corrugated': .1}),
        'commercial': P({'stucco': .4, 'concrete': .4, 'glass_curtain': .1, 'brick': .1}, .3, {'metal_corrugated': .8, 'clay_tile': .2}, MEM),
        'outbuilding': P({'adobe': .4, 'metal_corrugated': .35, 'brick': .25}, .85, {'metal_corrugated': .55, 'thatch': .45}, {'metal_corrugated': 1.}),
    },
    'south_asia': {
        'house': P({'stucco': .5, 'concrete': .25, 'brick': .2, 'adobe': .05}, .3, {'metal_corrugated': .45, 'clay_tile': .4, 'concrete_tile': .15}, {'membrane_flat': 1.}),
        'apartments': P({'stucco': .5, 'concrete': .35, 'tile_cladding': .1, 'brick': .05}, .05, {'metal_corrugated': 1.}, {'membrane_flat': 1.}),
        'commercial': P({'concrete': .35, 'stucco': .35, 'glass_curtain': .2, 'tile_cladding': .1}, .05, {'metal_corrugated': 1.}, {'membrane_flat': 1.}),
        'outbuilding': P({'metal_corrugated': .35, 'brick': .25, 'adobe': .2, 'wood_siding': .2}, .8,
                         {'metal_corrugated': .6, 'thatch': .25, 'clay_tile': .15}, {'membrane_flat': .6, 'metal_corrugated': .4}),
    },
    'east_asia': {
        'house': P({'stucco': .3, 'tile_cladding': .25, 'wood_siding': .2, 'concrete': .15, 'metal_corrugated': .1}, .75,
                   {'clay_tile': .6, 'concrete_tile': .1, 'metal_corrugated': .3}, {'membrane_flat': .9, 'green_roof': .1}),
        'apartments': P({'concrete': .4, 'tile_cladding': .35, 'stucco': .2, 'brick': .05}, .03, {'clay_tile': 1.}, {'membrane_flat': .92, 'green_roof': .08}),
        'commercial': P({'tile_cladding': .3, 'concrete': .3, 'glass_curtain': .3, 'stucco': .1}, .05, {'clay_tile': 1.}, {'membrane_flat': .9, 'green_roof': .1}),
        'highrise': P({'glass_curtain': .45, 'concrete': .3, 'tile_cladding': .25}, 0., {'metal_corrugated': 1.}, {'membrane_flat': .9, 'green_roof': .1}),
    },
}

# ---------------------------------------------------------------------------------------------------------- tints (sRGB)
TINTS = {
    'global': {'wall:stucco': ['#ece8df', '#e2dccd', '#d6cdb8', '#cfd0cc'], 'wall:wood_siding': ['#f0efe9', '#d9d4c5', '#b9c3c6'],
               'wall:concrete': ['#c9c7c0', '#b3b2ad'], 'roof:membrane_flat': ['#c7c5bc', '#8e8d86', '#4a4b48'],
               'roof:metal_corrugated': ['#a9b0ac', '#8f9694'], 'roof:asphalt_shingle': ['#4a4b4a', '#5b5650', '#3a3d40', '#6a645c']},
    'north_america_suburban': {'wall:wood_siding': ['#f2f1ea', '#d8d6cb', '#b8c4c8', '#c9c1a8', '#8e9a93', '#e8e0c9', '#6d7b86'],
                               'wall:stucco': ['#e9dfc8', '#d8c7a5', '#efe9dc', '#cdbb9a'],
                               'roof:asphalt_shingle': ['#3f4143', '#55524d', '#6b655c', '#2f3133', '#5f5a55', '#776e62']},
    'latin_america': {'wall:stucco': ['#f1ede4', '#e8c770', '#d77a52', '#7fb3c9', '#9cc79a', '#e59a9a', '#f2d9a2', '#c9d6e3', '#b55d4c'],
                      'roof:metal_corrugated': ['#a9b0ac', '#9c4a35', '#7d8b85']},
    'western_europe': {'wall:stucco': ['#efebe2', '#e6dcc6', '#dcd2be', '#c9c6be', '#e9e1cf'], 'wall:wood_siding': ['#e9e6dc', '#7c3a2c', '#3d4440']},
    'mediterranean_europe': {'wall:stucco': ['#f4f1ea', '#f0e2bf', '#e8c98d', '#d9a46a', '#c97b55', '#e9d7b9', '#d7b48e']},
    'nordic_arctic': {'wall:wood_siding': ['#8a2f24', '#e9e5da', '#d9b85a', '#6f7f84', '#2f3534', '#a33a2b', '#c9d0c8'],
                      'wall:stucco': ['#e8e2d3', '#d7c58e', '#c4c8c3', '#e3cfa8'], 'roof:metal_corrugated': ['#3b3d3e', '#7a2d26', '#55595a']},
    'middle_east_north_africa': {'wall:stucco': ['#e9dcc0', '#dccaa4', '#f2ede2', '#cdb98f'], 'wall:adobe': ['#c7a57a', '#b98d62']},
    'sub_saharan_africa': {'wall:stucco': ['#efe9da', '#e3c99a', '#c9d6c4', '#e6b98f', '#b8c8d6', '#f1e3b4'],
                           'roof:metal_corrugated': ['#a9b0ac', '#9a4a35', '#4f6f5a', '#3f5f84']},
    'south_asia': {'wall:stucco': ['#efe8d6', '#e8d39b', '#d9e2cf', '#f0c9a4', '#c9d8e2', '#e9b5b0', '#bfa98c'],
                   'roof:metal_corrugated': ['#a9b0ac', '#7d8b85', '#5f7f9a', '#9a4a35']},
    'east_asia': {'wall:stucco': ['#e9e6de', '#d9d4c8', '#c8c6bf'], 'wall:tile_cladding': ['#eeede7', '#e2dccf', '#d1cdc3'],
                  'roof:metal_corrugated': ['#4c6f8f', '#a9b0ac', '#7c3b33']},
}

# ---------------------------------------------------------------------------------------------------------- windows
def WS(frame, shutters, coverings, grille, wwr, lit, shop, mullions, glass):
    return {'frame_srgb': frame, 'shutter_style': shutters, 'covering': coverings, 'security_grille': grille,
            'window_to_wall_ratio': wwr, 'night_lit_fraction': lit, 'shopfront_probability': shop, 'mullion': mullions, 'glass_tint_srgb': glass}


SHOP0 = {'house': 0., 'apartments': .15, 'commercial': .7, 'highrise': .5, 'industrial': 0., 'outbuilding': 0.}
WINDOW_STYLES = {
    'global': WS(['#f2f2ee', '#3a3d40', '#8a8f91'], ['none'], ['blinds', 'curtains', 'none'], ['none'], [.18, .32], [.25, .5], SHOP0, ['single', 'vertical_pair'], ['#9fb2b8']),
    'north_america_suburban': WS(['#f4f4f0', '#f4f4f0', '#e9e4d6', '#3a3d40'], ['decorative_fixed', 'none', 'none'], ['blinds', 'curtains'], ['none'],
                                 [.12, .22], [.3, .55], {**SHOP0, 'apartments': .05}, ['double_hung', 'grid_colonial', 'single'], ['#a6b8bd']),
    'north_america_downtown': WS(['#2f3235', '#55595c', '#8a8f91'], ['none'], ['blinds', 'none'], ['none'], [.35, .7], [.35, .65],
                                 {**SHOP0, 'apartments': .5, 'commercial': .85, 'highrise': .7}, ['curtain_mullion', 'ribbon'], ['#7f969f', '#5d7480']),
    'latin_america': WS(['#f2f2ee', '#3a3d40', '#6b4b33'], ['none', 'louvred'], ['curtains', 'none'], ['steel_bars', 'steel_bars', 'none'],
                        [.12, .25], [.25, .5], {**SHOP0, 'house': .15, 'apartments': .45, 'commercial': .85}, ['single', 'sliding'], ['#9fb2b8']),
    'western_europe': WS(['#f4f4f0', '#3a3d40', '#4f3d2e', '#7b8c86'], ['none', 'none', 'roller'], ['curtains', 'blinds'], ['none'],
                         [.18, .32], [.3, .55], {**SHOP0, 'apartments': .35}, ['casement_cross', 'single', 'tilt_turn'], ['#a2b4b9']),
    'mediterranean_europe': WS(['#f2f2ee', '#5a4632', '#3e6b4f'], ['louvred_green', 'louvred_brown', 'louvred_white', 'roller'], ['curtains', 'none'], ['none'],
                               [.14, .26], [.3, .55], {**SHOP0, 'apartments': .5, 'commercial': .85}, ['casement_pair', 'french_balcony'], ['#a2b4b9']),
    'nordic_arctic': WS(['#f4f4f0', '#f4f4f0', '#3a3d40'], ['none'], ['curtains', 'none'], ['none'], [.16, .28], [.45, .75], SHOP0,
                        ['casement_cross', 'single'], ['#a9bcc0']),
    'middle_east_north_africa': WS(['#e9e4d6', '#6b4b33', '#3a3d40'], ['mashrabiya', 'louvred_brown', 'none'], ['curtains', 'blinds'], ['steel_bars', 'none'],
                                   [.08, .18], [.2, .45], {**SHOP0, 'apartments': .45, 'commercial': .85}, ['sliding', 'single'], ['#8e9f9c', '#a2b4b9']),
    'sub_saharan_africa': WS(['#3a3d40', '#f2f2ee', '#6b6f72'], ['none'], ['curtains', 'none'], ['steel_bars', 'steel_bars', 'none'],
                             [.08, .2], [.1, .35], {**SHOP0, 'house': .1, 'apartments': .35, 'commercial': .8}, ['louvre_glass', 'steel_casement'], ['#9fb2b8']),
    'south_asia': WS(['#3a3d40', '#4f6b5b', '#f2f2ee'], ['none'], ['curtains', 'none'], ['steel_grille', 'steel_grille', 'none'],
                     [.12, .25], [.25, .5], {**SHOP0, 'house': .2, 'apartments': .55, 'commercial': .9}, ['sliding', 'steel_casement'], ['#7f9aa0', '#9fb2b8']),
    'east_asia': WS(['#8a8f91', '#3a3d40', '#d9d9d4'], ['none', 'roller'], ['blinds', 'curtains'], ['none', 'none', 'steel_bars'],
                    [.2, .38], [.35, .6], {**SHOP0, 'apartments': .45, 'commercial': .9, 'highrise': .6}, ['sliding', 'ribbon'], ['#8ea1a8']),
}

# ---------------------------------------------------------------------------------------------------------- calibration
TARGET = {  # suggested linear luminance of the real surface (generic ranges; not measured for these scans)
    ('brick', None): .24, ('brick', 'yellow'): .33, ('brick', 'beige'): .33, ('brick', 'white'): .55, ('brick', 'dark'): .1, ('brick', 'sooty'): .16,
    ('stucco', None): .55, ('stucco', 'white'): .7, ('stucco', 'ochre'): .45, ('stucco', 'grey'): .4, ('stucco', 'terracotta'): .3,
    ('stucco', 'pastel'): .5, ('stucco', 'beige'): .55, ('stucco', 'painted_concrete'): .4,
    ('wood_siding', None): .25, ('wood_siding', 'white'): .62, ('wood_siding', 'beige'): .5, ('wood_siding', 'blue'): .4,
    ('wood_siding', 'falu'): .12, ('wood_siding', 'dark'): .1, ('wood_siding', 'clapboard_house'): .45,
    ('concrete', None): .32, ('concrete', 'white'): .5, ('concrete', 'raw'): .26,
    ('stone', None): .32, ('stone', 'limestone'): .45, ('stone', 'granite'): .25, ('stone', 'red'): .2, ('stone', 'white'): .5, ('stone', 'rubble'): .22,
    ('metal_corrugated', None): .35, ('metal_corrugated', 'rust'): .14, ('metal_corrugated', 'white'): .6, ('metal_corrugated', 'red'): .15,
    ('metal_corrugated', 'fibre_cement'): .28, ('metal_corrugated', 'green'): .12, ('metal_corrugated', 'blue'): .2,
    ('glass_curtain', None): .1, ('adobe', None): .3, ('adobe', 'trowelled_beige'): .4,
    ('tile_cladding', None): .35, ('tile_cladding', 'white'): .62, ('tile_cladding', 'beige'): .5, ('tile_cladding', 'dark'): .12,
    ('asphalt_shingle', None): .1, ('wood_shingle', None): .18, ('clay_tile', None): .25, ('clay_tile', 'grey'): .15,
    ('concrete_tile', None): .2, ('concrete_tile', 'black'): .07, ('concrete_tile', 'dark'): .1, ('concrete_tile', 'white'): .4,
    ('slate', None): .1, ('slate', 'red'): .15, ('membrane_flat', None): .25, ('membrane_flat', 'bitumen'): .07,
    ('membrane_flat', 'white'): .7, ('membrane_flat', 'gravel'): .25, ('membrane_flat', 'painted_deck'): .2,
    ('green_roof', None): .15, ('thatch', None): .2, ('thatch', 'grey'): .18,
    ('solar_panel', None): .08, ('shopfront_shutter', None): .3, ('curtain_fabric', None): .6,
}
TINT_CARRIERS = {'white_stucco', 'Plaster001', 'PaintedPlaster017', 'white_plaster_02', 'beige_wall_002', 'plaster_grey_04', 'plastered_wall_02',
                 'painted_plaster_wall', 'white_planks_clean', 'PaintedWood009C', 'PaintedBricks004', 'Concrete046', 'Concrete034',
                 'CorrugatedSteel003', 'CorrugatedSteel005', 'corrugated_iron_02', 'Tiles025', 'exterior_wall_cladding_03', 'concrete_floor_painted',
                 'RoofingTiles003', 'roof_slates_03', 'bitumen'}
ASSUMED_TILE = {'glass_curtain': 9.0, 'brick': 2.0, 'stucco': 2.0, 'wood_siding': 2.0, 'concrete': 2.5, 'metal_corrugated': 2.0,
                'tile_cladding': 2.0, 'clay_tile': 2.9, 'concrete_tile': 3.2, 'slate': 2.5, 'asphalt_shingle': 2.5, 'thatch': 2.5,
                'curtain_fabric': 1.0}
NIGHT_BAKED = {'Facade003', 'Facade009', 'Facade012', 'Facade014'}
NEUTRAL_ROLES = {'concrete', 'membrane_flat', 'stucco'}


def target_for(role, variant):
    for key, val in TARGET.items():
        if key[0] == role and key[1] and key[1] in variant:
            return val
    return TARGET.get((role, None))


def flags_for(aid, role, variant, s, files):
    f = []
    if s['contrast_p95_p05'] > 12:
        f.append('very_high_contrast')
    if s['dark_fraction_lt_quarter_median'] > 0.06:
        f.append('baked_shadow_or_deep_occlusion')
    if s['macro_block_cv'] > 0.12:
        f.append('macro_nonuniform_lighting_or_tint')
    if aid in NIGHT_BAKED:
        f.append('baked_interior_lighting_night_only')
    if role in NEUTRAL_ROLES and ('white' in variant or 'grey' in variant):
        if s['warmth_r_over_b'] > 1.3:
            f.append('warm_colour_cast_neutralise')
        if s['warmth_r_over_b'] < 0.85:
            f.append('cool_colour_cast_neutralise')
    if 'normal' not in files:
        f.append('missing_normal')
    return f


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def build_assets():
    manifest = json.loads((OUT / '_fetch_manifest.json').read_text(encoding='utf-8'))
    by_asset, zips = {}, {z['asset']: z for z in manifest['zips']}
    for f in manifest['files']:
        by_asset.setdefault(f['asset'], {})[KEYMAP[f['map']]] = {k: v for k, v in f.items() if k not in ('asset', 'map')}
    acg = {a['assetId']: a for a in F._acg_catalog()['foundAssets']}
    assets = {}
    for source, aid, kind, role, variant, regions, note in F.SELECTION:
        files = by_asset[aid]
        for ch, fr in files.items():  # re-verify every byte on disk
            if sha256(ROOT / fr['path']) != fr['sha256']:
                raise ValueError('file changed after fetch: ' + fr['path'])
        if source == 'polyhaven':
            info = json.loads((F.CACHE / f'polyhaven_info_{aid}.json').read_text(encoding='utf-8'))
            tile = [round(d / 1000, 3) for d in info['dimensions']]
            if tile[0] < 0.01:  # malformed API dimension (e.g. white_stucco_02); fall back to the other axis
                tile[0] = tile[1]
            pfiles = json.loads((F.CACHE / f'polyhaven_files_{aid}.json').read_text(encoding='utf-8'))
            rec = {'source': 'polyhaven', 'url': 'https://polyhaven.com/a/' + aid, 'license': 'CC0-1.0', 'license_url': 'https://polyhaven.com/license',
                   'author': info.get('authors', {}), 'tags': info.get('tags', []), 'source_category': ', '.join(info.get('categories', [])),
                   'creation_method': 'scan (Poly Haven photogrammetry/photo)', 'description': info.get('description'),
                   'tile_size_assumed': False, 'normal_gl_available': 'nor_gl' in pfiles}
        else:
            a = acg[aid]
            assumed = not a['dimensionX']
            tile = [a['dimensionX'] / 100, a['dimensionY'] / 100] if not assumed else [ASSUMED_TILE.get(role, 2.0)] * 2
            rec = {'source': 'ambientcg', 'url': a['shortLink'], 'license': 'CC0-1.0', 'license_url': 'https://docs.ambientcg.com/license/',
                   'author': {'Lennart Demes (ambientCG)': 'All'}, 'tags': [t for t in a['tags'] if not t[0].isdigit()],
                   'source_category': a['displayCategory'], 'creation_method': a['creationMethod'], 'tile_size_assumed': assumed,
                   'normal_gl_available': zips.get(aid, {}).get('normal_gl_available', False)}
        rec.update({'id': aid, 'kind': kind, 'role': role, 'variant': variant, 'region_hints': regions, 'note': note,
                    'reused': None, 'files': files, 'normal_convention': files.get('normal', {}).get('normal_convention') or 'DirectX',
                    'tile_m': tile[0], 'tile_size_m': tile})
        assets[aid] = rec
    # read-only reuse: v1 building textures (hash-locked provenance)
    prov = json.loads((ROOT / 'data/assets/buildings/provenance.json').read_text(encoding='utf-8'))
    pmats = {m['asset']: m for m in prov['materials'].values()}
    for aid, role, variant, kind, regions, _ in F.REUSE_BUILDINGS:
        m = pmats[aid]
        files = {}
        for ch, f in m['files'].items():
            if sha256(ROOT / f['path']) != f['sha256']:
                raise ValueError('hash-locked file changed: ' + f['path'])
            files[ch] = {'path': f['path'], 'source_url': f['source_url'], 'md5': f.get('md5'), 'sha256': f['sha256'], 'bytes': f['bytes'],
                         'resolution': f['resolution'], 'format': Path(f['path']).suffix[1:], 'colorspace': f['color_space'],
                         'normal_convention': f.get('normal_convention')}
        assets[aid] = {'source': 'polyhaven', 'url': m['source'], 'license': 'CC0-1.0', 'license_url': 'https://polyhaven.com/license',
                       'author': m.get('authors', {}), 'tags': [], 'source_category': None, 'creation_method': 'scan (Poly Haven photogrammetry/photo)',
                       'description': None, 'tile_size_assumed': False, 'normal_gl_available': True, 'id': aid, 'kind': kind, 'role': role,
                       'variant': variant, 'region_hints': regions, 'note': 'reused read-only from data/assets/buildings (hash-locked v1, sha256 verified)',
                       'reused': 'data/assets/buildings/provenance.json', 'files': files, 'normal_convention': 'DirectX',
                       'tile_m': m['dimensions_m'][0], 'tile_size_m': m['dimensions_m']}
    lib3 = json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text(encoding='utf-8'))
    for aid, role, variant, kind, regions in F.REUSE_SURFACES_V3:
        a = lib3['assets'][aid]
        for ch, f in a['files'].items():
            if sha256(ROOT / f['path']) != f['sha256']:
                raise ValueError('surfaces_v3 file changed: ' + f['path'])
        assets[aid] = {**{k: a[k] for k in ('source', 'url', 'license', 'license_url', 'author', 'tags', 'source_category', 'creation_method',
                                             'tile_size_assumed', 'files', 'tile_m', 'tile_size_m')},
                       'description': a.get('description'), 'normal_gl_available': None, 'id': aid, 'kind': kind, 'role': role, 'variant': variant,
                       'region_hints': regions, 'note': 'reused read-only from surfaces_v3 (sha256 verified against library_v3.json)',
                       'reused': 'data/assets/surfaces_v3/library_v3.json', 'normal_convention': 'DirectX'}
    for aid, rec in assets.items():
        s = albedo_stats(ROOT / rec['files']['color']['path'])
        rec.update(s)
        rec['albedo_flags'] = flags_for(aid, rec['role'], rec['variant'], s, rec['files'])
        t = target_for(rec['role'], rec['variant'])
        rec['target_albedo'] = t
        rec['target_albedo_gain'] = round(t / s['mean_linear_luminance'], 3) if t else None
        rec['tint_carrier'] = aid in TINT_CARRIERS
        if rec['tint_carrier'] or (rec['role'] in NEUTRAL_ROLES and rec['albedo_flags'] and 'colour_cast' in ' '.join(rec['albedo_flags'])):
            m = np.array(s['mean_linear_rgb'])
            rec['neutralise_rgb_gain'] = [round(float(v), 3) for v in (m.mean() / m)]
        rec['usable_as'] = ('night_emission_atlas_only' if aid in NIGHT_BAKED else
                            'distant_context_facade_atlas' if aid.startswith('Facade01') or aid.startswith('Facade02') else
                            'curtain_wall_glazing_material' if aid.startswith('Facade') else 'tiling_pbr_material')
        print(aid, rec['role'], rec['mean_linear_rgb'], rec['albedo_flags'], flush=True)
    return assets, manifest


def resolve_all(library):
    matrix, resolved = {}, {}
    for region in ['global'] + REGIONS:
        matrix[region], resolved[region] = {}, {}
        for kind, roles in (('wall', WALL), ('roof', ROOF)):
            for role in roles:
                ids, how = R.resolve(library, region, '*', kind, role)
                matrix[region][f'{kind}:{role}'] = how
                resolved[region][f'{kind}:{role}'] = ids
    return matrix, resolved


FONT = None


def _font(size, bold=False):
    try:
        return ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf', size)
    except OSError:
        return ImageFont.load_default()


_THUMBS = {}


def thumb(assets, aid, size):
    key = (aid, size)
    if key not in _THUMBS:
        im = Image.open(ROOT / assets[aid]['files']['color']['path']).convert('RGB')
        w, h = im.size
        c = min(w, h) // 2  # centre half crop: shows pattern scale without full-tile repetition
        _THUMBS[key] = im.crop((w // 2 - c // 2, h // 2 - c // 2, w // 2 + c // 2, h // 2 + c // 2)).resize((size, size), Image.LANCZOS)
    return _THUMBS[key]


def contact_sheet(library, resolved, matrix, path):
    assets = library['assets']
    T, S, pad, lab, left = 150, 46, 8, 34, 190
    cols = max(len(WALL), len(ROOF))
    cellh = T + S + lab + 6
    W = left + cols * (T + pad) + 10
    blocks = ['global'] + REGIONS
    H = 60 + len(blocks) * (2 * cellh + 40) + 2 * (T + 60)
    sheet = Image.new('RGB', (W, H), (22, 23, 25))
    d = ImageDraw.Draw(sheet)
    f, fb, fh = _font(12), _font(14, True), _font(20, True)
    d.text((10, 10), 'TruthTracks regional building material library v1 - albedo (sRGB as authored, centre crop). Big tile = first choice; strip = alternates.',
           fill=(235, 235, 235), font=fb)
    d.text((10, 32), 'Label colours: green = region-specific list, amber = inherited from parent region, grey = global default.  ! = albedo flag, P = proxy.',
           fill=(170, 170, 170), font=f)
    y = 60
    for region in blocks:
        prior = library['priors'].get(region, {})
        d.rectangle((0, y, W, y + 30), fill=(40, 44, 52))
        top = prior.get('house') or prior.get('*') or {}
        summary = ', '.join(f'{k} {v:.0%}' for k, v in sorted(top.get('wall', {}).items(), key=lambda kv: -kv[1])[:4])
        d.text((10, y + 6), region, fill=(255, 210, 120), font=fh)
        d.text((330, y + 9), ('house walls: ' + summary) if summary else '', fill=(190, 200, 215), font=f)
        y += 40
        for kind, roles in (('wall', WALL), ('roof', ROOF)):
            d.text((10, y + T // 2 - 8), kind.upper() + 'S', fill=(200, 200, 200), font=fb)
            x = left
            for role in roles:
                key = f'{kind}:{role}'
                ids, how = resolved[region][key], matrix[region][key]
                sheet.paste(thumb(assets, ids[0], T), (x, y))
                for j, alt in enumerate(ids[1:4]):
                    sheet.paste(thumb(assets, alt, S), (x + j * (S + 6), y + T + 2))
                col = (130, 220, 140) if how == 'region' else (160, 160, 160) if how.endswith('global') or 'global' in how else (240, 190, 90)
                a = assets[ids[0]]
                mark = ('!' if a['albedo_flags'] else '') + ('P' if 'PROXY' in a['note'] else '')
                d.text((x, y + T + S + 4), f'{role} {mark}', fill=col, font=fb)
                d.text((x, y + T + S + 20), f"{ids[0][:22]} {a['tile_m']:.1f}m", fill=(205, 205, 205), font=f)
                x += T + pad
            y += cellh
        y += 4
    d.rectangle((0, y, W, y + 30), fill=(40, 44, 52))
    d.text((10, y + 6), 'facade atlases (ambientCG Facade*) + window/shopfront extras', fill=(255, 210, 120), font=fh)
    y += 40
    extras = [a for a, r in assets.items() if r['kind'] in ('facade_atlas', 'window', 'overlay')]
    x = 10
    for aid in extras:
        if x + T > W:
            x, y = 10, y + T + 40
        sheet.paste(thumb(assets, aid, T), (x, y))
        d.text((x, y + T + 2), aid[:22], fill=(220, 220, 220), font=f)
        d.text((x, y + T + 16), assets[aid]['usable_as'][:24], fill=(160, 190, 230), font=f)
        x += T + pad
    sheet = sheet.crop((0, 0, W, y + T + 40))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)


def write_attribution(assets):
    lines = ['# Building material library v1 (buildings_v2) - attribution', '',
             'All textures below are released under **CC0 1.0** (public domain dedication); attribution is not legally required but is given here.',
             'No CC-BY, ShareAlike or Google-derived content is included.',
             '- Poly Haven: https://polyhaven.com/license', '- ambientCG: https://docs.ambientcg.com/license/ (created by Lennart Demes)', '',
             'Entries marked *reused* are existing hash-locked files referenced in place (data/assets/buildings, data/assets/surfaces_v3); they were not copied or modified.', '',
             '| asset | kind / role / variant | source | authors | url |', '|---|---|---|---|---|']
    for aid, r in sorted(assets.items(), key=lambda kv: (kv[1]['kind'], kv[1]['role'], kv[0])):
        lines.append(f"| {aid}{' *reused*' if r['reused'] else ''} | {r['kind']} / {r['role']} / {r['variant']} | {r['source']} | {', '.join(r['author'])} | {r['url']} |")
    (OUT / 'ATTRIBUTION.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plan_note(library, matrix, manifest):
    return {
        'schema': 'truthtracks.building_material_v2_plan.v1', 'generated_utc': datetime.now(timezone.utc).isoformat(),
        'library': 'data/assets/buildings_v2/library_v1.json', 'resolver': 'tools/building_library_v2.py',
        'fetch': 'tools/fetch_building_library_v2.py', 'builder': 'tools/build_building_library_v2.py',
        'contact_sheet': 'reports/screenshots/progress/building_library_v2.png',
        'summary': ('Region x use x role CC0 PBR palette resolved in Python at prep time into per-building material_v2 records '
                    '(asset, texture paths, tile_m, albedo gain, tint + tint confidence, seed, window style). Native side: new opt-in '
                    'material parents per role that take textures/tint per building; the v1 wall/roof path stays untouched and authoritative unless v2 is declared.'),
        'python_integration': {
            'step': 'New opt-in prep step tools/prepare_building_materials_v2.py (to be written), mirroring bind_surface_classes_v3 / prepare_building_roofs.',
            'order': 'After prepare_building_walls / prepare_building_roofs (which assert untouched geometry); before urban_canopy / pedestrian_surfaces / ground_albedo, exactly like the roof step.',
            'region': 'region_for(scene origin lat, lon, country_code) once per scene (country from prepared OSM admin data or a reverse-geocode cache); per-building promotion to north_america_downtown via regional_context().',
            'per_building_output': {
                'facade_detail.material_v2': 'select(...)["wall"] + ["windows"]: role, role_status (mapped|regional_prior|unsupported_tag_then_regional_prior), asset, files, tile_m, albedo_gain, tint_linear, tint_status, tint_confidence, seed, window style.',
                'roof_detail.material_v2': 'select(...)["roof"]: role, asset, shape (+shape_status), overlay (solar), tint, seed.',
                'context rows': 'Same record keyed by retained mapped source id (as wall_appearance does) so core and context buildings agree.',
            },
            'declaration': 'Top-level scene["building_material_v2"] = {schema_version, model, library file + sha256, resolver sha256, region, recipe_sha256}; written into a fresh output folder; parent scene never edited in place.',
            'precedence': 'Mapped OSM tags > regional prior. v1 wall_appearance/roof_appearance fields are preserved; when both exist, native v2 consumer is used only if building_material_v2 is declared and its catalog verifies.',
            'determinism': 'All choices hash(building id, channel) like building_archetypes._unit; adding assets to the END of a palette list keeps earlier picks stable only for list-position weights, so treat library edits as a new library version.',
        },
        'native_integration': {
            'materials': 'New parents /Game/Buildings/MaterialV2/M_WallV2 and M_RoofV2 (one per kind, role selected by texture set, not per-role shader logic), params: BaseColor/Normal/ORM/Height textures, TileM, AlbedoGain, Tint (linear), TintConfidence, NeutraliseGain, Seed, ContextFacade, NightFactor; opaque, DefaultLit, single-sided; Normal DX imported with flip-green off (all files are DirectX except beige_wall_002 = OpenGL, flagged).',
            'textures': 'Import to /Game/Buildings/MaterialV2/Textures/T_<asset>_<map> (new folder), sRGB only for color/emission; pack AO/rough/metal into ORM at import.',
            'core_buildings': 'Per-building MID of M_WallV2/M_RoofV2 with that building\'s texture set + tint (hundreds of MIDs is fine at core scale). Openings keep coming from facade_detail edges; window kit modules get frame_srgb, covering (blinds/curtains via existing WindowBlind + Fabric019), security_grille and shopfront (ground-floor shutter textures) from material_v2.windows.',
            'context_buildings': 'Thousands of buildings: use per-kind Texture2DArray (one slice per asset, 2k, BC1/BC5) and pass slice index + tint through vertex colour / UV2 so all context walls share 1-2 materials. Windows on context walls stay a procedural shader grid on the existing UV1 bay/storey coordinates with per-building seed (lit fraction, blind level, frame colour), plus ambientCG Facade018A-020A as distant tower atlases.',
            'readback': 'New FTruthBuildingMaterialV2 (new files TruthBuildingMaterialV2.cpp/.h) mirroring TruthRoofSurface: verify catalog sha, MID parent, params, record bindings in the run manifest. No change to TruthWallAppearance/TruthRoofSurface.',
        },
        'window_variety_recommendation': {
            'evaluation': {
                'Facade001/003/005': 'Reflective glass panel grids, no frames/interiors baked: usable as curtain-wall glazing material (glass_curtain role). 003 has warm lit panels baked into albedo -> night only.',
                'Facade009/012/014': 'Albedo is black with lit windows baked in (night photo look) -> NOT usable as daytime albedo; usable only as emission/lit-window masks.',
                'Facade018A/019A/020A': 'Daytime 13 m tower modules with punched windows baked (about 4 storeys per tile): usable only as far-LOD atlases for highrise context where geometry has no openings; they conflict with real openings on core buildings (double windows) and fix storey height.',
                'Poly Haven': 'No CC0 facade-with-windows scans; walls are plain materials (good - openings come from geometry).',
            },
            'approach': ['Core: keep geometric openings from facade_detail; vary frames/mullions/coverings/grilles/shutters per building seed from window_styles[region].',
                         'Context: procedural window grid in the wall shader on UV1 (bay/storey) with per-building seed: glass reflectance with sky-cubemap lookup, random blind height, curtain tint, night lit fraction; ground floor shopfront band where windows.ground_floor_shopfront.',
                         'Shopfronts: ground-floor band uses painted/rusty roller-shutter textures (closed) or a large-glass bay (open) chosen by seed; South Asia / Latin America / MENA probabilities are high for mixed-use.',
                         'Curtains/blinds: Fabric019 tinted per building on existing WindowBlind / RoomShell modules.',
                         'Glass: no texture - PBR glass (rough 0.05-0.1) with per-region glass_tint_srgb; dirt via low-frequency noise.'],
        },
        'osm_tags': {
            'building=*': 'use_for(): house/apartments/commercial/highrise/industrial/outbuilding (height>=30 m or levels>=10 -> highrise); selects priors + per-use palette lists.',
            'building:material': 'wall role (+variant hint: sandstone/limestone/granite/coral/cmu/bamboo/painted); unsupported values fall back to regional prior with status recorded.',
            'roof:material': 'roof role (roof_tiles/clay->clay_tile, concrete->concrete_tile or painted deck if flat, asphalt->shingle or membrane if flat, eternit/asbestos->fibre-cement corrugated, metal/tin->corrugated, thatch/reed/straw, grass/plants->green roof, gravel->ballast, glass kept on v1 glass role).',
            'roof:shape': 'flat/skillion -> roof_flat prior table; others pitched; missing -> regional pitched_probability.',
            'building:colour': 'Wall tint, tint_confidence 1.0 (palette tints 0.25-0.6). Tint carriers (neutral white/grey scans) take colour fully; patterned scans only nudge.',
            'roof:colour': 'Roof tint likewise; also disambiguates grey vs terracotta tiles visually.',
            'building:levels': 'highrise detection + storey height for the window grid; height wins when inconsistent.',
            'generator:source=solar / roof:material=solar_panels': 'SolarPanel003 overlay on roof.',
        },
        'avoid_hash_locked': ['data/assets/buildings/*.json (archetype_palette_v1, provenance, wall_appearance_materials_v1, roof_surface_materials_v1, roof texture stats/inputs, original_*_code)',
                              'data/assets/buildings/<asset>/ textures (referenced read-only by sha256)', 'data/assets/surfaces_v3/* (referenced read-only)',
                              'tools/building_archetypes.py', 'tools/building_wall_appearance.py', 'tools/prepare_building_walls.py', 'tools/roof_surface_appearance.py',
                              'tools/roof_surface_materials.py', 'tools/author_roof_surface_materials.py', 'tools/audit_roof_surface_materials.py',
                              'tools/prepare_building_roofs.py', 'tools/roof_surface_replay.py', 'data/schemas/building_archetype_v1.schema.json',
                              'Content/Buildings/WallAppearanceV1/', 'Content/Buildings/RoofSurfaceV1/', 'Content/Buildings/Materials/', 'Content/Buildings/Kit/',
                              'Source/TruthTracks/TruthWallAppearance.*', 'Source/TruthTracks/TruthRoofSurface.*', 'Source/TruthTracks/TruthBuildings.cpp (only additive hook later, with approval)'],
        'known_gaps': ['No CC0 asphalt-shingle scan on Poly Haven/ambientCG: asphalt_shingle uses square-tab slate proxies (RoofingTiles003, roof_slates_03) tinted dark + bitumen granule roughness. Candidate to author procedurally or source CC0 elsewhere.',
                       'No CC0 green-roof/sedum scan: reuses surfaces_v3 Moss001/Grass004/sparse_grass.',
                       'No CC0 white single-ply membrane scan: Concrete034 smooth light concrete as proxy.',
                       'Standing-seam metal (zinc/copper) maps to corrugated; vinyl siding maps to painted wood siding; ACM panels map to painted metal.',
                       'Glass curtain wall textures carry a fixed mullion grid (tile size assumed 9 m for Facade001/003/005).',
                       'Regional priors are hand-authored visual priors (not measured building-stock statistics); calibrate later against Overture/OSM tag frequencies per region.'],
        'budget': {'download_bytes': manifest['download_bytes'], 'budget_bytes': manifest['budget_bytes'],
                   'new_bytes_on_disk': sum(f['bytes'] for f in manifest['files'])},
        'coverage_matrix': matrix,
    }


def main():
    assets, manifest = build_assets()
    used = {a for reg in PALETTE.values() for u in reg.values() for l in u.values() for a in l}
    missing = used - set(assets)
    if missing:
        raise ValueError('palette references unknown assets ' + str(sorted(missing)))
    for k in [f'wall:{r}' for r in WALL] + [f'roof:{r}' for r in ROOF]:
        if k not in PALETTE['global']['*']:
            raise ValueError('global default lacks ' + k)
    role_index = {}
    for reg in PALETTE.values():
        for u in reg.values():
            for key, ids in u.items():
                for a in ids:
                    role_index.setdefault(key, [])
                    if a not in role_index[key]:
                        role_index[key].append(a)
    library = {
        'schema': 'truthtracks.building_material_library.v1', 'id': 'truthtracks_building_materials_regional_v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'notes': ['All assets CC0-1.0 (Poly Haven, ambientCG). Paths are project-relative, forward slashes.',
                  'files keys: color (sRGB), normal (DirectX unless normal_convention says OpenGL), roughness, ao, height, optional metalness/emission/opacity.',
                  'mean_linear_rgb = mean of sRGB-decoded colour pixels (appearance statistic, not measured albedo). warmth_r_over_b = mean R / mean B.',
                  'target_albedo = suggested linear luminance of the real surface (generic ranges); target_albedo_gain = target / measured mean luminance.',
                  'albedo_flags: baked_shadow_or_deep_occlusion (dark fraction > 6%), very_high_contrast, macro_nonuniform_lighting_or_tint, baked_interior_lighting_night_only.',
                  'tint_carrier = near-neutral light scan that can take a building/palette colour fully (apply neutralise_rgb_gain first).',
                  "palette[region][use|'*']['wall:<role>'|'roof:<role>'] = ordered asset ids; see fallback for resolution.",
                  'Reused assets are referenced in place (hash-locked v1 buildings, surfaces_v3) and were sha256-verified at build time.'],
        'regions': REGIONS, 'uses': list(R.USES), 'wall_roles': WALL, 'roof_roles': ROOF,
        'assets': assets, 'palette': PALETTE, 'role_index': role_index,
        'fallback': {'region': REGION_PARENT, 'role': ROLE_FALLBACK, 'default_region': 'global',
                     'resolution_order': "palette[region][use][kind:role] -> palette[region]['*'] -> parent regions -> global -> repeat with fallback.role"},
        'priors': PRIORS, 'tints': TINTS, 'window_styles': WINDOW_STYLES,
        'region_function': {'module': 'tools/building_library_v2.py', 'function': 'region_for(lat, lon, country_code=None, urban_core=None)',
                            'limits': R.__doc__.split('REGION LIMITS')[1].strip()},
    }
    matrix, resolved = resolve_all(library)
    library['resolved'], library['resolved_source'] = resolved, matrix
    (OUT / 'library_v1.json').write_text(json.dumps(library, indent=1), encoding='utf-8')
    write_attribution(assets)
    contact_sheet(library, resolved, matrix, ROOT / 'reports/screenshots/progress/building_library_v2.png')
    (ROOT / 'reports/building_material_v2_plan.json').write_text(json.dumps(plan_note(library, matrix, manifest), indent=1), encoding='utf-8')
    print('assets', len(assets), 'flags', sum(1 for a in assets.values() if a['albedo_flags']))


if __name__ == '__main__':
    main()
