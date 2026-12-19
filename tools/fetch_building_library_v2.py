"""Acquire the regional building material library v1 (CC0 PBR wall / roof / window sets).

Writes ONLY into data/assets/buildings_v2/ (new folder).  Nothing under data/assets/buildings/,
data/assets/surfaces_v3/, Content/ or Source/ is modified: a few existing hash-locked textures are
reused IN PLACE after their sha256 is re-verified against the locked provenance files.

Sources (CC0 only):
  Poly Haven  - per-file md5 + size from api.polyhaven.com/files (verified before writing).
  ambientCG   - zip size from the v2 full_json API (verified), sha256 recorded after download.
Host allowlist, https only, redirect target re-checked, 3 GiB download budget, provenance manifest.

Usage:  .venv\\Scripts\\python.exe tools\\fetch_building_library_v2.py plan|fetch
Then:   .venv\\Scripts\\python.exe tools\\build_building_library_v2.py
"""
import hashlib
import io
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/assets/buildings_v2'
CACHE = OUT / '_api_cache'
V3_ACG_CACHE = ROOT / 'data/assets/surfaces_v3/_api_cache/ambientcg_materials.json'  # read-only reuse
UA = {'User-Agent': 'TruthTracks/0.4 CC0 building material library preparation'}
ALLOWED_HOSTS = {'api.polyhaven.com', 'dl.polyhaven.org', 'ambientcg.com',
                 'acg-download.struffelproductions.com'}
BUDGET_BYTES = 3 * 1024 ** 3          # hard ceiling on new download bytes (task budget <= 3 GB)
MAX_ZIP_MEMBER = 200 * 1024 ** 2

# kind: wall | roof | window | facade_atlas | overlay
# (source, id, kind, role, variant, region hints, note)
SELECTION = [
    # ---------------------------------------------------------------- WALL: brick
    ('polyhaven', 'red_bricks_04', 'wall', 'brick', 'red_uneven', ['western_europe', 'nordic_arctic', 'latin_america', 'south_asia'], 'red baked bricks, clean mortar'),
    ('polyhaven', 'large_red_bricks', 'wall', 'brick', 'red_clean', ['north_america_suburban', 'north_america_downtown', 'western_europe'], 'large clean red brick'),
    ('polyhaven', 'brick_wall_02', 'wall', 'brick', 'red_sooty', ['north_america_downtown', 'western_europe'], 'soot-darkened red brick (old industrial/downtown)'),
    ('ambientcg', 'Bricks101', 'wall', 'brick', 'red_modern', ['north_america_downtown', 'east_asia', 'western_europe'], 'photogrammetry; clean modern city red brick'),
    ('ambientcg', 'Bricks086', 'wall', 'brick', 'orange_exposed', ['latin_america', 'south_asia', 'sub_saharan_africa', 'middle_east_north_africa'], 'photogrammetry; orange-red exposed fired brick'),
    ('ambientcg', 'Bricks052', 'wall', 'brick', 'red_industrial', ['north_america_downtown', 'north_america_suburban'], 'photogrammetry; industrial red brick'),
    ('polyhaven', 'yellow_brick', 'wall', 'brick', 'yellow_clean', ['western_europe', 'nordic_arctic', 'north_america_suburban'], 'yellow brick, neat mortar'),
    ('polyhaven', 'yellow_bricks', 'wall', 'brick', 'yellow_london_stock', ['western_europe'], 'yellowed/dirty stock brick (London stock proxy)'),
    ('ambientcg', 'Bricks075A', 'wall', 'brick', 'beige_yellow', ['western_europe', 'nordic_arctic'], 'photogrammetry; beige-yellow brick'),
    ('ambientcg', 'Bricks072', 'wall', 'brick', 'yellow_modern', ['north_america_suburban', 'nordic_arctic', 'east_asia'], 'photogrammetry; modern yellow brick'),
    ('polyhaven', 'whitewashed_brick', 'wall', 'brick', 'white_painted_weathered', ['mediterranean_europe', 'north_america_suburban', 'latin_america'], 'whitewash over brick, chipped'),
    ('polyhaven', 'white_bricks', 'wall', 'brick', 'white_painted_peeling', ['latin_america', 'western_europe'], 'white paint peeling to red brick'),
    ('ambientcg', 'PaintedBricks004', 'wall', 'brick', 'white_painted_clean', ['north_america_suburban', 'western_europe', 'nordic_arctic'], 'clean smooth white-painted brick'),
    ('ambientcg', 'Bricks034', 'wall', 'brick', 'dark_grey_modern', ['nordic_arctic', 'western_europe'], 'dark grey/charcoal modern brick (NL/DK/nordic)'),
    # ---------------------------------------------------------------- WALL: stucco / plaster / render
    ('polyhaven', 'white_stucco', 'wall', 'stucco', 'white', ['mediterranean_europe', 'middle_east_north_africa', 'latin_america', 'north_america_suburban'], 'fine-grain warm off-white stucco'),
    ('ambientcg', 'Plaster001', 'wall', 'stucco', 'white_modern', ['global', 'north_america_suburban', 'mediterranean_europe'], 'clean matte modern exterior stucco'),
    ('ambientcg', 'PaintedPlaster017', 'wall', 'stucco', 'white_painted', ['western_europe', 'east_asia', 'south_asia'], 'photogrammetry; white painted plaster'),
    ('polyhaven', 'white_plaster_02', 'wall', 'stucco', 'white_smooth', ['global'], 'smooth flat white plaster (tint carrier)'),
    ('polyhaven', 'beige_wall_002', 'wall', 'stucco', 'beige_urban', ['western_europe', 'mediterranean_europe', 'middle_east_north_africa'], 'beige painted granular render'),
    ('polyhaven', 'yellow_plaster', 'wall', 'stucco', 'ochre', ['mediterranean_europe', 'latin_america'], 'warm ochre worn plaster'),
    ('ambientcg', 'PaintedPlaster004', 'wall', 'stucco', 'ochre_clean', ['mediterranean_europe', 'western_europe'], 'clean yellow painted plaster'),
    ('ambientcg', 'PaintedPlaster018', 'wall', 'stucco', 'ochre_damaged', ['latin_america', 'south_asia', 'mediterranean_europe'], 'photogrammetry; damaged yellow paint'),
    ('polyhaven', 'red_plaster_weathered', 'wall', 'stucco', 'terracotta_red', ['mediterranean_europe', 'latin_america'], 'weathered red/terracotta render'),
    ('polyhaven', 'blue_plaster_weathered', 'wall', 'stucco', 'pastel_blue', ['latin_america', 'mediterranean_europe'], 'weathered blue paint on render'),
    ('ambientcg', 'PaintedPlaster003', 'wall', 'stucco', 'pastel_green', ['latin_america', 'south_asia'], 'scratched green painted plaster'),
    ('ambientcg', 'PaintedPlaster005', 'wall', 'stucco', 'pastel_orange', ['latin_america', 'mediterranean_europe', 'sub_saharan_africa'], 'orange paint, bumps + cracks'),
    ('polyhaven', 'plastered_wall_02', 'wall', 'stucco', 'grey_render', ['south_asia', 'middle_east_north_africa', 'sub_saharan_africa', 'east_asia'], 'flat grey cement render'),
    ('polyhaven', 'plaster_grey_04', 'wall', 'stucco', 'grey_even', ['western_europe', 'nordic_arctic', 'east_asia'], 'even grey plaster'),
    ('ambientcg', 'PaintedPlaster006', 'wall', 'stucco', 'painted_concrete_patchy', ['south_asia', 'sub_saharan_africa', 'latin_america'], 'photogrammetry; patchy repainted facade'),
    # ---------------------------------------------------------------- WALL: painted wood siding / boards
    ('ambientcg', 'WoodSiding009', 'wall', 'wood_siding', 'clapboard_house', ['north_america_suburban'], 'photogrammetry; house lap siding'),
    ('polyhaven', 'white_planks_clean', 'wall', 'wood_siding', 'white_painted_boards', ['nordic_arctic', 'north_america_suburban'], 'clean white painted boards (tint carrier)'),
    ('polyhaven', 'weathered_plank_siding', 'wall', 'wood_siding', 'dark_weathered', ['nordic_arctic', 'north_america_suburban'], 'dark brown weathered plank siding'),
    ('polyhaven', 'brown_planks_04', 'wall', 'wood_siding', 'clapboard_untreated', ['north_america_suburban', 'nordic_arctic'], 'overlapping clapboard, untreated'),
    ('ambientcg', 'WoodSiding011', 'wall', 'wood_siding', 'cedar_shingle_siding', ['north_america_suburban'], 'weathered wood shingle siding (New England)'),
    ('ambientcg', 'PaintedWood009C', 'wall', 'wood_siding', 'beige_painted', ['north_america_suburban', 'nordic_arctic'], 'clean beige painted wood'),
    ('ambientcg', 'PaintedWood008A', 'wall', 'wood_siding', 'light_blue_painted', ['nordic_arctic'], 'light blue painted wood'),
    ('ambientcg', 'Planks014', 'wall', 'wood_siding', 'falu_red_rough', ['nordic_arctic'], 'dark red-orange rough nailed planks (falu-red proxy)'),
    ('polyhaven', 'japanese_cedar_planks', 'wall', 'wood_siding', 'japanese_cedar', ['east_asia'], 'vertical cedar boards'),
    ('polyhaven', 'bamboo_wall', 'wall', 'wood_siding', 'bamboo', ['south_asia', 'sub_saharan_africa'], 'vertical bamboo culms (rural tropical)'),
    # ---------------------------------------------------------------- WALL: concrete
    ('polyhaven', 'concrete_panels', 'wall', 'concrete', 'stamped_panels_8m', ['east_asia', 'western_europe', 'nordic_arctic'], '8 m stamped panel concrete (prefab blocks)'),
    ('polyhaven', 'precast_concrete_wall', 'wall', 'concrete', 'precast_pattern', ['north_america_downtown', 'east_asia'], 'precast panel, stamped rectangles'),
    ('polyhaven', 'concrete_slab_wall', 'wall', 'concrete', 'slab_horizontal_joints', ['western_europe', 'east_asia', 'middle_east_north_africa'], 'slab wall with horizontal joints'),
    ('polyhaven', 't_concrete_wall_002', 'wall', 'concrete', 'grooved_block', ['north_america_downtown', 'western_europe'], 'grooved concrete brick grid'),
    ('polyhaven', 'concrete_wall_008', 'wall', 'concrete', 'raw_weathered', ['global'], 'raw weathered cast concrete with bolt holes'),
    ('polyhaven', 'concrete', 'wall', 'concrete', 'raw_dirty_4m', ['global', 'south_asia', 'latin_america'], 'large raw dirty concrete (4 m)'),
    ('ambientcg', 'Concrete046', 'wall', 'concrete', 'smooth_white', ['north_america_downtown', 'east_asia', 'western_europe'], 'smooth white architectural concrete'),
    ('ambientcg', 'Concrete045', 'wall', 'concrete', 'industrial_pattern', ['north_america_downtown', 'east_asia'], 'photogrammetry; modern industrial patterned concrete'),
    ('polyhaven', 'concrete_block_wall', 'wall', 'concrete', 'cmu_block', ['latin_america', 'sub_saharan_africa', 'north_america_suburban', 'middle_east_north_africa'], 'concrete masonry unit (cinder block)'),
    ('polyhaven', 'exterior_wall_cladding_03', 'wall', 'concrete', 'painted_grooved_cladding', ['east_asia', 'western_europe'], 'beige painted concrete cladding, horizontal grooves'),
    # ---------------------------------------------------------------- WALL: stone
    ('polyhaven', 'sandstone_blocks_04', 'wall', 'stone', 'sandstone_beige', ['middle_east_north_africa', 'western_europe', 'mediterranean_europe'], 'beige sandstone ashlar'),
    ('polyhaven', 'large_sandstone_blocks', 'wall', 'stone', 'sandstone_grey_large', ['western_europe', 'north_america_downtown'], 'large grey sandstone blocks'),
    ('polyhaven', 'red_sandstone_wall', 'wall', 'stone', 'sandstone_red', ['south_asia', 'north_america_downtown', 'western_europe'], 'red sandstone (Rajasthan / brownstone proxy)'),
    ('polyhaven', 'white_sandstone_bricks', 'wall', 'stone', 'sandstone_white', ['middle_east_north_africa', 'mediterranean_europe'], 'white sandstone with crumbling plaster'),
    ('polyhaven', 'medieval_blocks_05', 'wall', 'stone', 'limestone_rough', ['western_europe', 'mediterranean_europe'], 'chiselled limestone blocks'),
    ('polyhaven', 'stone_tile_wall', 'wall', 'stone', 'limestone_cladding', ['north_america_downtown', 'western_europe', 'middle_east_north_africa'], 'light-grey hewn stone cladding'),
    ('ambientcg', 'Bricks099', 'wall', 'stone', 'limestone_beige_old', ['mediterranean_europe', 'middle_east_north_africa'], 'photogrammetry; beige old stone wall'),
    ('polyhaven', 'granite_wall', 'wall', 'stone', 'granite_blocks', ['nordic_arctic', 'western_europe'], 'rough-hewn granite blocks'),
    ('polyhaven', 'japanese_stone_wall', 'wall', 'stone', 'granite_east_asia', ['east_asia'], 'granite retaining-wall stonework'),
    ('polyhaven', 'stone_wall', 'wall', 'stone', 'rubble_rural', ['mediterranean_europe', 'western_europe', 'south_asia', 'latin_america'], 'rough rubble stone'),
    ('polyhaven', 'coral_stone_wall', 'wall', 'stone', 'coral_stone', ['sub_saharan_africa', 'middle_east_north_africa'], 'coral rag stone (Swahili coast / Gulf)'),
    # ---------------------------------------------------------------- WALL + ROOF: corrugated metal
    ('polyhaven', 'corrugated_iron_02', 'wall', 'metal_corrugated', 'galvanized', ['global'], 'galvanized corrugated sheet; also roof'),
    ('polyhaven', 'corrugated_iron', 'wall', 'metal_corrugated', 'galvanized_rust_spots', ['sub_saharan_africa', 'south_asia', 'latin_america'], 'galvanized, subtle rust; also roof'),
    ('polyhaven', 'rusty_corrugated_iron', 'wall', 'metal_corrugated', 'rusty', ['sub_saharan_africa', 'south_asia', 'latin_america'], 'heavily rusted corrugated iron; also roof'),
    ('polyhaven', 'worn_corrugated_iron', 'wall', 'metal_corrugated', 'painted_worn', ['latin_america', 'sub_saharan_africa'], 'peeling paint on corrugated iron'),
    ('polyhaven', 'box_profile_metal_sheet', 'wall', 'metal_corrugated', 'box_profile_red', ['north_america_suburban', 'western_europe', 'nordic_arctic'], 'red painted box-profile cladding'),
    ('ambientcg', 'CorrugatedSteel005', 'wall', 'metal_corrugated', 'painted_bare', ['global'], 'bare/painted corrugated steel'),
    ('ambientcg', 'CorrugatedSteel007A', 'wall', 'metal_corrugated', 'painted_blue_rust', ['east_asia', 'south_asia', 'latin_america'], 'blue painted with rust'),
    ('ambientcg', 'CorrugatedSteel003', 'wall', 'metal_corrugated', 'painted_white', ['north_america_suburban', 'nordic_arctic', 'east_asia'], 'white painted, scuffed'),
    ('ambientcg', 'CorrugatedSteel002', 'roof', 'metal_corrugated', 'painted_red', ['sub_saharan_africa', 'latin_america', 'nordic_arctic', 'south_asia'], 'red painted corrugated (common roof colour)'),
    ('ambientcg', 'CorrugatedSteel006A', 'roof', 'metal_corrugated', 'painted_green_rust', ['sub_saharan_africa', 'south_asia'], 'green painted with rust'),
    ('polyhaven', 'asbestos_sheet', 'roof', 'metal_corrugated', 'fibre_cement_corrugated', ['south_asia', 'sub_saharan_africa', 'east_asia', 'latin_america'], 'corrugated fibre-cement sheet (eternit/AC sheet)'),
    # ---------------------------------------------------------------- WALL: glass curtain (also facade-atlas evaluation)
    ('ambientcg', 'Facade001', 'facade_atlas', 'glass_curtain', 'reflective_grid_a', ['north_america_downtown', 'east_asia', 'middle_east_north_africa'], 'reflective glass curtain wall atlas'),
    ('ambientcg', 'Facade003', 'facade_atlas', 'glass_curtain', 'reflective_grid_b', ['north_america_downtown', 'east_asia'], 'reflective glass curtain wall atlas'),
    ('ambientcg', 'Facade005', 'facade_atlas', 'glass_curtain', 'reflective_grid_c', ['north_america_downtown', 'east_asia', 'middle_east_north_africa'], 'reflective glass curtain wall atlas'),
    ('ambientcg', 'Facade009', 'facade_atlas', 'glass_curtain', 'office_windows_night', ['north_america_downtown', 'east_asia'], 'window grid with night emission'),
    ('ambientcg', 'Facade012', 'facade_atlas', 'glass_curtain', 'skyscraper_windows_a', ['north_america_downtown', 'east_asia'], 'skyscraper window bands + emission'),
    ('ambientcg', 'Facade014', 'facade_atlas', 'glass_curtain', 'skyscraper_windows_b', ['north_america_downtown', 'east_asia', 'south_asia'], 'skyscraper punched windows + emission'),
    ('ambientcg', 'Facade018A', 'facade_atlas', 'glass_curtain', 'skyscraper_13m_a', ['north_america_downtown', 'east_asia', 'middle_east_north_africa'], '13 m skyscraper facade module'),
    ('ambientcg', 'Facade019A', 'facade_atlas', 'glass_curtain', 'skyscraper_13m_b', ['north_america_downtown', 'east_asia'], '13 m skyscraper facade module'),
    ('ambientcg', 'Facade020A', 'facade_atlas', 'glass_curtain', 'skyscraper_13m_c', ['north_america_downtown', 'east_asia', 'western_europe'], '13 m skyscraper facade module'),
    # ---------------------------------------------------------------- WALL: adobe / mud render / earth
    ('polyhaven', 'clay_plaster', 'wall', 'adobe', 'mud_render_brown', ['sub_saharan_africa', 'middle_east_north_africa', 'south_asia', 'latin_america'], 'cracked brown clay plaster'),
    ('polyhaven', 'clay_block_wall', 'wall', 'adobe', 'handmade_clay', ['sub_saharan_africa', 'middle_east_north_africa'], 'handmade lumpy clay wall'),
    ('polyhaven', 'patterned_clay_wall', 'wall', 'adobe', 'clay_stones', ['middle_east_north_africa', 'south_asia'], 'clay wall with embedded stones'),
    ('polyhaven', 'patterned_clay_plaster', 'wall', 'adobe', 'trowelled_beige', ['middle_east_north_africa', 'latin_america', 'mediterranean_europe'], 'hand-trowelled beige earth plaster'),
    ('polyhaven', 'yellow_plaster_02', 'wall', 'adobe', 'mud_over_timber', ['sub_saharan_africa', 'latin_america', 'south_asia'], 'cracked mud render over planks (wattle and daub)'),
    # ---------------------------------------------------------------- WALL: tile cladding
    ('ambientcg', 'Tiles025', 'wall', 'tile_cladding', 'white_clean', ['east_asia', 'south_asia'], 'clean white ceramic tile (CN/JP/KR mid-rise)'),
    ('ambientcg', 'Tiles010', 'wall', 'tile_cladding', 'white_subway', ['east_asia'], 'white subway tile'),
    ('ambientcg', 'Tiles049', 'wall', 'tile_cladding', 'beige_rough', ['east_asia', 'south_asia'], 'beige rough ceramic tile'),
    ('ambientcg', 'Tiles054', 'wall', 'tile_cladding', 'white_square_dirty', ['east_asia', 'south_asia', 'latin_america'], 'weathered white square tile'),
    ('polyhaven', 'rectangular_facade_tiles_02', 'wall', 'tile_cladding', 'concrete_rect_grid', ['east_asia', 'western_europe'], 'rectangular concrete facade tiles'),
    ('polyhaven', 'rectangular_facade_tiles', 'wall', 'tile_cladding', 'dark_rect_striated', ['east_asia', 'north_america_downtown'], 'dark striated facade tiles'),
    ('polyhaven', 'concrete_tile_facade', 'wall', 'tile_cladding', 'grooved_square', ['east_asia', 'western_europe'], 'grooved square concrete facade tiles'),
    ('polyhaven', 'exterior_wall_cladding_02', 'wall', 'tile_cladding', 'brick_slip_red_brown', ['east_asia'], 'satin red-brown brick-slip tiles (JP/KR/CN)'),
    ('polyhaven', 'exterior_wall_cladding', 'wall', 'tile_cladding', 'brick_slip_stone', ['east_asia'], 'narrow stone-like brick-slip cladding'),
    ('polyhaven', 'square_tiled_wall', 'wall', 'tile_cladding', 'banded_square', ['east_asia', 'south_asia'], 'banded brown/grey square tiles'),
    # ---------------------------------------------------------------- ROOF: asphalt shingle (PROXIES - no CC0 asphalt-shingle scan found)
    ('ambientcg', 'RoofingTiles003', 'roof', 'asphalt_shingle', 'square_tab_proxy', ['north_america_suburban'], 'PROXY: square-cut tabs; tint dark + bitumen granules'),
    ('polyhaven', 'roof_slates_03', 'roof', 'asphalt_shingle', 'even_tab_proxy', ['north_america_suburban'], 'PROXY: even slate rows; also slate role'),
    ('polyhaven', 'bitumen', 'roof', 'membrane_flat', 'bitumen_dark', ['global'], '20 m bitumen/tar roof; granule detail for shingle proxy'),
    ('ambientcg', 'WoodSiding013', 'roof', 'wood_shingle', 'cedar_shake', ['north_america_suburban', 'nordic_arctic'], 'weathered wood shingles 1.4 m'),
    # ---------------------------------------------------------------- ROOF: clay tile
    ('polyhaven', 'roof_09', 'roof', 'clay_tile', 'spanish_curved', ['mediterranean_europe', 'latin_america', 'middle_east_north_africa'], 'curved terracotta (Spanish/Roman) tiles'),
    ('polyhaven', 'clay_roof_tiles_02', 'roof', 'clay_tile', 'interlocking_terracotta', ['western_europe', 'mediterranean_europe', 'latin_america'], 'interlocking terracotta'),
    ('polyhaven', 'roof_tiles', 'roof', 'clay_tile', 'terracotta_weathered', ['mediterranean_europe', 'western_europe', 'south_asia'], 'weathered terracotta'),
    ('polyhaven', 'ceramic_roof_01', 'roof', 'clay_tile', 'glazed_orange_mossy', ['western_europe', 'east_asia'], 'glazed orange-red ceramic tile'),
    ('polyhaven', 'clay_roof_tiles', 'roof', 'clay_tile', 'rough_red_brown', ['latin_america', 'south_asia', 'sub_saharan_africa'], 'rough uneven reddish-brown clay'),
    ('polyhaven', 'clay_roof_tiles_03', 'roof', 'clay_tile', 'marseille_diamond', ['western_europe', 'south_asia', 'latin_america'], 'Marseille-pattern embossed terracotta'),
    ('ambientcg', 'RoofingTiles014A', 'roof', 'clay_tile', 'clean_terracotta_a', ['global', 'mediterranean_europe'], 'procedural clean terracotta'),
    ('ambientcg', 'RoofingTiles013A', 'roof', 'clay_tile', 'clean_terracotta_b', ['global', 'western_europe'], 'procedural clean terracotta'),
    ('ambientcg', 'RoofingTiles011A', 'roof', 'clay_tile', 'clean_terracotta_c', ['latin_america', 'mediterranean_europe'], 'procedural clean terracotta'),
    ('polyhaven', 'grey_roof_tiles', 'roof', 'clay_tile', 'grey_ceramic_east_asia', ['east_asia'], 'grey ceramic overlapping tiles (CN/KR/JP kawara proxy)'),
    ('ambientcg', 'RoofingTiles015A', 'roof', 'clay_tile', 'grey_clay', ['east_asia'], 'procedural grey clay tiles'),
    # ---------------------------------------------------------------- ROOF: concrete tile
    ('polyhaven', 'grey_roof_01', 'roof', 'concrete_tile', 'interlocking_dark_grey', ['western_europe', 'nordic_arctic', 'north_america_suburban'], '8 m interlocking dark-grey tiles'),
    ('ambientcg', 'RoofingTiles006', 'roof', 'concrete_tile', 'brown_modern', ['western_europe', 'north_america_suburban', 'latin_america'], 'clean brown modern tile'),
    ('ambientcg', 'RoofingTiles009', 'roof', 'concrete_tile', 'black_modern', ['nordic_arctic', 'western_europe', 'east_asia'], 'black modern tile'),
    ('ambientcg', 'RoofingTiles010', 'roof', 'concrete_tile', 'grey_white_modern', ['north_america_suburban', 'middle_east_north_africa'], 'grey/white modern tile'),
    ('ambientcg', 'RoofingTiles007', 'roof', 'concrete_tile', 'brown_dirty', ['latin_america', 'sub_saharan_africa'], 'dirty brown modern tile'),
    # ---------------------------------------------------------------- ROOF: slate
    ('polyhaven', 'grey_roof_tiles_02', 'roof', 'slate', 'grey_lichen', ['western_europe', 'nordic_arctic'], 'grey slate with lichen'),
    ('ambientcg', 'RoofingTiles001', 'roof', 'slate', 'old_city', ['western_europe', 'north_america_downtown'], 'old city slate'),
    ('polyhaven', 'red_slate_roof_tiles_01', 'roof', 'slate', 'red_slate_mossy', ['western_europe', 'nordic_arctic'], 'red slate, mossy'),
    # ---------------------------------------------------------------- ROOF: membrane / flat
    ('ambientcg', 'Concrete034', 'roof', 'membrane_flat', 'white_membrane_proxy', ['global', 'north_america_downtown', 'middle_east_north_africa'], 'PROXY: smooth light concrete for white TPO/cool roof'),
    ('polyhaven', 'concrete_floor_painted', 'roof', 'membrane_flat', 'painted_deck', ['south_asia', 'middle_east_north_africa', 'latin_america'], 'dark painted concrete deck (low priority; raw concrete preferred for RCC roofs)'),
    ('ambientcg', 'SolarPanel003', 'overlay', 'solar_panel', 'pv_module', ['global'], 'PV module overlay for flat/pitched roofs (roof:generator / solar tags)'),
    # ---------------------------------------------------------------- ROOF: thatch
    ('polyhaven', 'reed_roof_03', 'roof', 'thatch', 'reed_brown', ['western_europe', 'sub_saharan_africa'], 'reed thatch with moss'),
    ('polyhaven', 'reed_roof_04', 'roof', 'thatch', 'reed_dense', ['western_europe', 'sub_saharan_africa', 'south_asia'], 'dense reed thatch'),
    ('polyhaven', 'riet_01', 'roof', 'thatch', 'reed_grey_weathered', ['western_europe', 'nordic_arctic'], 'grey weathered reed thatch'),
    ('polyhaven', 'thatch_roof_angled', 'roof', 'thatch', 'straw_bundles', ['sub_saharan_africa', 'south_asia', 'latin_america'], 'straw bundle thatch (0.54 m tile)'),
    ('ambientcg', 'ThatchedRoof001A', 'roof', 'thatch', 'straw_brown_a', ['sub_saharan_africa', 'south_asia'], 'procedural straw thatch'),
    ('ambientcg', 'ThatchedRoof002A', 'roof', 'thatch', 'straw_brown_b', ['sub_saharan_africa', 'latin_america'], 'procedural straw thatch'),
    # ---------------------------------------------------------------- WINDOW / SHOPFRONT extras
    ('polyhaven', 'painted_metal_shutter', 'window', 'shopfront_shutter', 'painted_roller', ['global'], 'ground-floor roller shutter (closed shops)'),
    ('polyhaven', 'rusty_metal_shutter', 'window', 'shopfront_shutter', 'rusty_roller', ['south_asia', 'latin_america', 'sub_saharan_africa', 'middle_east_north_africa'], 'rusty roller shutter'),
    ('ambientcg', 'Fabric019', 'window', 'curtain_fabric', 'white_woven', ['global'], 'curtain/blind cloth for window interiors'),
]

# Existing hash-locked textures reused IN PLACE (read-only; sha256 verified against locked provenance).
REUSE_BUILDINGS = [  # (asset, role, variant, kind, regions, provenance material key)
    ('brick_wall_001', 'brick', 'red_v1', 'wall', ['global'], 'brick'),
    ('painted_plaster_wall', 'stucco', 'painted_v1', 'wall', ['global'], None),
    ('brown_planks_07', 'wood_siding', 'clapboard_brown_v1', 'wall', ['global'], None),
    ('factory_wall', 'metal_corrugated', 'factory_cladding_v1', 'wall', ['global'], None),
    ('roof_slates_02', 'slate', 'grey_v1', 'roof', ['global'], None),
]
REUSE_SURFACES_V3 = [  # (asset, role, variant, kind, regions)
    ('Grass004', 'green_roof', 'intensive_lawn', 'roof', ['global']),
    ('sparse_grass', 'green_roof', 'extensive_sparse', 'roof', ['middle_east_north_africa', 'mediterranean_europe']),
    ('Moss001', 'green_roof', 'sedum_moss_proxy', 'roof', ['global', 'nordic_arctic']),
    ('gravel_stones', 'membrane_flat', 'gravel_ballast', 'roof', ['global']),
]

PH_MAPS = {  # map -> (Poly Haven key, colorspace, (res, fmt))
    'albedo': ('Diffuse', 'sRGB', ('2k', 'jpg')), 'normal': ('nor_dx', 'linear', ('2k', 'jpg')),
    'roughness': ('Rough', 'linear', ('2k', 'jpg')), 'ao': ('AO', 'linear', ('2k', 'jpg')),
    'displacement': ('Displacement', 'linear', ('2k', 'png')), 'metalness': ('Metal', 'linear', ('2k', 'jpg'))}
ACG_SUFFIX = {'albedo': 'Color', 'normal': 'NormalDX', 'roughness': 'Roughness', 'ao': 'AmbientOcclusion',
              'displacement': 'Displacement', 'metalness': 'Metalness', 'emission': 'Emission', 'opacity': 'Opacity'}


def _check_host(url):
    p = urllib.parse.urlparse(url)
    if p.scheme != 'https' or p.hostname not in ALLOWED_HOSTS:
        raise ValueError('Host not allowlisted: ' + url)


def _get(url, timeout=120):
    _check_host(url)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        _check_host(r.geturl())  # also validates the redirect target
        return r.read()


def _cached_json(name, url):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        path.write_bytes(_get(url))
    return json.loads(path.read_text(encoding='utf-8'))


def _acg_catalog():
    if V3_ACG_CACHE.exists():  # identical API query already cached by the v3 ground library
        return json.loads(V3_ACG_CACHE.read_text(encoding='utf-8'))
    return _cached_json('ambientcg_materials.json',
                        'https://ambientcg.com/api/v2/full_json?type=Material&limit=3000&include=tagData,displayData,dimensionsData,downloadData')


def _ph_pick(files, key, res, fmt):
    for r, f in [(res, fmt), (res, 'png' if fmt == 'jpg' else 'jpg')]:
        node = files.get(key, {}).get(r, {}).get(f)
        if node:
            if not node['url'].startswith('https://dl.polyhaven.org/'):
                raise ValueError('unexpected Poly Haven asset host ' + node['url'])
            return r, f, node
    return res, fmt, None


def plan():
    acg = {a['assetId']: a for a in _acg_catalog()['foundAssets']}
    jobs, assets = [], []
    seen = set()
    for source, aid, kind, role, variant, regions, note in SELECTION:
        if aid in seen:
            raise ValueError('duplicate selection ' + aid)
        seen.add(aid)
        target = OUT / f'{source}_{aid}'
        entry = {'source': source, 'id': aid, 'kind': kind, 'role': role, 'variant': variant, 'region_hints': regions, 'note': note, 'dir': target}
        if source == 'polyhaven':
            entry['info'] = _cached_json(f'polyhaven_info_{aid}.json', 'https://api.polyhaven.com/info/' + aid)
            files = _cached_json(f'polyhaven_files_{aid}.json', 'https://api.polyhaven.com/files/' + aid)
            entry['normal_gl_available'] = 'nor_gl' in files
            for m, (key, cs, (res, fmt)) in PH_MAPS.items():
                convention = 'DirectX' if m == 'normal' else None
                r0, f0 = res, fmt
                res, fmt, f = _ph_pick(files, key, r0, f0)
                if f is None and m == 'normal':  # a few scans only publish the OpenGL normal
                    res, fmt, f = _ph_pick(files, 'nor_gl', r0, f0)
                    convention = 'OpenGL'
                if f is None:
                    entry.setdefault('missing_maps', []).append(m)
                    continue
                jobs.append({'kind': 'file', 'url': f['url'], 'md5': f['md5'], 'size': f['size'], 'convention': convention,
                             'target': target / f'{m}_{res}.{fmt}', 'asset': aid, 'map': m, 'res': res, 'fmt': fmt, 'colorspace': cs})
        else:
            if aid not in acg:
                raise KeyError('ambientCG asset not in catalog: ' + aid)
            a = acg[aid]
            entry['info'] = {k: a[k] for k in ('assetId', 'displayName', 'displayCategory', 'tags', 'creationMethod', 'dimensionX', 'dimensionY', 'shortLink', 'releaseDate')}
            dl = [d for d in a['downloadFolders']['default']['downloadFiletypeCategories']['zip']['downloads'] if d['attribute'] == '2K-JPG'][0]
            jobs.append({'kind': 'zip', 'url': dl['downloadLink'], 'size': dl['size'], 'md5': None, 'target': target,
                         'asset': aid, 'attr': '2K-JPG', 'zipname': dl['fileName']})
        assets.append(entry)
    total = sum(j['size'] for j in jobs)
    return assets, jobs, total


def _fetch_file(job):
    target = job['target']
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        payload = _get(job['url'], timeout=300)
        if len(payload) != job['size'] or hashlib.md5(payload).hexdigest() != job['md5']:
            raise ValueError('checksum/size mismatch ' + job['url'])
        tmp = target.with_suffix('.partial')
        tmp.write_bytes(payload)
        tmp.replace(target)
    payload = target.read_bytes()
    if len(payload) != job['size'] or hashlib.md5(payload).hexdigest() != job['md5']:
        raise ValueError('existing file mismatch ' + str(target))
    return {'asset': job['asset'], 'map': job['map'], 'path': target.relative_to(ROOT).as_posix(), 'source_url': job['url'],
            'md5': job['md5'], 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload),
            'resolution': job['res'], 'format': job['fmt'], 'colorspace': job['colorspace'],
            'normal_convention': job.get('convention')}


def _fetch_zip(job):
    target = job['target']
    target.mkdir(parents=True, exist_ok=True)
    record = target / '_zip_record.json'
    if record.exists():
        return json.loads(record.read_text(encoding='utf-8'))
    payload = _get(job['url'], timeout=600)
    if len(payload) != job['size']:
        raise ValueError('zip size mismatch ' + job['url'])
    out = {'asset': job['asset'], 'zip': job['zipname'], 'zip_url': job['url'], 'zip_bytes': len(payload),
           'zip_sha256': hashlib.sha256(payload).hexdigest(), 'files': []}
    res = job['attr'].split('-')[0].lower()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = z.namelist()
        out['normal_gl_available'] = f"{job['asset']}_{job['attr']}_NormalGL.jpg" in names
        for m, suffix in ACG_SUFFIX.items():
            want = f"{job['asset']}_{job['attr']}_{suffix}.jpg"
            if want not in names:
                continue
            info = z.getinfo(want)
            if info.file_size > MAX_ZIP_MEMBER or '/' in want or '\\' in want or '..' in want:
                raise ValueError('unexpected zip member ' + want)
            data = z.read(want)
            dest = target / f'{m}_{res}.jpg'
            dest.write_bytes(data)
            out['files'].append({'asset': job['asset'], 'map': m, 'path': dest.relative_to(ROOT).as_posix(),
                                 'source_url': job['url'] + '#' + want, 'md5': None, 'sha256': hashlib.sha256(data).hexdigest(),
                                 'bytes': len(data), 'resolution': res, 'format': 'jpg',
                                 'colorspace': 'sRGB' if m in ('albedo', 'emission') else 'linear',
                                 'normal_convention': 'DirectX' if m == 'normal' else None})
        out['zip_members'] = names
    record.write_text(json.dumps(out, indent=2), encoding='utf-8')
    return out


def fetch():
    assets, jobs, total = plan()
    print('planned download bytes', total, f'({total / 1024 ** 3:.2f} GiB)', flush=True)
    if total > BUDGET_BYTES:
        raise ValueError('plan exceeds 3 GiB budget')

    def run(job):
        r = _fetch_file(job) if job['kind'] == 'file' else _fetch_zip(job)
        print('ok', job['asset'], job.get('map', job.get('attr')), flush=True)
        return r
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, jobs))
    files = []
    for r in results:
        files.extend(r['files'] if 'zip' in r else [r])
    manifest = {'fetched_utc': datetime.now(timezone.utc).isoformat(), 'download_bytes': total,
                'budget_bytes': BUDGET_BYTES, 'allowed_hosts': sorted(ALLOWED_HOSTS), 'files': files,
                'zips': [{k: v for k, v in r.items() if k != 'files'} for r in results if 'zip' in r]}
    (OUT / '_fetch_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('files', len(files), 'bytes on disk', sum(f['bytes'] for f in files))
    return manifest


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'plan'
    if cmd == 'plan':
        a, j, t = plan()
        print(len(a), 'new assets,', len(j), 'jobs,', t, 'bytes', f'({t / 1024 ** 3:.2f} GiB)')
        for e in a:
            if e.get('missing_maps'):
                print('  missing maps', e['id'], e['missing_maps'])
    elif cmd == 'fetch':
        fetch()
