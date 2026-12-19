"""Original MIT bounded rain/bolt material contract; no engine Time or sprites."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PATHS=dict(rain='/Game/Materials/M_TruthRain.M_TruthRain',lightning='/Game/Materials/M_TruthLightning.M_TruthLightning')
RADIANCE_PARAMETERS=dict(rain=('StormRainRadiance',1.),lightning=('StormBoltRadiance',0.))
RAIN_MASK_CODE='float cross=saturate(1-abs(UV.x*2-1));float ends=smoothstep(0,.08,UV.y)*smoothstep(0,.08,1-UV.y);return saturate(Alpha)*cross*cross*ends;'
RAIN_DEPTH_FADE_CM=15.
SOURCE_FILES=['tools/storm_material.py','tools/author_storm_materials.py','tools/audit_storm_materials.py']
