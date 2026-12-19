"""Record exact original sources and compiled external fluid binaries."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files=['Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h','Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanFluid.h',
       'tools/ocean_fluid.cpp','tests/ocean_fluid.cpp','tools/build_ocean_fluid.cmd','artifacts/tests/truth_ocean_fluid.dll','artifacts/tests/ocean_fluid_test.exe']
(ROOT/'artifacts/tests/ocean_fluid_build.json').write_text(json.dumps(dict(version=1,sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}),indent=2)+'\n',encoding='utf-8')
