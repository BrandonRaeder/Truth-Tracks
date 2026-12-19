"""Bind the local standalone ocean binaries to their original source bytes."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files=['Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h','tests/ocean_spectrum.cpp','tools/ocean_surface.cpp',
       'tools/build_ocean_reference.cmd','artifacts/tests/ocean_spectrum.exe','artifacts/tests/ocean_surface.exe']
record=dict(version=1,flags='/std:c++20 /EHsc /W4 /WX /O2',sha256={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in files})
(ROOT/'artifacts/tests/ocean_reference_build.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
