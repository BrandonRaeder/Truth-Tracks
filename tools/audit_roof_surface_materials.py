"""Original MIT. Root-owned fresh saved-roof graph/package audit; no asset writes."""
import json,sys
from pathlib import Path
import unreal
ROOT=Path(unreal.Paths.project_dir()).resolve();sys.path.insert(0,str(ROOT/'tools'))
from roof_surface_materials import ROLES,validate_graph,sha
file=ROOT/'data/assets/buildings/roof_surface_materials_v1.json';report=json.loads(file.read_bytes());assert {r['role'] for r in report['materials']}==set(ROLES)
for f,h in report['source_sha256'].items():assert sha(ROOT/f)==h
for r in report['textures']:assert sha(ROOT/r['file'])==r['sha256']
loaded=[(r,unreal.load_asset(r['path'])) for r in report['materials']];unreal.TruthAuthoringLibrary.finish_authoring_compilation()
inputs=json.loads((ROOT/'data/assets/buildings/roof_surface_texture_inputs_v1.json').read_bytes())
for row,mat in loaded:
    assert mat and sha(ROOT/row['file'])==row['sha256'];textures=[] if row['role']=='glass' else list(inputs['roles'][row['role']]['textures'].values());assert validate_graph(mat,row['role'],textures)==row['graph']
report.update(passed=True,audit_source_sha256={'tools/audit_roof_surface_materials.py':sha(Path(__file__))},scope='Saved graph/package/default/texture inputs validated in a fresh process. No instruction-count/performance, native submitted-binding or GPU-pixel acceptance inferred.')
file.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');unreal.log('TRUTHTRACKS_SHARED_ROOF_AUDITED')
