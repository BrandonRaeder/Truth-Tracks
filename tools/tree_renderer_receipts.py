"""Original MIT. One reviewed roof-only context source receipt transition.

Historical declarations are never rewritten. Return the actual current receipt
with separate historical expected SHA/evidence only for this exact reviewed pair.
All other sources/changes use the caller's unchanged strict receipt validator.
"""
import hashlib,json,os,re
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
FILE='Source/TruthTracks/TruthContextFeatures.cpp'
OLD='819db599bf08c2eb873b03a582d6cb2a77ce883af2d3e6f2e8aad6882d1e25b2'
NEW='39003373c7fe3b4eaa77fdccc4f97be4489cec0eea1cbe6599eee7bf478d97fc'
EVIDENCE='data/assets/vegetation/renderer_compatibility/shared_roof_surface_v1/transition.json'
EVIDENCE_SHA='efe6a09011de4d9336ed2b0a8572d727a51e596e73aad8ae105d4929a8101789'
MARKER='ContextVegetationProvenance=MakeShared<FJsonObject>();'
START='    const bool Legacy=FParse::Param(FCommandLine::Get(),TEXT("TTLegacyContextTreeShapes"))'
END='    auto* Material=UMaterialInstanceDynamic::Create(Template,this);'
def need(ok,message):
    if not ok:raise ValueError(message)
def _path(root,file):
    p=Path(os.path.abspath(file if Path(file).is_absolute() else root/file));need(p.is_relative_to(root),'Tree source path leaves project');return p
def _read(root,file,expected,limit):
    p=_path(root,file);need(p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized reviewed tree source evidence');b=p.read_bytes();need(hashlib.sha256(b).hexdigest()==expected,'Reviewed tree source evidence SHA differs');return b
def _evidence(root):
    raw=_read(root,EVIDENCE,EVIDENCE_SHA,32*1024);proof=json.loads(raw);need(proof['schema_version']==1 and proof['model']=='reviewed_roof_only_context_transition_v1' and proof['file']==FILE and proof['old_sha256']==OLD and proof['new_sha256']==NEW,'Unreviewed tree renderer transition')
    # Exact byte hashes above/below remain authoritative. Normalize line ends
    # only for the reviewed syntactic include/block comparison on Windows.
    def text(key):r=proof[key];return _read(root,r['file'],r['sha256'],256*1024).decode('utf-8').replace('\r\n','\n')
    need(proof['old_source']['sha256']==OLD and proof['new_source']['sha256']==NEW,'Wrong exact old/new source pair');a,b=text('old_source'),text('new_source')
    for begin,end in [(START,END),('namespace {','bool ATruthSimulation::BuildContextFeatures()')]:
        need(a.count(begin)==b.count(begin)==1 and a.split(begin,1)[1].split(end,1)[0]==b.split(begin,1)[1].split(end,1)[0],'Tree selector/transform/shared helper block changed')
    need(a.count(MARKER)==b.count(MARKER)==1 and a.split(MARKER,1)[1]==b.split(MARKER,1)[1],'Tree renderer suffix changed')
    need(hashlib.sha256(a.split(START,1)[1].split(END,1)[0].encode()).hexdigest()==proof['tree_palette_transform_block_sha256'] and hashlib.sha256(a.split(MARKER,1)[1].encode()).hexdigest()==proof['tree_renderer_suffix_sha256'],'Reviewed tree block digest differs')
    inc=lambda x:re.findall(r'^#include .*$',x,re.M)
    need([x for x in inc(b) if x!=proof['allowed_extra_include']]==inc(a),'Previous tree-affecting includes changed')
    roof,wall=text('roof_header'),text('wall_header');need(inc(roof)==inc(wall) and all(not line.startswith('#') or line.startswith('#include') or line=='#pragma once' for line in roof.splitlines()),'Extra roof include affects preprocessing')
    _read(root,proof['installed_roof_header_file'],proof['roof_header']['sha256'],256*1024);_read(root,proof['installed_wall_header_file'],proof['wall_header']['sha256'],256*1024)
    return dict(file=EVIDENCE,sha256=EVIDENCE_SHA,bytes=len(raw))
def resolve(file,expected,ordinary_receipt,*,root=None):
    root=Path(root) if root is not None else ROOT;p=_path(root,file)
    if p.relative_to(root).as_posix()!=FILE or expected!=OLD:return ordinary_receipt(file,expected)
    actual=ordinary_receipt(file)
    if actual['sha256']==OLD:return actual
    need(actual['sha256']==NEW,'Tree renderer differs from the only reviewed exact old/new pair')
    evidence=_evidence(root)
    return {**actual,'historical_expected_sha256':OLD,'reviewed_source_compatibility':evidence,'compatibility_scope':'Exact roof-only renderer source transition; tree selection, geometry, transforms, includes and renderer code preserved. Historical declaration retained; no arbitrary drift or new GPU acceptance.'}
