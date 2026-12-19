"""Original inexpensive, batched facade/roof appearance for surrounding structures."""
from pathlib import Path
import sys
import unreal
sys.path.insert(0,str(Path(unreal.Paths.project_dir())/'tools'))
from surface_materials import Graph
g=Graph('/Game/Materials/M_ContextBuilding');edit=unreal.MaterialEditingLibrary
uv=g.node('TextureCoordinate');colour=g.node('VertexColor');night=g.scalar('NightFactor',0)
shared='''
float2 cell=frac(UV);
float2 aa=max(fwidth(UV),float2(.001,.001));
float2 lo=smoothstep(float2(.18,.25)-aa,float2(.18,.25)+aa,cell);
float2 hi=1-smoothstep(float2(.82,.82)-aa,float2(.82,.82)+aa,cell);
float glass=lo.x*lo.y*hi.x*hi.y*Wall;
float random=frac(sin(dot(floor(UV)+Tint.rg*97,float2(12.9898,78.233)))*43758.5453);
'''
for name,code,prop in [
    ('color',shared+'return lerp(Tint,float3(.025,.055,.085),glass);',unreal.MaterialProperty.MP_BASE_COLOR),
    ('rough',shared+'return float3(lerp(.86,.22,glass),0,0);',unreal.MaterialProperty.MP_ROUGHNESS),
    ('light',shared+'return float3(1.0,.62,.28)*glass*step(.78,random)*Night*2.5;',unreal.MaterialProperty.MP_EMISSIVE_COLOR)]:
    custom=g.node('Custom',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3,code=code);inputs=[]
    for key in ('UV','Tint','Wall','Night'):
        item=unreal.CustomInput();item.set_editor_property('input_name',key);inputs.append(item)
    custom.set_editor_property('inputs',inputs)
    g.connect(uv,custom,'UV');g.connect(colour,custom,'Tint');g.connect(colour,custom,'Wall','A');g.connect(night,custom,'Night')
    assert edit.connect_material_property(custom,'',prop)
edit.layout_material_expressions(g.mat);edit.recompile_material(g.mat);assert unreal.EditorAssetLibrary.save_loaded_asset(g.mat)
unreal.log('TRUTHTRACKS_CONTEXT_BUILDINGS_MATERIAL_AUTHORED')
