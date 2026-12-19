"""Blend near imagery into the distant display LOD; no near terrain edits."""
from pathlib import Path
import sys
import unreal
sys.path.insert(0,str(Path(unreal.Paths.project_dir())/'tools'))
from surface_materials import Graph,seabed_surface
edit=unreal.MaterialEditingLibrary
g=Graph('/Game/Materials/M_ContextTerrain')
texture=unreal.load_asset('/Engine/EngineResources/WhiteSquareTexture')
outer=g.sample(texture,g.node('TextureCoordinate'),'color','TerrainTexture')
origin=g.vector('InnerImageOrigin',(0,0,0,0));size=g.vector('InnerImageSize',(1,1,1,1))
coords=g.op('Divide',g.op('Subtract',g.world,origin),size)
xy=g.node('ComponentMask',r=True,g=True,b=False,a=False);g.connect(coords,xy,'')
clamp=g.node('Clamp');g.connect(xy,clamp,'')
inner=g.sample(texture,clamp,'color','InnerTexture')
mid_uv=g.uv('CollarImage',{'west_m':-900,'east_m':900,'south_m':-900,'north_m':900})
mid=g.sample(texture,mid_uv,'color','CollarTexture')
alpha=g.node('Custom',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT1,
             code='float2 d=max(max(Minimum.xy-P,P-Maximum.xy),0);return max(d.x,d.y);')
inputs=[]
for name in ('P','Minimum','Maximum'):
    item=unreal.CustomInput();item.set_editor_property('input_name',name);inputs.append(item)
alpha.set_editor_property('inputs',inputs)
g.connect(g.xy,alpha,'P');g.connect(g.vector('InnerBoundsMin',(-62500,-62500,0,0)),alpha,'Minimum')
g.connect(g.vector('InnerBoundsMax',(62500,62500,0,0)),alpha,'Maximum')
def fade(start,end):
    node=g.node('SmoothStep');g.connect(start,node,'Min');g.connect(end,node,'Max');g.connect(alpha,node,'Value');return node
near=g.node('LinearInterpolate');g.connect(inner,near,'A');g.connect(mid,near,'B');g.connect(fade(g.constant(0),g.constant(500)),near,'Alpha')
color=g.node('LinearInterpolate');g.connect(near,color,'A');g.connect(outer,color,'B');g.connect(fade(g.scalar('CollarFadeStartCm',10000),g.scalar('CollarFadeEndCm',24000)),color,'Alpha')
g.finish(*seabed_surface(g,[color,g.constant((0,0,1)),g.constant(.95)],g.scalar('SeabedEnabled',0)))
unreal.log('TRUTHTRACKS_CONTEXT_MATERIAL_AUTHORED')
