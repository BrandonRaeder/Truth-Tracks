"""Substrate ground + translucent surface-water slab; explicit appearance priors."""
import unreal

def finish_wet_ground(g,outputs,extent):
    edit=unreal.MaterialEditingLibrary;assets=unreal.EditorAssetLibrary
    texture=assets.load_asset('/Game/Materials/Wetness/T_WetnessDefault');assert texture
    uv=g.uv('Wet',extent)
    dims=g.node('ComponentMask',r=True,g=True,b=False,a=False)
    g.connect(g.vector('WetDimensions',(1,1,1,1)),dims,'')
    snapped=g.op('Divide',g.op('Add',g.op('Floor',g.op('Multiply',uv,dims)),g.constant(.5)),dims)
    def sample(coord):
        node=g.node('TextureSampleParameter2D',texture=texture,parameter_name='LakeWetnessField',sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        node.set_editor_property('sampler_source',unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS);g.connect(coord,node,'UVs')
        rgba=g.node('AppendVector');g.connect(node,rgba,'A','RGB');g.connect(node,rgba,'B','A');return rgba
    point=sample(snapped);filtered=sample(uv)
    inside=g.node('Custom',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT1,code='return all(UV>=0) && all(UV<=1) ? 1.0 : 0.0;')
    inp=unreal.CustomInput();inp.set_editor_property('input_name','UV');inside.set_editor_property('inputs',[inp]);g.connect(uv,inside,'UV')
    support=g.op('Multiply',g.op('Multiply',g.channel(point,'b'),inside),g.op('Multiply',g.scalar('WetEnabled',0),g.scalar('WetFilmVersion',1)))
    def falloff(value,low,high):
        node=g.node('SmoothStep');g.connect(g.constant(low),node,'Min');g.connect(g.constant(high),node,'Max');g.connect(value,node,'Value');return g.op('OneMinus',node)
    support=g.op('Multiply',support,falloff(g.channel(filtered,'g'),1,8))
    dz=g.op('Subtract',g.op('Divide',g.channel(g.world,'b'),g.constant(100)),g.channel(point,'r'))
    damp=g.op('Multiply',g.op('Multiply',support,falloff(dz,.03,.45)),g.scalar('WetDampScale',1))
    film=g.op('Multiply',g.op('Multiply',support,falloff(dz,.015,.10)),g.scalar('WetFilmScale',1))
    # Underwater ground has the water/solid index match, but no additional
    # air/water interface on its surface. Fade the thin exposed film out over
    # the last 1.5cm below the waterline instead of coating the whole lakebed.
    exposed=g.op('OneMinus',falloff(dz,-.015,.015))
    exposed_film=g.op('Multiply',film,exposed)
    colour,normal,rough=outputs
    # Pore darkening is a declared empirical appearance prior. It is distinct
    # from the explicit reflective/transmissive film and not moisture science.
    colour=g.op('Multiply',colour,g.op('Subtract',g.constant(1),g.op('Multiply',damp,g.scalar('WetDiffuseLoss',.30))))
    bottom=g.node('SubstrateSlabBSDF');g.connect(colour,bottom,'Diffuse Albedo');g.connect(normal,bottom,'Normal');g.connect(rough,bottom,'Roughness')
    f0=g.node('LinearInterpolate');g.connect(g.constant(.04),f0,'A');g.connect(g.constant(((1.5-1.333)/(1.5+1.333))**2),f0,'B');g.connect(film,f0,'Alpha');g.connect(f0,bottom,'F0')
    top=g.node('SubstrateSlabBSDF',sub_surface_type=unreal.MaterialSubSurfaceType.MSS_SIMPLE_VOLUME)
    g.connect(g.constant((0,0,0)),top,'Diffuse Albedo');g.connect(g.constant(((1.333-1)/(1.333+1))**2),top,'F0')
    g.connect(g.scalar('WetFilmRoughness',.08),top,'Roughness');g.connect(g.constant((500,2000,10000)),top,'SSS MFP')
    smooth=g.node('LinearInterpolate');g.connect(g.constant((0,0,1)),smooth,'A');g.connect(normal,smooth,'B');g.connect(g.constant(.3),smooth,'Alpha');g.connect(g.op('Normalize',smooth),top,'Normal')
    weighted=g.node('SubstrateWeight');g.connect(top,weighted,'A');g.connect(exposed_film,weighted,'Weight')
    layered=g.node('SubstrateVerticalLayering',use_parameter_blending=False);g.connect(weighted,layered,'Top');g.connect(bottom,layered,'Bottom');g.connect(g.scalar('WetFilmThicknessCm',.01),layered,'Top Thickness')
    assert edit.connect_material_property(layered,'',unreal.MaterialProperty.MP_FRONT_MATERIAL)
    edit.set_material_usage(g.mat,unreal.MaterialUsage.MATUSAGE_NANITE);edit.set_material_usage(g.mat,unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)
    edit.layout_material_expressions(g.mat);edit.recompile_material(g.mat);assert assets.save_loaded_asset(g.mat)
