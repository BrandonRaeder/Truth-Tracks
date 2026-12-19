"""Original MIT optional world-metre urban appearance; no engine Time or WPO."""
WEIGHT_INPUTS=['Urban','Unknown','Forest','Enabled']
WEIGHT_CODE='''
float2 classes=max(Urban.rg,0.0);
float total=classes.x+classes.y;
float2 weights=classes/max(1.0,total);
weights*=min(1.0,saturate(Urban.a)/max(saturate(total),1e-6));
float available=saturate(Unknown)*(1.0-saturate(Forest))*saturate(Enabled);
weights*=available;
return float3(weights,max(Unknown-weights.x-weights.y,0.0));
'''
CHROMA_INPUTS=['Scan','Macro','Strength']
CHROMA_CODE='''
float3 c=max(Macro,0.0);
float luminance=dot(c,float3(0.2126,0.7152,0.0722));
float3 chromaticity=clamp(c/max(luminance,1e-5),0.5,1.5);
return saturate(Scan*lerp(1.0,chromaticity,clamp(Strength,0.0,0.25)));
'''
NORMAL_INPUTS=['N','Scan']
NORMAL_CODE='''
float3 b=float3(Scan.xy,0.0)/max(Scan.z,0.25);
return normalize(N+b-N*dot(N,b));
'''

def custom(graph,names,code,sources):
    import unreal
    node=graph.node('Custom',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3,code=code)
    inputs=[]
    for name in names:
        value=unreal.CustomInput();value.set_editor_property('input_name',name);inputs.append(value)
    node.set_editor_property('inputs',inputs)
    for name,value in zip(names,sources,strict=True):graph.connect(value,node,name)
    return node


def unknown_surface(graph,aerial,macro,unknown,forest,weights,extent):
    import unreal
    # The separate material variant alone pays for these six extra PBR samples.
    # Normal mip filtering follows continuous world UV derivatives; pavement
    # coverage/albedo/roughness never fade back to imagery with camera distance.
    urban=graph.sample(weights,graph.uv('Urban',extent),'mask','UrbanPavingMask')
    enabled=graph.op('Multiply',graph.scalar('UrbanPavingEnabled',0),graph.scalar('UrbanPavingVersion',1))
    forest_coverage=graph.op('Multiply',graph.channel(forest,'r'),graph.scalar('ForestFloorEnabled',0))
    fractions=custom(graph,WEIGHT_INPUTS,WEIGHT_CODE,[urban,unknown,forest_coverage,enabled])
    remaining=graph.channel(fractions,'b')
    outputs=[graph.op('Multiply',v,remaining) for v in (aerial,graph.constant((0,0,1)),graph.constant(.95))]
    strength=graph.scalar('UrbanMacroChromaStrength',.08)
    for role,channel in [('concrete','r'),('asphalt','g')]:
        samples=graph.layer(role)
        samples[0]=custom(graph,CHROMA_INPUTS,CHROMA_CODE,[samples[0],macro,strength])
        world_normal=custom(graph,NORMAL_INPUTS,NORMAL_CODE,[graph.node('VertexNormalWS'),samples[1]])
        tangent=graph.node('Transform',transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD,transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_TANGENT)
        graph.connect(world_normal,tangent,'');samples[1]=tangent
        weight=graph.channel(fractions,channel)
        outputs=[graph.op('Add',old,graph.op('Multiply',new,weight)) for old,new in zip(outputs,samples)]
    return outputs
