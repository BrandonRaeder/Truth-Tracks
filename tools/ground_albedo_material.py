"""Original MIT. Optional graph adapter with no external Python dependencies."""
ROLES=('grass','soil')
HLSL='''
if (Version != 1.0) return Macro;
float3 c=max(Macro,0.0);
float luminance=dot(c,float3(0.2126,0.7152,0.0722));
float anchor=dot(ScanMean,float3(0.2126,0.7152,0.0722));
float relative=sqrt(clamp(luminance/max(SourceReference,1e-6),0.25,4.0));
float target=clamp(anchor*relative,Bounds.x,Bounds.y);
float3 mapped=c*(target/max(luminance,1e-6));
mapped*=min(1.0,0.98/max(max(mapped.r,mapped.g),max(mapped.b,1e-6)));
mapped=luminance>0?mapped:0.0;
return lerp(Macro,mapped,saturate(Enabled));
'''

def author_macro(graph,role,macro,contract):
    """Default disabled until the validated scene profile is bound at runtime."""
    if role not in ROLES:return macro
    import unreal
    names=['Macro','ScanMean','SourceReference','Bounds','Enabled','Version'];node=graph.node('Custom',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3,code=HLSL);inputs=[]
    for name in names:
        item=unreal.CustomInput();item.set_editor_property('input_name',name);inputs.append(item)
    node.set_editor_property('inputs',inputs);prefix='Ground'+role.title()+'Albedo'
    values=[macro,graph.constant(contract['mean_linear_rgb']),graph.scalar(prefix+'SourceLuma',contract['anchor_luminance']),
        graph.constant((*contract['luminance_bounds'],0)),graph.scalar(prefix+'Enabled',0),graph.scalar('GroundAlbedoVersion',1)]
    for name,value in zip(names,values):graph.connect(value,node,name)
    return node
