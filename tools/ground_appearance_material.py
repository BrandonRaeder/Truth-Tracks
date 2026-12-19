"""Original MIT. V2 residual only; no source canonical graph is changed."""
import ast,hashlib,inspect
COLOR_INPUTS=['Source','Detail','Confidence','Reference','Anchor','Bounds','DetailMean','Normalization','Micro','Version']
COLOR_CODE='''
if (Version != 2.0) return Source;
float3 c=max(Source,0.0);
float L=dot(c,float3(.2126,.7152,.0722));
float a=saturate(Confidence);
float target=min(L,clamp(Anchor*sqrt(clamp(L/max(Reference,1e-6),.25,4.0)),Bounds.x,Bounds.y));
float base=lerp(L,target,a*saturate(Normalization));
float detail=dot(max(Detail,0.0),float3(.2126,.7152,.0722))/max(DetailMean,1e-6);
float outL=min(L,base*lerp(1.0,clamp(detail,.5,1.5),a*saturate(Micro)*.35));
return L>0.0?c*(outL/max(L,1e-6)):Source;
'''
NORMAL_INPUTS=['Normal','Confidence','Micro','Version']
NORMAL_CODE='''
if (Version != 2.0) return float3(0,0,1);
return normalize(lerp(float3(0,0,1),Normal,saturate(Confidence)*saturate(Micro)*.2));
'''
def custom(graph,names,code,values):
    import unreal
    n=graph.node('Custom',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3,code=code);items=[]
    for name in names:
        v=unreal.CustomInput();v.set_editor_property('input_name',name);items.append(v)
    n.set_editor_property('inputs',items)
    for name,value in zip(names,values,strict=True):graph.connect(value,n,name)
    return n
def appearance_samples(graph,aerial,weights,extent):
    prior=APPEARANCE_PRIOR
    confidence=graph.channel(graph.sample(weights,graph.uv('Appearance',extent),'mask','GroundAppearanceConfidenceMask'),'r')
    version=graph.scalar('GroundAppearanceVersion',2);micro=graph.scalar('GroundAppearanceMicro',0)
    detail=graph.layer('concrete') # Supported gentle ground; 3 existing metre-scale filtered PBR samples.
    color=custom(graph,COLOR_INPUTS,COLOR_CODE,[aerial,detail[0],confidence,graph.scalar('GroundAppearanceReference',prior['anchor_luminance']),graph.constant(prior['anchor_luminance']),graph.constant((*prior['luminance_bounds'],0)),graph.constant(prior['detail_mean_luminance']),graph.scalar('GroundAppearanceNormalization',0),micro,version])
    normal=custom(graph,NORMAL_INPUTS,NORMAL_CODE,[detail[1],confidence,micro,version])
    fraction=graph.op('Multiply',graph.op('Multiply',confidence,micro),graph.constant(.25))
    rough=graph.node('LinearInterpolate');graph.connect(graph.constant(.95),rough,'A');graph.connect(detail[2],rough,'B');graph.connect(fraction,rough,'Alpha')
    return color,normal,rough

def unknown_surface(*args,**kwargs):
    # The isolated clone uses the canonical urban composition/remaining weight;
    # only its literal residual (aerial,flat,.95) tuple is replaced.
    return URBAN_AUTHOR(*args,**kwargs)

def configure(prior,canonical_urban):
    global APPEARANCE_PRIOR,URBAN_AUTHOR
    APPEARANCE_PRIOR=prior;tree=ast.parse(inspect.getsource(canonical_urban.unknown_surface));count=0
    for node in ast.walk(tree):
        if isinstance(node,ast.comprehension) and ast.unparse(node.iter)=='(aerial, graph.constant((0, 0, 1)), graph.constant(0.95))':
            node.iter=ast.parse('appearance_samples(graph,aerial,weights,extent)',mode='eval').body;count+=1
    assert count==1,'Urban residual tuple anchor changed'
    ns=dict(vars(canonical_urban),appearance_samples=appearance_samples);exec(compile(ast.fix_missing_locations(tree),__file__+':isolated_urban','exec'),ns);URBAN_AUTHOR=ns['unknown_surface']
