"""Shared Unreal material graphs for authored Landscape and GPS runtime meshes.

Run inside Unreal's Python environment. All lengths are centimetres in shaders.
"""
import hashlib
import json
from pathlib import Path
import unreal

ROOT = Path(unreal.Paths.project_dir())
ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
PALETTE = json.loads((ROOT/'data/assets/surfaces/provenance.json').read_text())
FOREST_PALETTE = json.loads((ROOT/'data/assets/surfaces/forest_provenance.json').read_text())
PALETTE['materials'].update(FOREST_PALETTE['materials'])
HUMID_FOREST_PALETTE=json.loads((ROOT/'data/assets/surfaces/humid_forest_provenance.json').read_text())
PALETTE['materials'].update(HUMID_FOREST_PALETTE['materials'])
PALETTE_STATS = json.loads((ROOT/'data/assets/surfaces/palette_stats.json').read_text()) if (ROOT/'data/assets/surfaces/palette_stats.json').exists() else None


def import_texture(path, name, kind, folder='/Game/Materials/Surfaces', sha256=None):
    path = ROOT/path
    if sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError('Surface source hash mismatch: '+str(path))
    asset_path = folder+'/'+name
    texture = ASSETS.load_asset(asset_path) if ASSETS.does_asset_exist(asset_path) else None
    if not texture:
        task = unreal.AssetImportTask()
        task.filename = str(path)
        task.destination_path = folder
        task.destination_name = name
        task.automated = True
        task.save = True
        TOOLS.import_asset_tasks([task])
        texture = ASSETS.load_asset(asset_path)
    assert texture, 'Texture import failed: '+asset_path
    texture.set_editor_property('srgb', kind == 'color')
    # A 16-bit PNG's source storage can otherwise be treated as linear even
    # with the sRGB sampling checkbox enabled. Specify the source encoding too.
    settings=texture.get_editor_property('source_color_settings')
    settings.set_editor_property('encoding_override',unreal.TextureSourceEncoding.TSE_S_RGB if kind=='color' else unreal.TextureSourceEncoding.TSE_LINEAR)
    texture.set_editor_property('source_color_settings',settings)
    compression = {'color': unreal.TextureCompressionSettings.TC_DEFAULT,
                   'normal': unreal.TextureCompressionSettings.TC_NORMALMAP,
                   'roughness': unreal.TextureCompressionSettings.TC_GRAYSCALE,
                   'mask': unreal.TextureCompressionSettings.TC_MASKS}[kind]
    texture.set_editor_property('compression_settings', compression)
    if kind == 'normal':
        texture.set_editor_property('flip_green_channel', False)  # Source is DirectX.
    if kind == 'mask':
        texture.set_editor_property('address_x', unreal.TextureAddress.TA_CLAMP)
        texture.set_editor_property('address_y', unreal.TextureAddress.TA_CLAMP)
    assert ASSETS.save_loaded_asset(texture)
    return texture


def import_palette():
    for role, spec in PALETTE['materials'].items():
        for kind, source in spec['files'].items():
            import_texture(source['path'], 'T_'+role+'_'+kind, kind, sha256=source['sha256'])


class Graph:
    def __init__(self, path):
        self.mat = ASSETS.load_asset(path) if ASSETS.does_asset_exist(path) else None
        if not self.mat:
            folder, name = path.rsplit('/', 1)
            self.mat = TOOLS.create_asset(name, folder, unreal.Material, unreal.MaterialFactoryNew())
        # UE 5.8 bulk deletion mutates its iteration array; repeat until empty.
        remaining=EDIT.get_num_material_expressions(self.mat)
        while remaining:
            EDIT.delete_all_material_expressions(self.mat)
            count=EDIT.get_num_material_expressions(self.mat)
            assert count<remaining, 'Material expression cleanup made no progress'
            remaining=count
        self.world = self.node('WorldPosition')
        self.xy = self.node('ComponentMask', r=True, g=True, b=False, a=False)
        self.connect(self.world, self.xy, '', 'XYZ')

    def node(self, kind, **properties):
        node = EDIT.create_material_expression(self.mat, getattr(unreal, 'MaterialExpression'+kind))
        for key, value in properties.items():
            node.set_editor_property(key, value)
        return node

    def connect(self, source, target, pin, out=''):
        assert EDIT.connect_material_expressions(source, out, target, pin), (source.get_name(), target.get_name(), pin)

    def constant(self, value):
        if isinstance(value, (int, float)):
            return self.node('Constant', r=value)
        if len(value) == 2:
            return self.node('Constant2Vector', r=value[0], g=value[1])
        return self.node('Constant3Vector', constant=unreal.LinearColor(*value, 1))

    def vector(self, name, values):
        return self.node('VectorParameter', parameter_name=name, default_value=unreal.LinearColor(*values))

    def scalar(self, name, default):
        return self.node('ScalarParameter', parameter_name=name, default_value=default)

    def op(self, kind, a, b=None):
        result = self.node(kind)
        self.connect(a, result, 'A' if b else '')
        if b:
            self.connect(b, result, 'B')
        return result

    def channel(self, source, channel):
        result = self.node('ComponentMask', r=channel=='r', g=channel=='g', b=channel=='b', a=channel=='a')
        self.connect(source, result, '')
        return result

    def detail_color(self, macro, detail):
        # Preserve the geographic colour when the scan reaches its mean mip,
        # and preserve its darker detail. Compress only the added highlights
        # into the remaining reflectance headroom, instead of hard-clipping
        # them to white. This is an appearance blend, not image de-lighting.
        node=self.node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3)
        inputs=[]
        for name in ('Macro','Detail'):
            item=unreal.CustomInput();item.set_editor_property('input_name',name);inputs.append(item)
        node.set_editor_property('inputs',inputs)
        node.set_editor_property('code', '''
float3 base = saturate(Macro);
float3 headroom = 1.0 - base;
float3 added = base * max(Detail - 1.0, 0.0);
return base * min(Detail, 1.0) + headroom * (1.0 - exp(-added / max(headroom, 1e-5)));
''')
        self.connect(macro,node,'Macro');self.connect(detail,node,'Detail')
        return node

    def ground_weights(self,mask,natural):
        """Match the six displayed layer weights, including natural priority."""
        weights=[self.channel(mask,c) for c in 'rgb']
        assigned=self.op('Add',self.op('Add',weights[0],weights[1]),weights[2])
        gravel=self.op('Multiply',self.op('Saturate',self.op('Subtract',self.channel(mask,'a'),assigned)),self.scalar('GravelMaskEnabled',0))
        weights.append(gravel)
        total=self.op('Add',assigned,gravel)
        natural_weights=[self.op('Multiply',self.channel(natural,c),self.scalar('NaturalSurfacesEnabled',0)) for c in 'rg']
        natural_total=self.op('Add',*natural_weights)
        base_fraction=self.op('OneMinus',self.op('Saturate',natural_total))
        weights=[self.op('Multiply',self.op('Divide',w,self.op('Max',self.constant(1),total)),base_fraction) for w in weights]
        return weights+[self.op('Divide',w,self.op('Max',self.constant(1),natural_total)) for w in natural_weights]

    def uv(self, prefix, extent):
        origin = self.vector(prefix+'Origin', (extent['west_m']*100, -extent['north_m']*100, 0, 0))
        size = self.vector(prefix+'Size', ((extent['east_m']-extent['west_m'])*100, (extent['north_m']-extent['south_m'])*100, 1, 1))
        masks = []
        for vector in (origin, size):
            mask = self.node('ComponentMask', r=True, g=True, b=False, a=False)
            self.connect(vector, mask, '')
            masks.append(mask)
        return self.op('Divide', self.op('Subtract', self.xy, masks[0]), masks[1])

    def sample(self, texture, uv, kind, parameter=None, derivatives=None):
        sampler = {'color': unreal.MaterialSamplerType.SAMPLERTYPE_COLOR,
                   'normal': unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL,
                   'roughness': unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE,
                   'mask': unreal.MaterialSamplerType.SAMPLERTYPE_MASKS}[kind]
        node = self.node('TextureSampleParameter2D' if parameter else 'TextureSample', texture=texture, sampler_type=sampler)
        # Shared samplers permit all three PBR layers plus imagery and weights.
        node.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS if not parameter else unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS)
        if parameter:
            node.set_editor_property('parameter_name', parameter)
        self.connect(uv, node, 'UVs')
        if derivatives is not None:
            # Translated tile coordinates jump at cell boundaries. Mips must
            # use the continuous source UV footprint, never that jump.
            node.set_editor_property('mip_value_mode', unreal.TextureMipValueMode.TMVM_DERIVATIVE)
            for derivative, pin in zip(derivatives, ('DDX(UVs)', 'DDY(UVs)')):
                self.connect(derivative, node, pin)
        if kind=='mask':
            rgba=self.node('AppendVector');self.connect(node,rgba,'A','RGB');self.connect(node,rgba,'B','A')
            return rgba
        mask = self.node('ComponentMask', r=True, g=kind!='roughness', b=kind!='roughness', a=False)
        self.connect(node, mask, '')
        return mask

    def layer(self, role, mesh_uv_metres=False):
        dims = PALETTE['materials'][role]['dimensions_m']
        uv = self.op('Divide', self.node('TextureCoordinate') if mesh_uv_metres else self.xy, self.constant(dims if mesh_uv_metres else [v*100 for v in dims]))
        return [self.sample(ASSETS.load_asset('/Game/Materials/Surfaces/T_'+role+'_'+kind), uv, kind)
                for kind in ('color', 'normal', 'roughness')]

    def translated_tiles(self, uv, role):
        """Three continuous, aligned PBR blends on a triangular lattice.

        Translation only: tangent normal axes remain unchanged. This is an
        appearance synthesis, not extra terrain evidence or a histogram-
        preserving blend. Restricted to rock and soil to bound sample cost.
        """
        derivatives = (self.op('DDX', uv), self.op('DDY', uv))
        outputs = [self.constant((0, 0, 0)), self.constant((0, 0, 0)), self.constant(0)]
        for corner in range(3):
            tile = self.node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3,
                code='''
float2 skew = float2(UV.x - UV.y * 0.5773502692, UV.y * 1.1547005384);
float2 cell = floor(skew);
float2 f = frac(skew);
bool upper = f.x + f.y > 1.0;
float3 w = upper ? float3(f.x+f.y-1.0, 1.0-f.y, 1.0-f.x)
                 : float3(1.0-f.x-f.y, f.x, f.y);
float2 vertex = cell + (Corner < 0.5 ? (upper ? float2(1,1) : float2(0,0))
                                   : (Corner < 1.5 ? float2(1,0) : float2(0,1)));
// Integer arithmetic avoids large-coordinate sine/hash precision artefacts.
uint2 key = asuint(int2(vertex));
uint h = key.x * 1597334677u ^ key.y * 3812015801u;
h ^= h >> 16; h *= 2246822519u; h ^= h >> 13;
uint k = h * 3266489917u + 374761393u; k ^= k >> 16;
float2 offset = float2(h & 0x00ffffffu, k & 0x00ffffffu) / 16777216.0;
w = w*w*w; w /= max(w.x+w.y+w.z, 1e-6);
float weight = Corner < 0.5 ? w.x : (Corner < 1.5 ? w.y : w.z);
return float3(UV + offset, weight);
''')
            inputs=[]
            for name in ('UV', 'Corner'):
                item=unreal.CustomInput();item.set_editor_property('input_name',name);inputs.append(item)
            tile.set_editor_property('inputs', inputs)
            self.connect(uv, tile, 'UV');self.connect(self.constant(corner), tile, 'Corner')
            coordinates=self.node('ComponentMask',r=True,g=True,b=False,a=False)
            self.connect(tile,coordinates,'')
            weight=self.channel(tile,'b')
            for index,kind in enumerate(('color','normal','roughness')):
                texture=ASSETS.load_asset('/Game/Materials/Surfaces/T_'+role+'_'+kind)
                sample=self.sample(texture,coordinates,kind,derivatives=derivatives)
                outputs[index]=self.op('Add',outputs[index],self.op('Multiply',sample,weight))
        outputs[1]=self.op('Normalize',outputs[1])
        return outputs

    def triplanar_layer(self,role):
        """World-scale samples; surface-gradient normal blend preserves flat N."""
        normal=self.node('VertexNormalWS')
        weights=self.op('Abs',normal)
        weights=self.op('Multiply',weights,weights);weights=self.op('Multiply',weights,weights)
        total=self.op('Add',self.op('Add',self.channel(weights,'r'),self.channel(weights,'g')),self.channel(weights,'b'))
        weights=self.op('Divide',weights,self.op('Max',total,self.constant(.0001)))
        layers=[]
        for axes in ('gb','rb','rg'):
            uv=self.node('ComponentMask',r='r' in axes,g='g' in axes,b='b' in axes,a=False)
            self.connect(self.world,uv,'')
            uv=self.op('Divide',uv,self.constant([v*100 for v in PALETTE['materials'][role]['dimensions_m']]))
            layers.append(self.translated_tiles(uv,role) if role in ('rock','soil') else
                [self.sample(ASSETS.load_asset('/Game/Materials/Surfaces/T_'+role+'_'+kind),uv,kind) for kind in ('color','normal','roughness')])
        color=self.constant((0,0,0));rough=self.constant(0)
        for i,channel in enumerate('rgb'):
            weight=self.channel(weights,channel)
            color=self.op('Add',color,self.op('Multiply',layers[i][0],weight))
            rough=self.op('Add',rough,self.op('Multiply',layers[i][2],weight))
        bump=self.node('Custom',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3,
            code='float3 b = W.x*float3(0,NX.x,NX.y)/max(NX.z,0.25) + W.y*float3(NY.x,0,NY.y)/max(NY.z,0.25) + W.z*float3(NZ.x,NZ.y,0)/max(NZ.z,0.25); return normalize(N + b-N*dot(N,b));')
        names={'N':normal,'W':weights,'NX':layers[0][1],'NY':layers[1][1],'NZ':layers[2][1]}
        inputs=[]
        for name in names:
            item=unreal.CustomInput();item.set_editor_property('input_name',name);inputs.append(item)
        bump.set_editor_property('inputs',inputs)
        for name,source in names.items():self.connect(source,bump,name)
        # Keep the parent graph tangent-space, including its existing seabed.
        tangent=self.node('Transform',transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD,
                          transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_TANGENT)
        self.connect(bump,tangent,'')
        return [color,tangent,rough]

    def finish(self, color, normal, roughness):
        for source, prop in ((color, unreal.MaterialProperty.MP_BASE_COLOR),
                             (normal, unreal.MaterialProperty.MP_NORMAL),
                             (roughness, unreal.MaterialProperty.MP_ROUGHNESS)):
            assert EDIT.connect_material_property(source, '', prop)
        EDIT.layout_material_expressions(self.mat)
        EDIT.recompile_material(self.mat)
        assert ASSETS.save_loaded_asset(self.mat)


def author_roads():
    for role in ('asphalt', 'concrete'):
        graph = Graph('/Game/Materials/M_Surface_'+role)
        graph.finish(*graph.layer(role))
    graph=Graph('/Game/Materials/M_Surface_curb')
    graph.finish(*graph.layer('concrete',mesh_uv_metres=True))


def seabed_surface(graph, outputs, coverage):
    """Shared, inferred sediment appearance; never use photographed water as albedo.

    Coverage must come from supported coastal bathymetry, not altitude alone.
    The CC0 sand scan is an appearance prior, not local sediment evidence.
    No displacement or changes to recorded elevation are introduced.
    """
    depth=graph.op('Subtract',graph.scalar('WaterLevelCm',0),graph.channel(graph.world,'b'))
    blend=graph.node('SmoothStep')
    graph.connect(graph.constant(20),blend,'Min');graph.connect(graph.constant(150),blend,'Max');graph.connect(depth,blend,'Value')
    blend=graph.op('Multiply',blend,coverage)
    sediment=graph.layer('sand')
    # A neutral wet-sediment prior, independent of acquisition-date water colour.
    sediment[0]=graph.op('Multiply',sediment[0],graph.constant((.55,.58,.60)))
    distance=graph.op('Distance',graph.world,graph.node('CameraPositionWS'))
    detail=graph.op('Saturate',graph.op('Divide',graph.op('Subtract',graph.constant(15000),distance),graph.constant(13000)))
    sediment[1]=graph.op('Normalize',graph.op('Add',graph.op('Multiply',sediment[1],detail),graph.op('Multiply',graph.constant((0,0,1)),graph.op('OneMinus',detail))))
    sediment[2]=graph.constant(.85)
    result=[]
    for existing,new in zip(outputs,sediment):
        lerp=graph.node('LinearInterpolate');graph.connect(existing,lerp,'A');graph.connect(new,lerp,'B');graph.connect(blend,lerp,'Alpha');result.append(lerp)
    result[1]=graph.op('Normalize',result[1])
    return result


def author_ground(path, image, weights, image_extent, mask_extent, context=False, wet_film=False, urban_paving=False):
    if not PALETTE_STATS:
        raise ValueError('Run tools/prepare_surface_palette_stats.py before authoring ground materials')
    graph = Graph(path)
    if not context:
        graph.mat.set_editor_property('blend_mode',unreal.BlendMode.BLEND_MASKED)
        visibility=graph.node('LandscapeVisibilityMask')
        assert EDIT.connect_material_property(visibility,'',unreal.MaterialProperty.MP_OPACITY_MASK)
    else:
        graph.mat.set_editor_property('blend_mode',unreal.BlendMode.BLEND_OPAQUE)
    image_uv=graph.uv('Image', image_extent)
    def image_sample(offset=None):
        if context:
            from context_material_graph import context_colour
            return context_colour(graph,image,offset or (0,0))
        uv=image_uv if offset is None else graph.op('Add',image_uv,graph.op('Divide',graph.constant(offset),image_size))
        return graph.sample(image,uv,'color','TerrainTexture')
    aerial = image_sample()
    # Filter acquisition detail near the camera; the regional imagery supplies
    # macro colour while scans supply mean-normalized microtexture. Imagery is
    # an appearance reference, not calibrated albedo (it includes shadows).
    image_size=graph.node('ComponentMask',r=True,g=True,b=False,a=False)
    graph.connect(graph.vector('ImageSize',((image_extent['east_m']-image_extent['west_m'])*100,(image_extent['north_m']-image_extent['south_m'])*100,1,1)),image_size,'')
    mask_uv=graph.uv('Mask',mask_extent)
    def coverage_sample(uv,parameter):
        value=graph.sample(weights,uv,'mask',parameter)
        if context:
            edge=graph.op('Min',uv,graph.op('OneMinus',uv))
            edge=graph.op('Multiply',edge,mask_size)
            distance=graph.op('Min',graph.channel(edge,'r'),graph.channel(edge,'g'))
            fade=graph.node('SmoothStep');graph.connect(graph.constant(0),fade,'Min');graph.connect(graph.constant(3200),fade,'Max');graph.connect(distance,fade,'Value')
            value=graph.op('Multiply',value,fade)
        return value
    forest=graph.sample(weights,mask_uv,'mask','ForestFloorMask')
    mask_size=graph.node('ComponentMask',r=True,g=True,b=False,a=False)
    graph.connect(graph.vector('MaskSize',((mask_extent['east_m']-mask_extent['west_m'])*100,(mask_extent['north_m']-mask_extent['south_m'])*100,1,1)),mask_size,'')
    mask=coverage_sample(mask_uv,'SurfaceMask')
    natural=coverage_sample(mask_uv,'NaturalSurfaceMask')
    taps=[(aerial,graph.ground_weights(mask,natural),.4)]
    macro=graph.op('Multiply',aerial,graph.constant(.4))
    for offset in ((-400,-400),(-400,400),(400,-400),(400,400)):
        colour=image_sample(offset)
        coverage_uv=graph.op('Add',mask_uv,graph.op('Divide',graph.constant(offset),mask_size))
        coverage=coverage_sample(coverage_uv,'SurfaceMask')
        natural_coverage=coverage_sample(coverage_uv,'NaturalSurfaceMask')
        taps.append((colour,graph.ground_weights(coverage,natural_coverage),.15))
        macro=graph.op('Add',macro,graph.op('Multiply',colour,graph.constant(.15)))
    # World position -> camera distance makes the same fade work at ground and
    # aircraft viewpoints. It only changes appearance, never geometric relief.
    distance = graph.op('Distance', graph.world, graph.node('CameraPositionWS'))
    fade = graph.op('Divide', graph.op('Subtract', graph.scalar('DetailFarCm', 15000), distance), graph.scalar('DetailFadeWidthCm', 13000))
    fade = graph.op('Saturate', fade)
    macro_blend=graph.node('LinearInterpolate')
    graph.connect(aerial,macro_blend,'A');graph.connect(macro,macro_blend,'B');graph.connect(fade,macro_blend,'Alpha')
    macro=macro_blend
    role_macros=[]
    for index in range(6):
        # A tiny centre fallback keeps unsupported roles finite. Each visible
        # role samples only neighbours with that same resolved layer weight.
        numerator=graph.op('Multiply',aerial,graph.constant(1e-6));denominator=graph.constant(1e-6)
        for colour,coverage,kernel in taps:
            weight=graph.op('Multiply',coverage[index],graph.constant(kernel))
            numerator=graph.op('Add',numerator,graph.op('Multiply',colour,weight))
            denominator=graph.op('Add',denominator,weight)
        filtered=graph.op('Divide',numerator,denominator)
        faded=graph.node('LinearInterpolate');graph.connect(aerial,faded,'A');graph.connect(filtered,faded,'B');graph.connect(fade,faded,'Alpha')
        enabled=graph.node('LinearInterpolate');graph.connect(macro,enabled,'A');graph.connect(faded,enabled,'B');graph.connect(graph.scalar('SurfaceAwareMacroEnabled',1),enabled,'Alpha')
        role_macros.append(enabled)
    channels=[graph.channel(mask,c) for c in 'rgb']
    residual=graph.op('Saturate',graph.op('Subtract',graph.channel(mask,'a'),graph.op('Add',graph.op('Add',channels[0],channels[1]),channels[2])))
    gravel=graph.op('Multiply',residual,graph.scalar('GravelMaskEnabled',0))
    # Keep semantic material coverage at every distance; only sub-pixel normal
    # relief fades. A grass lawn must not become a flat photograph at 150 m.
    weighted = channels+[gravel]
    coverage = graph.op('Add',graph.op('Add', graph.op('Add', weighted[0], weighted[1]), weighted[2]),weighted[3])
    # Quantized independent RGB channels can sum slightly above one at borders.
    denom = graph.op('Max', graph.constant(1), coverage)
    weighted = [graph.op('Divide', weight, denom) for weight in weighted]
    coverage = graph.op('Saturate', coverage)
    unknown = graph.op('OneMinus', coverage)
    outputs = [graph.op('Multiply', node, unknown) for node in (aerial, graph.constant((0, 0, 1)), graph.constant(.95))]
    if urban_paving:
        from urban_ground_material import unknown_surface
        outputs=unknown_surface(graph,aerial,macro,unknown,forest,weights,mask_extent)
    for role, weight, role_macro in zip(('grass', 'soil', 'sand','gravel'), weighted,role_macros[:4]):
        # Top-down scan UVs stretch severely on steep terrain. Preserve the
        # classified role and geographic macro colour, but project physical
        # scan detail along all three axes just as for rock and snow.
        samples=graph.triplanar_layer(role)
        if PALETTE_STATS:
            ref=PALETTE_STATS['materials'][role]
            assert ref['sha256']==PALETTE['materials'][role]['files']['color']['sha256']
            assert all(value>0 for value in ref['mean_linear_rgb'])
            detail=graph.op('Divide',samples[0],graph.constant(ref['mean_linear_rgb']))
            # At coarse texture mips detail approaches one, preserving the
            # imagery's colour at the core/context boundary without removing
            # semantic roughness or nearby normal relief. Compress highlights
            # only; scan shadows and the mean mip remain unchanged.
            detail=graph.op('Add',graph.constant(.35),graph.op('Multiply',detail,graph.constant(.65)))
            samples[0]=graph.detail_color(role_macro,detail)
        if role=='soil':
            leaf=graph.triplanar_layer('forest_leaf');needle=graph.triplanar_layer('forest_needle')
            moss=graph.triplanar_layer('forest_moss');humus=graph.triplanar_layer('forest_humus')
            humid=graph.op('Multiply',graph.channel(forest,'a'),graph.scalar('ForestHabitatEnabled',0))
            moss_weight=graph.op('Multiply',humid,graph.op('Add',graph.constant(.3),graph.op('Multiply',graph.channel(forest,'g'),graph.constant(.55))))
            support=graph.op('Multiply',graph.op('Multiply',graph.channel(forest,'r'),graph.scalar('ForestFloorEnabled',0)),fade)
            for i in range(3):
                mixture=graph.node('LinearInterpolate');graph.connect(leaf[i],mixture,'A');graph.connect(needle[i],mixture,'B');graph.connect(graph.channel(forest,'g'),mixture,'Alpha')
                organic=graph.node('LinearInterpolate');graph.connect(mixture,organic,'A');graph.connect(humus[i],organic,'B');graph.connect(graph.op('Multiply',humid,graph.constant(.7)),organic,'Alpha')
                mixed=graph.node('LinearInterpolate');graph.connect(organic,mixed,'A');graph.connect(moss[i],mixed,'B');graph.connect(moss_weight,mixed,'Alpha');mixture=mixed
                blended=graph.node('LinearInterpolate');graph.connect(samples[i],blended,'A');graph.connect(mixture,blended,'B');graph.connect(support,blended,'Alpha');samples[i]=blended
        # Texture derivatives select the appropriate normal-map mip. A fixed
        # camera-distance fade erased resolved relief on distant slopes even
        # when the scan still occupied several pixels in a telephoto view.
        outputs = [graph.op('Add', total, graph.op('Multiply', sample, weight))
                   for total, sample in zip(outputs, samples)]
    outputs[1] = graph.op('Normalize', outputs[1])
    natural_weights=[graph.op('Multiply',graph.channel(natural,c),graph.scalar('NaturalSurfacesEnabled',0)) for c in 'rg']
    natural_total=graph.op('Add',*natural_weights)
    natural_weights=[graph.op('Divide',w,graph.op('Max',graph.constant(1),natural_total)) for w in natural_weights]
    outputs=[graph.op('Multiply',v,graph.op('OneMinus',graph.op('Saturate',natural_total))) for v in outputs]
    for role,weight,role_macro in zip(('rock','snow'),natural_weights,role_macros[4:]):
        samples=graph.triplanar_layer(role)
        ref=PALETTE_STATS['materials'][role]
        assert ref['sha256']==PALETTE['materials'][role]['files']['color']['sha256']
        detail=graph.op('Divide',samples[0],graph.constant(ref['mean_linear_rgb']))
        detail=graph.op('Add',graph.constant(.35),graph.op('Multiply',detail,graph.constant(.65)))
        samples[0]=graph.detail_color(role_macro,detail)
        samples[1]=graph.op('Normalize',samples[1])
        outputs=[graph.op('Add',v,graph.op('Multiply',s,weight)) for v,s in zip(outputs,samples)]
    outputs[1]=graph.op('Normalize',outputs[1])
    wet_mask=graph.sample(weights,graph.uv('Mask',mask_extent),'mask','CoastalWetMask')
    height=graph.channel(graph.world,'b')
    wet=graph.op('Saturate',graph.op('Divide',graph.op('Subtract',graph.op('Add',graph.scalar('WaterLevelCm',0),graph.constant(30)),height),graph.constant(50)))
    wet=graph.op('Multiply',wet,graph.op('Multiply',graph.channel(wet_mask,'r'),graph.scalar('CoastalWetnessEnabled',0)))
    outputs[0]=graph.op('Multiply',outputs[0],graph.op('Subtract',graph.constant(1),graph.op('Multiply',wet,graph.constant(.35))))
    outputs[2]=graph.op('Add',graph.op('Multiply',outputs[2],graph.op('OneMinus',wet)),graph.op('Multiply',wet,graph.constant(.24)))
    seabed_mask=graph.sample(weights,graph.uv('Seabed',mask_extent),'mask','SeabedMask')
    support=graph.scalar('SeabedEnabled',0) if context else graph.op('Multiply',graph.channel(seabed_mask,'r'),graph.scalar('SeabedEnabled',0))
    outputs=seabed_surface(graph,outputs,support)
    if wet_film:
        from wet_surface_material import finish_wet_ground
        finish_wet_ground(graph,outputs,mask_extent)
    else:graph.finish(*outputs)
