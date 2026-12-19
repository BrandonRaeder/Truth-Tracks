"""Shared three-scale photographic context colour, in world centimetres."""
import unreal


def context_colour(g, texture, offset=(0, 0)):
    point = g.op('Add', g.xy, g.constant(offset))

    def uv(prefix):
        origin = g.vector(prefix+'Origin', (0, 0, 0, 0))
        size = g.vector(prefix+'Size', (1, 1, 1, 1))
        xy = []
        for value in (origin, size):
            node = g.node('ComponentMask', r=True, g=True, b=False, a=False)
            g.connect(value, node, '')
            xy.append(node)
        return g.op('Divide', g.op('Subtract', point, xy[0]), xy[1])

    inner = g.sample(texture, uv('InnerImage'), 'color', 'InnerTexture')
    mid = g.sample(texture, uv('CollarImage'), 'color', 'CollarTexture')
    outer = g.sample(texture, uv('OuterImage'), 'color', 'TerrainTexture')
    distance = g.node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT1,
                      code='float2 d=max(max(Minimum.xy-P,P-Maximum.xy),0);return max(d.x,d.y);')
    inputs = []
    for name in ('P', 'Minimum', 'Maximum'):
        item = unreal.CustomInput(); item.set_editor_property('input_name', name); inputs.append(item)
    distance.set_editor_property('inputs', inputs)
    for name, value in [('P', point), ('Minimum', g.vector('InnerBoundsMin', (-62500, -62500, 0, 0))),
                        ('Maximum', g.vector('InnerBoundsMax', (62500, 62500, 0, 0)))]:
        g.connect(value, distance, name)

    def blend(a, b, start, end):
        fade = g.node('SmoothStep'); g.connect(start, fade, 'Min'); g.connect(end, fade, 'Max'); g.connect(distance, fade, 'Value')
        result = g.node('LinearInterpolate'); g.connect(a, result, 'A'); g.connect(b, result, 'B'); g.connect(fade, result, 'Alpha')
        return result

    near = blend(inner, mid, g.constant(0), g.constant(500))
    return blend(near, outer, g.scalar('CollarFadeStartCm', 10000), g.scalar('CollarFadeEndCm', 24000))
