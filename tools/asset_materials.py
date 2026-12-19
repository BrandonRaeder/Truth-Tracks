"""Material contract shared by Blender preparation and Unreal reconstruction."""
import math
import re


def texture_fields(spec):
    return [key for key in ('base_color_texture', 'normal_texture', 'roughness_texture', 'metallic_texture') if spec.get(key)]


def validate(spec):
    if not isinstance(spec, dict):
        raise ValueError('Material must be an object')
    color = spec.get('base_color')
    if not isinstance(color, list) or len(color) != 3:
        raise ValueError('Three base-color components required')
    for value in color + [spec.get('metallic'), spec.get('roughness'), spec.get('opacity', 1.)]:
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Material values must be finite in [0,1]')
    if spec.get('base_color_encoding', 'srgb') not in ('srgb', 'linear'):
        raise ValueError('Explicit sRGB or linear texture encoding required')
    if spec.get('alpha_mode', 'opaque') not in ('opaque', 'blend'):
        raise ValueError('Unsupported alpha mode; texture masks require a separate recipe')
    if spec.get('alpha_mode', 'opaque') == 'opaque' and spec.get('opacity', 1.) != 1.:
        raise ValueError('Nonopaque material requires explicit blend mode')
    if 'two_sided' in spec and type(spec['two_sided']) is not bool:
        raise ValueError('Two-sided surface flag must be a boolean')
    if 'uv_layer' in spec and (not isinstance(spec['uv_layer'], str) or not 0 < len(spec['uv_layer']) < 128):
        raise ValueError('Invalid source UV layer')
    for key in texture_fields(spec):
        record=spec[key]
        if not isinstance(record,dict) or not isinstance(record.get('file'),str) or not record['file'] or not re.fullmatch('[0-9a-f]{64}',record.get('sha256','')):
            raise ValueError('Texture requires a specific file and SHA256 receipt')
    for role in ('roughness','metallic'):
        if role+'_texture' in spec:
            if spec.get(role+'_encoding','linear')!='linear':raise ValueError('Scalar material maps require linear encoding')
            if spec.get(role+'_channel','r') not in ('r','g','b','a'):raise ValueError('Explicit scalar map channel must be r,g,b or a')
        elif role+'_channel' in spec or role+'_encoding' in spec:raise ValueError('Scalar map parameters require a texture')
    if 'normal_texture' in spec:
        if spec.get('normal_convention') not in ('opengl','directx'):
            raise ValueError('Normal map requires an explicit OpenGL or DirectX convention')
        strength=spec.get('normal_strength',1.)
        if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=2:
            raise ValueError('Normal strength must be finite in [0,2]')
    elif 'normal_convention' in spec or 'normal_strength' in spec:
        raise ValueError('Normal parameters require a normal texture')
    if 'specular' in spec:
        value=spec['specular']
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError('Specular must be finite in [0,1]')
    if 'emissive_color' in spec:
        color=spec['emissive_color'];strength=spec.get('emissive_strength',1.)
        if not isinstance(color,list) or len(color)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in color):
            raise ValueError('Emission requires three finite linear RGB components in [0,1]')
        if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=10000:
            raise ValueError('Emission strength must be finite in [0,10000]')
    elif 'emissive_strength' in spec:
        raise ValueError('Emission strength requires an emissive color')
    return spec
