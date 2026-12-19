"""Keep aerodynamic wing references separate from the full visual envelope."""
import copy,math

def _number(value):return type(value) in (int,float) and math.isfinite(value)

def _reference(declared,geometry,stored=False):
    fields={'wing_span_m','basis'}|({'dimension_reference_objects'} if stored else set())
    if not isinstance(declared,dict) or set(declared)!=fields:raise ValueError('Invalid aerodynamic reference fields')
    span=declared['wing_span_m'];basis=declared['basis']
    if not _number(span) or not 1<=span<=128 or not isinstance(basis,str) or not basis.strip() or len(basis)>4096:
        raise ValueError('Invalid aerodynamic reference span/basis')
    if not isinstance(geometry,dict):raise ValueError('Aerodynamic reference geometry missing')
    full=geometry.get('dimensions_flu_m');reference=geometry.get('reference_dimensions_flu_m');objects=geometry.get('dimension_reference_objects')
    for dimensions in [full,reference]:
        if not isinstance(dimensions,list) or len(dimensions)!=3 or any(not _number(v) or not 0<v<=300 for v in dimensions):
            raise ValueError('Aerodynamic reference requires explicit selected geometry bounds')
    if not isinstance(objects,list) or not 1<=len(objects)<=256 or any(not isinstance(n,str) or not 1<=len(n)<=128 for n in objects) or len(set(objects))!=len(objects):
        raise ValueError('Aerodynamic reference objects missing or duplicated')
    if any(r>f+1e-4 for r,f in zip(reference,full)) or abs(reference[1]-span)>1e-4:
        raise ValueError('Aerodynamic span differs from selected wing geometry')
    if stored and declared['dimension_reference_objects']!=objects:raise ValueError('Aerodynamic reference object binding changed')
    return dict(wing_span_m=float(span),basis=basis,dimension_reference_objects=copy.deepcopy(objects))

def from_recipe(recipe,geometry):
    if 'aerodynamic_reference' not in recipe:return None
    return _reference(recipe['aerodynamic_reference'],geometry)

def validate_binding(profile,model):
    length=profile.get('reference_length_m');span=profile.get('wing_span_m')
    if not _number(length) or not _number(span) or abs(length-model['length_m'])>1e-4:
        raise ValueError('Aircraft flight profile differs from visual dimensions')
    expected=model['beam_m']
    if 'aerodynamic_reference' in model:
        if profile.get('integration')!='parametric_generic_v1':raise ValueError('Explicit aerodynamic reference requires fixed-wing dynamics')
        geometry=model.get('geometry_reference');reference=_reference(model['aerodynamic_reference'],geometry,stored=True)
        if any(abs(geometry['dimensions_flu_m'][i]-model[k])>1e-4 for i,k in enumerate(['length_m','beam_m','height_m'])):
            raise ValueError('Aerodynamic reference belongs to a different visual envelope')
        expected=reference['wing_span_m']
    if not _number(expected) or abs(span-expected)>1e-4:raise ValueError('Aircraft flight profile aerodynamic span mismatch')
    return expected
