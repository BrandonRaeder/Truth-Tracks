"""Original MIT. Isolated, pinned extension of the existing original ground graph.

No file or accepted asset is rewritten. The reviewed AST insertion is confined
to the grass/soil role macro immediately before the existing detail blend.
"""
import ast,hashlib,inspect
CANONICAL_SHA256='30cccb889636422e6ecd45850515e8856826194fa0ead7910855964917a08e33'
MATERIAL_NAMES={k:'M_'+name+'AlbedoV1' for k,name in {'core':'GroundSurface','wet':'WetGround','context':'ContextSurface','core_urban':'GroundSurfaceUrban','wet_urban':'WetGroundUrban','context_urban':'ContextSurfaceUrban'}.items()}
PATHS={k:'/Game/Materials/GroundAlbedoV1/'+n for k,n in MATERIAL_NAMES.items()}

def extended_author(canonical,contracts):
    from pathlib import Path
    from ground_albedo_material import author_macro
    assert hashlib.sha256(Path(canonical.__file__).read_bytes()).hexdigest()==CANONICAL_SHA256,'Accepted canonical graph changed: review a new adapter version'
    tree=ast.parse(inspect.getsource(canonical.author_ground));matches=0
    for node in ast.walk(tree):
        if not isinstance(node,ast.For) or not isinstance(node.iter,ast.Call) or not isinstance(node.iter.func,ast.Name) or node.iter.func.id!='zip':continue
        try:roles=ast.literal_eval(node.iter.args[0])
        except (ValueError,TypeError):continue
        if roles!=('grass','soil','sand','gravel'):continue
        node.body[:0]=ast.parse("role_macro = ground_albedo_macro(graph, role, role_macro, GROUND_ALBEDO_CONTRACTS[role]) if role in ('grass','soil') else role_macro").body;matches+=1
    assert matches==1,'The single reviewed role-loop anchor is missing/ambiguous'
    namespace=dict(vars(canonical),ground_albedo_macro=author_macro,GROUND_ALBEDO_CONTRACTS=contracts)
    exec(compile(ast.fix_missing_locations(tree),__file__+':isolated_author_ground','exec'),namespace)
    return namespace['author_ground']
