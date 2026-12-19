"""Original MIT. Isolated versioned adapter; no V1-pinned source rewrites."""
import ast,hashlib,inspect
from pathlib import Path
CANONICAL_SHA256='30cccb889636422e6ecd45850515e8856826194fa0ead7910855964917a08e33'
NAMES={k:'M_'+n+'AppearanceV2' for k,n in {'core':'GroundSurface','wet':'WetGround','context':'ContextSurface','core_urban':'GroundSurfaceUrban','wet_urban':'WetGroundUrban','context_urban':'ContextSurfaceUrban'}.items()}
PATHS={k:'/Game/Materials/GroundAppearanceV2/'+n for k,n in NAMES.items()}
def extended_author(canonical,contracts,prior):
    import ground_appearance_material as material
    import urban_ground_material as urban
    from ground_albedo_material import author_macro
    assert hashlib.sha256(Path(canonical.__file__).read_bytes()).hexdigest()==CANONICAL_SHA256,'Pinned canonical graph changed; review adapter version'
    material.configure(prior,urban);tree=ast.parse(inspect.getsource(canonical.author_ground));counts=dict(roles=0,residual=0,urban=0)
    for node in ast.walk(tree):
        if isinstance(node,ast.comprehension) and ast.unparse(node.iter)=='(aerial, graph.constant((0, 0, 1)), graph.constant(0.95))':
            node.iter=ast.parse('appearance_samples(graph,aerial,weights,mask_extent)',mode='eval').body;counts['residual']+=1
        if isinstance(node,ast.ImportFrom) and node.module=='urban_ground_material':node.module='ground_appearance_material';counts['urban']+=1
        if isinstance(node,ast.For) and isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Name) and node.iter.func.id=='zip':
            try:roles=ast.literal_eval(node.iter.args[0])
            except (TypeError,ValueError):continue
            if roles!=('grass','soil','sand','gravel'):continue
            node.body[:0]=ast.parse("role_macro=ground_albedo_macro(graph,role,role_macro,CONTRACTS[role]) if role in ('grass','soil') else role_macro").body;counts['roles']+=1
    assert counts==dict(roles=1,residual=1,urban=1),'V2 anchors changed: '+str(counts)
    ns=dict(vars(canonical),appearance_samples=material.appearance_samples,ground_albedo_macro=author_macro,CONTRACTS=contracts)
    exec(compile(ast.fix_missing_locations(tree),__file__+':isolated_author_ground','exec'),ns);return ns['author_ground']
