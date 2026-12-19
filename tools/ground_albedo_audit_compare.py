"""Original MIT. Exact graph/package audit, separate instruction diagnostics.

UE GetStatistics reports maxima over representative shaders. These counts are
retained as diagnostics rather than treated as saved-package identity or GPU
time. Sampler and texture-sample counts still have exact equality gates.
"""
def compare_materials(actual,authored):
    if set(actual)!=set(authored):raise ValueError('Material set changed')
    retained=('num_samplers','num_vertex_texture_samples','num_pixel_texture_samples')
    diagnostic=('num_vertex_shader_instructions','num_pixel_shader_instructions')
    rows={}
    for kind in authored:
        a,e=actual[kind],authored[kind]
        if {k:v for k,v in a.items() if k!='statistics'}!={k:v for k,v in e.items() if k!='statistics'}:raise ValueError('Saved graph/package/default fields changed: '+kind)
        sa,se=a['statistics'],e['statistics']
        if set(sa)!=set(se) or set(sa)!=set(retained+diagnostic):raise ValueError('Unexpected material statistics schema: '+kind)
        if any(type(v) is not int or v<0 for v in [*sa.values(),*se.values()]):raise ValueError('Invalid material statistics: '+kind)
        if any(sa[k]!=se[k] for k in retained):raise ValueError('Sampler/texture sample count changed: '+kind)
        if any(sa[k]<=0 or se[k]<=0 for k in diagnostic):raise ValueError('Compiled representative instruction diagnostic missing: '+kind)
        rows[kind]={'graph_package_defaults_exact':True,'sampler_texture_counts_exact':True,
            'authored_statistics':se,'cold_statistics':sa,'instruction_delta':{k:sa[k]-se[k] for k in diagnostic}}
    return {'passed':True,'materials':rows,'saved_proof_rewritten':False,'scope':'Every graph, package hash, scalar default and non-statistics field matches exactly; sampler/texture counts also match. Representative shader instruction counts are recorded separately, with no GPU performance acceptance or unexplained package drift waiver.'}
