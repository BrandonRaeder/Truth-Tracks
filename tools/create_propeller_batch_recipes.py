"""Explicit selected geometry, independently granted rights and original finishes."""
import argparse,json
from create_jet_batch_recipes import ROOT, read, receipt, save
from aircraft_dispositions import require_not_excluded


def select_objects(migration, spec):
    candidates=[o for o in migration['objects'] if set(o['source_layers'])&set(spec['layers'])]
    excluded=spec.get('excluded_objects',{})
    assert isinstance(excluded,dict) and set(excluded)<={o['name'] for o in candidates}
    assert all(isinstance(reason,str) and len(reason.strip())>=12 for reason in excluded.values()), 'Exclusions require an explicit reason'
    objects=[o for o in candidates if o['name'] not in excluded]
    assert objects and all(o['geometry_finite'] for o in objects), 'Nonfinite source geometry requires explicit repair or exclusion'
    omitted=[dict(name=o['name'],reason=excluded[o['name']],geometry_finite=o['geometry_finite']) for o in candidates if o['name'] in excluded]
    return objects,omitted


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',default='data/assets/propeller_batch.json');parser.add_argument('--report',default='reports/propeller_batch_recipes.json');args=parser.parse_args()
    batch=read(args.spec);rows=[]
    migration_report=batch.get('migration_report','reports/blendswap_material_migration.json')
    intake_report=batch.get('intake_report','reports/blendswap_intake.json')
    migrations={r['title']:r for r in read(migration_report)['results']}
    sources={r['rights']['title']:r for r in read(intake_report)['results']}
    for spec in batch['models']:
        identifier=spec['id'];migration=migrations[spec['title']];source=sources[spec['title']]
        require_not_excluded(dict(source=migration['source']))
        grant=source['rights']['license_id'];license_url=source['rights']['license_url']
        assert grant in ('CC0-1.0','CC-BY-3.0','CC-BY-4.0'), 'Explicitly reviewed grant required'
        profile='cc0_core' if grant=='CC0-1.0' else 'commercial_ccby'
        objects,omitted_geometry=select_objects(migration,spec)
        names=[o['name'] for o in objects]
        rotor_specs=spec['rotors'] if 'rotors' in spec else [dict(role='Propeller',objects=spec.get('propeller_objects',['helice']),pivot=spec['pivot'],pivot_basis=spec['pivot_basis'],axis_flu=[1,0,0],spin_rpm=spec['rpm'])]
        rotors=[n for r in rotor_specs for n in r['objects']]
        assert len(set(rotors))==len(rotors) and set(rotors)<=set(names)
        from fleet_articulations import validate_parts
        validate_parts(dict(Body={},**{r['role']:dict(motion='rotor',axis_flu=r['axis_flu'],spin_rpm=r['spin_rpm'],phase_rad=r.get('phase_rad',0)) for r in rotor_specs}),True)
        assert len({r['role'] for r in rotor_specs})==len(rotor_specs) and all(r['role']!='Body' for r in rotor_specs)
        overrides={}
        for obj in objects:
            name=obj['name']
            if name in spec.get('retain_textured_objects',[]):continue
            if name.startswith('roue'):overrides[name]='TT_Original_Rubber'
            elif name.startswith('helice') or name in ['echappe','echappes','trous','entreesair','guns','air','moteur','bougies']:overrides[name]='TT_Original_DarkMetal'
            elif name in spec.get('silver_objects',[]):overrides[name]='TT_Original_Silver'
            elif name in spec['accent_objects']:overrides[name]='TT_Original_Accent'
        material_names={overrides.get(o['name'],m) for o in objects for m in o['materials']}
        materials={};omitted=[]
        for mat in migration['materials']:
            if mat['name'] not in material_names:continue
            alpha=mat['alpha'];color=mat['diffuse_color'] if alpha<1 else spec['paint']
            if mat['name'] in spec['interior_materials']:color=[.065,.075,.085]
            materials[mat['name']]=dict(base_color=color,metallic=0.,roughness=.08 if alpha<1 else .38,
                opacity=alpha,alpha_mode='blend' if alpha<1 else 'opaque')
            if mat.get('image_file'):
                if mat['original_image'] in spec.get('retained_images',[]):
                    image=next(i for i in migration['images'] if i['original_name']==mat['original_image'])
                    assert image['original_colorspace'] in ['sRGB','Raw','Non-Color']
                    materials[mat['name']].update(base_color_texture=receipt(mat['image_file']),uv_layer=mat['uv_layer'],base_color_encoding='srgb' if image['original_colorspace']=='sRGB' else 'linear')
                else:omitted.append(dict(**receipt(mat['image_file']),reason='Original scalar PBR replaces this source image; review: '+spec['texture_credit']))
        for name in set(overrides.values()):
            rubber=name.endswith('Rubber');accent=name.endswith('Accent');silver=name.endswith('Silver')
            materials[name]=dict(base_color=spec['accent'] if accent else ([.5,.52,.55] if silver else ([.025]*3 if rubber else [.055]*3)),
                metallic=.7 if silver else (.55 if accent and identifier=='BlendSwap_S6B' else (0. if rubber or accent else .5)),
                roughness=.75 if rubber else .32,opacity=1.,alpha_mode='opaque')
        assert set(materials)==material_names
        license_files=set(source['rights'].get('license_evidence_files',[]))
        evidence=[dict(file=f['file'],sha256=f['sha256']) for f in source['files'] if f['archive_entry'].endswith(('BLENDSWAP_LICENSE.txt','Read-Me.txt')) or f['archive_entry'] in license_files]
        assert len(evidence)>=2,'Named-author grant and component provenance records required'
        assert source['rights']['author'] in ('Helijah',None),'This recipe generator requires a separately reviewed author-specific workflow'
        readmes=[ROOT/f['file'] for f in source['files'] if f['archive_entry'].endswith('Read-Me.txt')]
        assert len(readmes)==1 and 'BARANGER Emmanuel' in readmes[0].read_text(errors='replace'),'Named mesh author must match independently granted source'
        review=dict(schema_version=1,asset=spec['title'],archive=source['archive'],source=migration['source'],selected_grant=grant,
            author='Emmanuel BARANGER (Helijah)',source_url=source['rights']['source_url'],evidence=evidence,
            decision='Select the separately supplied archive '+grant+' grant for the named author meshes. Retain GPL Read-Me as provenance; do not select its GPL grant.',
            basis=['Archive '+grant+' notice identifies Helijah; author Read-Me identifies Emmanuel BARANGER (helijah).',
                'Detailed instruments, font meshes and publisher scripts excluded. Only explicitly reviewed source images retained; other images replaced by original scalar PBR materials.',
                spec.get('rights_basis','Ju87 interior and inner glazing excluded because Read-Me credits Patrizio Melis; no source image or interior texture retained.' if identifier=='BlendSwap_Ju87' else 'All source images omitted, including separately credited paint: '+spec['texture_credit'])],
            selected_objects=names,omitted_geometry=omitted_geometry,retained_texture_files=list({m['base_color_texture']['file']:m['base_color_texture'] for m in materials.values() if m.get('base_color_texture')}.values()),omitted_textures=omitted,third_party_rights_pending=False,
            source_redistribution_review_complete=True,scope='Only named meshes and original finishes; no blanket clearance of source archive components or endorsement rights.')
        review_path='data/assets/rights_reviews/'+identifier.lower()+'.json';save(review_path,review)
        # Copy before append: keep the review evidence free of a circular self-hash.
        recipe=dict(schema_version=1,id=identifier,title=spec['title']+(' (reviewed source paint)' if spec.get('retained_images') else ' (original finish)'),asset_class='aircraft',profile=profile,source=migration['derived'],original_source=migration['source'],nanite=False,
            rights=dict(license_id=grant,source_url=source['rights']['source_url'],license_url=license_url,author=review['author'],evidence=[*evidence,receipt(review_path)],third_party_rights_pending=False,conflicting_terms=False,notice='Independent '+grant+' grant selected for listed meshes; GPL provenance and omitted third-party components recorded in review.'),
            geometry=dict(forward_axis='-X',up_axis='+Z',scale_anchor='width',target_dimensions_m=spec['dimensions'],dimension_tolerance_fraction=.05,origin='bounds_center',dimension_basis=spec['reference'],**({'dimension_reference_objects':spec['dimension_reference_objects']} if 'dimension_reference_objects' in spec else {})),
            components=[dict(role='Body',motion='static',objects=[n for n in names if n not in rotors])]+[dict(role=r['role'],motion='rotor',objects=r['objects'],pivot_source=r['pivot'],axis_flu=r['axis_flu'],pivot_basis=r['pivot_basis']) for r in rotor_specs],
            materials=materials,object_material_overrides=overrides,
            configuration=spec.get('configuration','Fixed gear or fixed floats; propeller separated about reviewed hub axis. No instrument simulation, landing, water contact or gear animation. Ju87 small siren rotor remains static.'),
            changes=['Uniform real-size normalization and explicit static/rotor parts.','Reviewed source paint retained with explicit UV/color-space conversion.' if spec.get('retained_images') else 'Original per-object paint, glass, rubber and metal finishes; no downloaded source images used.','Detailed source instrument meshes excluded. Omitted images/components listed in rights review.'])
        path='data/assets/recipes/'+identifier.lower()+'.json';save(path,recipe)
        rows.append(dict(id=identifier,recipe=path,objects=len(names),materials=len(materials)))
    save(args.report,dict(passed=True,models=rows,held=batch.get('held',[])))
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
