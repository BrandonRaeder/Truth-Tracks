"""Record reviewed source choices and original finishes for the four eligible jets."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_bytes())
def receipt(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p
    return dict(file=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save(p,value):(ROOT/p).write_text(json.dumps(value,indent=2)+'\n')

def main():
    migrations={r['title']:r for r in read('reports/blendswap_material_migration.json')['results']}
    sources={r['rights']['title']:r for r in read('reports/blendswap_intake.json')['results']}
    results=[]
    for spec in read('data/assets/jet_batch.json')['models']:
        if spec.get('hold_reason'):continue
        identifier=spec['id'];migration=migrations[spec['title']];source=sources[spec['title']]
        selection=read('data/assets/review_selections/'+identifier+'_Exterior.json')
        objects=[o for o in migration['objects'] if o['name'] in selection['objects']]
        plain=identifier in ['BlendSwap_AlphaJet','BlendSwap_Falcon50']
        overrides={o['name']:'TT_Original_Rubber' for o in objects if plain and o['name'].startswith('roue')}
        overrides.update({o['name']:'TT_Original_DarkMetal' for o in objects if plain and o['name'].startswith('helice')})
        names={overrides.get(o['name'],name) for o in objects for name in o['materials']}
        materials={};omitted=[]
        for mat in migration['materials']:
            if mat['name'] not in names:continue
            alpha=mat['alpha'];item=dict(base_color=mat['diffuse_color'],metallic=0.,roughness=.36 if alpha>=1 else .08,
                opacity=alpha,alpha_mode='opaque' if alpha>=1 else 'blend')
            if mat.get('image_file'):
                image=next(i for i in migration['images'] if i['original_name']==mat['original_image'])
                if plain and mat['original_image']=='texture.png':
                    omitted.append(dict(**receipt(mat['image_file']),reason='Separate Laurent HAYVEL paint credit' if identifier=='BlendSwap_AlphaJet' else 'FlightGear-branded exterior replaced with original plain finish'))
                    item['base_color']=[.32,.37,.42] if identifier=='BlendSwap_AlphaJet' else [.82,.82,.80]
                else:
                    assert image['original_colorspace'] in ['sRGB','Raw','Non-Color'], 'Color-space conversion needs explicit review'
                    item.update(base_color_texture=receipt(mat['image_file']),uv_layer=mat['uv_layer'],base_color_encoding='srgb' if image['original_colorspace']=='sRGB' else 'linear')
            materials[mat['name']]=item
        for name in set(overrides.values()):
            materials[name]=dict(base_color=[.025]*3 if name.endswith('Rubber') else [.08]*3,
                metallic=0. if name.endswith('Rubber') else .65,roughness=.75 if name.endswith('Rubber') else .3,opacity=1.,alpha_mode='opaque')
        assert set(materials)==names
        evidence=[dict(file=f['file'],sha256=f['sha256']) for f in source['files'] if f['archive_entry'].endswith(('BLENDSWAP_LICENSE.txt','Read-Me.txt'))]
        review=dict(schema_version=1,asset=spec['title'],archive=source['archive'],source=migration['source'],selected_grant='CC0-1.0',
            author='Emmanuel BARANGER (Helijah)',source_url=source['rights']['source_url'],evidence=evidence,
            decision='Select the separately supplied CC0 grant for these named meshes and retained texture files; preserve the GPL author notice as additional provenance.',
            basis=['Archive CC0 notice identifies Helijah; the source Read-Me identifies Emmanuel BARANGER (helijah).',
                   'Explicit exterior/basic interior selection excludes detailed instrument meshes, fonts and source scripts.',
                   'Retained exterior textures for Arado and Mirage visibly credit BARANGER. Original plain materials replace the separately credited Alpha Jet livery and branded Falcon exterior.'],
            selected_objects=selection['objects'],retained_texture_files=list({m['base_color_texture']['file']:m['base_color_texture'] for m in materials.values() if m.get('base_color_texture')}.values()),
            omitted_textures=omitted,third_party_rights_pending=False,source_redistribution_review_complete=True,
            scope='Asset-specific grant selection, not blanket clearance for unrelated components or trademark/endorsement rights. Static landing-gear-down geometry; flight admission remains separate.')
        review_path='data/assets/rights_reviews/'+identifier.lower()+'.json';save(review_path,review);evidence.append(receipt(review_path))
        recipe=dict(schema_version=1,id=identifier,title=spec['title']+(' (original plain finish)' if plain else ''),asset_class='aircraft',profile='cc0_core',
            source=migration['derived'],original_source=migration['source'],nanite=False,
            rights=dict(license_id='CC0-1.0',source_url=source['rights']['source_url'],license_url='https://creativecommons.org/publicdomain/zero/1.0/',author=review['author'],evidence=evidence,third_party_rights_pending=False,conflicting_terms=False,notice='Independent CC0 source grant selected; retained GPL notice and omitted texture decisions in asset review.'),
            geometry=selection['geometry'],components=[dict(role='Body',motion='static',objects=selection['objects'])],materials=materials,object_material_overrides=overrides,
            configuration='Source saved pose: landing gear down. Geometry preparation only; retractable gear/cruise configuration is not yet accepted.',
            changes=['Selected exterior/basic cabin meshes and uniform SI normalization.','Original plain paint, rubber and turbine finishes replace omitted branded or separately credited textures.' if plain else 'Source livery retained; explicit appearance-prior PBR conversion.'])
        recipe_path='data/assets/recipes/'+identifier.lower()+'.json';save(recipe_path,recipe)
        results.append(dict(id=identifier,recipe=recipe_path,objects=len(objects),materials=len(materials),omitted_textures=omitted))
    save('reports/jet_batch_recipes.json',dict(passed=True,models=results,held=[s for s in read('data/assets/jet_batch.json')['models'] if s.get('hold_reason')]))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
