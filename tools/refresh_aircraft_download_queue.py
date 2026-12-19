"""Combine historical and new source inventories without counting exclusions as work done."""
import datetime
import fnmatch
import json
from pathlib import Path
from intake_aircraft_download_batch import ROOT,save,digest
from aircraft_dispositions import apply_to_queue,load
from source_collections import load as load_collections,require_member,runtime_ids,require_runtime_admission


def apply_runtime_evidence(rows,registered,published_ids,collections=None):
    """Registration alone must not make a downloaded source runtime-verified."""
    collections={} if collections is None else collections
    for row in rows:
        sha=row['source']['sha256'];identifiers=runtime_ids(registered.get(sha,[]));collection=collections.get(sha)
        if len(identifiers)>1 and collection is None:raise ValueError('Multiple runtime models require an explicit source collection')
        expected={m['runtime_id'] for m in collection['members']} if collection else set(identifiers)
        if not set(identifiers)<=expected:raise ValueError('Runtime model is not a reviewed source member')
        if collection:
            row['source_collection_id']=collection['id']
            row['variants']=[dict(key=m['key'],runtime_id=m['runtime_id'],objects=m['objects'],review_decision=m['decision'],reason=m.get('reason'),
                status='runtime_verified' if m['runtime_id'] in identifiers and m['runtime_id'] in published_ids else 'registered_pending_runtime_review' if m['runtime_id'] in identifiers else 'held_for_review' if m['decision']=='held_for_review' else 'pending_review') for m in collection['members']]
        if identifiers:
            row['runtime_ids']=identifiers;row['runtime_id']=identifiers[0] if len(identifiers)==1 else None
            verified=set(identifiers)&published_ids
            row['status']='runtime_verified' if verified==expected else 'partially_runtime_verified' if verified else 'registered_pending_runtime_review'
            row['note']='Runtime verification requires a published checkpoint with passed motion/render and actual visual review.'
        elif row.get('runtime_id') or row.get('runtime_ids') or row['status'] in ('runtime_verified','partially_runtime_verified','registered_pending_runtime_review'):
            row.update(runtime_id=None,runtime_ids=[],status='pending_review',note='Prior registration is absent from the authoritative registry; published history alone does not restore it.')
    return rows


def main():
    def read(p):return json.loads((ROOT/p).read_bytes())
    policy=read('data/assets/download_batch_policy.json')
    intake=read('reports/aircraft_download_batch2_intake.json')
    inventory=read('reports/aircraft_download_batch2_inventory.json')
    assert intake['passed'] and inventory['complete']
    dispositions=read('data/assets/aircraft_dispositions.json');existing={r['source_sha256'] for r in dispositions['sources']}
    rows=[dict(r,download_batch='initial_47',asset_class='aircraft') for r in read('reports/aircraft_work_queue.json')['aircraft']]
    inspected={b['source']['sha256']:b for a in inventory['results'] if a['passed'] for b in a['results']}
    observation_path='reports/aircraft_download_batch2_source_license_observations.json'
    observations={r['source_sha256']:r for r in read(observation_path)['models']} if (ROOT/observation_path).exists() else {}
    converted={};issues={}
    validation_path='reports/aircraft_download_batch2_migration_validation.json'
    migration_path='reports/aircraft_download_batch2_legacy_migration.json'
    if (ROOT/validation_path).exists():
        v=read(validation_path)
        if v['passed']:converted={r['source']['sha256']:r for r in v['results']}
    if (ROOT/migration_path).exists():issues={r['source']['sha256']:r['error'].splitlines()[-1] for r in read(migration_path)['errors']}
    cycles_path='reports/download2_cycles_frozen_validation.json'
    cycles={}
    internal={};internal_finishes={};title_holds={}
    internal_path='reports/internal_aircraft_geometry_validation.json'
    if (ROOT/internal_path).exists():
        proof=read(internal_path)
        if proof['passed']:internal={r['source']['sha256']:dict(r,proof_evidence=internal_path) for r in proof['results'] if r['passed']}
    versionless_geometry_path='reports/versionless_legacy_geometry_validation.json'
    if (ROOT/versionless_geometry_path).exists():
        proof=read(versionless_geometry_path)
        if proof.get('complete') and proof['passed']:
            internal.update({r['source']['sha256']:dict(r,proof_evidence=versionless_geometry_path) for r in proof['results'] if r['passed']})
    finish_path='reports/internal_aircraft_original_finishes.json'
    if (ROOT/finish_path).exists():
        proof=read(finish_path)
        if proof['passed']:internal_finishes={r['original_source']['sha256']:dict(r,proof_evidence=finish_path) for r in proof['models']}
    legacy_finish_path='reports/versionless_legacy_original_finishes.json'
    if (ROOT/legacy_finish_path).exists():
        proof=read(legacy_finish_path)
        if proof.get('complete') and proof.get('passed') and not proof['errors']:
            internal_finishes.update({r['original_source']['sha256']:dict(r,proof_evidence=legacy_finish_path)
                                     for r in proof['results'] if r['geometry_validation']['passed']})
    if (ROOT/'data/assets/internal_airliner_batch.json').exists():
        title_holds={r['title']:r['reason'] for r in read('data/assets/internal_airliner_batch.json').get('held',[])}
    if (ROOT/cycles_path).exists():
        validation=read(cycles_path)
        if validation['passed']:cycles={r['source']['sha256']:r for r in validation['results']}
    reconstruction_path='reports/download2_cycles_pbr_reconstruction.json'
    reconstructed={}
    if (ROOT/reconstruction_path).exists():
        proof=read(reconstruction_path)
        if proof['passed']:reconstructed={r['original_source']['sha256']:r for r in proof['models'] if r['passed']}
    authored_path='reports/cycles_light_flight_authoring.json'
    authored={}
    if (ROOT/authored_path).exists():
        proof=read(authored_path)
        if proof['passed']:authored={r['original_source']['sha256']:r for r in proof['models'] if r['passed']}
    holds={}
    if (ROOT/'data/assets/cycles_light_batch.json').exists():
        for hold in read('data/assets/cycles_light_batch.json').get('held',[]):
            recipe=read('data/assets/recipes/'+hold['id'].lower()+'.json')
            holds[recipe['original_source']['sha256']]=hold['reason']
    for container in intake['results']:
        rights=container['rights']
        for source in container['new_model_files']:
            sha=source['sha256'];license_id=rights['license_id'] or ''
            excluded=license_id in policy['excluded_licenses'] or any(fnmatch.fnmatchcase(license_id,p) for p in policy.get('excluded_license_patterns',[]))
            if excluded and sha not in existing:
                dispositions['sources'].append(dict(title=rights['title'],source_sha256=sha,decision='excluded',reason=policy['reason'],
                    evidence=[f['file'] for f in container['files'] if 'license' in f['archive_entry'].lower()]+['data/assets/download_batch_policy.json'],
                    reconsideration='Only reconsider following an explicit user change to the exclusion policy and an independent rights review.',
                    original_download_preserved=True,runtime_admitted=False,redistribution_approved=False))
                existing.add(sha)
            status='excluded' if excluded else ('license_evidence_pending' if rights['license_id'] is None else 'component_review_pending')
            detail=inspected.get(sha)
            rows.append(dict(title=rights['title'],source=source,runtime_id=None,status=status,download_batch='additional_87',
                asset_class='ship' if rights['title']=='USS Nimitz Supercarrier' else 'aircraft',rights=rights,
                source_inspected=detail is not None,geometry_issue_count=len(detail['geometry_issues']) if detail else None,
                note='Source inspection does not establish geometry, material, scale, motion or native acceptance for this model.'))
            if sha in observations:
                rows[-1]['source_page_license']=observations[sha]
                if rights['license_id'] is None:rows[-1]['note']='Source-page license family observed; exact grant version and component/author review remain pending.'
            if sha in converted:rows[-1]['material_migration']=dict(passed=True,evidence=validation_path,scope='Technical preservation only; rights, metric scale, selected parts, appearance and motion remain pending.')
            elif sha in issues:rows[-1]['material_migration']=dict(passed=False,issue=issues[sha],evidence=migration_path)
            if sha in cycles:
                proof=cycles[sha]
                rows[-1]['cycles_review_preservation']=dict(passed=True,evidence=cycles_path,
                    checked_vertices=proof['vertices'],checked_uv_corners=proof['checked_uv_corners'],
                    scope='Technical review-copy preservation. Explicit PBR reconstruction, component rights, scale, motion and Unreal acceptance remain pending.')
            if sha in internal:
                proof=internal[sha];assert digest(ROOT/proof['derived']['file'])==proof['derived']['sha256'],'Internal geometry review copy changed without new proof'
                rows[-1]['internal_geometry_preservation']=dict(passed=True,evidence=proof['proof_evidence'],derived=proof['derived'],checked_vertices=proof['vertices'],checked_uv_corners=proof['checked_uv_corners'],scope='Every frozen indexed vertex/UV checked against original-version snapshot. Source shader rendering disconnected and images omitted; no material-equivalence,rights or runtime claim.')
            if sha in internal_finishes:
                proof=internal_finishes[sha];assert digest(ROOT/proof['derived']['file'])==proof['derived']['sha256'],'Original-finish review copy changed without new authoring receipt'
                rows[-1]['original_finish_review']=dict(passed=True,evidence=proof['proof_evidence'],derived=proof['derived'],scope='Original scalar finish reconstruction and source-anatomy review. Separate rights,part/metric selection,motion and native acceptance required.')
            if sha in reconstructed:
                proof=reconstructed[sha]
                assert digest(ROOT/proof['derived']['file'])==proof['derived']['sha256'],'Reconstructed material copy changed without new proof'
                rows[-1]['cycles_material_reconstruction']=dict(passed=True,evidence=reconstruction_path,derived=proof['derived'],
                    scope='Explicit color, normal and emission reconstruction with appearance priors; separate scale/configuration/native/visual acceptance required.')
            if sha in authored:
                proof=authored[sha]
                assert digest(ROOT/proof['derived']['file'])==proof['derived']['sha256'],'Flight copy changed without new authoring receipt'
                rows[-1]['flight_copy_authoring']=dict(passed=True,evidence=authored_path,derived=proof['derived'],changes=proof['changes'],
                    scope='Recorded part/geometry cleanup only; not visual or native acceptance.')
            if sha in holds:
                rows[-1].update(status='held_for_geometry_review',hold_reason=holds[sha])
            if rights['title'] in title_holds:
                rows[-1].update(status='held_for_configuration_review',hold_reason=title_holds[rights['title']])
    assert len({r['source']['sha256'] for r in rows})==len(rows),'Duplicate model across batches'
    # Private preparation progress is distinct from grant/runtime admission.
    motion_path='reports/pending_aircraft_motion_inventory.json'
    rotor_path='reports/pending_rotor_review_authoring.json'
    motion={};rotor_copies={}
    if (ROOT/motion_path).exists():
        proof=read(motion_path)
        if proof.get('passed') and proof.get('complete'):
            motion={r['original_source']['sha256']:r for r in proof['models']}
    if (ROOT/rotor_path).exists():
        proof=read(rotor_path)
        if proof.get('passed'):
            rotor_copies={r['original_source']['sha256']:r for r in proof['models']}
    for row in rows:
        sha=row['source']['sha256']
        if sha in motion:
            proof=motion[sha]
            assert digest(ROOT/proof['source']['file'])==proof['source']['sha256']
            row['private_motion_inventory']=dict(evidence=motion_path,
                candidates=len(proof['candidates']),omitted_motion_name_candidates=proof['omitted_motion_name_candidates'],
                scope='Source-unit geometric diagnostics only; names are not verified motion roles. No grant or runtime admission.')
        if sha in rotor_copies:
            proof=rotor_copies[sha]
            assert digest(ROOT/proof['derived']['file'])==proof['derived']['sha256']
            row['private_configuration_review']=dict(evidence=rotor_path,derived=proof['derived'],selection=proof['selection'],
                restored_coarse_preview_omissions=proof['restored_coarse_preview_omissions'],
                removed_face_unreferenced_vertices=sum(len(p['pruning']['removed_vertices']) for p in proof['proof']),
                scope='Private geometry copy with explicit omitted-part restoration and remapped UV/material proof. Source units only; license,SI,motion and native acceptance remain separate.')
    metadata_path='reports/blendswap_pending_metadata_bound.json'
    if (ROOT/metadata_path).exists():
        metadata=read(metadata_path)
        assert metadata['complete'] and metadata['downloads']==0 and metadata['assets_promoted']==0
        indexed={r['source']['sha256']:r for r in metadata['results']}
        duplicate_path='reports/blendswap_duplicate_filename_correspondence.json'
        duplicate_proof=read(duplicate_path) if (ROOT/duplicate_path).exists() else {}
        duplicates={r['source']['sha256']:r for r in duplicate_proof.get('results',[])} if duplicate_proof.get('passed') else {}
        for row in rows:
            proof=indexed.get(row['source']['sha256'])
            if proof is None:continue
            assert proof['source']==row['source'] and digest(ROOT/row['source']['file'])==row['source']['sha256']
            row['current_publisher_metadata']=dict(evidence=metadata_path,asset_id=proof['asset']['id'],
                source_url=proof['asset']['url'],declared_license=proof['asset']['license'],supplied_account=proof['asset']['author'],
                matching_filename_and_size_file_ids=proof['matching_filename_and_size_file_ids'],
                possible_browser_duplicate_name_file_ids=proof['possible_browser_duplicate_name_file_ids'],
                publisher_content_hash_available=False,selected_for_redistribution=False,
                scope='Current versioned uploader declaration; preserve supplied attribution. Component ownership/grant selection,metric/motion and native acceptance remain separate.')
            if row['status']=='license_evidence_pending':
                row['status']='component_review_pending' if proof['matching_filename_and_size_file_ids'] else 'file_correspondence_review_pending'
                row['note']='Current versioned publisher metadata observed. Original intake evidence preserved; selected mesh component rights and actual source correspondence require review before grant selection.'
            duplicate=duplicates.get(row['source']['sha256'])
            if duplicate:
                assert duplicate['passed'] and duplicate['source']==row['source'] and len(duplicate['candidates'])==2
                assert all(c['matches_original'] and c['sha256']==row['source']['sha256'] for c in duplicate['candidates'])
                row['current_publisher_metadata']['local_duplicate_correspondence']=dict(evidence=duplicate_path,
                    names=[c['name'] for c in duplicate['candidates']],sha256=row['source']['sha256'],
                    scope='Original and browser-suffixed user downloads have identical content. Publisher content hash remains unavailable; component grant selection is separate.')
                if row['status']=='file_correspondence_review_pending':row['status']='component_review_pending'
    published_ids=set();shared=read('reports/shared_asset_pipeline_checkpoint.json')
    for path in shared['runtime_checkpoints']:
        checkpoint=read(path)
        if checkpoint.get('passed') and checkpoint.get('visual_review',{}).get('passed'):
            identifiers=checkpoint.get('models',[checkpoint['model']] if 'model' in checkpoint else [])
            assert identifiers,'Passed runtime checkpoint has no model identities'
            published_ids.update(identifiers)
    registered={};runtime_grants={};collections=load_collections();all_registered=set()
    assert set(collections)<={r['source']['sha256'] for r in rows},'Collection source is absent from the download inventory'
    for entry in read('data/assets/vehicles/shared_fleet_entries.json')['entries']:
        prepared=read(entry['manifest']);recipe=read(prepared.get('recipe_file','data/assets/recipes/'+entry['id'].lower()+'.json'))
        require_member(recipe,collections)
        require_runtime_admission(recipe);require_runtime_admission(prepared)
        sha=recipe['original_source']['sha256'];assert entry['id'] not in all_registered,'Duplicate registered model identity'
        if sha in registered:assert sha in collections,'Multiple runtime entries require an explicit source collection'
        registered.setdefault(sha,[]).append(entry['id']);all_registered.add(entry['id'])
        rights=recipe['rights'];runtime_grants.setdefault(sha,{})[entry['id']]=dict(license_id=rights['license_id'],author=rights.get('author'),source_url=rights['source_url'],license_url=rights['license_url'],recipe=prepared.get('recipe_file','data/assets/recipes/'+entry['id'].lower()+'.json'),scope='Specific selected recipe grant; original intake observations remain unchanged.')
    apply_runtime_evidence(rows,registered,published_ids,collections)
    for row in rows:
        grants=runtime_grants.get(row['source']['sha256'])
        if grants:
            row['runtime_grants']=grants
            if len(grants)==1:row['runtime_grant']=next(iter(grants.values()))
    save(ROOT/'data/assets/aircraft_dispositions.json',dispositions)
    counts=apply_to_queue(rows)
    counts.update(runtime_verified_sources=counts['runtime_verified'],partially_runtime_verified_sources=sum(r['status']=='partially_runtime_verified' for r in rows),
                  runtime_verified_models=sum(len(set(r.get('runtime_ids',[]))&published_ids) for r in rows),registered_models=len(all_registered))
    known_candidates=sum(len(r['variants']) if r.get('variants') else 1 for r in rows)
    save(ROOT/'reports/aircraft_download_queue.json',dict(schema_version=2,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        total_source_models=len(rows),total_source_files=len(rows),known_model_candidates=known_candidates,count_scope='runtime_verified and unresolved count source files. runtime_verified_models counts distinct published aircraft. Partial source collections remain unresolved until every member is verified.',
        counts=counts,aircraft=sum(r['asset_class']=='aircraft' for r in rows),ships=sum(r['asset_class']=='ship' for r in rows),
        models=rows,work_order=['Finish aircraft batches; skip user-excluded SA models.','Improve storm water, foam and large-scale repetition.','Add cloud controls and expanded low-detail surroundings.'],
        cloud_request=['Realistic appearance below, inside and above clouds.','Coverage/type, base/top altitude, density, wind, lighting and quality controls; deterministic export configuration.'],
        surroundings_request=['Expand low-fidelity context independently of detailed scene size.','Radius, detail and cache limits with performance feedback; on-demand geographic data.']))
    # Keep historical batch status in sync without requiring it to include later sources.
    historical=read('reports/aircraft_work_queue.json')
    apply_runtime_evidence(historical['aircraft'],registered,published_ids,collections)
    historical['disposition_counts']=apply_to_queue(historical['aircraft'],require_all_dispositions=False)
    historical['runtime_verified']=historical['disposition_counts']['runtime_verified']
    historical['remaining']=len(historical['aircraft'])-historical['runtime_verified']
    save(ROOT/'reports/aircraft_work_queue.json',historical)
    print(json.dumps(dict(total_source_models=len(rows),**counts)))


if __name__=='__main__':main()
