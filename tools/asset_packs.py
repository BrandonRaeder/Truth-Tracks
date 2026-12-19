"""Shared asset-pack eligibility, distinct from geometry/physics admission."""
import re
PROFILES={'cc0_core','commercial_ccby','personal_noncommercial'}

def classify(license_id):
    if license_id in ('CC0-1.0','PUBLIC-DOMAIN-VERIFIED'):return 'cc0_core'
    if re.fullmatch(r'CC-BY-(2\.0|2\.5|3\.0|4\.0)',license_id or ''):return 'commercial_ccby'
    if re.fullmatch(r'CC-BY-NC-(2\.0|2\.5|3\.0|4\.0)',license_id or ''):return 'personal_noncommercial'
    return None

def evaluate(record,profile):
    if profile not in PROFILES:raise ValueError('Unknown asset profile')
    rights=record.get('rights',{});pack=classify(rights.get('license_id'))
    reasons=[]
    if pack is None:reasons.append('Unresolved or excluded license, including GPL, ShareAlike and ND without an independently compatible grant')
    if not rights.get('source_url') or not rights.get('license_url') or not rights.get('evidence'):reasons.append('Missing specific source/license evidence')
    if pack in ('commercial_ccby','personal_noncommercial') and not rights.get('author'):reasons.append('Missing attribution author')
    if pack=='personal_noncommercial' and profile!='personal_noncommercial':reasons.append('Noncommercial pack disabled in this profile')
    if pack=='commercial_ccby' and profile=='cc0_core':reasons.append('Attribution pack disabled in CC0-only profile')
    if rights.get('conflicting_terms') or rights.get('third_party_rights_pending',True):reasons.append('Component or third-party rights review pending')
    allowed=not reasons
    return dict(allowed=allowed,pack=pack,profile=profile,reasons=reasons,
                commercial_use=allowed and pack!='personal_noncommercial',
                training_scope='Noncommercial only; retain the source conditions in every run/dataset manifest' if pack=='personal_noncommercial' else 'Subject to the specific asset grant and retained credits')

def credits(record,changes):
    rights=record['rights']
    return dict(asset_id=record['id'],title=record.get('title',record['id']),author=rights.get('author'),
                source_url=rights['source_url'],license_id=rights['license_id'],license_url=rights['license_url'],
                changes=list(changes),notice=rights.get('notice'),evidence=rights['evidence'])
