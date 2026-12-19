"""MIT. NAIP public-domain licence evidence: the Planetary Computer collection's rel=license link to fsa.usda.gov titled
'Public Domain' (as before), or - since the collection dropped that link on 2026-10-27 (license 'other', no links) - the
project-held record data/licenses/naip_public_domain_v1.json (USDA FSA policy page; terms unchanged)."""
import json
from pathlib import Path

RECORD = Path(__file__).resolve().parents[1] / 'data/licenses/naip_public_domain_v1.json'


def public_domain(links, collection_license=None):
    """(ok, evidence) for NAIP licence links from the STAC collection."""
    if any(x.get('title') == 'Public Domain' and str(x.get('href', '')).startswith('https://www.fsa.usda.gov/') for x in links or []):
        return True, 'catalog_license_link'
    if not links and collection_license in ('other', 'proprietary', 'public-domain', None) and RECORD.is_file():
        rec = json.loads(RECORD.read_text(encoding='utf-8'))
        if rec.get('license') == 'Public domain' and rec.get('license_url', '').startswith('https://www.fsa.usda.gov/'):
            return True, 'project_record:' + RECORD.relative_to(RECORD.parents[2]).as_posix()
    return False, None
