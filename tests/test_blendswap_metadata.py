import io,json,sys,tempfile,unittest,subprocess
from pathlib import Path
from urllib.error import HTTPError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from blendswap_metadata import MetadataClient,MetadataError,RejectRedirects,BYTE_LIMIT,scrub,file_matches,ROOT,load_key

DUMMY='bsk_live_TEST_FIXTURE_ONLY_1234567890'

class Opener:
    def __init__(self,value):self.value=value;self.requests=[]
    def open(self,request,timeout):
        self.requests.append(request)
        if isinstance(self.value,Exception):raise self.value
        return io.BytesIO(self.value if isinstance(self.value,bytes) else json.dumps(self.value).encode())

class MetadataTests(unittest.TestCase):
    def test_only_free_read_routes_and_no_secret_urls(self):
        opener=Opener(dict(data=[]));client=MetadataClient(DUMMY,opener,minimum_interval_s=0)
        for path in ['/licenses','/assets','/assets/123','/assets/123/files']:client.get(path)
        for request in opener.requests:
            self.assertEqual(request.method,'GET');self.assertIsNone(request.data)
            self.assertNotIn(DUMMY,request.full_url)
            self.assertEqual(request.get_header('Authorization'),'Bearer '+DUMMY)
        for path in ['/downloads','/studio/generations','/uploads','/me','https://other.test/assets','/assets/1?key=x','/assets/../downloads']:
            with self.assertRaises(MetadataError):client.get(path)
        self.assertEqual(len(opener.requests),4)
        with self.assertRaises(MetadataError):client.get('/assets',dict(q=DUMMY))
        with self.assertRaises(MetadataError):client.get('/assets',dict(key='x'))

    def test_redirects_cannot_forward_credentials(self):
        with self.assertRaisesRegex(MetadataError,'redirects'):
            RejectRedirects().redirect_request(None,None,302,'Found',{},'https://other.test/key')

    def test_untrusted_responses_are_bounded_and_errors_do_not_echo_key(self):
        for value in [b' '* (BYTE_LIMIT+1),b'bad json',dict(other='data')]:
            with self.assertRaises(MetadataError):MetadataClient(DUMMY,Opener(value)).get('/assets')
        error=HTTPError('https://blendswap.com',401,DUMMY,{},io.BytesIO(DUMMY.encode()))
        with self.assertRaises(MetadataError) as caught:MetadataClient(DUMMY,Opener(error)).get('/licenses')
        self.assertNotIn(DUMMY,str(caught.exception))

    def test_response_redaction_and_request_budget(self):
        opener=Opener(dict(data=dict(description=DUMMY,authorization=DUMMY,url='https://example.test/file?token=hidden',download_url='https://signed.test',**{DUMMY:'echoed field name'})))
        client=MetadataClient(DUMMY,opener,max_calls=1)
        result=client.get('/licenses');self.assertNotIn(DUMMY,json.dumps(result))
        self.assertNotIn('hidden',json.dumps(result));self.assertNotIn('download_url',result['data'])
        with self.assertRaisesRegex(MetadataError,'budget'):client.get('/licenses')
        self.assertEqual(len(opener.requests),1)

    def test_filename_size_correspondence_never_claims_content_identity(self):
        asset=dict(files=[dict(id=8,filename='Aircraft.blend',size_bytes=4000),dict(id=9,filename='Other.blend',size_bytes=4000)])
        self.assertEqual(file_matches(asset,dict(file='source/AIRCRAFT.blend',bytes=4000)),[8])
        self.assertEqual(file_matches(asset,dict(file='source/Aircraft.blend',bytes=4001)),[])
        self.assertEqual(file_matches(asset,dict(file='intake/source.blend',archive_entry='package/Aircraft.blend',bytes=4000)),[8])
        self.assertEqual(file_matches(asset,dict(file='intake/source.blend',archive_entry='package/Other.blend',bytes=4001)),[])

    def test_missing_or_untrusted_credential_path_stops_before_network(self):
        with self.assertRaises(MetadataError):load_key(ROOT/'data/not_a_credential')

    @unittest.skipUnless(sys.platform=='win32','Windows DPAPI control')
    def test_windows_protection_round_trip_uses_only_a_dummy_fixture(self):
        secrets=(ROOT/'.secrets').resolve();self.assertTrue(secrets.is_relative_to(ROOT.resolve()));secrets.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='metadata_test_',dir=secrets) as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to(secrets))
            path=Path(tmp)/'dummy.dpapi'
            result=subprocess.run(['powershell.exe','-NoProfile','-File',str(ROOT/'tools/blendswap_credential.ps1'),'-Mode','Protect','-Path',str(path)],input=DUMMY.encode(),capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr.decode(errors='replace'))
            self.assertNotIn(DUMMY.encode(),path.read_bytes())
            self.assertNotIn(DUMMY.encode(),result.stdout)
            self.assertEqual(load_key(path),DUMMY)

if __name__=='__main__':unittest.main()
