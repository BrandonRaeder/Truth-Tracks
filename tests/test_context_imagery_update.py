import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import prepare_context_imagery as update
from prepare_scene import local_point


class ContextUpdateTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.root=Path(self.temporary.name)
        (self.root/'data/context_features').mkdir(parents=True);(self.root/'data/surroundings').mkdir()
        original={'buildings':[{'id':'way/1','height':5}],'trees':[{'position':[1,2,3]}],
                  'source':{'imagery':{'sha256':'old'},'generator_sources':{'old':'retained'},'context_sha256':'retained'}}
        path=self.root/'data/context_features/original.json';path.write_text(json.dumps(original))
        im=self.root/'data/surroundings/test.png';Image.new('RGB',(4096,4096)).save(im)
        sw=local_point(-.01,-.01,0,0);ne=local_point(.01,.01,0,0)
        extent=dict(zip(('west_m','south_m','east_m','north_m'),[*sw[:2],*ne[:2]]))
        self.scene={'origin':{'latitude':0,'longitude':0},'terrain':{'retained':[1,2,3]},'vehicles':['same'],
            'surroundings':{'meshes':{'retained':True},'features':{'file':'data/context_features/original.json','sha256':update.digest(path),
                'bytes':path.stat().st_size,'collar_imagery_file':'old','collar_imagery_sha256':'old','collar_imagery_extent_m':extent}}}
        self.source={'file':'data/surroundings/test.png','extent_m':extent,'metadata':{'sha256':update.digest(im),
            'response':{'width':4096,'height':4096,'extent':{'xmin':-.01,'ymin':-.01,'xmax':.01,'ymax':.01}}}}
        self.original=original

    def tearDown(self):self.temporary.cleanup()

    def test_geometry_original_provenance_and_core_remain_exact(self):
        with patch.object(update,'ROOT',self.root):result=update.replace_collar(copy.deepcopy(self.scene),self.source)
        spec=result['surroundings']['features'];content=json.loads((self.root/spec['file']).read_text())
        self.assertEqual(content['buildings'],self.original['buildings']);self.assertEqual(content['trees'],self.original['trees'])
        self.assertEqual(content['source']['generator_sources'],self.original['source']['generator_sources'])
        self.assertEqual(content['source']['context_sha256'],'retained');self.assertEqual(spec['sha256'],update.digest(self.root/spec['file']))
        result['surroundings']['features']=self.scene['surroundings']['features'];self.assertEqual(result,self.scene)

    def test_wrong_hash_extent_and_declared_grid_are_rejected(self):
        cases=[]
        bad=copy.deepcopy(self.source);bad['metadata']['sha256']='bad';cases.append(bad)
        bad=copy.deepcopy(self.source);bad['metadata']['response']['extent']['xmin']=-.02;cases.append(bad)
        bad=copy.deepcopy(self.source);bad['metadata']['response']['width']=2048;cases.append(bad)
        for source in cases:
            with self.subTest(source=source),patch.object(update,'ROOT',self.root):
                with self.assertRaises(ValueError):update.replace_collar(copy.deepcopy(self.scene),source)
        self.assertEqual(len(list((self.root/'data/context_features').iterdir())),1)

    def test_modified_original_geometry_is_rejected_before_update(self):
        (self.root/'data/context_features/original.json').write_text('{}')
        with patch.object(update,'ROOT',self.root):
            with self.assertRaisesRegex(ValueError,'Original context'):update.replace_collar(self.scene,self.source)

    def test_bounded_non_square_aerial_crop_preserves_geographic_extent(self):
        image=self.root/self.source['file'];Image.new('RGB',(4096,4074)).save(image)
        source=copy.deepcopy(self.source);source['metadata']['sha256']=update.digest(image)
        source['metadata']['response']['height']=4074
        with patch.object(update,'ROOT',self.root):result=update.replace_collar(copy.deepcopy(self.scene),source)
        self.assertEqual(result['surroundings']['features']['collar_imagery_extent_m'],self.scene['surroundings']['features']['collar_imagery_extent_m'])

if __name__=='__main__':unittest.main()
