import hashlib,io,json,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import eden_stage as eden
from download_cache import DownloadCache

class EdenStageTests(unittest.TestCase):
    def product(self,root,valid=None):
        folder=root/'data/hydrology';folder.mkdir(parents=True)
        values=np.array([[2.,2.1,2.2],[2.1,2.2,2.3],[2.2,2.3,2.4]])
        if valid is None:valid=np.ones((3,3),bool)
        buffer=io.BytesIO();np.savez_compressed(buffer,stage_m=np.where(valid,values,0),valid=valid,transform=[50.,0.,0.,0.,-50.,150.])
        payload=buffer.getvalue();path=folder/'test.npz';path.write_bytes(payload)
        spec=dict(schema_version=1,file='data/hydrology/test.npz',sha256=hashlib.sha256(payload).hexdigest(),latitude=26.,longitude=-81.,shape=[3,3],nominal_spacing_m=50.,vertical_datum=eden.DATUM,crs='EPSG:26917')
        return spec,path

    def test_native_centres_interpolation_missing_cells_and_no_extrapolation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);valid=np.ones((3,3),bool);valid[1,1]=False;spec,_=self.product(root,valid)
            with patch.object(eden,'ROOT',root),patch.object(eden,'project',side_effect=lambda p,o:np.asarray(p)):
                sampler=eden.Sampler(spec,dict(latitude=26.,longitude=-81.))
                values=sampler.sample([[25,125],[50,100],[125,25],[-1,100]])
            self.assertAlmostEqual(values[0],2.)
            self.assertTrue(np.isnan(values[1]));self.assertAlmostEqual(values[2],2.4);self.assertTrue(np.isnan(values[3]))

    def test_changed_product_or_origin_cannot_be_sampled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);spec,path=self.product(root)
            with patch.object(eden,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'identity/origin'):eden.Sampler(spec,dict(latitude=27.,longitude=-81.))
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'identity/origin'):eden.Sampler(spec,dict(latitude=26.,longitude=-81.))

    def test_sharp_stage_boundary_is_not_bridged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);spec,path=self.product(root)
            with np.load(path) as source:stage=source['stage_m'].copy();valid=source['valid'].copy();transform=source['transform'].copy()
            stage[:,1:]+=1;buffer=io.BytesIO();np.savez_compressed(buffer,stage_m=stage,valid=valid,transform=transform)
            path.write_bytes(buffer.getvalue());spec['sha256']=hashlib.sha256(buffer.getvalue()).hexdigest()
            with patch.object(eden,'ROOT',root),patch.object(eden,'project',side_effect=lambda p,o:np.asarray(p)):
                sampler=eden.Sampler(spec,dict(latitude=26.,longitude=-81.));values=sampler.sample([[50,125],[25,125]])
            self.assertTrue(np.isnan(values[0]));self.assertAlmostEqual(values[1],2.)

    def test_ascii_parser_rejects_missing_rows_columns_and_wrong_order(self):
        correct='stage.stage[1][2][2]\n[0][0], 277, 278\n[0][1], 279, NaN\n\n'
        result=eden.ascii_array(correct,'stage.stage',[1,2,2]);self.assertEqual(result[0,0],277);self.assertTrue(np.isnan(result[1,1]))
        for bad in [correct.replace('[0][1], 279, NaN\n',''),correct.replace('277, 278','277'),correct.replace('[0][1]','[0][0]')]:
            with self.subTest(bad=bad),self.assertRaises(eden.Unavailable):eden.ascii_array(bad,'stage.stage',[1,2,2])

    def test_foreign_datum_and_outside_provider_do_not_request_data(self):
        scene=dict(origin=dict(latitude=26.,longitude=-81.,vertical_datum='EGM2008'),terrain=dict(vertical_datum='EGM2008'))
        with patch.object(eden,'Requests',side_effect=AssertionError('Unexpected acquisition')):
            with self.assertRaisesRegex(eden.Unavailable,'NAVD88'):eden.acquire(scene,'2026-07-20T18:00:00Z',600,None)
            scene['origin'].update(latitude=47.,vertical_datum=eden.DATUM);scene['terrain']['vertical_datum']=eden.DATUM
            with self.assertRaisesRegex(eden.Unavailable,'envelope'):eden.acquire(scene,'2026-07-20T18:00:00Z',600,None)

if __name__=='__main__':unittest.main()
