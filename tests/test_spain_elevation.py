import contextlib
from email.message import EmailMessage
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.transform import from_origin
from pyproj import CRS,Transformer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import spain_elevation as terrain
import geoid_alignment as geoid
import prepare_spain_elevation as stage
import prepare_location
from types import SimpleNamespace

def mime_grid(values,epsg=4083):
    rows,cols=values.shape
    text=f'ncols {cols}\nnrows {rows}\nxllcorner 0\nyllcorner 0\ncellsize 5\nNODATA_value -9999\n'
    text+='\n'.join(' '.join(str(float(v)) for v in row) for row in values)
    message=EmailMessage();message.set_type('multipart/mixed')
    for content,mime,name in [(text.encode(),'asc','out.asc'),(CRS.from_epsg(epsg).to_wkt().encode(),'octet-stream','out.prj')]:
        part=EmailMessage();part.set_content(content,maintype='application',subtype=mime,cte='base64')
        part.add_header('Content-Disposition','inline',filename=name);message.attach(part)
    body=message.as_bytes();payload=body.split(b'\n\n',1)[1]
    return payload,message['Content-Type']

class TerrainTest(unittest.TestCase):
    def test_fractional_ascii_heights_preserved_and_wrong_projection_rejected(self):
        values=np.array([[100.125,102.25],[104.5,106.875]],dtype=np.float32)
        body,content_type=mime_grid(values)
        decoded,transform=terrain.decode_ascii(body,content_type,4083)
        np.testing.assert_array_equal(decoded,values);self.assertEqual(transform.a,5)
        with self.assertRaisesRegex(ValueError,'projection'):terrain.decode_ascii(body,content_type,25830)
        with self.assertRaises(ValueError):terrain.decode_ascii(b'not a floating coverage','image/tiff',4083)

    def test_missing_height_rejected_before_it_becomes_real_ground(self):
        body,content_type=mime_grid(np.array([[100.25,-9999],[99.1,98.5]]))
        with self.assertRaisesRegex(terrain.CoverageUnavailable,'missing'):terrain.decode_ascii(body,content_type,4083)

    def test_geoid_interpolation_matches_independent_proj_height_conversion(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'model.tif'
            x=np.arange(6)+.5;y=5.5-np.arange(6)
            values=(37+2*x[None,:]+.3*y[:,None]).astype(np.float32)
            with rasterio.open(path,'w',driver='GTiff',width=6,height=6,count=1,dtype='float32',crs='EPSG:4326',transform=from_origin(0,6,1,1)) as dst:dst.write(values,1)
            class Budget:
                @contextlib.contextmanager
                def open(self,url):
                    with rasterio.open(path) as src:yield src
            with patch.object(geoid,'ROOT',root):sampled,reference=geoid.sample_grid('egm2008',[2,2,4,4],[3,3],Budget())
            # PROJ's independent GTX reader/interpolator confirms grid origin,
            # axis direction and sign. GTX rows start at the southern sample.
            gtx=root/'model.gtx';gtx.write_bytes(struct.pack('>4d2i',.5,.5,1,1,6,6)+values[::-1].astype('>f4').tobytes())
            pipeline='+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=vgridshift +grids="'+gtx.as_posix()+'" +multiplier=1 +step +proj=unitconvert +xy_in=rad +xy_out=deg'
            oracle=Transformer.from_pipeline(pipeline)
            xx,yy=np.meshgrid(2+(np.arange(3)+.5)*2/3,4-(np.arange(3)+.5)*2/3)
            _,_,heights=oracle.transform(xx,yy,np.zeros_like(xx))
            np.testing.assert_allclose(sampled,heights,rtol=0,atol=3e-6)
            with patch.object(geoid,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'support'):geoid.sample_grid('egm2008',[0,0,1,1],[3,3],Budget())

    def test_national_to_global_shift_uses_the_correct_sign(self):
        budget=SimpleNamespace(summary=lambda:{'test':True})
        with patch.object(geoid,'RasterBudget',return_value=budget),patch.object(geoid,'sample_grid',side_effect=[(np.full((2,2),45.3),{}),(np.full((2,2),44.8),{})]):
            delta,record=geoid.rednap_to_egm2008([-16.7,28.2,-16.6,28.3],[2,2],None,True)
        np.testing.assert_allclose(delta,.5);self.assertIn('+ N_REDNAP - N_EGM2008',record['model'])

    def test_pipeline_stages_height_before_imagery_and_derived_geometry(self):
        args=SimpleNamespace(name='arbitrary',latitude=28.27,longitude=-16.64,radius=200,cache_gib=1,
            context_radius_km=3,feature_radius_km=1,quality='native',utc='2026-07-01T12:00:00Z',tree_spacing=12,
            generated_lakebeds=False,wet_banks=False,horizon_radius_km=0)
        steps=[command[0] for label,command in prepare_location.preparation_steps(args,Path('staging.json'),Path('catalog.json'))]
        for name in ('prepare_spain_imagery.py','grade_roads.py','prepare_surface_mask.py','prepare_surroundings_v2.py'):
            self.assertLess(steps.index('prepare_spain_elevation.py'),steps.index(name))

    def test_existing_anchored_scene_cannot_be_silently_rebased(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'scene.json';scene=dict(raster_profile=dict(id='global_baseline'),ground_materials={},
                terrain=dict(dem_source=dict(response=dict(extent=dict(xmin=-16.7,ymin=28.2,xmax=-16.6,ymax=28.3)))))
            path.write_text(json.dumps(scene));original=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'before derived'):stage.prepare(path)
            self.assertEqual(path.read_bytes(),original)

if __name__=='__main__':unittest.main()
