"""MIT: inclusive high-wind scenario contract, without launching UE/native code.

The native spectrum generator has its own35/35.1 cases in ocean_spectrum.cpp;
these tests cover actual Python guards, serialized query and exported arguments.
No optical or nonlinear-breaking calibration is asserted.
"""
import contextlib
import copy
import io
from pathlib import Path
import re
import runpy
import struct
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import ocean_surface
from spectral_seakeeping import forcing_parameters
from spectral_ocean_replay import validate_samples
import test_spectral_ocean_replay as replay_fixture


class LaunchIntercept(Exception):
    def __init__(self,command): self.command=command


class OceanExtremeWindTests(unittest.TestCase):
    def test_coupled_forcing_preserves_extreme_wind_and_fetch_exactly(self):
        for wind in [0.,20.,28.,32.,35.]:
            for grid in [64,128,256]:
                forcing=forcing_parameters(grid=grid,wind_u10_mps=wind,fetch_m=1e6)
                self.assertEqual(forcing['wind_u10_mps'],wind)
                self.assertEqual(forcing['fetch_m'],1e6)
        for wind in [-.1,35.1,float('nan'),float('inf')]:
            with self.subTest(wind=wind),self.assertRaises(ValueError):
                forcing_parameters(wind_u10_mps=wind,fetch_m=1e6)
        with self.assertRaises(ValueError):forcing_parameters(wind_u10_mps=35,fetch_m=1e6+1)

    def test_surface_query_serializes_same_extreme_forcing_and_refuses_outside(self):
        forcing=forcing_parameters(grid=64,wind_u10_mps=35.,fetch_m=1e6)
        def answer(command,**unused):
            request=Path(command[1]).read_bytes()
            _,grid,seed,wind,fetch,bearing,frames,points=struct.unpack_from('<8sIIdddII',request)
            self.assertEqual((grid,seed,wind,fetch,bearing),(forcing['grid'],forcing['seed'],forcing['wind_u10_mps'],forcing['fetch_m'],forcing['wind_from_deg']))
            Path(command[2]).write_bytes(struct.pack('<8sII',b'TTOSANS2',frames,points)+np.zeros((frames,points,3),dtype='<f8').tobytes())
        with patch.object(ocean_surface,'provenance',return_value={}),patch.object(ocean_surface.subprocess,'run',side_effect=answer) as native:
            result,_=ocean_surface.query([0.],np.zeros((1,1,2)),grid=64,wind_u10_mps=35.,fetch_m=1e6)
            np.testing.assert_array_equal(result,0)
            self.assertEqual(native.call_count,1)
            with self.assertRaises(ValueError):ocean_surface.query([0.],np.zeros((1,1,2)),wind_u10_mps=35.1)
            self.assertEqual(native.call_count,1)

    def test_replay_accepts35_and_refuses35_point1(self):
        fixture=replay_fixture.SpectralOceanReplayTests()
        fixture.setUp()
        for wind,accepted in [(35.,True),(35.1,False)]:
            manifest=copy.deepcopy(fixture.manifest)
            manifest['spectral_ocean'].update(wind_u10_mps=wind,fetch_m=1e6)
            if accepted:self.assertTrue(validate_samples(fixture.lines,manifest,fixture.samples)['passed'])
            else:
                with self.assertRaises(AssertionError):validate_samples(fixture.lines,manifest,fixture.samples)

    def test_dataset_cli_reaches_launch_with35_but_rejects35_point1(self):
        base=['tools/run_dataset_export.py','--scene','open_ocean_storm','--runtime','--spectral-ocean',
              '--ocean-fetch','1000000','--report','Saved/Temp/extreme_wind_test_unused.json','--ocean-wind']
        def intercept(command,**unused): raise LaunchIntercept(command)
        for wind,accepted in [('35',True),('35.1',False)]:
            with patch.object(sys,'argv',base+[wind]),patch('subprocess.Popen',side_effect=intercept),contextlib.redirect_stderr(io.StringIO()):
                if accepted:
                    with self.assertRaises(LaunchIntercept) as result:
                        runpy.run_path(str(ROOT/'tools/run_dataset_export.py'),run_name='__main__')
                    self.assertIn('-TTOceanWindU10=35.0',result.exception.command)
                    self.assertIn('-TTOceanFetchM=1000000.0',result.exception.command)
                else:
                    with self.assertRaises(SystemExit) as result:
                        runpy.run_path(str(ROOT/'tools/run_dataset_export.py'),run_name='__main__')
                    self.assertEqual(result.exception.code,2)

    def test_native_entry_points_share_the_spectrum_upper_bound(self):
        # Native builds run separately; reject a guard disagreement before that
        # expensive step. The reference/CLI tests above exercise real functions.
        guards={
            'Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h':r'p\.wind_u10_mps>(\d+)',
            'Plugins/TruthOcean/Source/TruthOcean/Private/TruthOceanModule.cpp':r'WindSpeedU10>(\d+)',
            'Source/TruthTracks/TruthSimulation.cpp':r'OceanWindU10>(\d+)',
            'Source/TruthTracks/TruthOceanControls.cpp':r'Wind>(\d+)'}
        for file,pattern in guards.items():
            limits=re.findall(pattern,(ROOT/file).read_text(encoding='utf-8'))
            with self.subTest(file=file):self.assertEqual(limits,['35'])
        label=re.search(r'Wind at 10 m \([^"\n]+',(ROOT/'Source/TruthTracks/TruthUI.cpp').read_text(encoding='utf-8'))
        self.assertIsNotNone(label)
        self.assertEqual(label.group(0),'Wind at 10 m (0–35 m/s)')

    def test_darkening_and_breaker_cli_bounds_and_native_mapping(self):
        base=['tools/run_dataset_export.py','--scene','open_ocean_storm','--runtime','--spectral-ocean',
              '--report','Saved/Temp/extreme_wind_test_unused.json']
        def intercept(command,**unused): raise LaunchIntercept(command)
        for darkening,breakers in [('1','0'),('8','2'),('3.5','.8')]:
            args=base+['--ocean-water-darkening',darkening,'--ocean-breakers',breakers]
            with patch.object(sys,'argv',args),patch('subprocess.Popen',side_effect=intercept):
                with self.assertRaises(LaunchIntercept) as result:
                    runpy.run_path(str(ROOT/'tools/run_dataset_export.py'),run_name='__main__')
            self.assertIn('-TTOceanWaterDarkening='+str(float(darkening)),result.exception.command)
            self.assertIn('-TTOceanBreakers='+str(float(breakers)),result.exception.command)
        for flag,value in [('--ocean-water-darkening','.9'),('--ocean-water-darkening','8.1'),
                           ('--ocean-breakers','-.1'),('--ocean-breakers','2.1'),('--ocean-breakers','nan')]:
            with patch.object(sys,'argv',base+[flag,value]),patch('subprocess.Popen',side_effect=intercept),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(ROOT/'tools/run_dataset_export.py'),run_name='__main__')
                self.assertEqual(result.exception.code,2)


if __name__=='__main__':unittest.main()
