import copy,math,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from flight_geometry import from_recipe,validate_binding
from fleet_assets import load_catalog,resolve
from flight_profiles import load as load_profile

class FlightGeometryTests(unittest.TestCase):
    def fixture(self):
        geometry=dict(dimensions_flu_m=[8.,11.,3.],reference_dimensions_flu_m=[1.8,8.,.12],dimension_reference_objects=['Wing'])
        recipe=dict(aerodynamic_reference=dict(wing_span_m=8.,basis='Original diagnostic wing geometry; no named aircraft'))
        reference=from_recipe(recipe,geometry)
        model=dict(length_m=8.,beam_m=11.,height_m=3.,geometry_reference=geometry,aerodynamic_reference=reference)
        profile=dict(integration='parametric_generic_v1',reference_length_m=8.,wing_span_m=8.)
        return geometry,recipe,model,profile

    def test_wing_span_and_visual_beam_are_distinct_without_changing_envelope(self):
        geometry,recipe,model,profile=self.fixture();before=copy.deepcopy(model)
        self.assertEqual(validate_binding(profile,model),8.)
        self.assertEqual(model,before);self.assertEqual(model['beam_m'],11.)

    def test_explicit_reference_requires_actual_selected_geometry_and_basis(self):
        geometry,recipe,model,profile=self.fixture()
        for field,value in [('wing_span_m',9.),('wing_span_m',True),('wing_span_m',float('nan')),('basis','  '),('basis',False)]:
            bad=copy.deepcopy(recipe);bad['aerodynamic_reference'][field]=value
            with self.assertRaises(ValueError):from_recipe(bad,geometry)
        for field,value in [('reference_dimensions_flu_m',[1.8,9.,.12]),('reference_dimensions_flu_m',[1.8,8.,0.]),('dimension_reference_objects',[]),('dimension_reference_objects',['Wing','Wing'])]:
            bad=copy.deepcopy(geometry);bad[field]=value
            with self.assertRaises(ValueError):from_recipe(recipe,bad)

    def test_missing_mistyped_or_extra_reference_fields_fail_closed(self):
        geometry,recipe,model,profile=self.fixture()
        for value in [None,False,[],{},dict(wing_span_m=8.,basis='x',extra=True)]:
            with self.assertRaises(ValueError):from_recipe(dict(aerodynamic_reference=value),geometry)
        self.assertIsNone(from_recipe({},geometry))

    def test_profile_and_replay_binding_cannot_silently_change_span(self):
        geometry,recipe,model,profile=self.fixture()
        for changed in [dict(profile,wing_span_m=11.),dict(profile,reference_length_m=7.),dict(profile,wing_span_m=float('nan'))]:
            with self.assertRaises(ValueError):validate_binding(changed,model)
        bad=copy.deepcopy(model);bad['aerodynamic_reference']['dimension_reference_objects']=['Other']
        with self.assertRaises(ValueError):validate_binding(profile,bad)
        bad=copy.deepcopy(model);bad['geometry_reference']['dimensions_flu_m'][1]=12.
        with self.assertRaises(ValueError):validate_binding(profile,bad)

    def test_rotorcraft_and_quads_keep_their_existing_dimension_semantics(self):
        geometry,recipe,model,profile=self.fixture()
        for integration in ['rotorcraft_powered_v1','multirotor_powered_v1','legacy_generic_v1']:
            with self.assertRaises(ValueError):validate_binding(dict(profile,integration=integration),model)
        self.assertEqual(validate_binding(dict(profile,integration='rotorcraft_powered_v1',wing_span_m=11.),{k:v for k,v in model.items() if k!='aerodynamic_reference'}),11.)

    def test_catalog_selection_uses_bound_span_and_keeps_full_camera_dimensions(self):
        catalog,_=load_catalog();model=catalog['models']['NASA_GlobalHawk'];profile=load_profile(model['trajectory_profile'])
        model['geometry_reference']=dict(dimensions_flu_m=[model[k] for k in ['length_m','beam_m','height_m']],reference_dimensions_flu_m=[1.8,30.,.12],dimension_reference_objects=['SyntheticWingReference'])
        model['aerodynamic_reference']=from_recipe(dict(aerodynamic_reference=dict(wing_span_m=30.,basis='Synthetic catalog-binding control,not NASA measurements')),model['geometry_reference'])
        profile['wing_span_m']=30.
        with patch('fleet_assets.load_profile',return_value=profile):
            visual,chosen=resolve(catalog,'NASA_GlobalHawk','aircraft')
        self.assertEqual(chosen['wing_span_m'],30.);self.assertEqual(visual['beam_m'],35.4)
        profile['wing_span_m']=35.4
        with patch('fleet_assets.load_profile',return_value=profile),self.assertRaises(ValueError):resolve(catalog,'NASA_GlobalHawk','aircraft')

if __name__=='__main__':unittest.main()
