"""Original bounded sailplane scenario with an explicitly referenced drag polar."""
import math

def astir_scenario():
    mass=350.;area=12.4;speed=95/3.6;ratio=37.3
    cl=mass*9.80665/(.5*1.225*speed**2*area)
    induced=1/(2*ratio*cl);cd0=cl/(2*ratio)
    return dict(id='astir_cs_unpowered_prior_v1',integration='parametric_generic_v1',controller='coordinated_glide_v1',
        propulsion='unpowered_glider',reference_length_m=6.470,wing_span_m=15.,wing_area_m2=area,mass_kg=mass,
        inertia_kg_m2=[1500.,600.,1900.],lift_alpha_per_rad=6.,zero_alpha_lift_coefficient=.6,
        induced_drag_k=induced,zero_lift_drag_coefficient=cd0,nominal_speed_mps=speed,accepted_speed_range_mps=[21.,40.],minimum_clearance_m=300.,
        reference='https://flsc.org/portals/12/PDF/POH/Grob_POH.pdf',
        parameter_basis='Manufacturer AstirCS manual printedpp17/18 actually inspected:15m span,6.470m length,350kp best glide37.3at95km/h,minimum sink0.6m/sat75km/h. Two-term drag polar fitted to best glide at assumed sea-level ISA density1.225kg/m3 and350kg mass.12.4m2 reference area, lift offset/slope, inertia, controls and body lift incidence are scenario assumptions. Full handling is not calibrated.',
        calibration='Manufacturer-reference scalar polar prior under declared density/mass assumptions. No engine or hidden thrust; bounded unpowered glide and speed/heading control only.',
        accepted_operations=['unpowered steady glide','bounded airspeed changes through kinetic/potential energy exchange','coordinated descending turns'],
        excluded_operations=['sustained altitude hold or climb','takeoff','landing','tow','thermal/ridge lift','stall/spin','airbrake deployment','manufacturer handling calibration'])
