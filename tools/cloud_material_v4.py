"""MIT. Cloud density V4 graph contract (Custom node inputs/code) shared by authoring and the offline DXC compile check."""
import cloud_material as v1

MATERIAL_PATH = '/Game/Materials/M_TruthCloudsV4.M_TruthCloudsV4'
MATERIAL_FILE = 'Content/Materials/M_TruthCloudsV4.uasset'
INCLUDE = '/Plugin/TruthAtmosphere/TruthCloudDensityV4.ush'
SPEC = 'data/assets/atmosphere/cloud_material_v4.json'
SOURCES = ['Plugins/TruthAtmosphere/Shaders/TruthCloudDensityV4.ush', 'Plugins/TruthAtmosphere/Shaders/TruthCloudDensityV2.ush',
           'Plugins/TruthAtmosphere/Shaders/TruthCloudDensityV3.ush', 'tools/author_cloud_materials_v4.py', 'tools/cloud_material_v4.py']
# Multi-scattering octave count is clamped to 2 by the engine (V2 requested 3).
# V4 lighting: stronger forward lobe (silver lining) with a weaker back lobe (Hillaire 2016 dual-lobe HG), multiple-
# scattering octaves with the Hillaire/Wrenninge attenuation (contribution/occlusion/eccentricity ~0.5-0.7).
ADVANCED = dict(v1.ADVANCED, multi_scattering_approximation_octave_count=2, const_phase_g=.8, const_phase_g2=-.3, const_phase_blend=.25,
                const_multi_scattering_contribution=.6, const_multi_scattering_occlusion=.5, const_multi_scattering_eccentricity=.5, ground_contribution=False,
                gray_scale_material=False)
# gray_scale_material off (V4.2): the grayscale fast path collapses the emissive colour to grey, so the warm city glow on
# cloud bases rendered neutral (blue after the night white balance). Extinction/albedo stay grey; only emission is chromatic.
# ground_contribution off: the engine's single global atmosphere ground albedo (default 0.4) over-lights cloud bases above sea and most land.
EXTRA_OUTPUTS = [('AlbedoOut', 'CMOT_FLOAT3'), ('AmbientOcclusionOut', 'CMOT_FLOAT1')]


def conservative():
    names, code = v1.conservative_expression()
    names = names + ['CloudFiberDirection', 'CloudShapePhase', 'CloudShapeNoise128']
    code = code.replace('TruthCloudConservative(', 'TTC4Conservative(').replace(');', ',CloudFiberDirection,CloudShapePhase,CloudShapeNoise128,CloudShapeNoise128Sampler);')
    return names, code


def density():
    names, code = v1.density_expression()
    code = code.replace('TruthCloudExtinction(', 'TTC4Extinction(').replace('CloudErosionPhase,', 'CloudErosionPhase,CloudFiberDirection,SunDirection,')
    code = code.replace(');', ',AlbedoOut,AmbientOcclusionOut);')
    return names + ['CloudFiberDirection', 'SunDirection'], code


def emission():
    # V4.2: + city glow on cloud bases (CloudGroundGlow, fed by the night module; zero by day).
    names, code = v1.emission_expression()
    return names + ['AltitudeCm', 'CloudBaseM', 'CloudGroundGlow'], code.replace('TruthCloudLightningEmission(', 'TTC4Emission(').replace(');', ',AltitudeCm,CloudBaseM,CloudGroundGlow);')
