"""MIT. Cloud density V3 graph contract (Custom node inputs/code) shared by authoring and the offline DXC compile check."""
import cloud_material as v1

MATERIAL_PATH = '/Game/Materials/M_TruthCloudsV3.M_TruthCloudsV3'
MATERIAL_FILE = 'Content/Materials/M_TruthCloudsV3.uasset'
INCLUDE = '/Plugin/TruthAtmosphere/TruthCloudDensityV3.ush'
SPEC = 'data/assets/atmosphere/cloud_material_v3.json'
SOURCES = ['Plugins/TruthAtmosphere/Shaders/TruthCloudDensityV3.ush', 'Plugins/TruthAtmosphere/Shaders/TruthCloudDensityV2.ush',
           'tools/author_cloud_materials_v3.py', 'tools/cloud_material_v3.py']
# Multi-scattering octave count is clamped to 2 by the engine (V2 requested 3).
ADVANCED = dict(v1.ADVANCED, multi_scattering_approximation_octave_count=2, const_phase_g=.65, const_phase_g2=-.25, const_phase_blend=.2,
                const_multi_scattering_contribution=.75, const_multi_scattering_occlusion=.35, const_multi_scattering_eccentricity=.75, ground_contribution=False)
# ground_contribution off: the engine's single global atmosphere ground albedo (default 0.4) over-lights cloud bases above sea and most land.
EXTRA_OUTPUTS = [('AlbedoOut', 'CMOT_FLOAT3'), ('AmbientOcclusionOut', 'CMOT_FLOAT1')]


def conservative():
    names, code = v1.conservative_expression()
    names = names + ['CloudFiberDirection', 'CloudShapePhase', 'CloudShapeNoise128']
    code = code.replace('TruthCloudConservative(', 'TTC3Conservative(').replace(');', ',CloudFiberDirection,CloudShapePhase,CloudShapeNoise128,CloudShapeNoise128Sampler);')
    return names, code


def density():
    names, code = v1.density_expression()
    code = code.replace('TruthCloudExtinction(', 'TTC3Extinction(').replace('CloudErosionPhase,', 'CloudErosionPhase,CloudFiberDirection,SunDirection,')
    code = code.replace(');', ',AlbedoOut,AmbientOcclusionOut);')
    return names + ['CloudFiberDirection', 'SunDirection'], code


def emission():
    names, code = v1.emission_expression()
    return names, code.replace('TruthCloudLightningEmission(', 'TTC3LightningEmission(')
