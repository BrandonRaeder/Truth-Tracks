"""Original MIT cloud graph contract shared by authoring, audit and CPU checks."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MATERIAL_PATH='/Game/Materials/M_TruthClouds.M_TruthClouds'
FOG_PROBE_PATH='/Game/Materials/M_TruthFogProbeUnlit.M_TruthFogProbeUnlit'
INCLUDES=['/Plugin/TruthAtmosphere/TruthCloudDensity.ush']
DEFAULTS=dict(CloudCoverage=.55,CloudType=1.,CloudExtinctionPerM=.02,
              CloudBaseM=1500.,CloudThicknessM=1800.,CloudCirrusCoverage=.15,
              CloudCirrusBaseM=8000.,CloudCirrusThicknessM=1200.)
PERIODS=dict(CloudWeatherPhase=32768.,CloudShapePhase=4096.,CloudErosionPhase=512.)
VIEW_INPUTS=dict(CameraPositionCm='MEVP_WORLD_SPACE_CAMERA_POSITION',ViewSize='MEVP_VIEW_SIZE',TanHalfFov='MEVP_TAN_HALF_FIELD_OF_VIEW')
STORM_VECTOR_DEFAULTS=dict(StormLightningPositionENU=(0.,0.,0.,0.),StormLightningEmission=(0.,0.,0.,0.))
TEXTURES={name:dict(path=f'/Game/Materials/Textures/T_TruthCloud{kind}{size}.T_TruthCloud{kind}{size}',
                   file=f'Content/Materials/Textures/T_TruthCloud{kind}{size}.uasset',dimensions=[size]*3,
                   raw_file=f'Saved/Diagnostics/cloud_noise/{kind.lower()}{size}.bgra')
          for name,kind,size in [('CloudShapeNoise128','Shape',128),('CloudErosionNoise32','Erosion',32)]}
ADVANCED=dict(const_phase_g=.65,const_phase_g2=-.2,const_phase_blend=.2,
              per_sample_phase_evaluation=False,multi_scattering_approximation_octave_count=1,
              const_multi_scattering_contribution=.5,const_multi_scattering_occlusion=.5,
              const_multi_scattering_eccentricity=.5,ground_contribution=True,gray_scale_material=True,
              ray_march_volume_shadow=True,clamp_multi_scattering_contribution=True)
SOURCE_FILES=['tools/cloud_material.py','tools/cloud_noise.py','tools/cloud_reference.py',
              'tools/author_cloud_materials.py','tools/audit_cloud_materials.py',
              'Plugins/TruthAtmosphere/Shaders/TruthCloudDensity.ush',
              'Plugins/TruthAtmosphere/TruthAtmosphere.uplugin',
              'Plugins/TruthAtmosphere/Source/TruthAtmosphere/TruthAtmosphere.Build.cs',
              'Plugins/TruthAtmosphere/Source/TruthAtmosphere/Public/TruthCloudNoiseLibrary.h',
              'Plugins/TruthAtmosphere/Source/TruthAtmosphere/Private/TruthAtmosphereModule.cpp',
              'Plugins/TruthAtmosphere/Source/TruthAtmosphere/Private/TruthCloudNoiseLibrary.cpp']


def conservative_expression():
    names=['PositionCm','AltitudeCm']+list(DEFAULTS)+['CloudWeatherPhase']
    args='PositionCm,AltitudeCm,'+','.join(DEFAULTS)+',CloudWeatherPhase'
    return names,'return TruthCloudConservative('+args+');'


def density_expression():
    names=['PositionCm','AltitudeCm','Conservative']+list(VIEW_INPUTS)+['ShadowDistanceCm']+list(DEFAULTS)+list(PERIODS)+list(TEXTURES)
    args='PositionCm,AltitudeCm,Conservative,'+','.join(VIEW_INPUTS)+',ShadowDistanceCm,'+','.join(DEFAULTS)+','+','.join(PERIODS)
    args+=','+','.join(f'{name},{name}Sampler' for name in TEXTURES)
    return names,'return TruthCloudExtinction('+args+');'


def emission_expression():
    names=['PositionCm','ExtinctionRGB','CloudExtinctionPerM']+list(STORM_VECTOR_DEFAULTS)
    return names,'return TruthCloudLightningEmission('+','.join(names)+');'
