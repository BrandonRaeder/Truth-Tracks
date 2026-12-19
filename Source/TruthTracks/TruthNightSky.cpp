#include "TruthSimulation.h"
#include "CelestialLight.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "TruthWeather.h"

void ATruthSimulation::UpdateNightSky(const truthsky::State& Sky) {
    if(!bManualSkyGlow) {
        double Lumens=0;if(bStreetLightsEnabled)for(double Value:StreetLightLumens)Lumens+=Value;
        // Preliminary local proxy: 15% ground-reflected uplight and 2% returned
        // by the atmosphere, spread across a hemisphere. It deliberately does
        // not claim to recover regional light pollution outside this extract.
        SkyGlowMcd=FMath::Clamp(1000*Lumens*.15*.02/(PI*FMath::Max(1.,4*RadiusM*RadiusM)),0.,20.);
    }
    if(SkyGlowInput)SkyGlowInput->SetText(FText::FromString(FString::SanitizeFloat(SkyGlowMcd)));
    if(!NightSkyMesh) {
        auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Sky/M_TruthNightSky.M_TruthNightSky"));
        auto* Sphere=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Sphere.Sphere"));
        if(!Template||!Sphere){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_NIGHT_SKY_ASSET_MISSING"));return;}
        NightSkyMaterial=UMaterialInstanceDynamic::Create(Template,this);
        NightSkyMesh=NewObject<UStaticMeshComponent>(this);NightSkyMesh->SetupAttachment(RootComponent);
        NightSkyMesh->SetMobility(EComponentMobility::Static);NightSkyMesh->SetStaticMesh(Sphere);NightSkyMesh->SetMaterial(0,NightSkyMaterial);
        NightSkyMesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);NightSkyMesh->SetCastShadow(false);
        NightSkyMesh->bAffectDistanceFieldLighting=false;NightSkyMesh->SetRelativeScale3D(FVector(100000));
        NightSkyMesh->RegisterComponent();SceneComponents.Add(NightSkyMesh);
    }
    for(int32 I=0;I<3;++I) {
        const auto& A=Sky.equatorial_axes_esu[I];
        NightSkyMaterial->SetVectorParameterValue(FName(*FString::Printf(TEXT("EquatorialAxis%d"),I)),FLinearColor(A[0],A[1],A[2],0));
    }
    double Night=FMath::Clamp((-Sky.sun.altitude_deg-6)/12.,0.,1.);Night=Night*Night*(3-2*Night);
    NightSkyMaterial->SetScalarParameterValue(TEXT("NightFactor"),Night);
    NightSkyMaterial->SetScalarParameterValue(TEXT("SkyGlowCd"),SkyGlowMcd*.001);
    NightSkyMaterial->SetScalarParameterValue(TEXT("StarVisibility"),WeatherMode==0?1.f:WeatherMode==1?.45f:.08f);
    // Night v1: phase-shaped lunar disk (the atmosphere light disk of the moon stays hidden) and the azimuth of the
    // regional sky-glow dome (tools/night_v1.py, conditions v2 block). Unreal axes: x east, y south, z up.
    auto Toward=[](const truthsky::Body& B){const double El=FMath::DegreesToRadians(B.altitude_deg),Az=FMath::DegreesToRadians(B.azimuth_deg);
        return FLinearColor(float(FMath::Cos(El)*FMath::Sin(Az)),float(-FMath::Cos(El)*FMath::Cos(Az)),float(FMath::Sin(El)),0.f);};
    const double MoonRadius=FMath::DegreesToRadians(FMath::Max(Sky.moon.angular_diameter_deg,.4)*.5);
    const double MoonSolidAngle=PI*MoonRadius*MoonRadius;
    const double MoonNormalLux=.26*FMath::Pow(10.,-.4*(Sky.moon_visual_magnitude+12.74));   // unfaded by the horizon
    const double MoonLuminance=MoonNormalLux/(MoonSolidAngle*FMath::Max(Sky.moon_illuminated_fraction,.02));
    NightSkyMaterial->SetVectorParameterValue(TEXT("MoonDirection"),Toward(Sky.moon));
    NightSkyMaterial->SetVectorParameterValue(TEXT("SunDirection"),Toward(Sky.sun));
    NightSkyMaterial->SetScalarParameterValue(TEXT("MoonAngularRadius"),float(MoonRadius));
    NightSkyMaterial->SetScalarParameterValue(TEXT("MoonLuminance"),float(FMath::IsFinite(MoonLuminance)?MoonLuminance:0.));
    double GlowAzimuth=0,GlowAnisotropy=0;
    if(WeatherEffects&&WeatherEffects->V2){WeatherEffects->V2->TryGetNumberField(TEXT("sky_glow_azimuth_deg"),GlowAzimuth);WeatherEffects->V2->TryGetNumberField(TEXT("sky_glow_anisotropy"),GlowAnisotropy);}
    GlowAnisotropy=FMath::Clamp(GlowAnisotropy,0.,1.);const double Ga=FMath::DegreesToRadians(GlowAzimuth);
    NightSkyMaterial->SetVectorParameterValue(TEXT("SkyGlowDirection"),FLinearColor(float(FMath::Sin(Ga)),float(-FMath::Cos(Ga)),0.f,0.f));
    NightSkyMaterial->SetScalarParameterValue(TEXT("SkyGlowAnisotropy"),float(GlowAnisotropy));
    if(EnvironmentManifest) {
        EnvironmentManifest->SetNumberField(TEXT("artificial_skyglow_mcd_m2"),SkyGlowMcd);
        EnvironmentManifest->SetStringField(TEXT("skyglow_source"),bManualSkyGlow?((WeatherEffects&&WeatherEffects->V2&&WeatherEffects->SkyGlowMcd>=0)?TEXT("conditions_v2: night_v1 regional VIIRS estimate or weather v2 settlement prior (see run conditions)"):TEXT("manual_override")):TEXT("local_fixture_lumens_density_prior; 15% ground reflection, 2% atmospheric return; area-dependent and missing surrounding settlements"));
        EnvironmentManifest->SetStringField(TEXT("night_sky_model"),TEXT("NASA SVS 2020 celestial map; Astronomy Engine J2000-to-local orientation; artistic mean star luminance 0.00004 cd/m2 plus 0.00013 cd/m2 airglow. Night v1: phase-shaped lunar disk (Lommel-Seeliger terminator, luminance from apparent magnitude over the lit solid angle, no maria texture); artificial sky glow from the run's VIIRS-based night_v1 value when given (else local fixture proxy) with a horizon-glow azimuth. No calibrated spectral radiometry, cloud-base city glow or stellar sensor PSF."));
        EnvironmentManifest->SetNumberField(TEXT("moon_disk_luminance_cd_m2"),FMath::IsFinite(MoonLuminance)?MoonLuminance:0.);
        EnvironmentManifest->SetNumberField(TEXT("skyglow_horizon_azimuth_deg"),GlowAzimuth);EnvironmentManifest->SetNumberField(TEXT("skyglow_horizon_anisotropy"),GlowAnisotropy);
        EnvironmentManifest->SetStringField(TEXT("night_sky_credit"),TEXT("NASA/Goddard Space Flight Center Scientific Visualization Studio, Ernie Wright; Gaia DR2 ESA/Gaia/DPAC. NASA SVS public-domain media policy."));
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_NIGHT_SKY factor=%.4f skyglow_mcd_m2=%.4f"),Night,SkyGlowMcd);
}
