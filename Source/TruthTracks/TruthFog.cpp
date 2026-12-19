// Original TruthTracks implementation, MIT license. Unreal is an external dependency.
#include "TruthSimulation.h"
#include "Engine/ExponentialHeightFog.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Engine/SceneCapture2D.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/StaticMeshActor.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/StaticMesh.h"
#include "Camera/CameraActor.h"
#include "Materials/MaterialInterface.h"
#include "EngineUtils.h"
#include "Engine/World.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/ScopeExit.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "RenderingThread.h"
#include "UnrealClient.h"
#include "Serialization/JsonSerializer.h"
#include <cmath>
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
constexpr double LogTwo=.693147180559945309417232121458;
constexpr double MorOpticalDepth=2.99573227355399099343522357614;
constexpr double AnalyticExtinctionPerM=.1*LogTwo*LogTwo;
constexpr double MatchedVolumetricScale=2*LogTwo*LogTwo;

bool ValidFog(double Range,double Reference,double Height,double Albedo,double Phase,double Distance) {
    return FMath::IsFinite(Range)&&Range>=20&&Range<=200000&&FMath::IsFinite(Reference)&&Reference>=-500&&Reference<=20000&&
        FMath::IsFinite(Height)&&Height>=10&&Height<=20000&&FMath::IsFinite(Albedo)&&Albedo>=0&&Albedo<=1&&
        FMath::IsFinite(Phase)&&Phase>=-.9&&Phase<=.9&&FMath::IsFinite(Distance)&&Distance>=100&&Distance<=50000;
}

double OriginAltitude(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* Origin=nullptr;double Altitude=0;
    if(Scene&&Scene->TryGetObjectField(TEXT("origin"),Origin))(*Origin)->TryGetNumberField(TEXT("altitude_m"),Altitude);
    return Altitude;
}

double FogDensity(double Range,bool Enabled) {return Enabled?MorOpticalDepth/Range/AnalyticExtinctionPerM:0.;}
double FogFalloff(double Height) {return 10./(LogTwo*Height);}

double ConservativeFogMinimumASL(UWorld* World,const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Terrain,double Distance) {
    const double Origin=OriginAltitude(Scene);double Lowest=0;bool Found=false;
    const TArray<TSharedPtr<FJsonValue>>* Heights=nullptr;
    if(Terrain&&Terrain->TryGetArrayField(TEXT("heights_m"),Heights))for(const auto& Value:*Heights) {
        double Z=0;if(Value&&Value->TryGetNumber(Z)&&FMath::IsFinite(Z)){Lowest=Found?FMath::Min(Lowest,Z):Z;Found=true;}
    }
    for(TActorIterator<ACameraActor> It(World);It;++It){const double Z=It->GetActorLocation().Z/100.;Lowest=Found?FMath::Min(Lowest,Z):Z;Found=true;}
    // The entire spherical bound is conservative for any camera FOV/orientation.
    // UE's volume shader evaluates density below terrain too; clipping geometry is not an overflow guard.
    return Origin+(Found?Lowest:0)-Distance;
}

FString HashBytes(const TArray<uint8>& Bytes) {
    uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}

void ConfigureFog(UExponentialHeightFogComponent* Fog,bool Enabled,double Range,double Height,double Albedo,double Phase,double Distance) {
    Fog->SetMobility(EComponentMobility::Movable);
    Fog->SetFogDensity(float(FogDensity(Range,Enabled)));Fog->SetFogHeightFalloff(float(FogFalloff(Height)));
    Fog->SetSecondFogDensity(0);Fog->SetFogMaxOpacity(1);Fog->SetStartDistance(0);Fog->SetEndDistance(0);Fog->SetFogCutoffDistance(0);
    Fog->SetVolumetricFog(Enabled);Fog->SetVolumetricFogExtinctionScale(float(MatchedVolumetricScale));
    // FColor is decoded as sRGB by the renderer. Preserve linear albedo through that conversion.
    Fog->SetVolumetricFogAlbedo(FLinearColor(float(Albedo),float(Albedo),float(Albedo)).ToFColorSRGB());
    Fog->SetVolumetricFogScatteringDistribution(float(Phase));Fog->SetVolumetricFogDistance(float(Distance*100));
    Fog->SetVolumetricFogStartDistance(0);Fog->SetVolumetricFogNearFadeInDistance(0);Fog->SetVolumetricFogEmissive(FLinearColor::Black);
    Fog->SetFogInscatteringColor(FLinearColor::Black);Fog->SetDirectionalInscatteringColor(FLinearColor::Black);
    Fog->bOverrideLightColorsWithFogInscatteringColors=false;Fog->bEnableFSSS=false;
    Fog->SkyLightCaptureAffectsHeightFogStrength=1;Fog->MarkRenderStateDirty();
}

struct FFogSnapshot {
    AExponentialHeightFog* Actor;
    FTransform Transform;
    EComponentMobility::Type Mobility;
    float Density,Falloff,MaxOpacity,Start,End,Cutoff,Phase,Extinction,Distance,VolStart,NearFade,SkyStrength;
    bool Volumetric,OverrideColors,Fsss;
    FExponentialHeightFogData Second;
    FColor Albedo;
    FLinearColor Emissive,Inscatter,Directional,SkyAmbient;
    TObjectPtr<UTextureCube> Cubemap;
    explicit FFogSnapshot(AExponentialHeightFog* Value):Actor(Value),Transform(Value->GetActorTransform()) {
        const auto* F=Actor->GetComponent();Mobility=F->Mobility;Density=F->FogDensity;Falloff=F->FogHeightFalloff;MaxOpacity=F->FogMaxOpacity;
        Start=F->StartDistance;End=F->EndDistance;Cutoff=F->FogCutoffDistance;Phase=F->VolumetricFogScatteringDistribution;
        Extinction=F->VolumetricFogExtinctionScale;Distance=F->VolumetricFogDistance;VolStart=F->VolumetricFogStartDistance;NearFade=F->VolumetricFogNearFadeInDistance;
        SkyStrength=F->SkyLightCaptureAffectsHeightFogStrength;Volumetric=F->bEnableVolumetricFog;OverrideColors=F->bOverrideLightColorsWithFogInscatteringColors;
        Fsss=F->bEnableFSSS;Second=F->SecondFogData;Albedo=F->VolumetricFogAlbedo;Emissive=F->VolumetricFogEmissive;
        Inscatter=F->FogInscatteringLuminance;Directional=F->DirectionalInscatteringLuminance;SkyAmbient=F->SkyAtmosphereAmbientContributionColorScale;Cubemap=F->InscatteringColorCubemap;
    }
    void Restore() const {
        auto* F=Actor->GetComponent();F->SetMobility(EComponentMobility::Movable);Actor->SetActorTransform(Transform);
        F->SetFogDensity(Density);F->SetFogHeightFalloff(Falloff);F->SetSecondFogData(Second);F->SetFogMaxOpacity(MaxOpacity);
        F->SetStartDistance(Start);F->SetEndDistance(End);F->SetFogCutoffDistance(Cutoff);F->SetVolumetricFog(Volumetric);
        F->SetVolumetricFogScatteringDistribution(Phase);F->SetVolumetricFogExtinctionScale(Extinction);F->SetVolumetricFogDistance(Distance);
        F->SetVolumetricFogStartDistance(VolStart);F->SetVolumetricFogNearFadeInDistance(NearFade);F->SetVolumetricFogAlbedo(Albedo);F->SetVolumetricFogEmissive(Emissive);
        F->SetFogInscatteringColor(Inscatter);F->SetDirectionalInscatteringColor(Directional);F->SkyLightCaptureAffectsHeightFogStrength=SkyStrength;
        F->bOverrideLightColorsWithFogInscatteringColors=OverrideColors;F->bEnableFSSS=Fsss;F->SkyAtmosphereAmbientContributionColorScale=SkyAmbient;F->InscatteringColorCubemap=Cubemap;
        F->SetMobility(Mobility);F->MarkRenderStateDirty();
    }
    bool Matches() const {
        const FFogSnapshot Other(Actor);
        return Transform.Equals(Other.Transform,1.e-7)&&Mobility==Other.Mobility&&Density==Other.Density&&Falloff==Other.Falloff&&MaxOpacity==Other.MaxOpacity&&
            Start==Other.Start&&End==Other.End&&Cutoff==Other.Cutoff&&Phase==Other.Phase&&Extinction==Other.Extinction&&Distance==Other.Distance&&VolStart==Other.VolStart&&NearFade==Other.NearFade&&
            SkyStrength==Other.SkyStrength&&Volumetric==Other.Volumetric&&OverrideColors==Other.OverrideColors&&Fsss==Other.Fsss&&Albedo==Other.Albedo&&Emissive==Other.Emissive&&
            Inscatter==Other.Inscatter&&Directional==Other.Directional&&SkyAmbient==Other.SkyAmbient&&Cubemap==Other.Cubemap&&
            Second.FogDensity==Other.Second.FogDensity&&Second.FogHeightFalloff==Other.Second.FogHeightFalloff&&Second.FogHeightOffset==Other.Second.FogHeightOffset;
    }
};

struct FProbeCvar {
    IConsoleVariable* Variable=nullptr;FString Name;int32 Original=0,Requested=0,Applied=0;
    EConsoleVariableFlags Flags=ECVF_Default,AppliedFlags=ECVF_Default;bool Restored=false,Temporary=false;
    const FName Tag=FName(TEXT("TruthTracksFogOpticalProbe"));
    FProbeCvar(const TCHAR* InName,int32 Value):Name(InName),Requested(Value) {
        Variable=IConsoleManager::Get().FindConsoleVariable(InName);
        if(Variable) {
            Original=Variable->GetInt();Flags=Variable->GetFlags();
            Temporary=(uint32(Flags)&uint32(ECVF_SetByMask))<uint32(ECVF_SetByConsole);
            // UE5.8 forbids implicitly replacing SetByConstructor. Its reference
            // CVars retain priority history, so a tagged temporary layer can be removed exactly.
            if(Temporary)Variable->Set(Value,ECVF_SetByTemp,Tag);
            else Variable->ReplaceCurrentPriorityAndTag(Value);
            Applied=Variable->GetInt();AppliedFlags=Variable->GetFlags();
        }
    }
    void Restore(){if(!Restored&&Variable){if(Temporary)Variable->Unset(ECVF_SetByTemp,Tag);else Variable->ReplaceCurrentPriorityAndTag(Original);}Restored=true;}
    bool Active() const {
        const uint32 ExpectedFlags=(uint32(Flags)&~uint32(ECVF_SetByMask))|(Temporary?uint32(ECVF_SetByTemp):(uint32(Flags)&uint32(ECVF_SetByMask)));
        return Variable&&Variable->GetInt()==Requested&&uint32(Variable->GetFlags())==ExpectedFlags;
    }
    bool Matches() const{return Variable&&Variable->GetInt()==Original&&Variable->GetFlags()==Flags;}
    TSharedRef<FJsonObject> Diagnostics() const {
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("name"),Name);Row->SetBoolField(TEXT("exists"),Variable!=nullptr);
        Row->SetNumberField(TEXT("original"),Original);Row->SetNumberField(TEXT("probe"),Requested);Row->SetNumberField(TEXT("applied"),Applied);
        Row->SetNumberField(TEXT("original_flags"),uint32(Flags));Row->SetNumberField(TEXT("applied_flags"),uint32(AppliedFlags));Row->SetBoolField(TEXT("tagged_temporary_override"),Temporary);
        Row->SetBoolField(TEXT("restore_attempted"),Restored);Row->SetBoolField(TEXT("matches_original"),Restored&&Matches());
        if(Variable){Row->SetNumberField(TEXT("current"),Variable->GetInt());Row->SetNumberField(TEXT("current_flags"),uint32(Variable->GetFlags()));}
        if(Restored&&Variable){Row->SetNumberField(TEXT("restored"),Variable->GetInt());Row->SetNumberField(TEXT("restored_flags"),uint32(Variable->GetFlags()));}
        return Row;
    }
    ~FProbeCvar(){Restore();}
};
}

bool ATruthSimulation::ApplyFogSettings(bool Enabled,double Range,double Reference,double Height,double Albedo,double Phase,double Distance) {
    if((bRunning&&bRecording)||bPreparing||bDatasetRendering){SetStatus(TEXT("Stop recording and wait for preparation before applying fog."));return false;}
    if(FParse::Param(FCommandLine::Get(),TEXT("TTLegacyAltitudeEnvironment"))){SetStatus(TEXT("Physical fog controls require a normal launch without TTLegacyAltitudeEnvironment."));return false;}
    if(!ValidFog(Range,Reference,Height,Albedo,Phase,Distance)) {
        SetStatus(TEXT("Fog: optical range 20–200000 m, reference altitude -500–20000 m ASL, scale height 10–20000 m, albedo 0–1, phase -0.9–0.9, view distance 100–50000 m."));return false;
    }
    if(Enabled&&(Reference-ConservativeFogMinimumASL(GetWorld(),LoadedScene,TerrainData,Distance))/Height>80.) {
        SetStatus(TEXT("Fog reference/scale height exceeds 80 e-folds above the conservative terrain/camera volume bound. Lower the reference altitude or view distance, or increase scale height."));return false;
    }
    bFogEnabled=Enabled;FogOpticalRangeM=Range;FogReferenceAltitudeASLM=Reference;FogScaleHeightM=Height;FogAlbedo=Albedo;FogPhaseG=Phase;FogViewDistanceM=Distance;
    UpdateFogEnvironment();
    if(!bFogInvalid&&!UpdateFogSolarLighting()){bFogInvalid=true;return false;}
    if(EnvironmentManifest) {
        EnvironmentManifest->SetObjectField(TEXT("fog_layer_settings"),FogSettingsManifest());
        EnvironmentManifest->SetNumberField(TEXT("fog_base_local_m"),FogReferenceAltitudeASLM-OriginAltitude(LoadedScene));
        EnvironmentManifest->SetNumberField(TEXT("fog_density"),FogDensity(FogOpticalRangeM,bFogEnabled));
        EnvironmentManifest->SetNumberField(TEXT("fog_height_falloff"),FogFalloff(FogScaleHeightM));
    }
    if(bFogInvalid){SetStatus(TEXT("Fog component configuration failed; check the run diagnostics."));return false;}
    ResetAtmospherePreviewHistory();
    SetStatus(Enabled?TEXT("Fog optical-range scenario applied. Clear-air atmosphere remains active."):TEXT("Fog layer disabled. Clear-air atmosphere remains active."));return true;
}

bool ATruthSimulation::UpdateFogEnvironment() {
    bFogInvalid=!ValidFog(FogOpticalRangeM,FogReferenceAltitudeASLM,FogScaleHeightM,FogAlbedo,FogPhaseG,FogViewDistanceM);
    if(!bFogInvalid&&bFogEnabled&&(FogReferenceAltitudeASLM-ConservativeFogMinimumASL(GetWorld(),LoadedScene,TerrainData,FogViewDistanceM))/FogScaleHeightM>80.) {
        bFogInvalid=true;UE_LOG(LogTemp,Error,TEXT("Fog vertical domain exceeds 80 e-folds below reference; refusing an overflow-prone configuration without changing requested physical parameters."));
    }
    if(bFogInvalid)return false;
    int32 Count=0;const double LocalReference=FogReferenceAltitudeASLM-OriginAltitude(LoadedScene);
    for(TActorIterator<AExponentialHeightFog> It(GetWorld());It;++It) {
        auto* Fog=It->GetComponent();if(!Fog)continue;
        Fog->SetMobility(EComponentMobility::Movable);FVector P=It->GetActorLocation();P.Z=LocalReference*100;It->SetActorLocation(P);
        ConfigureFog(Fog,bFogEnabled,FogOpticalRangeM,FogScaleHeightM,FogAlbedo,FogPhaseG,FogViewDistanceM);++Count;
    }
    if(Count==0) {
        auto* Actor=GetWorld()->SpawnActor<AExponentialHeightFog>();
        if(!Actor){bFogInvalid=true;return false;}
        Actor->Tags.Add(TEXT("TruthTracksFog"));Actor->GetComponent()->SetMobility(EComponentMobility::Movable);Actor->SetActorLocation(FVector(0,0,LocalReference*100));
        ConfigureFog(Actor->GetComponent(),bFogEnabled,FogOpticalRangeM,FogScaleHeightM,FogAlbedo,FogPhaseG,FogViewDistanceM);Count=1;
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOG_CONFIG enabled=%d components=%d mor_m=%.9f reference_asl_m=%.9f scale_height_m=%.9f component_density=%.12f height_falloff=%.12f extinction_scale=%.12f"),bFogEnabled,Count,FogOpticalRangeM,FogReferenceAltitudeASLM,FogScaleHeightM,FogDensity(FogOpticalRangeM,bFogEnabled),FogFalloff(FogScaleHeightM),MatchedVolumetricScale);
    return true;
}

TSharedPtr<FJsonObject> ATruthSimulation::FogSettingsManifest() const {
    auto P=MakeShared<FJsonObject>();P->SetNumberField(TEXT("version"),1);P->SetBoolField(TEXT("enabled"),bFogEnabled);P->SetBoolField(TEXT("invalid"),bFogInvalid);
    P->SetStringField(TEXT("model"),TEXT("source_derived_exponential_fog_layer_v1"));P->SetNumberField(TEXT("optical_range_5_percent_m"),FogOpticalRangeM);
    P->SetNumberField(TEXT("reference_altitude_asl_m"),FogReferenceAltitudeASLM);P->SetNumberField(TEXT("e_folding_height_m"),FogScaleHeightM);
    P->SetNumberField(TEXT("reference_extinction_per_m"),bFogEnabled?MorOpticalDepth/FogOpticalRangeM:0);
    P->SetNumberField(TEXT("requested_linear_albedo"),FogAlbedo);P->SetNumberField(TEXT("phase_g"),FogPhaseG);P->SetNumberField(TEXT("volumetric_view_distance_m"),FogViewDistanceM);
    P->SetNumberField(TEXT("component_density"),FogDensity(FogOpticalRangeM,bFogEnabled));P->SetNumberField(TEXT("component_height_falloff"),FogFalloff(FogScaleHeightM));P->SetNumberField(TEXT("matched_volumetric_extinction_scale"),MatchedVolumetricScale);
    P->SetStringField(TEXT("visibility_convention"),TEXT("Scenario fog-layer meteorological optical range: 5% collimated transmittance at the reference altitude. Clear-air atmosphere and lighting add separate effects; not a measured total scene detection range."));
    P->SetStringField(TEXT("conversion_status"),TEXT("Inferred from installed UE5.8.3 SceneCore/HeightFogCommon/VolumetricFog coefficients. Actual HDR attenuation probe results are reported separately; this manifest alone is not calibration evidence."));
    P->SetStringField(TEXT("vertical_datum"),TEXT("Uses scene source orthometric/ASL approximation; no new geoid-to-ellipsoid transformation."));
    P->SetStringField(TEXT("scope"),TEXT("One horizontally homogeneous exponential layer; no terrain-following fog, droplet microphysics or measured weather. UE volume sampling and far analytic height fog approximate the requested extinction; albedo is quantized through FColor."));
    P->SetNumberField(TEXT("conservative_volume_minimum_asl_m"),ConservativeFogMinimumASL(GetWorld(),LoadedScene,TerrainData,FogViewDistanceM));
    P->SetNumberField(TEXT("maximum_reference_to_volume_e_folds"),80.);
    if(FParse::Param(FCommandLine::Get(),TEXT("TTLegacyAltitudeEnvironment"))) {
        P->SetStringField(TEXT("model"),TEXT("legacy_altitude_environment"));P->SetBoolField(TEXT("physical_parameters_applied"),false);
        P->SetStringField(TEXT("legacy_reason"),TEXT("Explicit historical diagnostic launch uses the preserved legacy altitude/environment branch; requested physical parameters are not represented as applied settings or optical-range evidence."));
    } else P->SetBoolField(TEXT("physical_parameters_applied"),!bFogInvalid);
    return P;
}

bool ATruthSimulation::SaveFogProvenance() {
    if(!RunManifest)return false;
    if(FParse::Param(FCommandLine::Get(),TEXT("TTLegacyAltitudeEnvironment"))) {
        auto Legacy=FogSettingsManifest();Legacy->SetBoolField(TEXT("physical_equivalence_checked"),false);
        RunManifest->SetObjectField(TEXT("fog_layer"),Legacy);return true;
    }
    if(bFogInvalid)return false;
    auto Proof=FogSettingsManifest();TArray<TSharedPtr<FJsonValue>> Components;
    double Minimum=ConservativeFogMinimumASL(GetWorld(),LoadedScene,TerrainData,FogViewDistanceM);
    if(bActiveCameraPath) {
        // The active camera position interpolates linearly, so endpoint heights bound the whole path.
        const double PathMinimum=OriginAltitude(LoadedScene)+FMath::Min(ActiveCameraStart.GetLocation().Z,ActiveCameraEnd.GetLocation().Z)/100.-FogViewDistanceM;
        Minimum=FMath::Min(Minimum,PathMinimum);
    }
    const double MaximumEFolds=(FogReferenceAltitudeASLM-Minimum)/FogScaleHeightM;
    const bool SafeDomain=!bFogEnabled||MaximumEFolds<=80.;bool Valid=SafeDomain;
    Proof->SetNumberField(TEXT("conservative_volume_minimum_asl_m"),Minimum);Proof->SetNumberField(TEXT("reference_to_volume_e_folds"),MaximumEFolds);
    Proof->SetBoolField(TEXT("domain_bound_includes_active_camera_path"),bActiveCameraPath);Proof->SetBoolField(TEXT("recording_volume_domain_valid"),SafeDomain);
    if(!SafeDomain)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOG_RECORDING_DOMAIN_INVALID e_folds=%.9f limit=80 minimum_asl_m=%.9f active_camera_path=%d"),MaximumEFolds,Minimum,bActiveCameraPath);
    const float Density=float(FogDensity(FogOpticalRangeM,bFogEnabled)),Falloff=float(FogFalloff(FogScaleHeightM));
    const double Reference=FogReferenceAltitudeASLM-OriginAltitude(LoadedScene);
    const FColor Albedo=FLinearColor(float(FogAlbedo),float(FogAlbedo),float(FogAlbedo)).ToFColorSRGB();
    for(TActorIterator<AExponentialHeightFog> It(GetWorld());It;++It) {
        const auto* F=It->GetComponent();if(!F)continue;
        const bool Matches=F->FogDensity==Density&&F->FogHeightFalloff==Falloff&&F->SecondFogData.FogDensity==0&&
            FMath::IsNearlyEqual(It->GetActorLocation().Z/100.,Reference,1.e-6)&&F->bEnableVolumetricFog==bFogEnabled&&
            F->VolumetricFogExtinctionScale==float(MatchedVolumetricScale)&&F->VolumetricFogDistance==float(FogViewDistanceM*100)&&
            F->VolumetricFogAlbedo==Albedo&&F->VolumetricFogScatteringDistribution==float(FogPhaseG)&&F->VolumetricFogEmissive==FLinearColor::Black&&
            F->StartDistance==0&&F->EndDistance==0&&F->FogCutoffDistance==0&&F->FogMaxOpacity==1&&F->VolumetricFogStartDistance==0&&F->VolumetricFogNearFadeInDistance==0&&
            !F->bOverrideLightColorsWithFogInscatteringColors&&!F->bEnableFSSS;
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("actor"),It->GetPathName());Row->SetBoolField(TEXT("matches_applied_settings"),Matches);
        Row->SetNumberField(TEXT("actual_density"),F->FogDensity);Row->SetNumberField(TEXT("actual_height_falloff"),F->FogHeightFalloff);Row->SetNumberField(TEXT("actual_reference_local_m"),It->GetActorLocation().Z/100.);
        Row->SetNumberField(TEXT("actual_extinction_scale"),F->VolumetricFogExtinctionScale);Row->SetNumberField(TEXT("actual_linear_albedo"),FLinearColor(F->VolumetricFogAlbedo).R);
        Components.Add(MakeShared<FJsonValueObject>(Row));Valid&=Matches;
    }
    Valid&=!Components.IsEmpty();Proof->SetArrayField(TEXT("component_readback"),Components);Proof->SetBoolField(TEXT("component_readback_valid"),Valid);
    Proof->SetStringField(TEXT("readback_scope"),TEXT("Actual game-thread component properties, not GPU attenuation or calibrated atmospheric radiometry."));
    RunManifest->SetObjectField(TEXT("fog_layer"),Proof);return Valid;
}

bool ATruthSimulation::RunFogOpticalProbe() {
    auto Proof=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Cases;
    const FString Directory=FPaths::ProjectSavedDir()/TEXT("Diagnostics/fog_optical_probe");IFileManager::Get().MakeDirectory(*Directory,true);
    auto Finish=[&](bool Passed,const FString& Error=FString()) {
        Proof->SetNumberField(TEXT("version"),1);Proof->SetBoolField(TEXT("passed"),Passed);Proof->SetStringField(TEXT("error"),Error);Proof->SetArrayField(TEXT("cases"),Cases);
        Proof->SetStringField(TEXT("scope"),TEXT("Actual isolated native SceneCapture SceneColorHDR float32 readback of unlit emissive targets, fog off/on. No tone-mapped PNG or scalar component readback is used as attenuation evidence. No claim of spectral/meteorological calibration."));
        FString Json;const bool Saved=FJsonSerializer::Serialize(Proof,TJsonWriterFactory<>::Create(&Json))&&FFileHelper::SaveStringToFile(Json,*(Directory+TEXT(".json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOG_OPTICAL_PROBE passed=%d cases=%d saved=%d error=%s"),Passed&&Saved,Cases.Num(),Saved,*Error);return Passed&&Saved;
    };
    if(!bDatasetTest||!FParse::Param(FCommandLine::Get(),TEXT("unattended"))||bRunning||bPreparing||bDatasetRendering||!Targets.IsEmpty()||!FleetTargets.IsEmpty())return Finish(false,TEXT("Probe requires a fresh unattended dataset-test process before actors or recording start."));
    auto* Material=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_TruthFogProbeUnlit.M_TruthFogProbeUnlit"));
    auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
    if(!Material||!Cube)return Finish(false,TEXT("Original unlit white probe material or engine cube is missing."));
    Material->EnsureIsComplete();
    if(!Material->IsComplete())return Finish(false,TEXT("Original probe material shaders are incomplete."));
    TArray<FFogSnapshot> Snapshots;for(TActorIterator<AExponentialHeightFog> It(GetWorld());It;++It)Snapshots.Emplace(*It);
    if(Snapshots.IsEmpty())return Finish(false,TEXT("No configured native fog component."));
    FProbeCvar FogEnabled(TEXT("r.VolumetricFog"),1),History(TEXT("r.VolumetricFog.TemporalReprojection"),0),Jitter(TEXT("r.VolumetricFog.Jitter"),0),GridPixels(TEXT("r.VolumetricFog.GridPixelSize"),4),GridZ(TEXT("r.VolumetricFog.GridSizeZ"),256);
    FProbeCvar* ProbeCvars[]={&FogEnabled,&History,&Jitter,&GridPixels,&GridZ};
    auto RecordCvars=[&]() {
        TArray<TSharedPtr<FJsonValue>> Rows;bool Matches=true;
        for(const auto* Cvar:ProbeCvars){Rows.Add(MakeShared<FJsonValueObject>(Cvar->Diagnostics()));Matches&=Cvar->Restored&&Cvar->Matches();}
        Proof->SetArrayField(TEXT("console_variables"),Rows);Proof->SetBoolField(TEXT("console_variables_restored"),Matches);return Matches;
    };
    FString CvarError;
    for(const auto* Cvar:ProbeCvars) {
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOG_PROBE_CVAR name=%s exists=%d original=%d requested=%d applied=%d original_flags=%u applied_flags=%u active=%d tagged_temp=%d"),*Cvar->Name,Cvar->Variable!=nullptr,Cvar->Original,Cvar->Requested,Cvar->Applied,uint32(Cvar->Flags),uint32(Cvar->AppliedFlags),Cvar->Active(),Cvar->Temporary);
        if(!Cvar->Active())CvarError+=FString::Printf(TEXT("%s%s"),CvarError.IsEmpty()?TEXT(""):TEXT(", "),*Cvar->Name);
    }
    if(!CvarError.IsEmpty()) {
        for(auto* Cvar:ProbeCvars)Cvar->Restore();RecordCvars();
        return Finish(false,TEXT("Probe CVar configuration failed: ")+CvarError+TEXT(". See console_variables for actual values and priority flags."));
    }
    auto* CaptureActor=GetWorld()->SpawnActor<ASceneCapture2D>();auto* TargetActor=GetWorld()->SpawnActor<AStaticMeshActor>();
    if(!CaptureActor||!TargetActor){if(CaptureActor)CaptureActor->Destroy();if(TargetActor)TargetActor->Destroy();return Finish(false,TEXT("Cannot create isolated probe actors."));}
    bool Restored=false;auto Restore=[&]() {
        if(Restored)return;for(const auto& Snapshot:Snapshots)Snapshot.Restore();for(auto* Cvar:ProbeCvars)Cvar->Restore();CaptureActor->Destroy();TargetActor->Destroy();GetWorld()->SendAllEndOfFrameUpdates();FlushRenderingCommands();Restored=true;
    };
    ON_SCOPE_EXIT {Restore();};
    auto* Capture=CaptureActor->GetCaptureComponent2D();Capture->bCaptureEveryFrame=false;Capture->bCaptureOnMovement=false;Capture->bAlwaysPersistRenderingState=false;
    Capture->CaptureSource=SCS_SceneColorHDR;Capture->PrimitiveRenderMode=ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList;Capture->ShowOnlyActors.Add(TargetActor);Capture->FOVAngle=30;
    Capture->bConsiderUnrenderedOpaquePixelAsFullyTranslucent=true;
    Capture->ShowFlags.SetFog(true);Capture->ShowFlags.SetVolumetricFog(true);Capture->ShowFlags.SetAtmosphere(false);Capture->ShowFlags.SetCloud(false);
    Capture->ShowFlags.SetSkyLighting(false);Capture->ShowFlags.SetGlobalIllumination(false);Capture->ShowFlags.SetLumenGlobalIllumination(false);Capture->ShowFlags.SetLumenReflections(false);Capture->ShowFlags.SetReflectionEnvironment(false);Capture->ShowFlags.SetScreenSpaceReflections(false);
    Capture->ShowFlags.SetTemporalAA(false);Capture->ShowFlags.SetMotionBlur(false);Capture->ShowFlags.SetEyeAdaptation(false);Capture->ShowFlags.SetBloom(false);
    Capture->PostProcessBlendWeight=1;Capture->PostProcessSettings.bOverride_AutoExposureMethod=true;Capture->PostProcessSettings.AutoExposureMethod=EAutoExposureMethod::AEM_Manual;
    Capture->PostProcessSettings.bOverride_AutoExposureApplyPhysicalCameraExposure=true;Capture->PostProcessSettings.AutoExposureApplyPhysicalCameraExposure=false;
    auto* Texture=NewObject<UTextureRenderTarget2D>(Capture);Texture->ClearColor=FLinearColor::Black;Texture->TargetGamma=1;Texture->InitCustomFormat(128,128,PF_A32B32G32R32F,true);Texture->UpdateResourceImmediate(true);Capture->TextureTarget=Texture;
    auto* Mesh=TargetActor->GetStaticMeshComponent();Mesh->SetMobility(EComponentMobility::Movable);Mesh->SetStaticMesh(Cube);Mesh->SetMaterial(0,Material);Mesh->SetCastShadow(false);Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    constexpr double Range=2000.,Height=1000.,ViewDistance=1000.;const double Origin=OriginAltitude(LoadedScene),Reference=Origin+100.;
    Proof->SetNumberField(TEXT("optical_range_5_percent_m"),Range);Proof->SetNumberField(TEXT("reference_altitude_asl_m"),Reference);Proof->SetNumberField(TEXT("e_folding_height_m"),Height);Proof->SetNumberField(TEXT("volumetric_view_distance_m"),ViewDistance);
    Proof->SetStringField(TEXT("capture_source"),TEXT("SCS_SceneColorHDR, PF_A32B32G32R32F, linear gamma, 128x128"));Proof->SetStringField(TEXT("isolation"),TEXT("Show-only unlit white target; albedo/emissive/inscatter zero; capture atmosphere/clouds/skylight/GI/reflections disabled; volume temporal history/jitter disabled temporarily."));
    Proof->SetStringField(TEXT("probe_material"),Material->GetPathName());Proof->SetStringField(TEXT("probe_mesh"),Cube->GetPathName());
    auto CapturePixels=[&](const FString& Label,TArray<FLinearColor>& Pixels,TSharedRef<FJsonObject> Record) {
        Capture->bCameraCutThisFrame=true;Capture->CaptureScene();FlushRenderingCommands();FReadSurfaceDataFlags Flags(RCM_MinMax);Flags.SetLinearToGamma(false);
        if(!Texture->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Pixels,Flags)||Pixels.Num()!=128*128)return false;
        TArray<uint8> Bytes;Bytes.Append(reinterpret_cast<const uint8*>("TTHDR001"),8);const uint32 Width=128,Rows=128;Bytes.Append(reinterpret_cast<const uint8*>(&Width),4);Bytes.Append(reinterpret_cast<const uint8*>(&Rows),4);Bytes.Append(reinterpret_cast<const uint8*>(Pixels.GetData()),Pixels.Num()*sizeof(FLinearColor));
        const FString Relative=Label+TEXT(".f32");if(!FFileHelper::SaveArrayToFile(Bytes,*(Directory/Relative)))return false;
        Record->SetStringField(TEXT("file"),Relative);Record->SetStringField(TEXT("sha256"),HashBytes(Bytes));Record->SetNumberField(TEXT("bytes"),Bytes.Num());return true;
    };
    bool Passed=true;
    for(double Offset:{0.,500.})for(double Distance:{100.,500.,900.,1500.,3000.}) {
        const double Altitude=Reference+Offset;CaptureActor->SetActorLocation(FVector(0,0,(Altitude-Origin)*100));CaptureActor->SetActorRotation(FRotator::ZeroRotator);
        const double Width=2*Distance*std::tan(15.*UE_PI/180.)*.85;TargetActor->SetActorScale3D(FVector(.02,Width,Width));TargetActor->SetActorLocation(FVector(Distance*100+1,0,(Altitude-Origin)*100));
        TArray<FLinearColor> Off,On;auto OffRecord=MakeShared<FJsonObject>(),OnRecord=MakeShared<FJsonObject>();
        const FString Name=FString::Printf(TEXT("h%04d_d%04d"),int32(Offset),int32(Distance));
        for(const auto& Snapshot:Snapshots) {
            auto* F=Snapshot.Actor->GetComponent();Snapshot.Actor->SetActorLocation(FVector(0,0,(Reference-Origin)*100));ConfigureFog(F,false,Range,Height,0,0,ViewDistance);
            F->SkyLightCaptureAffectsHeightFogStrength=0;F->SkyAtmosphereAmbientContributionColorScale=FLinearColor::Black;F->InscatteringColorCubemap=nullptr;F->MarkRenderStateDirty();
        }
        if(!CapturePixels(Name+TEXT("_off"),Off,OffRecord)){Restore();return Finish(false,TEXT("Cannot read or preserve fog-off HDR pixels."));}
        for(const auto& Snapshot:Snapshots)ConfigureFog(Snapshot.Actor->GetComponent(),true,Range,Height,0,0,ViewDistance);
        for(const auto& Snapshot:Snapshots){auto* F=Snapshot.Actor->GetComponent();F->SkyLightCaptureAffectsHeightFogStrength=0;F->SkyAtmosphereAmbientContributionColorScale=FLinearColor::Black;F->InscatteringColorCubemap=nullptr;F->MarkRenderStateDirty();}
        if(!CapturePixels(Name+TEXT("_on"),On,OnRecord)){Restore();return Finish(false,TEXT("Cannot read or preserve fog-on HDR pixels."));}
        double OffMean=0,OnMean=0;bool Finite=true;for(int32 Y=62;Y<66;++Y)for(int32 X=62;X<66;++X) {
            const auto& A=Off[Y*128+X];const auto& B=On[Y*128+X];Finite&=FMath::IsFinite(A.R)&&FMath::IsFinite(A.G)&&FMath::IsFinite(A.B)&&FMath::IsFinite(B.R)&&FMath::IsFinite(B.G)&&FMath::IsFinite(B.B);
            OffMean+=(double(A.R)+A.G+A.B)/48.;OnMean+=(double(B.R)+B.G+B.B)/48.;
        }
        const double Expected=std::exp(-MorOpticalDepth/Range*std::exp(-Offset/Height)*Distance),Ratio=OffMean>0?OnMean/OffMean:-1;
        const double RelativeError=FMath::Abs(Ratio-Expected)/Expected;const bool Valid=Finite&&OffMean>.1&&OffMean<10&&Ratio>=0&&Ratio<=1.01&&RelativeError<=.03;
        auto Row=MakeShared<FJsonObject>();Row->SetNumberField(TEXT("distance_m"),Distance);Row->SetNumberField(TEXT("height_above_reference_m"),Offset);Row->SetStringField(TEXT("fog_path"),Distance<ViewDistance?TEXT("near_volumetric"):TEXT("volumetric_plus_far_analytic"));
        Row->SetNumberField(TEXT("off_linear_rgb_mean"),OffMean);Row->SetNumberField(TEXT("on_linear_rgb_mean"),OnMean);Row->SetNumberField(TEXT("measured_transmittance"),Ratio);Row->SetNumberField(TEXT("expected_transmittance"),Expected);Row->SetNumberField(TEXT("relative_error"),RelativeError);Row->SetBoolField(TEXT("passed"),Valid);Row->SetObjectField(TEXT("off_hdr"),OffRecord);Row->SetObjectField(TEXT("on_hdr"),OnRecord);Cases.Add(MakeShared<FJsonValueObject>(Row));Passed&=Valid;
    }
    Restore();bool PropertiesRestored=true;for(const auto& Snapshot:Snapshots)PropertiesRestored&=Snapshot.Matches();
    const bool CvarsRestored=RecordCvars();
    Proof->SetBoolField(TEXT("fog_component_properties_restored"),PropertiesRestored);Proof->SetNumberField(TEXT("relative_error_limit"),.03);Proof->SetStringField(TEXT("tolerance_scope"),TEXT("3% first-pass raster volume-integration tolerance; observed errors are preserved per case. This is not a universal calibration tolerance."));
    return Finish(Passed&&PropertiesRestored&&CvarsRestored);
}
