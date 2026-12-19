// Original TruthTracks cloud integration and explicit scenario clock, MIT.
#include "TruthSimulation.h"
#include "TruthCloudSettings.h"
#include "Components/VolumetricCloudComponent.h"
#include "Components/SkyAtmosphereComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/VolumeTexture.h"
#include "EngineUtils.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "HAL/IConsoleManager.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/ScopeExit.h"
#include "Serialization/JsonSerializer.h"
#include "DynamicRHI.h"
#include "Misc/CoreDelegates.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
// Optional bounded capture diagnostic. No flag leaves original assets/quality intact.
int32 CloudSamplingMaximum() {
    FString Value;if(!FParse::Value(FCommandLine::Get(),TEXT("TTCloudSamplingMax="),Value))return FCString::Strifind(FCommandLine::Get(),TEXT("TTCloudSamplingMax="))?-1:0;
    return Value==TEXT("192")?192:Value==TEXT("768")?768:-1;
}
// Orientation is an isolated optical-field diagnostic, never a production default.
int32 CloudLatticeOrientation() {
    FString Value;if(!FParse::Value(FCommandLine::Get(),TEXT("TTCloudLatticeOrientation="),Value))return FCString::Strifind(FCommandLine::Get(),TEXT("TTCloudLatticeOrientation="))?-2:-1;
    return Value==TEXT("0")?0:Value==TEXT("1")?1:-2;
}
constexpr double CloudLatticeRotation[3][3]={
    {0.73514786313799829,-0.18908736130335457,0.65100198856760016},
    {0.31205175409238545,0.94691109369499149,-0.077350393697903336},
    {-0.60181502315204827,0.26001028909004714,0.75512470988295022}
};
std::array<double,3> CloudLatticeRotate(const std::array<double,3>& Value) {
    std::array<double,3> Result{};for(int32 Row=0;Row<3;++Row)for(int32 Column=0;Column<3;++Column)Result[Row]+=CloudLatticeRotation[Row][Column]*Value[Column];return Result;
}
std::array<std::array<double,3>,3> CloudLatticePhases(const truthcloud::Settings& Config,double TimeS,double Latitude,double Longitude,double AltitudeM) {
    auto Result=truthcloud::phases(Config,TimeS,Latitude,Longitude,AltitudeM);if(CloudLatticeOrientation()!=1)return Result;
    // Rotate the unwrapped anchor and wind, not their fractional phases.
    const auto Anchor=CloudLatticeRotate(truthcloud::geographic_anchor(Latitude,Longitude,AltitudeM));
    const auto Velocity=CloudLatticeRotate(truthcloud::wind_velocity(Config.wind_mps,Config.wind_from_deg));
    for(int32 Band=1;Band<3;++Band)for(int32 Axis=0;Axis<3;++Axis) {
        const uint32 Key=uint32(Config.seed)^truthcloud::hash(uint32(Band*3+Axis)*0x9e3779b9u+0xa511e9b3u);
        const double SeedOffset=(double(truthcloud::hash(Key))+.5)/4294967296.;
        Result[Band][Axis]=truthcloud::wrap((Anchor[Axis]-Velocity[Axis]*TimeS)/truthcloud::PeriodsM[Band]+SeedOffset);
    }
    return Result;
}
bool CloudLatticeReadback(UMaterialInstanceDynamic* Material,TSharedPtr<FJsonObject>& Proof) {
    const int32 Orientation=CloudLatticeOrientation();float Actual=-1;
    if(Orientation<0||!Material||!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudNoiseOrientation")),Actual)||Actual!=float(Orientation))return false;
    Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetStringField(TEXT("model"),TEXT("shape_erosion_orthonormal_lattice_v1"));Proof->SetNumberField(TEXT("orientation"),Actual);
    TArray<TSharedPtr<FJsonValue>> Matrix;for(int32 Row=0;Row<3;++Row) {
        TArray<TSharedPtr<FJsonValue>> Values;for(int32 Column=0;Column<3;++Column)Values.Add(MakeShared<FJsonValueNumber>(Orientation==1?CloudLatticeRotation[Row][Column]:double(Row==Column)));
        Matrix.Add(MakeShared<FJsonValueArray>(Values));
    }
    Proof->SetArrayField(TEXT("rotation_enu"),Matrix);Proof->SetStringField(TEXT("phase_model"),TEXT("unwrapped_anchor_and_wind_then_wrap_v1"));
    Proof->SetStringField(TEXT("scope"),TEXT("Orientation0/1 changes the 3D shape and erosion field, including its opacity and cloud shadows. Weather/conservative coverage and real-ASL envelope remain unchanged. Not equal cloud realizations, measured clouds or accepted production morphology."));return true;
}
// An isolated broad-weather cause diagnostic; no production defaults.
int32 CloudWeatherDepthMode() {
    FString Value;if(!FParse::Value(FCommandLine::Get(),TEXT("TTCloudWeatherDepth="),Value))return FCString::Strifind(FCommandLine::Get(),TEXT("TTCloudWeatherDepth="))?-2:-1;
    return Value==TEXT("0")?0:Value==TEXT("1")?1:-2;
}
bool CloudWeatherDepthReadback(UVolumetricCloudComponent* Component,UMaterialInstanceDynamic* Material,double BaseM,double OriginM,TSharedPtr<FJsonObject>& Proof) {
    const int32 Mode=CloudWeatherDepthMode();float Actual=-1,Base=-1,East=-1,North=-1;
    if(Mode<0||!Component||!Material||!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudWeatherDepthMode")),Actual)||Actual!=float(Mode)||
        !Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudBaseM")),Base)||Base!=float(BaseM)||
        !Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudWeatherDepthEast")),East)||East!=(Mode==1?1.5f:0.f)||
        !Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudWeatherDepthNorth")),North)||North!=(Mode==1?.75f:0.f))return false;
    const double ActualOrigin=-Component->GetComponentLocation().Z/100.;if(!FMath::IsFinite(ActualOrigin)||FMath::Abs(ActualOrigin-OriginM)>1e-8)return false;
    Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetStringField(TEXT("model"),TEXT("altitude_sheared_weather_domain_v1"));Proof->SetNumberField(TEXT("mode"),Actual);
    Proof->SetArrayField(TEXT("shear_east_north_m_per_m"),{MakeShared<FJsonValueNumber>(East),MakeShared<FJsonValueNumber>(North)});
    Proof->SetNumberField(TEXT("actual_main_base_asl_m"),Base);Proof->SetNumberField(TEXT("actual_origin_asl_m"),ActualOrigin);
    Proof->SetStringField(TEXT("height_anchor"),TEXT("main_cloud_base_asl_m"));
    Proof->SetStringField(TEXT("scope"),TEXT("Weather-domain UV translation with actual ASL height; identical original weather/coverage distribution over each complete horizontal period. Vertical coherence, shape-envelope correlation, integrated opacity and cloud shadows change. No equal3Dfield or production morphology acceptance."));return true;
}
// Isolated opt-in broad3D weather candidate, no production defaults.
int32 CloudVolumeWeatherMode() {
    FString Value;if(!FParse::Value(FCommandLine::Get(),TEXT("TTCloudVolumeWeather="),Value))return FCString::Strifind(FCommandLine::Get(),TEXT("TTCloudVolumeWeather="))?-2:-1;
    return Value==TEXT("0")?0:Value==TEXT("1")?1:-2;
}
bool CloudVolumeWeatherReadback(UVolumetricCloudComponent* Component,UMaterialInstanceDynamic* Material,double BaseM,double OriginM,TSharedPtr<FJsonObject>& Proof) {
    const int32 Mode=CloudVolumeWeatherMode();float Actual=-1,Period=-1,Base=-1;
    if(Mode<0||!Component||!Material||!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudVolumeWeatherMode")),Actual)||Actual!=float(Mode)||
        !Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudVolumeWeatherPeriodM")),Period)||Period!=32768.f||
        !Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudBaseM")),Base)||Base!=float(BaseM))return false;
    const double ActualOrigin=-Component->GetComponentLocation().Z/100.;if(!FMath::IsFinite(ActualOrigin)||FMath::Abs(ActualOrigin-OriginM)>1e-8)return false;
    Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetStringField(TEXT("model"),TEXT("shape128_g_broad_volume_weather_v1"));Proof->SetNumberField(TEXT("mode"),Actual);
    Proof->SetStringField(TEXT("texture_parameter"),TEXT("CloudShapeNoise128"));Proof->SetStringField(TEXT("channel"),TEXT("g"));Proof->SetNumberField(TEXT("period_m"),Period);Proof->SetNumberField(TEXT("explicit_lod"),0);
    Proof->SetNumberField(TEXT("actual_main_base_asl_m"),Base);Proof->SetNumberField(TEXT("actual_origin_asl_m"),ActualOrigin);
    Proof->SetStringField(TEXT("scope"),TEXT("One existing Shape128.G trilinear lookup for broad3D main-deck weather, using actual existing weather phase.xyz. Approximate CDF fit only; final extinction, optical depth and cloud shadows change. Original upper cirrus, shell, shape/erosion/envelope/constants and clock remain. Not production acceptance."));return true;
}
// Density model of the active cloud layer (1 accepted V1, 2 density V2, 3 density V3). Set by
// ApplyClouds before any material/spec lookup; diagnostics are V1-only.
int32 GTruthCloudModel=1;
const TCHAR* CloudMaterialPath() {if(GTruthCloudModel==4)return TEXT("/Game/Materials/M_TruthCloudsV4.M_TruthCloudsV4");if(GTruthCloudModel==3)return TEXT("/Game/Materials/M_TruthCloudsV3.M_TruthCloudsV3");if(GTruthCloudModel==2)return TEXT("/Game/Materials/M_TruthCloudsV2.M_TruthCloudsV2");if(CloudVolumeWeatherMode()>=0)return TEXT("/Game/Materials/Diagnostics/M_TruthCloudVolumeWeatherV1.M_TruthCloudVolumeWeatherV1");if(CloudWeatherDepthMode()>=0)return TEXT("/Game/Materials/Diagnostics/M_TruthCloudWeatherDepthV1.M_TruthCloudWeatherDepthV1");if(CloudLatticeOrientation()>=0)return TEXT("/Game/Materials/Diagnostics/M_TruthCloudLatticeV1.M_TruthCloudLatticeV1");return CloudSamplingMaximum()>0?TEXT("/Game/Materials/Diagnostics/M_TruthCloudSamplingV1.M_TruthCloudSamplingV1"):TEXT("/Game/Materials/M_TruthClouds.M_TruthClouds");}
const TCHAR* CloudSpecPath() {if(GTruthCloudModel==4)return TEXT("data/assets/atmosphere/cloud_material_v4.json");if(GTruthCloudModel==3)return TEXT("data/assets/atmosphere/cloud_material_v3.json");if(GTruthCloudModel==2)return TEXT("data/assets/atmosphere/cloud_material_v2.json");if(CloudVolumeWeatherMode()>=0)return TEXT("data/assets/atmosphere/cloud_volume_weather_diagnostic_v1.json");if(CloudWeatherDepthMode()>=0)return TEXT("data/assets/atmosphere/cloud_weather_depth_diagnostic_v1.json");if(CloudLatticeOrientation()>=0)return TEXT("data/assets/atmosphere/cloud_lattice_diagnostic_v1.json");return CloudSamplingMaximum()>0?TEXT("data/assets/atmosphere/cloud_sampling_diagnostic_v1.json"):TEXT("data/assets/atmosphere/cloud_material.json");}
TArray<TPair<FString,FString>> CloudSamplingOverrides() {
    if(CloudSamplingMaximum()<=0)return {};
    return {{TEXT("r.VolumetricCloud.ViewRaySampleMaxCount"),FString::FromInt(CloudSamplingMaximum())},
        {TEXT("r.VolumetricCloud.DistanceToSampleMaxCount"),TEXT("15")},
        {TEXT("r.VolumetricCloud.SampleMinCount"),TEXT("2")},
        {TEXT("r.VolumetricCloud.StepSizeOnZeroConservativeDensity"),TEXT("1")}};
}
bool CloudSamplingReadback(UVolumetricCloudComponent* Component,UMaterialInstanceDynamic* Material,TSharedPtr<FJsonObject>& Proof) {
    if(CloudSamplingMaximum()<=0)return false;
    float Filter=-1;if(!Component||!Material||!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudSamplingFilterStepM")),Filter)||Filter!=78.125f||
        Component->ViewSampleCountScale!=float(CloudSamplingMaximum())/96.f)return false;
    Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetStringField(TEXT("model"),TEXT("fixed_primary_filter_sampling_v1"));
    Proof->SetNumberField(TEXT("requested_primary_max"),CloudSamplingMaximum());Proof->SetNumberField(TEXT("primary_component_scale"),Component->ViewSampleCountScale);Proof->SetNumberField(TEXT("fixed_filter_step_m"),Filter);
    auto Values=MakeShared<FJsonObject>();
    for(const auto& Pair:CloudSamplingOverrides()) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(*Pair.Key);
        if(!Variable||!FMath::IsFinite(Variable->GetFloat())||Variable->GetFloat()!=FCString::Atof(*Pair.Value))return false;
        Values->SetNumberField(Pair.Key,Variable->GetFloat());
    }
    auto* Clamp=IConsoleManager::Get().FindConsoleVariable(TEXT("r.VolumetricCloud.SampleClampCount"));if(!Clamp||Clamp->GetInt()<CloudSamplingMaximum())return false;
    Values->SetNumberField(TEXT("r.VolumetricCloud.SampleClampCount"),Clamp->GetInt());Proof->SetBoolField(TEXT("sample_clamp_owned"),false);
    Proof->SetObjectField(TEXT("renderer_cvars"),Values);Proof->SetStringField(TEXT("scope"),TEXT("Diagnostic clone, fixed78.125m primary-view/reflection noise filtering. Sampling controls are separately recorded; lattice/weather diagnostics may additionally change the 3D field. No production morphology acceptance."));
    return true;
}
const FName AtmosphereConsoleTag(TEXT("TruthTracksAtmosphereDataset"));
bool CloudSkyAOExpected(int32 Preset) {return Preset>0&&!FParse::Param(FCommandLine::Get(),TEXT("TTSkyCloudAOOff"));}
void ConfigureCloudSkyAO(UWorld* World,bool Enabled) {
    const auto* Defaults=GetDefault<USkyLightComponent>();
    for(TObjectIterator<USkyLightComponent> It;It;++It)if(It->GetWorld()==World&&It->IsRegistered()) {
        It->bCloudAmbientOcclusion=Enabled;It->CloudAmbientOcclusionStrength=1.f;
        It->CloudAmbientOcclusionExtent=Defaults->CloudAmbientOcclusionExtent;
        It->CloudAmbientOcclusionMapResolutionScale=Defaults->CloudAmbientOcclusionMapResolutionScale;
        It->CloudAmbientOcclusionApertureScale=Defaults->CloudAmbientOcclusionApertureScale;It->MarkRenderStateDirty();
    }
}
bool CloudSkyAOReadback(UWorld* World,bool Enabled,TSharedPtr<FJsonObject>& Proof) {
    Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetBoolField(TEXT("enabled"),Enabled);
    Proof->SetBoolField(TEXT("diagnostic_disabled"),FParse::Param(FCommandLine::Get(),TEXT("TTSkyCloudAOOff")));
    const auto* Defaults=GetDefault<USkyLightComponent>();auto* Variable=IConsoleManager::Get().FindConsoleVariable(TEXT("r.VolumetricCloud.SkyAO"));
    if(!Variable)return false;Proof->SetNumberField(TEXT("renderer_cvar"),Variable->GetInt());bool Valid=!Enabled||Variable->GetInt()>0;
    TArray<TSharedPtr<FJsonValue>> Lights;
    for(TObjectIterator<USkyLightComponent> It;It;++It)if(It->GetWorld()==World&&It->IsRegistered()&&It->IsVisible()) {
        auto Light=MakeShared<FJsonObject>();Light->SetStringField(TEXT("component"),It->GetPathName());Light->SetBoolField(TEXT("enabled"),It->bCloudAmbientOcclusion);
        Light->SetBoolField(TEXT("realtime_capture"),It->bRealTimeCapture);Light->SetNumberField(TEXT("strength"),It->CloudAmbientOcclusionStrength);
        Light->SetNumberField(TEXT("extent_km"),It->CloudAmbientOcclusionExtent);Light->SetNumberField(TEXT("resolution_scale"),It->CloudAmbientOcclusionMapResolutionScale);
        Light->SetNumberField(TEXT("aperture_scale"),It->CloudAmbientOcclusionApertureScale);
        Valid&=It->bCloudAmbientOcclusion==Enabled&&It->bRealTimeCapture&&It->CloudAmbientOcclusionStrength==1.f&&
            It->CloudAmbientOcclusionExtent==Defaults->CloudAmbientOcclusionExtent&&It->CloudAmbientOcclusionMapResolutionScale==Defaults->CloudAmbientOcclusionMapResolutionScale&&
            It->CloudAmbientOcclusionApertureScale==Defaults->CloudAmbientOcclusionApertureScale;
        Lights.Add(MakeShared<FJsonValueObject>(Light));
    }
    Valid&=!Lights.IsEmpty();Proof->SetArrayField(TEXT("skylights"),Lights);Proof->SetBoolField(TEXT("readback_valid"),Valid);
    Proof->SetStringField(TEXT("scope"),TEXT("Native cloud occlusion of atmospheric multi-scattered sky/ambient light, with strength1 and engine-default aperture/extent/resolution. Actual component and CVar readbacks, checked per shutter sample. Not a water tint, solar multiplier or calibrated hemispherical radiometry."));return Valid;
}
uint32 CloudPriority(IConsoleVariable* Variable) {return uint32(Variable->GetFlags())&uint32(ECVF_SetByMask);}
bool CloudConsoleValue(IConsoleVariable* Variable,const FString& Value) {
    return Variable&&FMath::IsFinite(Variable->GetFloat())&&FMath::Abs(double(Variable->GetFloat())-FCString::Atod(*Value))<1e-6;
}
void ApplyCloudQuality(UVolumetricCloudComponent* Component,int32 Quality,bool Dataset) {
    if(!Component)return;const auto Q=GTruthCloudModel>=3?truthcloud::quality_v3(Quality,Dataset):GTruthCloudModel==2?truthcloud::quality_v2(Quality,Dataset):truthcloud::quality(Quality,Dataset);
    Component->SetViewSampleCountScale(Dataset&&CloudSamplingMaximum()>0?float(CloudSamplingMaximum())/96.f:float(Q.view));Component->SetReflectionViewSampleCountScale(float(Q.reflection));
    Component->SetShadowViewSampleCountScale(float(Q.shadow));Component->SetShadowReflectionViewSampleCountScale(float(Q.shadow_reflection));
    Component->SetTracingStartMaxDistance(float(Q.trace_km));Component->SetTracingStartDistanceFromCamera(0);
    Component->SetTracingMaxDistance(float(Q.trace_km));Component->SetShadowTracingDistance(float(Q.shadow_km));
    Component->TracingMaxDistanceMode=EVolumetricCloudTracingMaxDistanceMode::DistanceFromPointOfView;
    Component->SetbUsePerSampleAtmosphericLightTransmittance(true);Component->SetStopTracingTransmittanceThreshold(.001f);
    Component->SetSkyLightCloudBottomOcclusion(.1f);
}
FString CloudHash(const TArray<uint8>& Bytes) {uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();}
bool CloudReadJson(const FString& File,TSharedPtr<FJsonObject>& Object,TArray<uint8>& Bytes,int64 Limit=131072) {
    FString Text;return IFileManager::Get().FileSize(*File)>0&&IFileManager::Get().FileSize(*File)<=Limit&&FFileHelper::LoadFileToArray(Bytes,*File)&&FFileHelper::LoadFileToString(Text,*File)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Object)&&Object;
}
bool CloudPackage(const TSharedPtr<FJsonObject>& Item,const FString& ExpectedPath,int64 Limit) {
    FString Path,File,Hash;TArray<uint8> Bytes;
    if(!Item||!Item->TryGetStringField(TEXT("path"),Path)||Path!=ExpectedPath||!Item->TryGetStringField(TEXT("file"),File)||!Item->TryGetStringField(TEXT("sha256"),Hash)||!Path.StartsWith(TEXT("/Game/")))return false;
    const int32 Dot=Path.Find(TEXT("."));if(Dot<7)return false;FString Package=Path.Left(Dot);const FString Expected=TEXT("Content/")+Package.Mid(6)+TEXT(".uasset");
    return File==Expected&&IFileManager::Get().FileSize(*(FPaths::ProjectDir()/File))>0&&IFileManager::Get().FileSize(*(FPaths::ProjectDir()/File))<=Limit&&FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/File))&&CloudHash(Bytes)==Hash;
}
FLinearColor CloudPhaseColor(const std::array<double,3>& Phase) {
    float Values[3];for(int32 I=0;I<3;++I){Values[I]=float(Phase[I]);if(Values[I]>=1)Values[I]=0;}
    return FLinearColor(Values[0],Values[1],Values[2],0);
}
TArray<TSharedPtr<FJsonValue>> CloudVector(double X,double Y,double Z) {return {MakeShared<FJsonValueNumber>(X),MakeShared<FJsonValueNumber>(Y),MakeShared<FJsonValueNumber>(Z)};}
bool CloudAssets(UMaterialInstanceDynamic* Material,bool Bind,TSharedPtr<FJsonObject>& Spec,TArray<uint8>& Bytes,TArray<TSharedPtr<FJsonValue>>& Proof) {
    const TSharedPtr<FJsonObject>* Asset=nullptr;const TSharedPtr<FJsonObject>* Textures=nullptr;const TSharedPtr<FJsonObject>* Sources=nullptr;bool Passed=false;
    if(!Material||!CloudReadJson(FPaths::ProjectDir()/CloudSpecPath(),Spec,Bytes)||!Spec->TryGetBoolField(TEXT("passed"),Passed)||!Passed||
       !Spec->TryGetObjectField(TEXT("material"),Asset)||!CloudPackage(*Asset,CloudMaterialPath(),4*1024*1024)||
       Material->GetMaterial()->GetPathName()!=CloudMaterialPath()||Material->GetMaterial()->MaterialDomain!=MD_Volume||
       !Spec->TryGetObjectField(TEXT("textures"),Textures)||(*Textures)->Values.Num()!=2||!Spec->TryGetObjectField(TEXT("source_sha256"),Sources)||(*Sources)->Values.IsEmpty()||(*Sources)->Values.Num()>32)return false;
    if(CloudSamplingMaximum()>0) {
        const TSharedPtr<FJsonObject>* Diagnostic=nullptr;double Version=0,Filter=0;FString Model;
        if(!Spec->TryGetObjectField(TEXT("sampling_diagnostic"),Diagnostic)||!(*Diagnostic)->TryGetNumberField(TEXT("version"),Version)||Version!=1||
            !(*Diagnostic)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("fixed_primary_filter_sampling_v1")||
            !(*Diagnostic)->TryGetNumberField(TEXT("filter_step_m"),Filter)||Filter!=78.125)return false;
    }
    if(CloudLatticeOrientation()>=0) {
        const TSharedPtr<FJsonObject>* Diagnostic=nullptr;double Version=0;FString Model;
        if(!Spec->TryGetObjectField(TEXT("lattice_diagnostic"),Diagnostic)||!(*Diagnostic)->TryGetNumberField(TEXT("version"),Version)||Version!=1||
            !(*Diagnostic)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("shape_erosion_orthonormal_lattice_v1"))return false;
    }
    if(CloudWeatherDepthMode()>=0) {
        const TSharedPtr<FJsonObject>* Diagnostic=nullptr;double Version=0;FString Model;
        if(!Spec->TryGetObjectField(TEXT("weather_depth_diagnostic"),Diagnostic)||!(*Diagnostic)->TryGetNumberField(TEXT("version"),Version)||Version!=1||
            !(*Diagnostic)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("altitude_sheared_weather_domain_v1"))return false;
    }
    if(CloudVolumeWeatherMode()>=0) {
        const TSharedPtr<FJsonObject>* Diagnostic=nullptr;double Version=0,Period=0;FString Model;
        if(!Spec->TryGetObjectField(TEXT("volume_weather_diagnostic"),Diagnostic)||!(*Diagnostic)->TryGetNumberField(TEXT("version"),Version)||Version!=1||
            !(*Diagnostic)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("shape128_g_broad_volume_weather_v1")||!(*Diagnostic)->TryGetNumberField(TEXT("period_m"),Period)||Period!=32768)return false;
    }
    TSet<UTexture*> Expected;
    for(const auto& Pair:TArray<TPair<const TCHAR*,int32>>{{TEXT("CloudShapeNoise128"),128},{TEXT("CloudErosionNoise32"),32}}) {
        const TSharedPtr<FJsonObject>* Texture=nullptr;const TArray<TSharedPtr<FJsonValue>>* Dimensions=nullptr;FString Path;
        if(!(*Textures)->TryGetObjectField(Pair.Key,Texture)||!(*Texture)->TryGetStringField(TEXT("path"),Path)||
           !(Path.StartsWith(TEXT("/Game/Atmosphere/"))||Path.StartsWith(TEXT("/Game/Materials/")))||!CloudPackage(*Texture,Path,64ll*1024*1024)||
           !(*Texture)->TryGetArrayField(TEXT("dimensions"),Dimensions)||Dimensions->Num()!=3)return false;
        for(const auto& D:*Dimensions){double N=0;if(!D->TryGetNumber(N)||N!=Pair.Value)return false;}
        auto* Volume=LoadObject<UVolumeTexture>(nullptr,*Path);if(!Volume)return false;
#if WITH_EDITOR
        // Editor -game may still be building platform data after LoadObject.
        // Wait for that data rather than accepting source dimensions or a
        // temporary checkerboard resource as the texture used by the renderer.
        Volume->BlockOnAnyAsyncBuild();
#endif
        if(Volume->GetSizeX()!=Pair.Value||Volume->GetSizeY()!=Pair.Value||Volume->GetSizeZ()!=Pair.Value||Volume->SRGB)return false;
        if(Bind)Material->SetTextureParameterValue(Pair.Key,Volume);
        UTexture* Actual=nullptr;if(!Material->GetTextureParameterValue(FMaterialParameterInfo(Pair.Key),Actual)||Actual!=Volume)return false;
        Expected.Add(Volume);auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("parameter"),Pair.Key);Item->SetStringField(TEXT("path"),Path);
        Item->SetArrayField(TEXT("dimensions"),{MakeShared<FJsonValueNumber>(Pair.Value),MakeShared<FJsonValueNumber>(Pair.Value),MakeShared<FJsonValueNumber>(Pair.Value)});Item->SetBoolField(TEXT("srgb"),Volume->SRGB);
        Proof.Add(MakeShared<FJsonValueObject>(Item));
    }
    TArray<UTexture*> Used;Material->GetUsedTextures(Used);
    if(Used.Num()!=Expected.Num())return false;for(auto* Texture:Used)if(!Expected.Contains(Texture))return false;
    for(const auto& Pair:(*Sources)->Values) {
        const FString SourcePath(*Pair.Key);FString Hash;TArray<uint8> Source;
        if(SourcePath.IsEmpty()||SourcePath.StartsWith(TEXT("/"))||SourcePath.Contains(TEXT(":"))||SourcePath.Contains(TEXT(".."))||SourcePath.Contains(TEXT("\\"))||
           !Pair.Value->TryGetString(Hash)||!FFileHelper::LoadFileToArray(Source,*(FPaths::ProjectDir()/SourcePath))||Source.Num()>1024*1024||CloudHash(Source)!=Hash)return false;
    }
    return true;
}
}

bool ATruthSimulation::ConfigureAtmosphereDataset(bool Enable) {
    auto& Console=IConsoleManager::Get();
    if(!Enable) {
        bool Restored=true;TArray<TSharedPtr<FJsonValue>> Readbacks;
        for(const auto& Pair:AtmosphereConsoleOverrides) {
            IConsoleVariable* Variable=Console.FindConsoleVariable(*Pair.Key);if(!Variable){Restored=false;continue;}
            const uint32* Owned=AtmosphereConsoleOwnedPriorities.Find(Pair.Key);const uint32* Prior=AtmosphereConsoleSavedPriorities.Find(Pair.Key);const FString* Saved=AtmosphereConsoleSavedValues.Find(Pair.Key);
            if(!Owned||!Prior||!Saved){Restored=false;continue;}
            auto Readback=MakeShared<FJsonObject>();Readback->SetStringField(TEXT("name"),Pair.Key);Readback->SetStringField(TEXT("baseline_value"),*Saved);Readback->SetNumberField(TEXT("baseline_priority"),*Prior);
            Readback->SetNumberField(TEXT("owned_priority"),*Owned);
            // A user or another system may change a renderer control while a
            // dataset is active. Retain that external value/priority on exit.
            if(CloudPriority(Variable)!=*Owned||!CloudConsoleValue(Variable,Pair.Value)) {
                const FString External=Variable->GetString();const uint32 ExternalPriority=CloudPriority(Variable);
                // Remove only our tagged Temp entry even when another owner's
                // higher-priority value hides it, so a future console unset
                // cannot reveal a stale dataset override.
                if(*Owned==uint32(ECVF_SetByTemp))Variable->Unset(ECVF_SetByTemp,AtmosphereConsoleTag);
                if(!CloudConsoleValue(Variable,External)||CloudPriority(Variable)!=ExternalPriority) {
                    Variable->Set(*External,EConsoleVariableFlags(ExternalPriority));
                    if(!CloudConsoleValue(Variable,External)||CloudPriority(Variable)!=ExternalPriority) {
                        Variable->SetWithCurrentPriority(*External);Variable->SetFlags(EConsoleVariableFlags((uint32(Variable->GetFlags())&~uint32(ECVF_SetByMask))|ExternalPriority));
                    }
                }
                const bool Preserved=CloudConsoleValue(Variable,External)&&CloudPriority(Variable)==ExternalPriority;Restored&=Preserved;
                Readback->SetBoolField(TEXT("external_change_detected"),true);Readback->SetBoolField(TEXT("external_change_preserved"),Preserved);
                Readback->SetStringField(TEXT("external_value"),External);Readback->SetNumberField(TEXT("external_priority"),ExternalPriority);
                Readback->SetStringField(TEXT("actual_value"),Variable->GetString());Readback->SetNumberField(TEXT("actual_priority"),CloudPriority(Variable));Readbacks.Add(MakeShared<FJsonValueObject>(Readback));
                UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_ATMOSPHERE_RESTORE_EXTERNAL_CHANGE name=%s value=%s priority=%u preserved=%d"),*Pair.Key,*Variable->GetString(),CloudPriority(Variable),Preserved);continue;
            }
            if(*Owned==uint32(ECVF_SetByTemp))Variable->Unset(ECVF_SetByTemp,AtmosphereConsoleTag);
            if(*Owned==uint32(ECVF_SetByConsole))Variable->Set(**Saved,ECVF_SetByConsole);
            // FAutoConsoleVariableRef (the installed fog reprojection control)
            // has no priority history and Unset is a no-op. Restore its actual
            // saved value and only the priority bits through the public API.
            if(CloudPriority(Variable)==*Owned&&!CloudConsoleValue(Variable,*Saved)) {
                Variable->SetWithCurrentPriority(**Saved);
                Variable->SetFlags(EConsoleVariableFlags((uint32(Variable->GetFlags())&~uint32(ECVF_SetByMask))|*Prior));
            } else if(CloudConsoleValue(Variable,*Saved)&&CloudPriority(Variable)==*Owned&&*Owned!=*Prior) {
                Variable->SetFlags(EConsoleVariableFlags((uint32(Variable->GetFlags())&~uint32(ECVF_SetByMask))|*Prior));
            }
            const bool Matches=CloudConsoleValue(Variable,*Saved)&&CloudPriority(Variable)==*Prior;Restored&=Matches;
            Readback->SetBoolField(TEXT("restored_to_baseline"),Matches);Readback->SetStringField(TEXT("actual_value"),Variable->GetString());Readback->SetNumberField(TEXT("actual_priority"),CloudPriority(Variable));Readbacks.Add(MakeShared<FJsonValueObject>(Readback));
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ATMOSPHERE_RESTORED name=%s value=%s priority=%u expected_value=%s expected_priority=%u valid=%d"),*Pair.Key,*Variable->GetString(),CloudPriority(Variable),**Saved,*Prior,Matches);
        }
        if(RunManifest&&!AtmosphereConsoleOverrides.IsEmpty()) {auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetBoolField(TEXT("passed"),Restored);Proof->SetArrayField(TEXT("cvars"),Readbacks);RunManifest->SetObjectField(TEXT("atmosphere_restore"),Proof);}
        AtmosphereConsoleOverrides.Empty();AtmosphereConsoleSavedValues.Empty();AtmosphereConsoleSavedPriorities.Empty();AtmosphereConsoleOwnedPriorities.Empty();bAtmosphereDatasetConfigured=false;
        ApplyCloudQuality(CloudComponent,CloudQuality,false);return Restored;
    }
    if(bAtmosphereDatasetConfigured) {
        for(const auto& Pair:AtmosphereConsoleOverrides)if(!CloudConsoleValue(Console.FindConsoleVariable(*Pair.Key),Pair.Value))return false;
        return true;
    }
    if(CloudPreset>0) {
        AtmosphereConsoleOverrides.Add(TEXT("r.VolumetricRenderTarget"),TEXT("0"));
        AtmosphereConsoleOverrides.Add(TEXT("r.VolumetricCloud.ShadowMap.TemporalFiltering.NewFrameWeight"),TEXT("1"));
        AtmosphereConsoleOverrides.Add(TEXT("r.SkyLight.RealTimeReflectionCapture.TimeSlice"),TEXT("0"));
    }
    if(bFogEnabled)AtmosphereConsoleOverrides.Add(TEXT("r.VolumetricFog.TemporalReprojection"),TEXT("0"));
    if(CloudSamplingMaximum()>0)for(const auto& Pair:CloudSamplingOverrides())AtmosphereConsoleOverrides.Add(Pair.Key,Pair.Value);
    for(const auto& Pair:AtmosphereConsoleOverrides) {
        IConsoleVariable* Variable=Console.FindConsoleVariable(*Pair.Key);
        if(!Variable||Variable->TestFlags(ECVF_ReadOnly)){ConfigureAtmosphereDataset(false);SetStatus(TEXT("Atmosphere renderer controls are unavailable for deterministic RGB export."));return false;}
        const uint32 Prior=CloudPriority(Variable),Owned=Prior==uint32(ECVF_SetByConsole)?uint32(ECVF_SetByConsole):uint32(ECVF_SetByTemp);
        AtmosphereConsoleSavedValues.Add(Pair.Key,Variable->GetString());AtmosphereConsoleSavedPriorities.Add(Pair.Key,Prior);AtmosphereConsoleOwnedPriorities.Add(Pair.Key,Owned);
        Variable->Set(*Pair.Value,EConsoleVariableFlags(Owned),AtmosphereConsoleTag);
        if(!CloudConsoleValue(Variable,Pair.Value)){ConfigureAtmosphereDataset(false);SetStatus(TEXT("Cannot apply the requested atmosphere export history policy."));return false;}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ATMOSPHERE_DATASET_CVAR name=%s value=%s prior=%u owned=%u"),*Pair.Key,*Variable->GetString(),Prior,Owned);
    }
    bAtmosphereDatasetConfigured=true;ApplyCloudQuality(CloudComponent,CloudQuality,true);return true;
}

bool ATruthSimulation::ApplyClouds(double OriginAltM,double PlanetRadiusKm) {
    truthcloud::Settings Config{CloudPreset,CloudQuality,CloudSeed,CloudModel,CloudCoverage,CloudBaseM,CloudThicknessM,CloudExtinctionPerM,CloudWindMps,CloudWindFromDeg,CloudCirrusCoverage,CloudCirrusBaseM,CloudCirrusThicknessM};
    GTruthCloudModel=CloudModel>=2&&CloudModel<=4?CloudModel:1;
    // -TTCloudGpuTiming (or env TT_CLOUD_GPU_TIMING=1): whole-frame GPU ms per engine frame (one MRQ temporal sample);
    // per-preset cloud cost = difference to a clear-sky run of the same view.
    static FDelegateHandle CloudGpuTiming;
    if((FParse::Param(FCommandLine::Get(),TEXT("TTCloudGpuTiming"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_CLOUD_GPU_TIMING"))==TEXT("1"))&&!CloudGpuTiming.IsValid())
        CloudGpuTiming=FCoreDelegates::OnEndFrame.AddLambda([]() {
            static TArray<float> Ms;const uint32 Cycles=RHIGetGPUFrameCycles(0);if(!Cycles)return;Ms.Add(float(FPlatformTime::ToMilliseconds(Cycles)));
            if(Ms.Num()%8==0){TArray<float> S=Ms;S.Sort();UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CLOUD_GPU_MS n=%d p50=%.3f p90=%.3f min=%.3f"),S.Num(),S[S.Num()/2],S[FMath::Min(S.Num()-1,S.Num()*9/10)],S[0]);}
        });
    auto Fail=[this](const TCHAR* Reason){bCloudsInvalid=true;if(CloudComponent)CloudComponent->SetVisibility(false);SetStatus(Reason);UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_CLOUDS_INVALID %s"),Reason);return false;};
    if(CloudModel>=2&&(CloudSamplingMaximum()!=0||CloudLatticeOrientation()!=-1||CloudWeatherDepthMode()!=-1||CloudVolumeWeatherMode()!=-1))return Fail(TEXT("Cloud field/sampling diagnostics are defined for the V1 density model only (use -TTCloudModel=1)."));
    if(CloudVolumeWeatherMode()<-1||(CloudVolumeWeatherMode()>=0&&(CloudWeatherDepthMode()>=0||CloudLatticeOrientation()>=0||CloudSamplingMaximum()!=768||CloudPreset!=1)))return Fail(TEXT("Volume-weather diagnostic requires mode0 or1, cumulus, primary maximum768 and no other field diagnostic."));
    if(CloudWeatherDepthMode()<-1||(CloudWeatherDepthMode()>=0&&(CloudLatticeOrientation()>=0||CloudSamplingMaximum()!=768||CloudPreset!=1)))return Fail(TEXT("Weather-depth diagnostic requires mode0 or1, cumulus, primary maximum768 and no lattice diagnostic."));
    if(CloudLatticeOrientation()<-1||(CloudLatticeOrientation()>=0&&(CloudSamplingMaximum()!=768||CloudPreset!=1)))return Fail(TEXT("Cloud lattice diagnostic requires explicit orientation0 or1, cumulus and primary maximum768."));
    if(CloudSamplingMaximum()<0||(CloudSamplingMaximum()>0&&(!bDatasetTest||!bExportRgb||!FParse::Param(FCommandLine::Get(),TEXT("unattended"))||CloudPreset==0)))return Fail(TEXT("Cloud sampling diagnostic requires unattended RGB dataset capture, active clouds, and primary maximum192 or768."));
    if(!truthcloud::valid(Config)||!truthcloud::finite_range(OriginAltM,-1500,12000)||!truthcloud::finite_range(PlanetRadiusKm,6000,7000)||
       !truthcloud::finite_range(Latitude,-90,90)||!truthcloud::finite_range(Longitude,-180,180))return Fail(TEXT("Invalid cloud scenario parameters or altitude reference."));
    CloudOriginAltitudeM=OriginAltM;CloudPlanetRadiusKm=PlanetRadiusKm;CloudWindFromDeg=CloudWindFromDeg==360?0:CloudWindFromDeg;bCloudsInvalid=false;
    bStormDirty=true; // Scene datum and cloud-base changes also change the rain ceiling/lightning frame.
    ConfigureCloudSkyAO(GetWorld(),CloudSkyAOExpected(CloudPreset));
    for(TObjectIterator<UVolumetricCloudComponent> It;It;++It)if(It->GetWorld()==GetWorld()&&It->IsRegistered()&&It->IsVisible()&&*It!=CloudComponent)
        return Fail(TEXT("Another active cloud component would replace this cloud layer. Disable the extra component first."));
    if(CloudPreset==0){if(CloudComponent)CloudComponent->SetVisibility(false);return true;}
    int32 Atmospheres=0;
    for(TObjectIterator<USkyAtmosphereComponent> It;It;++It)if(It->GetWorld()==GetWorld()&&It->IsRegistered()) {
        if(It->TransformMode!=ESkyAtmosphereTransformMode::PlanetTopAtComponentTransform||FMath::Abs(It->GetComponentLocation().Z+OriginAltM*100)>.1||FMath::Abs(double(It->BottomRadius)-PlanetRadiusKm)>.001)
            return Fail(TEXT("Clouds require the same sea-level origin and planet radius as Sky Atmosphere."));
        ++Atmospheres;
    }
    if(Atmospheres!=1)return Fail(TEXT("Clouds require one correctly aligned Sky Atmosphere component."));
    if(CloudMaterial&&(!CloudMaterial->GetMaterial()||CloudMaterial->GetMaterial()->GetPathName()!=CloudMaterialPath()))CloudMaterial=nullptr; // density model changed
    if(!CloudMaterial) {
        auto* Material=LoadObject<UMaterialInterface>(nullptr,CloudMaterialPath());
        if(!Material||!Material->GetMaterial()||Material->GetMaterial()->MaterialDomain!=MD_Volume)return Fail(TEXT("Original cloud volume material is missing or invalid."));
        CloudMaterial=UMaterialInstanceDynamic::Create(Material,this);
    }
    TSharedPtr<FJsonObject> Spec;TArray<uint8> Bytes;TArray<TSharedPtr<FJsonValue>> Textures;
    if(!CloudAssets(CloudMaterial,true,Spec,Bytes,Textures))return Fail(TEXT("Original cloud material, noise textures or source bindings failed verification."));
    const auto Bounds=truthcloud::layer_bounds(Config);const double Bottom=Bounds[0],Top=Bounds[1];
    if(!CloudComponent) {
        CloudComponent=NewObject<UVolumetricCloudComponent>(this);CloudComponent->SetMobility(EComponentMobility::Movable);
        CloudComponent->SetupAttachment(RootComponent);CloudComponent->SetMaterial(CloudMaterial);AddInstanceComponent(CloudComponent);CloudComponent->RegisterComponent();
    }
    CloudComponent->SetWorldLocation(FVector(0,0,-OriginAltM*100));CloudComponent->SetPlanetRadius(float(PlanetRadiusKm));
    CloudComponent->SetLayerBottomAltitude(float(Bottom/1000));CloudComponent->SetLayerHeight(float((Top-Bottom)/1000));CloudComponent->SetMaterial(CloudMaterial);
    CloudComponent->SetVisibleInRealTimeSkyCaptures(true);CloudComponent->SetVisibility(true);ApplyCloudQuality(CloudComponent,CloudQuality,bAtmosphereDatasetConfigured);
    for(TActorIterator<ADirectionalLight> It(GetWorld());It;++It) {
        auto* Light=Cast<UDirectionalLightComponent>(It->GetLightComponent());if(!Light||!Light->bAtmosphereSunLight||(Light->AtmosphereSunLightIndex!=0&&Light->AtmosphereSunLightIndex!=1))continue;
        Light->bCastCloudShadows=true;Light->bCastShadowsOnClouds=true;Light->CloudShadowStrength=1;Light->CloudShadowOnSurfaceStrength=1;Light->CloudShadowOnAtmosphereStrength=1;
        Light->CloudShadowExtent=50;Light->CloudShadowMapResolutionScale=CloudQuality==0?.5f:CloudQuality==1?1.f:2.f;Light->CloudShadowRaySampleCountScale=CloudQuality==0?.5f:1.f;
        // V2: 40 km cloud-shadow map at 2x resolution (ground shadow edges ~20 m, not ~100 m blocks).
        if(CloudModel>=2){Light->CloudShadowExtent=40;Light->CloudShadowMapResolutionScale=CloudQuality==0?1.f:2.f;Light->CloudShadowRaySampleCountScale=CloudQuality==0?1.f:2.f;}
        Light->MarkRenderStateDirty();
    }
    UpdateClouds(0);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CLOUDS_READY preset=%d base_asl_m=%.9f thickness_m=%.9f origin_asl_m=%.9f shell_base_m=%.9f shell_top_m=%.9f quality=%d"),CloudPreset,CloudBaseM,CloudThicknessM,OriginAltM,Bottom,Top,CloudQuality);return !bCloudsInvalid;
}

void ATruthSimulation::UpdateClouds(double TimeS) {
    if(!FMath::IsFinite(TimeS)||FMath::Abs(TimeS)>1e9){bCloudsInvalid=true;return;}CloudLastTimeS=TimeS;
    ON_SCOPE_EXIT {UpdateStormEffects(TimeS);};
    if(CloudPreset==0||bCloudsInvalid)return;if(!CloudComponent||!CloudMaterial){bCloudsInvalid=true;return;}
    const TArray<TPair<const TCHAR*,double>> Scalars={{TEXT("CloudCoverage"),CloudCoverage},{TEXT("CloudType"),double(CloudPreset)},{TEXT("CloudExtinctionPerM"),CloudExtinctionPerM},{TEXT("CloudBaseM"),CloudBaseM},{TEXT("CloudThicknessM"),CloudThicknessM},{TEXT("CloudCirrusCoverage"),CloudCirrusCoverage},{TEXT("CloudCirrusBaseM"),CloudCirrusBaseM},{TEXT("CloudCirrusThicknessM"),CloudCirrusThicknessM}};
    for(const auto& Pair:Scalars)CloudMaterial->SetScalarParameterValue(Pair.Key,float(Pair.Value));
    if(CloudSamplingMaximum()>0)CloudMaterial->SetScalarParameterValue(TEXT("CloudSamplingFilterStepM"),78.125f);
    if(CloudVolumeWeatherMode()>=0){CloudMaterial->SetScalarParameterValue(TEXT("CloudVolumeWeatherMode"),float(CloudVolumeWeatherMode()));CloudMaterial->SetScalarParameterValue(TEXT("CloudVolumeWeatherPeriodM"),32768.f);}
    if(CloudWeatherDepthMode()>=0){CloudMaterial->SetScalarParameterValue(TEXT("CloudWeatherDepthMode"),float(CloudWeatherDepthMode()));
        CloudMaterial->SetScalarParameterValue(TEXT("CloudWeatherDepthEast"),CloudWeatherDepthMode()==1?1.5f:0.f);CloudMaterial->SetScalarParameterValue(TEXT("CloudWeatherDepthNorth"),CloudWeatherDepthMode()==1?.75f:0.f);}
    if(CloudLatticeOrientation()>=0)CloudMaterial->SetScalarParameterValue(TEXT("CloudNoiseOrientation"),float(CloudLatticeOrientation()));
    if(CloudModel>=2)CloudMaterial->SetScalarParameterValue(TEXT("CloudFiberDirection"),float(truthcloud::fiber_direction(CloudWindFromDeg)));
    truthcloud::Settings Config;Config.seed=CloudSeed;Config.wind_mps=CloudWindMps;Config.wind_from_deg=CloudWindFromDeg;
    const auto Phase=CloudLatticePhases(Config,TimeS,Latitude,Longitude,CloudOriginAltitudeM);
    const TCHAR* Names[]={TEXT("CloudWeatherPhase"),TEXT("CloudShapePhase"),TEXT("CloudErosionPhase")};
    for(int32 I=0;I<3;++I)CloudMaterial->SetVectorParameterValue(Names[I],CloudPhaseColor(Phase[I]));
}

TSharedPtr<FJsonObject> ATruthSimulation::CloudSettingsManifest() const {
    auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetBoolField(TEXT("enabled"),CloudPreset>0);Proof->SetNumberField(TEXT("preset"),CloudPreset);Proof->SetNumberField(TEXT("density_model"),CloudModel);Proof->SetNumberField(TEXT("quality"),CloudQuality);Proof->SetNumberField(TEXT("seed"),CloudSeed);
    for(const auto& Pair:TArray<TPair<const TCHAR*,double>>{{TEXT("coverage"),CloudCoverage},{TEXT("base_altitude_asl_m"),CloudBaseM},{TEXT("thickness_m"),CloudThicknessM},{TEXT("extinction_per_m"),CloudExtinctionPerM},{TEXT("wind_mps"),CloudWindMps},{TEXT("wind_from_deg_true"),CloudWindFromDeg},{TEXT("origin_altitude_asl_m"),CloudOriginAltitudeM},{TEXT("planet_radius_km"),CloudPlanetRadiusKm},{TEXT("cirrus_coverage"),CloudCirrusCoverage},{TEXT("cirrus_base_asl_m"),CloudCirrusBaseM},{TEXT("cirrus_thickness_m"),CloudCirrusThicknessM}})Proof->SetNumberField(Pair.Key,Pair.Value);
    Proof->SetArrayField(TEXT("noise_periods_m"),CloudVector(truthcloud::PeriodsM[0],truthcloud::PeriodsM[1],truthcloud::PeriodsM[2]));
    Proof->SetStringField(TEXT("wind_source"),TEXT("Cloud-level scenario wind; meteorological bearing from true north. Independent of 10m ocean wind."));
    Proof->SetStringField(TEXT("geographic_noise_anchor"),TEXT("32768/4096/512m periodic ENU fields anchored by spherical geographic coordinate offsets and explicit seed; local tangent scenarios, not a common ECEF circulation field or measured global weather."));
    Proof->SetStringField(TEXT("scope"),TEXT("Native volume ray tracing with original reusable shape/erosion noise, low/mid deck plus optional higher cirrus. Prescribed density/extinction and wind translation; no cloud microphysics, precipitation, growth/decay or calibrated radiometry. Datum follows the scene orthometric origin; geoid/ellipsoid reconciliation remains approximate."));
    return Proof;
}

bool ATruthSimulation::SaveCloudProvenance() {
    CloudSampleFile.Reset();auto Proof=CloudSettingsManifest();Proof->SetBoolField(TEXT("photorealism_accepted"),false);
    if(bCloudsInvalid)return false;
    if(CloudPreset==0){RunManifest->SetObjectField(TEXT("clouds"),Proof);return true;}
    TSharedPtr<FJsonObject> SkyAO;if(!CloudSkyAOReadback(GetWorld(),CloudSkyAOExpected(CloudPreset),SkyAO))return false;
    Proof->SetObjectField(TEXT("sky_ambient_occlusion"),SkyAO);
    if(!CloudComponent||!CloudComponent->IsRegistered()||!CloudComponent->IsVisible()||!CloudMaterial||CloudComponent->GetMaterial()!=CloudMaterial)return false;
    TSharedPtr<FJsonObject> Spec;TArray<uint8> Bytes;TArray<TSharedPtr<FJsonValue>> Textures;
    if(!CloudAssets(CloudMaterial,false,Spec,Bytes,Textures)||!FFileHelper::SaveArrayToFile(Bytes,*(RunDirectory/TEXT("cloud_material_spec.json"))))return false;
    Proof->SetStringField(TEXT("model"),CloudModel==4?TEXT("truthtracks_native_procedural_cloud_v4"):CloudModel==3?TEXT("truthtracks_native_procedural_cloud_v3"):CloudModel==2?TEXT("truthtracks_native_procedural_cloud_v2"):TEXT("truthtracks_native_procedural_cloud_v1"));
    if(CloudModel>=2){float Fiber=-1;if(!CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudFiberDirection")),Fiber)||Fiber!=float(truthcloud::fiber_direction(CloudWindFromDeg)))return false;Proof->SetNumberField(TEXT("cirrus_fiber_direction"),Fiber);}Proof->SetStringField(TEXT("material"),CloudMaterial->GetMaterial()->GetPathName());
    if(CloudSamplingMaximum()>0){TSharedPtr<FJsonObject> Diagnostic;if(!CloudSamplingReadback(CloudComponent,CloudMaterial,Diagnostic))return false;Proof->SetObjectField(TEXT("sampling_diagnostic"),Diagnostic);}
    if(CloudLatticeOrientation()>=0){TSharedPtr<FJsonObject> Diagnostic;if(!CloudLatticeReadback(CloudMaterial,Diagnostic))return false;Proof->SetObjectField(TEXT("lattice_diagnostic"),Diagnostic);}
    if(CloudWeatherDepthMode()>=0){TSharedPtr<FJsonObject> Diagnostic;if(!CloudWeatherDepthReadback(CloudComponent,CloudMaterial,CloudBaseM,CloudOriginAltitudeM,Diagnostic))return false;Proof->SetObjectField(TEXT("weather_depth_diagnostic"),Diagnostic);}
    if(CloudVolumeWeatherMode()>=0){TSharedPtr<FJsonObject> Diagnostic;if(!CloudVolumeWeatherReadback(CloudComponent,CloudMaterial,CloudBaseM,CloudOriginAltitudeM,Diagnostic))return false;Proof->SetObjectField(TEXT("volume_weather_diagnostic"),Diagnostic);}
    Proof->SetStringField(TEXT("spec_file"),TEXT("cloud_material_spec.json"));Proof->SetStringField(TEXT("spec_sha256"),CloudHash(Bytes));Proof->SetObjectField(TEXT("spec"),Spec);Proof->SetArrayField(TEXT("textures"),Textures);
    Proof->SetNumberField(TEXT("layer_bottom_asl_km"),CloudComponent->LayerBottomAltitude);Proof->SetNumberField(TEXT("layer_height_km"),CloudComponent->LayerHeight);
    Proof->SetNumberField(TEXT("effective_view_sample_scale"),CloudComponent->ViewSampleCountScale);Proof->SetNumberField(TEXT("effective_reflection_sample_scale"),CloudComponent->ReflectionViewSampleCountScaleValue);
    Proof->SetNumberField(TEXT("effective_shadow_sample_scale"),CloudComponent->ShadowViewSampleCountScale);Proof->SetNumberField(TEXT("effective_shadow_reflection_sample_scale"),CloudComponent->ShadowReflectionViewSampleCountScaleValue);
    Proof->SetNumberField(TEXT("tracing_max_km"),CloudComponent->TracingMaxDistance);Proof->SetNumberField(TEXT("shadow_tracing_km"),CloudComponent->ShadowTracingDistance);
    Proof->SetBoolField(TEXT("per_sample_atmospheric_transmittance"),CloudComponent->bUsePerSampleAtmosphericLightTransmittance);
    auto Renderer=MakeShared<FJsonObject>();
    for(const TCHAR* Name:{TEXT("r.VolumetricRenderTarget"),TEXT("r.VolumetricCloud.ShadowMap.TemporalFiltering.NewFrameWeight"),TEXT("r.SkyLight.RealTimeReflectionCapture.TimeSlice"),TEXT("r.VolumetricFog.TemporalReprojection")}) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(Name);if(!Variable)return false;
        Renderer->SetNumberField(Name,Variable->GetFloat());
    }
    if(bExportRgb) {
        if(!bAtmosphereDatasetConfigured)return false;
        for(const auto& Pair:AtmosphereConsoleOverrides)if(!CloudConsoleValue(IConsoleManager::Get().FindConsoleVariable(*Pair.Key),Pair.Value))return false;
        CloudSampleFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("cloud_samples.csv"))));if(!CloudSampleFile)return false;
        FString Header=TEXT("frame,temporal_sample,time_s,weather_x,weather_y,weather_z,shape_x,shape_y,shape_z,erosion_x,erosion_y,erosion_z,render_target,shadow_new_frame_weight,fog_reprojection,skylight_timeslice,sun_cloud_shadow,moon_cloud_shadow,sky_cloud_ao_enabled,sky_cloud_ao_lights\n");
        if(CloudSamplingMaximum()>0){Header.RemoveFromEnd(TEXT("\n"));Header+=TEXT(",sampling_max,sampling_component_scale,sampling_filter_step_m,sampling_distance_to_max_km,sampling_min_count,sampling_clamp_count,sampling_empty_step\n");}
        if(CloudLatticeOrientation()>=0){Header.RemoveFromEnd(TEXT("\n"));Header+=TEXT(",lattice_orientation\n");}
        if(CloudWeatherDepthMode()>=0){Header.RemoveFromEnd(TEXT("\n"));Header+=TEXT(",weather_depth_mode,weather_main_base_asl_m,weather_origin_asl_m,weather_shear_east,weather_shear_north\n");}
        if(CloudVolumeWeatherMode()>=0){Header.RemoveFromEnd(TEXT("\n"));Header+=TEXT(",volume_weather_mode,volume_weather_period_m,volume_weather_base_asl_m,volume_weather_origin_asl_m\n");}
        FTCHARToUTF8 Utf8(*Header);CloudSampleFile->Serialize((void*)Utf8.Get(),Utf8.Length());Proof->SetStringField(TEXT("sample_file"),TEXT("cloud_samples.csv"));
    }
    Proof->SetObjectField(TEXT("renderer_cvars"),Renderer);Proof->SetBoolField(TEXT("dataset_history_policy_configured"),bExportRgb&&bAtmosphereDatasetConfigured);
    Proof->SetStringField(TEXT("temporal_scope"),TEXT("Explicit wrapped double-precision scenario clock; RGB uses direct full-resolution cloud tracing, cloud-shadow history weight one, fog reprojection off and unsliced realtime skylight capture. Actual material phase/texture/control bindings are checked at each submitted shutter sample. This alone is not proof of identical GPU images, radiometric calibration or history-free Lumen/reflections; reset/out-of-order visual audits remain required."));
    auto Sources=MakeShared<FJsonObject>();
    for(const TCHAR* Relative:{TEXT("Source/TruthTracks/TruthCloudSettings.h"),TEXT("Source/TruthTracks/TruthClouds.cpp"),TEXT("Source/TruthTracks/TruthAtmosphereGameOverrides.h"),TEXT("Source/TruthTracks/TruthAtmosphereGameOverrides.cpp")}) {
        TArray<uint8> Source;if(!FFileHelper::LoadFileToArray(Source,*(FPaths::ProjectDir()/Relative)))return false;Sources->SetStringField(Relative,CloudHash(Source));
    }
    Proof->SetObjectField(TEXT("native_source_sha256"),Sources);RunManifest->SetObjectField(TEXT("clouds"),Proof);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CLOUDS_PROVENANCE preset=%d origin_asl_m=%.9f layer_base_km=%.9f layer_height_km=%.9f textures=%d direct_dataset=%d"),CloudPreset,CloudOriginAltitudeM,CloudComponent->LayerBottomAltitude,CloudComponent->LayerHeight,Textures.Num(),bExportRgb&&bAtmosphereDatasetConfigured?1:0);
    return !CloudSampleFile||!CloudSampleFile->IsError();
}

void ATruthSimulation::RecordCloudSample(int32 ImageFrame,int32 Sample,double TimeS) {
    if(!CloudSampleFile)return;
    auto Fail=[this,ImageFrame,Sample,TimeS](const FString& Reason){bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_CLOUD_SAMPLE_INVALID frame=%d sample=%d time=%.17g reason=%s"),ImageFrame,Sample,TimeS,*Reason);};
    if(bCloudsInvalid||CloudPreset==0||!CloudComponent||!CloudMaterial||CloudComponent->GetMaterial()!=CloudMaterial||!CloudComponent->IsVisible()||CloudLastTimeS!=TimeS||!bAtmosphereDatasetConfigured){
        Fail(FString::Printf(TEXT("state invalid=%d preset=%d component=%d material=%d bound=%d visible=%d configured=%d clock_actual=%.17g clock_expected=%.17g"),
            bCloudsInvalid,CloudPreset,CloudComponent!=nullptr,CloudMaterial!=nullptr,CloudComponent&&CloudComponent->GetMaterial()==CloudMaterial,CloudComponent&&CloudComponent->IsVisible(),bAtmosphereDatasetConfigured,CloudLastTimeS,TimeS));return;
    }
    for(const auto& Pair:TArray<TPair<const TCHAR*,double>>{{TEXT("CloudCoverage"),CloudCoverage},{TEXT("CloudType"),double(CloudPreset)},{TEXT("CloudExtinctionPerM"),CloudExtinctionPerM},{TEXT("CloudBaseM"),CloudBaseM},{TEXT("CloudThicknessM"),CloudThicknessM},{TEXT("CloudCirrusCoverage"),CloudCirrusCoverage},{TEXT("CloudCirrusBaseM"),CloudCirrusBaseM},{TEXT("CloudCirrusThicknessM"),CloudCirrusThicknessM}}) {
        float Value=0;const bool Found=CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(Pair.Key),Value);
        if(!Found||!FMath::IsFinite(Value)||Value!=float(Pair.Value)){Fail(FString::Printf(TEXT("scalar parameter=%s found=%d actual=%.17g expected=%.17g"),Pair.Key,Found,double(Value),double(float(Pair.Value))));return;}
    }
    truthcloud::Settings Config;Config.seed=CloudSeed;Config.wind_mps=CloudWindMps;Config.wind_from_deg=CloudWindFromDeg;
    const auto Phases=CloudLatticePhases(Config,TimeS,Latitude,Longitude,CloudOriginAltitudeM);
    FLinearColor Actual[3]={FLinearColor::Transparent,FLinearColor::Transparent,FLinearColor::Transparent};const TCHAR* Names[]={TEXT("CloudWeatherPhase"),TEXT("CloudShapePhase"),TEXT("CloudErosionPhase")};
    for(int32 I=0;I<3;++I) {
        const bool Found=CloudMaterial->GetVectorParameterValue(FMaterialParameterInfo(Names[I]),Actual[I]);const FLinearColor Expected=CloudPhaseColor(Phases[I]);
        if(!Found||Actual[I]!=Expected){Fail(FString::Printf(TEXT("phase parameter=%s found=%d actual=(%.17g,%.17g,%.17g,%.17g) expected=(%.17g,%.17g,%.17g,%.17g)"),Names[I],Found,
            double(Actual[I].R),double(Actual[I].G),double(Actual[I].B),double(Actual[I].A),double(Expected.R),double(Expected.G),double(Expected.B),double(Expected.A)));return;}
    }
    const TSharedPtr<FJsonObject>* Proof=nullptr;const TArray<TSharedPtr<FJsonValue>>* Textures=nullptr;
    if(!RunManifest->TryGetObjectField(TEXT("clouds"),Proof)||!(*Proof)->TryGetArrayField(TEXT("textures"),Textures)||Textures->Num()!=2){Fail(TEXT("preserved_texture_proof_missing"));return;}
    for(const auto& Value:*Textures) {
        const auto Texture=Value->AsObject();UTexture* Bound=nullptr;FString Parameter,Path;
        if(!Texture||!Texture->TryGetStringField(TEXT("parameter"),Parameter)||!Texture->TryGetStringField(TEXT("path"),Path)||!CloudMaterial->GetTextureParameterValue(FMaterialParameterInfo(FName(*Parameter)),Bound)||!Bound||Bound->GetPathName()!=Path){
            Fail(FString::Printf(TEXT("texture parameter=%s actual=%s expected=%s"),*Parameter,Bound?*Bound->GetPathName():TEXT("<missing>"),*Path));return;
        }
    }
    for(const auto& Pair:AtmosphereConsoleOverrides) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(*Pair.Key);
        if(!CloudConsoleValue(Variable,Pair.Value)){Fail(FString::Printf(TEXT("renderer_cvar name=%s actual=%s expected=%s"),*Pair.Key,Variable?*Variable->GetString():TEXT("<missing>"),*Pair.Value));return;}
    }
    if(CloudSamplingMaximum()>0){TSharedPtr<FJsonObject> Diagnostic;if(!CloudSamplingReadback(CloudComponent,CloudMaterial,Diagnostic)){Fail(TEXT("sampling_diagnostic_component_material_or_renderer_changed"));return;}
        const auto Saved=RunManifest->GetObjectField(TEXT("clouds"))->GetObjectField(TEXT("sampling_diagnostic"))->GetObjectField(TEXT("renderer_cvars"));
        for(const auto& Pair:Diagnostic->GetObjectField(TEXT("renderer_cvars"))->Values)if(Pair.Value->AsNumber()!=Saved->GetNumberField(FString(*Pair.Key))){Fail(TEXT("sampling_diagnostic_renderer_changed"));return;}}
    if(CloudLatticeOrientation()>=0){TSharedPtr<FJsonObject> Diagnostic;if(!CloudLatticeReadback(CloudMaterial,Diagnostic)||
        Diagnostic->GetNumberField(TEXT("orientation"))!=RunManifest->GetObjectField(TEXT("clouds"))->GetObjectField(TEXT("lattice_diagnostic"))->GetNumberField(TEXT("orientation"))){Fail(TEXT("lattice_orientation_changed"));return;}}
    if(CloudWeatherDepthMode()>=0){TSharedPtr<FJsonObject> Diagnostic;if(!CloudWeatherDepthReadback(CloudComponent,CloudMaterial,CloudBaseM,CloudOriginAltitudeM,Diagnostic)||
        Diagnostic->GetNumberField(TEXT("mode"))!=RunManifest->GetObjectField(TEXT("clouds"))->GetObjectField(TEXT("weather_depth_diagnostic"))->GetNumberField(TEXT("mode"))){Fail(TEXT("weather_depth_mode_changed"));return;}}
    if(CloudVolumeWeatherMode()>=0){TSharedPtr<FJsonObject> Diagnostic;if(!CloudVolumeWeatherReadback(CloudComponent,CloudMaterial,CloudBaseM,CloudOriginAltitudeM,Diagnostic)||
        Diagnostic->GetNumberField(TEXT("mode"))!=RunManifest->GetObjectField(TEXT("clouds"))->GetObjectField(TEXT("volume_weather_diagnostic"))->GetNumberField(TEXT("mode"))){Fail(TEXT("volume_weather_mode_period_or_datum_changed"));return;}}
    int32 Shadow[2]={0,0};
    for(TActorIterator<ADirectionalLight> It(GetWorld());It;++It) {
        const auto* Light=Cast<UDirectionalLightComponent>(It->GetLightComponent());if(Light&&Light->bAtmosphereSunLight&&Light->AtmosphereSunLightIndex>=0&&Light->AtmosphereSunLightIndex<2)
            Shadow[Light->AtmosphereSunLightIndex]=(Light->bCastCloudShadows&&Light->bCastShadowsOnClouds)?1:0;
    }
    if(!Shadow[0]||!Shadow[1]){Fail(FString::Printf(TEXT("cloud_shadow sun_actual=%d moon_actual=%d expected=(1,1)"),Shadow[0],Shadow[1]));return;}
    TSharedPtr<FJsonObject> SkyAO;const TSharedPtr<FJsonObject>* CloudProof=nullptr;const TSharedPtr<FJsonObject>* SavedAO=nullptr;
    if(!CloudSkyAOReadback(GetWorld(),CloudSkyAOExpected(CloudPreset),SkyAO)||!RunManifest->TryGetObjectField(TEXT("clouds"),CloudProof)||!(*CloudProof)->TryGetObjectField(TEXT("sky_ambient_occlusion"),SavedAO)) {Fail(TEXT("sky_cloud_ao_readback"));return;}
    const auto& CurrentLights=SkyAO->GetArrayField(TEXT("skylights"));const auto& SavedLights=(*SavedAO)->GetArrayField(TEXT("skylights"));
    if(CurrentLights.Num()!=SavedLights.Num()){Fail(TEXT("sky_cloud_ao_light_count"));return;}
    for(int32 I=0;I<CurrentLights.Num();++I)if(CurrentLights[I]->AsObject()->GetStringField(TEXT("component"))!=SavedLights[I]->AsObject()->GetStringField(TEXT("component"))){Fail(TEXT("sky_cloud_ao_component_changed"));return;}
    auto Read=[](const TCHAR* Name){auto* Variable=IConsoleManager::Get().FindConsoleVariable(Name);return Variable?Variable->GetFloat():-999.f;};
    FString Line=FString::Printf(TEXT("%d,%d,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.0f,%.12f,%.0f,%.0f,%d,%d,%d,%d\n"),ImageFrame,Sample,TimeS,
        Actual[0].R,Actual[0].G,Actual[0].B,Actual[1].R,Actual[1].G,Actual[1].B,Actual[2].R,Actual[2].G,Actual[2].B,
        Read(TEXT("r.VolumetricRenderTarget")),Read(TEXT("r.VolumetricCloud.ShadowMap.TemporalFiltering.NewFrameWeight")),Read(TEXT("r.VolumetricFog.TemporalReprojection")),Read(TEXT("r.SkyLight.RealTimeReflectionCapture.TimeSlice")),Shadow[0],Shadow[1],CloudSkyAOExpected(CloudPreset)?1:0,CurrentLights.Num());
    if(CloudSamplingMaximum()>0) {
        float Filter=0;CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudSamplingFilterStepM")),Filter);Line.RemoveFromEnd(TEXT("\n"));
        Line+=FString::Printf(TEXT(",%.0f,%.12f,%.12f,%.12f,%.0f,%.0f,%.0f\n"),
            Read(TEXT("r.VolumetricCloud.ViewRaySampleMaxCount")),double(CloudComponent->ViewSampleCountScale),double(Filter),Read(TEXT("r.VolumetricCloud.DistanceToSampleMaxCount")),
            Read(TEXT("r.VolumetricCloud.SampleMinCount")),double(IConsoleManager::Get().FindConsoleVariable(TEXT("r.VolumetricCloud.SampleClampCount"))->GetInt()),Read(TEXT("r.VolumetricCloud.StepSizeOnZeroConservativeDensity")));
    }
    if(CloudLatticeOrientation()>=0){float Orientation=-1;CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudNoiseOrientation")),Orientation);Line.RemoveFromEnd(TEXT("\n"));Line+=FString::Printf(TEXT(",%.0f\n"),double(Orientation));}
    if(CloudWeatherDepthMode()>=0){float Mode=-1,Base=-1,East=-1,North=-1;CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudWeatherDepthMode")),Mode);
        CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudBaseM")),Base);CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudWeatherDepthEast")),East);CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudWeatherDepthNorth")),North);
        Line.RemoveFromEnd(TEXT("\n"));Line+=FString::Printf(TEXT(",%.0f,%.12f,%.12f,%.12f,%.12f\n"),double(Mode),double(Base),-CloudComponent->GetComponentLocation().Z/100.,double(East),double(North));}
    if(CloudVolumeWeatherMode()>=0){float Mode=-1,Period=-1,Base=-1;CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudVolumeWeatherMode")),Mode);
        CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudVolumeWeatherPeriodM")),Period);CloudMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CloudBaseM")),Base);
        Line.RemoveFromEnd(TEXT("\n"));Line+=FString::Printf(TEXT(",%.0f,%.12f,%.12f,%.12f\n"),double(Mode),double(Period),double(Base),-CloudComponent->GetComponentLocation().Z/100.);}
    FTCHARToUTF8 Utf8(*Line);CloudSampleFile->Serialize((void*)Utf8.Get(),Utf8.Length());bDatasetWriteError|=CloudSampleFile->IsError();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CLOUD_SAMPLE frame=%d sample=%d time=%.12f phases=3 textures=2 direct=1"),ImageFrame,Sample,TimeS);
}
