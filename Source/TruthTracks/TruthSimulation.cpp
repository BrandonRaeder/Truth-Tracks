#include "TruthSimulation.h"
#include "TruthBuildingMaterialV2.h"
#include "TruthGroundAppearance.h"
#include "TruthWallAppearance.h"
#include "TruthRoofSurface.h"
#include "TruthUrbanTreeSway.h"
#include "TruthUrbanCanopyGuard.h"
#include "TruthPedestrianPreparation.h"
#include "TruthGroundAlbedoPreparation.h"
#include "TruthSceneValidation.h"
#include "TruthTerrainData.h"
#include "TruthOpenStructures.h"
#include "TruthInfrastructure.h"
#include "TruthIndustrial.h"
#include "TruthPorts.h"
#include "TruthRemovedObjects.h"
#include "TruthFloatingParts.h"
TArray<UActorComponent*> TruthBuildStreetFurniture(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,TFunctionRef<double(double,double)> Ground,UMaterialInterface* PlainBase);  // TruthStreetFurniture.cpp
TArray<UActorComponent*> TruthBuildAerowaySurfaces(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,class UMaterialInstanceDynamic* Ground,TFunctionRef<double(double,double)> Height);  // TruthAerowaySurfaces.cpp
TArray<UActorComponent*> TruthBuildTrailsBarriers(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,class UMaterialInstanceDynamic* Ground,TFunctionRef<double(double,double)> Height);  // TruthTrailsBarriers.cpp
#include "CloudAppearancePresets.h"
#include "Components/StaticMeshComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "Engine/GameViewportClient.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/Pawn.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/EngineVersion.h"
#include "Misc/ScopeExit.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonReader.h"
#include "TruthRoofOverhangs.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/SWeakWidget.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Text/STextBlock.h"
#include "Engine/DirectionalLight.h"
#include "Engine/SkyLight.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Engine/ExponentialHeightFog.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Engine/PostProcessVolume.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "Camera/PlayerCameraManager.h"
#include "CineCameraActor.h"
#include "CineCameraComponent.h"
#include "AccumulationDOFComponent.h"
#include "UnrealClient.h"
#include "ProceduralMeshComponent.h"
#include "KismetProceduralMeshLibrary.h"
#include "Styling/CoreStyle.h"
#include "Widgets/Layout/SScrollBox.h"
#include "HAL/PlatformProcess.h"
#include "HAL/IConsoleManager.h"
#if WITH_EDITOR
#include "ShaderCompiler.h"
#endif

namespace {
// Original MIT. Explicit validated CLI focus survives automatic camera setup;
// without it, existing preset focus and interactive camera settings stay intact.
float CameraFocusDistanceCm(double AutomaticCm) {
    double RequestedM=0;
    const bool Explicit=FParse::Value(FCommandLine::Get(),TEXT("TTFocusM="),RequestedM)&&FMath::IsFinite(RequestedM)&&RequestedM>=.1&&RequestedM<=100000;
    return static_cast<float>(Explicit?RequestedM*100.:AutomaticCm);
}
bool ApplyEarlyRendererOptions() {
    struct FOption {const TCHAR* Flag;const TCHAR* CVar;int32 Maximum;};
    const FOption Options[]={
        {TEXT("TTWaterReflectionMode="),TEXT("r.Water.SingleLayer.Reflection"),3},
        {TEXT("TTWaterDFShadow="),TEXT("r.Water.SingleLayer.DistanceFieldShadow"),1},
        {TEXT("TTWaterVSMFiltering="),TEXT("r.Water.SingleLayer.VSMFiltering"),1},
        {TEXT("TTCloudShadowMap="),TEXT("r.VolumetricCloud.ShadowMap"),1}};
    for(const auto& Option:Options) {
        FString Text;
        if(!FParse::Value(FCommandLine::Get(),Option.Flag,Text)) {
            if(FCString::Strifind(FCommandLine::Get(),Option.Flag)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_EARLY_RENDERER_EMPTY flag=%s"),Option.Flag);return false;}
            continue;
        }
        int32 Value=-1;
        if(Text.Len()!=1||Text[0]<TEXT('0')||Text[0]>TEXT('0')+Option.Maximum) {
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_EARLY_RENDERER_INVALID flag=%s value=%s"),Option.Flag,*Text);return false;
        }
        Value=int32(Text[0]-TEXT('0'));
        IConsoleVariable* Variable=IConsoleManager::Get().FindConsoleVariable(Option.CVar);
        if(!Variable){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_EARLY_RENDERER_MISSING cvar=%s"),Option.CVar);return false;}
        Variable->Set(Value,ECVF_SetByCommandline);
        const int32 Actual=Variable->GetInt();
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EARLY_RENDERER cvar=%s requested=%d actual=%d priority=%u"),Option.CVar,Value,Actual,uint32(Variable->GetFlags()&ECVF_SetByMask));
        if(Actual!=Value)return false;
    }
    return true;
}
bool SaveManifestAtomically(const FString& Json,const FString& Directory) {
    const FString Destination=Directory/TEXT("manifest.json");
    const FString Temporary=Directory/(TEXT("manifest_")+FGuid::NewGuid().ToString(EGuidFormats::Digits)+TEXT(".tmp"));
    if(!FFileHelper::SaveStringToFile(Json,*Temporary,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_MANIFEST_STAGE_FAILED path=%s system_error=%u"),*Temporary,FPlatformMisc::GetLastError());return false;
    }
    // Publish only a complete file. The platform implementation retries sharing
    // violations; preserve the temporary file if publication still fails.
    if(!IFileManager::Get().Move(*Destination,*Temporary,true,false,false,false)) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_MANIFEST_PUBLISH_FAILED retained=%s system_error=%u"),*Temporary,FPlatformMisc::GetLastError());return false;
    }
    return true;
}
}

ATruthSimulation::ATruthSimulation() {
    PrimaryActorTick.bCanEverTick = true;
    RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
    RootComponent->SetMobility(EComponentMobility::Static);
}
void ATruthSimulation::BeginPlay() {
    Super::BeginPlay();
    if(!ApplyEarlyRendererOptions()){FPlatformMisc::RequestExitWithStatus(false,2);return;}
    BaseMaterial = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Materials/M_TruthSurface.M_TruthSurface"));
    FacadeMaterial = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Materials/M_TruthFacade.M_TruthFacade"));
    FString ScenePath = FPaths::ProjectDir() / TEXT("data/scenes/online_denver.json");
    FParse::Value(FCommandLine::Get(), TEXT("TTScene="), ScenePath);
    bAutoTest = FParse::Param(FCommandLine::Get(), TEXT("TTTest"));
    bDatasetTest=FParse::Param(FCommandLine::Get(),TEXT("TTDatasetTest"));bAutoTest|=bDatasetTest;
    if(!bAutoTest)FParse::Value(FCommandLine::Get(),TEXT("TTDemoDuration="),DurationS);  // interactive panel default (tools/launch_demo.ps1)
    if(bDatasetTest){FParse::Value(FCommandLine::Get(),TEXT("TTDatasetRepeat="),DatasetRepeatRemaining);if(DatasetRepeatRemaining<1||DatasetRepeatRemaining>3){FPlatformMisc::RequestExitWithStatus(false,2);return;}}
    bExportRgb=bDatasetTest||FParse::Param(FCommandLine::Get(),TEXT("TTExportRGB"));
    bShipWakes=!FParse::Param(FCommandLine::Get(),TEXT("TTNoShipWakes"))&&!FParse::Param(FCommandLine::Get(),TEXT("TTLegacyVesselWater"));
    bLinearShipSeakeeping=FParse::Param(FCommandLine::Get(),TEXT("TTLinearShipSeakeeping"));
    bCoastalMacroSlopesOff=FParse::Param(FCommandLine::Get(),TEXT("TTCoastalMacroSlopesOff"));
    bCoastalOpticalAudit=bCoastalMacroSlopesOff||FParse::Param(FCommandLine::Get(),TEXT("TTCoastalOpticalAudit"));
    bSpectralOcean=FParse::Param(FCommandLine::Get(),TEXT("TTSpectralOcean"));
    FParse::Value(FCommandLine::Get(),TEXT("TTOceanGrid="),OceanGrid);FParse::Value(FCommandLine::Get(),TEXT("TTOceanSeed="),OceanSeed);
    FParse::Value(FCommandLine::Get(),TEXT("TTOceanWindU10="),OceanWindU10);FParse::Value(FCommandLine::Get(),TEXT("TTOceanFetchM="),OceanFetchM);FParse::Value(FCommandLine::Get(),TEXT("TTOceanWindFrom="),OceanWindFromDeg);
    {double Foam,Threshold,Micro,Breakers;OceanWindLook(OceanWindU10,Foam,Threshold,Micro,Breakers);  // wind-scaled unless given
     OceanFoamStrength=Foam;OceanFoamThreshold=Threshold;OceanMicroDetail=Micro;OceanBreakerStrength=Breakers;}
    FParse::Value(FCommandLine::Get(),TEXT("TTOceanFoamStrength="),OceanFoamStrength);FParse::Value(FCommandLine::Get(),TEXT("TTOceanFoamThreshold="),OceanFoamThreshold);FParse::Value(FCommandLine::Get(),TEXT("TTOceanMicroDetail="),OceanMicroDetail);
    FParse::Value(FCommandLine::Get(),TEXT("TTOceanWaterDarkening="),OceanWaterDarkening);FParse::Value(FCommandLine::Get(),TEXT("TTOceanBreakers="),OceanBreakerStrength);
    if(OceanGrid<64||OceanGrid>512||(OceanGrid&(OceanGrid-1))||!FMath::IsFinite(OceanWindU10)||OceanWindU10<0||OceanWindU10>35||!FMath::IsFinite(OceanFetchM)||OceanFetchM<100||OceanFetchM>1e6||!FMath::IsFinite(OceanWindFromDeg)||OceanWindFromDeg<0||OceanWindFromDeg>=360) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_PARAMETERS_INVALID"));FPlatformMisc::RequestExitWithStatus(false,2);return;
    }
    if(!FMath::IsFinite(OceanFoamStrength)||OceanFoamStrength<0||OceanFoamStrength>2||!FMath::IsFinite(OceanFoamThreshold)||OceanFoamThreshold<.05||OceanFoamThreshold>1||!FMath::IsFinite(OceanMicroDetail)||OceanMicroDetail<0||OceanMicroDetail>2||!FMath::IsFinite(OceanWaterDarkening)||OceanWaterDarkening<1||OceanWaterDarkening>8||!FMath::IsFinite(OceanBreakerStrength)||OceanBreakerStrength<0||OceanBreakerStrength>2) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_APPEARANCE_INVALID"));FPlatformMisc::RequestExitWithStatus(false,2);return;
    }
    if(bSpectralOcean&&bLinearShipSeakeeping) {UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_LEGACY_SEAKEEPING_REJECTED"));FPlatformMisc::RequestExitWithStatus(false,2);return;}
    if(bSpectralOcean&&(bCoastalOpticalAudit||FParse::Param(FCommandLine::Get(),TEXT("TTStockNativeWater")))){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_INCOMPATIBLE_DIAGNOSTIC"));FPlatformMisc::RequestExitWithStatus(false,2);return;}
    FParse::Value(FCommandLine::Get(),TEXT("TTImageWidth="),ImageWidth);FParse::Value(FCommandLine::Get(),TEXT("TTImageHeight="),ImageHeight);
    FParse::Value(FCommandLine::Get(),TEXT("TTImageFPS="),ImageFps);FParse::Value(FCommandLine::Get(),TEXT("TTTemporalSamples="),ImageTemporalSamples);
    bVisualTest = FParse::Param(FCommandLine::Get(), TEXT("TTVisualTest"));
    FParse::Value(FCommandLine::Get(),TEXT("TTLakeWind="),LakeWindSpeed);
    FParse::Value(FCommandLine::Get(),TEXT("TTLakeWindFrom="),LakeWindFromDeg);
    FParse::Value(FCommandLine::Get(),TEXT("TTLakeTime="),FixedLakeTimeS);
    if(!FMath::IsFinite(LakeWindSpeed)||LakeWindSpeed<0||LakeWindSpeed>12||!FMath::IsFinite(LakeWindFromDeg)||LakeWindFromDeg<0||LakeWindFromDeg>360||!FMath::IsFinite(FixedLakeTimeS)||FixedLakeTimeS< -1) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WIND_INVALID"));FPlatformMisc::RequestExitWithStatus(false,2);return;
    }
    FParse::Value(FCommandLine::Get(),TEXT("TTView="),VisualView);VisualView=FMath::Clamp(VisualView,0,20);
    FString Utc;
    if(FParse::Value(FCommandLine::Get(),TEXT("TTUtc="),Utc) && (!Utc.EndsWith(TEXT("Z")) || !FDateTime::ParseIso8601(*Utc,EnvironmentUtc) || EnvironmentUtc.GetYear()<1900 || EnvironmentUtc.GetYear()>2100)) {
        UE_LOG(LogTemp,Error,TEXT("Invalid TTUtc: expected UTC ISO 8601, years 1900-2100"));FPlatformMisc::RequestExitWithStatus(false,2);return;
    }
    FParse::Value(FCommandLine::Get(),TEXT("TTISO="),CameraIso);
    bManualSkyGlow=FParse::Value(FCommandLine::Get(),TEXT("TTSkyGlowMcd="),SkyGlowMcd);
    if(!FMath::IsFinite(SkyGlowMcd)||SkyGlowMcd<0||SkyGlowMcd>100){FPlatformMisc::RequestExitWithStatus(false,2);return;}
    FParse::Value(FCommandLine::Get(),TEXT("TTExposureS="),ExposureS);
    FParse::Value(FCommandLine::Get(),TEXT("TTAperture="),Aperture);
    FParse::Value(FCommandLine::Get(),TEXT("TTFocalMm="),FocalMm);FParse::Value(FCommandLine::Get(),TEXT("TTFocusM="),FocusM);
    const double MaximumExposureS=bExportRgb&&ImageFps>=1&&ImageFps<=120?1./ImageFps:1./30.;
    if(!FMath::IsFinite(CameraIso)||CameraIso<1||CameraIso>102400 || !FMath::IsFinite(ExposureS)||ExposureS<.00001||ExposureS>MaximumExposureS+1.e-9 || !FMath::IsFinite(Aperture)||Aperture<1||Aperture>32||!FMath::IsFinite(FocalMm)||FocalMm<10||FocalMm>200||!FMath::IsFinite(FocusM)||FocusM<.1||FocusM>100000) {
        UE_LOG(LogTemp,Error,TEXT("Invalid camera exposure arguments"));FPlatformMisc::RequestExitWithStatus(false,2);return;
    }
    ExposureS=FMath::Min(ExposureS,MaximumExposureS); // Normalize decimal roundtrips at the one-frame boundary (<=1 ns).
    ParseAircraftWeatherCommandLine();
    FParse::Value(FCommandLine::Get(),TEXT("TTWeather="),WeatherMode);WeatherMode=FMath::Clamp(WeatherMode,0,2);
    FParse::Value(FCommandLine::Get(),TEXT("TTCloudPreset="),CloudPreset);FParse::Value(FCommandLine::Get(),TEXT("TTCloudQuality="),CloudQuality);FParse::Value(FCommandLine::Get(),TEXT("TTCloudSeed="),CloudSeed);
    CloudModel=truthcloudpreset::default_model(CloudPreset);FParse::Value(FCommandLine::Get(),TEXT("TTCloudModel="),CloudModel);
    if(const auto* Preset=truthcloudpreset::get(CloudPreset,CloudModel)){CloudCoverage=Preset->coverage;CloudBaseM=Preset->base_m;CloudThicknessM=Preset->thickness_m;CloudExtinctionPerM=Preset->extinction_per_m;CloudCirrusCoverage=Preset->cirrus_coverage;}
    FParse::Value(FCommandLine::Get(),TEXT("TTCloudCoverage="),CloudCoverage);FParse::Value(FCommandLine::Get(),TEXT("TTCloudBaseM="),CloudBaseM);FParse::Value(FCommandLine::Get(),TEXT("TTCloudThicknessM="),CloudThicknessM);
    FParse::Value(FCommandLine::Get(),TEXT("TTCloudExtinction="),CloudExtinctionPerM);FParse::Value(FCommandLine::Get(),TEXT("TTCloudWind="),CloudWindMps);FParse::Value(FCommandLine::Get(),TEXT("TTCloudWindFrom="),CloudWindFromDeg);
    FParse::Value(FCommandLine::Get(),TEXT("TTCirrusCoverage="),CloudCirrusCoverage);FParse::Value(FCommandLine::Get(),TEXT("TTCirrusBaseM="),CloudCirrusBaseM);FParse::Value(FCommandLine::Get(),TEXT("TTCirrusThicknessM="),CloudCirrusThicknessM);
    bFogEnabled=!FParse::Param(FCommandLine::Get(),TEXT("TTFogOff"));
    bStormEnabled=FParse::Param(FCommandLine::Get(),TEXT("TTStormEffects"));bStormLightning=FParse::Param(FCommandLine::Get(),TEXT("TTLightning"));
    FParse::Value(FCommandLine::Get(),TEXT("TTRainAmount="),StormRainAmount);FParse::Value(FCommandLine::Get(),TEXT("TTRainSeed="),StormSeed);
    FParse::Value(FCommandLine::Get(),TEXT("TTRainWindMps="),StormWindMps);FParse::Value(FCommandLine::Get(),TEXT("TTRainWindFrom="),StormWindFromDeg);
    FParse::Value(FCommandLine::Get(),TEXT("TTLightningRateHz="),StormLightningRateHz);
    FogOpticalRangeM=WeatherMode==0?30000.:WeatherMode==1?5000.:200.;
    FParse::Value(FCommandLine::Get(),TEXT("TTFogRangeM="),FogOpticalRangeM);FParse::Value(FCommandLine::Get(),TEXT("TTFogReferenceM="),FogReferenceAltitudeASLM);FParse::Value(FCommandLine::Get(),TEXT("TTFogHeightM="),FogScaleHeightM);
    FParse::Value(FCommandLine::Get(),TEXT("TTFogAlbedo="),FogAlbedo);FParse::Value(FCommandLine::Get(),TEXT("TTFogPhase="),FogPhaseG);FParse::Value(FCommandLine::Get(),TEXT("TTFogDistanceM="),FogViewDistanceM);
    bStreetLightsEnabled=!FParse::Param(FCommandLine::Get(),TEXT("TTStreetlightsOff"));
    if (LoadScene(ScenePath)) BuildScene();
    else if(bAutoTest || bVisualTest) { FPlatformMisc::RequestExitWithStatus(false,2); return; }
    if(bCloudsInvalid||bFogInvalid){if(bAutoTest||bVisualTest)FPlatformMisc::RequestExitWithStatus(false,2);return;}
    if(FParse::Param(FCommandLine::Get(),TEXT("TTFogSolarProbe"))) {bFogSolarProbePending=true;return;}
    if(FParse::Param(FCommandLine::Get(),TEXT("TTFogOpticalProbe"))) {bFogOpticalProbePending=true;return;}
    FString ClipPath;
    if(FParse::Value(FCommandLine::Get(),TEXT("TTTrafficClip="),ClipPath)) {
        if(!LoadTrafficClip(ClipPath)){FPlatformMisc::RequestExitWithStatus(false,2);return;}
        bConnectedTraffic=true;TargetCount=int32(TrafficManifest->GetNumberField(TEXT("requested_count")));Seed=int32(TrafficManifest->GetNumberField(TEXT("seed")));
    }
    bConnectedTraffic|=FParse::Param(FCommandLine::Get(),TEXT("TTConnected"));
    FString FleetPath;
    if(FParse::Value(FCommandLine::Get(),TEXT("TTFleet="),FleetPath)&&!LoadFleetClip(FleetPath)){FPlatformMisc::RequestExitWithStatus(false,2);return;}
    FParse::Value(FCommandLine::Get(),TEXT("TTShips="),ShipCount);FParse::Value(FCommandLine::Get(),TEXT("TTLargeShips="),LargeShipCount);FParse::Value(FCommandLine::Get(),TEXT("TTAircraft="),AircraftCount);
    FParse::Value(FCommandLine::Get(),TEXT("TTBoatModel="),BoatModelId);FParse::Value(FCommandLine::Get(),TEXT("TTLargeShipModel="),LargeShipModelId);FParse::Value(FCommandLine::Get(),TEXT("TTAircraftModel="),AircraftModelId);
    FParse::Value(FCommandLine::Get(),TEXT("TTAircraftPaint="),AircraftPaint);
    FParse::Value(FCommandLine::Get(),TEXT("TTCount="),TargetCount);
    bDatasetWakeResetTest=FParse::Param(FCommandLine::Get(),TEXT("TTWakeResetTest"));
    if(bDatasetWakeResetTest){
        if(!bDatasetTest||DatasetRepeatRemaining!=3||TargetCount!=0||AircraftCount!=0||ShipCount+LargeShipCount==0){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WAKE_RESET_TEST_INVALID"));FPlatformMisc::RequestExitWithStatus(false,2);return;}
        WakeResetShipCount=ShipCount;WakeResetLargeShipCount=LargeShipCount;
    }
    if(TargetCount<0||TargetCount>500){FPlatformMisc::RequestExitWithStatus(false,2);return;}
    if (!bAutoTest) {CreatePanel();if(FParse::Param(FCommandLine::Get(),TEXT("TTOceanControlsAudit"))&&!RunOceanControlsAudit()){FPlatformMisc::RequestExitWithStatus(false,3);return;}}
    FString SwitchPath;
    if(FParse::Value(FCommandLine::Get(),TEXT("TTSceneSwitchTest="),SwitchPath)) {
        FString Text;TSharedPtr<FJsonObject> Spec;
        if(!FFileHelper::LoadFileToString(Text,*SwitchPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Spec)||!Spec.IsValid()||!Spec->HasTypedField<EJson::Array>(TEXT("cases"))||Spec->GetArrayField(TEXT("cases")).IsEmpty()) {FPlatformMisc::RequestExitWithStatus(false,2);return;}
        SceneSwitchCases=Spec->GetArrayField(TEXT("cases"));bSceneSwitchTest=true;SceneSwitchRunId=FDateTime::UtcNow().ToString(TEXT("%Y%m%dT%H%M%S"));
    }
    if (bAutoTest) {
        DurationS=3;FParse::Value(FCommandLine::Get(),TEXT("TTDuration="),DurationS);
        FParse::Value(FCommandLine::Get(),TEXT("TTCount="),TargetCount);
        FParse::Value(FCommandLine::Get(),TEXT("TTSeed="),Seed);
        if(!FMath::IsFinite(DurationS)||DurationS<.1||DurationS>3600||TargetCount<0||TargetCount>500||ShipCount<0||ShipCount>32||LargeShipCount<0||LargeShipCount>32||AircraftCount<0||AircraftCount>32||ShipCount+LargeShipCount+AircraftCount>32) {FPlatformMisc::RequestExitWithStatus(false,2);return;}
        // Construct diagnostic controls only after the run values are parsed;
        // StartRun reads their text just as it does for an interactive user.
        if(FParse::Param(FCommandLine::Get(),TEXT("TTFleetUIAudit"))||FParse::Param(FCommandLine::Get(),TEXT("TTOceanControlsAudit"))||FParse::Param(FCommandLine::Get(),TEXT("TTScenePeopleUIAudit")))CreatePanel();
        if(FParse::Param(FCommandLine::Get(),TEXT("TTOceanControlsAudit"))&&!RunOceanControlsAudit()){FPlatformMisc::RequestExitWithStatus(false,3);return;}
        if(FParse::Param(FCommandLine::Get(),TEXT("TTScenePeopleUIAudit"))&&!RunScenePeopleUIAudit()){FPlatformMisc::RequestExitWithStatus(false,3);return;}
        if(bDatasetTest)CameraPreset(VisualView);
        if(FParse::Param(FCommandLine::Get(),TEXT("TTRefreshTides")))PrepareTides();else StartRun(!(FParse::Param(FCommandLine::Get(),TEXT("TTScenePeopleUIAudit"))&&FParse::Param(FCommandLine::Get(),TEXT("TTUiPeopleDemo"))));
    }
}
bool ATruthSimulation::LoadScene(const FString& Path) {
    FString Text;
    TSharedPtr<FJsonObject> Json;
    if (!FFileHelper::LoadFileToString(Text, *Path) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Json) || !Json.IsValid()) {
        SetStatus(TEXT("Cannot read scene pack: ") + Path); return false;
    }
    FString Error;
    if(!ValidateTruthScene(Json,Error)||!ValidateTruthUrbanCanopy(Json,Error)) { SetStatus(TEXT("Scene rejected: ")+Error); return false; }
    if(!ValidateTruthRequestedFootways(Json,bPreparePedestrianSurfaces,Error)){SetStatus(Error);return false;}
    if(!ValidateTruthRequestedGroundAlbedo(Json,bPrepareGroundAlbedo,Error)){SetStatus(Error);return false;}
    LoadedScene=Json; LoadedSceneText=Text;
    bCameraPathEnabled=bCameraPathStartSet=bCameraPathEndSet=bActiveCameraPath=false;
    LoadedScenePath=Path;TrafficManifest.Reset();TrafficClip.targets.clear();
    FleetManifest.Reset();FleetClip=truthfleet::Clip();
    Routes.Empty(); TrafficPaths.clear(); TrafficLaneWidths.clear(); TrafficVehicles.clear(); Buildings.Empty(); TerrainData.Reset();
    std::vector<truthtraffic::Vehicle>().swap(TrafficStepScratch);std::vector<truthtraffic::Vehicle>().swap(VisualTrafficScratch);std::vector<truthtraffic::Vehicle>().swap(VisualStepScratch);
    const TSharedPtr<FJsonObject>* TerrainObject=nullptr;
    if(Json->TryGetObjectField(TEXT("terrain"),TerrainObject)) TerrainData=TruthRenderTerrain(Json);
    SceneName = Json->GetStringField(TEXT("name"));
    const auto Origin = Json->GetObjectField(TEXT("origin"));
    Latitude = Origin->GetNumberField(TEXT("latitude")); Longitude = Origin->GetNumberField(TEXT("longitude"));
    RadiusM = Json->GetNumberField(TEXT("radius_m"));InvalidateScenePeople();
    for (const auto& Value : Json->GetArrayField(TEXT("roads"))) {
        const auto Object = Value->AsObject();
        FTruthRoute Route; Route.Id = Object->GetStringField(TEXT("id"));
        Route.SpeedMps = Object->GetNumberField(TEXT("speed_mps"));
        Object->TryGetNumberField(TEXT("width_m"),Route.WidthM);
        for (const auto& P : Object->GetArrayField(TEXT("points"))) {
            const auto& A = P->AsArray();
            // Scene packs use east,north,up metres; Unreal uses east,south,up centimetres.
            Route.Points.Add(FVector(A[0]->AsNumber()*100, -A[1]->AsNumber()*100, A[2]->AsNumber()*100));
        }
        // Resample long road segments so they follow the terrain rather than cutting through hills.
        TArray<FVector> Grounded;
        for(int32 I=1;I<Route.Points.Num();++I) {
            const FVector A=Route.Points[I-1],B=Route.Points[I];
            const int32 Steps=FMath::Max(1,FMath::CeilToInt(FVector::Distance(A,B)/500.0));
            for(int32 S=0;S<Steps;++S) { FVector P=FMath::Lerp(A,B,double(S)/Steps); P.Z=TerrainHeight(P.X,P.Y); Grounded.Add(P); }
        }
        if(!Route.Points.IsEmpty()) { FVector P=Route.Points.Last(); P.Z=TerrainHeight(P.X,P.Y); Grounded.Add(P); }
        Route.Points=MoveTemp(Grounded);
        for (int32 I=1; I<Route.Points.Num(); ++I) Route.LengthCm += FVector::Distance(Route.Points[I-1], Route.Points[I]);
        if (Route.LengthCm > 2000) {
            Routes.Add(Route);
            std::vector<truthtraffic::Vec> Points;
            for(const auto& P:Route.Points) Points.push_back({P.X/100,-P.Y/100,P.Z/100});
            TruthInfraRemapPath(Json,Points);   // infrastructure v1: legacy road traffic on bridge decks
            bool OneWay=false;Object->TryGetBoolField(TEXT("oneway"),OneWay);
            const double Offset=OneWay?0:FMath::Min(1.8,Route.WidthM*.25);
            TrafficPaths.push_back(truthtraffic::makePath(Points,Route.SpeedMps,Offset));
            TrafficLaneWidths.push_back(OneWay?Route.WidthM:Route.WidthM*.5);
            if(!OneWay) {
                std::reverse(Points.begin(),Points.end());
                double ReverseSpeed=Route.SpeedMps;
                const TSharedPtr<FJsonObject>* Policy=nullptr;
                if(Object->TryGetObjectField(TEXT("traffic"),Policy)) ReverseSpeed=(*Policy)->GetObjectField(TEXT("backward"))->GetNumberField(TEXT("desired_speed_mps"));
                TrafficPaths.push_back(truthtraffic::makePath(Points,ReverseSpeed,Offset));
                TrafficLaneWidths.push_back(Route.WidthM*.5);
            }
        }
    }
    if(!LoadLaneTraffic(Json))return false; // lanes_v1 replaces per-road paths with prepared per-trip paths
    Buildings = Json->GetArrayField(TEXT("buildings"));
    SetStatus(FString::Printf(TEXT("Loaded %s: %d roads, %d buildings"), *SceneName, Routes.Num(), Buildings.Num()));
    return true;
}
UStaticMeshComponent* ATruthSimulation::Box(const FVector& Position, const FVector& Size, const FLinearColor& Color) {
    auto* C = NewObject<UStaticMeshComponent>(this);
    C->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube")));
    C->SetMobility(EComponentMobility::Movable);
    C->SetupAttachment(RootComponent);
    C->RegisterComponent();
    C->SetWorldLocation(Position); C->SetWorldScale3D(Size / 100.0);
    if (BaseMaterial) { auto* M = UMaterialInstanceDynamic::Create(BaseMaterial, this); M->SetVectorParameterValue(TEXT("BaseColor"), Color); C->SetMaterial(0, M); }
    SceneComponents.Add(C); return C;
}
void ATruthSimulation::Road(const FTruthRoute& Route) {
    for (int32 I=1; I<Route.Points.Num(); ++I) {
        const FVector A=Route.Points[I-1], B=Route.Points[I], D=B-A;
        auto* Walk=Box((A+B)*0.5 + FVector(0,0,7), FVector(D.Size()+30,Route.WidthM*100+260,14), FLinearColor(.29,.28,.25));
        Walk->SetWorldRotation(D.Rotation());
        auto* C=Box((A+B)*0.5 + FVector(0,0,15), FVector(D.Size()+30,Route.WidthM*100,10), FLinearColor(0.055,0.065,0.075));
        C->SetWorldRotation(D.Rotation());
    }
    const TSharedPtr<FJsonObject>* Paint=nullptr; FString Centre; // road_paint_v1: country centre-line colour (tools/prepare_road_paint_v1.py)
    const bool WhitePaint=LoadedScene.IsValid()&&LoadedScene->TryGetObjectField(TEXT("road_paint_v1"),Paint)&&(*Paint)->TryGetStringField(TEXT("centre_colour"),Centre)&&Centre==TEXT("white");
    for(double S=300; S<Route.LengthCm-200;S+=1000) { FVector Dir; const FVector P=PositionAt(Route,S,Dir); auto* Line=Box(P+FVector(0,0,21),FVector(350,12,2),WhitePaint?FLinearColor(.6,.6,.58):FLinearColor(.75,.63,.22)); Line->SetWorldRotation(Dir.Rotation()); }
}
void ATruthSimulation::Building(const TSharedPtr<FJsonObject>& Object, FRandomStream& Rng) {
    const TSharedPtr<FJsonObject>* Detail=nullptr;
    const bool Detailed=Object->TryGetObjectField(TEXT("roof_detail"),Detail);
    const auto& Ring=Detailed?(*Detail)->GetArrayField(TEXT("wall_ring")):Object->GetArrayField(TEXT("footprint"));
    const auto& Indices=Object->GetArrayField(TEXT("roof_triangles"));
    if(Ring.Num()<3 || Indices.Num()<3) return;
    if(BuildingRoofSurface&&BuildingRoofSurface->Enabled())BuildingRoofSurface->ExpectCoreRoof(); // roof surface proof counts built roofs, not scene rows
    const double Height=Object->GetNumberField(TEXT("height_m"))*100;
    TArray<FVector> Points;
    TArray<double> WallHeights;
    for(const auto& P:Ring) { const auto& A=P->AsArray(); Points.Add(FVector(A[0]->AsNumber()*100,-A[1]->AsNumber()*100,0)); }
    for(const auto& P:Ring) WallHeights.Add(Detailed?P->AsArray()[2]->AsNumber()*100:Height);
    double BaseZ=-DBL_MAX;
    for(const auto& P:Points) BaseZ=FMath::Max(BaseZ,TerrainHeight(P.X,P.Y));
    const TSharedPtr<FJsonObject>* MassingPart=nullptr; // building:part massing v1: base = parent's terrain base + min_height
    const TArray<TSharedPtr<FJsonValue>>* ParentRing=nullptr;double PartMin=0;
    if(Object->TryGetObjectField(TEXT("massing_part_v1"),MassingPart)&&(*MassingPart)->TryGetArrayField(TEXT("parent_ring"),ParentRing)&&(*MassingPart)->TryGetNumberField(TEXT("min_height_m"),PartMin)&&FMath::IsFinite(PartMin)) {
        double ParentBase=-DBL_MAX;for(const auto& P:*ParentRing){const auto& A=P->AsArray();if(A.Num()>=2)ParentBase=FMath::Max(ParentBase,TerrainHeight(A[0]->AsNumber()*100,-A[1]->AsNumber()*100));}
        if(ParentBase>-DBL_MAX)BaseZ=ParentBase+FMath::Clamp(PartMin,0.,1000.)*100;
    }
    const TSharedPtr<FJsonObject>* PlacementV5=nullptr;double DropV5=0; // buildings v5: street-grade base (tools/prepare_buildings_v5_placement.py)
    if(Object->TryGetObjectField(TEXT("placement_v5"),PlacementV5)&&(*PlacementV5)->TryGetNumberField(TEXT("base_drop_m"),DropV5)&&FMath::IsFinite(DropV5))BaseZ-=FMath::Clamp(DropV5,-40.,40.)*100; // < 0: a relation piece raised to its group's base
    for(auto& P:Points) P.Z=BaseZ;
    auto* Mesh=NewObject<UProceduralMeshComponent>(this);
    Mesh->SetupAttachment(RootComponent); Mesh->RegisterComponent(); SceneComponents.Add(Mesh);
    TArray<FVector> V,N; TArray<FVector2D> UV; TArray<int32> Tri; TArray<FLinearColor> Colors; TArray<FProcMeshTangent> Tangents;
    const TSharedPtr<FJsonObject>* Style=nullptr;
    FLinearColor FacadeColor(.38,.34,.29),RoofColor(.16,.17,.18);
    if(Object->TryGetObjectField(TEXT("facade_style"),Style)) {
        const auto& C=(*Style)->GetArrayField(TEXT("base_color"));FacadeColor=FLinearColor(C[0]->AsNumber(),C[1]->AsNumber(),C[2]->AsNumber());
        const auto& R=(*Style)->GetArrayField(TEXT("roof_color"));RoofColor=FLinearColor(R[0]->AsNumber(),R[1]->AsNumber(),R[2]->AsNumber());
    }
    const bool NewFacade=BuildFacadeWalls(Object,Points,WallHeights,Mesh);
    if(BuildingRoofSurface&&BuildingRoofSurface->Enabled()&&(!Detailed||!NewFacade)){bSurroundingsValid=false;SetStatus(TEXT("Prepared roof surfaces require detailed metric facade/roof geometry."));return;}
    if(!NewFacade) {
    for(int32 I=0;I<Points.Num();++I) {
        const FVector A=Points[I],B=Points[(I+1)%Points.Num()], Edge=B-A;
        int32 Start=V.Num();
        const double HA=WallHeights[I],HB=WallHeights[(I+1)%Points.Num()];
        V.Append({A,B,B+FVector(0,0,HB),A+FVector(0,0,HA)});
        const FVector Normal=FVector(-Edge.Y,Edge.X,0).GetSafeNormal();
        for(int32 J=0;J<4;++J) {N.Add(Normal); Tangents.Add(FProcMeshTangent(Edge.GetSafeNormal(),false));}
        UV.Append({FVector2D(0,0),FVector2D(Edge.Size()/100,0),FVector2D(Edge.Size()/100,HB/100),FVector2D(0,HA/100)});
        Tri.Append({Start,Start+1,Start+2,Start,Start+2,Start+3});
    }
    Mesh->CreateMeshSection_LinearColor(0,V,Tri,N,UV,Colors,Tangents,true);
    auto* Facade=UMaterialInstanceDynamic::Create(FacadeMaterial?FacadeMaterial:BaseMaterial,this);
    Facade->SetVectorParameterValue(TEXT("BaseColor"),FacadeColor);
    Mesh->SetMaterial(0,Facade);
    }
    V.Empty(); N.Empty(); UV.Empty(); Tri.Empty(); Tangents.Empty();
    bool OverhangsDone=false;TArray<FVector> SoffitV;TArray<int32> SoffitTri;TArray<FVector2D> SoffitUV;
    if(Detailed) {
        const auto& RV=(*Detail)->GetArrayField(TEXT("vertices"));const auto& RT=(*Detail)->GetArrayField(TEXT("triangles"));
        // Separate triangle vertices preserve roof ridges in the normal field.
        for(const auto& I:RT) {const auto& P=RV[int32(I->AsNumber())]->AsArray();FVector Q(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,BaseZ+P[2]->AsNumber()*100);Tri.Add(V.Num());V.Add(Q);UV.Add(FVector2D(Q.X/200,Q.Y/200));}
        if(!OverhangsDone){OverhangsDone=true; // roof overhangs v1: eaves / rakes past the walls (tools/prepare_roof_overhangs_v1.py)
            if(truthroofoverhang::Extend(LoadedScene,Object->GetStringField(TEXT("id")),Points,WallHeights,V,Tri,UV,SoffitV,SoffitTri,SoffitUV)>0&&SoffitTri.Num()) {
                TArray<FVector> SN;TArray<FProcMeshTangent> ST;UKismetProceduralMeshLibrary::CalculateTangentsForMesh(SoffitV,SoffitTri,SoffitUV,SN,ST);
                Mesh->CreateMeshSection_LinearColor(4,SoffitV,SoffitTri,SN,SoffitUV,TArray<FLinearColor>(),ST,true);
                if(UMaterialInterface* WallM=Mesh->GetMaterial(0))Mesh->SetMaterial(4,WallM);
            }}
        if(NewFacade)for(int I=0;I+2<V.Num();I+=3) {
            FVector Normal=FVector::CrossProduct(V[I+1]-V[I],V[I+2]-V[I]).GetSafeNormal();if(Normal.Z<0)Normal=-Normal;
            FVector Along=FVector::CrossProduct(FVector::UpVector,Normal).GetSafeNormal();if(Along.IsNearlyZero())Along=FVector::ForwardVector;
            const FVector UpSlope=FVector::CrossProduct(Normal,Along);
            for(int J=0;J<3;++J)UV[I+J]=FVector2D(FVector::DotProduct(V[I+J],Along)/100,-FVector::DotProduct(V[I+J],UpSlope)/100);
        }
        UKismetProceduralMeshLibrary::CalculateTangentsForMesh(V,Tri,UV,N,Tangents);
    } else {
        for(const auto& P:Points) { V.Add(P+FVector(0,0,Height)); N.Add(FVector::UpVector); UV.Add(FVector2D(P.X/300,P.Y/300)); Tangents.Add(FProcMeshTangent(1,0,0)); }
        for(const auto& I:Indices) Tri.Add(int32(I->AsNumber()));
    }
    Mesh->CreateMeshSection_LinearColor(1,V,Tri,N,UV,Colors,Tangents,true);
    UMaterialInterface* RoofTemplate=BaseMaterial;
    if(NewFacade)if(auto* Prepared=LoadObject<UMaterialInterface>(nullptr,*(TEXT("/Game/Buildings/Materials/M_")+Object->GetObjectField(TEXT("facade_detail"))->GetStringField(TEXT("roof_material")))))RoofTemplate=Prepared;
    auto* Roof=UMaterialInstanceDynamic::Create(RoofTemplate,this); Roof->SetVectorParameterValue(TEXT("BaseColor"),RoofColor); Mesh->SetMaterial(1,Roof);
    const TSharedPtr<FJsonObject>* Furnishings=nullptr;
    truthstructures::FOpenSpec OpenSpec;const bool OpenStructure=truthstructures::ReadOpen(Object,OpenSpec); // building structures v1
    if(NewFacade && Object->TryGetObjectField(TEXT("roof_furnishings"),Furnishings)) {
        const auto F=*Furnishings;
        if(auto* Prepared=LoadObject<UMaterialInterface>(nullptr,*(TEXT("/Game/Buildings/Roofs/M_roof_")+Object->GetObjectField(TEXT("facade_detail"))->GetStringField(TEXT("roof_material"))))) {
            Roof=UMaterialInstanceDynamic::Create(Prepared,this);const auto& C=F->GetArrayField(TEXT("albedo_linear"));
            Roof->SetVectorParameterValue(TEXT("RoofAlbedo"),FLinearColor(C[0]->AsNumber(),C[1]->AsNumber(),C[2]->AsNumber()));Mesh->SetMaterial(1,Roof);
        } else UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_ROOF_MATERIAL_MISSING"));
        if(!OpenStructure)for(const auto& Value:F->GetArrayField(TEXT("modules"))) {
            const auto M=Value->AsObject();const auto& P=M->GetArrayField(TEXT("position_m"));const auto& S=M->GetArrayField(TEXT("scale"));
            AddFacadeModule(M->GetStringField(TEXT("kind")),FVector(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,BaseZ+P[2]->AsNumber()*100),FRotator(0,-M->GetNumberField(TEXT("yaw_degrees")),0).Quaternion(),FVector(S[0]->AsNumber(),S[1]->AsNumber(),S[2]->AsNumber()));
        }
    }
    if(BuildingRoofSurface&&BuildingRoofSurface->Enabled()) {
        FString SurfaceRole;FLinearColor SurfaceAlbedo;
        if(!FTruthRoofSurface::Read(Object,SurfaceRole,SurfaceAlbedo)||!BuildingRoofSurface->Material(SurfaceRole)){bSurroundingsValid=false;SetStatus(TEXT("Prepared roof surface role is invalid."));return;}
        Roof=UMaterialInstanceDynamic::Create(BuildingRoofSurface->Material(SurfaceRole),this);Roof->SetVectorParameterValue(TEXT("RoofAlbedo"),SurfaceAlbedo);Roof->SetScalarParameterValue(TEXT("RoofVertexColor"),0);Mesh->SetMaterial(1,Roof);
        if(!BuildingRoofSurface->CoreReadback(Object->GetStringField(TEXT("id")),SurfaceRole,Roof,SurfaceAlbedo)){bSurroundingsValid=false;SetStatus(TEXT("Prepared core roof material readback failed."));return;}
    }
    if(Detailed)if(auto* RegionalRoof=truthbuildingv2::Make(this,*Detail,true)){Mesh->SetMaterial(1,RegionalRoof);Roof=RegionalRoof;} // opt-in regional CC0 roof
    if(NewFacade && (OpenStructure||Object->GetObjectField(TEXT("facade_detail"))->GetStringField(TEXT("use"))==TEXT("canopy"))) {
        const double Slab=OpenStructure?OpenSpec.SlabCm:8;for(auto& P:V)P.Z-=Slab;for(auto& Normal:N)Normal=-Normal;for(int I=0;I<Tri.Num();I+=3)Swap(Tri[I+1],Tri[I+2]);
        Mesh->CreateMeshSection_LinearColor(3,V,Tri,N,UV,Colors,Tangents,true);Mesh->SetMaterial(3,Roof);
    }
    // Large non-Nanite building meshes (relation buildings, halls) cast their virtual shadow through hidden 16 m partitions:
    // one primitive covering many VSM pages in several clipmap levels queues one page-marking job per level, and blocks of
    // them overflow the per-group job queue ("[VSM] Non-Nanite Marking Job Queue overflow"). -TTNoShadowProxies = previous.
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTNoShadowProxies")))truthstructures::AddShadowProxies(this,RootComponent,Mesh,SceneComponents);
}
void ATruthSimulation::ClearSceneContent() {
    DestroyGoogleTiles(TEXT("scene change"));   // the georeference origin belongs to the scene being cleared
    // Understory v2 holds raw pointers to instance components destroyed with the scene; BuildScene -> BuildShrubs ->
    // UpdateUnderstory reached UpdateUnderstoryV2 before BuildUnderstoryV2 replaced the state and crashed (2026-11-23,
    // Explore build cancelled -> "back to previous scene"). Reset it with the scene.
    UnderstoryV2.Reset();
    PedestrianSurfaceProof.Reset();PedestrianSurfacePayload.Empty();PedestrianSurfaceParent.Empty();PedestrianSurfaceSource.Empty();PedestrianSurfaceExclusions.Empty();
    ResetRiderAttachments();
    ResetLakeDetail();
    ResetCoastalDetail();
    for (auto C : SceneComponents) if(C) C->DestroyComponent();
    SceneComponents.Empty(); Targets.Empty();FleetTargets.Empty();Humans.Empty();FacadeInstances.Empty();FacadeMeshes.Empty();
    ContextVegetationProvenance.Reset();ContextTreeRootAudit.Empty();
    WetlandTreeMaterials.Empty();
    WetlandWaterMaterials.Empty();WetlandWaterProvenance.Reset();
    bNativeWindActive=false;NativeWindTreeCount=0;NativeWindTexture=nullptr;NativeWindProvenance.Reset();
    ContextWaterMeshes.Empty();ContextWaterMaterial=nullptr;ContextSeabedMaterial=nullptr;ContextImageryTexture=nullptr;bSurroundingsValid=true;
}

void ATruthSimulation::BuildScene() {
    ClearSceneContent();
    GroundAlbedoState=MakeShared<FTruthGroundAppearance>();
    if(!GroundAlbedoState->Initialize(LoadedScene)){bSurroundingsValid=false;SetStatus(TEXT("Ground albedo profile/source/material proof rejected."));return;}
    BuildingWallAppearance=MakeShared<FTruthWallAppearance>();FString WallAppearanceError;
    if(!BuildingWallAppearance->Initialize(LoadedScene,WallAppearanceError)){bSurroundingsValid=false;SetStatus(WallAppearanceError);return;}
    BuildingRoofSurface=MakeShared<FTruthRoofSurface>();FString RoofSurfaceError;
    if(!BuildingRoofSurface->Initialize(LoadedScene,RoofSurfaceError)){bSurroundingsValid=false;SetStatus(RoofSurfaceError);return;}
    UrbanTreeSwayState=MakeShared<FTruthUrbanTreeSway>();FString UrbanSwayError;
    if(!UrbanTreeSwayState->Initialize(LoadedScene,UrbanSwayError)){bSurroundingsValid=false;SetStatus(UrbanSwayError);UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_SWAY_REJECTED reason=%s"),*UrbanSwayError);return;}
    ContactRoad.clear();
    StreetLights.Empty();StreetLightLumens.Empty();StreetLensMaterial=nullptr;NightRoomMaterials.Empty();
    NightSkyMesh=nullptr;NightSkyMaterial=nullptr;
    if(!OverviewCamera) {
        auto* Camera=GetWorld()->SpawnActor<ACineCameraActor>();OverviewCamera=Camera;
        auto* Cine=Camera->GetCineCameraComponent();
        auto Lens=Cine->LensSettings;Lens.MinFStop=1;Lens.MaxFStop=32;Lens.MinFocalLength=10;Lens.MaxFocalLength=200;Cine->SetLensSettings(Lens);
        FCameraFilmbackSettings Filmback;Filmback.SensorWidth=36;Filmback.SensorHeight=22.5f;Cine->SetFilmback(Filmback);
        Cine->SetCurrentFocalLength(static_cast<float>(FocalMm));
        Cine->SetCurrentAperture(static_cast<float>(Aperture));
        FCameraFocusSettings Focus;Focus.FocusMethod=ECameraFocusMethod::Manual;
        Focus.ManualFocusDistance=CameraFocusDistanceCm(RadiusM*160);Focus.bSmoothFocusChanges=false;Cine->SetFocusSettings(Focus);
        // UE 5.8 aperture-sampled DOF is an opt-in MRQ/editor rendering path.
        // Game preview still uses cinematic raster DOF; attaching this component
        // does not claim that preview screenshots are accumulation renders.
        auto* DOF=NewObject<UAccumulationDOFComponent>(Camera,TEXT("TruthAccumulationDOF"));
        Camera->AddInstanceComponent(DOF);DOF->NumSamples=256;DOF->DOFSplatSize=.125f;DOF->RegisterComponent();
    }
    OverviewCamera->SetActorLocation(FVector(-RadiusM*90,-RadiusM*85,RadiusM*100));
    OverviewCamera->SetActorRotation((FVector::ZeroVector-OverviewCamera->GetActorLocation()).Rotation());
    Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent())->SetCurrentFocalLength(static_cast<float>(FocalMm));
    OverviewCamera->GetCameraComponent()->bConstrainAspectRatio=false;
    auto& CameraSettings=OverviewCamera->GetCameraComponent()->PostProcessSettings;
    CameraSettings.bOverride_LumenFrontLayerTranslucencyReflections=true;CameraSettings.LumenFrontLayerTranslucencyReflections=true;
    CameraSettings.bOverride_AutoExposureMethod=true;CameraSettings.AutoExposureMethod=EAutoExposureMethod::AEM_Manual;
    CameraSettings.bOverride_AutoExposureApplyPhysicalCameraExposure=true;CameraSettings.AutoExposureApplyPhysicalCameraExposure=true;
    CameraSettings.bOverride_CameraISO=true;CameraSettings.CameraISO=static_cast<float>(CameraIso);
    CameraSettings.bOverride_AutoExposureBias=true;CameraSettings.AutoExposureBias=0;
    CameraSettings.bOverride_CameraShutterSpeed=true;CameraSettings.CameraShutterSpeed=static_cast<float>(1/ExposureS);
    CameraSettings.bOverride_DepthOfFieldFstop=true;CameraSettings.DepthOfFieldFstop=static_cast<float>(Aperture);
    CameraSettings.bOverride_MotionBlurAmount=true;CameraSettings.MotionBlurAmount=static_cast<float>(ExposureS*30);
    CameraSettings.bOverride_MotionBlurTargetFPS=true;CameraSettings.MotionBlurTargetFPS=30;
    OverviewCamera->GetCameraComponent()->PostProcessBlendWeight=1;
    FocusM=Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent())->FocusSettings.ManualFocusDistance/100.;
    if(FocusInput) FocusInput->SetText(FText::FromString(FString::SanitizeFloat(FocusM)));
    if(auto* PC=GetWorld()->GetFirstPlayerController()) PC->SetViewTarget(OverviewCamera);
    BuildTerrain();
    BuildRenderedTerrainGrid();
    SpectralOceanField=nullptr;bSpectralOceanInvalid=false;BuildWater();
    BuildInlandWater();
    bSurroundingsValid=BuildWetlandWater()&&bSurroundingsValid;
    bSurroundingsValid=BuildSurroundings()&&bSurroundingsValid;
    bSurroundingsValid=bSurroundingsValid&&BuildDistantHorizon();
    BuildVegetation();
    BuildCanopyTrees();
    bSurroundingsValid=BuildShrubs()&&bSurroundingsValid;
    bSurroundingsValid=BuildDeadwood()&&bSurroundingsValid;
    BuildRocks();
    BuildCropScatter();
    bSurroundingsValid=BuildOutcrops()&&bSurroundingsValid;
    BuildGrass();
    bSurroundingsValid=BuildForestGrass()&&bSurroundingsValid;
    BuildStreetLights();
    BuildWeather();
    BuildUtilities();
    if(!BuildRoadSurfaces()) for (const auto& R : Routes) Road(R);
    if(!BuildPedestrianSurfaces()){bSurroundingsValid=false;return;}
    for(auto* C:TruthBuildStreetFurniture(this,RootComponent,LoadedScene,[this](double X,double Y){return RenderedTerrainHeight(X,Y);},BaseMaterial))SceneComponents.Add(C);  // street furniture v1
    for(auto* C:TruthBuildAerowaySurfaces(this,RootComponent,LoadedScene,RuntimeGroundMaterial.Get(),[this](double X,double Y){return RenderedTerrainHeight(X,Y);}))SceneComponents.Add(C);  // aeroway surfaces v1
    for(auto* C:TruthBuildInfrastructure(this,RootComponent,LoadedScene,[this](const FVector& Pa,const FVector& Pb,const FVector& Pc){ContactRoad.add({Pa.X,Pa.Y,Pa.Z},{Pb.X,Pb.Y,Pb.Z},{Pc.X,Pc.Y,Pc.Z});},BaseMaterial))SceneComponents.Add(C);  // infrastructure v1
    for(auto* C:TruthBuildTrailsBarriers(this,RootComponent,LoadedScene,RuntimeGroundMaterial.Get(),[this](double X,double Y){return RenderedTerrainHeight(X,Y);}))SceneComponents.Add(C);  // trails & barriers v1
    BodyProfiles.clear();BodyProfiles.resize(TrafficPaths.size());
    for(size_t I=0;!bLaneTraffic&&I<TrafficPaths.size();++I)BodyProfiles[I].build(ContactRoad,TrafficPaths[I]); // lanes_v1 uses catalog vehicles only
    FRandomStream Rng(42);
    const TSet<FString> IndustrialReplaced=TruthIndustrialReplacedBuildings(LoadedScene);  // industrial v1: tanks / silos / greenhouses replace the prism
    truthparts::CoreFloating().Reset();   // building:parts starting above ground with nothing beneath (TruthFloatingParts.h)
    for (const auto& V : Buildings) {
        const auto Object=V->AsObject();const TSharedPtr<FJsonObject>* Massing=nullptr;bool bReplaced=false; // massing v1: building:part volumes
        if(TruthInfraSkipBuilding(LoadedScene,Object))continue;   // infrastructure v1 draws bridge supports / anchorages
        FString IndustrialId;if(!IndustrialReplaced.IsEmpty()&&Object->TryGetStringField(TEXT("id"),IndustrialId)&&IndustrialReplaced.Contains(IndustrialId))continue;
        if(Object->TryGetObjectField(TEXT("massing_v1"),Massing)){const TArray<TSharedPtr<FJsonValue>>* Parts=nullptr;
            if((*Massing)->TryGetArrayField(TEXT("parts"),Parts)&&!Parts->IsEmpty()){truthparts::AddCoreParts(Object,*Massing,*Parts);for(const auto& Part:*Parts)if(Part->Type==EJson::Object)Building(Part->AsObject(),Rng);(*Massing)->TryGetBoolField(TEXT("replaces_outline"),bReplaced);}}
        if(!bReplaced)Building(Object,Rng);
    }
    for(auto* C:TruthBuildIndustrial(this,RootComponent,LoadedScene,[this](double X,double Y){return RenderedTerrainHeight(X,Y);},[this](double X,double Y){return TerrainHeight(X,Y);},FacadeMeshes,FacadeInstances))SceneComponents.Add(C);  // industrial v1
    for(auto* C:TruthBuildPorts(this,RootComponent,LoadedScene,[this](double X,double Y){return RenderedTerrainHeight(X,Y);}))SceneComponents.Add(C);  // port v1
    for(auto* C:TruthBuildRemovedObjects(this,RootComponent,LoadedScene,[this](double X,double Y){return RenderedTerrainHeight(X,Y);}))SceneComponents.Add(C);  // removed objects 3D v1 (imagery de-ghosting)
    FinishFacadeInstances();
    if (auto* PC=GetWorld()->GetFirstPlayerController()) {
        if(APawn* Pawn=PC->GetPawn()) { Pawn->SetActorLocation(FVector(-RadiusM*65,-RadiusM*60,RadiusM*75)); PC->SetControlRotation(FRotator(-38,42,0)); }
    }
    SyncLocationFields();
    ApplyEnvironment(false);
}
FVector ATruthSimulation::PositionAt(const FTruthRoute& Route, double Distance, FVector& Direction) const {
    Distance=FMath::Clamp(Distance,0.0,Route.LengthCm);
    for(int32 I=1;I<Route.Points.Num();++I) {
        const FVector D=Route.Points[I]-Route.Points[I-1]; const double L=D.Size();
        if(Distance<=L || I==Route.Points.Num()-1) { Direction=D.GetSafeNormal(); return Route.Points[I-1]+Direction*Distance; }
        Distance-=L;
    }
    Direction=FVector::ForwardVector; return Route.Points[0];
}
void ATruthSimulation::StartRun(bool bRecord) {
    if(bRunning || bPreparing || bDatasetRendering) return;
    bDatasetWriteError=false;bDatasetCancelled=false;
    if(bRecord) DestroyGoogleTiles(TEXT("recording"));   // recorded runs are training data: no Google tiles
    if(bRecord && bFlyCamera) SetFlyCamera(false);
    if(bRecord && ExposureInput && !ApplyCameraSettings()) return;
    if(CountInput) {
        int32 NewCount=0,NewSeed=0; double NewDuration=0,NewNoise=0;
        if(!LexTryParseString(NewCount,*CountInput->GetText().ToString()) || !LexTryParseString(NewSeed,*SeedInput->GetText().ToString()) || !LexTryParseString(NewDuration,*DurationInput->GetText().ToString()) || !LexTryParseString(NewNoise,*NoiseInput->GetText().ToString()) || !FMath::IsFinite(NewDuration) || !FMath::IsFinite(NewNoise) || NewCount<0 || NewCount>500 || NewDuration<.1 || NewDuration>3600 || NewNoise<0 || NewNoise>1000) {SetStatus(TEXT("Enter 0–500 ground vehicles, duration 0.1–3600 s, noise 0–1000 m, and an integer seed."));return;}
        TargetCount=NewCount;Seed=NewSeed;DurationS=NewDuration;NoiseSigmaM=NewNoise;
        if(!LexTryParseString(ShipCount,*ShipInput->GetText().ToString())||!LexTryParseString(LargeShipCount,*LargeShipInput->GetText().ToString())||!LexTryParseString(AircraftCount,*AircraftInput->GetText().ToString())){SetStatus(TEXT("Fleet counts must be integers."));return;}
    }
    if(ShipCount<0||LargeShipCount<0||AircraftCount<0||ShipCount>32||LargeShipCount>32||AircraftCount>32||ShipCount+LargeShipCount+AircraftCount>32){SetStatus(TEXT("Choose 0-32 ships and aircraft combined."));return;}
    if(HasSpectralCoast()&&bSpectralOceanInvalid) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_RESOURCE_INVALID"));
        SetStatus(TEXT("Spectral coastal water failed GPU initialization. Reload a supported ocean configuration."));
        if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;
    }
    if(HasSpectralCoast()&&ShipCount+LargeShipCount>0&&OceanGrid>256) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SPECTRAL_SHIP_GRID_UNSUPPORTED grid=%d"),OceanGrid);
        SetStatus(TEXT("Matched spectral ship motion supports grids up to 256. Choose 64, 128 or 256; grid 512 is available for scenery-only runs."));
        if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;
    }
    if(!EnsureScenePeopleReady(bRecord))return;
    if(!LoadHumans(bRecord)){SetStatus(TEXT("Human motion or geometry failed scene/format validation."));if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
    const bool SceneOnly=TargetCount+ShipCount+LargeShipCount+AircraftCount+Humans.Num()==0;
    if(SceneOnly)bConnectedTraffic=false; // No traffic preparation is needed for an empty actor set.
    if(TargetCount>0&&Routes.IsEmpty()){SetStatus(TEXT("Ground vehicles require usable roads. Set their count to zero for scenery-only or fleet scenes."));return;}
    if(bConnectedTraffic&&(TargetCount==0||ShipCount+LargeShipCount+AircraftCount>0)){SetStatus(TEXT("Fleet recording currently uses native road traffic. Select bounded native lanes."));return;}
    if(bRecord && !TideCoverage(DurationS+ExposureS)) {
        SetStatus(TEXT("Tide snapshot does not cover the complete recording. Download predictions for the applied UTC date, or explicitly select static water."));
        if(bAutoTest || bVisualTest)FPlatformMisc::RequestExitWithStatus(false,3);return;
    }
    UpdateWater(0);
    if(!bSurroundingsValid){SetStatus(TEXT("Geographic surroundings failed validation. Reload a valid scene pack before recording."));if(bAutoTest||bVisualTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
    if(ShipCount+LargeShipCount+AircraftCount>0&&!FleetMatches()){PrepareFleet(bRecord);return;}
    if(bConnectedTraffic && (!TrafficManifest || TrafficManifest->GetNumberField(TEXT("requested_count"))!=TargetCount || TrafficManifest->GetNumberField(TEXT("seed"))!=Seed || ClipDurationS+1.e-8<(bRecord?DurationS:120.))) {PrepareTraffic(bRecord);return;}
    if(bConnectedTraffic && bRecord) {
        const TSharedPtr<FJsonObject>* Audit=nullptr;bool Passed=false,RoadsPassed=false,SteeringPassed=false;
        if(TrafficManifest->TryGetObjectField(TEXT("kinematic_audit"),Audit))(*Audit)->TryGetBoolField(TEXT("passed"),Passed);
        if(TrafficManifest->TryGetObjectField(TEXT("road_alignment_audit"),Audit))(*Audit)->TryGetBoolField(TEXT("passed"),RoadsPassed);
        if(TrafficManifest->TryGetObjectField(TEXT("steering_audit"),Audit))(*Audit)->TryGetBoolField(TEXT("passed"),SteeringPassed);
        if((!Passed || !RoadsPassed || !SteeringPassed) && !FParse::Param(FCommandLine::Get(),TEXT("TTDiagnosticTraffic"))) {
            SetStatus(TEXT("Connected traffic needs passing motion, steering, footprint and road contact checks. Demo preview is available; dataset recording requires a validated clip."));
            if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;
        }
    }
    GroundPoseFile.Reset();GroundUnsupportedSamples=0;
    if(!PrepareLaneTrafficRun(bRecord)){if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
    if(TargetCount>0&&!bConnectedTraffic){if(!LoadGroundVehicleCatalog()){if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}}
    else{GroundVehicleCatalog.Reset();GroundVehicleIds.Empty();}
    for(auto& T:Targets) {
        if(T.Parts.IsEmpty() && T.Mesh) T.Parts.Add(T.Mesh);
        DestroyLaneTargetExtras(T); // traffic v3 rider/headlight components
        for(int32 I=T.Parts.Num()-1;I>=0;--I) {SceneComponents.Remove(T.Parts[I]);T.Parts[I]->DestroyComponent();}
    }
    Targets.Empty(); TrafficVehicles.clear(); FRandomStream Rng(Seed); NoiseRandom.Initialize(Seed ^ 0x2468);
    std::vector<truthtraffic::Vehicle>().swap(TrafficStepScratch);std::vector<truthtraffic::Vehicle>().swap(VisualTrafficScratch);std::vector<truthtraffic::Vehicle>().swap(VisualStepScratch);
    bool GroundTargetsCommitted=false;
    ON_SCOPE_EXIT {if(GroundVehicleCatalog&&!GroundTargetsCommitted){for(auto& Target:Targets){DestroyLaneTargetExtras(Target);for(auto* Part:Target.Parts){SceneComponents.Remove(Part);Part->DestroyComponent();}}Targets.Empty();TrafficVehicles.clear();}};
    if(GroundVehicleCatalog)for(int32 I=0;I<TargetCount;++I) {
        FTruthTarget Target;Target.Id=FString::Printf(TEXT("vehicle_%04d"),I);
        if(!BuildGroundVehicle(Target,I,1+I%254)){SetStatus(TEXT("Ground vehicle mesh, size or selective-paint readback failed."));if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
        Targets.Add(MoveTemp(Target));
    }
    if(bLaneTraffic&&TargetCount>0&&!PlaceLaneTrafficVehicles()){if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
    for(int32 I=0;!bConnectedTraffic && !bLaneTraffic && I<TargetCount;++I) {
        truthtraffic::Vehicle V;bool Placed=false;
        if(GroundVehicleCatalog)ConfigureGroundVehicleMotion(Targets[I],V);
        for(int32 Attempt=0;Attempt<1000 && !Placed;++Attempt) {
            V.path=Rng.RandRange(0,static_cast<int32>(TrafficPaths.size())-1);
            if(GroundVehicleCatalog&&(TrafficLaneWidths[V.path]<Targets[I].GroundDimensions.width+.25||TrafficPaths[V.path].length()<V.length+8))continue;
            V.distance=Rng.FRandRange(GroundVehicleCatalog?float(V.length*.5+2):3.f,static_cast<float>(TrafficPaths[V.path].length()-(GroundVehicleCatalog?V.length*.5+2:8)));
            V.preference=Rng.FRandRange(.85f,1.0f);Placed=true;
            const auto P=TrafficPaths[V.path].at(V.distance).position;
            if(GroundVehicleCatalog&&!GroundVehiclePose(Targets[I],V).valid){Placed=false;continue;}
            for(const auto& Other:TrafficVehicles) {
                const double Clearance=GroundVehicleCatalog?(V.length+Other.length)*.5+2.5:8.;
                if((P-TrafficPaths[Other.path].at(Other.distance).position).norm()<Clearance) {Placed=false;break;}
            }
        }
        if(!Placed) {TrafficVehicles.clear();SetStatus(TEXT("Requested traffic exceeds safe spawn capacity for this extract. Reduce vehicle count."));return;}
        TrafficVehicles.push_back(V);
    }
    for(int32 I=0;I<TargetCount;++I) {
        if(GroundVehicleCatalog){Targets[I].InitialDistance=TrafficVehicles[I].distance;continue;}
        FTruthTarget T; T.Id=FString::Printf(TEXT("vehicle_%04d"),I);
        const FLinearColor Paint(Rng.FRand()*.35f,Rng.FRand()*.35f,Rng.FRand()*.35f);
        if(!bConnectedTraffic && BuildDetailedCar(T,Paint,1+I%254)) T.InitialDistance=TrafficVehicles[I].distance;
        else {T.Mesh=Box(FVector(0,0,100),FVector(440,180,150),Paint);T.Parts.Add(T.Mesh);T.Mesh->SetRenderCustomDepth(true);T.Mesh->SetCustomDepthStencilValue(1+I%254);}
        Targets.Add(T);
    }
    if(!BuildFleet()) {if(bAutoTest||bVisualTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
    if(GroundVehicleCatalog)ApplyNativeVisuals(TrafficVehicles);
    GroundTargetsCommitted=true;
    // Vehicle inspection is a fixed camera. Establish it before writing camera
    // provenance, after the newly spawned geometry receives its initial pose.
    if((bVisualTest||bDatasetTest) && (VisualView==7||VisualView>=12)) {Frame=1;UpdateVisualTargets(0);CameraPreset(VisualView);}
    if(bRecord&&!PrepareCameraPath())return;
    bRecording=bRecord;
    if(bRecord&&bExportRgb&&!ConfigureAtmosphereDataset(true)){SetStatus(TEXT("Cannot configure cloud/fog image sampling."));if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
    ON_SCOPE_EXIT {if(bRecord&&bExportRgb&&!bRunning&&!bDatasetRendering){CloudSampleFile.Reset();ConfigureAtmosphereDataset(false);}};
    if(bRecord){UpdateLakeDetail(true);UpdateCoastalDetail(true);} // Freeze geometry before recording camera and shutter samples.
    if(bRecord)bDemoAutoExposure=false;
    ApplyPreviewExposure();
    ContactSamples=0;InvalidContactSamples=0;MaxContactGapM=0;MaxWheelTravelM=0;
    if(!bRecord) {
        Frame=0;Accumulator=0;bRunning=true;SampleFrame();UpdateVisualTargets(0);
        SetStatus(TEXT("Demo simulation running. No dataset is being written."));return;
    }
    RunDirectory=FPaths::ProjectSavedDir()/TEXT("Runs")/(FDateTime::UtcNow().ToString(TEXT("%Y%m%dT%H%M%S"))+TEXT("_")+FGuid::NewGuid().ToString(EGuidFormats::Digits).Left(8));
    IFileManager::Get().MakeDirectory(*RunDirectory,true);
    TrackFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("tracks.csv"))));
    if(!TrackFile) { SetStatus(TEXT("Cannot create track output.")); return; }
    const FString Header=TEXT("frame,time_s,target_id,class,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,velocity_up_mps,observed_east_m,observed_north_m,observed_up_m\n");
    FTCHARToUTF8 Bytes(*Header); TrackFile->Serialize((void*)Bytes.Get(),Bytes.Length());
    TSharedRef<FJsonObject> Manifest=MakeShared<FJsonObject>();
    RunManifest=Manifest;
    if(WeatherEffects||WeatherConditions)Manifest->SetObjectField(TEXT("weather_v1"),WeatherManifest());
    if(!SaveFleetRecording()||!SaveGroundVehicleProvenance()||!SaveHumanProvenance()||!SaveVesselWakeProvenance()||!SaveCoastalOpticalProvenance()||!SaveSpectralOceanProvenance()||!SaveCloudProvenance()||!SaveFogProvenance()||!SaveStormProvenance()||!SaveUrbanPavingProvenance()||!SaveGroundAlbedoProvenance()) {
        CloseRiderFiles();TrackFile.Reset();FleetPoseFile.Reset();VesselWakeSampleFile.Reset();CloudSampleFile.Reset();StormSampleFile.Reset();ConfigureAtmosphereDataset(false);SetStatus(TEXT("Cannot preserve environment, fleet replay, material provenance or pose output."));
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_RECORDING_PROVENANCE_FAILED"));if(bAutoTest||bVisualTest)FPlatformMisc::RequestExitWithStatus(false,3);return;
    }
    Manifest->SetStringField(TEXT("schema_version"),TEXT("0.1")); Manifest->SetStringField(TEXT("scene"),SceneName); Manifest->SetStringField(TEXT("engine"),FEngineVersion::Current().ToString()); Manifest->SetStringField(TEXT("coordinate_frame"),TEXT("local east,north,up metres; horizontal local tangent approximation"));
    Manifest->SetNumberField(TEXT("latitude"),Latitude); Manifest->SetNumberField(TEXT("longitude"),Longitude); Manifest->SetNumberField(TEXT("seed"),Seed); Manifest->SetNumberField(TEXT("sample_hz"),30); Manifest->SetNumberField(TEXT("duration_s"),DurationS); Manifest->SetNumberField(TEXT("target_count"),TargetCount+FleetTargets.Num()); Manifest->SetNumberField(TEXT("road_target_count"),TargetCount); Manifest->SetNumberField(TEXT("position_noise_sigma_m"),NoiseSigmaM);
    Manifest->SetStringField(TEXT("recording_content"),SceneOnly?TEXT("environment_only"):TEXT("actors_and_environment"));
    Manifest->SetNumberField(TEXT("human_target_count"),Humans.Num());Manifest->SetNumberField(TEXT("rider_vehicle_target_count"),RiderAttachments.Num());Manifest->SetNumberField(TEXT("target_count"),TargetCount+FleetTargets.Num()+Humans.Num()+RiderAttachments.Num());
    Manifest->SetStringField(TEXT("motion_model"),SceneOnly?TEXT("No target motion; environment and camera timeline only"):TargetCount==0?TEXT("Prepared aircraft/ship clips at 120 Hz with cubic Hermite translation and quaternion interpolation; per-actor dynamics, wind and water-forcing provenance retained in fleet_provenance"):FleetTargets.IsEmpty()?TEXT("smooth bidirectional lanes; IDM following; curvature/braking envelope; 120 Hz fixed dynamics; 30 Hz truth"):TEXT("Native road IDM/lane dynamics plus prepared aircraft/ship clips; separate per-actor fleet dynamics and forcing provenance retained"));
    if(!Humans.IsEmpty()&&TargetCount+FleetTargets.Num()==0)Manifest->SetStringField(TEXT("motion_model"),RiderAttachments.IsEmpty()?TEXT("Prepared scene-bound walking/standing landmarks; explicit-clock approximate interpolation. See human_motion for source routes, support checks and limitations."):TEXT("Prepared explicit-clock low-speed motorcycle root track with sampled native road support and fixed-peg rider landmarks attached to actual rendered bike transforms. See rider_attachments and human_motion; no road IDM or two-wheel force model."));
    if(!RiderAttachments.IsEmpty()&&TargetCount+FleetTargets.Num()>0)Manifest->SetStringField(TEXT("motion_model"),Manifest->GetStringField(TEXT("motion_model"))+TEXT("; separate explicitly prepared low-speed motorcycle/rider attachment clips, without traffic interaction, under rider_attachments"));
    Manifest->SetStringField(TEXT("traffic_limitations"),TargetCount==0?TEXT("No road traffic requested. Ships and aircraft retain their separate recorded per-actor dynamics/operating-envelope limitations; no road IDM or junction model applies."):TEXT("Bounded road routes stop at extract/way ends. Junction right-of-way, signals, lane changes and route connectivity are pending. Traffic initializes at rest."));
    if(bLaneTraffic&&TargetCount>0)SaveLaneTrafficProvenance(Manifest);
    if(!RiderAttachments.IsEmpty())Manifest->SetStringField(TEXT("traffic_limitations"),Manifest->GetStringField(TEXT("traffic_limitations"))+TEXT(" Separately prepared motorcycles are explicit low-speed corridor visuals with sampled native ground support and fixed-peg rider attachment, outside ordinary traffic selection/IDM. No interaction/avoidance, balance/tyre dynamics, wheel/steering animation or bicycle pedal articulation is enabled."));
    Manifest->SetNumberField(TEXT("dynamics_hz"),120);
    const bool Detailed=Targets.Num()>0 && Targets[0].bDetailed;
    Manifest->SetStringField(TEXT("vehicle_visual_model"),TargetCount==0?TEXT("none"):GroundVehicleCatalog?TEXT("per_target_ground_catalog"):Detailed?TEXT("cc0_compact_coupe"):TEXT("440x180x150cm_placeholder"));
    if(Detailed) {
        Manifest->SetStringField(TEXT("schema_version"),TEXT("0.3"));
        Manifest->SetStringField(TEXT("vehicle_visual_license"),TEXT("CC0-1.0; Mike Pan / Morgan McGuire Computer Graphics Archive"));
        Manifest->SetStringField(TEXT("vehicle_source_archive_sha256"),TEXT("644d48ad8381c4e1e96be34a9900574b4df08d348e35a3394870e23c3baeffa6"));
        Manifest->SetNumberField(TEXT("vehicle_length_m"),4.4);Manifest->SetNumberField(TEXT("vehicle_width_m"),1.926199097);Manifest->SetNumberField(TEXT("vehicle_height_m"),1.484399339);
        Manifest->SetStringField(TEXT("vehicle_pose_reference"),TEXT("tracks.csv position is the rendered body mesh origin in ENU metres, near ground level. vehicle_poses.csv records the same body origin, ENU quaternion (local X forward Y left Z up), four wheel travel offsets and support gaps. Not geometric bounding centre."));
        Manifest->SetStringField(TEXT("vehicle_pose_file"),TEXT("vehicle_poses.csv"));
        Manifest->SetStringField(TEXT("vehicle_velocity_model"),TEXT("Horizontal native path derivative; vertical C2 body-profile derivative over +/-1cm route distance, multiplied by native speed. Body height/tilt use 0.5m route samples and cubic B-spline interpolation; wheels settle independently on exact asphalt triangles."));
        Manifest->SetStringField(TEXT("vehicle_visual_limitations"),TEXT("Uniform scale to 4.4m; one body; inferred paint/materials; wheel spin from route distance and curvature-based steering clamped to 35 degrees. Quasi-static thin circular tyre support on rendered asphalt; independent local-Z travel limited to +/-12cm. No tyre width/deformation, force dynamics, suspension damping, differential wheel speed, driver, calibrated lights or full body collision clearance validation."));
    }
    if(bConnectedTraffic) {
        Manifest->SetStringField(TEXT("schema_version"),TEXT("0.2"));
        Manifest->SetStringField(TEXT("motion_model"),TEXT("SUMO connected junction simulation; 100 Hz prepared poses with cubic Hermite playback and derived velocities"));
        Manifest->SetStringField(TEXT("traffic_limitations"),TEXT("Inferred lanes and signal timings; synthetic demand; variable visibility lifetimes; road surface alignment and vehicle dynamics require validation"));
        Manifest->SetNumberField(TEXT("dynamics_hz"),100);
        Manifest->SetStringField(TEXT("target_lifetime_model"),TEXT("source_intervals"));
        Manifest->SetObjectField(TEXT("target_intervals"),TrafficManifest->GetObjectField(TEXT("target_intervals")));
        Manifest->SetObjectField(TEXT("traffic_provenance"),TrafficManifest);
        const TSharedPtr<FJsonObject>* Audit=nullptr;bool Passed=false,RoadsPassed=false,SteeringPassed=false;
        if(TrafficManifest->TryGetObjectField(TEXT("kinematic_audit"),Audit))(*Audit)->TryGetBoolField(TEXT("passed"),Passed);
        if(TrafficManifest->TryGetObjectField(TEXT("road_alignment_audit"),Audit))(*Audit)->TryGetBoolField(TEXT("passed"),RoadsPassed);
        if(TrafficManifest->TryGetObjectField(TEXT("steering_audit"),Audit))(*Audit)->TryGetBoolField(TEXT("passed"),SteeringPassed);
        Manifest->SetStringField(TEXT("validation_status"),Passed&&RoadsPassed&&SteeringPassed?TEXT("motion_steering_and_road_envelopes_checked; sensor and vehicle calibration pending"):TEXT("diagnostic_only; physical checks failed or missing"));
        if(IFileManager::Get().Copy(*(RunDirectory/TEXT("traffic.bin")),*TrafficManifest->GetStringField(TEXT("binary_file")))!=COPY_OK) {TrackFile.Reset();SetStatus(TEXT("Cannot preserve prepared traffic in the run folder."));return;}
    }
    Manifest->SetNumberField(TEXT("preview_exposure_s"),ExposureS);Manifest->SetNumberField(TEXT("preview_iso"),CameraIso);Manifest->SetNumberField(TEXT("preview_f_number"),Aperture);
    Manifest->SetStringField(TEXT("environment_utc"),bEnvironmentApplied?EnvironmentUtc.ToIso8601():TEXT("legacy map lighting; no solar date applied"));
    Manifest->SetStringField(TEXT("weather_profile"),bEnvironmentApplied?(WeatherMode==0?TEXT("clear"):WeatherMode==1?TEXT("haze"):TEXT("fog")):TEXT("legacy map atmosphere"));
    Manifest->SetStringField(TEXT("environment_limitations"),TEXT("Astronomical sun/moon directions and phase-dependent broadband moonlight; GPS/UTC-oriented NASA star media, artistic airglow and local/manual skyglow. No global light-pollution propagation, phase-shaped lunar disk, eclipses, spectral calibration or measured cloud extinction. UTC is fixed during a run."));
    if(EnvironmentManifest) Manifest->SetObjectField(TEXT("celestial_lighting"),EnvironmentManifest);
    auto GroundCover=MakeShared<FJsonObject>();
    GroundCover->SetBoolField(TEXT("enabled"),bGrassEnabled && PrimaryGrassInstances!=nullptr);GroundCover->SetBoolField(TEXT("wind_enabled"),bGrassWindEnabled);
    GroundCover->SetStringField(TEXT("geometry_model"),TEXT("terrain_conform_v2: imported per-vertex root attachments, 2 mm embed"));
    GroundCover->SetNumberField(TEXT("height_texture_bytes"),GrassHeightGrid.Num()*sizeof(float));
    GroundCover->SetNumberField(TEXT("wind_amplitude_cm"),bGrassWindEnabled?2:0);GroundCover->SetNumberField(TEXT("cull_end_m"),GrassCullEndM);
    GroundCover->SetNumberField(TEXT("selection_radius_m"),GrassSelectionRadiusM);GroundCover->SetNumberField(TEXT("grid_spacing_m"),.6);
    if(PrimaryGrassInstances&&PrimaryGrassInstances->GetStaticMesh()) {
        GroundCover->SetStringField(TEXT("mesh"),PrimaryGrassInstances->GetStaticMesh()->GetPathName());
        GroundCover->SetBoolField(TEXT("compiled_nanite_data"),PrimaryGrassInstances->GetStaticMesh()->HasValidNaniteData());
        GroundCover->SetBoolField(TEXT("casts_shadow"),PrimaryGrassInstances->CastShadow);
        GroundCover->SetBoolField(TEXT("affects_distance_field_lighting"),PrimaryGrassInstances->bAffectDistanceFieldLighting);
    }
    GroundCover->SetStringField(TEXT("model"),TEXT("Original generic short-grass geometry; fixed ENU grid; mask-weighted blade coverage; triangle-height texture; two-frequency wind with previous-frame WPO"));
    if(GrassFormsProvenance.IsValid()) {
        GroundCover->SetObjectField(TEXT("forms"),GrassFormsProvenance);
        GroundCover->SetStringField(TEXT("model"),TEXT("Spatial functional grass forms; original fine/low/meadow meshes; shared terrain anchors, colour prior and deterministic wind"));
        TArray<TSharedPtr<FJsonValue>> Batches;
        for(int Group=0;Group<GrassBatches.Num();++Group) {
            auto Item=MakeShared<FJsonObject>();Item->SetNumberField(TEXT("form"),Group);
            Item->SetStringField(TEXT("mesh"),GrassBatches[Group]->GetStaticMesh()->GetPathName());
            Batches.Add(MakeShared<FJsonValueObject>(Item));
        }
        GroundCover->SetArrayField(TEXT("batches"),Batches);GroundCover->RemoveField(TEXT("mesh"));
        GroundCover->SetStringField(TEXT("instance_counts_source"),TEXT("grass_initial.json and grass_capture.json batches; camera-local selection occurs after manifest initialization"));
    }
    GroundCover->SetStringField(TEXT("limitations"),TEXT("Inferred grass cover; no measured species, force dynamics, moisture response, collision or calibrated sensor-blur acceptance"));
    const TSharedPtr<FJsonObject> *GrassGround=nullptr,*GrassStyle=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("ground_materials"),GrassGround)&&(*GrassGround)->TryGetObjectField(TEXT("grass_appearance"),GrassStyle))GroundCover->SetObjectField(TEXT("appearance"),*GrassStyle);
    Manifest->SetObjectField(TEXT("ground_cover_runtime"),GroundCover);
    Manifest->SetStringField(TEXT("ground_macro_color_filter"),bGroundSurfaceAwareMacro?TEXT("five_tap_resolved_surface_weighted_v1"):TEXT("legacy_or_unavailable"));
    Manifest->SetStringField(TEXT("imagery_mip_filter"),FParse::Param(FCommandLine::Get(),TEXT("TTLegacyImageryMips"))?TEXT("legacy_single_level"):TEXT("linear_light_box_v1"));
    Manifest->SetBoolField(TEXT("forest_floor_enabled"),bForestFloorActive);
    if(GroundClassManifest.IsValid())Manifest->SetObjectField(TEXT("ground_class_v3"),GroundClassManifest);
    if(CanopyTreesManifest.IsValid())Manifest->SetObjectField(TEXT("canopy_trees_v1"),CanopyTreesManifest);
    if(bForestFloorActive)Manifest->SetObjectField(TEXT("forest_floor"),LoadedScene->GetObjectField(TEXT("ground_materials"))->GetObjectField(TEXT("forest_floor")));
    if(GrassCoverageProvenance.IsValid())GroundCover->SetObjectField(TEXT("coverage"),GrassCoverageProvenance);
    if(ForestGrassProvenance.IsValid())Manifest->SetObjectField(TEXT("forest_grass_runtime"),ForestGrassProvenance);
    if(ShrubProvenance.IsValid()){Manifest->SetObjectField(TEXT("shrub_runtime"),ShrubProvenance);Manifest->SetObjectField(TEXT("inferred_shrubs"),LoadedScene->GetObjectField(TEXT("shrubs")));}
    if(UnderstoryProvenance.IsValid())Manifest->SetObjectField(TEXT("understory_runtime"),UnderstoryProvenance);
    if(LoadedScene->HasField(TEXT("deadwood")))Manifest->SetObjectField(TEXT("inferred_deadwood"),LoadedScene->GetObjectField(TEXT("deadwood")));
    if(VegetationProvenance.IsValid())Manifest->SetObjectField(TEXT("core_tree_runtime"),VegetationProvenance);
    if(ContextVegetationProvenance.IsValid())Manifest->SetObjectField(TEXT("context_tree_runtime"),ContextVegetationProvenance);
    if(WetlandWaterProvenance.IsValid())Manifest->SetObjectField(TEXT("wetland_water_runtime"),WetlandWaterProvenance);
    Manifest->SetBoolField(TEXT("diagnostic_grass_camera_sweep"),bVisualTest&&FParse::Param(FCommandLine::Get(),TEXT("TTGrassSweep")));
    if(bNativeWindActive){auto Wind=MakeShared<FJsonObject>();Wind->SetObjectField(TEXT("provenance"),NativeWindProvenance);Wind->SetNumberField(TEXT("instances"),NativeWindTreeCount);Wind->SetNumberField(TEXT("strength"),TreeWindStrength);Wind->SetNumberField(TEXT("fixed_time_s"),FixedTreeWindTimeS);
        Wind->SetStringField(TEXT("model"),TEXT("UE Dynamic Wind skeletal hierarchy, TruthTracks explicit current/previous shutter time and stable skeleton phase"));
        Wind->SetStringField(TEXT("scope"),TEXT("Experimental core trees only; engine example conifer/broadleaf assets under Unreal terms, not CC0; stock strength is not calibrated m/s; no collision or measured species assignment"));Manifest->SetObjectField(TEXT("native_tree_wind"),Wind);}
    if(LoadedScene->HasField(TEXT("rocks")))Manifest->SetObjectField(TEXT("inferred_rocks"),LoadedScene->GetObjectField(TEXT("rocks")));
    if(LoadedScene->HasField(TEXT("outcrops"))) {
        const auto Outcrops=LoadedScene->GetObjectField(TEXT("outcrops"));Manifest->SetObjectField(TEXT("inferred_outcrops"),Outcrops);
        const bool GroundPalette=Outcrops->GetIntegerField(TEXT("version"))==2&&!FParse::Param(FCommandLine::Get(),TEXT("TTOutcropScanMaterial"));
        Manifest->SetStringField(TEXT("outcrop_appearance"),GroundPalette?
            (bLakeWetFilm?TEXT("M_WetShoreOutcrop: world-space ground palette and inferred lake wetness"):TEXT("M_ShoreOutcrop: world-space ground palette")):
            TEXT("Original scan material with per-instance imagery tint"));
    }
    if(LoadedScene->HasField(TEXT("shore_outcrops"))) {
        Manifest->SetObjectField(TEXT("inferred_shore_outcrops"),LoadedScene->GetObjectField(TEXT("shore_outcrops")));
        Manifest->SetStringField(TEXT("shore_outcrop_appearance"),FParse::Param(FCommandLine::Get(),TEXT("TTShoreScanMaterial"))?TEXT("Original scan material with per-instance imagery tint"):
            bLakeWetFilm?TEXT("M_WetShoreOutcrop: ground world-coordinate CC0 palette with inferred layered lake wetness; original scan geometry, inferred geology; imagery is not calibrated albedo"):
            TEXT("M_ShoreOutcrop: ground world-coordinate CC0 palette and current scene uniforms; original scan geometry, inferred geology; imagery is not calibrated albedo"));
    }
    if(LoadedScene->HasField(TEXT("lake_wetness"))){
        Manifest->SetObjectField(TEXT("inferred_lake_wetness"),LoadedScene->GetObjectField(TEXT("lake_wetness")));Manifest->SetBoolField(TEXT("lake_wet_film_material"),bLakeWetFilm);
        const bool Enabled=bLakeWetFilm&&!FParse::Param(FCommandLine::Get(),TEXT("TTWetFilmOff"));
        Manifest->SetBoolField(TEXT("lake_wetness_enabled"),Enabled);
        Manifest->SetBoolField(TEXT("lake_wetness_coating_enabled"),Enabled&&!FParse::Param(FCommandLine::Get(),TEXT("TTWetCoatOff")));
        Manifest->SetBoolField(TEXT("lake_wetness_dampening_enabled"),Enabled&&!FParse::Param(FCommandLine::Get(),TEXT("TTWetDampOff")));
        Manifest->SetStringField(TEXT("lake_wetness_model"),TEXT("Experimental Substrate water film and empirical pore darkening; independent point-sampled lake levels, actual fragment height and shoreline distance. Not measured moisture, capillary transport, rainfall, evaporation or run-up. Material defaults are appearance priors; optical calibration pending."));
    }

    Manifest->SetStringField(TEXT("preview_blur_model"),TEXT("UE velocity-buffer approximation normalized to 30 FPS; not yet calibrated shutter integration or rolling shutter"));
    Manifest->SetStringField(TEXT("water_model"),RuntimeWaterMaterial?TEXT("Runtime Single Layer Water; two displaced swell modes and eight optical ripple modes on the simulation clock"):TEXT("Authored native Water actor if present; shared two-mode displacement and eight-mode optical ripple material; otherwise no marine water surface"));
    Manifest->SetStringField(TEXT("water_optics_limitations"),TEXT("Original analytic appearance prior, not a measured wind spectrum or calibrated optics. Optical slopes continue across the flat distant mesh; unresolved slope variance broadens roughness. Geometric waves taper at mesh joins. No breaking waves, wakes or force-coupled vessel response."));
    Manifest->SetStringField(TEXT("seabed_appearance"),TEXT("Shared CC0 sand_02 wet-sediment appearance prior on supported coastal bathymetry; no local composition measurement. Blend from 0.20 to 1.50 m below the applied water plane. Independent of aerial water colour. No geometric displacement or elevation changes."));
    Manifest->SetBoolField(TEXT("preview_only_water_surfaces_hidden"),bVisualTest&&FParse::Param(FCommandLine::Get(),TEXT("TTInspectSeabed")));
    Manifest->SetObjectField(TEXT("coastal_water_geometry"),CoastalDetailManifest());
    if(LoadedScene->HasField(TEXT("inland_water"))) {
        TArray<TSharedPtr<FJsonValue>> Lakes;
        for(const auto& Value:LoadedScene->GetObjectField(TEXT("inland_water"))->GetArrayField(TEXT("bodies"))) {
            const auto Body=Value->AsObject();auto Lake=MakeShared<FJsonObject>();
            Lake->SetStringField(TEXT("id"),Body->GetStringField(TEXT("id")));Lake->SetNumberField(TEXT("water_level_local_m"),Body->GetNumberField(TEXT("water_level_local_m")));
            double EstimatedLevel=Body->GetNumberField(TEXT("water_level_local_m")),RenderOffset=0;
            Body->TryGetNumberField(TEXT("estimated_level_local_m"),EstimatedLevel);Body->TryGetNumberField(TEXT("render_surface_offset_m"),RenderOffset);
            Lake->SetNumberField(TEXT("estimated_level_local_m"),EstimatedLevel);Lake->SetNumberField(TEXT("render_surface_offset_m"),RenderOffset);
            const TSharedPtr<FJsonObject>* Optics=nullptr;if(Body->TryGetObjectField(TEXT("optics"),Optics))Lake->SetObjectField(TEXT("optics"),*Optics);
            Lake->SetNumberField(TEXT("water_level_source_datum_m"),Body->GetNumberField(TEXT("water_level_local_m"))+WaterOriginM);Lakes.Add(MakeShared<FJsonValueObject>(Lake));
        }
        Manifest->SetArrayField(TEXT("inland_water_levels"),Lakes);
        Manifest->SetArrayField(TEXT("inland_wind_waves"),LakeWaveAudit);
        Manifest->SetObjectField(TEXT("inland_water_geometry"),LakeDetailManifest());
        const TSharedPtr<FJsonObject>* Reconciliation=nullptr;
        if(LoadedScene->GetObjectField(TEXT("inland_water"))->TryGetObjectField(TEXT("shore_reconciliation"),Reconciliation))Manifest->SetObjectField(TEXT("inland_shore_reconciliation"),*Reconciliation);
        Manifest->SetStringField(TEXT("inland_water_model"),Reconciliation?
            TEXT("Mapped standing water with explicitly inferred near-shore DEM-fill reconciliation; original mapped_regions retained in scene.json. Independent DEM-estimated levels, no tidal offset or invented bathymetry; no currents or vessel coupling."):
            TEXT("Mapped standing-water polygons; independent DEM-estimated levels, no tidal offset. Small procedural waves on the simulation clock; unknown bed excluded, no invented bathymetry, currents or vessel coupling."));
    }
    Manifest->SetStringField(TEXT("bathymetry_model"),LoadedScene->HasField(TEXT("terrain_bathymetry"))?TEXT("Marine bathymetry: prepared offshore elevation layer with source provenance and an inferred coastal transition; see scene.terrain_bathymetry. Any inland basin is described separately."):TEXT("Marine bathymetry: no prepared offshore layer; terrestrial sea fill is not a measured seabed. Any inland basin is described separately."));
    if(LoadedScene->HasField(TEXT("inland_bathymetry"))){
        auto Bed=MakeShared<FJsonObject>(*LoadedScene->GetObjectField(TEXT("inland_bathymetry")));Bed->RemoveField(TEXT("vertex_overrides"));
        Manifest->SetObjectField(TEXT("synthetic_inland_bathymetry"),Bed);
        Manifest->SetStringField(TEXT("inland_water_model"),TEXT("Mapped standing water with independent DEM-estimated surface levels and explicit synthetic basin geometry replacing DEM surface fill. Depths and slopes are unmeasured priors; not for navigation or real-world clearance. Source DEM and applied overrides are retained in scene.json."));
    }
    Manifest->SetObjectField(TEXT("water_level_model"),WaterLevelManifest());
    if(LoadedScene->HasTypedField<EJson::Object>(TEXT("surroundings"))) Manifest->SetObjectField(TEXT("surroundings_provenance"),LoadedScene->GetObjectField(TEXT("surroundings")));
    if(LoadedScene->HasTypedField<EJson::Object>(TEXT("distant_horizon"))) Manifest->SetObjectField(TEXT("horizon_provenance"),LoadedScene->GetObjectField(TEXT("distant_horizon")));
    auto* Cine=Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent());
    Manifest->SetNumberField(TEXT("sensor_width_mm"),Cine->Filmback.SensorWidth);
    Manifest->SetNumberField(TEXT("sensor_height_mm"),Cine->Filmback.SensorHeight);
    Manifest->SetNumberField(TEXT("focal_length_mm"),Cine->CurrentFocalLength);
    Manifest->SetNumberField(TEXT("focus_distance_m"),Cine->FocusSettings.ManualFocusDistance/100);
    auto JsonVector=[](FVector V) {TArray<TSharedPtr<FJsonValue>> A;A.Add(MakeShared<FJsonValueNumber>(V.X));A.Add(MakeShared<FJsonValueNumber>(-V.Y));A.Add(MakeShared<FJsonValueNumber>(V.Z));return A;};
    Manifest->SetArrayField(TEXT("preview_camera_position_enu_m"),JsonVector(OverviewCamera->GetActorLocation()/100));
    Manifest->SetArrayField(TEXT("preview_camera_forward_enu"),JsonVector(OverviewCamera->GetActorForwardVector()));
    Manifest->SetArrayField(TEXT("preview_camera_up_enu"),JsonVector(OverviewCamera->GetActorUpVector()));
    Manifest->SetStringField(TEXT("preview_dof_model"),TEXT("UE cinematic raster DOF; UE 5.8 AccumulationDOF component configured for optional MRQ, not active in these preview captures"));
    Manifest->SetStringField(TEXT("status"),TEXT("recording"));
    Manifest->SetObjectField(TEXT("origin"),LoadedScene->GetObjectField(TEXT("origin")));
    if(LoadedScene->HasTypedField<EJson::Object>(TEXT("source"))) Manifest->SetObjectField(TEXT("source"),LoadedScene->GetObjectField(TEXT("source")));
    if(!SavePedestrianSurfaces(RunDirectory,Manifest)){TrackFile.Reset();SetStatus(TEXT("Cannot preserve pedestrian surface proof."));return;}
    if(BuildingWallAppearance&&!BuildingWallAppearance->Save(RunDirectory,Manifest)){TrackFile.Reset();SetStatus(TEXT("Cannot preserve building wall material proof."));return;}
    if(BuildingRoofSurface&&!BuildingRoofSurface->Save(RunDirectory,Manifest)){TrackFile.Reset();SetStatus(TEXT("Cannot preserve building roof surface proof."));return;}
    if(UrbanTreeSwayState&&!UrbanTreeSwayState->BeginRun(RunDirectory,Manifest,bExportRgb,FixedShrubTimeS)){TrackFile.Reset();SetStatus(TEXT("Cannot preserve urban tree sway proof."));return;}
    FString Json; FJsonSerializer::Serialize(Manifest,TJsonWriterFactory<>::Create(&Json));
    if(!SaveManifestAtomically(Json,RunDirectory) || !FFileHelper::SaveStringToFile(LoadedSceneText,*(RunDirectory/TEXT("scene.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)) {TrackFile.Reset();SetStatus(TEXT("Cannot save run provenance. Recording was not started."));return;}
    if(Detailed) {
        PoseFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("vehicle_poses.csv"))));
        if(!PoseFile){TrackFile.Reset();SetStatus(TEXT("Cannot create vehicle pose output."));return;}
        const FString PoseHeader=TEXT("frame,time_s,target_id,east_m,north_m,up_m,qx,qy,qz,qw,travel_fl_m,travel_fr_m,travel_rr_m,travel_rl_m,gap_fl_m,gap_fr_m,gap_rr_m,gap_rl_m,contact_valid,steer_fl_rad,steer_fr_rad,spin_fl_rad,spin_fr_rad,spin_rr_rad,spin_rl_rad\n");
        FTCHARToUTF8 PoseBytes(*PoseHeader);PoseFile->Serialize((void*)PoseBytes.Get(),PoseBytes.Length());
    }
    if(NativeOcean || RuntimeWaterMesh) {
        WaterLevelFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("water_levels.csv"))));
        if(!WaterLevelFile){TrackFile.Reset();PoseFile.Reset();SetStatus(TEXT("Cannot create water level audit."));return;}
        const bool Navd=WaterLevelManifest()->GetStringField(TEXT("datum")).Replace(TEXT(" "),TEXT("")).Contains(TEXT("NAVD88"));
        const FString WaterHeader=Navd?TEXT("frame,time_s,utc_unix_s,prediction_valid,predicted_navd88_m,applied_navd88_m,readback_navd88_m\n"):TEXT("frame,time_s,utc_unix_s,prediction_valid,predicted_source_datum_m,applied_source_datum_m,readback_source_datum_m\n");
        FTCHARToUTF8 WaterBytes(*WaterHeader);WaterLevelFile->Serialize((void*)WaterBytes.Get(),WaterBytes.Length());
    }
    if(bExportRgb && !InitializeDatasetRecording()) {TrackFile.Reset();PoseFile.Reset();WaterLevelFile.Reset();if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
    ShrubTimeS=ShrubPreviousTimeS=ShrubLastSubmittedTimeS=FixedShrubTimeS>=0?FixedShrubTimeS:0;
    GrassTimeS=GrassPreviousTimeS=FixedGrassTimeS>=0?FixedGrassTimeS:0;
    TreeWindTimeS=TreeWindPreviousTimeS=TreeWindLastSubmittedTimeS=FixedTreeWindTimeS>=0?FixedTreeWindTimeS:0;
    Frame=0; Accumulator=0; bRunning=true; SampleFrame();UpdateVisualTargets(0);SaveVehicleVisualAudit(TEXT("vehicle_initial.json"));SaveGrassAudit(TEXT("grass_initial.json"));SaveBuildingVisualAudit();SaveTreeRootAudit();SaveShrubAudit(); SetStatus(TEXT("Recording to ")+RunDirectory);
}
void ATruthSimulation::SampleFrame() {
    const double T=Frame/30.0;
    if(!bConnectedTraffic && Frame>0) for(int32 Substep=0;Substep<4;++Substep) {truthtraffic::step(TrafficPaths,TrafficVehicles,1.0/120.0,&TrafficStepScratch);RecordDatasetState();}
    if(Frame==0)RecordDatasetState();
    if(!bRecording) {++Frame;return;}
    if(WaterLevelFile) {
        UpdateWater(T);double Prediction=WaterBaseM;const double Utc=EnvironmentUtc.ToUnixTimestamp()+EnvironmentUtc.GetMillisecond()/1000.+T;
        const bool Valid=truthtide::at(TideSamples,Utc,Prediction);
        const FString Line=FString::Printf(TEXT("%d,%.9f,%.6f,%d,%s,%.9f,%.9f\n"),Frame,T,Utc,Valid?1:0,Valid?*FString::Printf(TEXT("%.9f"),Prediction):TEXT(""),AppliedWaterLevelM,ReadWaterLevelM());
        FTCHARToUTF8 Bytes(*Line);WaterLevelFile->Serialize((void*)Bytes.Get(),Bytes.Length());
    }
    auto Normal=[this]() { double U=FMath::Max(double(NoiseRandom.FRand()),1.e-8); return FMath::Sqrt(-2*FMath::Loge(U))*FMath::Cos(2*PI*NoiseRandom.FRand())*NoiseSigmaM; };
    FString Lines,PoseLines,GroundLines;
    for(int32 I=0;I<Targets.Num();++I) {
        truthtraffic::Vec P,V;
        if(bConnectedTraffic) {
            truthclip::Sample Pose;if(!TrafficClip.at(I,T,Pose))continue;
            P=Pose.position;V=Pose.velocity;
        } else {
            if(bLaneTraffic&&TrafficVehicles[I].distance<0)continue; // lanes_v1 trip not inside the scene at this time
            const auto& Vehicle=TrafficVehicles[I];const auto Pose=TrafficPaths[Vehicle.path].at(Vehicle.distance);
            P=Pose.position;P.z+=.96;V=Pose.tangent*Vehicle.speed;
            if(Targets[I].bDetailed) {
                const auto Body=NativeVehiclePose(Vehicle);P=Body.position;
                auto Before=Vehicle,After=Vehicle;Before.distance=FMath::Max(0.,Vehicle.distance-.01);After.distance=FMath::Min(TrafficPaths[Vehicle.path].length(),Vehicle.distance+.01);
                V.z=After.distance>Before.distance?(NativeVehiclePose(After).position.z-NativeVehiclePose(Before).position.z)/(After.distance-Before.distance)*Vehicle.speed:0.;
                const auto Forward=Body.rotation.forward,Up=Body.rotation.up;
                const FQuat Q=FRotationMatrix::MakeFromXZ(FVector(Forward.x,-Forward.y,Forward.z),FVector(Up.x,-Up.y,Up.z)).ToQuat();
                PoseLines+=FString::Printf(TEXT("%d,%.9f,%s,%.9f,%.9f,%.9f,%.12f,%.12f,%.12f,%.12f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%d,%.12f,%.12f"),Frame,T,*Targets[I].Id,P.x,P.y,P.z,-Q.X,Q.Y,-Q.Z,Q.W,Body.travel[0],Body.travel[1],Body.travel[2],Body.travel[3],Body.gap[0],Body.gap[1],Body.gap[2],Body.gap[3],Body.valid?1:0,Body.steering[0],Body.steering[1]);
                for(int32 Wheel=0;Wheel<4;++Wheel)PoseLines+=FString::Printf(TEXT(",%.12f"),FMath::Fmod((Vehicle.distance-Targets[I].InitialDistance)/truthcontact::Radii[Wheel],2*PI));
                PoseLines+=TEXT("\n");
                ++ContactSamples;if(!Body.valid)++InvalidContactSamples;
                for(int32 Wheel=0;Wheel<4;++Wheel){MaxContactGapM=FMath::Max(MaxContactGapM,FMath::Abs(Body.gap[Wheel]));MaxWheelTravelM=FMath::Max(MaxWheelTravelM,FMath::Abs(Body.travel[Wheel]));}
            }else if(Targets[I].bGroundAsset) {
                const auto Body=GroundVehiclePose(Targets[I],Vehicle);P=Body.position;
                auto Before=Vehicle,After=Vehicle;Before.distance=FMath::Max(0.,Vehicle.distance-.01);After.distance=FMath::Min(TrafficPaths[Vehicle.path].length(),Vehicle.distance+.01);
                V.z=After.distance>Before.distance?(GroundVehiclePose(Targets[I],After).position.z-GroundVehiclePose(Targets[I],Before).position.z)/(After.distance-Before.distance)*Vehicle.speed:0.;
                const auto Forward=Body.rotation.forward,Up=Body.rotation.up;
                const FQuat Q=FRotationMatrix::MakeFromXZ(FVector(Forward.x,-Forward.y,Forward.z),FVector(Up.x,-Up.y,Up.z)).ToQuat();
                GroundLines+=FString::Printf(TEXT("%d,%.9f,%s,%s,%.9f,%.9f,%.9f,%.12f,%.12f,%.12f,%.12f,%d,%.9f\n"),Frame,T,*Targets[I].Id,*Targets[I].ModelId,P.x,P.y,P.z,-Q.X,Q.Y,-Q.Z,Q.W,Body.valid?1:0,Body.sampleResidualM);
                if(!Body.valid)++GroundUnsupportedSamples;
            }
        }
        const double E=P.x,N=P.y,U=P.z;
        Lines+=FString::Printf(TEXT("%d,%.9f,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n"),Frame,T,*Targets[I].Id,*Targets[I].VehicleClass,E,N,U,V.x,V.y,V.z,E+Normal(),N+Normal(),U+Normal());
    }
    SampleHumans(T,Lines);
    TruthInfraSampleTracks(this,Frame,T,NoiseSigmaM,Lines);   // infrastructure v2: trains (class train)
    FTCHARToUTF8 Bytes(*Lines); TrackFile->Serialize((void*)Bytes.Get(),Bytes.Length());
    if(PoseFile){FTCHARToUTF8 PoseBytes(*PoseLines);PoseFile->Serialize((void*)PoseBytes.Get(),PoseBytes.Length());}
    if(GroundPoseFile){FTCHARToUTF8 GroundBytes(*GroundLines);GroundPoseFile->Serialize((void*)GroundBytes.Get(),GroundBytes.Length());}
    SampleFleet(T);
    ++Frame;
}
void ATruthSimulation::UpdateVisualTargets(double TimeS) {
    UpdateHumans(TimeS);TruthInfraUpdate(this,TimeS);   // infrastructure v2: trains, crossing gates, turbine rotors
    WaterTimeS=TimeS;UpdateWater(TimeS);UpdateGrass(TimeS);UpdateFleet(TimeS);UpdateNativeWind(TimeS);UpdateShrubs(TimeS);UpdateClouds(TimeS);UpdateWeather(TimeS);
    if(bConnectedTraffic) {
        for(int32 I=0;I<Targets.Num();++I) {
            truthclip::Sample Pose;const bool Active=TrafficClip.at(I,TimeS,Pose);
            Targets[I].Mesh->SetVisibility(Active);if(!Active)continue;
            Targets[I].Mesh->SetWorldLocation(FVector(Pose.position.x*100,-Pose.position.y*100,Pose.position.z*100));
            const double Horizontal=FMath::Sqrt(Pose.velocity.x*Pose.velocity.x+Pose.velocity.y*Pose.velocity.y);
            const double Pitch=Horizontal>.01?FMath::RadiansToDegrees(FMath::Atan2(Pose.velocity.z,Horizontal)):0.;
            Targets[I].Mesh->SetWorldRotation(FRotator(Pitch,-FMath::RadiansToDegrees(Pose.yaw),0));
        }
        return;
    }
    const double Ahead=FMath::Clamp(TimeS-(Frame-1)/30.0,0.0,1.0/30.0);
    auto& Visual=VisualTrafficScratch;
    Visual.assign(TrafficVehicles.begin(),TrafficVehicles.end());
    if(Ahead>0) {
        const int32 Steps=FMath::Max(1,FMath::CeilToInt(Ahead*120));
        for(int32 I=0;I<Steps;++I) truthtraffic::step(TrafficPaths,Visual,Ahead/Steps,&VisualStepScratch);
    }
    ApplyNativeVisuals(Visual);
}
void ATruthSimulation::ApplyNativeVisuals(const std::vector<truthtraffic::Vehicle>& Vehicles) {
    if(bLaneTraffic)UpdateLaneSignals(bDatasetRendering?DatasetTimeS:WaterTimeS);
    for(int32 I=0;I<Targets.Num();++I) {
        if(bLaneTraffic){const bool Active=Vehicles[I].distance>=0;Targets[I].Mesh->SetVisibility(Active,true);if(!Active)continue;}
        const auto& V=Vehicles[I];const auto Pose=TrafficPaths[V.path].at(V.distance);
        FVector P(Pose.position.x*100,-Pose.position.y*100,Pose.position.z*100+96);
        const FVector Direction(Pose.tangent.x,-Pose.tangent.y,Pose.tangent.z);
        FQuat Rotation=Direction.Rotation().Quaternion();
        if(Targets[I].bGroundAsset){
            const auto Body=GroundVehiclePose(Targets[I],V);Targets[I].GroundSupport=Body;
            if(!Body.valid&&bDatasetRendering){
                if(!bDatasetWriteError)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_VEHICLE_SUPPORT_INVALID time=%.9f target=%s path=%d distance=%.3f"),DatasetTimeS,*Targets[I].Id,int32(V.path),V.distance);
                bDatasetWriteError=true;
            }
            P=FVector(Body.position.x*100,-Body.position.y*100,Body.position.z*100);
            Rotation=FRotationMatrix::MakeFromXZ(FVector(Body.rotation.forward.x,-Body.rotation.forward.y,Body.rotation.forward.z),FVector(Body.rotation.up.x,-Body.rotation.up.y,Body.rotation.up.z)).ToQuat();
        }else if(Targets[I].bDetailed){
            const auto Body=NativeVehiclePose(V);Targets[I].ContactPose=Body;
            P=FVector(Body.position.x*100,-Body.position.y*100,Body.position.z*100);
            Rotation=FRotationMatrix::MakeFromXZ(FVector(Body.rotation.forward.x,-Body.rotation.forward.y,Body.rotation.forward.z),FVector(Body.rotation.up.x,-Body.rotation.up.y,Body.rotation.up.z)).ToQuat();
        }
        Targets[I].Mesh->SetWorldLocationAndRotation(P,Rotation);
        UpdateCarWheels(Targets[I],TrafficPaths[V.path],V.distance);
        if(Targets[I].bGroundAsset)UpdateGroundVehicleRig(Targets[I],V); // traffic v2 rows only: wheels + lamps
    }
}
void ATruthSimulation::Tick(float DeltaSeconds) {
    Super::Tick(DeltaSeconds);
    // Remote quit for interactive sessions (tools/quit_demo.py writes Saved/demo_quit.request): an open demo holds the
    // Unreal job lock, and unattended work must be able to close a demo it opened instead of waiting for a person.
    if(!bVisualTest) {
        static double NextQuitCheck=0;const double Now=FPlatformTime::Seconds();
        if(Now>=NextQuitCheck) {
            NextQuitCheck=Now+1.0;const FString Request=FPaths::ProjectSavedDir()/TEXT("demo_quit.request");
            if(IFileManager::Get().FileExists(*Request)){IFileManager::Get().Delete(*Request);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_DEMO_QUIT_REQUEST"));FPlatformMisc::RequestExit(false);}
        }
    }
    if((GoogleTileset||GoogleGeoreference||bGoogleTilesStarting)&&GoogleTilesBlocked())DestroyGoogleTiles(TEXT("capture or Dataset mode"));
    if(bFogOpticalProbePending||bFogSolarProbePending) {
#if WITH_EDITOR
        if(GShaderCompilingManager&&GShaderCompilingManager->IsCompiling())return;
#endif
        if(++FogProbeWarmupFrames<16)return;
        const bool Solar=bFogSolarProbePending;bFogOpticalProbePending=bFogSolarProbePending=false;const bool Passed=Solar?RunFogSolarProbe():RunFogOpticalProbe();
        FPlatformMisc::RequestExitWithStatus(false,Passed?0:3);return;
    }
    if(bDatasetRendering) {
        if(bDatasetRenderPending){bDatasetRenderPending=false;StartDatasetRender();}
        return;
    }
    if(bSceneUnloaded) {  // a Demo-tab scene build is running: no scene to tick, only the loading view and the build
        TickExploreSelfTest(DeltaSeconds);TickExploreBuild(DeltaSeconds);return;
    }
    TickExploreSelfTest(DeltaSeconds);
    TickFlyCamera(DeltaSeconds);
    TickGoogleTiles();
    TickSceneSwitchTest(DeltaSeconds);
    TickGrassSweep();
    TickLakeDetailSweep();
    if(bVisualTest) {
#if WITH_EDITOR
        // Generated materials can start new jobs after map load. Capture a settled state.
        if(GShaderCompilingManager && GShaderCompilingManager->IsCompiling()) {
            VisualElapsed=0;VisualFrameTimesMs.Reset();
        } else
#endif
        VisualElapsed+=DeltaSeconds;
        if(VisualStage>=2 && VisualElapsed>2 && VisualElapsed<8)VisualFrameTimesMs.Add(DeltaSeconds*1000.0);
        if(VisualStage==0 && VisualElapsed>2) { CameraPreset(VisualView); StartRun(); VisualStage=1; }
        if(VisualStage==1 && bRunning) {VisualElapsed=0;VisualStage=2;}
        if(VisualStage==1 && !bRunning && !bPreparing) {FPlatformMisc::RequestExitWithStatus(false,2);return;}
        const bool GrassSweepDone=(!FParse::Param(FCommandLine::Get(),TEXT("TTGrassSweep"))||GrassSweepStep>=40)&&(!FParse::Param(FCommandLine::Get(),TEXT("TTLakeDetailSweep"))||LakeSweepStep>=5);
        if(VisualStage==2 && VisualElapsed>5 && GrassSweepDone) { SaveVehicleVisualAudit(TEXT("vehicle_capture.json"));SaveFleetInspectionAudit();SaveGrassAudit(TEXT("grass_capture.json"));FScreenshotRequest::RequestScreenshot(RunDirectory/TEXT("preview.png"),true,false); VisualStage=3; }
        if(VisualStage>=3 && !FScreenshotRequest::IsScreenshotRequested() && !bRunning && !bPreparing && VisualElapsed>8 && GrassSweepDone) {
            if(FParse::Param(FCommandLine::Get(),TEXT("TTWakeStoppedPreviewTest"))){UpdateWater(0);SaveFleetInspectionAudit(TEXT("fleet_stopped_wake_capture.json"));}
            if(!VisualFrameTimesMs.IsEmpty()) {
                VisualFrameTimesMs.Sort();double Total=0;for(double Ms:VisualFrameTimesMs)Total+=Ms;
                auto Timing=MakeShared<FJsonObject>();Timing->SetNumberField(TEXT("samples"),VisualFrameTimesMs.Num());Timing->SetNumberField(TEXT("mean_ms"),Total/VisualFrameTimesMs.Num());Timing->SetNumberField(TEXT("p50_ms"),VisualFrameTimesMs[VisualFrameTimesMs.Num()/2]);Timing->SetNumberField(TEXT("p95_ms"),VisualFrameTimesMs[FMath::Min(VisualFrameTimesMs.Num()-1,int(VisualFrameTimesMs.Num()*.95))]);Timing->SetNumberField(TEXT("maximum_ms"),VisualFrameTimesMs.Last());Timing->SetStringField(TEXT("scope"),TEXT("Observed game frame intervals, 2-8 seconds after run start, including capture/audits/UI; not isolated GPU timing or flight stress test."));
                FString TimingText;FJsonSerializer::Serialize(Timing,TJsonWriterFactory<>::Create(&TimingText));FFileHelper::SaveStringToFile(TimingText,*(RunDirectory/TEXT("render_frame_timing.json")));
            }
            FPlatformMisc::RequestExit(false);
        }
    }
    if(bPreparing && (PreparationPollElapsed+=DeltaSeconds)>1) {
        PreparationPollElapsed=0;
        FString Text;TSharedPtr<FJsonObject> Status;
        if(FFileHelper::LoadFileToString(Text,*PreparationStatusPath) && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Status) && Status.IsValid()) {
            FString Message;
            if(Status->TryGetStringField(TEXT("message"),Message) && Message!=LastPreparationMessage) {LastPreparationMessage=Message;SetStatus(Message);}
        }
    }
    if(bPreparing && !FPlatformProcess::IsProcRunning(PreparationProcess)) {
        int32 ExitCode=-1; FPlatformProcess::GetProcReturnCode(PreparationProcess,&ExitCode); FPlatformProcess::CloseProc(PreparationProcess); bPreparing=false;
        if(bPreparingExplore) CompleteExplorePreparation(ExitCode);
        else if(bPreparingPeople) CompleteScenePeoplePreparation(ExitCode);
        else if(bPreparingTides) CompleteTidePreparation(ExitCode);
        else if(bPreparingFleet) {
            bPreparingFleet=false;
            if(ExitCode==0&&LoadFleetClip(PreparedScenePath))StartRun(bPendingRecord);
            else {FString Text;TSharedPtr<FJsonObject> Status;if(FFileHelper::LoadFileToString(Text,*PreparationStatusPath)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Status)&&Status)Status->TryGetStringField(TEXT("message"),LastPreparationMessage);
                // Interactive demo: a place without navigable water (e.g. "Ships require a verified bathymetric raster") or
                // without a usable flight envelope must not block the whole run. Drop the ships first, then the aircraft,
                // and start with what is left; the panel fields show the counts actually used. Recordings and tests keep the failure.
                if(!bPendingRecord&&!bAutoTest&&!bVisualTest&&ShipCount+LargeShipCount+AircraftCount>0) {
                    const bool bDropShips=ShipCount+LargeShipCount>0;
                    UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_DEMO_FLEET_FALLBACK dropped=%s ships=%d large_ships=%d aircraft=%d reason=%s"),bDropShips?TEXT("ships"):TEXT("aircraft"),ShipCount,LargeShipCount,AircraftCount,*LastPreparationMessage);
                    if(bDropShips){ShipCount=LargeShipCount=0;ShipFleetModelIds.Empty();if(ShipInput)ShipInput->SetText(FText::FromString(TEXT("0")));if(LargeShipInput)LargeShipInput->SetText(FText::FromString(TEXT("0")));}
                    else {AircraftCount=0;if(AircraftInput)AircraftInput->SetText(FText::FromString(TEXT("0")));}
                    const FString Why=LastPreparationMessage;
                    StartRun(false);
                    if(bRunning)SetStatus(FString::Printf(TEXT("Demo simulation running without %s here (%s)."),bDropShips?TEXT("ships"):TEXT("aircraft"),*Why));
                }
                else {SetStatus(TEXT("Fleet preparation failed: ")+LastPreparationMessage);if(bAutoTest||bVisualTest)FPlatformMisc::RequestExitWithStatus(false,3);}}
        }
        else if(bPreparingTraffic) {
            bPreparingTraffic=false;
            if(ExitCode==0 && LoadTrafficClip(PreparedScenePath)) StartRun(bPendingRecord);
            else {SetStatus(TEXT("Traffic preparation failed. See data/traffic_clips status and SUMO log."));if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);}
        }
        else if(ExitCode==0 && LoadScene(PreparedScenePath)) {
            BuildScene();SceneInput->SetText(FText::FromString(PreparedScenePath));
            if(LoadedScene->HasField(TEXT("raster_profile")) && LoadedScene->GetObjectField(TEXT("raster_profile"))->GetStringField(TEXT("id"))==TEXT("global_baseline") && !LoadedScene->GetObjectField(TEXT("raster_profile"))->HasField(TEXT("regional_imagery")))SetStatus(TEXT("Location ready: global 30 m surface elevation / 10 m satellite baseline. Regional detail remains in development."));
            else {
                const TArray<TSharedPtr<FJsonValue>>* Spacing=nullptr;const TSharedPtr<FJsonObject>* Source=nullptr;bool Capped=false;
                if(TerrainData && TerrainData->TryGetObjectField(TEXT("imagery_source"),Source))(*Source)->TryGetBoolField(TEXT("runtime_resolution_capped"),Capped);
                if(TerrainData && TerrainData->TryGetArrayField(TEXT("imagery_resolution_m"),Spacing) && Spacing->Num()==2)
                    SetStatus(FString::Printf(TEXT("Location ready: imagery sampled at %.2f m/pixel%s. Inferred buildings and trees."),FMath::Max((*Spacing)[0]->AsNumber(),(*Spacing)[1]->AsNumber()),Capped?TEXT(" (display limit; native source is finer)"):TEXT("")));
                else SetStatus(TEXT("Location ready: open terrain and imagery, inferred buildings and trees. See scene metadata for source resolution."));
            }
            if(LoadedScene->HasField(TEXT("building_wall_appearance")))SetStatus((StatusLabel?StatusLabel->GetText().ToString():FString(TEXT("Location ready.")))+TEXT(" Detailed buildings prepared."));
            if(bPreparePedestrianSurfaces){const TSharedPtr<FJsonObject>* Paths=nullptr,*Checked=nullptr;FString Message;
                if(LoadedScene->TryGetObjectField(TEXT("pedestrian_surfaces"),Paths))Message=FString::Printf(TEXT("Prepared %.0f mapped footways for runtime terrain."),(*Paths)->GetNumberField(TEXT("ways")));
                else if(LoadedScene->TryGetObjectField(TEXT("pedestrian_surface_preparation"),Checked))(*Checked)->TryGetStringField(TEXT("message"),Message);
                if(!Message.IsEmpty())SetStatus((StatusLabel?StatusLabel->GetText().ToString():FString(TEXT("Location ready.")))+TEXT(" ")+Message);}
            if(bPrepareGroundAlbedo&&LoadedScene->HasField(TEXT("ground_albedo")))SetStatus((StatusLabel?StatusLabel->GetText().ToString():FString(TEXT("Location ready.")))+TEXT(" Natural ground shading prepared."));
            const TSharedPtr<FJsonObject>* CanopyStatus=nullptr;FString CanopyMessage;
            if(LoadedScene->TryGetObjectField(TEXT("urban_canopy_preparation"),CanopyStatus)&&(*CanopyStatus)->TryGetStringField(TEXT("message"),CanopyMessage))SetStatus((StatusLabel?StatusLabel->GetText().ToString():FString(TEXT("Location ready.")))+TEXT(" ")+CanopyMessage);
        }
        else SetStatus(TEXT("Location preparation failed. See data/preparation for the provider error. Existing scene retained."));
    }
    if(!bRecording&&bRunning&&!FleetTargets.IsEmpty()&&!FleetMatches()){FinishRun();SetStatus(TEXT("Fleet stopped because its time or water settings changed. Start again to prepare matching motion."));}
    if(!bRunning) {WaterTimeS+=DeltaSeconds;UpdateWater(WaterTimeS);UpdateGrass(WaterTimeS);UpdateNativeWind(WaterTimeS);UpdateShrubs(WaterTimeS);UpdateClouds(WaterTimeS);UpdateWeather(WaterTimeS);return;}
    Accumulator+=DatasetRecordAdvance(DeltaSeconds);   // -TTFastRecord: dataset recordings step faster than real time (TruthDatasetSession.cpp)
    while(Accumulator>=1.0/30.0 && bRunning) {
        Accumulator-=1.0/30.0;
        const bool DemoEnd=!bRecording&&((bConnectedTraffic&&Frame/30.0>=ClipDurationS)||((!FleetTargets.IsEmpty()||(bUiPeopleOverride&&ScenePeopleCount>0))&&Frame/30.0>=DurationS));
        // Interactive demo: loop from the start instead of stopping, and before prepared lane traffic runs out of schedule
        // (-TTNoDemoLoop keeps the old stop). Scripted / audit runs (-TTTest) keep their fixed end.
        const bool DemoLoop=!bRecording&&!bAutoTest&&!FParse::Param(FCommandLine::Get(),TEXT("TTNoDemoLoop"));
        if(DemoLoop&&(DemoEnd||(bLaneTraffic&&TargetCount>0&&LaneTrafficDurationS>1&&Frame/30.0>=LaneTrafficDurationS))) {
            FinishRun();StartRun(false);
            if(bRunning)SetStatus(TEXT("Demo simulation looping."));
            break;
        }
        if((bRecording && Frame/30.0>=DurationS)||DemoEnd) FinishRun(); else SampleFrame();
    }
    // Render continuous motion between fixed-rate truth samples. Velocity-buffer
    // blur must not alternate between stationary and jumped 30 Hz transforms.
    UpdateVisualTargets(bRecording?FMath::Min(DurationS,(Frame-1)/30.0+Accumulator):(Frame-1)/30.0+Accumulator);
}
void ATruthSimulation::FinishRun() {
    if(!bRunning) return;
    if(!bRecording) {
        bRunning=false;SetStatus(TEXT("Demo simulation stopped."));
        if(FParse::Param(FCommandLine::Get(),TEXT("TTScenePeopleUIAudit"))&&FParse::Param(FCommandLine::Get(),TEXT("TTUiPeopleDemo"))) {
            bool Passed=ScenePeopleUiAuditProof&&Humans.Num()==ScenePeopleCount&&!bDatasetWriteError&&Frame>=FMath::CeilToInt(DurationS*30-1e-8);
            if(ScenePeopleUiAuditProof){ScenePeopleUiAuditProof->SetBoolField(TEXT("passed"),Passed);ScenePeopleUiAuditProof->SetStringField(TEXT("phase"),TEXT("demo_finished"));ScenePeopleUiAuditProof->SetNumberField(TEXT("demo_frames"),Frame);FString Text;const bool Saved=FJsonSerializer::Serialize(ScenePeopleUiAuditProof.ToSharedRef(),TJsonWriterFactory<>::Create(&Text))&&FFileHelper::SaveStringToFile(Text,*ScenePeopleUiAuditPath,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);Passed&=Saved;}
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PEOPLE_UI_DEMO_FINISHED passed=%d frames=%d people=%d"),Passed?1:0,Frame,Humans.Num());
            if(!bEndingPlay)FPlatformMisc::RequestExitWithStatus(false,Passed?0:3);
        }
        return;
    }
    bRunning=false; TrackFile->Flush(); bool Failed=TrackFile->IsError(); TrackFile.Reset();
    if(PoseFile){PoseFile->Flush();Failed=Failed||PoseFile->IsError();PoseFile.Reset();}
    if(GroundPoseFile){GroundPoseFile->Flush();Failed=Failed||GroundPoseFile->IsError()||GroundUnsupportedSamples>0;GroundPoseFile.Reset();if(RunManifest)RunManifest->SetNumberField(TEXT("ground_unsupported_samples"),GroundUnsupportedSamples);}
    if(HumanPoseFile){HumanPoseFile->Flush();Failed=Failed||HumanPoseFile->IsError();HumanPoseFile.Reset();}
    if(RiderPoseFile){RiderPoseFile->Flush();Failed|=RiderPoseFile->IsError();RiderPoseFile.Reset();}
    if(FleetPoseFile){FleetPoseFile->Flush();Failed=Failed||FleetPoseFile->IsError();FleetPoseFile.Reset();}
    if(WaterLevelFile){WaterLevelFile->Flush();Failed=Failed||WaterLevelFile->IsError();WaterLevelFile.Reset();}
    if(ContactSamples>0){
        auto Audit=MakeShared<FJsonObject>();Audit->SetNumberField(TEXT("samples"),ContactSamples);Audit->SetNumberField(TEXT("invalid_samples"),InvalidContactSamples);
        Audit->SetNumberField(TEXT("max_abs_gap_m"),MaxContactGapM);Audit->SetNumberField(TEXT("max_abs_wheel_travel_m"),MaxWheelTravelM);Audit->SetBoolField(TEXT("passed"),InvalidContactSamples==0);
        RunManifest->SetObjectField(TEXT("wheel_support_audit"),Audit);
        RunManifest->SetStringField(TEXT("validation_status"),InvalidContactSamples==0?TEXT("quasi_static_wheel_support_checked; tyre dynamics, collision clearance and sensors uncalibrated"):TEXT("diagnostic_only; missing road support or wheel travel limit exceeded"));
    }
    const bool Complete=Frame>=FMath::CeilToInt(DurationS*30-1.e-8);
    const bool ImagesPending=bExportRgb&&FinishDatasetRecording(Complete&&!bEndingPlay,Failed);
    if(bEndingPlay&&bExportRgb){bDatasetCancelled=true;if(RunManifest->HasTypedField<EJson::Object>(TEXT("image_export")))RunManifest->GetObjectField(TEXT("image_export"))->SetStringField(TEXT("status"),TEXT("cancelled_on_world_teardown"));}
    if(!ImagesPending){CloudSampleFile.Reset();CloseRiderFiles();ConfigureAtmosphereDataset(false);}
    Failed|=bDatasetWriteError;
    RunManifest->SetStringField(TEXT("status"),Failed?TEXT("write_error"):(bEndingPlay&&bExportRgb)?TEXT("image_render_cancelled"):ImagesPending?TEXT("rendering_images"):Complete?TEXT("complete"):TEXT("partial"));
    RunManifest->SetNumberField(TEXT("actual_frames"),Frame);
    if(!bConnectedTraffic && (!Targets.IsEmpty()||!FleetTargets.IsEmpty()||!Humans.IsEmpty()))RunManifest->SetNumberField(TEXT("actual_samples_per_target"),Frame);
    RunManifest->SetNumberField(TEXT("last_sample_time_s"),Frame>0?(Frame-1)/30.0:0);
    FString Json; FJsonSerializer::Serialize(RunManifest.ToSharedRef(),TJsonWriterFactory<>::Create(&Json));
    const bool ManifestSaved=SaveManifestAtomically(Json,RunDirectory);
    SetStatus(FString::Printf(TEXT("%s: %d %s. %s"),(Failed||!ManifestSaved)?TEXT("WRITE ERROR"):Complete?TEXT("Saved complete run"):TEXT("Saved partial run"),Frame,Targets.IsEmpty()&&FleetTargets.IsEmpty()&&Humans.IsEmpty()?TEXT("environment timeline frames"):bConnectedTraffic?TEXT("frames with variable target lifetimes"):TEXT("samples per target"),*RunDirectory));
    if(!Failed && ManifestSaved && InvalidContactSamples>0) SetStatus(FString::Printf(TEXT("Saved diagnostic run: %lld vehicle poses failed wheel support. See wheel_support_audit and vehicle_poses.csv in %s"),InvalidContactSamples,*RunDirectory));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_RUN_FINISHED complete=%d write_error=%d frames=%d targets=%d output=%s"),Complete,Failed||!ManifestSaved,Frame,Targets.Num(),*RunDirectory);
    if(bAutoTest&&!ImagesPending&&!bEndingPlay) FPlatformMisc::RequestExitWithStatus(false,(Failed||!ManifestSaved||!Complete||bDatasetWriteError)?3:0);
}
void ATruthSimulation::EndPlay(const EEndPlayReason::Type Reason) {
    bEndingPlay=true;
    DestroyGoogleTiles(TEXT("end play"));
    if(GoogleTilesOverlay && GEngine && GEngine->GameViewport) GEngine->GameViewport->RemoveViewportWidgetContent(GoogleTilesOverlay.ToSharedRef());
    if(LakeDetailCancel)LakeDetailCancel->store(true);
    if(bRunning) FinishRun();
    if(bDatasetRendering) CancelDatasetRender();
    ConfigureAtmosphereDataset(false);CloudSampleFile.Reset();StormSampleFile.Reset();
    HumanRenderSampleFile.Reset();CloseRiderFiles();
    if(Panel && GEngine && GEngine->GameViewport) GEngine->GameViewport->RemoveViewportWidgetContent(Panel.ToSharedRef());
    if(ExploreOverlay && GEngine && GEngine->GameViewport) GEngine->GameViewport->RemoveViewportWidgetContent(ExploreOverlay.ToSharedRef());
    if(bPreparingExplore&&PreparationProcess.IsValid()&&FPlatformProcess::IsProcRunning(PreparationProcess))FPlatformProcess::TerminateProc(PreparationProcess,true);
    if(bPreparingPeople&&PreparationProcess.IsValid()&&FPlatformProcess::IsProcRunning(PreparationProcess))FPlatformProcess::TerminateProc(PreparationProcess,true);
    if(PreparationProcess.IsValid()) FPlatformProcess::CloseProc(PreparationProcess);
    Super::EndPlay(Reason);
}
void ATruthSimulation::SetStatus(const FString& Message) {
    UE_LOG(LogTemp,Display,TEXT("TruthTracks: %s"),*Message);
    if(StatusLabel) StatusLabel->SetText(FText::FromString(Message));
}

void ATruthSimulation::PrepareLocation() {
    if(bPreparing || bRunning) { SetStatus(TEXT("Stop the active run or wait for preparation to finish.")); return; }
    if(bPreparePedestrianSurfaces&&bNativeTerrainActive){SetStatus(TEXT("Mapped footways currently require the runtime scene map. Open a runtime scene before preparing this option; native Landscape is unsupported."));return;}
    if(bPrepareGroundAlbedo&&bNativeTerrainActive){SetStatus(TEXT("Natural ground shading currently requires runtime terrain. Open a runtime scene before preparing this option."));return;}
    double Lat=0,Lon=0,Radius=0,ContextKm=0,HorizonKm=0,FeatureKm=0,TreeSpacing=12;
    if(!LexTryParseString(Lat,*LatitudeInput->GetText().ToString()) || !LexTryParseString(Lon,*LongitudeInput->GetText().ToString()) || !LexTryParseString(Radius,*RadiusInput->GetText().ToString()) || !FMath::IsFinite(Lat) || !FMath::IsFinite(Lon) || !FMath::IsFinite(Radius) || FMath::Abs(Lat)>85 || FMath::Abs(Lon)>180 || Radius<50 || Radius>795) { SetStatus(TEXT("Enter valid decimal coordinates and a radius between 50 and 795 metres.")); return; }
    // Same full build as Explore "Update scene here" / typed coordinates (tools/demo_location_v1.py: location, V3 classes,
    // ports, lanes + traffic, street ground / furniture, infrastructure, crowd, wildlife, far ring) at the Scene tab radius.
    // -TTLegacyPrepareLocation keeps the old location-only build with the advanced Scene tab options below.
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTLegacyPrepareLocation"))){StartExploreBuild(false,false,Lat,Lon);return;}
    if(!ContextRadiusInput||!LexTryParseString(ContextKm,*ContextRadiusInput->GetText().ToString())||!FMath::IsFinite(ContextKm)||(ContextKm!=0&&(ContextKm<2||ContextKm>20))){SetStatus(TEXT("Distant scenery radius must be 0 (off), or between 2 and 20 kilometres."));return;}
    if(!HorizonRadiusInput||!LexTryParseString(HorizonKm,*HorizonRadiusInput->GetText().ToString())||!FMath::IsFinite(HorizonKm)||(HorizonKm!=0&&(HorizonKm<20||HorizonKm>150))){SetStatus(TEXT("Skyline radius must be 0 (off), or between 20 and 150 kilometres."));return;}
    if(HorizonKm>0&&(ContextKm==0||HorizonKm<ContextKm+2)){SetStatus(TEXT("Enable nearby scenery and keep the skyline at least 2 km beyond it."));return;}
    if(!FeatureRadiusInput||!LexTryParseString(FeatureKm,*FeatureRadiusInput->GetText().ToString())||!FMath::IsFinite(FeatureKm)||(FeatureKm!=0&&(FeatureKm<1||FeatureKm>5))){SetStatus(TEXT("Surrounding buildings/trees radius must be 0 (off), or 1–5 kilometres."));return;}
    if(!TreeSpacingInput||!LexTryParseString(TreeSpacing,*TreeSpacingInput->GetText().ToString())||!FMath::IsFinite(TreeSpacing)||TreeSpacing<8||TreeSpacing>30){SetStatus(TEXT("Surrounding tree spacing must be between 8 and 30 metres."));return;}
    if(ContextKm==0)FeatureKm=0;
    if(FeatureKm>0&&FeatureKm>ContextKm-.1){SetStatus(TEXT("Keep surrounding buildings/trees at least 0.1 km inside the distant terrain radius."));return;}
    FString Name=FString::Printf(TEXT("location_%0.5f_%0.5f_%d_c%d_f%d_t%d"),Lat,Lon,FMath::RoundToInt(Radius),FMath::RoundToInt(ContextKm*1000),FMath::RoundToInt(FeatureKm*1000),FMath::RoundToInt(TreeSpacing*1000)); Name.ReplaceInline(TEXT("."),TEXT("_")); Name.ReplaceInline(TEXT("-"),TEXT("m"));
    Name+=FString::Printf(TEXT("_lb%d_wb%d"),bPrepareGeneratedLakebeds,bPrepareWetBanks);
    Name+=FString::Printf(TEXT("_h%d"),FMath::RoundToInt(HorizonKm*1000));
    if(bPreparePedestrianSurfaces)Name+=TEXT("_ps1");
    if(bPrepareGroundAlbedo)Name+=TEXT("_ga1");
    if(bPrepareUrbanCanopy)Name+=TEXT("_uc1");
    if(bPrepareDetailedBuildings)Name+=TEXT("_db2");
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    const FString Args=FString::Printf(TEXT("\"%s\" --name %s --latitude %.8f --longitude %.8f --radius %.1f --context-radius-km %.3f --horizon-radius-km %.3f --feature-radius-km %.3f --tree-spacing %.3f --utc %s%s%s%s%s%s%s"),*(Root/TEXT("tools/prepare_location.py")),*Name,Lat,Lon,Radius,ContextKm,HorizonKm,FeatureKm,TreeSpacing,*EnvironmentUtc.ToIso8601(),bPrepareGeneratedLakebeds?TEXT(" --generated-lakebeds"):TEXT(""),bPrepareWetBanks?TEXT(" --wet-banks"):TEXT(""),bPrepareUrbanCanopy?TEXT(" --urban-canopy"):TEXT(""),bPrepareDetailedBuildings?TEXT(" --building-diversity --wall-appearance --roof-appearance"):TEXT(""),bPreparePedestrianSurfaces?TEXT(" --pedestrian-surfaces"):TEXT(""),bPrepareGroundAlbedo?TEXT(" --ground-albedo"):TEXT(""));
    FString Python=FPlatformMisc::GetEnvironmentVariable(TEXT("TRUTHTRACKS_PYTHON")); if(Python.IsEmpty()) Python=Root/TEXT(".venv/Scripts/python.exe");
    PreparationProcess=FPlatformProcess::CreateProc(*Python,*Args,false,true,true,nullptr,0,*Root,nullptr);
    if(!PreparationProcess.IsValid()) { SetStatus(TEXT("Python could not start. Set TRUTHTRACKS_PYTHON to your Python executable.")); return; }
    PreparedScenePath=Root/TEXT("data/scenes")/(Name+TEXT(".json")); bPreparing=true;
    PreparationStatusPath=Root/TEXT("data/preparation")/(Name+TEXT(".status.json"));LastPreparationMessage.Empty();PreparationPollElapsed=0;
    SetStatus(TEXT("Preparing location from OpenStreetMap and open terrain/imagery providers. Source checks and downloads may take several minutes…"));
}
void ATruthSimulation::UpdateFleetInspectionCamera() {
    if(!OverviewCamera||!FleetTargets.IsValidIndex(FleetInspectionIndex)||bFlyCamera||bDatasetRendering||(bRunning&&bRecording&&!bVisualTest))return;
    const auto* Root=FleetTargets[FleetInspectionIndex].Root;const FVector LookAt=Root->GetComponentLocation();
    const FVector Location=LookAt+Root->GetComponentQuat().RotateVector(FleetInspectionOffset);
    OverviewCamera->SetActorLocationAndRotation(Location,(LookAt-Location).Rotation());
}
void ATruthSimulation::SaveFleetInspectionAudit(const FString& Name) const {
    if(!OverviewCamera||!FleetTargets.IsValidIndex(FleetInspectionIndex))return;
    const auto& Target=FleetTargets[FleetInspectionIndex];const FVector Position=Target.Root->GetComponentLocation(),Camera=OverviewCamera->GetActorLocation();
    FVector2D Pixel;int32 Width=0,Height=0;bool Projected=false;
    if(auto* PC=GetWorld()->GetFirstPlayerController()){PC->GetViewportSize(Width,Height);Projected=PC->ProjectWorldLocationToScreen(Position,Pixel);}
    auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("id"),Target.Id);Proof->SetStringField(TEXT("model_id"),Target.ModelId);
    Proof->SetBoolField(TEXT("projected"),Projected);Proof->SetBoolField(TEXT("inside_viewport"),Projected&&Pixel.X>=0&&Pixel.Y>=0&&Pixel.X<Width&&Pixel.Y<Height);
    Proof->SetArrayField(TEXT("pixel"),{MakeShared<FJsonValueNumber>(Pixel.X),MakeShared<FJsonValueNumber>(Pixel.Y)});
    Proof->SetArrayField(TEXT("viewport"),{MakeShared<FJsonValueNumber>(Width),MakeShared<FJsonValueNumber>(Height)});
    Proof->SetNumberField(TEXT("look_alignment_error"),FMath::Abs(1-FVector::DotProduct(OverviewCamera->GetActorForwardVector(),(Position-Camera).GetSafeNormal())));
    truthfleet::Sample Initial;if(FleetClip.at(FleetInspectionIndex,0,Initial))Proof->SetNumberField(TEXT("displacement_from_initial_m"),(Position/100-FVector(Initial.position.x,-Initial.position.y,Initial.position.z)).Length());
    Proof->SetStringField(TEXT("scope"),TEXT("Actual preview camera and current fleet component projection; independent of dataset camera paths."));
    if(Target.Class==TEXT("ship")) {
        int32 Slot=0;for(int32 I=0;I<FleetInspectionIndex;++I)if(FleetTargets[I].Class==TEXT("ship"))++Slot;
        TArray<TSharedPtr<FJsonValue>> Wakes;
        for(const auto& Entry:GetVesselWakeMaterials()) {
            FLinearColor Pose(0,0,0,0);float Count=0;
            if(!Entry.Value->GetScalarParameterValue(FMaterialParameterInfo(TEXT("WakeCount")),Count)||!Entry.Value->GetVectorParameterValue(FMaterialParameterInfo(FName(*FString::Printf(TEXT("WakePose%d"),Slot))),Pose))continue;
            auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("material_id"),Entry.Key);Item->SetNumberField(TEXT("source_count"),Count);
            Item->SetNumberField(TEXT("source_to_current_body_error_m"),FVector2D(Pose.R-Position.X/100,Pose.G-Position.Y/100).Length());Wakes.Add(MakeShared<FJsonValueObject>(Item));
        }
        Proof->SetArrayField(TEXT("wake_materials"),Wakes);
    }
    FString Text;if(FJsonSerializer::Serialize(Proof,TJsonWriterFactory<>::Create(&Text)))FFileHelper::SaveStringToFile(Text,*(RunDirectory/Name));
}
void ATruthSimulation::CameraPreset(int32 Mode) {
    if((bRunning&&bRecording&&!bVisualTest)||bDatasetRendering){SetStatus(TEXT("Stop recording before changing the preview camera."));return;}
    FleetInspectionIndex=INDEX_NONE;
    if(!OverviewCamera) return;
    FVector Location,LookAt(0,0,TerrainHeight(0,0));
    if((bVisualTest||bDatasetTest) && FParse::Param(FCommandLine::Get(),TEXT("TTCustomCamera"))) {
        double E,N,U,LE,LN,LU;
        if(!FParse::Value(FCommandLine::Get(),TEXT("TTCameraE="),E) || !FParse::Value(FCommandLine::Get(),TEXT("TTCameraN="),N) || !FParse::Value(FCommandLine::Get(),TEXT("TTCameraU="),U)
            || !FParse::Value(FCommandLine::Get(),TEXT("TTLookE="),LE) || !FParse::Value(FCommandLine::Get(),TEXT("TTLookN="),LN) || !FParse::Value(FCommandLine::Get(),TEXT("TTLookU="),LU)
            || !FMath::IsFinite(E) || !FMath::IsFinite(N) || !FMath::IsFinite(U) || !FMath::IsFinite(LE) || !FMath::IsFinite(LN) || !FMath::IsFinite(LU)) {
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INVALID_INSPECTION_CAMERA"));return;
        }
        Location=FVector(E,-N,U)*100.;LookAt=FVector(LE,-LN,LU)*100.;
        if(Location.Equals(LookAt,.001)) {UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INVALID_INSPECTION_CAMERA"));return;}
    }
    else if(Mode==12||Mode==13) {
        const FString Class=Mode==12?TEXT("ship"):TEXT("aircraft");int32 Index=INDEX_NONE;
        for(int32 I=0;I<FleetTargets.Num();++I)if(FleetTargets[I].Class==Class){Index=I;break;}
        if(Index==INDEX_NONE){SetStatus(TEXT("Start a run containing the requested fleet class first."));return;}
        auto* Mesh=FleetTargets[Index].Root;LookAt=Mesh->GetComponentLocation();
        const auto Actor=FleetManifest->GetArrayField(TEXT("actors"))[Index]->AsObject();
        const double Size=FMath::Max(Actor->GetNumberField(TEXT("length_m")),Actor->GetNumberField(TEXT("beam_m")));
        FleetInspectionOffset=FVector(Size*115,Size*110,Size*65);
        Location=LookAt+Mesh->GetComponentQuat().RotateVector(FleetInspectionOffset);
        if(!bDatasetTest&&(!(bRunning&&bRecording)||bVisualTest))FleetInspectionIndex=Index;
    }
    else if(Mode==19 && LoadedScene->HasField(TEXT("shrubs"))) {
        const auto Layer=LoadedScene->GetObjectField(TEXT("shrubs"));
        if(!Layer->HasField(TEXT("inspection"))){SetStatus(TEXT("No supported shrub patch is available."));return;}
        const auto Inspection=Layer->GetObjectField(TEXT("inspection"));
        const auto& P=Inspection->GetArrayField(TEXT("camera_enu_m"));const auto& Q=Inspection->GetArrayField(TEXT("look_at_enu_m"));
        Location=FVector(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,P[2]->AsNumber()*100);
        LookAt=FVector(Q[0]->AsNumber()*100,-Q[1]->AsNumber()*100,Q[2]->AsNumber()*100);
    }
    else if((Mode==18||Mode==20) && LoadedScene->HasField(Mode==20?TEXT("shore_outcrops"):TEXT("outcrops"))) {
        const TSharedPtr<FJsonObject>* Inspect=nullptr;if(!LoadedScene->GetObjectField(Mode==20?TEXT("shore_outcrops"):TEXT("outcrops"))->TryGetObjectField(TEXT("inspection"),Inspect)){SetStatus(TEXT("No supported rock-outcrop inspection point."));return;}
        const auto& C=(*Inspect)->GetArrayField(TEXT("camera_enu_m"));const auto& L=(*Inspect)->GetArrayField(TEXT("look_at_enu_m"));
        Location=FVector(C[0]->AsNumber()*100,-C[1]->AsNumber()*100,C[2]->AsNumber()*100);LookAt=FVector(L[0]->AsNumber()*100,-L[1]->AsNumber()*100,L[2]->AsNumber()*100);
    }
    else if(Mode==17 && LoadedScene->HasField(TEXT("rocks"))) {
        const TSharedPtr<FJsonObject>* Inspect=nullptr;if(!LoadedScene->GetObjectField(TEXT("rocks"))->TryGetObjectField(TEXT("inspection"),Inspect)){SetStatus(TEXT("No supported rock-detail inspection point."));return;}
        const auto& C=(*Inspect)->GetArrayField(TEXT("camera_enu_m"));const auto& L=(*Inspect)->GetArrayField(TEXT("look_at_enu_m"));
        Location=FVector(C[0]->AsNumber(),-C[1]->AsNumber(),C[2]->AsNumber())*100;LookAt=FVector(L[0]->AsNumber(),-L[1]->AsNumber(),L[2]->AsNumber())*100;
    }
    else if(Mode==16 && LoadedScene->HasField(TEXT("inland_water"))) {
        const TSharedPtr<FJsonObject>* Inspect=nullptr;
        for(const auto& Value:LoadedScene->GetObjectField(TEXT("inland_water"))->GetArrayField(TEXT("bodies")))if(Value->AsObject()->TryGetObjectField(TEXT("inspection"),Inspect))break;
        if(!Inspect){SetStatus(TEXT("No supported lake-shore inspection point in this scene."));return;}
        const auto& C=(*Inspect)->GetArrayField(TEXT("camera_enu_m"));const auto& L=(*Inspect)->GetArrayField(TEXT("look_at_enu_m"));
        Location=FVector(C[0]->AsNumber(),-C[1]->AsNumber(),C[2]->AsNumber())*100;LookAt=FVector(L[0]->AsNumber(),-L[1]->AsNumber(),L[2]->AsNumber())*100;
    }
    else if(Mode==7 && !Targets.IsEmpty()) {
        const auto* Car=Targets[0].Mesh;FVector Origin=Car->GetComponentLocation(),Forward=Car->GetForwardVector();
        if(bVisualTest && !bConnectedTraffic) {
            auto Future=TrafficVehicles;std::vector<truthtraffic::Vehicle> Before;
            for(int32 Step=0;Step<600;++Step) truthtraffic::step(TrafficPaths,Future,1./120.,&Before);
            const auto Pose=TrafficPaths[Future[0].path].at(Future[0].distance);
            Origin=FVector(Pose.position.x*100,-Pose.position.y*100,Pose.position.z*100+4);
            Forward=FVector(Pose.tangent.x,-Pose.tangent.y,Pose.tangent.z).GetSafeNormal();
        }
        const FVector Right(-Forward.Y,Forward.X,0);
        LookAt=Origin+FVector(0,0,70);
        Location=Origin+Forward*650+Right*500+FVector(0,0,250);
    }
    else if(Mode==0 && !Routes.IsEmpty()) { FVector Direction; Location=PositionAt(Routes[0],Routes[0].LengthCm*.25,Direction)+FVector(0,0,180); LookAt=Location+Direction*5000; }
    else if(Mode==3 && !StreetLights.IsEmpty()) {
        // Inspect the mapped fixture nearest the scene origin. This is a
        // general location-independent viewpoint, not a hand-authored city shot.
        const auto& Fixtures=LoadedScene->GetObjectField(TEXT("street_lighting"))->GetArrayField(TEXT("fixtures"));
        TSharedPtr<FJsonObject> Nearest;double Distance=MAX_dbl;
        for(const auto& V:Fixtures) {const auto O=V->AsObject();const auto& P=O->GetArrayField(TEXT("position"));const double D=FMath::Square(P[0]->AsNumber())+FMath::Square(P[1]->AsNumber());if(D<Distance){Distance=D;Nearest=O;}}
        const auto& P=Nearest->GetArrayField(TEXT("position"));const auto& D=Nearest->GetArrayField(TEXT("arm_direction_enu"));
        FVector Base(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,0);Base.Z=TerrainHeight(Base.X,Base.Y);
        FVector Across(D[0]->AsNumber(),-D[1]->AsNumber(),0);Across=Across.GetSafeNormal();if(Across.IsNearlyZero()) Across=FVector::ForwardVector;
        const FVector Along(-Across.Y,Across.X,0);
        Location=Base+Across*400-Along*1500;Location.Z=TerrainHeight(Location.X,Location.Y)+180;
        LookAt=Base+Along*1000+Across*200+FVector(0,0,300);
    }
    else if(Mode==11 && LoadedScene->HasTypedField<EJson::Object>(TEXT("utilities"))) {
        const auto U=LoadedScene->GetObjectField(TEXT("utilities"));const auto& Poles=U->GetArrayField(TEXT("poles"));
        if(Poles.IsEmpty()){SetStatus(TEXT("No utility poles are prepared in this scene."));return;}
        auto P=Poles[0]->AsObject();const auto& XY=P->GetArrayField(TEXT("position"));
        FVector Base(XY[0]->AsNumber()*100,-XY[1]->AsNumber()*100,0);Base.Z=TerrainHeight(Base.X,Base.Y);
        FVector Along(1,0,0);
        for(const auto& V:U->GetArrayField(TEXT("spans"))) {
            auto S=V->AsObject();if(S->GetStringField(TEXT("a"))!=P->GetStringField(TEXT("id")))continue;
            for(const auto& Candidate:Poles)if(Candidate->AsObject()->GetStringField(TEXT("id"))==S->GetStringField(TEXT("b"))) {
                const auto& B=Candidate->AsObject()->GetArrayField(TEXT("position"));Along=(FVector(B[0]->AsNumber()*100,-B[1]->AsNumber()*100,Base.Z)-Base).GetSafeNormal();break;
            }
            break;
        }
        const FVector Right(-Along.Y,Along.X,0);Location=Base-Along*1200+Right*700;Location.Z=TerrainHeight(Location.X,Location.Y)+180;
        LookAt=Base+Along*600+FVector(0,0,650);
    }
    else if(Mode==9) {
        double Distance=DBL_MAX;TSharedPtr<FJsonObject> Nearest,BuildingObject;
        for(const auto& Value:Buildings) {
            const auto B=Value->AsObject();const TSharedPtr<FJsonObject>* F=nullptr;if(!B->TryGetObjectField(TEXT("roof_furnishings"),F))continue;
            for(const auto& Module:(*F)->GetArrayField(TEXT("modules"))) {
                const auto M=Module->AsObject();const FString Kind=M->GetStringField(TEXT("kind"));if(Kind!=TEXT("RoofHVAC")&&Kind!=TEXT("RoofVent"))continue;
                const auto& P=M->GetArrayField(TEXT("position_m"));const double D=FMath::Square(P[0]->AsNumber())+FMath::Square(P[1]->AsNumber());
                if(D<Distance){Distance=D;Nearest=M;BuildingObject=B;}
            }
        }
        if(!Nearest){SetStatus(TEXT("This scene has no generated roof equipment to inspect."));return;}
        double Base=-DBL_MAX;for(const auto& P:BuildingObject->GetObjectField(TEXT("roof_detail"))->GetArrayField(TEXT("wall_ring"))){const auto& XY=P->AsArray();Base=FMath::Max(Base,TerrainHeight(XY[0]->AsNumber()*100,-XY[1]->AsNumber()*100));}
        const auto& P=Nearest->GetArrayField(TEXT("position_m"));const auto& S=Nearest->GetArrayField(TEXT("scale"));
        LookAt=FVector(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,Base+(P[2]->AsNumber()+S[2]->AsNumber()*.5)*100);
        const auto Orientation=FRotator(0,-Nearest->GetNumberField(TEXT("yaw_degrees")),0);
        Location=LookAt+Orientation.RotateVector(FVector(800,-800,430));
    }
    else if(Mode==8 && LoadedScene->HasTypedField<EJson::Object>(TEXT("building_inspection"))) {
        const auto Inspect=LoadedScene->GetObjectField(TEXT("building_inspection"));const auto& C=Inspect->GetArrayField(TEXT("camera_xy_m"));const auto& L=Inspect->GetArrayField(TEXT("look_xy_m"));
        Location=FVector(C[0]->AsNumber()*100,-C[1]->AsNumber()*100,0);Location.Z=TerrainHeight(Location.X,Location.Y)+170;
        double Base=-DBL_MAX;for(const auto& B:Buildings)if(B->AsObject()->HasTypedField<EJson::String>(TEXT("id")) && B->AsObject()->GetStringField(TEXT("id"))==Inspect->GetStringField(TEXT("building_id")))for(const auto& P:B->AsObject()->GetArrayField(TEXT("footprint"))) {const auto& XY=P->AsArray();Base=FMath::Max(Base,TerrainHeight(XY[0]->AsNumber()*100,-XY[1]->AsNumber()*100));}
        if(Base==-DBL_MAX)Base=TerrainHeight(L[0]->AsNumber()*100,-L[1]->AsNumber()*100);
        LookAt=FVector(L[0]->AsNumber()*100,-L[1]->AsNumber()*100,Base+Inspect->GetNumberField(TEXT("look_height_m"))*100);
    }
    else if(Mode==10 && LoadedScene->HasTypedField<EJson::Object>(TEXT("coastal_surface"))) {
        const TSharedPtr<FJsonObject>* Inspect=nullptr;
        if(!LoadedScene->GetObjectField(TEXT("coastal_surface"))->TryGetObjectField(TEXT("inspection"),Inspect)){SetStatus(TEXT("No mapped natural shore inspection point in this scene."));return;}
        const auto& C=(*Inspect)->GetArrayField(TEXT("camera_xy_m"));const auto& L=(*Inspect)->GetArrayField(TEXT("look_xy_m"));
        Location=FVector(C[0]->AsNumber()*100,-C[1]->AsNumber()*100,0);Location.Z=TerrainHeight(Location.X,Location.Y)+170;
        LookAt=FVector(L[0]->AsNumber()*100,-L[1]->AsNumber()*100,-WaterOriginM*100);
    }
    else if((Mode==14||Mode==15) && LoadedScene->HasTypedField<EJson::Object>(TEXT("ground_materials"))) {
        const auto Ground=LoadedScene->GetObjectField(TEXT("ground_materials"));const TSharedPtr<FJsonObject>* Natural=nullptr;
        const TArray<TSharedPtr<FJsonValue>>* Point=nullptr;
        if(Ground->TryGetObjectField(TEXT("natural_surfaces"),Natural) && (*Natural)->GetObjectField(TEXT("inspection_points"))->TryGetArrayField(Mode==14?TEXT("rock"):TEXT("snow"),Point)) {
            Location=FVector((*Point)[0]->AsNumber()*100,-(*Point)[1]->AsNumber()*100,0);Location.Z=TerrainHeight(Location.X,Location.Y)+200;
            LookAt=Location+FVector(150,0,0);LookAt.Z=TerrainHeight(LookAt.X,LookAt.Y);
        } else {SetStatus(TEXT("No supported patch of this natural surface is mapped here."));return;}
    }
    else if(Mode>=4 && Mode<=6 && LoadedScene->HasTypedField<EJson::Object>(TEXT("ground_materials"))) {
        const auto Ground=LoadedScene->GetObjectField(TEXT("ground_materials"));
        const TSharedPtr<FJsonObject>* Points=nullptr;const TArray<TSharedPtr<FJsonValue>>* P=nullptr;
        const TCHAR* SurfaceRole=Mode==4?TEXT("grass"):Mode==5?TEXT("soil"):TEXT("sand");
        if(Mode==6 && Ground->TryGetObjectField(TEXT("inspection_points"),Points) && !(*Points)->HasField(TEXT("sand")) && (*Points)->HasField(TEXT("gravel")))SurfaceRole=TEXT("gravel");
        if(Ground->TryGetObjectField(TEXT("inspection_points"),Points) && (*Points)->TryGetArrayField(SurfaceRole,P)) {
            Location=FVector((*P)[0]->AsNumber()*100,-(*P)[1]->AsNumber()*100,0);
            Location.Z=TerrainHeight(Location.X,Location.Y)+170;
            LookAt=Location+FVector(200,0,0);LookAt.Z=TerrainHeight(LookAt.X,LookAt.Y);
        } else {SetStatus(TEXT("No unobstructed patch of that ground type is mapped in this scene."));return;}
    }
    else if(Mode==2) {Location=FVector(0,0,RadiusM*400); LookAt=FVector(0,1,TerrainHeight(0,0));}
    else {Location=FVector(-RadiusM*90,-RadiusM*85,RadiusM*100);}
    OverviewCamera->SetActorLocation(Location); OverviewCamera->SetActorRotation((LookAt-Location).Rotation());
    if(auto* Cine=Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent())) {
        auto Focus=Cine->FocusSettings;Focus.ManualFocusDistance=CameraFocusDistanceCm(FVector::Distance(Location,LookAt));Cine->SetFocusSettings(Focus);
        FocusM=Focus.ManualFocusDistance/100.;if(FocusInput) FocusInput->SetText(FText::FromString(FString::SanitizeFloat(FocusM)));
    }
    if(auto* PC=GetWorld()->GetFirstPlayerController()) {PC->SetViewTarget(OverviewCamera);if(PC->PlayerCameraManager)PC->PlayerCameraManager->SetGameCameraCutThisFrame();}
}
