#include "TruthSimulation.h"
#include "TruthSeasons.h"
#include "Engine/World.h"
#include "Engine/GameViewportClient.h"
#include "Engine/DirectionalLight.h"
#include "Engine/SkyLight.h"
#include "Engine/ExponentialHeightFog.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/SkyAtmosphereComponent.h"
#include "UObject/UObjectIterator.h"
#include "Misc/Parse.h"
#include "GameFramework/PlayerController.h"
#include "CineCameraActor.h"
#include "CineCameraComponent.h"
#include "Camera/PlayerCameraManager.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Framework/Application/SlateApplication.h"
#include "EngineUtils.h"
#include "CelestialLight.h"
#include "TruthWeather.h"
#include "Misc/Paths.h"
#include "UnrealClient.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"

void ATruthSimulation::TickSceneSwitchTest(float DeltaSeconds) {
    if(!bSceneSwitchTest)return;
    SceneSwitchElapsed+=DeltaSeconds;++SceneSwitchFrames;
    if(SceneSwitchIndex>0&&!bSceneSwitchCaptured&&SceneSwitchElapsed>9&&SceneSwitchFrames>90) {
        const FString Folder=FPaths::ProjectSavedDir()/TEXT("SceneSwitch")/SceneSwitchRunId;
        IFileManager::Get().MakeDirectory(*Folder,true);
        const FString Path=Folder/FString::Printf(TEXT("case_%02d_%s.png"),SceneSwitchIndex,*SceneName);
        FScreenshotRequest::RequestScreenshot(Path,true,false);bSceneSwitchCaptured=true;
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SWITCH_CAPTURE path=%s"),*Path);
    }
    if(SceneSwitchElapsed<12||SceneSwitchFrames<120)return;
    if(SceneSwitchIndex>0) {
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SWITCH_SETTLED case=%d scene=%s frames=%d seconds=%.3f"),SceneSwitchIndex,*SceneName,SceneSwitchFrames,SceneSwitchElapsed);
    }
    if(SceneSwitchIndex>=SceneSwitchCases.Num()) {
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SWITCH_COMPLETE cases=%d"),SceneSwitchIndex);
        bSceneSwitchTest=false;FPlatformMisc::RequestExitWithStatus(false,0);return;
    }
    const auto Case=SceneSwitchCases[SceneSwitchIndex]->AsObject();
    if(bRunning)FinishRun();SetFlyCamera(false);
    bool CheckCameraPath=false;
    if(Case.IsValid())Case->TryGetBoolField(TEXT("check_camera_path_reset"),CheckCameraPath);
    if(CheckCameraPath){CaptureCameraPathEndpoint(false);OverviewCamera->AddActorWorldOffset(FVector(100,200,30));CaptureCameraPathEndpoint(true);bCameraPathEnabled=true;
        if(!bCameraPathStartSet||!bCameraPathEndSet){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_CAMERA_PATH_LIFECYCLE_FAILED capture"));FPlatformMisc::RequestExitWithStatus(false,3);return;}}
    if(!Case.IsValid()||!LoadScene(FPaths::ProjectDir()/Case->GetStringField(TEXT("scene")))) {bSceneSwitchTest=false;FPlatformMisc::RequestExitWithStatus(false,2);return;}
    if(CheckCameraPath){const bool Cleared=!bCameraPathEnabled&&!bCameraPathStartSet&&!bCameraPathEndSet&&!bActiveCameraPath;
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CAMERA_PATH_RESET case=%d cleared=%d"),SceneSwitchIndex+1,Cleared);
        if(!Cleared){FPlatformMisc::RequestExitWithStatus(false,3);return;}}
    FString Utc;FDateTime Date;
    if(Case->TryGetStringField(TEXT("utc"),Utc)&&FDateTime::ParseIso8601(*Utc,Date))EnvironmentUtc=Date;
    bManualSkyGlow=Case->TryGetNumberField(TEXT("skyglow_mcd_m2"),SkyGlowMcd);
    BuildScene();StartRun(false);CameraPreset(Case->GetIntegerField(TEXT("view")));
    double GrassRange;
    if(Case->TryGetNumberField(TEXT("grass_range_m"),GrassRange))SetGrassRange(GrassRange);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SWITCH_GRASS_RANGE end_m=%.0f"),GrassCullEndM);
    ++SceneSwitchIndex;SceneSwitchElapsed=0;SceneSwitchFrames=0;bSceneSwitchCaptured=false;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SWITCH_LOADED case=%d scene=%s components=%d"),SceneSwitchIndex,*SceneName,SceneComponents.Num());
}

void ATruthSimulation::SyncLocationFields() {
    SyncOceanFields();
    if(LatitudeInput) LatitudeInput->SetText(FText::FromString(FString::SanitizeFloat(Latitude)));
    if(LongitudeInput) LongitudeInput->SetText(FText::FromString(FString::SanitizeFloat(Longitude)));
    if(RadiusInput) RadiusInput->SetText(FText::FromString(FString::SanitizeFloat(RadiusM)));
    if(GotoInput) GotoInput->SetText(FText::GetEmpty());  // empty: a pasted pair is the whole entry (the hint shows the format)
    const TSharedPtr<FJsonObject>* Context=nullptr;
    const bool HasContext=LoadedScene&&LoadedScene->TryGetObjectField(TEXT("surroundings"),Context);
    if(ContextRadiusInput)ContextRadiusInput->SetText(FText::FromString(FString::SanitizeFloat(HasContext?(*Context)->GetNumberField(TEXT("radius_m"))/1000:0)));
    const TSharedPtr<FJsonObject>* Horizon=nullptr;const bool HasHorizon=LoadedScene&&LoadedScene->TryGetObjectField(TEXT("distant_horizon"),Horizon);
    if(HorizonRadiusInput)HorizonRadiusInput->SetText(FText::FromString(FString::SanitizeFloat(HasHorizon?(*Horizon)->GetNumberField(TEXT("radius_m"))/1000:0)));
    const TSharedPtr<FJsonObject>* Features=nullptr;const bool HasFeatures=HasContext&&(*Context)->TryGetObjectField(TEXT("features"),Features);
    if(FeatureRadiusInput)FeatureRadiusInput->SetText(FText::FromString(FString::SanitizeFloat(HasFeatures?(*Features)->GetNumberField(TEXT("radius_m"))/1000:0)));
    if(TreeSpacingInput)TreeSpacingInput->SetText(FText::FromString(FString::SanitizeFloat(HasFeatures?(*Features)->GetNumberField(TEXT("tree_spacing_m")):12)));
}

void ATruthSimulation::ApplyPreviewExposure() {
    if(!OverviewCamera)return;
    auto& P=OverviewCamera->GetCameraComponent()->PostProcessSettings;
    const bool Auto=bDemoAutoExposure&&!bDatasetMode&&!(bRunning&&bRecording)&&!bDatasetRendering;
    const bool Night=LastSunAltitudeDeg< -10;
    P.bOverride_AutoExposureMethod=true;P.AutoExposureMethod=Auto?EAutoExposureMethod::AEM_Histogram:EAutoExposureMethod::AEM_Manual;
    P.bOverride_AutoExposureMinBrightness=true;P.AutoExposureMinBrightness=Night?-8:-4;
    P.bOverride_AutoExposureMaxBrightness=true;P.AutoExposureMaxBrightness=Night?8:16;
    P.bOverride_AutoExposureSpeedUp=true;P.AutoExposureSpeedUp=3;
    P.bOverride_AutoExposureSpeedDown=true;P.AutoExposureSpeedDown=2;
    P.bOverride_AutoExposureBias=true;P.AutoExposureBias=Auto?-1:0;
    // A city seen from above contains mostly unlit surfaces. UE's default
    // 10–90% histogram discards the small illuminated area, exposing the dark
    // background toward grey and clipping the road pools. Meter a wider upper
    // range at night while still rejecting the brightest lamp emitters.
    const double NightWeight=FMath::Clamp((-LastSunAltitudeDeg-6)/6.,0.,1.);
    P.bOverride_AutoExposureLowPercent=true;P.AutoExposureLowPercent=FMath::Lerp(10.f,70.f,float(NightWeight));
    P.bOverride_AutoExposureHighPercent=true;P.AutoExposureHighPercent=FMath::Lerp(90.f,98.f,float(NightWeight));
    const double ManualEV=FMath::Log2(Aperture*Aperture/ExposureS*100/CameraIso);
    const float CacheEV=Auto?(Night?0:10):ManualEV< -4?0:ManualEV>16?16:8;
    // UE 5.8's cached-light range is [offset-12, offset+8]. Lumen's source
    // invalidates its radiance/surface caches when this offset changes.
    // Bright aerial daytime views exceeded EV16 after preview compensation.
    // Give their cache EV18 headroom; manual Dataset exposure is unchanged.
    if(auto* Setting=IConsoleManager::Get().FindConsoleVariable(TEXT("r.EyeAdaptation.CachedLightingPreExposure"))) {
        if(!FMath::IsNearlyEqual(Setting->GetFloat(),CacheEV))Setting->Set(CacheEV,ECVF_SetByCode);
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PREVIEW_EXPOSURE automatic=%d histogram_low=%.1f histogram_high=%.1f bias=%.1f manual_ev100=%.4f"),Auto,P.AutoExposureLowPercent,P.AutoExposureHighPercent,P.AutoExposureBias,ManualEV);
}

void ATruthSimulation::SetFlyCamera(bool Enabled) {
    if(((bRunning && bRecording)||bDatasetRendering) && Enabled) {SetStatus(TEXT("Stop recording before moving the preview camera."));return;}
    bFlyCamera=Enabled;
    if(Enabled)FleetInspectionIndex=INDEX_NONE;
    if(Panel) Panel->SetVisibility(Enabled?EVisibility::Hidden:EVisibility::Visible);
    if(auto* PC=GetWorld()->GetFirstPlayerController()) {
        PC->bShowMouseCursor=!Enabled;
        if(Enabled) {
            PC->SetInputMode(FInputModeGameOnly());
            FSlateApplication::Get().SetAllUserFocusToGameViewport();
        } else PC->SetInputMode(FInputModeGameAndUI());
    }
    FlyVelocity=FVector::ZeroVector;
    SetStatus(Enabled?TEXT("Fly: WASD move, Space up, Ctrl/C down, Shift sprint, mouse look, wheel speed. Esc returns to controls."):TEXT("Camera released. Use the panel to change the scene."));
}

// TickFlyCamera: TruthExplore.cpp

void ATruthSimulation::ApplyEnvironment(bool bReadDate) {
    if((bRunning&&bRecording)||bDatasetRendering||bPreparing) {SetStatus(TEXT("Stop recording and wait for rendering or preparation before changing the environment."));return;}
    FDateTime Requested=EnvironmentUtc;
    if(DateInput && bReadDate) {
        const FString Text=DateInput->GetText().ToString();
        if(!Text.EndsWith(TEXT("Z")) || !FDateTime::ParseIso8601(*Text,Requested) || Requested.GetYear()<1900 || Requested.GetYear()>2100) {
            SetStatus(TEXT("Enter a UTC date such as 2026-06-21T19:00:00Z (years 1900–2100)."));return;
        }
    }
    double ObserverHeight=0;
    if(LoadedScene) LoadedScene->GetObjectField(TEXT("origin"))->TryGetNumberField(TEXT("altitude_m"),ObserverHeight);
    const bool LegacyAltitude=FParse::Param(FCommandLine::Get(),TEXT("TTLegacyAltitudeEnvironment"));
    const double Phi=FMath::DegreesToRadians(Latitude),E2=6.69437999014e-3;
    const double NormalRadius=6378137./FMath::Sqrt(1-E2*FMath::Square(FMath::Sin(Phi)));
    const double MeridianRadius=6378137.*(1-E2)/FMath::Pow(1-E2*FMath::Square(FMath::Sin(Phi)),1.5);
    const double AtmosphereRadiusKm=FMath::Min(NormalRadius,MeridianRadius)/1000;
    int32 AtmosphereComponents=0;
    for(TObjectIterator<USkyAtmosphereComponent> It;It;++It)if(It->GetWorld()==GetWorld()&&It->IsRegistered()) {
        It->SetMobility(EComponentMobility::Movable);
        const auto Mode=LegacyAltitude?ESkyAtmosphereTransformMode::PlanetTopAtAbsoluteWorldOrigin:ESkyAtmosphereTransformMode::PlanetTopAtComponentTransform;
        const bool ModeChanged=It->TransformMode!=Mode;It->TransformMode=Mode;
        if(!LegacyAltitude){It->SetWorldLocation(FVector(0,0,-ObserverHeight*100));It->SetBottomRadius(static_cast<float>(AtmosphereRadiusKm));}
        if(ModeChanged)It->MarkRenderStateDirty();++AtmosphereComponents;
    }
    truthsky::State Sky;
    if(!truthsky::Calculate(Requested.GetYear(),Requested.GetMonth(),Requested.GetDay(),Requested.GetHour(),Requested.GetMinute(),Requested.GetSecond()+Requested.GetMillisecond()/1000.,Latitude,Longitude,ObserverHeight,Sky)) {
        SetStatus(TEXT("Astronomical lighting calculation failed; environment unchanged."));return;
    }
    EnvironmentUtc=Requested;
    truthseasons::Apply(GetWorld(),EnvironmentUtc);   // seasons v1: MPC_SeasonsV1 for the render date (no-op without -TTSeasons)
    auto Rays=[](const truthsky::Body& Body) {
        const double El=FMath::DegreesToRadians(Body.altitude_deg),Az=FMath::DegreesToRadians(Body.azimuth_deg);
        // Azimuth clockwise from north; Unreal local axes are east/south/up.
        return FVector(-FMath::Cos(El)*FMath::Sin(Az),FMath::Cos(El)*FMath::Cos(Az),-FMath::Sin(El));
    };
    const double Attenuation=1.0; // Cloud and fog extinction supply scenario attenuation.
    // Sky Atmosphere supplies optical transmittance and twilight scattering.
    // Suppress residual directional light fully after astronomical twilight.
    const double SunLux=120000*FMath::Clamp((Sky.sun.altitude_deg+18)/12.,0.,1.)*Attenuation;
    for(TActorIterator<ADirectionalLight> It(GetWorld());It;++It) {
        auto* Light=Cast<UDirectionalLightComponent>(It->GetLightComponent());
        if(!Light || !Light->bAtmosphereSunLight || Light->AtmosphereSunLightIndex!=0) continue;
        Light->SetMobility(EComponentMobility::Movable);
        It->SetActorRotation(Rays(Sky.sun).Rotation());
        Light->SetLightSourceAngle(static_cast<float>(Sky.sun.angular_diameter_deg));
        Light->SetIntensity(static_cast<float>(SunLux));
        Light->ForwardShadingPriority=Sky.sun.altitude_deg>=0?1:0;
        Light->MarkRenderStateDirty();
    }
    if(!MoonLight) {
        MoonLight=GetWorld()->SpawnActor<ADirectionalLight>();
        MoonLight->Tags.Add(TEXT("TruthTracksMoon"));
        auto* Light=Cast<UDirectionalLightComponent>(MoonLight->GetLightComponent());
        Light->SetMobility(EComponentMobility::Movable);Light->SetAtmosphereSunLight(true);Light->SetAtmosphereSunLightIndex(1);
        // The default atmosphere disk is uniformly round at every phase. Hide
        // that disk until a correctly oriented, phase-shaped lunar body exists.
        Light->SetAtmosphereSunDiskColorScale(FLinearColor::Black);
        Light->SetLightColor(FLinearColor::White);Light->SetCastShadows(true);
    }
    auto* Moon=Cast<UDirectionalLightComponent>(MoonLight->GetLightComponent());
    MoonLight->SetActorRotation(Rays(Sky.moon).Rotation());
    Moon->SetLightSourceAngle(static_cast<float>(Sky.moon.angular_diameter_deg));
    Moon->SetIntensity(static_cast<float>(Sky.moon_directional_lux*Attenuation));
    // A near-horizon daytime moon can cover enormous VSM page regions despite
    // contributing almost no illumination. Retain the light, but omit shadows
    // below 0.01% of the unattenuated sun while the sun is above the horizon.
    // Twilight/night retain lunar shadows whenever lunar illuminance is nonzero.
    const double MoonLux=Sky.moon_directional_lux*Attenuation;
    const bool bMoonShadows=MoonLux>0 && (Sky.sun.altitude_deg<=0 || MoonLux>=SunLux*1.e-4)
        && !(bVisualTest&&FParse::Param(FCommandLine::Get(),TEXT("TTMoonShadowsOff")));
    Moon->SetCastShadows(bMoonShadows);
    Moon->ForwardShadingPriority=Sky.sun.altitude_deg>=0?0:1;
    Moon->MarkRenderStateDirty();
    // Night v1 (tools/night_v1.py conditions v2 block): the lower sky-light hemisphere carries the city's upward luminance
    // (VIIRS radiance around the scene), so cloud bases / fog / undersides pick up the orange urban glow on overcast nights;
    // dataset bloom is reduced at night toward a real lens's veiling glare (UE's default bloom spreads ~20 % of a clipped
    // source's energy within a few pixels: lamps and the moon read several times too large).
    double CityUpCdM2=0,NightBloom=-1;
    if(WeatherEffects&&WeatherEffects->V2){WeatherEffects->V2->TryGetNumberField(TEXT("upward_city_luminance_cd_m2"),CityUpCdM2);WeatherEffects->V2->TryGetNumberField(TEXT("night_bloom_intensity"),NightBloom);}
    double NightU=FMath::Clamp(-Sky.sun.altitude_deg/6.,0.,1.);NightU=NightU*NightU*(3-2*NightU);
    const FLinearColor Lower=FLinearColor(1.f,.72f,.45f)*float(FMath::Clamp(CityUpCdM2,0.,2.)*NightU);
    for(TActorIterator<ASkyLight> It(GetWorld());It;++It) {
        auto* Light=It->GetLightComponent();Light->SetMobility(EComponentMobility::Movable);
        Light->SetRealTimeCaptureEnabled(true);Light->SetLowerHemisphereColor(Lower);
    }
    if(OverviewCamera&&NightBloom>=0){auto& PP=OverviewCamera->GetCameraComponent()->PostProcessSettings;
        PP.bOverride_BloomIntensity=true;PP.BloomIntensity=float(FMath::Lerp(.675,FMath::Clamp(NightBloom,0.,.675),NightU));}
    double FogBaseM=-ObserverHeight;
    if(LegacyAltitude){FogBaseM=0;if(TerrainData)for(const auto& Height:TerrainData->GetArrayField(TEXT("heights_m")))FogBaseM=FMath::Min(FogBaseM,Height->AsNumber());}
    float FogDensity=LegacyAltitude?(WeatherMode==0?.006f:WeatherMode==1?.025f:.09f):0.f;
    float FogFalloff=LegacyAltitude?(WeatherMode==2?.12f:.2f):0.f;
    if(!LegacyAltitude) {
        UpdateFogEnvironment();FogBaseM=FogReferenceAltitudeASLM-ObserverHeight;
        for(TActorIterator<AExponentialHeightFog> It(GetWorld());It;++It){FogDensity=It->GetComponent()->FogDensity;FogFalloff=It->GetComponent()->FogHeightFalloff;break;}
    }
    else
    for(TActorIterator<AExponentialHeightFog> It(GetWorld());It;++It) {
        auto* Fog=It->GetComponent();
        Fog->SetMobility(EComponentMobility::Movable);
        FVector Location=It->GetActorLocation();Location.Z=FogBaseM*100;It->SetActorLocation(Location);
        Fog->SetFogDensity(FogDensity);
        Fog->SetFogHeightFalloff(FogFalloff);
        Fog->SetVolumetricFog(true);
        Fog->SetVolumetricFogAlbedo(FColor(245,245,245));
        Fog->SetVolumetricFogScatteringDistribution(.2f);
        Fog->SetVolumetricFogDistance(200000);
        Fog->SetFogInscatteringColor(FLinearColor::Black);
        Fog->SetDirectionalInscatteringColor(FLinearColor::Black);
        Fog->SkyLightCaptureAffectsHeightFogStrength=1;
        Fog->MarkRenderStateDirty();
    }
    bStormDirty=true;ApplyClouds(ObserverHeight,AtmosphereRadiusKm);
    // City glow on cloud bases (clouds V4 CloudGroundGlow emission): the same warm upward luminance as the lower sky
    // hemisphere, normalised to luminance (cd/m2); zero by day. Volumetric clouds do not sample the sky light's lower hemisphere.
    if(CloudMaterial)CloudMaterial->SetVectorParameterValue(TEXT("CloudGroundGlow"),FLinearColor(Lower.R/.762f,Lower.G/.762f,Lower.B/.762f,0.f));
    bEnvironmentApplied=true;
    LastSunAltitudeDeg=Sky.sun.altitude_deg;
    ApplyPreviewExposure();
    EnvironmentManifest=MakeShared<FJsonObject>();
    EnvironmentManifest->SetObjectField(TEXT("coastal_wave_settings"),OceanSettingsManifest());
    EnvironmentManifest->SetObjectField(TEXT("cloud_settings"),CloudSettingsManifest());
    EnvironmentManifest->SetObjectField(TEXT("fog_layer_settings"),FogSettingsManifest());
    EnvironmentManifest->SetNumberField(TEXT("fog_base_local_m"),FogBaseM);
    EnvironmentManifest->SetNumberField(TEXT("fog_density"),FogDensity);
    EnvironmentManifest->SetNumberField(TEXT("fog_height_falloff"),FogFalloff);
    EnvironmentManifest->SetNumberField(TEXT("atmosphere_ground_local_m"),LegacyAltitude?0:-ObserverHeight);
    EnvironmentManifest->SetNumberField(TEXT("atmosphere_components"),AtmosphereComponents);
    EnvironmentManifest->SetNumberField(TEXT("atmosphere_bottom_radius_km"),AtmosphereRadiusKm);
    EnvironmentManifest->SetBoolField(TEXT("legacy_altitude_environment"),LegacyAltitude);
    EnvironmentManifest->SetStringField(TEXT("fog_height_model"),LegacyAltitude?TEXT("Legacy core-minimum artistic fog and atmosphere at world zero."):TEXT("Scenario fog optical range at an explicit ASL reference and exponential scale height. Conversion and native attenuation-probe status are recorded in fog_layer_settings. Additional clear-air Sky Atmosphere scattering remains separate. Flat height-fog coordinates approximate the curved distant surface."));
    EnvironmentManifest->SetStringField(TEXT("atmosphere_altitude_model"),TEXT("Orthometric source origin used as an approximate geometric altitude. Conservative local WGS84 curvature radius keeps the display sea above the atmospheric ground. No geoid-to-ellipsoid conversion or calibrated radiometry."));
    EnvironmentManifest->SetStringField(TEXT("ephemeris"),TEXT("Astronomy Engine MIT, commit 865d3da7d8112bbc7911238052c6af4aaf877181"));
    EnvironmentManifest->SetNumberField(TEXT("sun_altitude_deg"),Sky.sun.altitude_deg);
    EnvironmentManifest->SetNumberField(TEXT("sun_azimuth_deg"),Sky.sun.azimuth_deg);
    EnvironmentManifest->SetNumberField(TEXT("sun_directional_lux"),SunLux);
    EnvironmentManifest->SetNumberField(TEXT("moon_altitude_deg"),Sky.moon.altitude_deg);
    EnvironmentManifest->SetNumberField(TEXT("moon_azimuth_deg"),Sky.moon.azimuth_deg);
    EnvironmentManifest->SetNumberField(TEXT("moon_illuminated_fraction"),Sky.moon_illuminated_fraction);
    EnvironmentManifest->SetNumberField(TEXT("moon_visual_magnitude"),Sky.moon_visual_magnitude);
    EnvironmentManifest->SetNumberField(TEXT("moon_angular_diameter_deg"),Sky.moon.angular_diameter_deg);
    EnvironmentManifest->SetNumberField(TEXT("moon_directional_lux"),Sky.moon_directional_lux*Attenuation);
    EnvironmentManifest->SetBoolField(TEXT("moon_casts_shadows"),bMoonShadows);
    EnvironmentManifest->SetStringField(TEXT("moon_shadow_policy"),TEXT("Retain lunar light; omit shadows at zero lunar lux or below 0.01% of unattenuated solar lux with sun above horizon. Twilight/night lunar shadows retained. Performance approximation, not radiometric calibration."));
    EnvironmentManifest->SetStringField(TEXT("illuminance_model"),TEXT("120000 lux sun; 0.26 lux moon at reference magnitude -12.74 scaled by apparent magnitude and horizon visibility. Sky Atmosphere, cloud and fog extinction; no additional preset light multiplier. Not calibrated radiometry."));
    EnvironmentManifest->SetNumberField(TEXT("city_upward_luminance_cd_m2"),CityUpCdM2*NightU);
    if(NightBloom>=0)EnvironmentManifest->SetNumberField(TEXT("night_bloom_intensity"),FMath::Lerp(.675,FMath::Clamp(NightBloom,0.,.675),NightU));
    EnvironmentManifest->SetStringField(TEXT("observer_height_model"),TEXT("Scene source elevation; datum conversion unresolved"));
    if(!bFogInvalid&&!UpdateFogSolarLighting()){bFogInvalid=true;return;}
    UpdateNightSky(Sky);
    if(auto* PC=GetWorld()->GetFirstPlayerController())if(PC->PlayerCameraManager)PC->PlayerCameraManager->SetGameCameraCutThisFrame();
    UpdateStreetLights(Sky.sun.altitude_deg);
    WaterTimeS=0;UpdateWater(0);UpdateClouds(0);UpdateWeather(0);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ENVIRONMENT utc=%s sun_el=%.4f moon_el=%.4f moon_phase=%.5f moon_lux=%.6f weather=%d"),*EnvironmentUtc.ToIso8601(),Sky.sun.altitude_deg,Sky.moon.altitude_deg,Sky.moon_illuminated_fraction,Sky.moon_directional_lux*Attenuation,WeatherMode);
    SetStatus(FString::Printf(TEXT("Sun %.1f°, moon %.1f° (%.0f%% illuminated). %s"),Sky.sun.altitude_deg,Sky.moon.altitude_deg,Sky.moon_illuminated_fraction*100,bDemoAutoExposure&&!bDatasetMode?TEXT("Demo eye adaptation active."):TEXT("Manual camera exposure retained.")));
}

bool ATruthSimulation::ApplyCameraSettings() {
    if(bRunning && bRecording) {SetStatus(TEXT("Stop recording before changing camera settings."));return false;}
    double Ms=0,Fstop=0,Focal=0,Focus=0,Iso=0;
    int32 ExposureFps=ImageFps;
    if(bExportRgb&&ImageFpsInput&&!LexTryParseString(ExposureFps,*ImageFpsInput->GetText().ToString())){SetStatus(TEXT("Enter an integer image frame rate before applying the camera."));return false;}
    if(bExportRgb&&(ExposureFps<1||ExposureFps>120)){SetStatus(TEXT("RGB image frame rate must be 1–120 FPS."));return false;}
    const double MaximumExposureMs=bExportRgb?1000./ExposureFps:1000./30.;
    if(!ExposureInput || !IsoInput || !LexTryParseString(Ms,*ExposureInput->GetText().ToString()) || !LexTryParseString(Fstop,*ApertureInput->GetText().ToString()) || !LexTryParseString(Focal,*FocalInput->GetText().ToString()) || !LexTryParseString(Focus,*FocusInput->GetText().ToString()) || !LexTryParseString(Iso,*IsoInput->GetText().ToString()) || !FMath::IsFinite(Ms) || !FMath::IsFinite(Fstop) || !FMath::IsFinite(Focal) || !FMath::IsFinite(Focus) || !FMath::IsFinite(Iso) || Ms<.01 || Ms>MaximumExposureMs+1.e-6 || Fstop<1 || Fstop>32 || Focal<10 || Focal>200 || Focus<.1 || Focus>100000 || Iso<1 || Iso>102400) {
        SetStatus(FString::Printf(TEXT("Camera ranges: exposure 0.01–%.3f ms (one frame), f/1–32, ISO 1–102400, focal length 10–200 mm, focus 0.1–100000 m."),MaximumExposureMs));return false;
    }
    Ms=FMath::Min(Ms,MaximumExposureMs); // Six-decimal millisecond UI roundtrips can exceed the boundary by <1 ns.
    auto* Cine=OverviewCamera?Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent()):nullptr;if(!Cine) return false;
    ExposureS=Ms/1000;Aperture=Fstop;FocalMm=Focal;FocusM=Focus;CameraIso=Iso;
    bDemoAutoExposure=false;ApplyPreviewExposure();
    auto Lens=Cine->LensSettings;Lens.MinFStop=1;Lens.MaxFStop=32;Lens.MinFocalLength=10;Lens.MaxFocalLength=200;Cine->SetLensSettings(Lens);
    Cine->SetCurrentFocalLength(static_cast<float>(FocalMm));Cine->SetCurrentAperture(static_cast<float>(Aperture));
    auto Settings=Cine->FocusSettings;Settings.ManualFocusDistance=static_cast<float>(FocusM*100);Cine->SetFocusSettings(Settings);
    Cine->PostProcessSettings.CameraShutterSpeed=static_cast<float>(1/ExposureS);
    Cine->PostProcessSettings.CameraISO=static_cast<float>(CameraIso);
    Cine->PostProcessSettings.DepthOfFieldFstop=static_cast<float>(Aperture);
    Cine->PostProcessSettings.MotionBlurAmount=static_cast<float>(FMath::Min(ExposureS*30,1.));
    SetStatus(TEXT("Manual camera exposure applied. RGB export integrates the selected shutter. ISO sets brightness; calibrated sensor noise is pending."));
    return true;
}
