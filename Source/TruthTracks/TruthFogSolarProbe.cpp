// Original TruthTracks diagnostic implementation, MIT. Unreal is external.
#include "TruthSimulation.h"
#include "Engine/DirectionalLight.h"
#include "Engine/ExponentialHeightFog.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/LightComponent.h"
#include "Engine/SceneCapture2D.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/StaticMeshActor.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "MaterialShared.h"
#include "ShaderCompiler.h"
#include "MaterialShaderPrecompileMode.h"
#include "UObject/StrongObjectPtr.h"
#include "LightSceneProxy.h"
#include "EngineUtils.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/ScopeExit.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "RenderingThread.h"
#include "UnrealClient.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include <cmath>
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString SolarHash(const TArray<uint8>& Bytes) {
    uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}
struct FSolarProbeCvar {
    IConsoleVariable* Variable=nullptr;FString Name;int32 Saved=0,Requested=0;EConsoleVariableFlags Flags=ECVF_Default;bool Temporary=false,Restored=false;
    const FName Tag=FName(TEXT("TruthTracksFogSolarProbe"));
    FSolarProbeCvar(const TCHAR* InName,int32 Value):Name(InName),Requested(Value) {
        Variable=IConsoleManager::Get().FindConsoleVariable(InName);if(!Variable)return;
        Saved=Variable->GetInt();Flags=Variable->GetFlags();Temporary=(uint32(Flags)&uint32(ECVF_SetByMask))<uint32(ECVF_SetByConsole);
        if(Temporary)Variable->Set(Value,ECVF_SetByTemp,Tag);else Variable->ReplaceCurrentPriorityAndTag(Value);
    }
    bool Active()const{return Variable&&Variable->GetInt()==Requested;}
    void Restore(){if(Restored||!Variable)return;if(Temporary)Variable->Unset(ECVF_SetByTemp,Tag);else Variable->ReplaceCurrentPriorityAndTag(Saved);Restored=true;}
    bool Matches()const{return Variable&&Restored&&Variable->GetInt()==Saved&&Variable->GetFlags()==Flags;}
    ~FSolarProbeCvar(){Restore();}
};
}

bool ATruthSimulation::RunFogSolarProbe() {
    auto Proof=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Cases;
    const FString RootDirectory=FPaths::ProjectSavedDir()/TEXT("Diagnostics/fog_solar_probe");
    FString Attempt;FParse::Value(FCommandLine::Get(),TEXT("TTFogSolarAttempt="),Attempt);
    if(Attempt.IsEmpty())Attempt=FDateTime::UtcNow().ToString(TEXT("attempt_%Y%m%dT%H%M%S_"))+FGuid::NewGuid().ToString(EGuidFormats::Digits).Left(8);
    for(TCHAR Character:Attempt)if(!FChar::IsAlnum(Character)&&Character!=TEXT('_')&&Character!=TEXT('-'))return false;
    const FString Directory=RootDirectory/Attempt;if(IFileManager::Get().DirectoryExists(*Directory))return false;IFileManager::Get().MakeDirectory(*Directory,true);
    auto Finish=[&](bool Passed,const FString& Error=FString()) {
        Proof->SetStringField(TEXT("version"),TEXT("truthtracks_fog_solar_hdr_probe_v1"));Proof->SetBoolField(TEXT("passed"),Passed);Proof->SetStringField(TEXT("error"),Error);Proof->SetArrayField(TEXT("cases"),Cases);
        Proof->SetStringField(TEXT("scope"),TEXT("Diagnostic actual SceneColorHDR float32 receiver readbacks, no production light binding. Unsupported water light-function paths are measured, not accepted as physical attenuation. No fog, clouds, atmosphere, skylight, GI or reflection environment is rendered."));
        FString Json;const bool Saved=FJsonSerializer::Serialize(Proof,TJsonWriterFactory<>::Create(&Json))&&FFileHelper::SaveStringToFile(Json,*(Directory/TEXT("hdr.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOG_SOLAR_PROBE passed=%d cases=%d saved=%d error=%s"),Passed&&Saved,Cases.Num(),Saved,*Error);return Passed&&Saved;
    };
    if(!bDatasetTest||!FParse::Param(FCommandLine::Get(),TEXT("unattended"))||bRunning||bPreparing||bDatasetRendering||!Targets.IsEmpty()||!FleetTargets.IsEmpty())return Finish(false,TEXT("Requires a fresh unattended dataset-test process before actors/recording."));
    FString SpecText;TSharedPtr<FJsonObject> Spec;
    if(!FFileHelper::LoadFileToString(SpecText,*(RootDirectory/TEXT("materials.json")))||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(SpecText),Spec)||!Spec||!Spec->GetBoolField(TEXT("passed")))return Finish(false,TEXT("Missing passed original probe material audit."));
    const auto MaterialRecords=Spec->GetObjectField(TEXT("materials"));TMap<FString,UMaterialInterface*> Materials;
    for(const TCHAR* Key:{TEXT("height_light_function"),TEXT("constant_light_function"),TEXT("opaque_receiver"),TEXT("water_receiver"),TEXT("black_backdrop")}) {
        const auto Row=MaterialRecords->GetObjectField(Key);const FString Relative=Row->GetStringField(TEXT("file"));
        TArray<uint8> Bytes;if(!Relative.StartsWith(TEXT("Content/Materials/Diagnostics/"))||Relative.Contains(TEXT(".."))||!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/Relative))||SolarHash(Bytes)!=Row->GetStringField(TEXT("sha256")))return Finish(false,TEXT("Probe material package hash mismatch."));
        auto* Material=LoadObject<UMaterialInterface>(nullptr,*Row->GetStringField(TEXT("path")));if(!Material)return Finish(false,TEXT("Probe material failed to load."));
        Material->EnsureIsComplete();if(!Material->IsComplete())return Finish(false,TEXT("Probe material has incomplete shaders."));Materials.Add(Key,Material);
    }
    #include "TruthFogSolarFreshWater.inl"
    auto Atlas=MakeShared<FJsonObject>();
    for(const TCHAR* Key:{TEXT("height_light_function"),TEXT("constant_light_function")}) {
        auto* Resource=Materials[Key]->GetMaterial()->GetMaterialResource(GMaxRHIShaderPlatform);
        if(!Resource)return Finish(false,TEXT("Missing compiled light-function material resource."));
        const bool Actual=Resource->MaterialIsLightFunctionAtlasCompatible_GameThread();Atlas->SetBoolField(Key,Actual);
        if(Actual!=(FString(Key)==TEXT("constant_light_function")))return Finish(false,TEXT("Compiled atlas compatibility differs from the isolated material contract."));
    }
    Proof->SetObjectField(TEXT("compiled_light_function_atlas_compatible"),Atlas);Proof->SetObjectField(TEXT("material_audit"),Spec);
    auto Console=MakeShared<FJsonObject>();
    for(const TCHAR* Name:{TEXT("r.LightFunctionAtlas"),TEXT("r.LightFunctionAtlas.Format"),TEXT("r.SingleLayerWater.UsesLightFunctionAtlas"),TEXT("r.Deferred.UsesLightFunctionAtlas"),TEXT("r.VolumetricFog.UsesLightFunctionAtlas"),TEXT("r.Substrate"),TEXT("r.Substrate.GBufferFormat")}) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(Name);if(Variable)Console->SetNumberField(Name,Variable->GetInt());else Console->SetStringField(Name,TEXT("not_registered"));
    }
    Proof->SetObjectField(TEXT("renderer_readback"),Console);
    FSolarProbeCvar Reflection(TEXT("r.Water.SingleLayer.Reflection"),0),Df(TEXT("r.Water.SingleLayer.DistanceFieldShadow"),0),Vsm(TEXT("r.Water.SingleLayer.VSMFiltering"),0);
    FSolarProbeCvar* Overrides[]={&Reflection,&Df,&Vsm};for(const auto* Override:Overrides)if(!Override->Active())return Finish(false,TEXT("Cannot isolate water direct-light pass."));
    TArray<TPair<ULightComponent*,bool>> OtherLights;
    for(TActorIterator<AActor> It(GetWorld());It;++It) {TArray<ULightComponent*> Components;It->GetComponents(Components);for(auto* Light:Components){OtherLights.Emplace(Light,Light->IsVisible());Light->SetVisibility(false);}}
    TArray<TPair<UExponentialHeightFogComponent*,bool>> OtherFogs;
    for(TActorIterator<AActor> It(GetWorld());It;++It){TArray<UExponentialHeightFogComponent*> Components;It->GetComponents(Components);for(auto* Fog:Components){OtherFogs.Emplace(Fog,Fog->IsVisible());Fog->SetVisibility(false);}}
    AExponentialHeightFog* SolarFogActor=nullptr;
    auto* CaptureActor=GetWorld()->SpawnActor<ASceneCapture2D>();auto* Receiver=GetWorld()->SpawnActor<AStaticMeshActor>();auto* Backdrop=GetWorld()->SpawnActor<AStaticMeshActor>();auto* Sun=GetWorld()->SpawnActor<ADirectionalLight>();
    bool Restored=false;auto Restore=[&]() {
        if(Restored)return;for(const auto& Item:OtherLights)if(IsValid(Item.Key))Item.Key->SetVisibility(Item.Value);
        for(const auto& Item:OtherFogs)if(IsValid(Item.Key))Item.Key->SetVisibility(Item.Value);if(SolarFogActor)SolarFogActor->Destroy();
        for(auto* Override:Overrides)Override->Restore();if(CaptureActor)CaptureActor->Destroy();if(Receiver)Receiver->Destroy();if(Backdrop)Backdrop->Destroy();if(Sun)Sun->Destroy();
        GetWorld()->SendAllEndOfFrameUpdates();FlushRenderingCommands();Restored=true;
    };
    ON_SCOPE_EXIT {Restore();};
    if(!CaptureActor||!Receiver||!Backdrop||!Sun)return Finish(false,TEXT("Cannot spawn isolated probe actors."));
    auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));if(!Cube)return Finish(false,TEXT("Engine cube unavailable."));
    for(auto* Actor:{Receiver,Backdrop}) {
        auto* Mesh=Actor->GetStaticMeshComponent();Mesh->SetMobility(EComponentMobility::Movable);Mesh->SetStaticMesh(Cube);Mesh->SetForceDisableNanite(true);Mesh->SetCastShadow(false);Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Actor->SetActorHiddenInGame(false);Mesh->SetHiddenInGame(false);Mesh->SetVisibility(true);Mesh->SetRenderInMainPass(true);Mesh->SetLightingChannels(true,false,false);
        if(!Mesh->IsRegistered())Mesh->RegisterComponent();Actor->SetActorScale3D(FVector(100,100,.02));
    }
    Backdrop->GetStaticMeshComponent()->SetMaterial(0,Materials[TEXT("black_backdrop")]);
    auto* Capture=CaptureActor->GetCaptureComponent2D();Capture->SetVisibility(true);if(!Capture->IsRegistered())Capture->RegisterComponent();Capture->bCaptureEveryFrame=false;Capture->bCaptureOnMovement=false;Capture->bAlwaysPersistRenderingState=false;Capture->CaptureSource=SCS_SceneColorHDR;
    Capture->PrimitiveRenderMode=ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList;Capture->ShowOnlyActors.Add(Receiver);Capture->ShowOnlyActors.Add(Backdrop);Capture->FOVAngle=10;
    Capture->ShowOnlyComponents.Add(Receiver->GetStaticMeshComponent());Capture->ShowOnlyComponents.Add(Backdrop->GetStaticMeshComponent());
    Capture->ShowFlags.SetRendering(true);Capture->ShowFlags.SetStaticMeshes(true);Capture->ShowFlags.SetLighting(true);Capture->ShowFlags.SetSpecular(true);
    Capture->ShowFlags.SetFog(false);Capture->ShowFlags.SetVolumetricFog(false);Capture->ShowFlags.SetAtmosphere(false);Capture->ShowFlags.SetCloud(false);Capture->ShowFlags.SetSkyLighting(false);
    Capture->ShowFlags.SetGlobalIllumination(false);Capture->ShowFlags.SetLumenGlobalIllumination(false);Capture->ShowFlags.SetLumenReflections(false);Capture->ShowFlags.SetReflectionEnvironment(false);Capture->ShowFlags.SetScreenSpaceReflections(false);
    Capture->ShowFlags.SetTemporalAA(false);Capture->ShowFlags.SetMotionBlur(false);Capture->ShowFlags.SetEyeAdaptation(false);Capture->ShowFlags.SetBloom(false);Capture->ShowFlags.SetLightFunctions(true);
    Capture->PostProcessBlendWeight=1;Capture->PostProcessSettings.bOverride_AutoExposureMethod=true;Capture->PostProcessSettings.AutoExposureMethod=EAutoExposureMethod::AEM_Manual;
    Capture->PostProcessSettings.bOverride_AutoExposureApplyPhysicalCameraExposure=true;Capture->PostProcessSettings.AutoExposureApplyPhysicalCameraExposure=false;
    auto* Texture=NewObject<UTextureRenderTarget2D>(Capture);Texture->ClearColor=FLinearColor::Black;Texture->TargetGamma=1;Texture->InitCustomFormat(128,128,PF_A32B32G32R32F,true);Texture->UpdateResourceImmediate(true);Capture->TextureTarget=Texture;
    constexpr double Elevation=11.719108129028442,Mor=1800.,ScaleHeight=350.;const double Sine=FMath::Sin(FMath::DegreesToRadians(Elevation));
    auto* Light=Cast<UDirectionalLightComponent>(Sun->GetLightComponent());if(!Light)return Finish(false,TEXT("Spawned directional component unavailable."));Light->SetMobility(EComponentMobility::Movable);Light->SetIntensity(1000);Light->SetLightColor(FLinearColor::White);Light->SetUseTemperature(false);Light->SetCastShadows(true);Light->SetAtmosphereSunLight(false);Light->SetVisibility(true);Sun->SetActorHiddenInGame(false);
    Light->SetDynamicShadowDistanceMovableLight(200000);Light->SetLightFunctionFadeDistance(1.e8f);Light->SetLightFunctionDisabledBrightness(1);Sun->SetActorRotation(FRotator(-Elevation,0,0));
    auto* HeightMaterial=UMaterialInstanceDynamic::Create(Materials[TEXT("height_light_function")],Sun);
    const TMap<FName,float> Params={{TEXT("FogReferenceLocalM"),0.f},{TEXT("FogBetaReferencePerM"),float(2.995732273553991/Mor)},{TEXT("FogScaleHeightM"),float(ScaleHeight)},{TEXT("LightSineElevation"),float(Sine)}};
    for(const auto& Item:Params){HeightMaterial->SetScalarParameterValue(Item.Key,Item.Value);float Value=0;if(!HeightMaterial->GetScalarParameterValue(FMaterialParameterInfo(Item.Key),Value)||Value!=Item.Value)return Finish(false,TEXT("Height light-function scalar readback mismatch."));}
    Proof->SetNumberField(TEXT("solar_elevation_deg"),Elevation);Proof->SetNumberField(TEXT("optical_range_5_percent_m"),Mor);Proof->SetNumberField(TEXT("scale_height_m"),ScaleHeight);Proof->SetNumberField(TEXT("light_intensity_lux"),Light->Intensity);
    Proof->SetStringField(TEXT("capture_format"),TEXT("128x128 PF_A32B32G32R32F SceneColorHDR, linear gamma, TTHDR001 + uint32 width/height + float32 RGBA"));
    Proof->SetStringField(TEXT("receiver_geometry"),TEXT("Horizontal100m square2cm thick closed engine Cube slabs, explicit non-Nanite raster receivers; top-face normal+Z and exact requested top height. Camera is100m along the reflected ray at11.719deg above the slab; black depth slab1m below. Central4x4pixel mean retained with full buffers."));
    auto PreservePixels=[&](const FString& File,const TArray<FLinearColor>& Pixels,TSharedRef<FJsonObject> Record) {
        TArray<uint8> Bytes;Bytes.Append(reinterpret_cast<const uint8*>("TTHDR001"),8);const uint32 Width=128;Bytes.Append(reinterpret_cast<const uint8*>(&Width),4);Bytes.Append(reinterpret_cast<const uint8*>(&Width),4);Bytes.Append(reinterpret_cast<const uint8*>(Pixels.GetData()),Pixels.Num()*sizeof(FLinearColor));
        if(!FFileHelper::SaveArrayToFile(Bytes,*(Directory/File)))return false;Record->SetStringField(TEXT("file"),File);Record->SetStringField(TEXT("sha256"),SolarHash(Bytes));Record->SetNumberField(TEXT("bytes"),Bytes.Num());return true;
    };
    auto* CoverageMaterial=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_TruthFogProbeUnlit.M_TruthFogProbeUnlit"));
    if(!CoverageMaterial)return Finish(false,TEXT("Known-working original white emissive coverage-control material unavailable."));CoverageMaterial->EnsureIsComplete();
    Receiver->GetStaticMeshComponent()->SetMaterial(0,CoverageMaterial);Receiver->SetActorLocation(FVector(0,0,-1));Backdrop->SetActorLocation(FVector(0,0,-101));
    const FVector CoverageCamera(10000,0,10000*FMath::Tan(FMath::DegreesToRadians(Elevation)));Capture->SetWorldLocationAndRotation(CoverageCamera,(-CoverageCamera).Rotation());
    GetWorld()->SendAllEndOfFrameUpdates();FlushRenderingCommands();for(int32 Warmup=0;Warmup<2;++Warmup){Capture->bCameraCutThisFrame=true;Capture->CaptureScene();FlushRenderingCommands();}
    auto NativeState=MakeShared<FJsonObject>();auto VectorJson=[](const FVector& V){TArray<TSharedPtr<FJsonValue>> Out;for(double Value:{V.X,V.Y,V.Z})Out.Add(MakeShared<FJsonValueNumber>(Value));return Out;};
    auto* ReceiverMesh=Receiver->GetStaticMeshComponent();NativeState->SetBoolField(TEXT("receiver_registered"),ReceiverMesh->IsRegistered());NativeState->SetBoolField(TEXT("receiver_visible"),ReceiverMesh->IsVisible());NativeState->SetBoolField(TEXT("receiver_hidden_in_game"),ReceiverMesh->bHiddenInGame);NativeState->SetBoolField(TEXT("receiver_scene_proxy_present"),ReceiverMesh->SceneProxy!=nullptr);
    NativeState->SetArrayField(TEXT("receiver_bounds_origin_cm"),VectorJson(ReceiverMesh->Bounds.Origin));NativeState->SetArrayField(TEXT("receiver_bounds_extent_cm"),VectorJson(ReceiverMesh->Bounds.BoxExtent));NativeState->SetStringField(TEXT("receiver_mesh"),Cube->GetPathName());NativeState->SetBoolField(TEXT("receiver_nanite_disabled"),ReceiverMesh->IsForceDisableNanite());
    NativeState->SetArrayField(TEXT("capture_location_cm"),VectorJson(Capture->GetComponentLocation()));NativeState->SetArrayField(TEXT("capture_forward"),VectorJson(Capture->GetForwardVector()));NativeState->SetArrayField(TEXT("light_photon_direction"),VectorJson(Light->GetForwardVector()));NativeState->SetBoolField(TEXT("light_visible"),Light->IsVisible());NativeState->SetBoolField(TEXT("light_registered"),Light->IsRegistered());NativeState->SetBoolField(TEXT("light_scene_proxy_present"),Light->SceneProxy!=nullptr);
    NativeState->SetBoolField(TEXT("show_rendering"),Capture->ShowFlags.Rendering);NativeState->SetBoolField(TEXT("show_static_meshes"),Capture->ShowFlags.StaticMeshes);NativeState->SetBoolField(TEXT("show_lighting"),Capture->ShowFlags.Lighting);Proof->SetObjectField(TEXT("native_fixture_state"),NativeState);
    TArray<FLinearColor> CoveragePixels;FReadSurfaceDataFlags CoverageFlags(RCM_MinMax);CoverageFlags.SetLinearToGamma(false);
    if(!Texture->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(CoveragePixels,CoverageFlags)||CoveragePixels.Num()!=128*128)return Finish(false,TEXT("Cannot read coverage-control buffer."));
    auto Coverage=MakeShared<FJsonObject>();double CoverageMean=0,CoverageAlpha=0;
    for(int32 Y=62;Y<66;++Y)for(int32 X=62;X<66;++X){const auto& P=CoveragePixels[Y*128+X];CoverageMean+=(double(P.R)+P.G+P.B)/48.;CoverageAlpha+=P.A/16.;}
    Coverage->SetNumberField(TEXT("linear_rgb_mean"),CoverageMean);Coverage->SetNumberField(TEXT("inverse_opacity_mean"),CoverageAlpha);Coverage->SetStringField(TEXT("material"),CoverageMaterial->GetPathName());
    if(!PreservePixels(TEXT("coverage_control.f32"),CoveragePixels,Coverage))return Finish(false,TEXT("Cannot preserve coverage-control buffer."));Proof->SetObjectField(TEXT("coverage_control"),Coverage);
    if(!FMath::IsFinite(CoverageMean)||!FMath::IsFinite(CoverageAlpha)||FMath::Abs(CoverageMean-1)>.01||CoverageAlpha>.01)return Finish(false,TEXT("Known emissive cube receiver has no opaque coverage; lighting cases were not attempted."));
    bool Passed=true;
    for(double Height:{0.,700.})for(const TCHAR* ReceiverKind:{TEXT("opaque_receiver"),TEXT("water_receiver")}) {
        Receiver->SetActorLocation(FVector(0,0,Height*100-1));Backdrop->SetActorLocation(FVector(0,0,Height*100-101));Receiver->GetStaticMeshComponent()->SetMaterial(0,Materials[ReceiverKind]);
        // Light photons travel +X/down; the horizontal mirror reflection travels
        // +X/up. Put the camera on that reflected ray, opposite the light source.
        const FVector CameraPosition(10000,0,Height*100+10000*FMath::Tan(FMath::DegreesToRadians(Elevation)));Capture->SetWorldLocationAndRotation(CameraPosition,(FVector(0,0,Height*100)-CameraPosition).Rotation());
        double Baseline=0;
        for(int32 Mode=0;Mode<3;++Mode) {
            UMaterialInterface* Function=Mode==0?nullptr:Mode==1?Materials[TEXT("constant_light_function")]:HeightMaterial;Light->SetLightFunctionMaterial(Function);
            GetWorld()->SendAllEndOfFrameUpdates();FlushRenderingCommands();
            for(int32 Warmup=0;Warmup<2;++Warmup){Capture->bCameraCutThisFrame=true;Capture->CaptureScene();FlushRenderingCommands();}
            TArray<FLinearColor> Pixels;FReadSurfaceDataFlags Flags(RCM_MinMax);Flags.SetLinearToGamma(false);
            if(!Texture->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Pixels,Flags)||Pixels.Num()!=128*128)return Finish(false,TEXT("Cannot read isolated HDR buffer."));
            auto Row=MakeShared<FJsonObject>();const FString Name=FString::Printf(TEXT("%s_h%04d_lf%d"),ReceiverKind,int32(Height),Mode);
            TArray<uint8> Bytes;Bytes.Append(reinterpret_cast<const uint8*>("TTHDR001"),8);const uint32 Width=128;Bytes.Append(reinterpret_cast<const uint8*>(&Width),4);Bytes.Append(reinterpret_cast<const uint8*>(&Width),4);Bytes.Append(reinterpret_cast<const uint8*>(Pixels.GetData()),Pixels.Num()*sizeof(FLinearColor));
            const FString File=Name+TEXT(".f32");if(!FFileHelper::SaveArrayToFile(Bytes,*(Directory/File)))return Finish(false,TEXT("Cannot preserve raw HDR buffer."));
            double Mean=0,AlphaMean=0;bool Finite=true;for(int32 Y=62;Y<66;++Y)for(int32 X=62;X<66;++X){const auto& P=Pixels[Y*128+X];Finite&=FMath::IsFinite(P.R)&&FMath::IsFinite(P.G)&&FMath::IsFinite(P.B)&&FMath::IsFinite(P.A);Mean+=(double(P.R)+P.G+P.B)/48.;AlphaMean+=P.A/16.;}
            if(Mode==0)Baseline=Mean;const double Ratio=Baseline>0?Mean/Baseline:-1.;const double Expected=Mode==0?1.:Mode==1?.1:FMath::Exp(-2.995732273553991/Mor*FMath::Exp(-Height/ScaleHeight)*ScaleHeight/Sine);
            const bool Valid=Finite&&Baseline>1.e-6&&Ratio>=0&&Ratio<=1.1&&(FString(ReceiverKind)!=TEXT("opaque_receiver")||AlphaMean<.01);Passed&=Valid;
            Row->SetStringField(TEXT("receiver"),ReceiverKind);Row->SetNumberField(TEXT("height_m"),Height);Row->SetStringField(TEXT("light_function"),Mode==0?TEXT("none"):Mode==1?TEXT("constant_0.1"):TEXT("height_beer"));Row->SetStringField(TEXT("bound_material"),Function?Function->GetPathName():TEXT("none"));
            Row->SetNumberField(TEXT("linear_rgb_mean"),Mean);Row->SetNumberField(TEXT("baseline_linear_rgb_mean"),Baseline);Row->SetNumberField(TEXT("measured_ratio"),Ratio);Row->SetNumberField(TEXT("ideal_expected_ratio"),Expected);Row->SetBoolField(TEXT("valid_readback"),Valid);
            Row->SetNumberField(TEXT("inverse_opacity_mean"),AlphaMean);Row->SetArrayField(TEXT("receiver_bounds_origin_cm"),VectorJson(ReceiverMesh->Bounds.Origin));Row->SetArrayField(TEXT("receiver_bounds_extent_cm"),VectorJson(ReceiverMesh->Bounds.BoxExtent));Row->SetArrayField(TEXT("capture_location_cm"),VectorJson(Capture->GetComponentLocation()));
            Row->SetStringField(TEXT("file"),File);Row->SetStringField(TEXT("sha256"),SolarHash(Bytes));Row->SetNumberField(TEXT("bytes"),Bytes.Num());Row->SetNumberField(TEXT("light_function_atlas_index"),Light->SceneProxy?Light->SceneProxy->GetLightFunctionAtlasLightIndex():-1);
            Row->SetStringField(TEXT("interpretation"),Mode==0?TEXT("baseline"):FMath::Abs(Ratio-Expected)<.03?TEXT("attenuation_consistent_with_expected"):FMath::Abs(Ratio-1)<.03?TEXT("no_measurable_light_function_attenuation"):TEXT("other_response_requires_review"));Cases.Add(MakeShared<FJsonValueObject>(Row));
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOG_SOLAR_CASE receiver=%s height=%.1f mode=%d mean=%.12g ratio=%.12g expected=%.12g valid=%d"),ReceiverKind,Height,Mode,Mean,Ratio,Expected,Valid);
        }
    }
    // A separate section measures view extinction and incident extinction. The
    // original12 LF cases above intentionally had Fog showflag off (zero UBO).
    // No LF is assigned here, and the diagnostic owns the only visible fog.
    Light->SetLightFunctionMaterial(nullptr);SolarFogActor=GetWorld()->SpawnActor<AExponentialHeightFog>();
    if(!SolarFogActor)return Finish(false,TEXT("Cannot spawn isolated solar-fog component."));
    auto* SolarFog=SolarFogActor->GetComponent();SolarFog->SetMobility(EComponentMobility::Movable);SolarFogActor->SetActorLocation(FVector::ZeroVector);
    constexpr double Ln2=.69314718055994530942;const double Density=2.995732273553991/Mor/(.1*Ln2*Ln2),Falloff=10./(Ln2*ScaleHeight);
    SolarFog->SetFogDensity(float(Density));SolarFog->SetFogHeightFalloff(float(Falloff));SolarFog->SetSecondFogDensity(0);SolarFog->SetFogMaxOpacity(1);SolarFog->SetStartDistance(0);SolarFog->SetEndDistance(0);SolarFog->SetFogCutoffDistance(0);
    SolarFog->SetVolumetricFog(false);SolarFog->SetVolumetricFogExtinctionScale(float(2*Ln2*Ln2));SolarFog->SetFogInscatteringColor(FLinearColor::Black);SolarFog->SetDirectionalInscatteringColor(FLinearColor::Black);
    SolarFog->SkyAtmosphereAmbientContributionColorScale=FLinearColor::Black;SolarFog->SkyLightCaptureAffectsHeightFogStrength=0;SolarFog->InscatteringColorCubemap=nullptr;SolarFog->bOverrideLightColorsWithFogInscatteringColors=false;SolarFog->MarkRenderStateDirty();
    auto ActualFog=MakeShared<FJsonObject>();ActualFog->SetStringField(TEXT("component"),SolarFog->GetPathName());ActualFog->SetNumberField(TEXT("density"),SolarFog->FogDensity);ActualFog->SetNumberField(TEXT("height_falloff"),SolarFog->FogHeightFalloff);ActualFog->SetNumberField(TEXT("reference_local_z_cm"),SolarFog->GetComponentLocation().Z);ActualFog->SetNumberField(TEXT("second_density"),SolarFog->SecondFogData.FogDensity);ActualFog->SetBoolField(TEXT("volumetric_fog"),SolarFog->bEnableVolumetricFog);ActualFog->SetNumberField(TEXT("volumetric_extinction_scale"),SolarFog->VolumetricFogExtinctionScale);ActualFog->SetNumberField(TEXT("start_cm"),SolarFog->StartDistance);ActualFog->SetNumberField(TEXT("end_cm"),SolarFog->EndDistance);ActualFog->SetNumberField(TEXT("cutoff_cm"),SolarFog->FogCutoffDistance);ActualFog->SetNumberField(TEXT("max_opacity"),SolarFog->FogMaxOpacity);
    ActualFog->SetArrayField(TEXT("inscattering_linear_rgb"),VectorJson(FVector(SolarFog->FogInscatteringLuminance.R,SolarFog->FogInscatteringLuminance.G,SolarFog->FogInscatteringLuminance.B)));ActualFog->SetArrayField(TEXT("directional_inscattering_linear_rgb"),VectorJson(FVector(SolarFog->DirectionalInscatteringLuminance.R,SolarFog->DirectionalInscatteringLuminance.G,SolarFog->DirectionalInscatteringLuminance.B)));
    Proof->SetObjectField(TEXT("solar_fog_component_readback"),ActualFog);
    const auto* Profile=IConsoleManager::Get().FindConsoleVariable(TEXT("r.TruthFogSolar.Profile"));const int32 SolarProfile=Profile?Profile->GetInt():0;Proof->SetNumberField(TEXT("fog_solar_profile"),SolarProfile);
    TArray<TSharedPtr<FJsonValue>> FogSolarCases;
    for(double Height:{0.,700.})for(bool Unlit:{true,false}) {
        Receiver->SetActorLocation(FVector(0,0,Height*100-1));Backdrop->SetActorLocation(FVector(0,0,Height*100-101));Receiver->GetStaticMeshComponent()->SetMaterial(0,Unlit?CoverageMaterial:Materials[TEXT("water_receiver")]);
        const FVector CameraPosition(10000,0,Height*100+10000*FMath::Tan(FMath::DegreesToRadians(Elevation)));Capture->SetWorldLocationAndRotation(CameraPosition,(FVector(0,0,Height*100)-CameraPosition).Rotation());
        const double DistanceM=(CameraPosition-FVector(0,0,Height*100)).Length()/100.,RiseM=CameraPosition.Z/100.-Height;
        const double Beta=2.995732273553991/Mor*FMath::Exp(-Height/ScaleHeight),ViewTau=Beta*DistanceM*(-std::expm1(-RiseM/ScaleHeight))/(RiseM/ScaleHeight);
        const double ExpectedView=FMath::Exp(-ViewTau),ExpectedSolar=FMath::Exp(-Beta*ScaleHeight/Sine);
        auto Row=MakeShared<FJsonObject>();TSharedRef<FJsonObject> Buffers[2]={MakeShared<FJsonObject>(),MakeShared<FJsonObject>()};double Means[2]={0,0};bool Valid=true;
        for(int32 Enabled=0;Enabled<2;++Enabled) {
            Capture->ShowFlags.SetFog(Enabled!=0);Capture->ShowFlags.SetVolumetricFog(false);SolarFog->SetVisibility(Enabled!=0);GetWorld()->SendAllEndOfFrameUpdates();FlushRenderingCommands();
            for(int32 Warmup=0;Warmup<2;++Warmup){Capture->bCameraCutThisFrame=true;Capture->CaptureScene();FlushRenderingCommands();}
            TArray<FLinearColor> Pixels;FReadSurfaceDataFlags Flags(RCM_MinMax);Flags.SetLinearToGamma(false);if(!Texture->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Pixels,Flags)||Pixels.Num()!=128*128)return Finish(false,TEXT("Cannot read solar-fog HDR buffer."));
            for(int32 Y=62;Y<66;++Y)for(int32 X=62;X<66;++X){const auto& P=Pixels[Y*128+X];Valid&=FMath::IsFinite(P.R)&&FMath::IsFinite(P.G)&&FMath::IsFinite(P.B);Means[Enabled]+=(double(P.R)+P.G+P.B)/48.;}
            const FString File=FString::Printf(TEXT("solar_%s_h%04d_fog%d.f32"),Unlit?TEXT("unlit"):TEXT("water"),int32(Height),Enabled);if(!PreservePixels(File,Pixels,Buffers[Enabled]))return Finish(false,TEXT("Cannot preserve solar-fog HDR buffer."));
            if(Profile&&Profile->GetInt()!=SolarProfile)return Finish(false,TEXT("Solar shader profile changed during diagnostic."));
        }
        const double Ratio=Means[0]>0?Means[1]/Means[0]:-1,Expected=ExpectedView*(!Unlit&&SolarProfile==1?ExpectedSolar:1.);const double RelativeError=FMath::Abs(Ratio-Expected)/Expected;
        Valid&=Means[0]>1.e-6&&Ratio>=0&&Ratio<=1.01&&RelativeError<=.03;Passed&=Valid;
        Row->SetNumberField(TEXT("height_m"),Height);Row->SetStringField(TEXT("receiver"),Unlit?TEXT("unlit_control"):TEXT("water_receiver"));Row->SetStringField(TEXT("light_function"),TEXT("none"));Row->SetNumberField(TEXT("view_ray_length_m"),DistanceM);Row->SetArrayField(TEXT("camera_position_cm"),VectorJson(CameraPosition));Row->SetArrayField(TEXT("receiver_top_position_cm"),VectorJson(FVector(0,0,Height*100)));
        Row->SetNumberField(TEXT("off_linear_rgb_mean"),Means[0]);Row->SetNumberField(TEXT("on_linear_rgb_mean"),Means[1]);Row->SetNumberField(TEXT("measured_ratio"),Ratio);Row->SetNumberField(TEXT("expected_view_transmittance"),ExpectedView);Row->SetNumberField(TEXT("expected_solar_transmittance"),ExpectedSolar);Row->SetNumberField(TEXT("expected_ratio_for_profile"),Expected);Row->SetNumberField(TEXT("relative_error"),RelativeError);Row->SetNumberField(TEXT("profile_actual"),SolarProfile);Row->SetBoolField(TEXT("valid_readback"),Valid);Row->SetObjectField(TEXT("off_hdr"),Buffers[0]);Row->SetObjectField(TEXT("on_hdr"),Buffers[1]);FogSolarCases.Add(MakeShared<FJsonValueObject>(Row));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOG_SOLAR_INCIDENT_CASE receiver=%s height=%.1f profile=%d ratio=%.12g view=%.12g solar=%.12g expected=%.12g valid=%d"),Unlit?TEXT("unlit"):TEXT("water"),Height,SolarProfile,Ratio,ExpectedView,ExpectedSolar,Expected,Valid);
    }
    Proof->SetArrayField(TEXT("fog_solar_cases"),FogSolarCases);Proof->SetNumberField(TEXT("fog_solar_first_pass_relative_error_limit"),.03);
    Restore();bool Matches=true;TArray<TSharedPtr<FJsonValue>> RestoreRows;for(const auto* Override:Overrides){auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("name"),Override->Name);Row->SetNumberField(TEXT("original"),Override->Saved);Row->SetBoolField(TEXT("restored"),Override->Matches());RestoreRows.Add(MakeShared<FJsonValueObject>(Row));Matches&=Override->Matches();}
    for(const auto& Item:OtherFogs)Matches&=IsValid(Item.Key)&&Item.Key->IsVisible()==Item.Value;
    for(const auto& Item:OtherLights)Matches&=IsValid(Item.Key)&&Item.Key->IsVisible()==Item.Value;Proof->SetArrayField(TEXT("console_restore"),RestoreRows);Proof->SetBoolField(TEXT("light_and_console_restore_valid"),Matches);
    return Finish(Passed&&Matches);
}
