// MIT. Dataset optics v2: raw (lens-effect-free, linear half-float EXR) RGB for sensor models, and a true nadir
// orthographic ground-truth pass rendered from the same motion replay (third MRQ job after RGB and labels).
//   -TTRawOptics            vignette / film grain / bloom / scene fringe (chromatic aberration) / lens flare / eye
//                           adaptation off on the dataset camera and in the render-pass show flags; tone curve off;
//                           images/rgb/<frame>.exr (RGBA half, linear scene colour x physical camera exposure, ZIP).
//   -TTOrthoCamera=<json>   {center_e_m, center_n_m, height_m, width_m, px}: images/ortho/<frame>.exr, one unjittered
//                           sample per frame at mid-exposure, image up = north, right = east; images/ortho_camera.json
//                           and images/ortho_samples.csv describe the ground grid.
#include "TruthSimulation.h"
#include "TruthDatasetRenderPass.h"
#include "TruthAtmosphereGameOverrides.h"
#include "SceneView.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "Camera/CameraActor.h"
#include "CineCameraComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/DirectionalLight.h"
#include "Components/DirectionalLightComponent.h"
#include "EngineUtils.h"
#include "MoviePipelineQueueEngineSubsystem.h"
#include "MoviePipelinePrimaryConfig.h"
#include "MoviePipelineOutputSetting.h"
#include "MoviePipelineCameraSetting.h"
#include "MoviePipelineAntiAliasingSetting.h"
#include "MoviePipelineColorSetting.h"
#include "MoviePipelineGameOverrideSetting.h"
#include "MoviePipelineImageSequenceOutput.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Containers/Ticker.h"
#include "Serialization/JsonSerializer.h"

namespace {
bool SaveOpticsJson(const TSharedPtr<FJsonObject>& Object,const FString& Path) {
    FString Text;FJsonSerializer::Serialize(Object.ToSharedRef(),TJsonWriterFactory<>::Create(&Text));
    return FFileHelper::SaveStringToFile(Text,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
TMap<TWeakObjectPtr<UDirectionalLightComponent>,FLinearColor>& OrthoSavedDiscs(){static TMap<TWeakObjectPtr<UDirectionalLightComponent>,FLinearColor> V;return V;}
void WriteLine(FArchive* A,const FString& S){if(!A)return;FTCHARToUTF8 B(*S);A->Serialize((void*)B.Get(),B.Length());}
}

void ATruthSimulation::ApplyRawOptics(UCineCameraComponent* Cine) {
    if(!Cine)return;
    auto& PP=Cine->PostProcessSettings;
    PP.bOverride_VignetteIntensity=true;PP.VignetteIntensity=0.f;
    PP.bOverride_FilmGrainIntensity=true;PP.FilmGrainIntensity=0.f;
    PP.bOverride_BloomIntensity=true;PP.BloomIntensity=0.f;
    PP.bOverride_SceneFringeIntensity=true;PP.SceneFringeIntensity=0.f;
    PP.bOverride_LensFlareIntensity=true;PP.LensFlareIntensity=0.f;
    PP.bOverride_AutoExposureMethod=true;PP.AutoExposureMethod=EAutoExposureMethod::AEM_Manual;
    PP.bOverride_AutoExposureBias=true;PP.AutoExposureBias=0.f;
    auto Export=RunManifest?RunManifest->GetObjectField(TEXT("image_export")):nullptr;
    if(Export) {
        auto O=MakeShared<FJsonObject>();O->SetStringField(TEXT("version"),TEXT("truthtracks_dataset_optics_v2"));
        O->SetStringField(TEXT("disabled"),TEXT("vignette, film grain, bloom, scene fringe (chromatic aberration), lens flare, eye adaptation (manual physical exposure kept), filmic tone curve"));
        O->SetStringField(TEXT("rgb_encoding"),TEXT("OpenEXR RGBA half float, ZIP lossless; linear scene-referred colour times the physical camera exposure (ISO, shutter, f-number); no tone curve, no OCIO"));
        Export->SetObjectField(TEXT("raw_optics"),O);
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_RAW_OPTICS vignette=0 grain=0 bloom=0 fringe=0 flare=0 tone_curve=off"));
}

void ATruthSimulation::ConfigureRgbWriter(UMoviePipelinePrimaryConfig* Config,bool bLinear) {
    if(!bLinear){Config->FindOrAddSettingByClass(UMoviePipelineImageSequenceOutput_PNG::StaticClass());return;}
    auto* Color=Cast<UMoviePipelineColorSetting>(Config->FindOrAddSettingByClass(UMoviePipelineColorSetting::StaticClass()));
    if(Color)Color->bDisableToneCurve=true;else bDatasetWriteError=true;
    UClass* ExrClass=FindObject<UClass>(nullptr,TEXT("/Script/MovieRenderPipelineRenderPasses.MoviePipelineImageSequenceOutput_EXR"));
    UMoviePipelineSetting* Exr=ExrClass?Config->FindOrAddSettingByClass(ExrClass):nullptr;
    if(!Exr){bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_RAW_OPTICS_EXR_MISSING"));return;}
    const int64 Piz=3;   // EEXRCompressionFormat::ZIP (16 scanlines, lossless; tools/labels_v1.read_exr reads ZIP, not PIZ)
    if(auto* P=CastField<FEnumProperty>(ExrClass->FindPropertyByName(TEXT("Compression"))))P->GetUnderlyingProperty()->SetIntPropertyValue(P->ContainerPtrToValuePtr<void>(Exr),Piz);
    else if(auto* B=CastField<FByteProperty>(ExrClass->FindPropertyByName(TEXT("Compression"))))B->SetPropertyValue_InContainer(Exr,uint8(Piz));
    else bDatasetWriteError=true;
    if(auto* M=CastField<FBoolProperty>(ExrClass->FindPropertyByName(TEXT("bMultilayer"))))M->SetPropertyValue_InContainer(Exr,false);
}

bool ATruthSimulation::OrthoPhase(FMoviePipelineOutputData& Results) {
    if(Ortho.bRendering){bDatasetWriteError|=!FinishOrthoRender(Results);Results=Ortho.RgbResults;return false;}
    if(!Ortho.bEnabled||Ortho.bDone||bDatasetCancelled||bDatasetWriteError||!Results.bSuccess)return false;
    Ortho.RgbResults=Results;
    // Start on the next core tick: the previous executor is still unwinding inside this broadcast.
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateWeakLambda(this,[this](float){
        if(!StartOrthoRender()){
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_ORTHO_FAILED_TO_START"));
            Ortho.bDone=true;bDatasetWriteError=true;OnDatasetRenderFinished(Ortho.RgbResults);
        }
        return false;}),.2f);
    return true;
}

bool ATruthSimulation::StartOrthoRender() {
    auto* Subsystem=GEngine->GetEngineSubsystem<UMoviePipelineQueueEngineSubsystem>();
    auto* Cine=OverviewCamera?Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent()):nullptr;
    if(!Subsystem||Subsystem->IsRendering()||!DatasetSequence||!Cine)return false;
    const FString Dir=RunDirectory/TEXT("images");IFileManager::Get().MakeDirectory(*(Dir/TEXT("ortho")),true);
    Ortho.SampleFile.Reset(IFileManager::Get().CreateFileWriter(*(Dir/TEXT("ortho_samples.csv"))));if(!Ortho.SampleFile)return false;
    FString H=TEXT("frame,time_s,engine_sequence_time_s,ortho_width_m,ortho_height_m,camera_east_m,camera_north_m,camera_up_m");
    for(int R=0;R<3;++R)for(int C=0;C<4;++C)H+=FString::Printf(TEXT(",world_to_camera_%d%d"),R,C);WriteLine(Ortho.SampleFile.Get(),H+TEXT("\n"));
    Ortho.SavedMode=uint8(Cine->ProjectionMode.GetValue());Ortho.SavedOrthoWidth=Cine->OrthoWidth;Ortho.SavedNear=Cine->OrthoNearClipPlane;Ortho.SavedFar=Cine->OrthoFarClipPlane;
    Ortho.SavedAuto=Cine->bAutoCalculateOrthoPlanes;Ortho.SavedCamera=OverviewCamera->GetActorTransform();
    Cine->SetProjectionMode(ECameraProjectionMode::Orthographic);Cine->SetOrthoWidth(float(Ortho.WidthM*100.));Cine->SetAutoCalculateOrthoPlanes(false);
    // near_m / far_m from the request JSON (default 1 m / height + 2 km); used to clip camera-following effects.
    Cine->SetOrthoNearClipPlane(float(FMath::Max(.01,Ortho.NearM)*100.));Cine->SetOrthoFarClipPlane(float((Ortho.FarM>0?Ortho.FarM:Ortho.HeightM+2000.)*100.));
    // Sky Atmosphere draws each atmosphere light's disc (sun; the moon's is already black) composited over the scene;
    // under an orthographic projection all view rays are parallel and the disc lands at the frame centre, on top of
    // ships and sea (twilight: cut by the planet shadow). The nadir ground truth blanks the discs; lighting unchanged.
    OrthoSavedDiscs().Reset();
    for(TActorIterator<ADirectionalLight> It(GetWorld());It;++It)if(auto* L=Cast<UDirectionalLightComponent>(It->GetLightComponent()))
        if(L->bAtmosphereSunLight){OrthoSavedDiscs().Add(L,L->AtmosphereSunDiskColorScale);L->SetAtmosphereSunDiskColorScale(FLinearColor::Black);}
    Ortho.SavedSamples=ImageTemporalSamples;ImageTemporalSamples=1;Ortho.bRendering=true;Ortho.FramesRecorded=0;Ortho.LastFrame=-1;DatasetPreviousCameraTimeS=0;
    auto* Job=Subsystem->AllocateJob(DatasetSequence);Job->Map=FSoftObjectPath(GetWorld());Job->JobName=TEXT("TruthTracksOrtho");auto* Config=Job->GetConfiguration();
    auto* BaseGame=Cast<UMoviePipelineGameOverrideSetting>(Config->FindOrAddSettingByClass(UMoviePipelineGameOverrideSetting::StaticClass()));BaseGame->SetIsEnabled(false);
    auto* Game=Cast<UTruthAtmosphereGameOverrides>(Config->FindOrAddSettingByClass(UTruthAtmosphereGameOverrides::StaticClass()));Game->Simulation=this;Game->bUseLODZero=false;
    auto* Output=Cast<UMoviePipelineOutputSetting>(Config->FindOrAddSettingByClass(UMoviePipelineOutputSetting::StaticClass()));
    Output->OutputDirectory.Path=FPaths::ConvertRelativePathToFull(Dir);Output->OutputResolution=FIntPoint(Ortho.Px,Ortho.Px);
    Output->FileNameFormat=TEXT("ortho/{frame_number}");Output->ZeroPadFrameNumbers=6;Output->bUseCustomFrameRate=true;Output->OutputFrameRate=FFrameRate(ImageFps,1);Output->bOverrideExistingOutput=false;
    auto* Pass=Cast<UTruthDatasetRenderPass>(Config->FindOrAddSettingByClass(UTruthDatasetRenderPass::StaticClass()));Pass->Simulation=this;Pass->bStableSampling=true;Pass->bDisableMultisampleEffects=true;
    ConfigureRgbWriter(Config,bRawOptics);
    auto* AA=Cast<UMoviePipelineAntiAliasingSetting>(Config->FindOrAddSettingByClass(UMoviePipelineAntiAliasingSetting::StaticClass()));
    AA->SpatialSampleCount=1;AA->TemporalSampleCount=1;AA->bOverrideAntiAliasing=true;AA->AntiAliasingMethod=AAM_None;AA->EngineWarmUpCount=8;AA->RenderWarmUpCount=32;AA->bRenderWarmUpFrames=true;AA->bUseCameraCutForWarmUp=false;
    auto* Camera=Cast<UMoviePipelineCameraSetting>(Config->FindOrAddSettingByClass(UMoviePipelineCameraSetting::StaticClass()));Camera->ShutterTiming=EMoviePipelineShutterTiming::FrameOpen;
    if(bDatasetWriteError)return false;
    SetDatasetTimeS(0);
    Subsystem->OnRenderFinished.AddDynamic(this,&ATruthSimulation::OnDatasetRenderFinished);Subsystem->RenderJob(Job);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ORTHO_STARTED center_e=%.3f center_n=%.3f height_m=%.1f width_m=%.3f px=%d gsd_m=%.5f"),Ortho.CenterE,Ortho.CenterN,Ortho.HeightM,Ortho.WidthM,Ortho.Px,Ortho.WidthM/Ortho.Px);
    SetStatus(TEXT("Rendering the nadir orthographic ground-truth pass at mid-exposure."));
    return true;
}

void ATruthSimulation::RecordOrthoSample(const FMoviePipelineRenderPassMetrics& State,const FSceneView& View) {
    const int32 F=State.OutputState.OutputFrameNumber;
    if(F<0||F>=FMath::CeilToInt(DurationS*ImageFps-1e-8)||F==Ortho.LastFrame)return;
    Ortho.LastFrame=F;++Ortho.FramesRecorded;
    const auto P=View.ViewMatrices.GetViewToClip();const auto O=View.ViewMatrices.GetViewOrigin()/100;
    FString Line=FString::Printf(TEXT("%d,%.12f,%.12f,%.9f,%.9f,%.9f,%.9f,%.9f"),F,DatasetTimeS,DatasetSequenceTimeS,2./P.M[0][0]/100.,2./P.M[1][1]/100.,O.X,-O.Y,O.Z);
    const auto V=View.ViewMatrices.GetWorldToView();
    for(int Row=0;Row<3;++Row){const double Sign=Row==1?-1:1;Line+=FString::Printf(TEXT(",%.12f,%.12f,%.12f,%.12f"),Sign*V.M[0][Row],-Sign*V.M[1][Row],Sign*V.M[2][Row],Sign*V.M[3][Row]/100);}
    WriteLine(Ortho.SampleFile.Get(),Line+TEXT("\n"));bDatasetWriteError|=Ortho.SampleFile->IsError();
}

bool ATruthSimulation::FinishOrthoRender(const FMoviePipelineOutputData& Results) {
    Ortho.bRendering=false;Ortho.bDone=true;ImageTemporalSamples=Ortho.SavedSamples;
    if(auto* Cine=OverviewCamera?Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent()):nullptr) {
        Cine->SetProjectionMode(ECameraProjectionMode::Type(Ortho.SavedMode));Cine->SetOrthoWidth(Ortho.SavedOrthoWidth);Cine->SetAutoCalculateOrthoPlanes(Ortho.SavedAuto);
        Cine->SetOrthoNearClipPlane(Ortho.SavedNear);Cine->SetOrthoFarClipPlane(Ortho.SavedFar);OverviewCamera->SetActorTransform(Ortho.SavedCamera);
    }
    for(const auto& D:OrthoSavedDiscs())if(D.Key.IsValid())D.Key->SetAtmosphereSunDiskColorScale(D.Value);
    OrthoSavedDiscs().Reset();
    bool Ok=Results.bSuccess;
    if(Ortho.SampleFile){Ortho.SampleFile->Flush();Ok&=!Ortho.SampleFile->IsError();Ortho.SampleFile.Reset();}
    int32 Count=0;for(const auto& Shot:Results.ShotData)for(const auto& Pass:Shot.RenderPassData)for(const FString& Path:Pass.Value.FilePaths){++Count;Ok&=IFileManager::Get().FileSize(*Path)>0;}
    const int32 Expected=FMath::CeilToInt(DurationS*ImageFps-1e-8);Ok&=Count==Expected&&Ortho.FramesRecorded==Expected;
    auto M=MakeShared<FJsonObject>();
    M->SetStringField(TEXT("schema"),TEXT("truthtracks_ortho_camera_v1"));M->SetStringField(TEXT("status"),Ok?TEXT("complete"):TEXT("render_error"));
    M->SetNumberField(TEXT("center_e_m"),Ortho.CenterE);M->SetNumberField(TEXT("center_n_m"),Ortho.CenterN);M->SetNumberField(TEXT("camera_height_m"),Ortho.HeightM);M->SetNumberField(TEXT("near_m"),Ortho.NearM);M->SetNumberField(TEXT("far_m"),Ortho.FarM);
    M->SetNumberField(TEXT("width_m"),Ortho.WidthM);M->SetNumberField(TEXT("px"),Ortho.Px);M->SetNumberField(TEXT("gsd_m"),Ortho.WidthM/Ortho.Px);
    M->SetNumberField(TEXT("frames"),Ortho.FramesRecorded);M->SetNumberField(TEXT("expected_frames"),Expected);M->SetNumberField(TEXT("files"),Count);
    M->SetStringField(TEXT("pixel_convention"),TEXT("square image, row 0 = north edge, column 0 = west edge; pixel (c, r) centre at east = center_e + (c - (px-1)/2) gsd, north = center_n - (r - (px-1)/2) gsd; true orthographic projection along -up (no relief displacement, ship superstructure seen from directly above)"));
    M->SetStringField(TEXT("time"),TEXT("one unjittered sample per frame at frame/fps + exposure_s/2 (mid-exposure of the satellite RGB shutter); no AA, DOF or motion blur"));
    M->SetStringField(TEXT("files_pattern"),bRawOptics?TEXT("images/ortho/%06d.exr"):TEXT("images/ortho/%06d.png"));
    Ok&=SaveOpticsJson(M,RunDirectory/TEXT("images")/TEXT("ortho_camera.json"));
    if(RunManifest){auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("status"),Ok?TEXT("complete"):TEXT("render_error"));R->SetStringField(TEXT("manifest"),TEXT("images/ortho_camera.json"));RunManifest->SetObjectField(TEXT("ortho"),R);}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ORTHO_FINISHED success=%d frames=%d expected=%d files=%d"),Ok?1:0,Ortho.FramesRecorded,Expected,Count);
    return Ok;
}
