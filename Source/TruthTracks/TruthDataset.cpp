#include "TruthSimulation.h"
#include "TruthInfrastructure.h"
#include "TruthUrbanTreeSway.h"
#include "MoviePipelineGameOverrideSetting.h"
#include "TruthAtmosphereGameOverrides.h"
#include "TruthDatasetRenderPass.h"
#include "SceneView.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "Camera/CameraActor.h"
#include "CineCameraComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "LevelSequence.h"
#include "MovieScene.h"
#include "Tracks/MovieSceneDoubleTrack.h"
#include "Sections/MovieSceneDoubleSection.h"
#include "Tracks/MovieSceneCameraCutTrack.h"
#include "Sections/MovieSceneCameraCutSection.h"
#include "MoviePipelineQueueEngineSubsystem.h"
#include "MoviePipelinePrimaryConfig.h"
#include "MoviePipelineOutputSetting.h"
#include "MoviePipelineCameraSetting.h"
#include "MoviePipelineAntiAliasingSetting.h"
#include "MoviePipelineDeferredPasses.h"
#include "MoviePipelineImageSequenceOutput.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Containers/Ticker.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/Input/SEditableTextBox.h"

namespace {
constexpr int ReplayHz=120,SequenceHz=480000,HeaderBytes=24,RecordBytes=20;
bool SaveJson(const TSharedPtr<FJsonObject>& Object,const FString& Path) {
    FString Text;FJsonSerializer::Serialize(Object.ToSharedRef(),TJsonWriterFactory<>::Create(&Text));
    const FString Temp=Path+TEXT(".dataset.tmp");return FFileHelper::SaveStringToFile(Text,*Temp,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)&&IFileManager::Get().Move(*Path,*Temp,true,false,false,false);
}
TArray<TSharedPtr<FJsonValue>> Numbers(std::initializer_list<double> Values) {
    TArray<TSharedPtr<FJsonValue>> Result;for(double V:Values)Result.Add(MakeShared<FJsonValueNumber>(V));return Result;
}
}

bool ATruthSimulation::InitializeDatasetRecording() {
    DestroyGoogleTiles(TEXT("dataset recording"));  // demo-only third-party view: never in training captures
    bDatasetWriteError=false;bDatasetCancelled=false;DatasetStateCount=0;DatasetCachedIndex=-1;DatasetStateFile.Reset();DatasetAuditFile.Reset();DatasetSampleFile.Reset();
    // A second export in the same scene starts a new shutter history. Previous
    // sample times belong to a run, not to the lifetime of the scene materials.
    LakeLastSubmittedS=ForestGrassLastSubmittedS=ShrubLastSubmittedTimeS=TreeWindLastSubmittedTimeS=0;
    auto Fail=[&](const TCHAR* Message){bDatasetWriteError=true;RunManifest->SetStringField(TEXT("status"),TEXT("write_error"));RunManifest->SetStringField(TEXT("image_export_error"),Message);SaveJson(RunManifest,RunDirectory/TEXT("manifest.json"));SetStatus(Message);return false;};
    if(ImageWidthInput && (!LexTryParseString(ImageWidth,*ImageWidthInput->GetText().ToString())||!LexTryParseString(ImageHeight,*ImageHeightInput->GetText().ToString())||!LexTryParseString(ImageFps,*ImageFpsInput->GetText().ToString())||!LexTryParseString(ImageTemporalSamples,*ImageSamplesInput->GetText().ToString())))return Fail(TEXT("Enter integer image dimensions, frame rate and temporal sample count."));
    if(bConnectedTraffic)return Fail(TEXT("RGB replay currently requires native traffic. Connected-traffic image replay is pending."));
    if(ImageWidth<64||ImageHeight<64||ImageWidth>4096||ImageHeight>4096||ImageFps<1||ImageFps>120||ImageTemporalSamples<1||ImageTemporalSamples>64||ExposureS*ImageFps>1.000001||ExposureS*SequenceHz<ImageTemporalSamples)return Fail(TEXT("RGB requires 64-4096 px, 1-120 FPS, 1-64 temporal samples, exposure <= frame interval and at least one sequence tick per temporal sample."));
    const double HumanLastExposureEnd=(FMath::CeilToInt(DurationS*ImageFps-1e-8)-1)/double(ImageFps)+ExposureS;
    if(!Humans.IsEmpty()&&HumanClipDurationS+1e-8<HumanLastExposureEnd)return Fail(TEXT("Prepared human motion must cover the complete last image shutter, including a fractional final frame."));
    if(bStormEnabled&&ExposureS/ImageTemporalSamples>.25)return Fail(TEXT("Rain/lightning RGB requires shutter intervals of at most 250 ms per temporal sample. Increase temporal samples or shorten exposure."));
    DatasetStateFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("motion_replay.bin"))));
    if(!DatasetStateFile)return Fail(TEXT("Cannot create the motion replay file."));
    char Magic[8]={'T','T','R','P','L','Y','0','1'};DatasetStateFile->Serialize(Magic,8);int32 Count=Targets.Num(),Hz=ReplayHz;*DatasetStateFile<<Count<<Hz<<DatasetStateCount;
    auto Export=MakeShared<FJsonObject>();Export->SetStringField(TEXT("status"),TEXT("recording_motion"));Export->SetStringField(TEXT("renderer"),TEXT("UE Movie Render Queue, runtime in-process executor"));
    Export->SetNumberField(TEXT("width"),ImageWidth);Export->SetNumberField(TEXT("height"),ImageHeight);Export->SetNumberField(TEXT("frame_rate_hz"),ImageFps);Export->SetNumberField(TEXT("temporal_samples"),ImageTemporalSamples);Export->SetNumberField(TEXT("exposure_s"),ExposureS);
    if(FParse::Param(FCommandLine::Get(),TEXT("TTIndependentRenderSampling")))bStableRenderSampling=false;
    else if(FParse::Param(FCommandLine::Get(),TEXT("TTStableRenderSampling")))bStableRenderSampling=true;
    Export->SetBoolField(TEXT("stable_renderer_sampling"),bStableRenderSampling);
    Export->SetStringField(TEXT("stochastic_sampling_sequence"),bStableRenderSampling?TEXT("Repeat shutter-sample frame indices across output frames; fixed Monte Carlo pattern, not calibrated sensor noise"):TEXT("Standard MRQ advancing frame indices"));
    Export->SetStringField(TEXT("shutter"),TEXT("global, frame-open; each frame integrates [frame/fps, frame/fps + exposure_s]"));
    Export->SetStringField(TEXT("replay_file"),TEXT("motion_replay.bin"));Export->SetStringField(TEXT("replay_format"),TEXT("little endian: magic TTRPLY01[8], int32 target_count, int32 sample_hz, int64 state_count; then per time/target int32 path_index, float64 distance_m, float64 speed_mps"));
    Export->SetStringField(TEXT("replay_interpolation"),TEXT("120 Hz native route states; bounded cubic Hermite distance with endpoint speeds; body support and wheel pose re-evaluated at shutter sub-times"));
    Export->SetStringField(TEXT("limitations"),TEXT("RGB PNG only; fixed or two-pose camera path, uncalibrated tone mapping/optics/weather. Uniform global-shutter temporal quadrature, with velocity-buffer blur disabled; finite samples can produce strobing. No rolling shutter, sensor noise, depth/identity masks yet. Native Water and other engine-time effects need separate temporal validation."));
    Export->SetObjectField(TEXT("camera_path"),CameraPathManifest());
    RunManifest->SetObjectField(TEXT("image_export"),Export);return true;
}

void ATruthSimulation::RecordDatasetState() {
    if(!DatasetStateFile||bDatasetRendering)return;
    for(const auto& V:TrafficVehicles){int32 Path=int32(V.path);double Distance=V.distance,Speed=V.speed;*DatasetStateFile<<Path<<Distance<<Speed;}
    ++DatasetStateCount;bDatasetWriteError|=DatasetStateFile->IsError();
}

bool ATruthSimulation::FinishDatasetRecording(bool Complete,bool Failed) {
    if(!DatasetStateFile)return false;
    if(Complete&&!Failed) {
        const int Frames=FMath::CeilToInt(DurationS*ImageFps-1e-8);
        const double LastExposureEnd=(Frames-1)/double(ImageFps)+ExposureS;
        const int64 Needed=FMath::CeilToInt64(FMath::Max(Frame/30.,LastExposureEnd)*ReplayHz)+1;
        auto Saved=TrafficVehicles;
        while(DatasetStateCount<Needed){truthtraffic::step(TrafficPaths,TrafficVehicles,1./ReplayHz,&TrafficStepScratch);RecordDatasetState();}
        TrafficVehicles=MoveTemp(Saved);
    }
    DatasetStateFile->Seek(16);*DatasetStateFile<<DatasetStateCount;DatasetStateFile->Flush();bDatasetWriteError|=DatasetStateFile->IsError();DatasetStateFile.Reset();
    const auto Export=RunManifest->GetObjectField(TEXT("image_export"));Export->SetNumberField(TEXT("replay_states"),DatasetStateCount);Export->SetNumberField(TEXT("replay_bytes"),IFileManager::Get().FileSize(*(RunDirectory/TEXT("motion_replay.bin"))));
    if(!Complete||Failed||bDatasetWriteError){Export->SetStringField(TEXT("status"),TEXT("not_rendered_incomplete_or_failed_recording"));return false;}
    DatasetStateFile.Reset(IFileManager::Get().CreateFileReader(*(RunDirectory/TEXT("motion_replay.bin"))));
    if(!DatasetStateFile){bDatasetWriteError=true;Export->SetStringField(TEXT("status"),TEXT("replay_read_error"));return false;}
    bDatasetRendering=true;bDatasetRenderPending=true;Export->SetStringField(TEXT("status"),TEXT("rendering"));return true;
}

void ATruthSimulation::SetDatasetTimeS(double TimeS) {
    DatasetTimeS=TimeS;if(!bDatasetRendering||!DatasetStateFile)return;
    const double Time=FMath::Clamp(TimeS,0.,double(DatasetStateCount-1)/ReplayHz);
    const int64 Index=FMath::Min(FMath::FloorToInt64(Time*ReplayHz),DatasetStateCount-2);const double U=Time*ReplayHz-Index;
    if(Index!=DatasetCachedIndex) {
        bool ReadError=false;
        DatasetStateFile->Seek(HeaderBytes+Index*Targets.Num()*RecordBytes);DatasetStateA.resize(Targets.Num());DatasetStateB.resize(Targets.Num());
        for(auto* State:{&DatasetStateA,&DatasetStateB})for(auto& V:*State){int32 Path=0;*DatasetStateFile<<Path<<V.distance<<V.speed;V.path=Path;if(Path<0||Path>=int(TrafficPaths.size()))ReadError=true;}
        ReadError|=DatasetStateFile->IsError();
        if(ReadError){bDatasetWriteError=true;DatasetCachedIndex=-1;DatasetStateA.clear();DatasetStateB.clear();UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_REPLAY_READ_INVALID time=%.9f index=%lld"),Time,Index);}
        else DatasetCachedIndex=Index;
    }
    // Only an unreadable replay stops the replay. A validation failure elsewhere (bDatasetWriteError from a support,
    // cloud or sample check) already marks the run render_error; freezing every vehicle and actor from that shutter
    // sample on made the remaining frames show stopped traffic (B-roll, 2026-11-18).
    if(DatasetStateA.size()!=size_t(Targets.Num())||DatasetStateB.size()!=size_t(Targets.Num()))return;
    auto Visual=DatasetStateA;
    for(size_t I=0;I<Visual.size();++I) {
        const auto& A=DatasetStateA[I];const auto& B=DatasetStateB[I];
        if(A.distance<0||B.distance<0){Visual[I]=U<.5?A:B;continue;} // lanes_v1: trip enters/leaves the scene between states
        const double D=(2*U*U*U-3*U*U+1)*A.distance+(U*U*U-2*U*U+U)*A.speed/ReplayHz+(-2*U*U*U+3*U*U)*B.distance+(U*U*U-U*U)*B.speed/ReplayHz;
        Visual[I].distance=FMath::Clamp(D,FMath::Min(A.distance,B.distance),FMath::Max(A.distance,B.distance));Visual[I].speed=FMath::Lerp(A.speed,B.speed,U);
    }
    ApplyNativeVisuals(Visual);UpdateHumans(Time);TruthInfraUpdate(this,Time);UpdateWater(Time);UpdateGrass(Time);UpdateFleet(Time);UpdateNativeWind(Time);UpdateShrubs(Time);UpdateClouds(Time);UpdateWeather(Time);
}

void ATruthSimulation::PrepareDatasetRenderSample(FMoviePipelineRenderPassMetrics& State) {
    const bool Warmup=State.bDiscardResult||State.OutputState.bDiscardRenderResult;
    const double Time=Warmup?0.:State.OutputState.OutputFrameNumber/double(ImageFps)+(State.TemporalSampleIndex+.5)*ExposureS/ImageTemporalSamples;
    FTransform Camera=DatasetCameraAt(Time),Previous=DatasetCameraAt(Warmup?0:DatasetPreviousCameraTimeS);
    if(Ortho.bRendering){   // nadir orthographic pass: fixed pose over the scene centre, image up = north
        Camera=Previous=FTransform(FRotator(-90.,-90.,0.),FVector(Ortho.CenterE*100.,-Ortho.CenterN*100.,Ortho.HeightM*100.));
    }
    OverviewCamera->SetActorTransform(Camera);
    SetDatasetTimeS(Time);
    UpdateCropScatterStreaming();   // scatter tiles for this exact shutter camera (no-op when it moved < 1 m)
    // MRQ caches these before this hook. Updating only the actor would leave the
    // submitted view at engine sequence time instead of exact shutter time.
    State.FrameInfo.CurrViewLocation=Camera.GetLocation();State.FrameInfo.CurrViewRotation=Camera.Rotator();
    State.FrameInfo.PrevViewLocation=Previous.GetLocation();State.FrameInfo.PrevViewRotation=Previous.Rotator();
    DatasetPreviousCameraTimeS=Time;
}

void ATruthSimulation::RecordDatasetRenderSample(const FMoviePipelineRenderPassMetrics& State,const FSceneView& View) {
    if(IsLabelRendering()){RecordLabelSample(State,View);return;}   // dataset labels v1 (TruthLabels.cpp)
    if(Ortho.bRendering){RecordOrthoSample(State,View);return;}    // dataset optics v2 ortho pass (TruthDatasetOptics.cpp)
    if(!DatasetSampleFile||State.OutputState.OutputFrameNumber<0||State.OutputState.OutputFrameNumber>=FMath::CeilToInt(DurationS*ImageFps-1e-8))return;
    RecordVesselWakeSample(State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS);
    RecordCoastalOpticalSample(State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS);
    RecordSpectralOceanSample(State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS);
    RecordCloudSample(State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS);
    RecordStormSample(State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS);
    RecordHumanRenderSample(State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS);
    if(UrbanTreeSwayState&&!UrbanTreeSwayState->Sample(State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS,ShrubTimeS,ShrubPreviousTimeS,bShrubWindEnabled?1.:0.))bDatasetWriteError=true;
    if(ForestGrassProvenance.IsValid()){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOREST_GRASS_SAMPLE frame=%d sample=%d current=%.9f previous=%.9f"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,ForestGrassTimeS,ForestGrassPreviousTimeS);ForestGrassLastSubmittedS=ForestGrassTimeS;}
    if(!InlandWaterMaterials.IsEmpty()||!WetlandWaterMaterials.IsEmpty()){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LAKE_SAMPLE frame=%d sample=%d current=%.9f previous=%.9f"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,LakeTimeS,LakePreviousTimeS);LakeLastSubmittedS=LakeTimeS;}
    if(bNativeWindActive){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WIND_SAMPLE frame=%d sample=%d current=%.9f previous=%.9f"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,TreeWindTimeS,TreeWindPreviousTimeS);TreeWindLastSubmittedTimeS=TreeWindTimeS;}
    if(ShrubProvenance.IsValid()||UnderstoryProvenance.IsValid()||!WetlandTreeMaterials.IsEmpty()){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SHRUB_SAMPLE frame=%d sample=%d current=%.9f previous=%.9f"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,ShrubTimeS,ShrubPreviousTimeS);ShrubLastSubmittedTimeS=ShrubTimeS;}
    if(FParse::Param(FCommandLine::Get(),TEXT("TTTreeRootAudit"))&&!WetlandTreeMaterials.IsEmpty()) {
        int32 Pine=0,Missing=0;double CurrentError=0,PreviousError=0,StrengthError=0;
        for(const auto& Material:WetlandTreeMaterials) {
            float Current=0,Previous=0,Strength=0;
            if(!Material||!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ShrubTime")),Current)||
               !Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ShrubPreviousTime")),Previous)||
               !Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ShrubWindStrength")),Strength)){++Missing;continue;}
            Pine+=Material->GetMaterial()->GetPathName().StartsWith(TEXT("/Game/Vegetation/Pines/"));
            CurrentError=FMath::Max(CurrentError,FMath::Abs(double(Current)-ShrubTimeS));
            PreviousError=FMath::Max(PreviousError,FMath::Abs(double(Previous)-ShrubPreviousTimeS));
            StrengthError=FMath::Max(StrengthError,FMath::Abs(double(Strength)-(bShrubWindEnabled?1.:0.)));
        }
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SWAY_MATERIAL_SAMPLE frame=%d sample=%d materials=%d pine=%d current_error=%.9f previous_error=%.9f strength_error=%.9f missing=%d"),
            State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,WetlandTreeMaterials.Num(),Pine,CurrentError,PreviousError,StrengthError,Missing);
        bDatasetWriteError|=Missing>0||CurrentError>1e-5||PreviousError>1e-5||StrengthError>1e-6;
    }
    // This hook precedes MRQ's HackAddTemporalAAProjectionJitter. The separate
    // NoAA cache is not initialized yet here; read the constructed projection.
    const auto P=View.ViewMatrices.GetViewToClip();const auto Origin=View.ViewMatrices.GetViewOrigin()/100;
    const double W=View.UnscaledViewRect.Width(),H=View.UnscaledViewRect.Height();
    FString Line=FString::Printf(TEXT("%d,%d,%.12f,%.12f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS,DatasetSequenceTimeS,P.M[0][0]*W*.5,P.M[1][1]*H*.5,(P.M[2][0]+1)*W*.5-.5,(1-P.M[2][1])*H*.5-.5,Origin.X,-Origin.Y,Origin.Z,ReadWaterLevelM());
    // Read the actual renderer view matrix, converting UE centimetres/ESU to
    // ENU metres and view right/up/forward to optical right/down/forward.
    const auto V=View.ViewMatrices.GetWorldToView();
    for(int Row=0;Row<3;++Row){const double Sign=Row==1?-1:1;Line+=FString::Printf(TEXT(",%.12f,%.12f,%.12f,%.12f"),Sign*V.M[0][Row],-Sign*V.M[1][Row],Sign*V.M[2][Row],Sign*V.M[3][Row]/100);}
    Line+=TEXT("\n");
    FTCHARToUTF8 Bytes(*Line);DatasetSampleFile->Serialize((void*)Bytes.Get(),Bytes.Length());bDatasetWriteError|=DatasetSampleFile->IsError();
    if(DatasetAuditFile) {
        FString Lines;
        for(const auto& Target:Targets){const auto Position=Target.Mesh->GetComponentLocation()/100;const auto Q=Target.Mesh->GetComponentQuat();Lines+=FString::Printf(TEXT("%d,%d,%.12f,%s,%.9f,%.9f,%.9f,%.12f,%.12f,%.12f,%.12f\n"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS,*Target.Id,Position.X,-Position.Y,Position.Z,-Q.X,Q.Y,-Q.Z,Q.W);}
        for(const auto& Target:FleetTargets){const auto Position=Target.Root->GetComponentLocation()/100;const auto Q=Target.Root->GetComponentQuat();Lines+=FString::Printf(TEXT("%d,%d,%.12f,%s,%.9f,%.9f,%.9f,%.12f,%.12f,%.12f,%.12f\n"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS,*Target.Id,Position.X,-Position.Y,Position.Z,-Q.X,Q.Y,-Q.Z,Q.W);}
        for(const auto& Target:FleetTargets)for(const auto& Rotor:Target.Rotors){const auto Position=Rotor.Mesh->GetComponentLocation()/100;const auto Q=Rotor.Mesh->GetComponentQuat();Lines+=FString::Printf(TEXT("%d,%d,%.12f,%s,%.9f,%.9f,%.9f,%.12f,%.12f,%.12f,%.12f\n"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,DatasetTimeS,*Rotor.Id,Position.X,-Position.Y,Position.Z,-Q.X,Q.Y,-Q.Z,Q.W);}
        FTCHARToUTF8 Data(*Lines);DatasetAuditFile->Serialize((void*)Data.Get(),Data.Length());
    }
}

void ATruthSimulation::StartDatasetRender() {
    DestroyGoogleTiles(TEXT("dataset render"));  // MRQ must never see Google tiles (TruthGoogleTiles.cpp)
    auto* Subsystem=GEngine->GetEngineSubsystem<UMoviePipelineQueueEngineSubsystem>();
    if(!Subsystem||Subsystem->IsRendering()){bDatasetWriteError=true;OnDatasetRenderFinished(FMoviePipelineOutputData());return;}
    auto* Cine=Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent());OriginalSensorHeight=Cine->Filmback.SensorHeight;
    auto Filmback=Cine->Filmback;Filmback.SensorHeight=Filmback.SensorWidth*ImageHeight/ImageWidth;Cine->SetFilmback(Filmback);
    Cine->PostProcessSettings.bOverride_MotionBlurAmount=true;Cine->PostProcessSettings.MotionBlurAmount=ExposureS*ImageFps;Cine->PostProcessSettings.MotionBlurTargetFPS=ImageFps;
    bRawOptics=FParse::Param(FCommandLine::Get(),TEXT("TTRawOptics"));if(bRawOptics)ApplyRawOptics(Cine);   // dataset optics v2 (TruthDatasetOptics.cpp)
    {Ortho=FOrthoCamera();FString O;if(FParse::Value(FCommandLine::Get(),TEXT("TTOrthoCamera="),O)){
        TSharedPtr<FJsonObject> J;FString Text;
        if(!FFileHelper::LoadFileToString(Text,*O)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),J)||!J){bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_ORTHO_INVALID %s"),*O);}
        else{Ortho.bEnabled=true;Ortho.CenterE=J->GetNumberField(TEXT("center_e_m"));Ortho.CenterN=J->GetNumberField(TEXT("center_n_m"));Ortho.HeightM=J->GetNumberField(TEXT("height_m"));
             Ortho.WidthM=J->GetNumberField(TEXT("width_m"));Ortho.Px=int32(J->GetNumberField(TEXT("px")));J->TryGetNumberField(TEXT("near_m"),Ortho.NearM);J->TryGetNumberField(TEXT("far_m"),Ortho.FarM);
             if(Ortho.Px<64||Ortho.Px>8192||Ortho.WidthM<1||Ortho.HeightM<10){bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_ORTHO_INVALID values"));}}}}
    const int OutputFrames=FMath::CeilToInt(DurationS*ImageFps-1e-8),EndTick=FMath::RoundToInt(double(OutputFrames)/ImageFps*SequenceHz);
    DatasetSequence=NewObject<ULevelSequence>(this,NAME_None,RF_Transient);DatasetSequence->Initialize();auto* Scene=DatasetSequence->GetMovieScene();
    Scene->SetTickResolutionDirectly(FFrameRate(SequenceHz,1));Scene->SetDisplayRate(FFrameRate(ImageFps,1));Scene->SetPlaybackRange(0,EndTick);
    const FGuid SimId=Scene->AddPossessable(TEXT("TruthTracks clock"),GetClass());DatasetSequence->BindPossessableObject(SimId,*this,GetWorld());
    auto* Clock=Scene->AddTrack<UMovieSceneDoubleTrack>(SimId);Clock->SetPropertyNameAndPath(GET_MEMBER_NAME_CHECKED(ATruthSimulation,DatasetSequenceTimeS),TEXT("DatasetSequenceTimeS"));
    auto* Section=Cast<UMovieSceneDoubleSection>(Clock->CreateNewSection());Section->SetRange(TRange<FFrameNumber>::All());Section->GetChannel().AddLinearKey(0,0.);Section->GetChannel().AddLinearKey(EndTick,double(OutputFrames)/ImageFps);Clock->AddSection(*Section);
    const FGuid CameraId=Scene->AddPossessable(TEXT("TruthTracks camera"),OverviewCamera->GetClass());DatasetSequence->BindPossessableObject(CameraId,*OverviewCamera,GetWorld());
    auto* Cuts=Scene->AddCameraCutTrack(UMovieSceneCameraCutTrack::StaticClass());auto* Cut=Cast<UMovieSceneCameraCutSection>(Cuts->CreateNewSection());Cut->SetRange(TRange<FFrameNumber>(0,EndTick));Cut->SetCameraBindingID(UE::MovieScene::FRelativeObjectBindingID(CameraId));Cuts->AddSection(*Cut);
    auto* Job=Subsystem->AllocateJob(DatasetSequence);Job->Map=FSoftObjectPath(GetWorld());Job->JobName=TEXT("TruthTracksRGB");auto* Config=Job->GetConfiguration();
    // MRQ otherwise installs transient defaults that force every foliage
    // instance to LOD0, exceeding HISM's triangle limit in dense wide views.
    // The engine also creates a transient base GameOverride when its exact
    // class is absent. Keep an explicitly disabled base entry so only our
    // wrapped instance applies/unwinds those defaults.
    auto* BaseGame=Cast<UMoviePipelineGameOverrideSetting>(Config->FindOrAddSettingByClass(UMoviePipelineGameOverrideSetting::StaticClass()));BaseGame->SetIsEnabled(false);
    auto* Game=Cast<UTruthAtmosphereGameOverrides>(Config->FindOrAddSettingByClass(UTruthAtmosphereGameOverrides::StaticClass()));Game->Simulation=this;
    Game->bUseLODZero=false;
    RunManifest->GetObjectField(TEXT("image_export"))->SetStringField(TEXT("lod_policy"),TEXT("Authored screen-size mesh/foliage LODs; MRQ force-LOD0 disabled. Native terrain retains its separate contact-preserving LOD policy."));
    auto* Output=Cast<UMoviePipelineOutputSetting>(Config->FindOrAddSettingByClass(UMoviePipelineOutputSetting::StaticClass()));Output->OutputDirectory.Path=FPaths::ConvertRelativePathToFull(RunDirectory/TEXT("images"));Output->OutputResolution=FIntPoint(ImageWidth,ImageHeight);Output->FileNameFormat=TEXT("rgb/{frame_number}");Output->ZeroPadFrameNumbers=6;Output->bUseCustomFrameRate=true;Output->OutputFrameRate=FFrameRate(ImageFps,1);Output->bOverrideExistingOutput=false;
    auto* Pass=Cast<UTruthDatasetRenderPass>(Config->FindOrAddSettingByClass(UTruthDatasetRenderPass::StaticClass()));Pass->Simulation=this;Pass->bStableSampling=bStableRenderSampling;ConfigureRgbWriter(Config,bRawOptics);
    auto* AA=Cast<UMoviePipelineAntiAliasingSetting>(Config->FindOrAddSettingByClass(UMoviePipelineAntiAliasingSetting::StaticClass()));AA->SpatialSampleCount=1;AA->TemporalSampleCount=ImageTemporalSamples;AA->bOverrideAntiAliasing=true;AA->AntiAliasingMethod=AAM_None;AA->EngineWarmUpCount=32;AA->RenderWarmUpCount=32;AA->bRenderWarmUpFrames=true;AA->bUseCameraCutForWarmUp=false;
    { // Warm-up at the first shutter pose (PrepareDatasetRenderSample: discarded samples render at dataset time 0; MRQ flags a
      // camera cut only on the first warm-up sample, so history carries into output frame 0). 32 is enough: 32 vs 192
      // gave identical frames (grass extension v1 check); -TTRenderWarmUp=N / env TT_RENDER_WARMUP overrides.
        int32 WarmUp=32;FString Env=FPlatformMisc::GetEnvironmentVariable(TEXT("TT_RENDER_WARMUP"));if(!Env.IsEmpty())LexFromString(WarmUp,*Env);
        FParse::Value(FCommandLine::Get(),TEXT("TTRenderWarmUp="),WarmUp);AA->RenderWarmUpCount=FMath::Clamp(WarmUp,0,2048);
        RunManifest->GetObjectField(TEXT("image_export"))->SetNumberField(TEXT("render_warm_up_frames"),AA->RenderWarmUpCount);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_DATASET_WARMUP engine=%d render=%d"),AA->EngineWarmUpCount,AA->RenderWarmUpCount);
    }
    { // Opt-in temporal upscaler history across output frames (-TTImageAA=TSR or env TT_IMAGE_AA=TSR): sub-pixel foliage
      // otherwise re-aliases independently every frame (crawling/shimmer in camera moves with few temporal samples).
        FString Mode;FParse::Value(FCommandLine::Get(),TEXT("TTImageAA="),Mode);if(Mode.IsEmpty())Mode=FPlatformMisc::GetEnvironmentVariable(TEXT("TT_IMAGE_AA"));
        if(Mode.Equals(TEXT("TSR"),ESearchCase::IgnoreCase)){AA->AntiAliasingMethod=AAM_TSR;RunManifest->GetObjectField(TEXT("image_export"))->SetStringField(TEXT("anti_aliasing"),TEXT("TSR"));}
        else if(Mode.Equals(TEXT("TAA"),ESearchCase::IgnoreCase)){AA->AntiAliasingMethod=AAM_TemporalAA;RunManifest->GetObjectField(TEXT("image_export"))->SetStringField(TEXT("anti_aliasing"),TEXT("TAA"));}
    }
    auto* Camera=Cast<UMoviePipelineCameraSetting>(Config->FindOrAddSettingByClass(UMoviePipelineCameraSetting::StaticClass()));Camera->ShutterTiming=EMoviePipelineShutterTiming::FrameOpen;
    auto Calibration=MakeShared<FJsonObject>();const double FocalPixels=Cine->CurrentFocalLength/Filmback.SensorWidth*ImageWidth;
    Calibration->SetStringField(TEXT("pixel_convention"),TEXT("top-left pixel centre (0,0), x right, y down; perspective without distortion; manifest extrinsics at path time zero, per-sample extrinsics in image_samples.csv"));Calibration->SetArrayField(TEXT("intrinsics_row_major"),Numbers({FocalPixels,0,(ImageWidth-1)/2.,0,FocalPixels,(ImageHeight-1)/2.,0,0,1}));
    const FVector P=OverviewCamera->GetActorLocation()/100,R=OverviewCamera->GetActorRightVector(),D=-OverviewCamera->GetActorUpVector(),F=OverviewCamera->GetActorForwardVector();
    Calibration->SetArrayField(TEXT("world_enu_m_to_camera_right_down_forward"),Numbers({R.X,-R.Y,R.Z,-FVector::DotProduct(R,P),D.X,-D.Y,D.Z,-FVector::DotProduct(D,P),F.X,-F.Y,F.Z,-FVector::DotProduct(F,P)}));
    Calibration->SetNumberField(TEXT("active_sensor_width_mm"),Filmback.SensorWidth);Calibration->SetNumberField(TEXT("active_sensor_height_mm"),Filmback.SensorHeight);Calibration->SetNumberField(TEXT("focal_length_mm"),Cine->CurrentFocalLength);Calibration->SetStringField(TEXT("sensor_extent_policy"),TEXT("Preserve sensor width and horizontal field of view; active sensor height follows output aspect ratio"));
    RunManifest->GetObjectField(TEXT("image_export"))->SetObjectField(TEXT("camera"),Calibration);
    RunManifest->GetObjectField(TEXT("image_export"))->SetStringField(TEXT("sample_metadata"),TEXT("image_samples.csv records render-time simulation samples, engine sequence time, unjittered intrinsics, camera origins and full world-to-camera extrinsics. Native motion/grass/runtime-water samples are placed at exact frame-open quadrature times immediately before MRQ submission; engine sequence time may differ due to tick quantization."));
    FString Frames=TEXT("frame,open_time_s,close_time_s,rgb_file\n");for(int I=0;I<OutputFrames;++I)Frames+=FString::Printf(TEXT("%d,%.12f,%.12f,images/rgb/%06d.%s\n"),I,double(I)/ImageFps,double(I)/ImageFps+ExposureS,I,bRawOptics?TEXT("exr"):TEXT("png"));
    bDatasetWriteError|=!FFileHelper::SaveStringToFile(Frames,*(RunDirectory/TEXT("image_frames.csv")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
    DatasetSampleFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("image_samples.csv"))));
    if(DatasetSampleFile){
        const bool Navd=WaterLevelManifest()->GetStringField(TEXT("datum")).Replace(TEXT(" "),TEXT("")).Contains(TEXT("NAVD88"));
        FString H=FString(TEXT("frame,temporal_sample,time_s,engine_sequence_time_s,fx,fy,cx,cy,camera_east_m,camera_north_m,camera_up_m,"))+(Navd?TEXT("water_plane_navd88_m"):TEXT("water_plane_source_datum_m"));
        for(int Row=0;Row<3;++Row)for(int Col=0;Col<4;++Col)H+=FString::Printf(TEXT(",world_to_camera_%d%d"),Row,Col);H+=TEXT("\n");
        FTCHARToUTF8 Bytes(*H);DatasetSampleFile->Serialize((void*)Bytes.Get(),Bytes.Length());
    }else bDatasetWriteError=true;
    if(bDatasetTest){DatasetAuditFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("image_replay_audit.csv"))));if(DatasetAuditFile){const FString H=TEXT("frame,temporal_sample,time_s,target_id,east_m,north_m,up_m,qx,qy,qz,qw\n");FTCHARToUTF8 Bytes(*H);DatasetAuditFile->Serialize((void*)Bytes.Get(),Bytes.Length());}else bDatasetWriteError=true;}
    if(bDatasetWriteError){OnDatasetRenderFinished(FMoviePipelineOutputData());return;}
    SetDatasetTimeS(0);if(!SaveJson(RunManifest,RunDirectory/TEXT("manifest.json"))){bDatasetWriteError=true;OnDatasetRenderFinished(FMoviePipelineOutputData());return;}Subsystem->OnRenderFinished.AddDynamic(this,&ATruthSimulation::OnDatasetRenderFinished);Subsystem->RenderJob(Job);
    SetStatus(TEXT("Rendering RGB frames from the recorded simulation. Motion is fixed; output speed depends on quality settings."));
    // MRQ can pause world ticks; trigger the test through the core ticker, like
    // Slate input, and never cancel reentrantly inside a render-pass callback.
    double CancelAfter=-1;
    if(bDatasetTest&&FParse::Value(FCommandLine::Get(),TEXT("TTDatasetCancelAfter="),CancelAfter)&&CancelAfter>=0) {
        FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateWeakLambda(this,[this,CancelAfter](float){
            if(!bDatasetRendering)return false;
            if(DatasetTimeS>=CancelAfter){CancelDatasetRender();return false;}
            return true;
        }));
    }
}

void ATruthSimulation::OnDatasetRenderFinished(FMoviePipelineOutputData Results) {
    if(auto* Subsystem=GEngine->GetEngineSubsystem<UMoviePipelineQueueEngineSubsystem>())Subsystem->OnRenderFinished.RemoveDynamic(this,&ATruthSimulation::OnDatasetRenderFinished);
    if(LabelPhase(Results))return;   // dataset labels v1 (TruthLabels.cpp): -TTLabels renders the label pass, then finishes here
    if(OrthoPhase(Results))return;   // dataset optics v2: -TTOrthoCamera renders the nadir orthographic pass, then finishes here
    int Count=0;for(const auto& Shot:Results.ShotData)for(const auto& Pass:Shot.RenderPassData)for(const FString& Path:Pass.Value.FilePaths){++Count;if(IFileManager::Get().FileSize(*Path)<=0)bDatasetWriteError=true;}
    const int Expected=FMath::CeilToInt(DurationS*ImageFps-1e-8);const bool Passed=Results.bSuccess&&!bDatasetWriteError&&Count==Expected;
    DatasetStateFile.Reset();if(DatasetAuditFile){DatasetAuditFile->Flush();bDatasetWriteError|=DatasetAuditFile->IsError();DatasetAuditFile.Reset();}
    if(DatasetSampleFile){DatasetSampleFile->Flush();bDatasetWriteError|=DatasetSampleFile->IsError();DatasetSampleFile.Reset();}
    if(VesselWakeSampleFile){VesselWakeSampleFile->Flush();bDatasetWriteError|=VesselWakeSampleFile->IsError();VesselWakeSampleFile.Reset();}
    if(CloudSampleFile){CloudSampleFile->Flush();bDatasetWriteError|=CloudSampleFile->IsError();CloudSampleFile.Reset();}
    if(StormSampleFile){StormSampleFile->Flush();bDatasetWriteError|=StormSampleFile->IsError();StormSampleFile.Reset();}
    if(HumanRenderSampleFile){HumanRenderSampleFile->Flush();bDatasetWriteError|=HumanRenderSampleFile->IsError();HumanRenderSampleFile.Reset();}
    CloseRiderFiles();
    if(UrbanTreeSwayState&&!UrbanTreeSwayState->Close())bDatasetWriteError=true;
    if(!ConfigureAtmosphereDataset(false))bDatasetWriteError=true;
    const bool Success=Passed&&!bDatasetWriteError&&!bDatasetCancelled;bDatasetRendering=false;bDatasetRenderPending=false;
    OverviewCamera->SetActorTransform(ActiveCameraStart);
    auto Export=RunManifest->GetObjectField(TEXT("image_export"));Export->SetStringField(TEXT("status"),bDatasetCancelled?TEXT("cancelled"):Success?TEXT("complete"):TEXT("render_error"));Export->SetNumberField(TEXT("actual_frames"),Count);Export->SetNumberField(TEXT("expected_frames"),Expected);RunManifest->SetStringField(TEXT("status"),bDatasetCancelled?TEXT("image_render_cancelled"):Success?TEXT("complete"):TEXT("image_render_error"));
    AnnotateDatasetSession();   // dataset sessions v1 (TruthDatasetSession.cpp)
    const bool Saved=SaveJson(RunManifest,RunDirectory/TEXT("manifest.json"));
    if(auto* Cine=Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent())){auto Filmback=Cine->Filmback;Filmback.SensorHeight=OriginalSensorHeight;Cine->SetFilmback(Filmback);Cine->PostProcessSettings.MotionBlurAmount=ExposureS*30;Cine->PostProcessSettings.MotionBlurTargetFPS=30;}
    SetStatus(FString::Printf(TEXT("%s: %d/%d RGB frames, tracks and camera metadata in %s"),Success&&Saved?TEXT("Dataset saved"):bDatasetCancelled&&Saved?TEXT("Image export cancelled; partial output retained"):TEXT("Image export failed"),Count,Expected,*RunDirectory));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_IMAGES_FINISHED success=%d frames=%d expected=%d"),Success&&Saved,Count,Expected);
    if(bDatasetTest&&Success&&Saved&&--DatasetRepeatRemaining>0) {
        if(bDatasetWakeResetTest){ShipCount=DatasetRepeatRemaining==2?0:WakeResetShipCount;LargeShipCount=DatasetRepeatRemaining==2?0:WakeResetLargeShipCount;}
        FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateWeakLambda(this,[this](float){StartRun(true);return false;}),.5f);return;
    }
    if(bDatasetTest&&AdvanceDatasetSession(Success&&Saved))return;   // next clip of a -TTDatasetSession
    if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,Success&&Saved?0:3);
}

void ATruthSimulation::CancelDatasetRender() {
    if(!bDatasetRendering)return;bDatasetCancelled=true;
    if(auto* Subsystem=GEngine->GetEngineSubsystem<UMoviePipelineQueueEngineSubsystem>())if(auto* Executor=Subsystem->GetActiveExecutor()){Executor->CancelAllJobs();return;}
    OnDatasetRenderFinished(FMoviePipelineOutputData());
}
