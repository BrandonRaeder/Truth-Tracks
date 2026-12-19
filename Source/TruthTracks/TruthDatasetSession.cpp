// MIT. Dataset sessions v1: one Unreal process renders several dataset clips of ONE loaded scene.
//
// -TTDatasetSession=<session.json> (tools/run_dataset_v2.py): {"schema": "truthtracks_dataset_session_v1", "session_id": ...,
// "clips": [{"id": <clip id>, "command_line": <the complete Unreal argument list of that clip>}, ...]}. The process starts with
// clip 0's argument list. After every successfully saved clip the global command line is replaced by the next clip's argument
// list and every per-clip runtime input is re-read from it exactly as BeginPlay / StartRun read it in a fresh process
// (camera exposure / optics, UTC, fog, clouds, storm, weather v1/v2 incl. surface masks and street-lighting supplement,
// vehicle / crowd / camera-path / label options); members that a fresh process would leave at their defaults are reset to
// the class defaults first, so nothing leaks from the previous clip. Scene-level inputs (scene, resolution, frame rate, temporal
// samples, terrain / water / vegetation options) must be identical for all clips of a session; the Python driver enforces it.
// A failed clip ends the session (exit 3); the driver re-runs the remaining clips in a fresh process.
//
// Replay contract: a clip's recording is a pure function of its own argument list (deterministic fixed-step simulation,
// replayed motion, crowd and camera path), whether it is the first clip of a process or a later one. Every run manifest
// records dataset_session (clip index, whether the process was fresh, the session file hash and the clip's command-line hash).
#include "TruthSimulation.h"
#include "CloudAppearancePresets.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "CineCameraComponent.h"
#include "Containers/Ticker.h"
#include "HAL/PlatformTime.h"
#include "CoreGlobals.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include <openssl/sha.h>

namespace {
struct FDatasetSessionState {
    bool bLoaded=false,bActive=false;
    FString File,FileSha,SessionId;
    TArray<FString> Ids,Lines;
    int32 Index=0;
    double SessionStartS=0,ClipStartS=0;
};
TMap<const ATruthSimulation*,FDatasetSessionState>& DatasetSessions(){static TMap<const ATruthSimulation*,FDatasetSessionState> S;return S;}
FString SessionSha(const FString& Text){FTCHARToUTF8 U(*Text);uint8 H[SHA256_DIGEST_LENGTH];SHA256(reinterpret_cast<const uint8*>(U.Get()),U.Length(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}

FDatasetSessionState& EnsureSession(const ATruthSimulation* Owner) {
    FDatasetSessionState& S=DatasetSessions().FindOrAdd(Owner);
    if(S.bLoaded)return S;
    S.bLoaded=true;FString Path;
    if(!FParse::Value(FCommandLine::Get(),TEXT("TTDatasetSession="),Path))return S;
    FString Text;TSharedPtr<FJsonObject> Doc;const TArray<TSharedPtr<FJsonValue>>* Clips=nullptr;FString Schema;
    if(!FFileHelper::LoadFileToString(Text,*Path)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Doc)||!Doc||
       !Doc->TryGetStringField(TEXT("schema"),Schema)||Schema!=TEXT("truthtracks_dataset_session_v1")||!Doc->TryGetArrayField(TEXT("clips"),Clips)||Clips->IsEmpty()) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SESSION_INVALID unreadable session file %s"),*Path);return S;
    }
    for(const auto& V:*Clips){const TSharedPtr<FJsonObject> O=V.IsValid()?V->AsObject():nullptr;FString Id,Line;
        if(!O||!O->TryGetStringField(TEXT("id"),Id)||!O->TryGetStringField(TEXT("command_line"),Line)||Line.Len()>30000){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SESSION_INVALID clip entry"));S.Ids.Reset();S.Lines.Reset();return S;}
        S.Ids.Add(Id);S.Lines.Add(Line);}
    Doc->TryGetStringField(TEXT("session_id"),S.SessionId);
    S.File=Path;S.FileSha=SessionSha(Text);S.bActive=true;S.Index=0;S.SessionStartS=S.ClipStartS=GStartTime;   // first loaded at the end of clip 0: its wall time includes start-up and scene load
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SESSION_START clips=%d session=%s sha256=%s"),S.Lines.Num(),*S.SessionId,*S.FileSha);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SESSION_CLIP_START index=0 id=%s"),*S.Ids[0]);
    return S;
}
}

double ATruthSimulation::DatasetRecordAdvance(double DeltaSeconds) const {
    // Recording is a fixed 30 Hz step sequence (SampleFrame); wall time only decides how many steps run per engine tick.
    // Dataset runs (-TTFastRecord) step up to 0.5 s of simulation per tick instead of pacing it in real time: the recorded
    // tracks, replay states and crowd are identical (pure functions of the step index), the render pass replays them later.
    if(bRecording&&bDatasetTest&&FParse::Param(FCommandLine::Get(),TEXT("TTFastRecord")))return FMath::Max(DeltaSeconds,.5);
    return DeltaSeconds;
}

void ATruthSimulation::AnnotateDatasetSession() {
    if(!RunManifest)return;
    FDatasetSessionState& S=EnsureSession(this);
    auto O=MakeShared<FJsonObject>();
    O->SetStringField(TEXT("schema"),TEXT("truthtracks_dataset_session_v1"));
    O->SetBoolField(TEXT("session"),S.bActive);
    O->SetNumberField(TEXT("clip_index"),S.bActive?S.Index:0);
    O->SetBoolField(TEXT("fresh_process"),!S.bActive||S.Index==0);
    O->SetBoolField(TEXT("fast_record"),FParse::Param(FCommandLine::Get(),TEXT("TTFastRecord")));
    O->SetStringField(TEXT("command_line_sha256"),SessionSha(FCommandLine::Get()));
    if(S.bActive) {
        O->SetStringField(TEXT("session_id"),S.SessionId);O->SetStringField(TEXT("session_file_sha256"),S.FileSha);
        O->SetStringField(TEXT("clip_id"),S.Ids[S.Index]);O->SetNumberField(TEXT("clips_in_session"),S.Lines.Num());
        O->SetNumberField(TEXT("clip_wall_s"),FPlatformTime::Seconds()-S.ClipStartS);
    }
    O->SetStringField(TEXT("contract"),TEXT("Recording and render inputs are re-read from this clip's own command line; per-clip members reset to class defaults first. Same outputs as a fresh process for the same arguments (replay determinism)."));
    RunManifest->SetObjectField(TEXT("dataset_session"),O);
}

bool ATruthSimulation::AdvanceDatasetSession(bool bClipSucceeded) {
    FDatasetSessionState& S=EnsureSession(this);
    if(!S.bActive)return false;
    const double Now=FPlatformTime::Seconds();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SESSION_CLIP_FINISHED index=%d id=%s success=%d wall_s=%.3f run=%s"),S.Index,*S.Ids[S.Index],bClipSucceeded?1:0,Now-S.ClipStartS,*RunDirectory);
    if(!bClipSucceeded||S.Index+1>=S.Lines.Num()) {
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SESSION_END clips_done=%d clips=%d success=%d wall_s=%.3f"),S.Index+(bClipSucceeded?1:0),S.Lines.Num(),bClipSucceeded?1:0,Now-S.SessionStartS);
        return false;   // the caller exits (0 after the last clip, 3 after a failure)
    }
    ++S.Index;S.ClipStartS=Now;
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateWeakLambda(this,[this](float){
        FDatasetSessionState& St=EnsureSession(this);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SESSION_CLIP_START index=%d id=%s"),St.Index,*St.Ids[St.Index]);
        FCommandLine::Set(*St.Lines[St.Index]);
        if(!ApplyDatasetSessionClip()){FPlatformMisc::RequestExitWithStatus(false,3);return false;}
        StartRun(true);
        if(!bRunning&&!bPreparing&&!bDatasetRendering) {   // StartRun refused without exiting: never idle until the driver's timeout
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SESSION_CLIP_INVALID run did not start"));FPlatformMisc::RequestExitWithStatus(false,3);
        }
        return false;}),.3f);
    return true;
}

bool ATruthSimulation::ApplyDatasetSessionClip() {
    const TCHAR* Cmd=FCommandLine::Get();const ATruthSimulation* D=GetDefault<ATruthSimulation>();
    auto Fail=[](const TCHAR* Why){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SESSION_CLIP_INVALID %s"),Why);return false;};
    if(bRunning||bPreparing||bDatasetRendering)return Fail(TEXT("previous clip still active"));
    if(!FParse::Param(Cmd,TEXT("TTDatasetTest")))return Fail(TEXT("session clips must be dataset exports"));
    {   // scene-level inputs are fixed for the process
        FString Scene;int32 W=0,H=0,Fps=0,Samples=0;
        if(!FParse::Value(Cmd,TEXT("TTScene="),Scene)||FPaths::ConvertRelativePathToFull(Scene)!=FPaths::ConvertRelativePathToFull(LoadedScenePath))return Fail(TEXT("scene differs"));
        if(!FParse::Value(Cmd,TEXT("TTImageWidth="),W)||!FParse::Value(Cmd,TEXT("TTImageHeight="),H)||!FParse::Value(Cmd,TEXT("TTImageFPS="),Fps)||!FParse::Value(Cmd,TEXT("TTTemporalSamples="),Samples)||
           W!=ImageWidth||H!=ImageHeight||Fps!=ImageFps||Samples!=ImageTemporalSamples)return Fail(TEXT("image format differs"));
    }
    // ---- camera exposure and optics (BeginPlay)
    CameraIso=D->CameraIso;ExposureS=D->ExposureS;Aperture=D->Aperture;FocalMm=D->FocalMm;FocusM=D->FocusM;
    FParse::Value(Cmd,TEXT("TTISO="),CameraIso);FParse::Value(Cmd,TEXT("TTExposureS="),ExposureS);FParse::Value(Cmd,TEXT("TTAperture="),Aperture);
    FParse::Value(Cmd,TEXT("TTFocalMm="),FocalMm);FParse::Value(Cmd,TEXT("TTFocusM="),FocusM);
    const double MaximumExposureS=ImageFps>=1&&ImageFps<=120?1./ImageFps:1./30.;
    if(!FMath::IsFinite(CameraIso)||CameraIso<1||CameraIso>102400||!FMath::IsFinite(ExposureS)||ExposureS<.00001||ExposureS>MaximumExposureS+1.e-9||!FMath::IsFinite(Aperture)||Aperture<1||Aperture>32||
       !FMath::IsFinite(FocalMm)||FocalMm<10||FocalMm>200||!FMath::IsFinite(FocusM)||FocusM<.1||FocusM>100000)return Fail(TEXT("camera exposure arguments"));
    ExposureS=FMath::Min(ExposureS,MaximumExposureS);
    // ---- date, sky glow, street lights
    EnvironmentUtc=D->EnvironmentUtc;FString Utc;
    if(FParse::Value(Cmd,TEXT("TTUtc="),Utc)&&(!Utc.EndsWith(TEXT("Z"))||!FDateTime::ParseIso8601(*Utc,EnvironmentUtc)||EnvironmentUtc.GetYear()<1900||EnvironmentUtc.GetYear()>2100))return Fail(TEXT("TTUtc"));
    SkyGlowMcd=D->SkyGlowMcd;bManualSkyGlow=FParse::Value(Cmd,TEXT("TTSkyGlowMcd="),SkyGlowMcd);
    if(!FMath::IsFinite(SkyGlowMcd)||SkyGlowMcd<0||SkyGlowMcd>100)return Fail(TEXT("sky glow"));
    bStreetLightsEnabled=!FParse::Param(Cmd,TEXT("TTStreetlightsOff"));
    // ---- fog / clouds / storm (BeginPlay order: preset values, then explicit overrides)
    WeatherMode=D->WeatherMode;FParse::Value(Cmd,TEXT("TTWeather="),WeatherMode);WeatherMode=FMath::Clamp(WeatherMode,0,2);
    CloudPreset=D->CloudPreset;CloudQuality=D->CloudQuality;CloudSeed=D->CloudSeed;
    FParse::Value(Cmd,TEXT("TTCloudPreset="),CloudPreset);FParse::Value(Cmd,TEXT("TTCloudQuality="),CloudQuality);FParse::Value(Cmd,TEXT("TTCloudSeed="),CloudSeed);
    CloudModel=truthcloudpreset::default_model(CloudPreset);FParse::Value(Cmd,TEXT("TTCloudModel="),CloudModel);
    CloudCoverage=D->CloudCoverage;CloudBaseM=D->CloudBaseM;CloudThicknessM=D->CloudThicknessM;CloudExtinctionPerM=D->CloudExtinctionPerM;
    CloudWindMps=D->CloudWindMps;CloudWindFromDeg=D->CloudWindFromDeg;CloudCirrusCoverage=D->CloudCirrusCoverage;CloudCirrusBaseM=D->CloudCirrusBaseM;CloudCirrusThicknessM=D->CloudCirrusThicknessM;
    if(const auto* Preset=truthcloudpreset::get(CloudPreset,CloudModel)){CloudCoverage=Preset->coverage;CloudBaseM=Preset->base_m;CloudThicknessM=Preset->thickness_m;CloudExtinctionPerM=Preset->extinction_per_m;CloudCirrusCoverage=Preset->cirrus_coverage;}
    FParse::Value(Cmd,TEXT("TTCloudCoverage="),CloudCoverage);FParse::Value(Cmd,TEXT("TTCloudBaseM="),CloudBaseM);FParse::Value(Cmd,TEXT("TTCloudThicknessM="),CloudThicknessM);
    FParse::Value(Cmd,TEXT("TTCloudExtinction="),CloudExtinctionPerM);FParse::Value(Cmd,TEXT("TTCloudWind="),CloudWindMps);FParse::Value(Cmd,TEXT("TTCloudWindFrom="),CloudWindFromDeg);
    FParse::Value(Cmd,TEXT("TTCirrusCoverage="),CloudCirrusCoverage);FParse::Value(Cmd,TEXT("TTCirrusBaseM="),CloudCirrusBaseM);FParse::Value(Cmd,TEXT("TTCirrusThicknessM="),CloudCirrusThicknessM);
    bFogEnabled=!FParse::Param(Cmd,TEXT("TTFogOff"));
    bStormEnabled=FParse::Param(Cmd,TEXT("TTStormEffects"));bStormLightning=FParse::Param(Cmd,TEXT("TTLightning"));
    StormRainAmount=D->StormRainAmount;StormSeed=D->StormSeed;StormWindMps=D->StormWindMps;StormWindFromDeg=D->StormWindFromDeg;StormLightningRateHz=D->StormLightningRateHz;
    FParse::Value(Cmd,TEXT("TTRainAmount="),StormRainAmount);FParse::Value(Cmd,TEXT("TTRainSeed="),StormSeed);
    FParse::Value(Cmd,TEXT("TTRainWindMps="),StormWindMps);FParse::Value(Cmd,TEXT("TTRainWindFrom="),StormWindFromDeg);FParse::Value(Cmd,TEXT("TTLightningRateHz="),StormLightningRateHz);
    FogOpticalRangeM=WeatherMode==0?30000.:WeatherMode==1?5000.:200.;
    FogReferenceAltitudeASLM=D->FogReferenceAltitudeASLM;FogScaleHeightM=D->FogScaleHeightM;FogAlbedo=D->FogAlbedo;FogPhaseG=D->FogPhaseG;FogViewDistanceM=D->FogViewDistanceM;
    FParse::Value(Cmd,TEXT("TTFogRangeM="),FogOpticalRangeM);FParse::Value(Cmd,TEXT("TTFogReferenceM="),FogReferenceAltitudeASLM);FParse::Value(Cmd,TEXT("TTFogHeightM="),FogScaleHeightM);
    FParse::Value(Cmd,TEXT("TTFogAlbedo="),FogAlbedo);FParse::Value(Cmd,TEXT("TTFogPhase="),FogPhaseG);FParse::Value(Cmd,TEXT("TTFogDistanceM="),FogViewDistanceM);
    // ---- run values (BeginPlay auto-test block)
    TargetCount=D->TargetCount;Seed=D->Seed;DurationS=3;
    FParse::Value(Cmd,TEXT("TTCount="),TargetCount);FParse::Value(Cmd,TEXT("TTSeed="),Seed);FParse::Value(Cmd,TEXT("TTDuration="),DurationS);
    if(!FMath::IsFinite(DurationS)||DurationS<.1||DurationS>3600||TargetCount<0||TargetCount>500)return Fail(TEXT("run values"));
    if(ShipCount+LargeShipCount+AircraftCount>0||FCString::Strifind(Cmd,TEXT("TTFleet="))||FCString::Strifind(Cmd,TEXT("TTTrafficClip=")))return Fail(TEXT("fleet / connected-traffic clips are single-clip only"));
    // ---- camera component: the BuildScene / ApplyCameraSettings state for these values
    auto* Cine=OverviewCamera?Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent()):nullptr;
    if(!Cine)return Fail(TEXT("camera"));
    Cine->SetCurrentFocalLength(static_cast<float>(FocalMm));Cine->SetCurrentAperture(static_cast<float>(Aperture));
    {auto Focus=Cine->FocusSettings;Focus.FocusMethod=ECameraFocusMethod::Manual;Focus.bSmoothFocusChanges=false;
     double Requested=0;Focus.ManualFocusDistance=FParse::Value(Cmd,TEXT("TTFocusM="),Requested)?static_cast<float>(Requested*100.):static_cast<float>(RadiusM*160);Cine->SetFocusSettings(Focus);
     FocusM=Focus.ManualFocusDistance/100.;}
    auto& PP=Cine->PostProcessSettings;
    PP.bOverride_CameraISO=true;PP.CameraISO=static_cast<float>(CameraIso);PP.bOverride_CameraShutterSpeed=true;PP.CameraShutterSpeed=static_cast<float>(1/ExposureS);
    PP.bOverride_DepthOfFieldFstop=true;PP.DepthOfFieldFstop=static_cast<float>(Aperture);
    PP.bOverride_MotionBlurAmount=true;PP.MotionBlurAmount=static_cast<float>(ExposureS*30);PP.bOverride_MotionBlurTargetFPS=true;PP.MotionBlurTargetFPS=30;
    PP.bOverride_WhiteTemp=false;PP.WhiteTemp=6500.f;PP.bOverride_WhiteTint=false;PP.WhiteTint=0.f;   // weather v2 AWB re-applied below
    // ---- weather v1/v2 (rebuilt from this clip's -TTWx* inputs; restores what the previous clip's weather changed)
    Labels.Reset();   // label registry of the previous run (a new run renders its own label pass)
    if(!BuildWeather()||bWeatherInvalid)return Fail(TEXT("weather"));
    // ---- environment: sun / moon, fog, clouds, storm, night sky, street lights (ApplyEnvironment re-applies all of them)
    bStormDirty=true;bCloudsInvalid=false;bFogInvalid=false;
    ApplyEnvironment(false);
    if(bCloudsInvalid||bFogInvalid)return Fail(TEXT("clouds / fog"));
    ResetAtmospherePreviewHistory();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SESSION_CLIP_APPLIED utc=%s exposure_s=%.6f iso=%.1f f=%.2f focal_mm=%.3f focus_m=%.3f cloud_preset=%d storm=%d fog_m=%.1f count=%d duration_s=%.3f"),
        *EnvironmentUtc.ToIso8601(),ExposureS,CameraIso,Aperture,FocalMm,FocusM,CloudPreset,bStormEnabled?1:0,FogOpticalRangeM,TargetCount,DurationS);
    return true;
}
