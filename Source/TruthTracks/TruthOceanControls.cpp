// Original TruthTracks implementation, MIT license.
#include "TruthSimulation.h"
#include "TruthOceanField.h"
#include "CineCameraActor.h"
#include "CineCameraComponent.h"
#include "Camera/PlayerCameraManager.h"
#include "GameFramework/PlayerController.h"
#include "Engine/World.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/Input/SEditableTextBox.h"
#include <limits>

namespace {
bool ResolvedCoast(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* Coast=nullptr;FString Status;
    return Scene&&Scene->TryGetObjectField(TEXT("coast"),Coast)&&(*Coast)->TryGetStringField(TEXT("status"),Status)&&Status==TEXT("resolved");
}
}

void ATruthSimulation::SyncOceanFields() {
    const auto Number=[](double Value){return FText::FromString(FString::Printf(TEXT("%.17g"),Value));};
    bOceanSpectralRequested=bSpectralOcean;
    if(OceanWindInput)OceanWindInput->SetText(Number(OceanWindU10));
    if(OceanDirectionInput)OceanDirectionInput->SetText(Number(OceanWindFromDeg));
    if(OceanFetchInput)OceanFetchInput->SetText(Number(OceanFetchM/1000.));
    if(OceanGridInput)OceanGridInput->SetText(FText::FromString(FString::FromInt(OceanGrid)));
    if(OceanSeedInput)OceanSeedInput->SetText(FText::FromString(FString::FromInt(OceanSeed)));
    if(OceanFoamStrengthInput)OceanFoamStrengthInput->SetText(Number(OceanFoamStrength));
    if(OceanFoamThresholdInput)OceanFoamThresholdInput->SetText(Number(OceanFoamThreshold));
    if(OceanMicroDetailInput)OceanMicroDetailInput->SetText(Number(OceanMicroDetail));
    if(OceanDarkeningInput)OceanDarkeningInput->SetText(Number(OceanWaterDarkening));
    if(OceanBreakersInput)OceanBreakersInput->SetText(Number(OceanBreakerStrength));
}

void ATruthSimulation::OceanWindLook(double WindU10,double& Foam,double& Threshold,double& Micro,double& Breakers) {
    // Whitecapping starts near 7-8 m/s (Beaufort 4) and spreads into streaks and breaking crests in gales (Beaufort 8, ~18 m/s).
    const double U=FMath::Clamp(WindU10,0.,35.);
    // Gale whitecap cover is ~10-20 % (Monahan); stronger settings blotched half the sea in foam.
    Foam=1+FMath::Clamp((U-12)/24,0.,.5);Threshold=.22-FMath::Clamp((U-12)/120,0.,.06);
    Micro=1+FMath::Clamp((U-10)/16,0.,.6);Breakers=FMath::Clamp((U-8)/10,0.,1.5);
}

bool ATruthSimulation::SelectOceanPreset(int32 Preset) {
    if(Preset<0||Preset>2||!OceanWindInput||!OceanFetchInput||bRunning||bPreparing||bDatasetRendering)return false;
    bOceanSpectralRequested=true;
    OceanWindInput->SetText(FText::FromString(Preset==0?TEXT("2"):Preset==1?TEXT("8"):TEXT("18")));
    OceanFetchInput->SetText(FText::FromString(Preset==0?TEXT("5"):Preset==1?TEXT("50"):TEXT("200")));
    {double Foam,Threshold,Micro,Breakers;OceanWindLook(Preset==0?2.:Preset==1?8.:18.,Foam,Threshold,Micro,Breakers);
     const auto Number=[](double Value){return FText::FromString(FString::Printf(TEXT("%.3g"),Value));};
     if(OceanFoamStrengthInput)OceanFoamStrengthInput->SetText(Number(Foam));if(OceanFoamThresholdInput)OceanFoamThresholdInput->SetText(Number(Threshold));
     if(OceanMicroDetailInput)OceanMicroDetailInput->SetText(Number(Micro));if(OceanBreakersInput)OceanBreakersInput->SetText(Number(Breakers));}
    SetStatus(TEXT("Wave preset selected. Apply coastal waves to rebuild the surface and matching vessel motion."));return true;
}

TSharedPtr<FJsonObject> ATruthSimulation::OceanSettingsManifest() const {
    auto Settings=MakeShared<FJsonObject>();
    Settings->SetNumberField(TEXT("version"),1);
    Settings->SetBoolField(TEXT("spectral_requested"),bSpectralOcean);
    Settings->SetBoolField(TEXT("spectral_applied"),HasSpectralCoast());
    Settings->SetStringField(TEXT("model"),HasSpectralCoast()?TEXT("truthtracks_deep_water_jonswap_fft_v2"):TEXT("existing_water_body_model"));
    Settings->SetNumberField(TEXT("wind_u10_mps"),OceanWindU10);
    Settings->SetNumberField(TEXT("wind_from_deg_true"),OceanWindFromDeg);
    Settings->SetNumberField(TEXT("fetch_m"),OceanFetchM);
    Settings->SetNumberField(TEXT("grid"),OceanGrid);
    Settings->SetNumberField(TEXT("seed"),OceanSeed);
    Settings->SetNumberField(TEXT("foam_strength"),OceanFoamStrength);
    Settings->SetNumberField(TEXT("foam_slope_threshold"),OceanFoamThreshold);
    Settings->SetNumberField(TEXT("micro_detail"),OceanMicroDetail);
    Settings->SetNumberField(TEXT("water_darkening"),OceanWaterDarkening);
    Settings->SetNumberField(TEXT("breaker_strength"),OceanBreakerStrength);
    Settings->SetStringField(TEXT("foam_model_scope"),TEXT("Optical appearance controls; not a calibrated breaking-wave, air-entrainment or bubble-density solver."));
    Settings->SetStringField(TEXT("wind_source"),TEXT("User-selected scenario, not downloaded meteorological observations."));
    Settings->SetStringField(TEXT("fetch_source"),TEXT("User-selected open-water fetch, not a coastline-derived or measured value."));
    Settings->SetStringField(TEXT("scope"),TEXT("Resolved coastal water only. Inland lakes and wetlands keep their separate wind and surface models. Finite spectral resolution changes represented wave energy; same parameters and seed reproduce the realization."));
    if(HasSpectralCoast()&&SpectralOceanField&&!bSpectralOceanInvalid) {
        Settings->SetNumberField(TEXT("expected_represented_hs_m"),SpectralOceanField->GetExpectedSignificantHeight());
        Settings->SetNumberField(TEXT("realized_mode_energy_hs_m"),SpectralOceanField->GetRealizedSignificantHeight());
    }
    return Settings;
}

bool ATruthSimulation::ApplyOceanSettings() {
    // Prepared fleet clips contain forcing-dependent poses. Never change their
    // wave field in the middle of preparation, recording or a running demo.
    if(bRunning||bPreparing||bDatasetRendering) {
        SetStatus(TEXT("Stop the simulation and wait for preparation before applying coastal waves."));return false;
    }
    if(!ResolvedCoast(LoadedScene)) {
        SetStatus(TEXT("This scene has no resolved coastal water. Lake and wetland controls use their own models."));return false;
    }
    double Wind=0,From=0,FetchKm=0,Foam=0,Threshold=0,Detail=0,Darkening=0,Breakers=0;int32 Grid=0,WaveSeed=0;
    if(!OceanWindInput||!OceanDirectionInput||!OceanFetchInput||!OceanGridInput||!OceanSeedInput||
       !LexTryParseString(Wind,*OceanWindInput->GetText().ToString())||
       !LexTryParseString(From,*OceanDirectionInput->GetText().ToString())||
       !LexTryParseString(FetchKm,*OceanFetchInput->GetText().ToString())||
       !LexTryParseString(Grid,*OceanGridInput->GetText().ToString())||
       !LexTryParseString(WaveSeed,*OceanSeedInput->GetText().ToString())||
       !OceanFoamStrengthInput||!OceanFoamThresholdInput||!OceanMicroDetailInput||!OceanDarkeningInput||!OceanBreakersInput||
       !LexTryParseString(Foam,*OceanFoamStrengthInput->GetText().ToString())||
       !LexTryParseString(Threshold,*OceanFoamThresholdInput->GetText().ToString())||
       !LexTryParseString(Detail,*OceanMicroDetailInput->GetText().ToString())||
       !LexTryParseString(Darkening,*OceanDarkeningInput->GetText().ToString())||
       !LexTryParseString(Breakers,*OceanBreakersInput->GetText().ToString())||
       !FMath::IsFinite(Wind)||Wind<0||Wind>35||!FMath::IsFinite(From)||From<0||From>360||
       !FMath::IsFinite(FetchKm)||FetchKm<.1||FetchKm>1000||Grid<64||Grid>512||(Grid&(Grid-1))||
       !FMath::IsFinite(Foam)||Foam<0||Foam>2||!FMath::IsFinite(Threshold)||Threshold<.05||Threshold>1||!FMath::IsFinite(Detail)||Detail<0||Detail>2||
       !FMath::IsFinite(Darkening)||Darkening<1||Darkening>8||!FMath::IsFinite(Breakers)||Breakers<0||Breakers>2) {
        SetStatus(TEXT("Coastal ranges: wind 0–35 m/s, bearing 0–360°, fetch 0.1–1000 km, grid 64/128/256/512, integer seed; foam/detail/breakers 0–2, threshold 0.05–1, darkening 1–8."));return false;
    }
    if(bOceanSpectralRequested&&(bCoastalOpticalAudit||FParse::Param(FCommandLine::Get(),TEXT("TTStockNativeWater")))) {
        SetStatus(TEXT("Restart without the coastal optical audit or stock-water diagnostic to use spectral coastal waves."));return false;
    }
    if(From==360)From=0;
    // Preserve exact applied values across decimal display and kilometre/metre
    // conversion; a few floating-point ulps must not invalidate a prepared clip.
    const auto Roundtrip=[](double Value,double Applied) {
        return FMath::Abs(Value-Applied)<=8*std::numeric_limits<double>::epsilon()*FMath::Max(1.,FMath::Abs(Applied))?Applied:Value;
    };
    Wind=Roundtrip(Wind,OceanWindU10);From=Roundtrip(From,OceanWindFromDeg);
    const double Fetch=Roundtrip(FetchKm*1000.,OceanFetchM);
    Foam=Roundtrip(Foam,OceanFoamStrength);Threshold=Roundtrip(Threshold,OceanFoamThreshold);Detail=Roundtrip(Detail,OceanMicroDetail);
    Darkening=Roundtrip(Darkening,OceanWaterDarkening);Breakers=Roundtrip(Breakers,OceanBreakerStrength);
    const bool ForcingChanged=bSpectralOcean!=bOceanSpectralRequested||OceanGrid!=Grid||OceanSeed!=WaveSeed||
        OceanWindU10!=Wind||OceanFetchM!=Fetch||OceanWindFromDeg!=From||bSpectralOceanInvalid||(bOceanSpectralRequested&&bLinearShipSeakeeping);
    const bool Changed=ForcingChanged||OceanFoamStrength!=Foam||OceanFoamThreshold!=Threshold||OceanMicroDetail!=Detail||OceanWaterDarkening!=Darkening||OceanBreakerStrength!=Breakers;
    if(!Changed) {SyncOceanFields();SetStatus(TEXT("Coastal wave settings already applied."));return true;}
    if(!ForcingChanged) {
        OceanFoamStrength=Foam;OceanFoamThreshold=Threshold;OceanMicroDetail=Detail;
        OceanWaterDarkening=Darkening;OceanBreakerStrength=Breakers;
        UpdateSpectralOcean(WaterTimeS);SyncOceanFields();
        if(EnvironmentManifest)EnvironmentManifest->SetObjectField(TEXT("coastal_wave_settings"),OceanSettingsManifest());
        if(bSpectralOceanInvalid){SetStatus(TEXT("Coastal wave update failed. Apply again to rebuild the wave resources."));return false;}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_COASTAL_APPEARANCE_APPLIED foam=%.9f threshold=%.9f detail=%.9f darkening=%.9f breakers=%.9f fleet_retained=1"),OceanFoamStrength,OceanFoamThreshold,OceanMicroDetail,OceanWaterDarkening,OceanBreakerStrength);
        SetStatus(bSpectralOcean?TEXT("Coastal surface appearance applied; prepared vessel motion retained."):TEXT("Surface appearance saved. Enable spectral waves and apply to use it."));return true;
    }
    bSpectralOcean=bOceanSpectralRequested;OceanGrid=Grid;OceanSeed=WaveSeed;
    if(bSpectralOcean)bLinearShipSeakeeping=false;
    OceanWindU10=Wind;OceanFetchM=Fetch;OceanWindFromDeg=From;
    OceanFoamStrength=Foam;OceanFoamThreshold=Threshold;OceanMicroDetail=Detail;
    OceanWaterDarkening=Darkening;OceanBreakerStrength=Breakers;
    FleetManifest.Reset();FleetClip=truthfleet::Clip();FleetMotorClip=truthmotor::Clip();FleetMotorTracks.Empty();
    FleetVisualAssignments.Empty();FleetInspectionIndex=INDEX_NONE;FleetClipDirectory.Empty();
    const FTransform CameraTransform=OverviewCamera?OverviewCamera->GetActorTransform():FTransform::Identity;
    const double PreviousFocus=FocusM;
    // Rebuild the core, context and native water materials together. Reusing a
    // previous field or material would mix old and new waves at their boundary.
    BuildScene();
    if(OverviewCamera) {
        OverviewCamera->SetActorTransform(CameraTransform);
        if(auto* Cine=Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent())) {
            auto Focus=Cine->FocusSettings;Focus.ManualFocusDistance=PreviousFocus*100.;Cine->SetFocusSettings(Focus);
        }
    }
    FocusM=PreviousFocus;if(FocusInput)FocusInput->SetText(FText::FromString(FString::SanitizeFloat(FocusM)));
    if(auto* PC=GetWorld()->GetFirstPlayerController())if(PC->PlayerCameraManager)PC->PlayerCameraManager->SetGameCameraCutThisFrame();
    UpdateVesselWakes(0);SyncOceanFields();
    if(HasSpectralCoast()&&(bSpectralOceanInvalid||!SpectralOceanField)) {
        SetStatus(TEXT("Coastal wave initialization failed. Try a smaller grid, or disable spectral waves and apply again."));return false;
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_COASTAL_SETTINGS_APPLIED spectral=%d grid=%d wind_u10=%.9f from=%.9f fetch_m=%.9f seed=%d fleet_invalidated=1"),bSpectralOcean,OceanGrid,OceanWindU10,OceanWindFromDeg,OceanFetchM,OceanSeed);
    SetStatus(TEXT("Coastal waves applied; scene clock reset. Start the simulation to prepare matching vessel motion."));return true;
}

bool ATruthSimulation::RunOceanControlsAudit() {
    // This opt-in check runs only in an unattended dataset process, before any
    // actors or recording files exist. Interactive editors never run it.
    auto Proof=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Checks;
    Proof->SetNumberField(TEXT("version"),1);Proof->SetStringField(TEXT("scope"),TEXT("Native Slate control callbacks, validation and one coastal world rebuild. No interactive user session is modified."));
    auto Check=[&Checks](const TCHAR* Name,bool Passed) {
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("check"),Name);Row->SetBoolField(TEXT("passed"),Passed);Checks.Add(MakeShared<FJsonValueObject>(Row));return Passed;
    };
    auto Finish=[this,&Proof,&Checks](bool Passed) {
        Proof->SetBoolField(TEXT("passed"),Passed);Proof->SetArrayField(TEXT("checks"),Checks);Proof->SetObjectField(TEXT("applied_settings"),OceanSettingsManifest());
        const FString Directory=FPaths::ProjectSavedDir()/TEXT("Diagnostics");IFileManager::Get().MakeDirectory(*Directory,true);
        FString Json;const bool Saved=FJsonSerializer::Serialize(Proof,TJsonWriterFactory<>::Create(&Json))&&FFileHelper::SaveStringToFile(Json,*(Directory/TEXT("ocean_controls_audit.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_OCEAN_CONTROLS_AUDIT passed=%d checks=%d saved=%d"),Passed&&Saved,Checks.Num(),Saved);return Passed&&Saved;
    };
    const bool Safe=bDatasetTest&&FParse::Param(FCommandLine::Get(),TEXT("unattended"))&&!bRunning&&!bPreparing&&!bDatasetRendering&&Targets.IsEmpty()&&FleetTargets.IsEmpty()&&HasSpectralCoast()&&OverviewCamera&&OceanWindInput&&OceanDirectionInput&&OceanFetchInput&&OceanGridInput&&OceanSeedInput&&OceanFoamStrengthInput&&OceanFoamThresholdInput&&OceanMicroDetailInput&&OceanDarkeningInput&&OceanBreakersInput;
    if(!Check(TEXT("unattended_dataset_before_actor_or_recording_start"),Safe))return Finish(false);
    auto Fingerprint=[this]() {
        return FString::Printf(TEXT("%d|%d|%d|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g"),bSpectralOcean,OceanGrid,OceanSeed,OceanWindU10,OceanFetchM,OceanWindFromDeg,OceanFoamStrength,OceanFoamThreshold,OceanMicroDetail,OceanWaterDarkening,OceanBreakerStrength);
    };
    const FString OriginalSettings=Fingerprint();auto* InitialField=SpectralOceanField.Get();
    const double InitialLakeWind=LakeWindSpeed,InitialLakeFrom=LakeWindFromDeg;
    auto Unchanged=[this,&Fingerprint,&OriginalSettings,InitialField]() {return Fingerprint()==OriginalSettings&&SpectralOceanField.Get()==InitialField;};
    const FString InitialDirection=OceanDirectionInput->GetText().ToString(),InitialGrid=OceanGridInput->GetText().ToString(),InitialSeed=OceanSeedInput->GetText().ToString();
    for(int32 Preset=0;Preset<3;++Preset) {
        SyncOceanFields();double Wind=0,Fetch=0;
        const bool Selected=SelectOceanPreset(Preset)&&LexTryParseString(Wind,*OceanWindInput->GetText().ToString())&&LexTryParseString(Fetch,*OceanFetchInput->GetText().ToString());
        const bool Valid=Selected&&bOceanSpectralRequested&&Wind==(Preset==0?2.:Preset==1?8.:18.)&&Fetch==(Preset==0?5.:Preset==1?50.:200.)&&OceanDirectionInput->GetText().ToString()==InitialDirection&&OceanGridInput->GetText().ToString()==InitialGrid&&OceanSeedInput->GetText().ToString()==InitialSeed&&Unchanged();
        if(!Check(*FString::Printf(TEXT("preset_%d_changes_pending_wind_fetch_only"),Preset),Valid))return Finish(false);
    }
    SyncOceanFields();
    struct FBadInput {TSharedPtr<SEditableTextBox> Field;const TCHAR* Value;};
    const TArray<FBadInput> BadInputs={{OceanWindInput,TEXT("-1")},{OceanWindInput,TEXT("35.1")},{OceanWindInput,TEXT("nan")},{OceanDirectionInput,TEXT("361")},{OceanFetchInput,TEXT("0")},{OceanGridInput,TEXT("96")},{OceanSeedInput,TEXT("not_an_integer")},{OceanFoamStrengthInput,TEXT("2.1")},{OceanFoamThresholdInput,TEXT("0")},{OceanMicroDetailInput,TEXT("-1")},{OceanDarkeningInput,TEXT("0.9")},{OceanDarkeningInput,TEXT("8.1")},{OceanBreakersInput,TEXT("2.1")}};
    for(int32 Index=0;Index<BadInputs.Num();++Index) {
        SyncOceanFields();BadInputs[Index].Field->SetText(FText::FromString(BadInputs[Index].Value));
        if(!Check(*FString::Printf(TEXT("invalid_input_%d_rejected_without_applied_state_change"),Index),!ApplyOceanSettings()&&Unchanged()))return Finish(false);
    }
    SyncOceanFields();
    // Exercise the real method's guards without starting a simulation or a job.
    bRunning=true;const bool RunningRejected=!ApplyOceanSettings()&&Unchanged();bRunning=false;
    bPreparing=true;const bool PreparingRejected=!ApplyOceanSettings()&&Unchanged();bPreparing=false;
    bDatasetRendering=true;const bool RenderingRejected=!ApplyOceanSettings()&&Unchanged();bDatasetRendering=false;
    if(!Check(TEXT("running_preparing_and_rendering_reject_changes"),RunningRejected&&PreparingRejected&&RenderingRejected))return Finish(false);
    const double OriginalFoam=OceanFoamStrength,OriginalClock=WaterTimeS,OriginalDarkening=OceanWaterDarkening,OriginalBreakers=OceanBreakerStrength;
    const double ChangedDarkening=OriginalDarkening==1?2.:1.,ChangedBreakers=OriginalBreakers==0?1.:0.;
    auto* OriginalManifest=FleetManifest.Get();const uint32 OriginalActorCount=FleetClip.count;
    OceanFoamStrengthInput->SetText(FText::FromString(OriginalFoam==0?TEXT("1"):TEXT("0")));
    OceanDarkeningInput->SetText(FText::FromString(FString::Printf(TEXT("%.17g"),ChangedDarkening)));
    OceanBreakersInput->SetText(FText::FromString(FString::Printf(TEXT("%.17g"),ChangedBreakers)));
    const bool AppearanceApplied=ApplyOceanSettings()&&OceanWaterDarkening==ChangedDarkening&&OceanBreakerStrength==ChangedBreakers&&SpectralOceanField.Get()==InitialField&&FleetManifest.Get()==OriginalManifest&&FleetClip.count==OriginalActorCount&&WaterTimeS==OriginalClock;
    OceanFoamStrengthInput->SetText(FText::FromString(FString::Printf(TEXT("%.17g"),OriginalFoam)));
    OceanDarkeningInput->SetText(FText::FromString(FString::Printf(TEXT("%.17g"),OriginalDarkening)));
    OceanBreakersInput->SetText(FText::FromString(FString::Printf(TEXT("%.17g"),OriginalBreakers)));
    const bool AppearanceRestored=ApplyOceanSettings()&&Unchanged();
    if(!Check(TEXT("optical_changes_retain_wave_field_clock_and_prepared_fleet"),AppearanceApplied&&AppearanceRestored))return Finish(false);
    const FTransform OriginalCamera=OverviewCamera->GetActorTransform();const double OriginalFocus=FocusM;
    FTransform ProbeCamera=OriginalCamera;ProbeCamera.AddToTranslation(FVector(137,-83,21));ProbeCamera.SetRotation(FQuat(FVector::UpVector,.071)*ProbeCamera.GetRotation());
    OverviewCamera->SetActorTransform(ProbeCamera);FocusM=OriginalFocus+.37;
    auto* Cine=Cast<UCineCameraComponent>(OverviewCamera->GetCameraComponent());
    if(!Check(TEXT("cine_camera_available"),Cine!=nullptr))return Finish(false);
    auto ProbeFocus=Cine->FocusSettings;ProbeFocus.ManualFocusDistance=FocusM*100.;Cine->SetFocusSettings(ProbeFocus);
    const double ExpectedFocus=FocusM;
    auto PreservedManifest=FleetManifest;auto PreservedClip=MoveTemp(FleetClip);auto PreservedMotorClip=MoveTemp(FleetMotorClip);
    auto PreservedMotorTracks=MoveTemp(FleetMotorTracks);auto PreservedAssignments=MoveTemp(FleetVisualAssignments);
    const FString PreservedDirectory=FleetClipDirectory;const int32 PreservedInspection=FleetInspectionIndex;
    FleetManifest=MakeShared<FJsonObject>();FleetManifest->SetBoolField(TEXT("audit_stale_sentinel"),true);
    FleetClip.count=1;FleetClip.ticks=2;FleetClip.samples.resize(2);
    FleetMotorClip.count=1;FleetMotorTracks.Add(TEXT("audit_stale_motor"),0);
    FleetVisualAssignments.Add(MakeShared<FJsonValueString>(TEXT("audit_stale_assignment")));FleetClipDirectory=TEXT("audit_stale_clip");FleetInspectionIndex=0;
    // Resource failure is a supported Apply path. Refresh the exact requested
    // realization once, so the following capture can reuse its supplied clip.
    bSpectralOceanInvalid=true;const bool Applied=ApplyOceanSettings();
    const bool Cleared=!FleetManifest&&FleetClip.count==0&&FleetClip.samples.empty()&&FleetMotorClip.count==0&&FleetMotorTracks.IsEmpty()&&FleetVisualAssignments.IsEmpty()&&FleetClipDirectory.IsEmpty()&&FleetInspectionIndex==INDEX_NONE;
    const bool ViewPreserved=OverviewCamera->GetActorTransform().Equals(ProbeCamera,1.e-5)&&FMath::IsNearlyEqual(FocusM,ExpectedFocus,1.e-8)&&FMath::IsNearlyEqual(double(Cine->FocusSettings.ManualFocusDistance)/100.,ExpectedFocus,1.e-4);
    const bool SettingsRetained=Fingerprint()==OriginalSettings;
    const bool Rebuilt=Applied&&!bSpectralOceanInvalid&&SpectralOceanField&&SpectralOceanField.Get()!=InitialField&&WaterTimeS==0;
    const bool InlandRetained=LakeWindSpeed==InitialLakeWind&&LakeWindFromDeg==InitialLakeFrom;
    Check(TEXT("one_apply_rebuilds_the_field_and_resets_clock"),Rebuilt);Check(TEXT("stale_fleet_and_motor_data_invalidated"),Cleared);Check(TEXT("nondefault_camera_pose_and_focus_preserved"),ViewPreserved);Check(TEXT("requested_wave_settings_preserved"),SettingsRetained);Check(TEXT("inland_wind_settings_unchanged"),InlandRetained);
    const bool Passed=Rebuilt&&Cleared&&ViewPreserved&&SettingsRetained&&InlandRetained;
    if(Passed) {
        // Restore a supplied verified clip only for the identical realization;
        // the normal Apply action never restores forcing-dependent clips.
        FleetManifest=PreservedManifest;FleetClip=MoveTemp(PreservedClip);FleetMotorClip=MoveTemp(PreservedMotorClip);FleetMotorTracks=MoveTemp(PreservedMotorTracks);FleetVisualAssignments=MoveTemp(PreservedAssignments);FleetClipDirectory=PreservedDirectory;FleetInspectionIndex=PreservedInspection;
        OverviewCamera->SetActorTransform(OriginalCamera);FocusM=OriginalFocus;
        auto Focus=Cine->FocusSettings;Focus.ManualFocusDistance=OriginalFocus*100.;Cine->SetFocusSettings(Focus);
        if(FocusInput)FocusInput->SetText(FText::FromString(FString::SanitizeFloat(FocusM)));
    }
    Proof->SetNumberField(TEXT("preset_checks"),3);Proof->SetNumberField(TEXT("invalid_input_checks"),BadInputs.Num());Proof->SetNumberField(TEXT("world_rebuilds"),1);Proof->SetBoolField(TEXT("supplied_clip_restored_only_for_identical_settings"),Passed);
    return Finish(Passed);
}
