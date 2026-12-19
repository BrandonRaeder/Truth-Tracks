// Original MIT. Bounded scene-bound pedestrian preparation for the shared UI.
// Uses existing motion/asset checks; no reactive navigation or crowd physics.
#include "TruthSimulation.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Text/STextBlock.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END
namespace {
FString PeopleHash(const TArray<uint8>& Bytes){uint8 D[SHA256_DIGEST_LENGTH];return SHA256(Bytes.GetData(),Bytes.Num(),D)?BytesToHex(D,SHA256_DIGEST_LENGTH).ToLower():FString();}
FString PeopleTextHash(const FString& Text){FTCHARToUTF8 Utf8(*Text);TArray<uint8> Bytes;Bytes.Append(reinterpret_cast<const uint8*>(Utf8.Get()),Utf8.Length());return PeopleHash(Bytes);}
FString PeopleFileHash(const FString& File,int64 Limit=4ll*1024*1024){TArray<uint8> Bytes;return IFileManager::Get().FileSize(*File)>0&&IFileManager::Get().FileSize(*File)<=Limit&&FFileHelper::LoadFileToArray(Bytes,*File)?PeopleHash(Bytes):FString();}
bool PeopleJson(const FString& File,int64 Limit,TSharedPtr<FJsonObject>& Json){FString Text;return IFileManager::Get().FileSize(*File)>0&&IFileManager::Get().FileSize(*File)<=Limit&&FFileHelper::LoadFileToString(Text,*File)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Json)&&Json.IsValid();}
const TCHAR* PeopleSources[]={TEXT("tools/prepare_scene_people_job.py"),TEXT("tools/prepare_scene_people.py"),TEXT("tools/people_context_obstacles.py"),TEXT("tools/human_motion.py"),TEXT("tools/prepare_human_clip.py"),TEXT("tools/prepare_human_population_clip.py"),TEXT("tools/prepare_human_fixture.py"),TEXT("tools/rendered_terrain_height.py"),TEXT("tools/landscape_height_encoding.py"),TEXT("tools/refine_terrain_surface.py"),TEXT("tools/grade_roads.py")};
bool WritePeopleUiAudit(const TSharedPtr<FJsonObject>& Proof,const FString& Path){if(!Proof||Path.IsEmpty())return false;FString Text;return FJsonSerializer::Serialize(Proof.ToSharedRef(),TJsonWriterFactory<>::Create(&Text))&&FFileHelper::SaveStringToFile(Text,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);}
}

TSharedRef<SWidget> ATruthSimulation::BuildScenePeopleControls() {
    if(!bScenePeopleControlsInitialized) {
        FString External;bUiPeopleOverride=!FParse::Value(FCommandLine::Get(),TEXT("TTHumanClip="),External);
        ScenePeopleRadiusM=FMath::Min(250.,RadiusM*.75);bScenePeopleControlsInitialized=true;
    }
    auto PeoplePanel=SNew(SVerticalBox);
    PeoplePanel->AddSlot().AutoHeight().Padding(0,8)[SNew(STextBlock).Text(FText::FromString(TEXT("People")))];
    PeoplePanel->AddSlot().AutoHeight()[SNew(SButton).Text_Lambda([this](){return FText::FromString(bUiPeopleOverride?TEXT("People: scene settings"):TEXT("People: prepared clip"));}).OnClicked_Lambda([this](){
        FString External;
        if(bUiPeopleOverride&&!FParse::Value(FCommandLine::Get(),TEXT("TTHumanClip="),External)){SetStatus(TEXT("No prepared people clip was supplied. Set the people count to zero to disable them."));return FReply::Handled();}
        bUiPeopleOverride=!bUiPeopleOverride;InvalidateScenePeople();SetStatus(TEXT("People source applies to the next run."));return FReply::Handled();})];
    auto Fields=SNew(SVerticalBox).IsEnabled_Lambda([this](){return bUiPeopleOverride;});
    auto Field=[&](const TCHAR* Label,const FString& Value,TSharedPtr<SEditableTextBox>& Out){Fields->AddSlot().AutoHeight().Padding(0,3)[SNew(STextBlock).Text(FText::FromString(Label))];Fields->AddSlot().AutoHeight()[SAssignNew(Out,SEditableTextBox).Text(FText::FromString(Value))];};
    Field(TEXT("People count (0 off, up to 64)"),FString::FromInt(ScenePeopleCount),PeopleCountInput);
    Field(TEXT("People seed"),FString::FromInt(ScenePeopleSeed),PeopleSeedInput);
    Field(TEXT("Minimum adult height (metres)"),FString::SanitizeFloat(ScenePeopleMinHeightM),PeopleMinHeightInput);
    Field(TEXT("Maximum adult height (metres)"),FString::SanitizeFloat(ScenePeopleMaxHeightM),PeopleMaxHeightInput);
    Field(TEXT("Placement radius (metres, within scene)"),FString::SanitizeFloat(ScenePeopleRadiusM),PeopleRadiusInput);
    Fields->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text(FText::FromString(TEXT("People follow seeded walking/standing schedules for the selected run duration. Paths use known sidewalks and natural ground. Placement can refuse crowded or steep scenes. Reactive crowd avoidance remains pending.")))];
    PeoplePanel->AddSlot().AutoHeight()[Fields];return PeoplePanel;
}

void ATruthSimulation::InvalidateScenePeople() {
    PreparedPeopleClipPath.Empty();PreparedPeopleClipHash.Empty();PreparedPeopleKey.Empty();PendingPeopleKey.Empty();PendingPeopleSceneHash.Empty();
    PreparedPeopleJobStatus.Reset();
    // Keep bPreparingPeople until the owned process completion is dispatched;
    // a scene change must not turn its clip into a generic location result.
    ScenePeopleRadiusM=FMath::Min(250.,RadiusM*.75);
    if(PeopleRadiusInput)PeopleRadiusInput->SetText(FText::FromString(FString::SanitizeFloat(ScenePeopleRadiusM)));
}

FString ATruthSimulation::ScenePeopleRequestKey(bool bRecord,double& RequiredDurationS) const {
    int32 Count=ScenePeopleCount,PeopleSeed=ScenePeopleSeed;double Low=ScenePeopleMinHeightM,High=ScenePeopleMaxHeightM,Radius=ScenePeopleRadiusM;
    if(PeopleCountInput&&(!LexTryParseString(Count,*PeopleCountInput->GetText().ToString())||!LexTryParseString(PeopleSeed,*PeopleSeedInput->GetText().ToString())||
       !LexTryParseString(Low,*PeopleMinHeightInput->GetText().ToString())||!LexTryParseString(High,*PeopleMaxHeightInput->GetText().ToString())||!LexTryParseString(Radius,*PeopleRadiusInput->GetText().ToString())))return FString();
    if(Count<1||Count>64||!FMath::IsFinite(Low)||!FMath::IsFinite(High)||Low<1.4||Low>High||High>2.05||!FMath::IsFinite(Radius)||Radius<10||Radius>FMath::Min(2000.,RadiusM))return FString();
    int32 Fps=ImageFps,Samples=ImageTemporalSamples;
    if(bRecord&&bExportRgb) {
        if(ImageFpsInput&&!LexTryParseString(Fps,*ImageFpsInput->GetText().ToString()))return FString();
        if(ImageSamplesInput&&!LexTryParseString(Samples,*ImageSamplesInput->GetText().ToString()))return FString();
        if(Fps<1||Fps>120||Samples<1||Samples>64||!FMath::IsFinite(ExposureS)||ExposureS<=0||ExposureS*Fps>1.000001)return FString();
    }
    RequiredDurationS=DurationS;
    if(bRecord&&bExportRgb)RequiredDurationS=FMath::Max(RequiredDurationS,(FMath::CeilToInt(DurationS*Fps-1e-8)-1)/double(Fps)+ExposureS);
    RequiredDurationS=FMath::CeilToDouble(RequiredDurationS*60-1e-8)/60.;
    if(!FMath::IsFinite(RequiredDurationS)||RequiredDurationS<.1||RequiredDurationS>120||int64(Count)*(FMath::RoundToInt64(RequiredDurationS*60)+1)>100000)return FString();
    FString Skin;if(!FParse::Value(FCommandLine::Get(),TEXT("TTHumanSkeletal="),Skin))Skin=FPaths::ProjectDir()/TEXT("data/assets/humans/runtime_asset.json");
    const FString SkinHash=PeopleFileHash(Skin);if(SkinHash.IsEmpty())return FString();
    FString Key=PeopleTextHash(LoadedSceneText)+FString::Printf(TEXT("/%d/%d/%.17g/%.17g/%.17g/%.17g/60/auto/%d/%d/%d/%d/%.17g/"),Count,PeopleSeed,Low,High,Radius,RequiredDurationS,bNativeTerrainActive?1:0,bRecord?1:0,bExportRgb?1:0,Fps,ExposureS)+SkinHash;
    for(const TCHAR* Name:PeopleSources){const FString Hash=PeopleFileHash(FPaths::ProjectDir()/Name);if(Hash.IsEmpty())return FString();Key+=TEXT("/")+FString(Name)+TEXT("/")+Hash;}
    return PeopleTextHash(Key);
}

bool ATruthSimulation::EnsureScenePeopleReady(bool bRecord) {
    if(!bUiPeopleOverride)return true;
    int32 Count=ScenePeopleCount,PeopleSeed=ScenePeopleSeed;double Low=ScenePeopleMinHeightM,High=ScenePeopleMaxHeightM,Radius=ScenePeopleRadiusM;
    if(PeopleCountInput&&!LexTryParseString(Count,*PeopleCountInput->GetText().ToString())){SetStatus(TEXT("Enter an integer people count from 0 to 64."));return false;}
    if(Count<0||Count>64){SetStatus(TEXT("Choose a people count from 0 to 64."));return false;}
    ScenePeopleCount=Count;if(Count==0)return true;
    if(PeopleSeedInput&&(!LexTryParseString(PeopleSeed,*PeopleSeedInput->GetText().ToString())||
       !LexTryParseString(Low,*PeopleMinHeightInput->GetText().ToString())||!LexTryParseString(High,*PeopleMaxHeightInput->GetText().ToString())||!LexTryParseString(Radius,*PeopleRadiusInput->GetText().ToString()))) {SetStatus(TEXT("Enter an integer people count/seed and numeric height/radius values."));return false;}
    if(Count<0||Count>64||!FMath::IsFinite(Low)||!FMath::IsFinite(High)||Low<1.4||Low>High||High>2.05||!FMath::IsFinite(Radius)||Radius<10||Radius>FMath::Min(2000.,RadiusM)){SetStatus(TEXT("People require 0-64 adults, 1.4-2.05 m ordered heights, and a placement radius from 10 m to the scene radius (at most 2000 m)."));return false;}
    ScenePeopleCount=Count;ScenePeopleSeed=PeopleSeed;ScenePeopleMinHeightM=Low;ScenePeopleMaxHeightM=High;ScenePeopleRadiusM=Radius;
    double Duration=0;const FString Key=ScenePeopleRequestKey(bRecord,Duration);
    if(Key.IsEmpty()){SetStatus(TEXT("People need a verified published normal-human asset, valid RGB settings, at most 120 seconds including the last shutter, and at most 100000 actor samples at 60 Hz. Reduce people/duration if needed."));return false;}
    if(Key==PreparedPeopleKey&&!PreparedPeopleClipPath.IsEmpty()&&PeopleFileHash(PreparedPeopleClipPath,64ll*1024*1024)==PreparedPeopleClipHash)return true;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    const FString Directory=Root/TEXT("Saved/PeopleClips")/FGuid::NewGuid().ToString(EGuidFormats::Digits);
    if(!IFileManager::Get().MakeDirectory(*Directory,true)){SetStatus(TEXT("Cannot create a people preparation folder."));return false;}
    const FString SceneHash=PeopleTextHash(LoadedSceneText);FString Snapshot=FPaths::ConvertRelativePathToFull(LoadedScenePath);
    // Reuse an exact current project file; preserve an immutable fallback only
    // when the loaded snapshot is outside the project or differs on disk.
    if(!FPaths::IsUnderDirectory(Snapshot,Root)||PeopleFileHash(Snapshot,512ll*1024*1024)!=SceneHash) {
        Snapshot=Directory/TEXT("scene.json");if(!FFileHelper::SaveStringToFile(LoadedSceneText,*Snapshot,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)){SetStatus(TEXT("Cannot preserve the selected people scene."));return false;}
    }
    const FString Args=FString::Printf(TEXT("\"%s\" --scene \"%s\" --scene-sha256 %s --job-root \"%s\" --request-key %s --count %d --seed %d --duration %.17g --terrain-mode %s --placement-radius %.17g --min-stature %.17g --max-stature %.17g"),
        *(Root/TEXT("tools/prepare_scene_people_job.py")),*Snapshot,*SceneHash,*Directory,*Key,Count,PeopleSeed,Duration,bNativeTerrainActive?TEXT("native"):TEXT("runtime"),Radius,Low,High);
    FString Python=FPlatformMisc::GetEnvironmentVariable(TEXT("TRUTHTRACKS_PYTHON"));if(Python.IsEmpty())Python=Root/TEXT(".venv/Scripts/python.exe");
    PreparationProcess=FPlatformProcess::CreateProc(*Python,*Args,false,true,true,nullptr,0,*Root,nullptr);
    if(!PreparationProcess.IsValid()){SetStatus(TEXT("Could not launch people preparation. Check the project Python environment."));return false;}
    PendingPeopleKey=Key;PendingPeopleSceneHash=SceneHash;PreparedScenePath=Directory/TEXT("clip/human_clip.json");PreparationStatusPath=Directory/TEXT("status.json");
    LastPreparationMessage.Empty();PreparationPollElapsed=0;bPreparing=true;bPreparingPeople=true;bPendingRecord=bRecord;
    SetStatus(TEXT("Preparing people on this location's verified surfaces..."));return false;
}

void ATruthSimulation::CompleteScenePeoplePreparation(int32 ExitCode) {
    bPreparingPeople=false;TSharedPtr<FJsonObject> Status;FString Message,Phase;
    auto Fail=[&](const FString& Reason){PreparedPeopleClipPath.Empty();PreparedPeopleClipHash.Empty();PreparedPeopleKey.Empty();PendingPeopleKey.Empty();PendingPeopleSceneHash.Empty();SetStatus(TEXT("People preparation failed: ")+Reason);
        if(ScenePeopleUiAuditProof){ScenePeopleUiAuditProof->SetBoolField(TEXT("passed"),false);ScenePeopleUiAuditProof->SetStringField(TEXT("phase"),TEXT("worker_refused"));ScenePeopleUiAuditProof->SetStringField(TEXT("reason"),Reason);WritePeopleUiAudit(ScenePeopleUiAuditProof,ScenePeopleUiAuditPath);}
        if(bAutoTest||bVisualTest)FPlatformMisc::RequestExitWithStatus(false,3);};
    if(!PeopleJson(PreparationStatusPath,2ll*1024*1024,Status)){Fail(TEXT("No valid worker status was returned."));return;}
    Status->TryGetStringField(TEXT("message"),Message);bool Passed=false;
    if(ExitCode!=0||!Status->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Status->TryGetStringField(TEXT("phase"),Phase)||Phase!=TEXT("complete")){Fail(Message.IsEmpty()?TEXT("The placement worker refused the requested population."):Message);return;}
    double Duration=0;const FString CurrentKey=ScenePeopleRequestKey(bPendingRecord,Duration);const TSharedPtr<FJsonObject>* Request=nullptr;
    FString ReturnedKey,ReturnedScene,Relative,Hash;
    if(!bUiPeopleOverride||PendingPeopleKey.IsEmpty()||CurrentKey!=PendingPeopleKey||PeopleTextHash(LoadedSceneText)!=PendingPeopleSceneHash||
       !Status->TryGetObjectField(TEXT("request"),Request)||!(*Request)->TryGetStringField(TEXT("request_key"),ReturnedKey)||ReturnedKey!=PendingPeopleKey||
       !(*Request)->TryGetStringField(TEXT("scene_sha256"),ReturnedScene)||ReturnedScene!=PendingPeopleSceneHash||
       !Status->TryGetStringField(TEXT("clip_file"),Relative)||!FPaths::IsRelative(Relative)||!Status->TryGetStringField(TEXT("clip_sha256"),Hash)){Fail(TEXT("The scene, source mode or requested people settings changed; start again."));return;}
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),File=FPaths::ConvertRelativePathToFull(Root/Relative),JobDirectory=FPaths::GetPath(PreparationStatusPath);
    TSharedPtr<FJsonObject> Clip;FString SceneHash;double ClipDuration=0,Hz=0;const TArray<TSharedPtr<FJsonValue>>* Actors=nullptr;const TSharedPtr<FJsonObject>* Support=nullptr;FString TerrainMode;
    if(!FPaths::IsUnderDirectory(File,JobDirectory/TEXT("clip"))||PeopleFileHash(File,64ll*1024*1024)!=Hash||!PeopleJson(File,64ll*1024*1024,Clip)||
       !Clip->TryGetStringField(TEXT("scene_sha256"),SceneHash)||SceneHash!=PendingPeopleSceneHash||!Clip->TryGetNumberField(TEXT("duration_s"),ClipDuration)||!FMath::IsFinite(ClipDuration)||ClipDuration+1e-8<Duration||
       !Clip->TryGetNumberField(TEXT("sample_hz"),Hz)||Hz!=60||!Clip->TryGetArrayField(TEXT("actors"),Actors)||Actors->Num()!=ScenePeopleCount||
       !Clip->TryGetObjectField(TEXT("support"),Support)||!(*Support)->TryGetStringField(TEXT("terrain_mode"),TerrainMode)||TerrainMode!=(bNativeTerrainActive?TEXT("native"):TEXT("runtime"))){Fail(TEXT("The returned people clip did not match its exact scene, size, duration or terrain."));return;}
    for(const auto& Value:*Actors) {const auto Actor=Value->AsObject();double Stature=0,PeopleSeed=0;
        if(!Actor||!Actor->TryGetNumberField(TEXT("stature_m"),Stature)||!FMath::IsFinite(Stature)||Stature<ScenePeopleMinHeightM-1e-8||Stature>ScenePeopleMaxHeightM+1e-8||!Actor->TryGetNumberField(TEXT("seed"),PeopleSeed)||PeopleSeed!=ScenePeopleSeed){Fail(TEXT("The returned body sizes or seed differ from the requested population."));return;}}
    PreparedPeopleClipPath=File;PreparedPeopleClipHash=Hash;PreparedPeopleKey=PendingPeopleKey;PreparedPeopleJobStatus=Status;PendingPeopleKey.Empty();PendingPeopleSceneHash.Empty();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PEOPLE_UI_WORKER_ADOPTED count=%d seed=%d min_m=%.9g max_m=%.9g terrain=%s record=%d key=%s clip=%s sha256=%s"),ScenePeopleCount,ScenePeopleSeed,ScenePeopleMinHeightM,ScenePeopleMaxHeightM,*TerrainMode,bPendingRecord?1:0,*PreparedPeopleKey,*PreparedPeopleClipPath,*PreparedPeopleClipHash);
    if(ScenePeopleUiAuditProof){ScenePeopleUiAuditProof->SetStringField(TEXT("phase"),TEXT("worker_adopted"));ScenePeopleUiAuditProof->SetObjectField(TEXT("worker_status"),Status);WritePeopleUiAudit(ScenePeopleUiAuditProof,ScenePeopleUiAuditPath);}
    StartRun(bPendingRecord);
    if(ScenePeopleUiAuditProof) {
        bool Valid=bRunning&&HumanSkeletalAsset&&Humans.Num()==ScenePeopleCount;double Low=1e9,High=-1e9;
        for(const auto& Human:Humans){const double Height=Human.Scale*1.75;Low=FMath::Min(Low,Height);High=FMath::Max(High,Height);Valid&=Human.SkeletalMesh&&Height>=ScenePeopleMinHeightM-1e-8&&Height<=ScenePeopleMaxHeightM+1e-8;}
        ScenePeopleUiAuditProof->SetBoolField(TEXT("passed"),Valid);ScenePeopleUiAuditProof->SetStringField(TEXT("phase"),TEXT("native_people_loaded"));ScenePeopleUiAuditProof->SetNumberField(TEXT("actual_count"),Humans.Num());ScenePeopleUiAuditProof->SetNumberField(TEXT("actual_min_height_m"),Low);ScenePeopleUiAuditProof->SetNumberField(TEXT("actual_max_height_m"),High);ScenePeopleUiAuditProof->SetBoolField(TEXT("actual_recording"),bRecording);ScenePeopleUiAuditProof->SetStringField(TEXT("actual_clip_sha256"),HumanClipHash);
        Valid&=WritePeopleUiAudit(ScenePeopleUiAuditProof,ScenePeopleUiAuditPath);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PEOPLE_UI_NATIVE_LOADED passed=%d count=%d min_m=%.9g max_m=%.9g record=%d audit=%s"),Valid?1:0,Humans.Num(),Low,High,bRecording?1:0,*ScenePeopleUiAuditPath);
        if(!Valid){bDatasetWriteError=true;FPlatformMisc::RequestExitWithStatus(false,3);}
    }
}

bool ATruthSimulation::RunScenePeopleUIAudit() {
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTScenePeopleUIAudit")))return true;
    const bool Demo=FParse::Param(FCommandLine::Get(),TEXT("TTUiPeopleDemo"));
    auto Proof=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Checks;
    auto Check=[&](const TCHAR* Name,bool Passed){auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("check"),Name);Row->SetBoolField(TEXT("passed"),Passed);Checks.Add(MakeShared<FJsonValueObject>(Row));return Passed;};
    ScenePeopleUiAuditPath=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("Diagnostics")/(TEXT("scene_people_ui_")+FGuid::NewGuid().ToString(EGuidFormats::Digits)+TEXT(".json")));
    IFileManager::Get().MakeDirectory(*FPaths::GetPath(ScenePeopleUiAuditPath),true);
    auto Finish=[&](bool Passed){Proof->SetBoolField(TEXT("passed"),Passed);Proof->SetStringField(TEXT("phase"),Passed?TEXT("controls_ready_awaiting_worker"):TEXT("controls_refused"));Proof->SetArrayField(TEXT("checks"),Checks);Proof->SetBoolField(TEXT("requested_demo"),Demo);Proof->SetStringField(TEXT("scope"),TEXT("Actual native Slate controls and request-key invalidation before asynchronous scene-people preparation. Native loaded counts and worker adoption are appended; actual Dataset pixels/bones/tracks require the separate native run checker."));ScenePeopleUiAuditProof=Proof;const bool Saved=WritePeopleUiAudit(Proof,ScenePeopleUiAuditPath);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PEOPLE_UI_AUDIT passed=%d checks=%d demo=%d path=%s"),Passed&&Saved,Checks.Num(),Demo?1:0,*ScenePeopleUiAuditPath);return Passed&&Saved;};
    const bool Safe=bAutoTest&&FParse::Param(FCommandLine::Get(),TEXT("unattended"))&&!bRunning&&!bPreparing&&!bDatasetRendering&&Targets.IsEmpty()&&FleetTargets.IsEmpty()&&Humans.IsEmpty()&&TargetCount+ShipCount+LargeShipCount+AircraftCount==0&&
        PeopleCountInput&&PeopleSeedInput&&PeopleMinHeightInput&&PeopleMaxHeightInput&&PeopleRadiusInput&&DurationInput&&((Demo&&!bDatasetTest)||(!Demo&&bDatasetTest&&bExportRgb));
    if(!Check(TEXT("unattended_actual_panel_zero_other_targets_and_explicit_mode"),Safe))return Finish(false);
    int32 Count=4,PeopleSeed=42;double Low=1.55,High=1.9,Radius=FMath::Min(100.,RadiusM*.75);
    auto Int=[&](const TCHAR* Name,int32& Value){FString Text;return !FParse::Value(FCommandLine::Get(),Name,Text)||LexTryParseString(Value,*Text);};
    auto Number=[&](const TCHAR* Name,double& Value){FString Text;return !FParse::Value(FCommandLine::Get(),Name,Text)||(LexTryParseString(Value,*Text)&&FMath::IsFinite(Value));};
    if(!Check(TEXT("strict_requested_options"),Int(TEXT("TTUiPeopleCount="),Count)&&Int(TEXT("TTUiPeopleSeed="),PeopleSeed)&&Number(TEXT("TTUiPeopleMinHeight="),Low)&&Number(TEXT("TTUiPeopleMaxHeight="),High)&&Number(TEXT("TTUiPeopleRadius="),Radius)&&Count>=1&&Count<=64&&Low>=1.4&&High<=2.05&&Low<=High&&Radius>=10&&Radius<=FMath::Min(2000.,RadiusM)))return Finish(false);
    const double OriginalDuration=DurationS;const FString OriginalScene=LoadedSceneText;bUiPeopleOverride=true;
    auto Fields=[&](int32 N,int32 S,double A,double B,double R){PeopleCountInput->SetText(FText::FromString(FString::FromInt(N)));PeopleSeedInput->SetText(FText::FromString(FString::FromInt(S)));PeopleMinHeightInput->SetText(FText::FromString(FString::Printf(TEXT("%.17g"),A)));PeopleMaxHeightInput->SetText(FText::FromString(FString::Printf(TEXT("%.17g"),B)));PeopleRadiusInput->SetText(FText::FromString(FString::Printf(TEXT("%.17g"),R)));};
    Fields(0,PeopleSeed,Low,High,Radius);PeopleMinHeightInput->SetText(FText::FromString(TEXT("not_a_height")));
    if(!Check(TEXT("count_zero_skips_worker_and_disabled_settings"),EnsureScenePeopleReady(!Demo)&&ScenePeopleCount==0&&!bPreparing&&!bPreparingPeople))return Finish(false);
    Fields(Count,PeopleSeed,1.9,1.5,Radius);
    if(!Check(TEXT("inverted_height_range_refuses_without_worker"),!EnsureScenePeopleReady(!Demo)&&!bPreparing&&!bPreparingPeople))return Finish(false);
    Fields(Count,PeopleSeed,Low,High,Radius);double Duration=0;const FString OriginalKey=ScenePeopleRequestKey(!Demo,Duration);
    if(!Check(TEXT("valid_requested_controls_have_nonempty_key"),!OriginalKey.IsEmpty()))return Finish(false);
    const FString OtherMode=ScenePeopleRequestKey(Demo,Duration);
    PeopleSeedInput->SetText(FText::FromString(FString::FromInt(PeopleSeed^0x13579)));const FString OtherSeed=ScenePeopleRequestKey(!Demo,Duration);PeopleSeedInput->SetText(FText::FromString(FString::FromInt(PeopleSeed)));
    DurationS=OriginalDuration>.6?OriginalDuration-.5:OriginalDuration+.5;const FString OtherDuration=ScenePeopleRequestKey(!Demo,Duration);DurationS=OriginalDuration;
    LoadedSceneText=OriginalScene+TEXT(" ");const FString OtherScene=ScenePeopleRequestKey(!Demo,Duration);LoadedSceneText=OriginalScene;
    if(!Check(TEXT("mode_seed_duration_scene_changes_invalidate_keys"),!OtherMode.IsEmpty()&&OtherMode!=OriginalKey&&!OtherSeed.IsEmpty()&&OtherSeed!=OriginalKey&&!OtherDuration.IsEmpty()&&OtherDuration!=OriginalKey&&!OtherScene.IsEmpty()&&OtherScene!=OriginalKey))return Finish(false);
    PreparedPeopleClipPath=TEXT("audit_stale_clip");PreparedPeopleClipHash=TEXT("audit_stale_sha");PreparedPeopleKey=OriginalKey;PendingPeopleKey=OriginalKey;PendingPeopleSceneHash=TEXT("audit_stale_scene");PreparedPeopleJobStatus=MakeShared<FJsonObject>();
    InvalidateScenePeople();
    if(!Check(TEXT("generic_scene_invalidation_clears_clip_and_pending_adoption"),PreparedPeopleClipPath.IsEmpty()&&PreparedPeopleClipHash.IsEmpty()&&PreparedPeopleKey.IsEmpty()&&PendingPeopleKey.IsEmpty()&&PendingPeopleSceneHash.IsEmpty()&&!PreparedPeopleJobStatus))return Finish(false);
    Fields(Count,PeopleSeed,Low,High,Radius);ScenePeopleCount=Count;ScenePeopleSeed=PeopleSeed;ScenePeopleMinHeightM=Low;ScenePeopleMaxHeightM=High;ScenePeopleRadiusM=Radius;bDatasetMode=!Demo;
    Proof->SetNumberField(TEXT("requested_count"),Count);Proof->SetNumberField(TEXT("requested_seed"),PeopleSeed);Proof->SetNumberField(TEXT("requested_min_height_m"),Low);Proof->SetNumberField(TEXT("requested_max_height_m"),High);Proof->SetNumberField(TEXT("requested_radius_m"),Radius);Proof->SetNumberField(TEXT("requested_duration_s"),DurationS);Proof->SetStringField(TEXT("actual_terrain_mode"),bNativeTerrainActive?TEXT("native"):TEXT("runtime"));
    return Finish(true);
}
