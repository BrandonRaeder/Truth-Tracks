#include "TruthSimulation.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/PlatformProcess.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString Sha256(const void* Data,uint32 Size) {
    uint8 Hash[SHA256_DIGEST_LENGTH];
    if(!SHA256(static_cast<const uint8*>(Data),Size,Hash))return FString();
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}
}

bool ATruthSimulation::LoadTrafficClip(const FString& ManifestPath) {
    FString Text;TSharedPtr<FJsonObject> Manifest;
    if(!FFileHelper::LoadFileToString(Text,*ManifestPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Manifest)||!Manifest) {SetStatus(TEXT("Cannot read prepared traffic manifest."));return false;}
    FString Binary,Hash,SceneHash;double Count,Duration,ClipSeed;
    if(!Manifest->TryGetStringField(TEXT("binary_file"),Binary)||!Manifest->TryGetStringField(TEXT("binary_sha256"),Hash)||!Manifest->TryGetStringField(TEXT("scene_sha256"),SceneHash)||!Manifest->TryGetNumberField(TEXT("requested_count"),Count)||!Manifest->TryGetNumberField(TEXT("duration_s"),Duration)||!Manifest->TryGetNumberField(TEXT("seed"),ClipSeed)||!FMath::IsFinite(Duration)||Duration<=0||Duration>3600||!Manifest->HasTypedField<EJson::Object>(TEXT("target_intervals"))) {SetStatus(TEXT("Invalid traffic manifest."));return false;}
    FTCHARToUTF8 SceneBytes(*LoadedSceneText);
    if(SceneHash!=Sha256(SceneBytes.Get(),SceneBytes.Length())) {SetStatus(TEXT("Traffic belongs to a different scene snapshot. Prepare it again."));return false;}
    TArray<uint8> Bytes;
    if(IFileManager::Get().FileSize(*Binary)>512ll*1024*1024 || !FFileHelper::LoadFileToArray(Bytes,*Binary)||Hash!=Sha256(Bytes.GetData(),Bytes.Num())) {SetStatus(TEXT("Traffic binary missing, too large or checksum mismatch."));return false;}
    truthclip::Clip Prepared;std::string Error;
    if(!Prepared.load(Bytes.GetData(),Bytes.Num(),Error)||Count!=Prepared.targets.size()) {SetStatus(FString(TEXT("Traffic binary rejected: "))+UTF8_TO_TCHAR(Error.c_str()));return false;}
    TrafficClip=MoveTemp(Prepared);TrafficManifest=Manifest;TrafficManifestPath=ManifestPath;ClipDurationS=Duration;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CONNECTED_TRAFFIC_LOADED count=%d duration=%.3f"),int32(Count),Duration);
    return true;
}

void ATruthSimulation::PrepareTraffic(bool bRecord) {
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    const FString Directory=Root/TEXT("data/traffic_clips")/FGuid::NewGuid().ToString(EGuidFormats::Digits);
    IFileManager::Get().MakeDirectory(*Directory,true);
    const FString Snapshot=Directory/TEXT("scene.json");
    if(!FFileHelper::SaveStringToFile(LoadedSceneText,*Snapshot,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)) {SetStatus(TEXT("Cannot stage traffic scene."));return;}
    const double Duration=bRecord?DurationS:120.;
    const FString Args=FString::Printf(TEXT("\"%s\" --scene \"%s\" --output \"%s\" --count %d --duration %.9f --seed %d"),*(Root/TEXT("tools/prepare_connected_traffic.py")),*Snapshot,*Directory,TargetCount,Duration,Seed);
    FString Python=FPlatformMisc::GetEnvironmentVariable(TEXT("TRUTHTRACKS_PYTHON"));if(Python.IsEmpty())Python=Root/TEXT(".venv/Scripts/python.exe");
    PreparationProcess=FPlatformProcess::CreateProc(*Python,*Args,false,true,true,nullptr,0,*Root,nullptr);
    if(!PreparationProcess.IsValid()){SetStatus(TEXT("Could not launch the traffic backend. Install tools/requirements-traffic.lock.txt."));return;}
    bPreparing=true;bPreparingTraffic=true;bPendingRecord=bRecord;
    PreparedScenePath=Directory/TEXT("manifest.json");PreparationStatusPath=Directory/TEXT("status.json");LastPreparationMessage.Empty();PreparationPollElapsed=0;
    SetStatus(TEXT("Preparing connected traffic and checking junction conflicts…"));
}
