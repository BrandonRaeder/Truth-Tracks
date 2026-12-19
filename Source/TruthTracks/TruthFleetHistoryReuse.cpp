// Original TruthTracks immutable ship-history reuse preservation, MIT.
#include "TruthSimulation.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
constexpr int64 CacheMiB=1024ll*1024;
bool CacheSha(const FString& Value) {
    if(Value.Len()!=64)return false;
    for(TCHAR C:Value)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;
    return true;
}
bool CacheToken(const FString& Value) {
    if(Value.IsEmpty()||Value.Len()>64)return false;
    for(TCHAR C:Value)if(!((C>='0'&&C<='9')||(C>='A'&&C<='Z')||(C>='a'&&C<='z')||C=='_'))return false;
    return true;
}
bool CacheRelative(const FString& Value) {
    if(Value.IsEmpty()||Value.Len()>256||Value.Contains(TEXT("\\"))||Value.Contains(TEXT(":"))||Value.StartsWith(TEXT("/")))return false;
    TArray<FString> Parts;Value.ParseIntoArray(Parts,TEXT("/"),false);
    for(const auto& Part:Parts)if(Part.IsEmpty()||Part==TEXT(".")||Part==TEXT(".."))return false;
    return true;
}
bool CacheBytes(const FString& File,const FString& Expected,int64 Limit,TArray<uint8>& Bytes,int64& Aggregate) {
    const int64 Size=IFileManager::Get().FileSize(*File);
    if(!CacheSha(Expected)||Size<=0||Size>Limit||Size>1024*CacheMiB-Aggregate||!FFileHelper::LoadFileToArray(Bytes,*File))return false;
    uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=Expected)return false;
    Aggregate+=Bytes.Num();return true;
}
bool CacheJson(const TArray<uint8>& Bytes,TSharedPtr<FJsonObject>& Object) {
    FString Text;FFileHelper::BufferToString(Text,Bytes.GetData(),Bytes.Num());
    return FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Object)&&Object.IsValid();
}
bool CacheBool(const TSharedPtr<FJsonObject>& Object,const TCHAR* Name,bool Expected) {
    bool Value=false;return Object&&Object->TryGetBoolField(Name,Value)&&Value==Expected;
}
bool CacheVersion(const TSharedPtr<FJsonObject>& Object) {
    FString Version;return Object&&Object->TryGetStringField(TEXT("version"),Version)&&Version==TEXT("truthtracks_verified_ship_history_reuse_v1");
}
bool CacheCopy(const FString& Destination,const FString& Relative,const TArray<uint8>& Bytes) {
    if(Destination.IsEmpty())return true;
    const FString Path=Destination/Relative;IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true);
    return FFileHelper::SaveArrayToFile(Bytes,*Path);
}
int64 CacheFileLimit(const FString& Relative,const TSet<FString>& ShipIds) {
    if(Relative==TEXT("manifest.json"))return 4*CacheMiB;
    if(Relative==TEXT("fleet.bin"))return 512*CacheMiB;
    if(Relative==TEXT("fleet_visuals.json"))return 4*CacheMiB;
    if(Relative==TEXT("seakeeping_environment.json"))return 131072;
    if(Relative.StartsWith(TEXT("hydrodynamic_hulls/"))&&Relative.EndsWith(TEXT(".json"))&&CacheSha(Relative.Mid(19,64))&&Relative.Len()==19+64+5)return CacheMiB;
    if(Relative.StartsWith(TEXT("spectral_response/"))) {
        const FString Leaf=Relative.Mid(18);const FString Id=FPaths::GetBaseFilename(Leaf);
        if(ShipIds.Contains(Id)&&Leaf==Id+TEXT(".json"))return CacheMiB;
        if(ShipIds.Contains(Id)&&Leaf==Id+TEXT(".bin"))return 64*CacheMiB;
    }
    return 0;
}
}

bool ATruthSimulation::PreserveFleetHistoryReuse(const FString& Destination) const {
    if(!FleetManifest)return false;
    if(!FleetManifest->HasField(TEXT("ship_history_reuse")))return true;
    const TSharedPtr<FJsonObject>* Reuse=nullptr;const TArray<TSharedPtr<FJsonValue>>* Actors=nullptr;const TArray<TSharedPtr<FJsonValue>>* IdList=nullptr;
    FString ProofFile,ProofHash,ParentFile,ParentHash,ParentBinaryHash;
    if(!FleetManifest->TryGetObjectField(TEXT("ship_history_reuse"),Reuse)||!CacheVersion(*Reuse)||!CacheBool(*Reuse,TEXT("passed"),true)||
       !CacheBool(*Reuse,TEXT("force_integration_reexecuted"),false)||!(*Reuse)->TryGetStringField(TEXT("proof_file"),ProofFile)||ProofFile!=TEXT("ship_cache_reuse.json")||
       !(*Reuse)->TryGetStringField(TEXT("proof_sha256"),ProofHash)||!(*Reuse)->TryGetStringField(TEXT("parent_manifest_file"),ParentFile)||ParentFile!=TEXT("ship_cache_parent/manifest.json")||
       !(*Reuse)->TryGetStringField(TEXT("parent_manifest_sha256"),ParentHash)||!(*Reuse)->TryGetStringField(TEXT("parent_binary_sha256"),ParentBinaryHash)||
       !(*Reuse)->TryGetArrayField(TEXT("reused_ship_ids"),IdList)||!FleetManifest->TryGetArrayField(TEXT("actors"),Actors))return false;
    TArray<FString> ShipIds;TSet<FString> ShipSet;TMap<FString,TSharedPtr<FJsonObject>> Ships;
    for(const auto& Value:*Actors) {
        const auto Actor=Value->AsObject();FString Class,Id;if(!Actor||!Actor->TryGetStringField(TEXT("class"),Class))return false;
        if(Class!=TEXT("ship"))continue;
        if(!Actor->TryGetStringField(TEXT("id"),Id)||!CacheToken(Id)||ShipSet.Contains(Id))return false;
        ShipIds.Add(Id);ShipSet.Add(Id);Ships.Add(Id,Actor);
    }
    if(ShipIds.IsEmpty()||ShipIds.Num()>32||IdList->Num()!=ShipIds.Num())return false;
    for(int32 I=0;I<ShipIds.Num();++I)if((*IdList)[I]->AsString()!=ShipIds[I]||(*Actors)[I]->AsObject()!=Ships[ShipIds[I]])return false;
    int64 Aggregate=0;TArray<uint8> Bytes;TSharedPtr<FJsonObject> Proof,Parent;
    if(!CacheBytes(FleetClipDirectory/ProofFile,ProofHash,32*CacheMiB,Bytes,Aggregate)||!CacheJson(Bytes,Proof)||!CacheVersion(Proof)||!CacheBool(Proof,TEXT("passed"),true)||
       !CacheBool(Proof,TEXT("child_ship_samples_byte_identical"),true)||!CacheCopy(Destination,ProofFile,Bytes))return false;
    FString DeclaredParentHash,SourceCatalogHash,CurrentCatalogHash,SceneHash;
    if(!Proof->TryGetStringField(TEXT("parent_manifest_sha256"),DeclaredParentHash)||DeclaredParentHash!=ParentHash||
       !Proof->TryGetStringField(TEXT("source_catalog_sha256"),SourceCatalogHash)||!Proof->TryGetStringField(TEXT("current_catalog_sha256"),CurrentCatalogHash)||
       CurrentCatalogHash!=FleetManifest->GetStringField(TEXT("visual_catalog_sha256"))||!Proof->TryGetStringField(TEXT("scene_sha256"),SceneHash)||SceneHash!=FleetManifest->GetStringField(TEXT("scene_sha256")))return false;
    const TSharedPtr<FJsonObject>* ParentFiles=nullptr;const TArray<TSharedPtr<FJsonValue>>* Plans=nullptr;
    if(!Proof->TryGetObjectField(TEXT("parent_files"),ParentFiles)||(*ParentFiles)->Values.Num()<3||(*ParentFiles)->Values.Num()>4+3*ShipIds.Num()||
       !Proof->TryGetArrayField(TEXT("plans"),Plans)||Plans->Num()!=ShipIds.Num())return false;
    for(const TCHAR* Name:{TEXT("independent_pressure_history"),TEXT("child_ship_history_validation")}) {
        const TSharedPtr<FJsonObject>* Passed=nullptr;if(!Proof->TryGetObjectField(Name,Passed)||!CacheBool(*Passed,TEXT("passed"),true))return false;
    }
    for(int32 I=0;I<Plans->Num();++I) {
        const auto Plan=(*Plans)[I]->AsObject();FString Id,Model;
        if(!Plan||!Plan->TryGetStringField(TEXT("actor_id"),Id)||Id!=ShipIds[I]||!Plan->TryGetStringField(TEXT("model_id"),Model)||Model!=Ships[Id]->GetStringField(TEXT("visual_model"))||!CacheBool(Plan,TEXT("force_sources_current"),true))return false;
    }
    // Recheck declared current tools without exporting source files or following
    // proof-supplied absolute paths. Parent source hashes remain historical.
    const TSharedPtr<FJsonObject>* Sources=nullptr;
    if(!Proof->TryGetObjectField(TEXT("composition_sources"),Sources)||(*Sources)->Values.IsEmpty()||(*Sources)->Values.Num()>64)return false;
    const TSharedPtr<FJsonObject>* DeclaredSources=nullptr;if(!FleetManifest->TryGetObjectField(TEXT("generator_sources"),DeclaredSources)||(*DeclaredSources)->Values.Num()!=(*Sources)->Values.Num())return false;
    for(const auto& Source:(*Sources)->Values) {
        const FString SourceKey(*Source.Key);
        FString Hash,Declared;
        if(!CacheRelative(SourceKey)||SourceKey.Contains(TEXT("/"))||!SourceKey.EndsWith(TEXT(".py"))||!Source.Value->TryGetString(Hash)||
           !(*DeclaredSources)->TryGetStringField(Source.Key,Declared)||Declared!=Hash)return false;
        TArray<uint8> ToolBytes;int64 ToolBudget=0;if(!CacheBytes(FPaths::ProjectDir()/TEXT("tools")/SourceKey,Hash,CacheMiB,ToolBytes,ToolBudget))return false;
    }
    FString ParentManifestMapHash,ParentBinaryMapHash;
    if(!(*ParentFiles)->TryGetStringField(TEXT("manifest.json"),ParentManifestMapHash)||ParentManifestMapHash!=ParentHash||
       !(*ParentFiles)->TryGetStringField(TEXT("fleet.bin"),ParentBinaryMapHash)||ParentBinaryMapHash!=ParentBinaryHash)return false;
    TSet<FString> Copied;TMap<FString,TSharedPtr<FJsonObject>> ParentForcings;uint32 ParentCount=0,ParentTicks=0;
    for(const auto& File:(*ParentFiles)->Values) {
        const FString FileKey(*File.Key);
        FString Hash;if(!CacheRelative(FileKey)||!File.Value->TryGetString(Hash))return false;
        const int64 Limit=CacheFileLimit(FileKey,ShipSet);if(Limit<=0)return false;
        const FString Relative=TEXT("ship_cache_parent/")+FileKey;
        if(!CacheBytes(FleetClipDirectory/Relative,Hash,Limit,Bytes,Aggregate))return false;
        if(File.Key==TEXT("manifest.json")) {
            if(!CacheJson(Bytes,Parent)||Parent->HasField(TEXT("ship_history_reuse"))||Parent->GetStringField(TEXT("binary_sha256"))!=ParentBinaryHash||
               Parent->GetStringField(TEXT("visual_catalog_sha256"))!=SourceCatalogHash||Parent->GetStringField(TEXT("scene_sha256"))!=SceneHash||Parent->GetStringField(TEXT("utc"))!=FleetManifest->GetStringField(TEXT("utc")))return false;
        }
        if(FileKey.StartsWith(TEXT("spectral_response/"))&&FileKey.EndsWith(TEXT(".json"))) {
            TSharedPtr<FJsonObject> Forcing;if(!CacheJson(Bytes,Forcing))return false;ParentForcings.Add(FileKey,Forcing);
        }
        if(File.Key==TEXT("fleet.bin")) {
            if(Bytes.Num()<24||FMemory::Memcmp(Bytes.GetData(),"TTF1",4))return false;
            uint32 Version=0;double Step=0;FMemory::Memcpy(&Version,Bytes.GetData()+4,4);FMemory::Memcpy(&ParentCount,Bytes.GetData()+8,4);FMemory::Memcpy(&ParentTicks,Bytes.GetData()+12,4);FMemory::Memcpy(&Step,Bytes.GetData()+16,8);
            if(Version!=1||ParentCount<uint32(ShipIds.Num())||ParentCount>32||ParentTicks!=FleetClip.ticks||Step!=FleetClip.step||Bytes.Num()!=24ll+int64(ParentCount)*ParentTicks*104)return false;
            for(uint32 Row=0;Row<ParentTicks;++Row)for(int32 Ship=0;Ship<ShipIds.Num();++Ship) {
                const auto& S=FleetClip.samples[size_t(Row)*FleetClip.count+Ship];
                const double Child[13]={S.position.x,S.position.y,S.position.z,S.velocity.x,S.velocity.y,S.velocity.z,S.rotation.x,S.rotation.y,S.rotation.z,S.rotation.w,S.angularVelocity.x,S.angularVelocity.y,S.angularVelocity.z};
                if(FMemory::Memcmp(Child,Bytes.GetData()+24+(int64(Row)*ParentCount+Ship)*104,104))return false;
            }
        }
        if(!CacheCopy(Destination,Relative,Bytes))return false;Copied.Add(FileKey);
    }
    const TArray<TSharedPtr<FJsonValue>>* ParentActors=nullptr;
    if(!Parent||!Parent->TryGetArrayField(TEXT("actors"),ParentActors)||ParentActors->Num()!=int32(ParentCount)||ParentActors->Num()<ShipIds.Num())return false;
    FString EnvironmentFile,EnvironmentHash,RecordedHash;
    if(!Parent->TryGetStringField(TEXT("seakeeping_environment_file"),EnvironmentFile)||EnvironmentFile!=TEXT("seakeeping_environment.json")||
       !Parent->TryGetStringField(TEXT("seakeeping_environment_sha256"),EnvironmentHash)||!(*ParentFiles)->TryGetStringField(EnvironmentFile,RecordedHash)||RecordedHash!=EnvironmentHash)return false;
    TSet<FString> ExpectedFiles;ExpectedFiles.Add(TEXT("manifest.json"));ExpectedFiles.Add(TEXT("fleet.bin"));ExpectedFiles.Add(EnvironmentFile);
    for(int32 I=0;I<ShipIds.Num();++I) {
        const auto ParentActor=(*ParentActors)[I]->AsObject();
        if(!ParentActor||ParentActor->GetStringField(TEXT("id"))!=ShipIds[I]||ParentActor->GetStringField(TEXT("class"))!=TEXT("ship")||ParentActor->GetStringField(TEXT("visual_model"))!=Ships[ShipIds[I]]->GetStringField(TEXT("visual_model")))return false;
        const TSharedPtr<FJsonObject>* Response=nullptr;const TSharedPtr<FJsonObject>* History=nullptr;
        FString ForcingFile,ForcingHash,HullFile,HullHash,HistoryFile,HistoryHash;
        if(!ParentActor->TryGetObjectField(TEXT("spectral_response"),Response)||
           !(*Response)->TryGetStringField(TEXT("forcing_file"),ForcingFile)||ForcingFile!=TEXT("spectral_response/")+ShipIds[I]+TEXT(".json")||
           !(*Response)->TryGetStringField(TEXT("forcing_sha256"),ForcingHash)||!(*ParentFiles)->TryGetStringField(ForcingFile,RecordedHash)||RecordedHash!=ForcingHash||
           !(*Response)->TryGetStringField(TEXT("hull_file"),HullFile)||!(*Response)->TryGetStringField(TEXT("hull_sha256"),HullHash)||
           !(*ParentFiles)->TryGetStringField(HullFile,RecordedHash)||RecordedHash!=HullHash||!ParentForcings.Contains(ForcingFile)||
           !ParentForcings[ForcingFile]->TryGetObjectField(TEXT("force_history"),History)||
           !(*History)->TryGetStringField(TEXT("file"),HistoryFile)||HistoryFile!=TEXT("spectral_response/")+ShipIds[I]+TEXT(".bin")||
           !(*History)->TryGetStringField(TEXT("sha256"),HistoryHash)||!(*ParentFiles)->TryGetStringField(HistoryFile,RecordedHash)||RecordedHash!=HistoryHash)return false;
        ExpectedFiles.Add(ForcingFile);ExpectedFiles.Add(HullFile);ExpectedFiles.Add(HistoryFile);
    }
    // This catalog is always snapshotted by the composer, including parents
    // that originally referenced the unchanged project catalog by hash.
    if(!Copied.Contains(TEXT("fleet_visuals.json"))) {
        const FString Relative=TEXT("ship_cache_parent/fleet_visuals.json");
        if(!CacheBytes(FleetClipDirectory/Relative,SourceCatalogHash,4*CacheMiB,Bytes,Aggregate)||!CacheCopy(Destination,Relative,Bytes))return false;
    } else {if(!(*ParentFiles)->TryGetStringField(TEXT("fleet_visuals.json"),RecordedHash)||RecordedHash!=SourceCatalogHash)return false;ExpectedFiles.Add(TEXT("fleet_visuals.json"));}
    if(Copied.Num()!=ExpectedFiles.Num())return false;
    for(const auto& Expected:ExpectedFiles)if(!Copied.Contains(Expected))return false;
    return true;
}
