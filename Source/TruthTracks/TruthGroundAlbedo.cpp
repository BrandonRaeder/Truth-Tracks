// Original MIT. Static profile/material binding proof, not calibrated radiometry.
#include "TruthGroundAlbedo.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END
namespace {
const FString AuthorFile=TEXT("data/assets/surfaces/ground_albedo_materials_v1.json");
FString AlbedoHash(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];return SHA256(B.GetData(),B.Num(),H)?BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower():FString();}
bool AlbedoSha(const FString& H){if(H.Len()!=64)return false;for(TCHAR C:H)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;return true;}
bool AlbedoBytes(const FString& File,const FString& Hash,int64 Limit,TArray<uint8>& B){
    if(File.IsEmpty()||!FPaths::IsRelative(File)||File.Contains(TEXT(".."))||File.Contains(TEXT("\\"))||File.Contains(TEXT(":"))||!AlbedoSha(Hash))return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),P=FPaths::ConvertRelativePathToFull(Root/File);const int64 N=IFileManager::Get().FileSize(*P);
    return FPaths::IsUnderDirectory(P,Root)&&N>0&&N<=Limit&&FFileHelper::LoadFileToArray(B,*P)&&AlbedoHash(B)==Hash;
}
bool AlbedoJson(const TArray<uint8>& B,TSharedPtr<FJsonObject>& O){FString S;FFileHelper::BufferToString(S,B.GetData(),B.Num());return FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S),O)&&O.IsValid();}
bool AlbedoNumber(const TSharedPtr<FJsonObject>& O,const FString& Key,double& V,double Low,double High){return O&&O->TryGetNumberField(Key,V)&&FMath::IsFinite(V)&&V>=Low&&V<=High;}
bool AlbedoFieldEqual(const TSharedPtr<FJsonObject>& A,const TSharedPtr<FJsonObject>& B,const FString& Key){const auto X=A->TryGetField(Key),Y=B->TryGetField(Key);return X&&Y&&FJsonValue::CompareEqual(*X,*Y);}
TSharedPtr<FJsonObject> AlbedoSelect(const TSharedPtr<FJsonObject>& O,const TArray<FString>& Keys){auto R=MakeShared<FJsonObject>();for(const auto& K:Keys)if(O->HasField(K))R->SetField(K,O->TryGetField(K));return R;}
TSharedPtr<FJsonObject> AlbedoInputs(const TSharedPtr<FJsonObject>& Scene){
    auto R=AlbedoSelect(Scene,{TEXT("origin"),TEXT("ground_materials")});const TArray<TSharedPtr<FJsonValue>>* Buildings=nullptr;if(!Scene->TryGetArrayField(TEXT("buildings"),Buildings))return nullptr;
    TArray<TSharedPtr<FJsonValue>> Footprints;for(const auto& Value:*Buildings){const TSharedPtr<FJsonObject>* B=nullptr;if(!Value->TryGetObject(B))return nullptr;Footprints.Add(MakeShared<FJsonValueObject>(AlbedoSelect(*B,{TEXT("id"),TEXT("footprint"),TEXT("footprint_holes")})));}R->SetArrayField(TEXT("buildings"),Footprints);const TSharedPtr<FJsonObject>* T=nullptr;
    if(!Scene->TryGetObjectField(TEXT("terrain"),T))return nullptr;
    R->SetObjectField(TEXT("terrain"),AlbedoSelect(*T,{TEXT("imagery_file"),TEXT("imagery_source"),TEXT("imagery_extent_m"),TEXT("west_m"),TEXT("east_m"),TEXT("south_m"),TEXT("north_m")}));
    const TSharedPtr<FJsonObject>* S=nullptr;if(Scene->TryGetObjectField(TEXT("surroundings"),S))R->SetObjectField(TEXT("surroundings"),AlbedoSelect(*S,{TEXT("features"),TEXT("meshes"),TEXT("imagery_file"),TEXT("imagery_sha256"),TEXT("imagery_extent_m")}));return R;
}
FString AlbedoPath(const FString& Kind){
    static const TMap<FString,FString> Names={{TEXT("core"),TEXT("M_GroundSurfaceAlbedoV1")},{TEXT("wet"),TEXT("M_WetGroundAlbedoV1")},{TEXT("context"),TEXT("M_ContextSurfaceAlbedoV1")},
        {TEXT("core_urban"),TEXT("M_GroundSurfaceUrbanAlbedoV1")},{TEXT("wet_urban"),TEXT("M_WetGroundUrbanAlbedoV1")},{TEXT("context_urban"),TEXT("M_ContextSurfaceUrbanAlbedoV1")}};
    const auto* Name=Names.Find(Kind);return Name?TEXT("/Game/Materials/GroundAlbedoV1/")+*Name+TEXT(".")+*Name:FString();
}
bool AlbedoAuthor(TSharedPtr<FJsonObject>& Proof,TArray<uint8>* Saved=nullptr){
    const FString Full=FPaths::ProjectDir()/AuthorFile;TArray<uint8> B;const int64 N=IFileManager::Get().FileSize(*Full);
    if(N<=0||N>4ll*1024*1024||!FFileHelper::LoadFileToArray(B,*Full)||!AlbedoJson(B,Proof))return false;
    FString Version;bool Passed=false;const TSharedPtr<FJsonObject>* Sources=nullptr;
    if(!Proof->TryGetStringField(TEXT("version"),Version)||Version!=TEXT("truthtracks_ground_albedo_materials_v1")||!Proof->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Proof->TryGetObjectField(TEXT("source_sha256"),Sources)||(*Sources)->Values.IsEmpty()||(*Sources)->Values.Num()>32)return false;
    if((*Sources)->Values.Num()!=12)return false;
    for(const FString& File:TArray<FString>{TEXT("tools/surface_materials.py"),TEXT("tools/urban_ground_material.py"),TEXT("tools/wet_surface_material.py"),TEXT("tools/context_material_graph.py"),TEXT("tools/ground_albedo_material.py"),TEXT("tools/ground_albedo_graph.py"),TEXT("tools/author_ground_albedo.py"),TEXT("data/assets/surfaces/provenance.json"),TEXT("data/assets/surfaces/palette_stats.json"),TEXT("data/assets/surfaces/forest_provenance.json"),TEXT("data/assets/surfaces/humid_forest_provenance.json"),TEXT("data/assets/surfaces/ground_albedo_scan_contracts_v1.json")}){FString Hash;TArray<uint8> Data;if(!(*Sources)->TryGetStringField(File,Hash)||!AlbedoBytes(File,Hash,8ll*1024*1024,Data))return false;}
    if(Saved)*Saved=MoveTemp(B);return true;
}
}
namespace truthalbedo {
bool IsMaterial(UMaterialInterface* M){return M&&M->GetMaterial()&&M->GetMaterial()->GetPathName().StartsWith(TEXT("/Game/Materials/GroundAlbedoV1/"));}
bool MaterialProof(UMaterialInterface* M,TSharedPtr<FJsonObject>& Record){
    if(!IsMaterial(M))return false;TSharedPtr<FJsonObject> A;const TSharedPtr<FJsonObject>* Rows=nullptr;
    if(!AlbedoAuthor(A)||!A->TryGetObjectField(TEXT("materials"),Rows)||(*Rows)->Values.Num()!=6)return false;
    const FString Actual=M->GetMaterial()->GetPathName();
    for(const FString& Kind:TArray<FString>{TEXT("core"),TEXT("wet"),TEXT("context"),TEXT("core_urban"),TEXT("wet_urban"),TEXT("context_urban")}){
        if(Actual!=AlbedoPath(Kind))continue;const TSharedPtr<FJsonObject>* Row=nullptr;FString Path,File,Hash;bool Read=false;TArray<uint8> Bytes;
        if(!(*Rows)->TryGetObjectField(Kind,Row)||!(*Row)->TryGetStringField(TEXT("path"),Path)||Path!=Actual||!(*Row)->TryGetStringField(TEXT("file"),File)||File!=TEXT("Content/Materials/GroundAlbedoV1/")+Actual.Mid(Actual.Find(TEXT("."))+1)+TEXT(".uasset")||!(*Row)->TryGetStringField(TEXT("sha256"),Hash)||!AlbedoBytes(File,Hash,32ll*1024*1024,Bytes)||!(*Row)->TryGetBoolField(TEXT("graph_readback"),Read)||!Read)return false;
        float Version=0;if(!M->GetScalarParameterValue(FMaterialParameterInfo(TEXT("GroundAlbedoVersion")),Version)||Version!=1)return false;Record=*Row;return true;
    }return false;
}
}
bool FTruthGroundAlbedo::Initialize(const TSharedPtr<FJsonObject>& Scene){
    LoadedScene=Scene;Bindings.Empty();Declared=Scene&&Scene->HasField(TEXT("ground_albedo"));Valid=!Declared;Profile.Reset();ProfileBytes.Empty();if(!Declared)return true;
    const TSharedPtr<FJsonObject>* S=nullptr;FString File,Hash,Model,Mode;double V=0;
    if(!Scene->TryGetObjectField(TEXT("ground_albedo"),S)||!AlbedoNumber(*S,TEXT("schema_version"),V,1,1)||!(*S)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("scan_anchored_macro_albedo_v1")||!(*S)->TryGetStringField(TEXT("terrain_mode"),Mode)||Mode!=TEXT("runtime")||!(*S)->TryGetStringField(TEXT("file"),File)||!(*S)->TryGetStringField(TEXT("sha256"),Hash)||!AlbedoBytes(File,Hash,4ll*1024*1024,ProfileBytes)||!AlbedoJson(ProfileBytes,Profile))return false;
    Spec=*S;Valid=ValidateInputs();return Valid;
}
bool FTruthGroundAlbedo::ValidateInputs() const {
    if(!Declared)return true;double V=0;FString Model,Mode;const TSharedPtr<FJsonObject> *Inputs=nullptr,*Roles=nullptr,*Sources=nullptr;
    if(!Profile||!AlbedoNumber(Profile,TEXT("schema_version"),V,1,1)||!Profile->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("scan_anchored_macro_albedo_v1")||!Profile->TryGetStringField(TEXT("terrain_mode"),Mode)||Mode!=TEXT("runtime")||!Profile->TryGetObjectField(TEXT("scene_inputs"),Inputs)||!Profile->TryGetObjectField(TEXT("roles"),Roles)||(*Roles)->Values.Num()!=2)return false;
    const auto Current=AlbedoInputs(LoadedScene);if(!Current||!FJsonValue::CompareEqual(FJsonValueObject(Current),FJsonValueObject(*Inputs)))return false;
    const TArray<TSharedPtr<FJsonValue>>* Dependencies=nullptr;if(!Profile->TryGetArrayField(TEXT("dependencies"),Dependencies)||Dependencies->IsEmpty()||Dependencies->Num()>32)return false;
    int64 Total=0;TMap<FString,FString> Names;
    for(const auto& Value:*Dependencies){const TSharedPtr<FJsonObject>* R=nullptr;FString File,Hash;TArray<uint8> B;double Size=0;if(!Value->TryGetObject(R)||!(*R)->TryGetStringField(TEXT("file"),File)||Names.Contains(File)||!(*R)->TryGetStringField(TEXT("sha256"),Hash)||!AlbedoNumber(*R,TEXT("bytes"),Size,1,256ll*1024*1024)||!AlbedoBytes(File,Hash,256ll*1024*1024,B)||Size!=B.Num())return false;Total+=B.Num();if(Total>512ll*1024*1024)return false;Names.Add(File,Hash);}
    auto Required=[&](const TSharedPtr<FJsonObject>& O,const FString& FK,const FString& HK){FString File,Hash;return O&&O->TryGetStringField(FK,File)&&O->TryGetStringField(HK,Hash)&&Names.FindRef(File)==Hash;};
    const TSharedPtr<FJsonObject> *TerrainPtr=nullptr,*GroundPtr=nullptr,*ImageSource=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("terrain"),TerrainPtr)||!LoadedScene->TryGetObjectField(TEXT("ground_materials"),GroundPtr)||!(*TerrainPtr)->TryGetObjectField(TEXT("imagery_source"),ImageSource))return false;
    const auto Terrain=*TerrainPtr,Ground=*GroundPtr;FString ImageFile,ImageHash;
    if(!Terrain->TryGetStringField(TEXT("imagery_file"),ImageFile)||!(*ImageSource)->TryGetStringField(TEXT("sha256"),ImageHash)||Names.FindRef(ImageFile)!=ImageHash||!Required(Ground,TEXT("mask_file"),TEXT("mask_sha256")))return false;
    for(const auto& Pair:TArray<TPair<FString,FString>>{{TEXT("natural_surfaces"),TEXT("mask_file")},{TEXT("forest_floor"),TEXT("file")}}){const TSharedPtr<FJsonObject>* R=nullptr;if(Ground->TryGetObjectField(Pair.Key,R)&&!Required(*R,Pair.Value,TEXT("sha256")))return false;}
    const TSharedPtr<FJsonObject>* Surround=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("surroundings"),Surround)){
        if(!Required(*Surround,TEXT("imagery_file"),TEXT("imagery_sha256")))return false;const TSharedPtr<FJsonObject>* Features=nullptr;
        if((*Surround)->TryGetObjectField(TEXT("features"),Features)){
            const TSharedPtr<FJsonObject> *Meshes=nullptr,*Land=nullptr;
            if(!Required(*Features,TEXT("file"),TEXT("sha256"))||!(*Surround)->TryGetObjectField(TEXT("meshes"),Meshes)||!(*Meshes)->TryGetObjectField(TEXT("land"),Land)||!Required(*Land,TEXT("file"),TEXT("sha256")))return false;
            if((*Features)->HasField(TEXT("collar_imagery_file"))&&!Required(*Features,TEXT("collar_imagery_file"),TEXT("collar_imagery_sha256")))return false;
            const TSharedPtr<FJsonObject>* CG=nullptr;if((*Features)->TryGetObjectField(TEXT("ground_materials"),CG)){const TSharedPtr<FJsonObject>* Masks=nullptr;if(!(*CG)->TryGetObjectField(TEXT("masks"),Masks))return false;for(const FString& K:TArray<FString>{TEXT("base"),TEXT("natural"),TEXT("forest")}){const TSharedPtr<FJsonObject>* M=nullptr;if(!(*Masks)->TryGetObjectField(K,M)||!Required(*M,TEXT("file"),TEXT("sha256")))return false;}}
        }
    }
    if(!Profile->TryGetObjectField(TEXT("source_sha256"),Sources)||(*Sources)->Values.Num()!=3)return false;
    for(const FString& File:TArray<FString>{TEXT("tools/ground_albedo.py"),TEXT("tools/ground_albedo_material.py"),TEXT("tools/prepare_ground_albedo.py")}){FString Hash;TArray<uint8> B;if(!(*Sources)->TryGetStringField(File,Hash)||!AlbedoBytes(File,Hash,4ll*1024*1024,B))return false;}
    TSharedPtr<FJsonObject> Author;const TSharedPtr<FJsonObject>* Contracts=nullptr;if(!AlbedoAuthor(Author)||!Author->TryGetObjectField(TEXT("scan_contracts"),Contracts))return false;
    for(const FString& GroundRole:TArray<FString>{TEXT("grass"),TEXT("soil")}){
        const TSharedPtr<FJsonObject> *R=nullptr,*C=nullptr;bool Enabled=false;double Ref=0,Count=0,Clip=0;
        if(!(*Roles)->TryGetObjectField(GroundRole,R)||!(*Contracts)->TryGetObjectField(GroundRole,C)||!(*R)->TryGetBoolField(TEXT("enabled"),Enabled)||!AlbedoNumber(*R,TEXT("reference_luminance"),Ref,1e-6,1)||!AlbedoNumber(*R,TEXT("cohort_samples"),Count,0,65536)||Count!=FMath::FloorToDouble(Count)||!AlbedoNumber(*R,TEXT("source_clipped_channel_fraction"),Clip,0,1)||Enabled!=(Count>=64&&Clip<=.2))return false;
        for(const auto& Pair:(*C)->Values)if(!AlbedoFieldEqual(*R,*C,FString(*Pair.Key)))return false;
        if(!Required(*C,TEXT("scan_file"),TEXT("scan_sha256")))return false;
        if(!Enabled&&Ref!=(*C)->GetNumberField(TEXT("anchor_luminance")))return false;
    }return true;
}
UMaterialInterface* FTruthGroundAlbedo::Material(const FString& Variant,bool Urban) const {
    if(!Declared||!Valid)return nullptr;const FString Path=AlbedoPath(Variant+(Urban?TEXT("_urban"):TEXT("")));auto* M=LoadObject<UMaterialInterface>(nullptr,*Path);TSharedPtr<FJsonObject> Record;return truthalbedo::MaterialProof(M,Record)?M:nullptr;
}
bool FTruthGroundAlbedo::Readback(const FBinding& Binding,TSharedPtr<FJsonObject>& Row) const {
    auto* M=Binding.Material.Get();TSharedPtr<FJsonObject> Asset;if(!M||!truthalbedo::MaterialProof(M,Asset))return false;
    Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("consumer"),Binding.Consumer);Row->SetStringField(TEXT("actual_material_instance"),M->GetPathName());Row->SetObjectField(TEXT("material"),Asset);auto Scalars=MakeShared<FJsonObject>();
    const auto Roles=Profile->GetObjectField(TEXT("roles"));
    for(const FString& GroundRole:TArray<FString>{TEXT("grass"),TEXT("soil")}){const auto R=Roles->GetObjectField(GroundRole);const FString Prefix=GroundRole==TEXT("grass")?TEXT("GroundGrassAlbedo"):TEXT("GroundSoilAlbedo");
        for(const auto& Pair:TArray<TPair<FString,float>>{{Prefix+TEXT("SourceLuma"),float(R->GetNumberField(TEXT("reference_luminance")))},{Prefix+TEXT("Enabled"),R->GetBoolField(TEXT("enabled"))?1.f:0.f},{TEXT("GroundAlbedoVersion"),1.f}}){float Actual=0;if(!M->GetScalarParameterValue(FMaterialParameterInfo(*Pair.Key),Actual)||!FMath::IsFinite(Actual)||Actual!=Pair.Value)return false;Scalars->SetNumberField(Pair.Key,Actual);}}
    Row->SetObjectField(TEXT("actual_scalars"),Scalars);Row->SetBoolField(TEXT("passed"),true);return true;
}
bool FTruthGroundAlbedo::Bind(UMaterialInstanceDynamic* M,const FString& Consumer){
    if(!Declared)return true;if(!Valid||!M||Bindings.ContainsByPredicate([&](const FBinding& B){return B.Consumer==Consumer;}))return false;const auto Roles=Profile->GetObjectField(TEXT("roles"));
    for(const FString& GroundRole:TArray<FString>{TEXT("grass"),TEXT("soil")}){const auto R=Roles->GetObjectField(GroundRole);const FString Prefix=GroundRole==TEXT("grass")?TEXT("GroundGrassAlbedo"):TEXT("GroundSoilAlbedo");M->SetScalarParameterValue(FName(*(Prefix+TEXT("SourceLuma"))),float(R->GetNumberField(TEXT("reference_luminance"))));M->SetScalarParameterValue(FName(*(Prefix+TEXT("Enabled"))),R->GetBoolField(TEXT("enabled"))?1.f:0.f);}
    FBinding B;B.Consumer=Consumer;B.Material.Reset(M);TSharedPtr<FJsonObject> Row;if(!Readback(B,Row))return false;Bindings.Add(MoveTemp(B));return true;
}
bool FTruthGroundAlbedo::Save(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest) const {
    if(!Declared)return true;if(!Valid||!ValidateInputs()||Bindings.IsEmpty())return false;TSet<FString> Seen;TArray<TSharedPtr<FJsonValue>> Rows;
    for(const auto& B:Bindings){TSharedPtr<FJsonObject> Row;if(!Readback(B,Row))return false;Seen.Add(B.Consumer);Rows.Add(MakeShared<FJsonValueObject>(Row));}
    if(!Seen.Contains(TEXT("core_runtime")))return false;
    const TSharedPtr<FJsonObject> *Surround=nullptr,*Features=nullptr,*Ground=nullptr;const bool HasContext=LoadedScene->TryGetObjectField(TEXT("surroundings"),Surround)&&(*Surround)->TryGetObjectField(TEXT("features"),Features)&&(*Features)->TryGetObjectField(TEXT("ground_materials"),Ground);
    if(HasContext&&(!Seen.Contains(TEXT("context_runtime"))||!Seen.Contains(TEXT("context_seabed_runtime"))))return false;
    TSharedPtr<FJsonObject> A;TArray<uint8> AB;if(!AlbedoAuthor(A,&AB))return false;const FString Folder=Directory/TEXT("ground_albedo");if(!IFileManager::Get().MakeDirectory(*Folder,true)||!FFileHelper::SaveArrayToFile(ProfileBytes,*(Folder/TEXT("profile.json")))||!FFileHelper::SaveArrayToFile(AB,*(Folder/TEXT("materials.json"))))return false;
    auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("version"),TEXT("truthtracks_ground_albedo_runtime_v1"));Proof->SetStringField(TEXT("terrain_mode"),TEXT("runtime"));Proof->SetStringField(TEXT("profile_file"),TEXT("ground_albedo/profile.json"));Proof->SetStringField(TEXT("profile_sha256"),AlbedoHash(ProfileBytes));Proof->SetStringField(TEXT("material_proof_file"),TEXT("ground_albedo/materials.json"));Proof->SetStringField(TEXT("material_proof_sha256"),AlbedoHash(AB));Proof->SetArrayField(TEXT("bindings"),Rows);
    auto Sources=MakeShared<FJsonObject>();for(const FString& File:TArray<FString>{TEXT("Source/TruthTracks/TruthGroundAlbedo.h"),TEXT("Source/TruthTracks/TruthGroundAlbedo.cpp"),TEXT("Source/TruthTracks/TruthGroundAlbedoIntegration.cpp"),TEXT("Source/TruthTracks/TruthTerrain.cpp"),TEXT("Source/TruthTracks/TruthSurroundings.cpp"),TEXT("Source/TruthTracks/TruthUrbanPaving.cpp"),TEXT("Source/TruthTracks/TruthSimulation.h"),TEXT("Source/TruthTracks/TruthSimulation.cpp")}){TArray<uint8> B;if(!FFileHelper::LoadFileToArray(B,*(FPaths::ProjectDir()/File))||B.Num()>2*1024*1024)return false;Sources->SetStringField(File,AlbedoHash(B));}
    Proof->SetObjectField(TEXT("native_source_sha256"),Sources);Proof->SetStringField(TEXT("scope"),TEXT("Static actual parent/package/profile and four float32 scalar readbacks; unchanged source classes, normals and roughness. No per-pixel, calibrated reflectance, full de-lighting or performance acceptance."));Manifest->SetObjectField(TEXT("ground_albedo_runtime"),Proof);return true;
}
