// Original MIT. Native saved-input/texture identity checks, no material authoring.
#include "TruthGroundRoleCoverage.h"
#include "TruthSceneValidation.h"
#include "Dom/JsonObject.h"
#include "GameFramework/Actor.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/Texture2D.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString RoleHash(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];SHA256(B.GetData(),B.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
bool RoleBytes(const TSharedPtr<FJsonObject>& R,int64 Limit,TArray<uint8>& B){FString File,Hash;if(!R||!R->TryGetStringField(TEXT("file"),File)||!R->TryGetStringField(TEXT("sha256"),Hash)||Hash.Len()!=64||File.IsEmpty()||!FPaths::IsRelative(File)||File.Contains(TEXT(".."))||File.Contains(TEXT(":"))||File.Contains(TEXT("\\")))return false;for(TCHAR C:Hash)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),Path=FPaths::ConvertRelativePathToFull(Root/File);const int64 Size=IFileManager::Get().FileSize(*Path);return FPaths::IsUnderDirectory(Path,Root)&&Size>0&&Size<=Limit&&FFileHelper::LoadFileToArray(B,*Path)&&RoleHash(B)==Hash;}
bool RoleJson(const TSharedPtr<FJsonObject>& R,int64 Limit,TSharedPtr<FJsonObject>& O){TArray<uint8> B;if(!RoleBytes(R,Limit,B))return false;FString Text;FFileHelper::BufferToString(Text,B.GetData(),B.Num());return FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),O)&&O.IsValid();}
bool RoleEqual(const TSharedPtr<FJsonObject>& A,const TSharedPtr<FJsonObject>& B){return A&&B&&FJsonValue::CompareEqual(FJsonValueObject(A),FJsonValueObject(B));}
bool RoleField(const TSharedPtr<FJsonObject>& A,const TSharedPtr<FJsonObject>& B,const TCHAR* K){if(!A||!B)return false;const auto X=A->TryGetField(FString(K)),Y=B->TryGetField(FString(K));return bool(X)==bool(Y)&&(!X||FJsonValue::CompareEqual(*X,*Y));}
TSharedPtr<FJsonObject> RoleClean(const TSharedPtr<FJsonObject>& S){auto C=MakeShared<FJsonObject>(*S);C->RemoveField(TEXT("pedestrian_surfaces"));C->RemoveField(TEXT("ground_albedo"));const TSharedPtr<FJsonObject>* G=nullptr;if(C->TryGetObjectField(TEXT("ground_materials"),G)){auto P=MakeShared<FJsonObject>(**G);P->RemoveField(TEXT("appearance_coverage"));C->SetObjectField(TEXT("ground_materials"),P);}return C;}
TSharedPtr<FJsonObject> RoleContext(const TSharedPtr<FJsonObject>& S){const TSharedPtr<FJsonObject> *C=nullptr,*F=nullptr;return S->TryGetObjectField(TEXT("surroundings"),C)&&(*C)->TryGetObjectField(TEXT("features"),F)?*F:nullptr;}
TSharedPtr<FJsonObject> RoleContextGeometry(const TSharedPtr<FJsonObject>& S){const TSharedPtr<FJsonObject> *C=nullptr,*F=nullptr;if(!S->TryGetObjectField(TEXT("surroundings"),C))return nullptr;auto Copy=MakeShared<FJsonObject>(**C);if(Copy->TryGetObjectField(TEXT("features"),F)){auto P=MakeShared<FJsonObject>(**F);for(const TCHAR* K:{TEXT("ground_materials"),TEXT("understory"),TEXT("forest_grass")})P->RemoveField(K);Copy->SetObjectField(TEXT("features"),P);}return Copy;}
FName RoleParameter(const FString& LayerRole){return LayerRole==TEXT("base")?TEXT("SurfaceMask"):LayerRole==TEXT("natural")?TEXT("NaturalSurfaceMask"):TEXT("ForestFloorMask");}
}

UTruthGroundRoleCoverage* UTruthGroundRoleCoverage::Create(AActor* Owner,const TSharedPtr<FJsonObject>& Scene,bool& Valid){Valid=true;const TSharedPtr<FJsonObject>* Ground=nullptr;if(!Scene->TryGetObjectField(TEXT("ground_materials"),Ground)||!(*Ground)->HasField(TEXT("appearance_coverage")))return nullptr;auto* C=NewObject<UTruthGroundRoleCoverage>(Owner);if(!C->Initialize(Scene)){Valid=false;C->DestroyComponent();return nullptr;}C->RegisterComponent();return C;}

bool UTruthGroundRoleCoverage::Initialize(const TSharedPtr<FJsonObject>& Scene){
    const auto Ground=Scene->GetObjectField(TEXT("ground_materials"));const TSharedPtr<FJsonObject> *Spec=nullptr,*OldPayloadRef=nullptr,*OriginalRef=nullptr,*PhysicalRef=nullptr,*FootRef=nullptr;double Version=0;FString Model;
    FString ProofModel;double ProofVersion=0;
    if(!Ground->TryGetObjectField(TEXT("appearance_coverage"),Spec)||!(*Spec)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!(*Spec)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("retained_pre_footway_ground_roles_v1")||!RoleJson(*Spec,2*1024*1024,Receipt)||!Receipt->TryGetNumberField(TEXT("schema_version"),ProofVersion)||ProofVersion!=1||!Receipt->TryGetStringField(TEXT("model"),ProofModel)||ProofModel!=Model||
       !Receipt->TryGetObjectField(TEXT("original_scene"),OriginalRef)||!Receipt->TryGetObjectField(TEXT("physical_parent"),PhysicalRef)||!Receipt->TryGetObjectField(TEXT("previous_payload"),OldPayloadRef)||!Scene->TryGetObjectField(TEXT("pedestrian_surfaces"),FootRef))return false;
    TSharedPtr<FJsonObject> Original,Physical,OldPayload,CurrentPayload;
    if(!RoleJson(*OriginalRef,128ll*1024*1024,Original)||!RoleJson(*PhysicalRef,128ll*1024*1024,Physical)||!RoleJson(*OldPayloadRef,48ll*1024*1024,OldPayload)||!RoleJson(*FootRef,48ll*1024*1024,CurrentPayload)||
       !RoleEqual(OldPayload->GetObjectField(TEXT("parent_scene")),*PhysicalRef)||!RoleEqual(OldPayload->GetObjectField(TEXT("geometry_source_scene")),*OriginalRef)||!RoleEqual(RoleClean(Scene),RoleClean(Physical))||
       !RoleField(OldPayload,CurrentPayload,TEXT("meshes"))||!RoleField(OldPayload,CurrentPayload,TEXT("materials"))||!RoleField(OldPayload,CurrentPayload,TEXT("support"))||!RoleField(OldPayload,CurrentPayload,TEXT("vegetation_regeneration")))return false;
    FString Error;if(!ValidateTruthScene(Original,Error)||!ValidateTruthScene(Physical,Error))return false;
    const TSharedPtr<FJsonObject> *Composition=nullptr,*CompositionProof=nullptr,*PreviousPhysical=nullptr;
    if(!CurrentPayload->TryGetObjectField(TEXT("ground_roles_composition"),Composition)||!(*Composition)->TryGetObjectField(TEXT("proof"),CompositionProof)||!(*Composition)->TryGetObjectField(TEXT("previous_physical_payload"),PreviousPhysical)||!RoleEqual(*PreviousPhysical,*OldPayloadRef))return false;
    for(const TCHAR* K:{TEXT("file"),TEXT("sha256"),TEXT("bytes")})if(!RoleField(*CompositionProof,*Spec,K))return false;
    for(const TCHAR* K:{TEXT("origin"),TEXT("terrain"),TEXT("terrain_bathymetry"),TEXT("inland_bathymetry"),TEXT("terrain_grading"),TEXT("buildings"),TEXT("roads"),TEXT("road_surfaces"),TEXT("vegetation"),TEXT("coast"),TEXT("inland_water"),TEXT("water_surfaces")})if(!RoleField(Original,Physical,K))return false;
    const auto OC=RoleContextGeometry(Original),PC=RoleContextGeometry(Physical);if(bool(OC)!=bool(PC)||(OC&&!RoleEqual(OC,PC)))return false;
    if(!RoleEqual(Receipt->GetObjectField(TEXT("physical_exclusions")),Physical->GetObjectField(TEXT("pedestrian_ground_exclusions"))))return false;
    Inputs={*Spec,*OriginalRef,*PhysicalRef,*OldPayloadRef};
    for(const FString OwnerName:{FString(TEXT("core")),FString(TEXT("context"))}){
        const bool IsContext=OwnerName==TEXT("context");TSharedPtr<FJsonObject> OG,PG;const auto OF=RoleContext(Original),PF=RoleContext(Physical);
        if(IsContext){const TSharedPtr<FJsonObject> *A=nullptr,*B=nullptr;const bool HaveO=OF&&OF->TryGetObjectField(TEXT("ground_materials"),A),HaveP=PF&&PF->TryGetObjectField(TEXT("ground_materials"),B);if(HaveO!=HaveP)return false;if(!HaveO){if(Receipt->HasTypedField<EJson::Object>(OwnerName))return false;continue;}OG=*A;PG=*B;}
        else{OG=Original->GetObjectField(TEXT("ground_materials"));PG=Physical->GetObjectField(TEXT("ground_materials"));}
        const TSharedPtr<FJsonObject> *Set=nullptr,*Aliases=nullptr;if(!Receipt->TryGetObjectField(OwnerName,Set)||!(*Set)->TryGetObjectField(TEXT("masks"),Aliases)||!RoleEqual((*Set)->GetObjectField(TEXT("extent_m")),OG->GetObjectField(TEXT("extent_m")))||!RoleEqual(OG->GetObjectField(TEXT("extent_m")),PG->GetObjectField(TEXT("extent_m"))))return false;
        TMap<FString,UTexture2D*> Loaded;
        for(const FString LayerRole:{FString(TEXT("base")),FString(TEXT("natural")),FString(TEXT("forest"))}){
            TSharedPtr<FJsonObject> Expected,PhysicalMask;
            if(IsContext){const auto A=OG->GetObjectField(TEXT("masks")),B=PG->GetObjectField(TEXT("masks"));if(!A->HasField(LayerRole)){if(B->HasField(LayerRole)||(*Aliases)->HasField(LayerRole))return false;continue;}Expected=A->GetObjectField(LayerRole);PhysicalMask=B->GetObjectField(LayerRole);}
            else{const TCHAR* Child=LayerRole==TEXT("natural")?TEXT("natural_surfaces"):TEXT("forest_floor");if(LayerRole!=TEXT("base")&&!OG->HasField(Child)){if(PG->HasField(Child)||(*Aliases)->HasField(LayerRole))return false;continue;}
                Expected=MakeShared<FJsonObject>();PhysicalMask=MakeShared<FJsonObject>();for(const auto& Pair:TArray<TPair<TSharedPtr<FJsonObject>,TSharedPtr<FJsonObject>>>{{OG,Expected},{PG,PhysicalMask}}){const auto G=Pair.Key,R=Pair.Value;const auto Source=LayerRole==TEXT("base")?G:G->GetObjectField(Child);R->SetStringField(TEXT("file"),Source->GetStringField(LayerRole==TEXT("base")||LayerRole==TEXT("natural")?TEXT("mask_file"):TEXT("file")));R->SetStringField(TEXT("sha256"),Source->GetStringField(LayerRole==TEXT("base")?TEXT("mask_sha256"):TEXT("sha256")));R->SetNumberField(TEXT("width"),Source->GetNumberField(LayerRole==TEXT("base")?TEXT("mask_width"):TEXT("width")));R->SetNumberField(TEXT("height"),Source->GetNumberField(LayerRole==TEXT("base")?TEXT("mask_height"):TEXT("height")));}}
            const TSharedPtr<FJsonObject>* Alias=nullptr;if(!(*Aliases)->TryGetObjectField(LayerRole,Alias))return false;for(const TCHAR* K:{TEXT("file"),TEXT("sha256"),TEXT("width"),TEXT("height")})if(!RoleField(*Alias,Expected,K))return false;
            double W=0,H=0;if(!(*Alias)->TryGetNumberField(TEXT("width"),W)||!(*Alias)->TryGetNumberField(TEXT("height"),H)||!FMath::IsFinite(W)||!FMath::IsFinite(H)||W<1||H<1||W>2048||H>2048||W!=FMath::FloorToDouble(W)||H!=FMath::FloorToDouble(H)||W!=PhysicalMask->GetNumberField(TEXT("width"))||H!=PhysicalMask->GetNumberField(TEXT("height")))return false;
            TArray<uint8> Bytes;FImage Image;if(!RoleBytes(*Alias,32*1024*1024,Bytes)||!FImageUtils::DecompressImage(Bytes.GetData(),Bytes.Num(),Image)||Image.SizeX!=W||Image.SizeY!=H)return false;auto* T=FImageUtils::ImportBufferAsTexture2D(Bytes);if(!T)return false;T->SRGB=false;T->Filter=TF_Bilinear;T->AddressX=TA_Clamp;T->AddressY=TA_Clamp;T->UpdateResource();Textures.Add(T);Loaded.Add(LayerRole,T);
            auto R=MakeShared<FJsonObject>(**Alias);R->SetStringField(TEXT("saved_file"),TEXT("pedestrian_ground_roles/")+OwnerName+TEXT("_")+LayerRole+TEXT(".png"));MaskFiles.Add(R);
        }
        if((*Aliases)->Values.Num()!=Loaded.Num())return false;Sets.Add(OwnerName,MoveTemp(Loaded));
    }
    return Sets.Contains(TEXT("core"));
}

bool UTruthGroundRoleCoverage::Bind(UMaterialInstanceDynamic* Material,bool Context,const FString& Consumer){const FString OwnerName=Context?TEXT("context"):TEXT("core");const auto* Set=Sets.Find(OwnerName);if(!Material||!Set||Consumers.Contains(Consumer))return false;for(const auto& P:*Set){UTexture* Before=nullptr;if(!Material->GetTextureParameterValue(FMaterialParameterInfo(RoleParameter(P.Key)),Before))return false;Material->SetTextureParameterValue(RoleParameter(P.Key),P.Value);UTexture* After=nullptr;if(!Material->GetTextureParameterValue(FMaterialParameterInfo(RoleParameter(P.Key)),After)||After!=P.Value)return false;}Materials.Add(Material);Consumers.Add(Consumer);Owners.Add(OwnerName);return true;}

bool UTruthGroundRoleCoverage::Readbacks(TArray<TSharedPtr<FJsonValue>>& Rows) const {if(Materials.IsEmpty())return false;for(int32 I=0;I<Materials.Num();++I){auto* M=Materials[I].Get();const auto* Set=Sets.Find(Owners[I]);if(!M||!Set)return false;auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("consumer"),Consumers[I]);R->SetStringField(TEXT("material_instance"),M->GetPathName());R->SetStringField(TEXT("owner"),Owners[I]);TArray<TSharedPtr<FJsonValue>> TexturesRead;for(const auto& P:*Set){UTexture* T=nullptr;if(!M->GetTextureParameterValue(FMaterialParameterInfo(RoleParameter(P.Key)),T)||T!=P.Value||P.Value->SRGB||P.Value->Filter!=TF_Bilinear||P.Value->AddressX!=TA_Clamp||P.Value->AddressY!=TA_Clamp)return false;auto X=MakeShared<FJsonObject>();X->SetStringField(TEXT("role"),P.Key);X->SetStringField(TEXT("parameter"),RoleParameter(P.Key).ToString());X->SetStringField(TEXT("actual_texture"),P.Value->GetPathName());X->SetNumberField(TEXT("width"),P.Value->GetSizeX());X->SetNumberField(TEXT("height"),P.Value->GetSizeY());X->SetBoolField(TEXT("identity_linear_clamped_bilinear"),true);TexturesRead.Add(MakeShared<FJsonValueObject>(X));}R->SetArrayField(TEXT("textures"),TexturesRead);R->SetBoolField(TEXT("passed"),true);Rows.Add(MakeShared<FJsonValueObject>(R));}return true;}

bool UTruthGroundRoleCoverage::Save(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest) const {TArray<TSharedPtr<FJsonValue>> Rows;if(!Readbacks(Rows))return false;const FString Folder=Directory/TEXT("pedestrian_ground_roles");if(!IFileManager::Get().MakeDirectory(*Folder,true))return false;TArray<TSharedPtr<FJsonValue>> Files;int64 Aggregate=0;int32 Index=0;
    for(const auto& R:Inputs){TArray<uint8> Bytes;if(!RoleBytes(R,128ll*1024*1024,Bytes))return false;Aggregate+=Bytes.Num();if(Aggregate>320ll*1024*1024)return false;const FString Name=FString::Printf(TEXT("pedestrian_ground_roles/input_%d.json"),Index++);if(!FFileHelper::SaveArrayToFile(Bytes,*(Directory/Name)))return false;auto Saved=MakeShared<FJsonObject>(*R);Saved->SetStringField(TEXT("saved_file"),Name);Files.Add(MakeShared<FJsonValueObject>(Saved));}
    for(const auto& R:MaskFiles){TArray<uint8> Bytes;if(!RoleBytes(R,32ll*1024*1024,Bytes)||!FFileHelper::SaveArrayToFile(Bytes,*(Directory/R->GetStringField(TEXT("saved_file")))))return false;Files.Add(MakeShared<FJsonValueObject>(R));}
    auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("version"),TEXT("truthtracks_pedestrian_ground_roles_runtime_v1"));Proof->SetArrayField(TEXT("bindings"),Rows);Proof->SetArrayField(TEXT("files"),Files);Proof->SetBoolField(TEXT("exact_original_parent_and_ribbon_compared"),true);Proof->SetBoolField(TEXT("physical_masks_and_vegetation_untouched"),true);auto Sources=MakeShared<FJsonObject>();for(const FString File:{FString(TEXT("Source/TruthTracks/TruthGroundRoleCoverage.h")),FString(TEXT("Source/TruthTracks/TruthGroundRoleCoverage.cpp")),FString(TEXT("Source/TruthTracks/TruthTerrain.cpp")),FString(TEXT("Source/TruthTracks/TruthSurroundings.cpp")),FString(TEXT("Source/TruthTracks/TruthPedestrianSurfaces.cpp"))}){TArray<uint8> B;if(!FFileHelper::LoadFileToArray(B,*(FPaths::ProjectDir()/File))||B.IsEmpty()||B.Num()>2*1024*1024)return false;Sources->SetStringField(File,RoleHash(B));}Proof->SetObjectField(TEXT("native_source_sha256"),Sources);Proof->SetStringField(TEXT("scope"),TEXT("Exact retained source masks/parents and actual static material texture identity/size/filter readbacks. Physical clearance fields and ribbon unchanged. No GPU pixel-ID, surveyed classification or reflectance calibration claim."));Manifest->SetObjectField(TEXT("pedestrian_ground_roles_runtime"),Proof);return true;}
