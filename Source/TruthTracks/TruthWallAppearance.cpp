// Original MIT. Only new wall materials are loaded; no source assets modified.
#include "TruthWallAppearance.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "ProceduralMeshComponent.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString Hash(const TArray<uint8>& Bytes){uint8 H[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
bool Sha(const FString& S){if(S.Len()!=64)return false;for(TCHAR C:S)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;return true;}
bool File(const FString& Relative,const FString& Expected,const FString& Prefix,int64 Maximum,TArray<uint8>& Bytes) {
    if(!Sha(Expected)||!Relative.StartsWith(Prefix)||Relative.Contains(TEXT(".."))||Relative.Contains(TEXT("\\"))||Relative.Contains(TEXT(":")))return false;
    FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());FPaths::MakeStandardFilename(Root);if(!Root.EndsWith(TEXT("/")))Root+=TEXT("/");
    FString Path=FPaths::ConvertRelativePathToFull(Root/Relative);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);const int64 Size=IFileManager::Get().FileSize(*Path);
    return Path.StartsWith(Root)&&Size>0&&Size<=Maximum&&FFileHelper::LoadFileToArray(Bytes,*Path)&&Hash(Bytes)==Expected;
}
TArray<TSharedPtr<FJsonValue>> WallColorValues(const FLinearColor& C){TArray<TSharedPtr<FJsonValue>> V;for(float X:{C.R,C.G,C.B})V.Add(MakeShared<FJsonValueNumber>(X));return V;}
}
const TArray<FString>& FTruthWallAppearance::Roles(){static const TArray<FString> R={TEXT("brick"),TEXT("plaster"),TEXT("timber"),TEXT("metal"),TEXT("concrete"),TEXT("glass")};return R;}
bool FTruthWallAppearance::Read(const TSharedPtr<FJsonObject>& B,FString& Role,FLinearColor& Albedo) {
    const TSharedPtr<FJsonObject>* A=nullptr;const TArray<TSharedPtr<FJsonValue>>* Color=nullptr;double Version=0;
    if(!B||!B->TryGetObjectField(TEXT("wall_appearance"),A)||!(*A)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||
       !(*A)->TryGetStringField(TEXT("role"),Role)||!Roles().Contains(Role)||!(*A)->TryGetArrayField(TEXT("albedo_linear"),Color)||Color->Num()!=3)return false;
    double V[3];for(int32 I=0;I<3;++I)if(!(*Color)[I]->TryGetNumber(V[I])||!FMath::IsFinite(V[I])||V[I]<0||V[I]>1)return false;
    Albedo=FLinearColor(V[0],V[1],V[2],1);return true;
}
bool FTruthWallAppearance::Initialize(const TSharedPtr<FJsonObject>& Scene,FString& Error) {
    bEnabled=false;Templates.Empty();Bindings.Empty();CatalogBytes.Empty();
    if(!Scene||!Scene->HasField(TEXT("building_wall_appearance")))return true;
    auto Fail=[&](){Error=TEXT("Prepared building wall appearance or its audited material assets are invalid.");return false;};
    const TSharedPtr<FJsonObject>* D=nullptr,*Spec=nullptr;double Version=0;FString Model,Relative;
    if(!Scene->TryGetObjectField(TEXT("building_wall_appearance"),D)||!(*D)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||
       !(*D)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("wall_appearance_v1")||!(*D)->TryGetStringField(TEXT("recipe_sha256"),RecipeSha)||!Sha(RecipeSha)||
       !(*D)->TryGetObjectField(TEXT("material_catalog"),Spec)||!(*Spec)->TryGetStringField(TEXT("file"),Relative)||Relative!=TEXT("data/assets/buildings/wall_appearance_materials_v1.json")||
       !(*Spec)->TryGetStringField(TEXT("sha256"),CatalogSha)||!File(Relative,CatalogSha,TEXT("data/assets/buildings/"),2*1024*1024,CatalogBytes))return Fail();
    FString Text;FFileHelper::BufferToString(Text,CatalogBytes.GetData(),CatalogBytes.Num());TSharedPtr<FJsonObject> Catalog;bool Passed=false;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Catalog)||!Catalog||!Catalog->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||
       !Catalog->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Catalog->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("wall_appearance_v1"))return Fail();
    const TArray<TSharedPtr<FJsonValue>> *Rows=nullptr,*Textures=nullptr;
    if(!Catalog->TryGetArrayField(TEXT("materials"),Rows)||Rows->Num()!=6||!Catalog->TryGetArrayField(TEXT("textures"),Textures)||Textures->Num()!=15)return Fail();
    int64 Total=0;
    for(const auto& Value:*Rows) {
        const auto R=Value->AsObject();FString Role,Path,Package,Expected;TArray<uint8> Bytes;
        if(!R||!R->TryGetStringField(TEXT("role"),Role)||!Roles().Contains(Role)||Templates.Contains(Role)||!R->TryGetStringField(TEXT("path"),Path)||
           Path!=TEXT("/Game/Buildings/WallAppearanceV1/M_Wall_")+Role+TEXT(".M_Wall_")+Role||!R->TryGetStringField(TEXT("file"),Package)||
           Package!=TEXT("Content/Buildings/WallAppearanceV1/M_Wall_")+Role+TEXT(".uasset")||!R->TryGetStringField(TEXT("sha256"),Expected)||
           !File(Package,Expected,TEXT("Content/Buildings/WallAppearanceV1/"),4*1024*1024,Bytes))return Fail();
        Total+=Bytes.Num();auto* Surface=LoadObject<UMaterialInterface>(nullptr,*Path);float Context=0,Night=0;FLinearColor Albedo;
        if(!Surface||!Surface->GetMaterial()||Surface->GetMaterial()->MaterialDomain!=MD_Surface||Surface->GetBlendMode()!=BLEND_Opaque||Surface->IsTwoSided()||
           !Surface->GetMaterial()->GetShadingModels().HasShadingModel(MSM_DefaultLit)||!Surface->GetVectorParameterValue(FMaterialParameterInfo(TEXT("WallAlbedo")),Albedo)||
           !Surface->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ContextFacade")),Context)||Context!=0||!Surface->GetScalarParameterValue(FMaterialParameterInfo(TEXT("NightFactor")),Night)||Night!=0)return Fail();
        Templates.Add(Role,TStrongObjectPtr<UMaterialInterface>(Surface));
    }
    TSet<FString> Unique;
    for(const auto& Value:*Textures) {
        const auto R=Value->AsObject();FString Path,Package,Expected;TArray<uint8> Bytes;
        if(!R||!R->TryGetStringField(TEXT("path"),Path)||!R->TryGetStringField(TEXT("file"),Package)||!R->TryGetStringField(TEXT("sha256"),Expected)||Unique.Contains(Package))return Fail();
        FString Left,Name;if(!Path.Split(TEXT("."),&Left,&Name)||!Left.StartsWith(TEXT("/Game/"))||!Left.EndsWith(TEXT("/")+Name)||Package!=TEXT("Content/")+Left.RightChop(6)+TEXT(".uasset")||
           !(Package.StartsWith(TEXT("Content/Buildings/Materials/T_"))||Package.StartsWith(TEXT("Content/Materials/Surfaces/T_concrete_")))||
           !File(Package,Expected,TEXT("Content/"),64ll*1024*1024,Bytes))return Fail();
        Total+=Bytes.Num();if(Total>1024ll*1024*1024)return Fail();Unique.Add(Package);
    }
    const TArray<TSharedPtr<FJsonValue>>* Buildings=nullptr;if(!Scene->TryGetArrayField(TEXT("buildings"),Buildings))return Fail();
    for(const auto& Value:*Buildings){FString Role;FLinearColor C;if(!Read(Value->AsObject(),Role,C))return Fail();}
    bEnabled=true;return true;
}
UMaterialInterface* FTruthWallAppearance::Material(const FString& Role) const {const auto* P=Templates.Find(Role);return P?P->Get():nullptr;}
bool FTruthWallAppearance::MatchesContext(const TSharedPtr<FJsonObject>& Data) const {
    if(!bEnabled)return !Data->HasField(TEXT("building_wall_appearance"));
    const TSharedPtr<FJsonObject>* D=nullptr;FString Recipe;
    return Data->TryGetObjectField(TEXT("building_wall_appearance"),D)&&(*D)->TryGetStringField(TEXT("recipe_sha256"),Recipe)&&Recipe==RecipeSha;
}
bool FTruthWallAppearance::CoreReadback(const FString& Id,const FString& Role,UMaterialInstanceDynamic* MID,const FLinearColor& C) {
    FLinearColor Actual;float Context=1;
    if(!MID||MID->GetMaterial()!=Material(Role)->GetMaterial()||!MID->GetVectorParameterValue(FMaterialParameterInfo(TEXT("WallAlbedo")),Actual)||
       !Actual.Equals(C,1e-6f)||!MID->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ContextFacade")),Context)||Context!=0)return false;
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("role"),Role);R->SetStringField(TEXT("building"),Id);R->SetStringField(TEXT("consumer"),TEXT("core"));
    R->SetStringField(TEXT("material"),Material(Role)->GetPathName());R->SetArrayField(TEXT("actual_wall_albedo_linear"),WallColorValues(Actual));Bindings.Add(MakeShared<FJsonValueObject>(R));return true;
}
bool FTruthWallAppearance::ContextReadback(const FString& Role,UMaterialInstanceDynamic* MID,UProceduralMeshComponent* Component) {
    float Context=0,Night=0;if(!MID||MID->GetMaterial()!=Material(Role)->GetMaterial()||!MID->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ContextFacade")),Context)||Context!=1||
       !MID->GetScalarParameterValue(FMaterialParameterInfo(TEXT("NightFactor")),Night)||!Component)return false;
    const auto* Section=Component->GetProcMeshSection(0);if(!Section)return false;
    for(const auto& V:Section->ProcVertexBuffer)if(!FMath::IsFinite(V.UV0.X)||!FMath::IsFinite(V.UV0.Y)||!FMath::IsFinite(V.UV1.X)||!FMath::IsFinite(V.UV1.Y))return false;
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("role"),Role);R->SetStringField(TEXT("consumer"),TEXT("context"));R->SetStringField(TEXT("material"),Material(Role)->GetPathName());
    R->SetNumberField(TEXT("vertices"),Section->ProcVertexBuffer.Num());R->SetNumberField(TEXT("triangles"),Section->ProcIndexBuffer.Num()/3);R->SetNumberField(TEXT("actual_context_facade"),Context);
    R->SetStringField(TEXT("coordinates"),TEXT("UV0 metres along/down wall; UV1 unchanged bay/storey grid. Vertex RGB stores intended linear albedo quantized to8bits."));Bindings.Add(MakeShared<FJsonValueObject>(R));return true;
}
bool FTruthWallAppearance::Save(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest) const {
    if(!bEnabled)return true;
    if(!FFileHelper::SaveArrayToFile(CatalogBytes,*(Directory/TEXT("wall_appearance_materials.json"))))return false;
    auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("schema_version"),1);Proof->SetStringField(TEXT("model"),TEXT("wall_appearance_v1"));
    Proof->SetStringField(TEXT("recipe_sha256"),RecipeSha);Proof->SetStringField(TEXT("material_catalog_file"),TEXT("wall_appearance_materials.json"));Proof->SetStringField(TEXT("material_catalog_sha256"),CatalogSha);
    Proof->SetArrayField(TEXT("bindings"),Bindings);Proof->SetStringField(TEXT("scope"),TEXT("Static CPU role/parent/parameter and finite UV readbacks; no per-pixel or calibrated reflectance acceptance."));
    Manifest->SetObjectField(TEXT("building_wall_runtime"),Proof);return true;
}
