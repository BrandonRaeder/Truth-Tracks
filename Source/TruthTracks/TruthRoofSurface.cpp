// Original MIT. Only new roof materials are loaded; no source assets modified.
#include "TruthRoofSurface.h"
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
    if(!Sha(Expected)||(!Prefix.IsEmpty()&&!Relative.StartsWith(Prefix))||Relative.Contains(TEXT(".."))||Relative.Contains(TEXT("\\"))||Relative.Contains(TEXT(":")))return false;
    FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());FPaths::MakeStandardFilename(Root);if(!Root.EndsWith(TEXT("/")))Root+=TEXT("/");
    FString Path=FPaths::ConvertRelativePathToFull(Root/Relative);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);const int64 Size=IFileManager::Get().FileSize(*Path);
    return Path.StartsWith(Root)&&Size>0&&Size<=Maximum&&FFileHelper::LoadFileToArray(Bytes,*Path)&&Hash(Bytes)==Expected;
}
TArray<TSharedPtr<FJsonValue>> RoofColorValues(const FLinearColor& C){TArray<TSharedPtr<FJsonValue>> V;for(float X:{C.R,C.G,C.B})V.Add(MakeShared<FJsonValueNumber>(X));return V;}
}
const TArray<FString>& FTruthRoofSurface::Roles(){static const TArray<FString> R={TEXT("membrane"),TEXT("shingle"),TEXT("slate"),TEXT("metal"),TEXT("grass"),TEXT("glass")};return R;}
bool FTruthRoofSurface::Read(const TSharedPtr<FJsonObject>& B,FString& Role,FLinearColor& Albedo) {
    const TSharedPtr<FJsonObject>* A=nullptr;const TArray<TSharedPtr<FJsonValue>>* Color=nullptr;double Version=0;FString Model;
    if(!B||!B->TryGetObjectField(TEXT("roof_appearance"),A)||!(*A)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||
       !(*A)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("shared_roof_surface_v1")||!(*A)->TryGetStringField(TEXT("role"),Role)||!Roles().Contains(Role)||!(*A)->TryGetArrayField(TEXT("albedo_linear"),Color)||Color->Num()!=3)return false;
    double V[3];for(int32 I=0;I<3;++I)if(!(*Color)[I]->TryGetNumber(V[I])||!FMath::IsFinite(V[I])||V[I]<0||V[I]>1)return false;
    Albedo=FLinearColor(V[0],V[1],V[2],1);return true;
}
bool FTruthRoofSurface::Initialize(const TSharedPtr<FJsonObject>& Scene,FString& Error) {
    bEnabled=false;Templates.Empty();Bindings.Empty();CatalogBytes.Empty();ActualMaterials.Empty();CoreIds.Empty();ExpectedCore=ExpectedContext=ExpectedCoreRoofs=0;
    if(!Scene||!Scene->HasField(TEXT("building_roof_surface")))return true;
    FString Stage=TEXT("declaration"),Detail;
    auto Fail=[&](){Error=FString::Printf(TEXT("Prepared building roof appearance or its audited material assets are invalid (stage=%s detail=%s)."),*Stage,*Detail);return false;};
    const TSharedPtr<FJsonObject>* D=nullptr,*Spec=nullptr;double Version=0;FString Model,Relative;
    if(!Scene->TryGetObjectField(TEXT("building_roof_surface"),D)||!(*D)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||
       !(*D)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("shared_roof_surface_v1")||!(*D)->TryGetStringField(TEXT("recipe_sha256"),RecipeSha)||!Sha(RecipeSha)||
       !(*D)->TryGetObjectField(TEXT("material_catalog"),Spec)||!(*Spec)->TryGetStringField(TEXT("file"),Relative)||Relative!=TEXT("data/assets/buildings/roof_surface_materials_v1.json")||
       !(*Spec)->TryGetStringField(TEXT("sha256"),CatalogSha)||!File(Relative,CatalogSha,TEXT("data/assets/buildings/"),2*1024*1024,CatalogBytes))return Fail();
    Stage=TEXT("catalog_json");
    FString Text;FFileHelper::BufferToString(Text,CatalogBytes.GetData(),CatalogBytes.Num());TSharedPtr<FJsonObject> Catalog;bool Passed=false;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Catalog)||!Catalog||!Catalog->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||
       !Catalog->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Catalog->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("shared_roof_surface_v1"))return Fail();
    Stage=TEXT("catalog_arrays");
    const TArray<TSharedPtr<FJsonValue>> *Rows=nullptr,*Textures=nullptr;
    if(!Catalog->TryGetArrayField(TEXT("materials"),Rows)||Rows->Num()!=6||!Catalog->TryGetArrayField(TEXT("textures"),Textures)||Textures->Num()!=12)return Fail();
    int64 Total=0;
    for(const auto& Value:*Rows) {
        Stage=TEXT("material_identity_and_package");Detail.Reset();
        const auto R=Value->AsObject();FString Role,Path,Package,Expected;TArray<uint8> Bytes;
        if(R)R->TryGetStringField(TEXT("role"),Detail);
        if(!R||!R->TryGetStringField(TEXT("role"),Role)||!Roles().Contains(Role)||Templates.Contains(Role)||!R->TryGetStringField(TEXT("path"),Path)||
           Path!=TEXT("/Game/Buildings/RoofSurfaceV1/M_Roof_")+Role+TEXT(".M_Roof_")+Role||!R->TryGetStringField(TEXT("file"),Package)||
           Package!=TEXT("Content/Buildings/RoofSurfaceV1/M_Roof_")+Role+TEXT(".uasset")||!R->TryGetStringField(TEXT("sha256"),Expected)||
           !File(Package,Expected,TEXT("Content/Buildings/RoofSurfaceV1/"),4*1024*1024,Bytes))return Fail();
        Stage=TEXT("material_runtime_readback");Detail=Role;
        Total+=Bytes.Num();auto* Surface=LoadObject<UMaterialInterface>(nullptr,*Path);float Context=0;FLinearColor Albedo;
        if(!Surface||!Surface->GetMaterial()||Surface->GetMaterial()->MaterialDomain!=MD_Surface||Surface->GetBlendMode()!=BLEND_Opaque||Surface->IsTwoSided()||
           !Surface->GetMaterial()->GetShadingModels().HasShadingModel(MSM_DefaultLit)||!Surface->GetVectorParameterValue(FMaterialParameterInfo(TEXT("RoofAlbedo")),Albedo)||!Albedo.Equals(FLinearColor(.15f,.16f,.15f,1),1e-6f)||
           !Surface->GetScalarParameterValue(FMaterialParameterInfo(TEXT("RoofVertexColor")),Context)||Context!=0)return Fail();
        Templates.Add(Role,TStrongObjectPtr<UMaterialInterface>(Surface));
    }
    TSet<FString> Unique;
    for(const auto& Value:*Textures) {
        Stage=TEXT("texture_identity");Detail.Reset();
        const auto R=Value->AsObject();FString Path,Package,Expected;TArray<uint8> Bytes;
        if(R)R->TryGetStringField(TEXT("file"),Detail);
        if(!R||!R->TryGetStringField(TEXT("path"),Path)||!R->TryGetStringField(TEXT("file"),Package)||!R->TryGetStringField(TEXT("sha256"),Expected)||Unique.Contains(Package))return Fail();
        Stage=TEXT("texture_package_hash_and_size");
        FString Left,Name;if(!Path.Split(TEXT("."),&Left,&Name)||!Left.StartsWith(TEXT("/Game/"))||!Left.EndsWith(TEXT("/")+Name)||Package!=TEXT("Content/")+Left.RightChop(6)+TEXT(".uasset")||
           !(Package.StartsWith(TEXT("Content/Buildings/Materials/T_"))||Package.StartsWith(TEXT("Content/Materials/Surfaces/T_")))||
           !File(Package,Expected,TEXT("Content/"),128ll*1024*1024,Bytes))return Fail();
        Total+=Bytes.Num();if(Total>1024ll*1024*1024)return Fail();Unique.Add(Package);
    }
    Stage=TEXT("core_and_context_counts");Detail.Reset();
    const TArray<TSharedPtr<FJsonValue>>* Buildings=nullptr;if(!Scene->TryGetArrayField(TEXT("buildings"),Buildings))return Fail();
    double CoreCount=0,ContextCount=0;
    if(!(*D)->TryGetNumberField(TEXT("core_buildings"),CoreCount)||CoreCount!=Buildings->Num()||!(*D)->TryGetNumberField(TEXT("context_buildings"),ContextCount)||
       !FMath::IsFinite(ContextCount)||ContextCount<0||ContextCount>120000||ContextCount!=FMath::FloorToDouble(ContextCount))return Fail();
    ExpectedCore=Buildings->Num();ExpectedContext=int32(ContextCount);
    Stage=TEXT("catalog_source_receipts");
    const TSharedPtr<FJsonObject>* Sources=nullptr;
    if(!Catalog->TryGetObjectField(TEXT("source_sha256"),Sources)||(*Sources)->Values.Num()!=4)return Fail();
    for(const auto& Pair:(*Sources)->Values) {
        const FString Name(*Pair.Key);Detail=Name;FString Expected;TArray<uint8> Source;
        if(!Pair.Value->TryGetString(Expected)||!(Name.StartsWith(TEXT("tools/"))||Name.StartsWith(TEXT("data/assets/buildings/")))||!File(Name,Expected,TEXT(""),8*1024*1024,Source))return Fail();
    }
    Stage=TEXT("auditor_source_receipt");Detail=TEXT("tools/audit_roof_surface_materials.py");
    const TSharedPtr<FJsonObject>* Audit=nullptr;FString AuditHash;TArray<uint8> AuditSource;
    if(!Catalog->TryGetObjectField(TEXT("audit_source_sha256"),Audit)||(*Audit)->Values.Num()!=1||!(*Audit)->TryGetStringField(TEXT("tools/audit_roof_surface_materials.py"),AuditHash)||!File(TEXT("tools/audit_roof_surface_materials.py"),AuditHash,TEXT("tools/"),8*1024*1024,AuditSource))return Fail();
    Stage=TEXT("core_roof_appearance");Detail.Reset();
    for(const auto& Value:*Buildings){FString Role;FLinearColor C;const auto Row=Value->AsObject();if(Row)Row->TryGetStringField(TEXT("id"),Detail);if(!Read(Row,Role,C))return Fail();}
    bEnabled=true;return true;
}
UMaterialInterface* FTruthRoofSurface::Material(const FString& Role) const {const auto* P=Templates.Find(Role);return P?P->Get():nullptr;}
bool FTruthRoofSurface::MatchesContext(const TSharedPtr<FJsonObject>& Data) const {
    if(!bEnabled)return !Data->HasField(TEXT("building_roof_surface"));
    const TSharedPtr<FJsonObject>* D=nullptr;FString Recipe;const TArray<TSharedPtr<FJsonValue>>* Buildings=nullptr;
    return Data->TryGetObjectField(TEXT("building_roof_surface"),D)&&(*D)->TryGetStringField(TEXT("recipe_sha256"),Recipe)&&Recipe==RecipeSha&&Data->TryGetArrayField(TEXT("buildings"),Buildings)&&Buildings->Num()==ExpectedContext;
}
bool FTruthRoofSurface::CoreReadback(const FString& Id,const FString& Role,UMaterialInstanceDynamic* MID,const FLinearColor& C) {
    FLinearColor Actual;float Context=1;
    if(Id.IsEmpty()||CoreIds.Contains(Id)||!Material(Role)||!MID||MID->GetMaterial()!=Material(Role)->GetMaterial()||!MID->GetVectorParameterValue(FMaterialParameterInfo(TEXT("RoofAlbedo")),Actual)||
       !Actual.Equals(C,1e-6f)||!MID->GetScalarParameterValue(FMaterialParameterInfo(TEXT("RoofVertexColor")),Context)||Context!=0)return false;
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("role"),Role);R->SetStringField(TEXT("building"),Id);R->SetStringField(TEXT("consumer"),TEXT("core"));
    R->SetStringField(TEXT("material"),Material(Role)->GetPathName());R->SetNumberField(TEXT("actual_roof_vertex_color"),Context);R->SetArrayField(TEXT("actual_roof_albedo_linear"),RoofColorValues(Actual));R->SetStringField(TEXT("coordinates"),TEXT("UV0 metres in slope-aligned roof tangent plane."));Bindings.Add(MakeShared<FJsonValueObject>(R));ActualMaterials.Add(MID);CoreIds.Add(Id);return true;
}
bool FTruthRoofSurface::ContextReadback(const FString& Role,UMaterialInstanceDynamic* MID,UProceduralMeshComponent* Component) {
    float Context=0;if(!Material(Role)||!MID||MID->GetMaterial()!=Material(Role)->GetMaterial()||!MID->GetScalarParameterValue(FMaterialParameterInfo(TEXT("RoofVertexColor")),Context)||Context!=1||
       !Component)return false;
    const auto* Section=Component->GetProcMeshSection(0);if(!Section)return false;
    for(const auto& V:Section->ProcVertexBuffer)if(!FMath::IsFinite(V.UV0.X)||!FMath::IsFinite(V.UV0.Y)||!FMath::IsFinite(V.UV1.X)||!FMath::IsFinite(V.UV1.Y))return false;
    auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("role"),Role);R->SetStringField(TEXT("consumer"),TEXT("context"));R->SetStringField(TEXT("material"),Material(Role)->GetPathName());
    R->SetNumberField(TEXT("vertices"),Section->ProcVertexBuffer.Num());R->SetNumberField(TEXT("triangles"),Section->ProcIndexBuffer.Num()/3);R->SetNumberField(TEXT("actual_roof_vertex_color"),Context);
    R->SetStringField(TEXT("coordinates"),TEXT("UV0 metres in slope-aligned roof tangent plane. Vertex RGB stores intended linear albedo quantized to8bits; no window grid or emission."));Bindings.Add(MakeShared<FJsonValueObject>(R));ActualMaterials.Add(MID);return true;
}
bool FTruthRoofSurface::Save(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest) const {
    if(!bEnabled)return true;
    if(CoreIds.Num()!=ExpectedCoreRoofs||ActualMaterials.Num()!=Bindings.Num()||(ExpectedContext>0&&Bindings.Num()==CoreIds.Num()))return false;
    for(int32 I=0;I<Bindings.Num();++I) {
        const auto Row=Bindings[I]->AsObject();const auto* MID=ActualMaterials[I].Get();const FString Role=Row->GetStringField(TEXT("role"));float Mode=0;
        if(!MID||!Material(Role)||MID->GetMaterial()!=Material(Role)->GetMaterial()||!MID->GetScalarParameterValue(FMaterialParameterInfo(TEXT("RoofVertexColor")),Mode)||Mode!=Row->GetNumberField(TEXT("actual_roof_vertex_color")))return false;
        if(Mode==0){FLinearColor C;if(!MID->GetVectorParameterValue(FMaterialParameterInfo(TEXT("RoofAlbedo")),C))return false;const auto& RGB=Row->GetArrayField(TEXT("actual_roof_albedo_linear"));if(!C.Equals(FLinearColor(RGB[0]->AsNumber(),RGB[1]->AsNumber(),RGB[2]->AsNumber(),1),1e-6f))return false;}
    }
    if(!FFileHelper::SaveArrayToFile(CatalogBytes,*(Directory/TEXT("roof_surface_materials.json"))))return false;
    auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("schema_version"),1);Proof->SetStringField(TEXT("model"),TEXT("shared_roof_surface_v1"));
    Proof->SetStringField(TEXT("recipe_sha256"),RecipeSha);Proof->SetStringField(TEXT("material_catalog_file"),TEXT("roof_surface_materials.json"));Proof->SetStringField(TEXT("material_catalog_sha256"),CatalogSha);
    Proof->SetArrayField(TEXT("bindings"),Bindings);Proof->SetStringField(TEXT("scope"),TEXT("Static CPU roof role/parent/parameter and finite metric UV readbacks; no per-pixel, calibrated reflectance, transparent-glass or regional-architecture acceptance."));
    Proof->SetNumberField(TEXT("core_buildings"),ExpectedCore);Proof->SetNumberField(TEXT("core_roofs_built"),ExpectedCoreRoofs);Proof->SetNumberField(TEXT("context_buildings"),ExpectedContext);Proof->SetBoolField(TEXT("material_parameters_rechecked_at_record_start"),true);Proof->SetBoolField(TEXT("no_emission"),true);
    Manifest->SetObjectField(TEXT("building_roof_runtime"),Proof);return true;
}
