// Original MIT. Hash-bound optional paved appearance on previously unassigned ground.
#include "TruthUrbanPaving.h"
#include "TruthSimulation.h"
#include "TruthGroundAppearance.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/Texture2D.h"
#include "LandscapeProxy.h"
#include "LandscapeComponent.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END
namespace {
FString UrbanHash(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];return SHA256(B.GetData(),B.Num(),H)?BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower():FString();}
bool UrbanBytes(const FString& Relative,const FString& Hash,int64 Limit,TArray<uint8>& Bytes){
    if(Relative.IsEmpty()||!FPaths::IsRelative(Relative)||Hash.Len()!=64)return false;
    for(TCHAR C:Hash)if(!FChar::IsDigit(C)&&(C<'a'||C>'f'))return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),Path=FPaths::ConvertRelativePathToFull(Root/Relative);
    const int64 Size=IFileManager::Get().FileSize(*Path);return FPaths::IsUnderDirectory(Path,Root)&&Size>0&&Size<=Limit&&FFileHelper::LoadFileToArray(Bytes,*Path)&&UrbanHash(Bytes)==Hash;
}
bool UrbanNumber(const TSharedPtr<FJsonObject>& O,const TCHAR* K,double& V,double L,double H){return O&&O->TryGetNumberField(K,V)&&FMath::IsFinite(V)&&V>=L&&V<=H;}
bool UrbanExtent(const TSharedPtr<FJsonObject>& O,FLinearColor& Origin,FLinearColor& Size){
    double W=0,E=0,S=0,N=0;if(!UrbanNumber(O,TEXT("west_m"),W,-50000,50000)||!UrbanNumber(O,TEXT("east_m"),E,-50000,50000)||!UrbanNumber(O,TEXT("south_m"),S,-50000,50000)||!UrbanNumber(O,TEXT("north_m"),N,-50000,50000)||W>=E||S>=N)return false;
    Origin=FLinearColor(W*100,-N*100,0,0);Size=FLinearColor((E-W)*100,(N-S)*100,1,1);return true;
}
FString UrbanPath(const FString& Variant){return Variant==TEXT("core")?TEXT("/Game/Materials/M_GroundSurfaceUrbanV1.M_GroundSurfaceUrbanV1"):Variant==TEXT("wet")?TEXT("/Game/Materials/M_WetGroundUrbanV1.M_WetGroundUrbanV1"):Variant==TEXT("context")?TEXT("/Game/Materials/M_ContextSurfaceUrbanV1.M_ContextSurfaceUrbanV1"):FString();}
bool UrbanMaterialProof(UMaterialInterface* M,TSharedPtr<FJsonObject>& Record){
    if(!M||!M->GetMaterial())return false;
    if(truthappearance::IsMaterial(M))return truthappearance::MaterialProof(M,Record);
    if(truthalbedo::IsMaterial(M))return truthalbedo::MaterialProof(M,Record);
    FString Text;TSharedPtr<FJsonObject> Proof;const FString File=TEXT("data/assets/surfaces/urban_materials_v1.json");
    if(IFileManager::Get().FileSize(*(FPaths::ProjectDir()/File))>2ll*1024*1024||!FFileHelper::LoadFileToString(Text,*(FPaths::ProjectDir()/File))||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Proof)||!Proof)return false;
    FString Version;bool Passed=false;const TSharedPtr<FJsonObject>* Materials=nullptr;const TSharedPtr<FJsonObject>* Sources=nullptr;
    if(!Proof->TryGetStringField(TEXT("version"),Version)||Version!=TEXT("truthtracks_urban_materials_v1")||!Proof->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Proof->TryGetObjectField(TEXT("materials"),Materials)||!Proof->TryGetObjectField(TEXT("source_sha256"),Sources)||(*Sources)->Values.IsEmpty())return false;
    for(const auto& Pair:(*Sources)->Values){FString Hash;TArray<uint8> B;if(!Pair.Value->TryGetString(Hash)||!UrbanBytes(FString(*Pair.Key),Hash,8ll*1024*1024,B))return false;}
    const FString Path=M->GetMaterial()->GetPathName();
    for(const FString& Variant:TArray<FString>{TEXT("core"),TEXT("wet"),TEXT("context")}){
        if(Path!=UrbanPath(Variant))continue;const TSharedPtr<FJsonObject>* Item=nullptr;FString Declared,Package,Hash;TArray<uint8> B;
        if(!(*Materials)->TryGetObjectField(Variant,Item)||!(*Item)->TryGetStringField(TEXT("path"),Declared)||Declared!=Path||!(*Item)->TryGetStringField(TEXT("file"),Package)||Package!=TEXT("Content/Materials/")+Path.Mid(Path.Find(TEXT("."))+1)+TEXT(".uasset")||!(*Item)->TryGetStringField(TEXT("sha256"),Hash)||!UrbanBytes(Package,Hash,32ll*1024*1024,B))return false;
        Record=*Item;return true;
    }
    return false;
}
TArray<TSharedPtr<FJsonValue>> UrbanVector(FLinearColor C){return {MakeShared<FJsonValueNumber>(C.R),MakeShared<FJsonValueNumber>(C.G),MakeShared<FJsonValueNumber>(C.B),MakeShared<FJsonValueNumber>(C.A)};}
}
namespace truthurban {
Layer Read(const TSharedPtr<FJsonObject>& Ground,const TSharedPtr<FJsonObject>& Extent,int32 Width,int32 Height){
    Layer R;if(!Ground||!Ground->HasField(TEXT("urban_paving")))return R;R.Declared=true;R.Valid=false;
    const TSharedPtr<FJsonObject> *Spec=nullptr,*OwnExtent=nullptr;double V=0,W=0,H=0;bool Enabled=false;FString File,Hash;TArray<uint8> B;FLinearColor A,C,D,E;
    if(!Ground->TryGetObjectField(TEXT("urban_paving"),Spec)||!UrbanNumber(*Spec,TEXT("schema_version"),V,1,1)||!(*Spec)->TryGetBoolField(TEXT("enabled"),Enabled)||!Enabled||!UrbanNumber(*Spec,TEXT("width"),W,1,2048)||!UrbanNumber(*Spec,TEXT("height"),H,1,2048)||W!=Width||H!=Height||!(*Spec)->TryGetObjectField(TEXT("extent_m"),OwnExtent)||!UrbanExtent(Extent,A,C)||!UrbanExtent(*OwnExtent,D,E)||!A.Equals(D,.001)||!C.Equals(E,.001)||!(*Spec)->TryGetStringField(TEXT("mask_file"),File)||!File.EndsWith(TEXT(".png"))||!(*Spec)->TryGetStringField(TEXT("sha256"),Hash)||!UrbanBytes(File,Hash,32ll*1024*1024,B))return R;
    const TSharedPtr<FJsonObject>* Channels=nullptr;FString Channel;
    if(!(*Spec)->TryGetObjectField(TEXT("channels"),Channels))return R;
    for(const auto& Pair:TArray<TPair<FString,FString>>{{TEXT("r"),TEXT("concrete")},{TEXT("g"),TEXT("asphalt")},{TEXT("b"),TEXT("reserved_zero")},{TEXT("a"),TEXT("assigned_coverage")}})if(!(*Channels)->TryGetStringField(Pair.Key,Channel)||Channel!=Pair.Value)return R;
    // Child resolution is deliberately bounded by the existing parent core
    // validator (2048 each axis; context's own limit is lower), not only area.
    FImage Image,Pixels;if(!FImageUtils::DecompressImage(B.GetData(),B.Num(),Image)||Image.SizeX!=Width||Image.SizeY!=Height)return R;
    Image.CopyTo(Pixels,ERawImageFormat::BGRA8,Image.GammaSpace);
    for(const FColor& P:Pixels.AsBGRA8())if(P.B||FMath::Abs(int32(P.R)+P.G-int32(P.A))>1)return R;
    R.Texture=FImageUtils::ImportBufferAsTexture2D(B);if(!R.Texture)return R;R.Texture->SRGB=false;R.Texture->Filter=TF_Bilinear;R.Texture->AddressX=TA_Clamp;R.Texture->AddressY=TA_Clamp;R.Texture->UpdateResource();R.Spec=*Spec;R.Valid=true;return R;
}
UMaterialInterface* Material(const FString& Variant){const FString Path=UrbanPath(Variant);auto* M=Path.IsEmpty()?nullptr:LoadObject<UMaterialInterface>(nullptr,*Path);TSharedPtr<FJsonObject> Record;return UrbanMaterialProof(M,Record)?M:nullptr;}
bool Readback(const Binding& Bound,TSharedPtr<FJsonObject>& Proof){
    auto* M=Bound.Material.Get();auto* Texture=Bound.Texture.Get();if(!M||!Texture||!Bound.Spec)return false;TSharedPtr<FJsonObject> Asset;
    if(!UrbanMaterialProof(M,Asset))return false;const TSharedPtr<FJsonObject>* Extent=nullptr;FLinearColor Origin,Size,ActualOrigin,ActualSize;UTexture* Actual=nullptr;float Enabled=0,Version=0,Chroma=0;
    if(!Bound.Spec->TryGetObjectField(TEXT("extent_m"),Extent)||!UrbanExtent(*Extent,Origin,Size)||!M->GetTextureParameterValue(FMaterialParameterInfo(TEXT("UrbanPavingMask")),Actual)||Actual!=Texture||!M->GetScalarParameterValue(FMaterialParameterInfo(TEXT("UrbanPavingEnabled")),Enabled)||Enabled!=1||!M->GetScalarParameterValue(FMaterialParameterInfo(TEXT("UrbanPavingVersion")),Version)||Version!=1||!M->GetScalarParameterValue(FMaterialParameterInfo(TEXT("UrbanMacroChromaStrength")),Chroma)||!FMath::IsNearlyEqual(Chroma,.08f,1e-6f)||!M->GetVectorParameterValue(FMaterialParameterInfo(TEXT("UrbanOrigin")),ActualOrigin)||!Origin.Equals(ActualOrigin,.001)||!M->GetVectorParameterValue(FMaterialParameterInfo(TEXT("UrbanSize")),ActualSize)||!Size.Equals(ActualSize,.001)||Texture->SRGB||Texture->Filter!=TF_Bilinear||Texture->AddressX!=TA_Clamp||Texture->AddressY!=TA_Clamp||Texture->GetSizeX()!=Bound.Spec->GetIntegerField(TEXT("width"))||Texture->GetSizeY()!=Bound.Spec->GetIntegerField(TEXT("height")))return false;
    Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("role"),Bound.Role);Proof->SetObjectField(TEXT("source_mask"),Bound.Spec);Proof->SetObjectField(TEXT("material"),Asset);Proof->SetStringField(TEXT("actual_material_instance"),M->GetPathName());Proof->SetStringField(TEXT("actual_texture_object"),Texture->GetPathName());Proof->SetBoolField(TEXT("texture_identity_matches"),true);Proof->SetNumberField(TEXT("actual_width"),Texture->GetSizeX());Proof->SetNumberField(TEXT("actual_height"),Texture->GetSizeY());Proof->SetArrayField(TEXT("actual_origin_cm"),UrbanVector(ActualOrigin));Proof->SetArrayField(TEXT("actual_size_cm"),UrbanVector(ActualSize));Proof->SetNumberField(TEXT("enabled"),Enabled);Proof->SetNumberField(TEXT("version"),Version);Proof->SetNumberField(TEXT("macro_chroma_strength"),Chroma);Proof->SetBoolField(TEXT("linear_clamped_bilinear_mask"),true);Proof->SetBoolField(TEXT("passed"),true);return true;
}
bool Bind(UMaterialInstanceDynamic* Dynamic,const Layer& Source,const FString& Role,Binding& Out){
    if(!Source.Declared)return true;if(!Source.Valid||!Source.Texture||!Source.Spec||!Dynamic)return false;
    FLinearColor Origin,Size;const TSharedPtr<FJsonObject>* E=nullptr;TSharedPtr<FJsonObject> Asset;if(!Source.Spec->TryGetObjectField(TEXT("extent_m"),E)||!UrbanExtent(*E,Origin,Size)||!UrbanMaterialProof(Dynamic,Asset))return false;
    Dynamic->SetTextureParameterValue(TEXT("UrbanPavingMask"),Source.Texture);Dynamic->SetScalarParameterValue(TEXT("UrbanPavingEnabled"),1);Dynamic->SetScalarParameterValue(TEXT("UrbanMacroChromaStrength"),.08f);Dynamic->SetVectorParameterValue(TEXT("UrbanOrigin"),Origin);Dynamic->SetVectorParameterValue(TEXT("UrbanSize"),Size);
    Out.Role=Role;Out.Material.Reset(Dynamic);Out.Texture=Source.Texture;Out.Spec=Source.Spec;TSharedPtr<FJsonObject> Proof;return Readback(Out,Proof);
}
}
bool ATruthSimulation::SaveUrbanPavingProvenance(){
    if(UrbanPavingBindings.IsEmpty())return true;
    auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("version"),TEXT("truthtracks_urban_paving_runtime_v1"));TArray<TSharedPtr<FJsonValue>> Rows;
    const FString Directory=RunDirectory/TEXT("urban_paving");IFileManager::Get().MakeDirectory(*Directory,true);
    TMap<FString,UMaterialInstanceDynamic*> ExpectedNative;int32 NativeComponents=0,NativeRows=0;
    const TSharedPtr<FJsonObject>* CoreGround=nullptr;const bool CoreUrban=LoadedScene->TryGetObjectField(TEXT("ground_materials"),CoreGround)&&(*CoreGround)->HasField(TEXT("urban_paving"));
    if(bNativeTerrainActive&&CoreUrban&&NativeGroundLandscape){
        for(int32 I=0;I<NativeGroundLandscape->LandscapeComponents.Num();++I){ULandscapeComponent* C=NativeGroundLandscape->LandscapeComponents[I];if(!C)return false;++NativeComponents;
            for(int32 J=0;J<C->MaterialInstancesDynamic.Num();++J){UMaterialInstanceDynamic* M=C->MaterialInstancesDynamic[J];if(!M)return false;ExpectedNative.Add(FString::Printf(TEXT("core_native_component_%d_material_%d"),I,J),M);}
        }
    }
    TSet<FString> Written;
    auto Preserve=[&](const FString& File,const FString& Hash,int64 Limit,const FString& Kind,const FString& Suffix,FString& Saved){
        TArray<uint8> B;if(!UrbanBytes(File,Hash,Limit,B))return false;
        Saved=TEXT("urban_paving/")+Kind+TEXT("_")+Hash+Suffix;
        if(Written.Contains(Saved))return true;
        if(!FFileHelper::SaveArrayToFile(B,*(RunDirectory/Saved)))return false;Written.Add(Saved);return true;
    };
    for(const auto& Bound:UrbanPavingBindings){
        TSharedPtr<FJsonObject> Row;
        if(!truthurban::Readback(Bound,Row)){
            auto** Expected=ExpectedNative.Find(Bound.Role);
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_PAVING_SAVE_REJECTED stage=bound_readback role=%s recorded=%s current_native=%s"),*Bound.Role,*GetPathNameSafe(Bound.Material.Get()),*GetPathNameSafe(Expected?*Expected:nullptr));return false;
        }
        if(Bound.Role.StartsWith(TEXT("core_native_"))){auto** Expected=ExpectedNative.Find(Bound.Role);if(!Expected||*Expected!=Bound.Material.Get()){
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_PAVING_SAVE_REJECTED stage=current_native_mid_identity role=%s recorded=%s current_native=%s"),*Bound.Role,*GetPathNameSafe(Bound.Material.Get()),*GetPathNameSafe(Expected?*Expected:nullptr));return false;
        }ExpectedNative.Remove(Bound.Role);++NativeRows;}
        FString File,Hash,Saved;if(!Bound.Spec->TryGetStringField(TEXT("mask_file"),File)||!Bound.Spec->TryGetStringField(TEXT("sha256"),Hash)||!Preserve(File,Hash,32ll*1024*1024,TEXT("mask"),TEXT(".png"),Saved))return false;
        Row->SetStringField(TEXT("saved_mask_file"),Saved);
        // Explicit, bounded receipt types only: do not traverse arbitrary paths
        // from provider metadata. Both raw OSM and selected-source audit survive
        // cleanup of preparatory workspace folders.
        for(const FString& Kind:TArray<FString>{TEXT("source"),TEXT("evidence")}){
            const TSharedPtr<FJsonObject>* Receipt=nullptr;
            if(!Bound.Spec->TryGetObjectField(Kind,Receipt)||!(*Receipt)->TryGetStringField(TEXT("file"),File)||!File.EndsWith(TEXT(".json"))||!(*Receipt)->TryGetStringField(TEXT("sha256"),Hash)||!Preserve(File,Hash,32ll*1024*1024,Kind,TEXT(".json"),Saved))return false;
            Row->SetStringField(TEXT("saved_")+Kind+TEXT("_file"),Saved);Row->SetStringField(TEXT("saved_")+Kind+TEXT("_sha256"),Hash);
        }
        Rows.Add(MakeShared<FJsonValueObject>(Row));
    }
    if(!ExpectedNative.IsEmpty()||(bNativeTerrainActive&&CoreUrban&&NativeRows==0))return false;
    TArray<uint8> Author;if(!FFileHelper::LoadFileToArray(Author,*(FPaths::ProjectDir()/TEXT("data/assets/surfaces/urban_materials_v1.json")))||!FFileHelper::SaveArrayToFile(Author,*(Directory/TEXT("materials.json"))))return false;
    if(GroundAlbedoState&&GroundAlbedoState->Declared){
        TArray<uint8> NewAuthor;const FString NewFile=GroundAlbedoState->AuthorFile();
        if(!FFileHelper::LoadFileToArray(NewAuthor,*(FPaths::ProjectDir()/NewFile))||NewAuthor.Num()>4*1024*1024||!FFileHelper::SaveArrayToFile(NewAuthor,*(Directory/TEXT("albedo_materials.json"))))return false;
        Proof->SetStringField(TEXT("saved_albedo_material_proof_file"),TEXT("urban_paving/albedo_materials.json"));Proof->SetStringField(TEXT("saved_albedo_material_proof_sha256"),UrbanHash(NewAuthor));
    }
    Proof->SetStringField(TEXT("saved_material_proof_file"),TEXT("urban_paving/materials.json"));Proof->SetStringField(TEXT("saved_material_proof_sha256"),UrbanHash(Author));Proof->SetArrayField(TEXT("bindings"),Rows);Proof->SetStringField(TEXT("terrain_mode"),bNativeTerrainActive?TEXT("native"):TEXT("runtime"));
    Proof->SetNumberField(TEXT("native_component_count"),NativeComponents);Proof->SetNumberField(TEXT("native_material_binding_count"),NativeRows);Proof->SetBoolField(TEXT("native_material_bindings_complete"),ExpectedNative.IsEmpty());
    Proof->SetStringField(TEXT("scope"),TEXT("Optional world-scale concrete/asphalt appearance on previous unknown imagery contribution only, behind existing ground/natural/forest priority. Pixel/normal response and calibrated material albedo remain unmeasured; no geometry, traffic or sensor-noise changes."));auto Sources=MakeShared<FJsonObject>();
    for(const FString& File:TArray<FString>{TEXT("Source/TruthTracks/TruthUrbanPaving.h"),TEXT("Source/TruthTracks/TruthUrbanPaving.cpp"),TEXT("Source/TruthTracks/TruthTerrain.cpp"),TEXT("Source/TruthTracks/TruthSurroundings.cpp"),TEXT("Source/TruthTracksEditorTools/TruthAuthoringLibrary.cpp")}){TArray<uint8> B;if(!FFileHelper::LoadFileToArray(B,*(FPaths::ProjectDir()/File)))return false;Sources->SetStringField(File,UrbanHash(B));}
    Proof->SetObjectField(TEXT("native_source_sha256"),Sources);RunManifest->SetObjectField(TEXT("urban_paving_runtime"),Proof);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_URBAN_PAVING_SAVED bindings=%d native=%d native_materials=%d"),Rows.Num(),bNativeTerrainActive,NativeRows);return true;
}
