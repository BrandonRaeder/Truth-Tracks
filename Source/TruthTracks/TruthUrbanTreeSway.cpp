// Original MIT. No engine shader/code copies or source asset mutation.
#include "TruthUrbanTreeSway.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
bool Sha(const FString& Value) {
    if(Value.Len()!=64)return false;
    for(const TCHAR C:Value)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;
    return true;
}
FString Digest(const TArray<uint8>& Bytes) {
    uint8 Hash[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),Hash);
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}
bool Read(const FString& Relative,const FString& Expected,const FString& Prefix,int64 Maximum,TArray<uint8>& Bytes) {
    if(!Sha(Expected)||!Relative.StartsWith(Prefix)||Relative.Contains(TEXT(".."))||Relative.Contains(TEXT("\\"))||Relative.Contains(TEXT(":")))return false;
    FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());FPaths::MakeStandardFilename(Root);if(!Root.EndsWith(TEXT("/")))Root+=TEXT("/");
    FString Full=FPaths::ConvertRelativePathToFull(Root/Relative);FPaths::CollapseRelativeDirectories(Full);FPaths::MakeStandardFilename(Full);
    const int64 Size=IFileManager::Get().FileSize(*Full);
    return Full.StartsWith(Root)&&Size>0&&Size<=Maximum&&FFileHelper::LoadFileToArray(Bytes,*Full)&&Digest(Bytes)==Expected;
}
bool Ref(const TSharedPtr<FJsonObject>& Row,const FString& Prefix,int64 Maximum,const TCHAR* FileKey=TEXT("file"),const TCHAR* ShaKey=TEXT("sha256")) {
    FString File,Hash;TArray<uint8> Bytes;
    return Row&&Row->TryGetStringField(FileKey,File)&&Row->TryGetStringField(ShaKey,Hash)&&Read(File,Hash,Prefix,Maximum,Bytes);
}
bool Package(const FString& Object,const FString& File,const FString& Prefix) {
    FString Left,Right;return Object.StartsWith(TEXT("/Game/"))&&Object.Split(TEXT("."),&Left,&Right)&&
        !Right.IsEmpty()&&Left.EndsWith(TEXT("/")+Right)&&File==TEXT("Content/")+Left.RightChop(6)+TEXT(".uasset")&&File.StartsWith(Prefix);
}
bool Json(const TArray<uint8>& Bytes,TSharedPtr<FJsonObject>& Result) {
    FString Text;FFileHelper::BufferToString(Text,Bytes.GetData(),Bytes.Num());return FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Result)&&Result.IsValid();
}
bool Save(const TSharedRef<FJsonObject>& Data,const FString& File) {
    FString Text;FJsonSerializer::Serialize(Data,TJsonWriterFactory<>::Create(&Text));return FFileHelper::SaveStringToFile(Text,*File,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
TArray<TSharedPtr<FJsonValue>> Numbers(const FVector3f& V) {
    return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};
}
}

bool FTruthUrbanTreeSway::Initialize(const TSharedPtr<FJsonObject>& Scene,FString& Error) {
    bEnabled=false;Catalog.Reset();Groups.Empty();MeshRows.Empty();MaterialRows.Empty();Samples.Reset();
    const TSharedPtr<FJsonObject>* Canopy=nullptr,*Mode=nullptr,*Spec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("urban_canopy_generation"),Canopy)||!(*Canopy)->HasField(TEXT("same_mesh_sway")))return true;
    auto Fail=[&](){Error=TEXT("Bounded urban tree sway assets/recipe do not match. Reauthor audited clone materials and reprepare the optional trees.");return false;};
    if(!(*Canopy)->TryGetObjectField(TEXT("same_mesh_sway"),Mode))return Fail();
    double Version=0,Strength=0;FString Model;bool Pending=true,Extra=false;
    if(!(*Mode)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!(*Mode)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("height_squared_two_sine_v1")||
       !(*Mode)->TryGetNumberField(TEXT("strength_maximum"),Strength)||Strength!=1||!(*Mode)->TryGetBoolField(TEXT("extra_radial_clearance"),Extra)||!Extra||
       !(*Mode)->TryGetBoolField(TEXT("material_authoring_and_native_integration_pending"),Pending)||Pending||!(*Mode)->TryGetObjectField(TEXT("material_catalog"),Spec))return Fail();
    FString File;if(!(*Spec)->TryGetStringField(TEXT("file"),File)||File!=TEXT("data/assets/urban_canopy_sway_v1.json")||!(*Spec)->TryGetStringField(TEXT("sha256"),CatalogSha)||
       !Read(File,CatalogSha,TEXT("data/assets/"),4*1024*1024,CatalogBytes)||!Json(CatalogBytes,Catalog))return Fail();
    bool Passed=false;
    if(!Catalog->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!Catalog->TryGetBoolField(TEXT("passed"),Passed)||!Passed||
       !Catalog->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("height_squared_two_sine_v1"))return Fail();
    const TArray<TSharedPtr<FJsonValue>> *Meshes=nullptr,*Materials=nullptr,*Textures=nullptr;
    if(!Catalog->TryGetArrayField(TEXT("meshes"),Meshes)||Meshes->Num()!=8||!Catalog->TryGetArrayField(TEXT("materials"),Materials)||Materials->Num()<1||Materials->Num()>32||
       !Catalog->TryGetArrayField(TEXT("textures"),Textures)||Textures->Num()>96)return Fail();
    int64 TotalBytes=0;
    auto Budget=[&](const TSharedPtr<FJsonObject>& Row,const TCHAR* Key=TEXT("file")) {
        FString File;if(!Row||!Row->TryGetStringField(Key,File))return false;
        const int64 Size=IFileManager::Get().FileSize(*(FPaths::ProjectDir()/File));
        if(Size<=0||Size>256ll*1024*1024)return false;TotalBytes+=Size;return TotalBytes<=2ll*1024*1024*1024;
    };
    for(const auto& Value:*Meshes) {
        const auto Row=Value->AsObject();FString Path,PackageFile;
        if(!Row||!Row->TryGetStringField(TEXT("path"),Path)||!Row->TryGetStringField(TEXT("file"),PackageFile)||MeshRows.Contains(Path)||
           !Package(Path,PackageFile,TEXT("Content/Vegetation/Meshes/"))||!Budget(Row)||!Ref(Row,TEXT("Content/Vegetation/Meshes/"),256ll*1024*1024))return Fail();
        MeshRows.Add(Path,Row);
    }
    for(const auto& Value:*Materials) {
        const auto Row=Value->AsObject();FString Source,SourceFile,Path,PackageFile;
        if(!Row||!Row->TryGetStringField(TEXT("source_path"),Source)||!Row->TryGetStringField(TEXT("source_file"),SourceFile)||!Row->TryGetStringField(TEXT("path"),Path)||
           !Row->TryGetStringField(TEXT("file"),PackageFile)||MaterialRows.Contains(Source)||!Package(Source,SourceFile,TEXT("Content/Vegetation/Materials/"))||
           !Package(Path,PackageFile,TEXT("Content/Vegetation/UrbanSwayV1/Materials/"))||!Budget(Row)||!Budget(Row,TEXT("source_file"))||!Ref(Row,TEXT("Content/Vegetation/UrbanSwayV1/Materials/"),8*1024*1024)||
           !Ref(Row,TEXT("Content/Vegetation/Materials/"),8*1024*1024,TEXT("source_file"),TEXT("source_sha256")))return Fail();
        MaterialRows.Add(Source,Row);
    }
    for(const auto& Value:*Textures) {
        const auto Row=Value->AsObject();FString Path,PackageFile;
        if(!Row||!Row->TryGetStringField(TEXT("path"),Path)||!Row->TryGetStringField(TEXT("file"),PackageFile)||
           !Package(Path,PackageFile,TEXT("Content/Vegetation/Textures/"))||!Budget(Row)||!Ref(Row,TEXT("Content/Vegetation/Textures/"),128ll*1024*1024))return Fail();
    }
    for(const TCHAR* Key:{TEXT("source_sha256"),TEXT("audit_source_sha256")}) {
        const TSharedPtr<FJsonObject>* Sources=nullptr;
        if(!Catalog->TryGetObjectField(Key,Sources)||(*Sources)->Values.Num()<1||(*Sources)->Values.Num()>16)return Fail();
        for(const auto& Pair:(*Sources)->Values) {
            FString Hash;TArray<uint8> Bytes;
            if(!Pair.Value->TryGetString(Hash)||!Read(FString(*Pair.Key),Hash,TEXT("tmp/urban_canopy_sway_v1/"),2*1024*1024,Bytes))return Fail();
        }
    }
    bEnabled=true;return true;
}

bool FTruthUrbanTreeSway::Bind(UHierarchicalInstancedStaticMeshComponent* Group,const FString& Role,FString& Error) {
    if(!bEnabled)return true;
    auto Fail=[&](){Error=TEXT("Urban tree sway component mesh/material slots differ from the audited source assets.");return false;};
    if(!Group||!Group->GetStaticMesh())return Fail();
    const FString Path=Group->GetStaticMesh()->GetPathName();const auto* Mesh=MeshRows.Find(Path);if(!Mesh)return Fail();
    const TArray<TSharedPtr<FJsonValue>>* Slots=nullptr;if(!(*Mesh)->TryGetArrayField(TEXT("slots"),Slots)||Slots->Num()!=Group->GetNumMaterials())return Fail();
    FGroup Entry;Entry.Component=Group;Entry.Role=Role;Entry.Mesh=Path;
    for(int32 Index=0;Index<Slots->Num();++Index) {
        const auto Row=(*Slots)[Index]->AsObject();double Slot=-1;FString Source;
        if(!Row||!Row->TryGetNumberField(TEXT("slot"),Slot)||Slot!=Index||!Row->TryGetStringField(TEXT("source_material"),Source)||
           !Group->GetMaterial(Index)||Group->GetMaterial(Index)->GetPathName()!=Source)return Fail();
        const auto* Material=MaterialRows.Find(Source);if(!Material)return Fail();
        auto* Clone=LoadObject<UMaterialInterface>(nullptr,*(*Material)->GetStringField(TEXT("path")));
        if(!Clone||!Clone->GetMaterial()||Clone->GetMaxWorldPositionOffsetDisplacement()!=20.f||
           Clone->GetMaterial()->GetBlendMode()!=Group->GetMaterial(Index)->GetBlendMode()||Clone->IsTwoSided()!=Group->GetMaterial(Index)->IsTwoSided())return Fail();
        Entry.CloneMaterials.Add(Clone);
    }
    Group->NumCustomDataFloats=3;
    for(int32 Index=0;Index<Entry.CloneMaterials.Num();++Index)Group->SetMaterial(Index,Entry.CloneMaterials[Index]);
    Groups.Add(MoveTemp(Entry));return true;
}

bool FTruthUrbanTreeSway::Expect(UHierarchicalInstancedStaticMeshComponent* Group,int32 Index,float Seed,float HeightCm,float AnchorCm) {
    for(auto& Entry:Groups)if(Entry.Component.Get()==Group) {
        if(Index!=Entry.Expected.Num()||!FMath::IsFinite(Seed)||Seed<0||Seed>1||!FMath::IsFinite(HeightCm)||HeightCm<20||HeightCm>10000||!FMath::IsFinite(AnchorCm))return false;
        Entry.Expected.Add(FVector3f(Seed,HeightCm,AnchorCm));return true;
    }
    return false;
}

bool FTruthUrbanTreeSway::BeginRun(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest,bool WriteSamples,double FixedClockS) {
    if(!bEnabled)return true;if(!Close()||!Manifest||Directory.IsEmpty())return false;
    FixedClock=FixedClockS;LastSubmitted=FixedClock>=0?FixedClock:0.;Rows=0;
    if(!FFileHelper::SaveArrayToFile(CatalogBytes,*(Directory/TEXT("urban_tree_sway_materials.json"))))return false;
    auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("schema_version"),1);Proof->SetStringField(TEXT("model"),TEXT("height_squared_two_sine_v1"));
    Proof->SetStringField(TEXT("material_catalog_file"),TEXT("urban_tree_sway_materials.json"));Proof->SetStringField(TEXT("material_catalog_sha256"),CatalogSha);
    Proof->SetStringField(TEXT("sample_file"),WriteSamples?TEXT("urban_tree_sway_samples.csv"):TEXT(""));Proof->SetNumberField(TEXT("fixed_clock_s"),FixedClock);
    Proof->SetStringField(TEXT("scope"),TEXT("Same static mesh packages; cloned source optics plus bounded optical WPO. CPU per-shutter material/uniform/customdata readback at first/middle/last instances, not deformed GPU vertices, biomechanical wind or collision calibration."));
    TArray<TSharedPtr<FJsonValue>> Bindings;
    for(int32 I=0;I<Groups.Num();++I) {
        const auto& Entry=Groups[I];const auto* Group=Entry.Component.Get();if(!Group||Group->GetInstanceCount()!=Entry.Expected.Num())return false;
        if(Entry.Expected.IsEmpty())continue;
        auto Row=MakeShared<FJsonObject>();Row->SetNumberField(TEXT("group"),I);Row->SetStringField(TEXT("role"),Entry.Role);Row->SetStringField(TEXT("mesh"),Entry.Mesh);
        Row->SetNumberField(TEXT("instances"),Entry.Expected.Num());Row->SetNumberField(TEXT("maximum_material_displacement_cm"),20);Row->SetNumberField(TEXT("disable_distance_m"),180);
        TArray<TSharedPtr<FJsonValue>> Materials;for(auto* Material:Entry.CloneMaterials)Materials.Add(MakeShared<FJsonValueString>(Material->GetPathName()));Row->SetArrayField(TEXT("materials"),Materials);
        TSet<int32> Indices={0,Entry.Expected.Num()/2,Entry.Expected.Num()-1};TArray<int32> Ordered=Indices.Array();Ordered.Sort();TArray<TSharedPtr<FJsonValue>> SamplesProof;
        for(int32 Index:Ordered){auto S=MakeShared<FJsonObject>();S->SetNumberField(TEXT("index"),Index);S->SetArrayField(TEXT("expected_custom_data"),Numbers(Entry.Expected[Index]));SamplesProof.Add(MakeShared<FJsonValueObject>(S));}
        Row->SetArrayField(TEXT("sampled_instances"),SamplesProof);Bindings.Add(MakeShared<FJsonValueObject>(Row));
    }
    Proof->SetArrayField(TEXT("bindings"),Bindings);auto Sources=MakeShared<FJsonObject>();
    for(const TCHAR* File:{TEXT("Source/TruthTracks/TruthUrbanTreeSway.h"),TEXT("Source/TruthTracks/TruthUrbanTreeSway.cpp"),TEXT("Source/TruthTracks/TruthVegetation.cpp"),TEXT("Source/TruthTracks/TruthContextFeatures.cpp"),TEXT("Source/TruthTracks/TruthDataset.cpp"),TEXT("Source/TruthTracks/TruthSimulation.cpp"),TEXT("Source/TruthTracks/TruthSimulation.h"),TEXT("Source/TruthTracks/TruthUrbanCanopyGuard.h")}) {
        TArray<uint8> Bytes;if(!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/File))||Bytes.Num()>2*1024*1024)return false;Sources->SetStringField(File,Digest(Bytes));
    }
    Proof->SetObjectField(TEXT("native_source_sha256"),Sources);Manifest->SetObjectField(TEXT("urban_tree_sway_runtime"),Proof);
    if(!Save(Proof,Directory/TEXT("urban_tree_sway_runtime.json")))return false;
    if(WriteSamples) {
        Samples.Reset(IFileManager::Get().CreateFileWriter(*(Directory/TEXT("urban_tree_sway_samples.csv"))));if(!Samples)return false;
        const FString Header=TEXT("frame,temporal_sample,time_s,group,instances,checked_instances,materials,current_s,previous_s,strength,clock_error,previous_clock_error,material_error,custom_data_error,identity_errors,passed\n");
        FTCHARToUTF8 Bytes(*Header);Samples->Serialize((void*)Bytes.Get(),Bytes.Length());return !Samples->IsError();
    }
    return true;
}

bool FTruthUrbanTreeSway::Sample(int32 Frame,int32 TemporalSample,double TimeS,double CurrentS,double PreviousS,double Strength) {
    if(!bEnabled)return true;if(!Samples)return false;
    bool Passed=true;const double Expected=FixedClock>=0?FixedClock:TimeS;
    for(int32 I=0;I<Groups.Num();++I) {
        const auto& Entry=Groups[I];if(Entry.Expected.IsEmpty())continue;
        const auto* Group=Entry.Component.Get();int32 Errors=0,Checked=0;double MaterialError=0,CustomError=0;
        const double ClockError=FMath::Abs(CurrentS-Expected),PreviousError=FMath::Abs(PreviousS-LastSubmitted);
        if(!Group||!Group->GetStaticMesh()||Group->GetStaticMesh()->GetPathName()!=Entry.Mesh||Group->GetInstanceCount()!=Entry.Expected.Num()||Group->NumCustomDataFloats!=3||Group->PerInstanceSMCustomData.Num()!=Entry.Expected.Num()*3)++Errors;
        else {
            TSet<int32> Indices={0,Entry.Expected.Num()/2,Entry.Expected.Num()-1};
            for(int32 Index:Indices){for(int32 J=0;J<3;++J){const double X=Group->PerInstanceSMCustomData[Index*3+J];if(!FMath::IsFinite(X))++Errors;else CustomError=FMath::Max(CustomError,FMath::Abs(X-Entry.Expected[Index][J]));}++Checked;}
            if(Group->GetNumMaterials()!=Entry.CloneMaterials.Num())++Errors;
            for(int32 Slot=0;Slot<Entry.CloneMaterials.Num();++Slot) {
                const auto* Material=Group->GetMaterial(Slot);float C=0,P=0,S=0;
                if(!Material||Material->GetMaterial()!=Entry.CloneMaterials[Slot]->GetMaterial()||!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ShrubTime")),C)||
                   !Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ShrubPreviousTime")),P)||!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ShrubWindStrength")),S)||
                   !FMath::IsFinite(C)||!FMath::IsFinite(P)||!FMath::IsFinite(S))++Errors;
                // SetScalarParameterValue stores floats. Compare the exact
                // submitted float conversion instead of widening time tolerance.
                else MaterialError=FMath::Max(MaterialError,FMath::Max3(FMath::Abs(double(C)-double(float(CurrentS))),FMath::Abs(double(P)-double(float(PreviousS))),FMath::Abs(double(S)-double(float(Strength)))));
            }
        }
        const bool Valid=Errors==0&&ClockError<1e-7&&PreviousError<1e-7&&MaterialError==0&&CustomError==0&&Strength>=0&&Strength<=1;Passed&=Valid;
        const FString Line=FString::Printf(TEXT("%d,%d,%.12f,%d,%d,%d,%d,%.12f,%.12f,%.9f,%.12g,%.12g,%.12g,%.12g,%d,%d\n"),Frame,TemporalSample,TimeS,I,Entry.Expected.Num(),Checked,Entry.CloneMaterials.Num(),CurrentS,PreviousS,Strength,ClockError,PreviousError,MaterialError,CustomError,Errors,Valid?1:0);
        FTCHARToUTF8 Bytes(*Line);Samples->Serialize((void*)Bytes.Get(),Bytes.Length());++Rows;
    }
    LastSubmitted=CurrentS;return Passed&&!Samples->IsError();
}

bool FTruthUrbanTreeSway::Close() {
    if(!Samples)return true;Samples->Flush();const bool Passed=!Samples->IsError();Samples.Reset();return Passed;
}
