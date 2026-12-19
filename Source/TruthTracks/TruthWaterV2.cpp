// MIT. Water v2: context-ring ocean overrides, context satellite seabed, surf-foam overlays (see TruthWaterV2.h).
#include "TruthWaterV2.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/Texture2D.h"
#include "GameFramework/Actor.h"
#include "ImageUtils.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
const FName W2SurfCoreTag(TEXT("TTSurfFoamCore")),W2SurfContextTag(TEXT("TTSurfFoamContext"));

bool W2LoadFile(const TSharedPtr<FJsonObject>& Spec,const TCHAR* FileKey,const TCHAR* HashKey,int64 MaxBytes,TArray<uint8>& Bytes) {
    FString File,Hash;
    if(!Spec||!Spec->TryGetStringField(FileKey,File)||!Spec->TryGetStringField(HashKey,Hash)||Hash.Len()!=64)return false;
    if(!File.StartsWith(TEXT("data/rasters/water_v2/"))||File.Contains(TEXT(".."))||File.Contains(TEXT("\\")))return false;
    const FString Path=FPaths::ProjectDir()/File;const int64 Size=IFileManager::Get().FileSize(*Path);
    if(Size<0||Size>MaxBytes||!FFileHelper::LoadFileToArray(Bytes,*Path))return false;
    uint8 Digest[SHA256_DIGEST_LENGTH];
    return SHA256(Bytes.GetData(),Bytes.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash;
}
bool W2LoadMesh(const TSharedPtr<FJsonObject>& Spec,truthcontext::Mesh& Mesh) {
    TArray<uint8> Bytes;std::string Error;
    return W2LoadFile(Spec,TEXT("file"),TEXT("sha256"),48ll*1024*1024,Bytes)&&Mesh.load(Bytes.GetData(),Bytes.Num(),Error);
}
bool W2Extent(const TSharedPtr<FJsonObject>& Spec,double& W,double& E,double& S,double& N) {
    const TSharedPtr<FJsonObject>* X=nullptr;
    if(!Spec->TryGetObjectField(TEXT("extent_m"),X)||!(*X)->TryGetNumberField(TEXT("west_m"),W)||!(*X)->TryGetNumberField(TEXT("east_m"),E)||
       !(*X)->TryGetNumberField(TEXT("south_m"),S)||!(*X)->TryGetNumberField(TEXT("north_m"),N))return false;
    for(double V:{W,E,S,N})if(!FMath::IsFinite(V)||FMath::Abs(V)>40000)return false;
    return E>W&&N>S;
}
FLinearColor W2Vec3(const TSharedPtr<FJsonObject>& O,const TCHAR* Key,bool& Ok) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;
    if(!O->TryGetArrayField(Key,A)||A->Num()!=3){Ok=false;return FLinearColor::Black;}
    return FLinearColor(float((*A)[0]->AsNumber()),float((*A)[1]->AsNumber()),float((*A)[2]->AsNumber()),0);
}
UProceduralMeshComponent* W2MakeMesh(UObject* Outer,USceneComponent* Parent,const truthcontext::Mesh& Mesh,const TArray<FVector2D>* UV1) {
    TArray<FVector> V,N;TArray<FVector2D> UV,Empty;TArray<int32> T;TArray<FLinearColor> C;TArray<FProcMeshTangent> Tangents;
    V.Reserve(Mesh.vertices.size());
    for(const auto& P:Mesh.vertices){V.Add(FVector(P.east,-P.north,P.up)*100);UV.Add(FVector2D(P.east,-P.north));C.Add(FLinearColor(P.waveFade,0,0,1));N.Add(FVector::UpVector);Tangents.Add(FProcMeshTangent(FVector::ForwardVector,false));}
    for(uint32 Index:Mesh.indices)T.Add(int32(Index));
    auto* Component=NewObject<UProceduralMeshComponent>(Outer);
    Component->SetMobility(EComponentMobility::Movable);Component->SetupAttachment(Parent);Component->RegisterComponent();
    Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);Component->SetCastShadow(false);
    Component->CreateMeshSection_LinearColor(0,V,T,N,UV,UV1?*UV1:Empty,Empty,Empty,C,Tangents,false);
    return Component;
}
}

namespace truthwater2 {
bool ReadContext(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Surroundings,FContextOverride& Out) {
    const TSharedPtr<FJsonObject> *Spec=nullptr,*Context=nullptr,*Meshes=nullptr,*Stored=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("water_v2"),Spec)||!(*Spec)->TryGetObjectField(TEXT("context"),Context))return false;
    auto Invalid=[](const TCHAR* Why){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WATER_V2_CONTEXT_INVALID %s"),Why);return false;};
    if(!Surroundings->TryGetObjectField(TEXT("meshes"),Stored))return Invalid(TEXT("surroundings meshes"));
    for(const auto& Pair:{TPair<const TCHAR*,const TCHAR*>(TEXT("land"),TEXT("source_land_sha256")),TPair<const TCHAR*,const TCHAR*>(TEXT("water"),TEXT("source_water_sha256")),TPair<const TCHAR*,const TCHAR*>(TEXT("seabed"),TEXT("source_seabed_sha256"))}) {
        const TSharedPtr<FJsonObject>* Item=nullptr;FString Expected,Actual;
        if(!(*Context)->TryGetStringField(Pair.Value,Expected)||!(*Stored)->TryGetObjectField(Pair.Key,Item)||!(*Item)->TryGetStringField(TEXT("sha256"),Actual)||Expected!=Actual)
            return Invalid(TEXT("stale: surroundings meshes changed since prepare_water_v2"));
    }
    if((*Context)->TryGetObjectField(TEXT("meshes"),Meshes))for(const TCHAR* Key:{TEXT("land"),TEXT("water")}) {
        const TSharedPtr<FJsonObject>* Item=nullptr;truthcontext::Mesh Mesh;
        if(!(*Meshes)->TryGetObjectField(Key,Item)||!W2LoadMesh(*Item,Mesh))return Invalid(TEXT("override mesh"));
        Out.Meshes.Add(Key,MoveTemp(Mesh));
    }
    Out.bSeabed=(*Context)->HasField(TEXT("seabed"));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WATER_V2_CONTEXT overrides=%d seabed=%d"),Out.Meshes.Num(),Out.bSeabed);
    return true;
}

UProceduralMeshComponent* BuildContextSeabed(UObject* Outer,USceneComponent* Parent,const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject> *Spec=nullptr,*Context=nullptr,*Seabed=nullptr,*MeshSpec=nullptr,*Column=nullptr;
    if(!Scene->TryGetObjectField(TEXT("water_v2"),Spec)||!(*Spec)->TryGetObjectField(TEXT("context"),Context)||!(*Context)->TryGetObjectField(TEXT("seabed"),Seabed))return nullptr;
    auto Invalid=[](const TCHAR* Why)->UProceduralMeshComponent*{UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WATER_V2_SEABED_INVALID %s"),Why);return nullptr;};
    truthcontext::Mesh Mesh;TArray<uint8> Depth;double W,E,S,N;
    if(!(*Seabed)->TryGetObjectField(TEXT("mesh"),MeshSpec)||!W2LoadMesh(*MeshSpec,Mesh)||Mesh.vertices.empty())return Invalid(TEXT("mesh"));
    if(!W2LoadFile(*Seabed,TEXT("depth_file"),TEXT("depth_sha256"),64ll*1024*1024,Depth)||Depth.Num()!=int32(Mesh.vertices.size())*4)return Invalid(TEXT("depth"));
    if(!W2Extent(*Seabed,W,E,S,N)||!(*Seabed)->TryGetObjectField(TEXT("water_column"),Column))return Invalid(TEXT("extent/column"));
    TArray<uint8> AlbedoBytes;
    if(!W2LoadFile(*Seabed,TEXT("albedo_file"),TEXT("albedo_sha256"),48ll*1024*1024,AlbedoBytes))return Invalid(TEXT("albedo"));
    UTexture2D* Albedo=FImageUtils::ImportBufferAsTexture2D(AlbedoBytes);
    if(!Albedo||Albedo->GetSizeX()!=(*Seabed)->GetIntegerField(TEXT("albedo_width"))||Albedo->GetSizeY()!=(*Seabed)->GetIntegerField(TEXT("albedo_height")))return Invalid(TEXT("albedo size"));
    Albedo->SRGB=true;Albedo->AddressX=TA_Clamp;Albedo->AddressY=TA_Clamp;Albedo->Filter=TF_Trilinear;Albedo->UpdateResource();
    const float* D=reinterpret_cast<const float*>(Depth.GetData());TArray<FVector2D> UV1;UV1.Reserve(Mesh.vertices.size());
    for(int32 I=0;I<int32(Mesh.vertices.size());++I){if(!FMath::IsFinite(D[I])||D[I]<0||D[I]>500)return Invalid(TEXT("depth value"));UV1.Add(FVector2D(D[I],0));}
    auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/SatelliteSeabedV1/M_SatelliteSeabedV1.M_SatelliteSeabedV1"));
    if(!Template)return Invalid(TEXT("material M_SatelliteSeabedV1 missing"));
    auto* Material=UMaterialInstanceDynamic::Create(Template,Outer);bool Ok=true;
    Material->SetTextureParameterValue(TEXT("SeabedAlbedo"),Albedo);
    Material->SetVectorParameterValue(TEXT("SeabedOrigin"),FLinearColor(W*100,-N*100,0,0));
    Material->SetVectorParameterValue(TEXT("SeabedSize"),FLinearColor((E-W)*100,(N-S)*100,1,1));
    // The context lattice is lowered by Earth curvature; a flat water plane would add that drop to the column.
    // Disable the geometric term: the material then uses the true depth (UV1.x) only.
    Material->SetScalarParameterValue(TEXT("WaterLevelCm"),-1e9f);
    Material->SetVectorParameterValue(TEXT("WaterAttenuationPerM"),W2Vec3(*Column,TEXT("attenuation_per_m"),Ok));
    Material->SetVectorParameterValue(TEXT("WaterBodyAlbedo"),W2Vec3(*Column,TEXT("body_albedo_linear"),Ok));
    Material->SetScalarParameterValue(TEXT("WaterSunPath"),(*Column)->GetNumberField(TEXT("sun_path")));
    if(!Ok)return Invalid(TEXT("water_column vectors"));
    auto* Component=W2MakeMesh(Outer,Parent,Mesh,&UV1);Component->SetMaterial(0,Material);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WATER_V2_SEABED vertices=%d triangles=%d"),int32(Mesh.vertices.size()),int32(Mesh.indices.size()/3));
    return Component;
}

void BuildSurf(AActor* Owner,USceneComponent* Parent,const TSharedPtr<FJsonObject>& Scene,const TCHAR* Which,TArray<TObjectPtr<UActorComponent>>& Components) {
    const TSharedPtr<FJsonObject> *Spec=nullptr,*Surf=nullptr,*Item=nullptr,*MeshSpec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("water_v2"),Spec)||!(*Spec)->TryGetObjectField(TEXT("surf"),Surf)||!(*Surf)->TryGetObjectField(Which,Item))return;
    auto Invalid=[Which](const TCHAR* Why){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WATER_V2_SURF_INVALID %s %s"),Which,Why);};
    truthcontext::Mesh Mesh;double W,E,S,N;
    if(!(*Item)->TryGetObjectField(TEXT("mesh"),MeshSpec)||!W2LoadMesh(*MeshSpec,Mesh)||Mesh.vertices.empty()){Invalid(TEXT("mesh"));return;}
    if(!W2Extent(*Item,W,E,S,N)){Invalid(TEXT("extent"));return;}
    TArray<uint8> Bytes;
    if(!W2LoadFile(*Item,TEXT("mask_file"),TEXT("mask_sha256"),48ll*1024*1024,Bytes)){Invalid(TEXT("mask"));return;}
    UTexture2D* Mask=FImageUtils::ImportBufferAsTexture2D(Bytes);
    if(!Mask||Mask->GetSizeX()!=(*Item)->GetIntegerField(TEXT("width"))||Mask->GetSizeY()!=(*Item)->GetIntegerField(TEXT("height"))){Invalid(TEXT("mask size"));return;}
    Mask->SRGB=false;Mask->AddressX=TA_Clamp;Mask->AddressY=TA_Clamp;Mask->Filter=TF_Bilinear;Mask->UpdateResource();
    auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/SurfFoamV1/M_SurfFoamV1.M_SurfFoamV1"));
    if(!Template){Invalid(TEXT("material M_SurfFoamV1 missing"));return;}
    auto* Material=UMaterialInstanceDynamic::Create(Template,Owner);
    Material->SetTextureParameterValue(TEXT("SurfMask"),Mask);
    Material->SetVectorParameterValue(TEXT("MaskOrigin"),FLinearColor(W*100,-N*100,0,0));
    Material->SetVectorParameterValue(TEXT("MaskSize"),FLinearColor((E-W)*100,(N-S)*100,1,1));
    double Wavelength=14,Period=9;(*Surf)->TryGetNumberField(TEXT("band_wavelength_m"),Wavelength);(*Surf)->TryGetNumberField(TEXT("band_period_s"),Period);
    Material->SetScalarParameterValue(TEXT("BandWavelengthM"),float(FMath::Clamp(Wavelength,2.,200.)));
    Material->SetScalarParameterValue(TEXT("BandPeriodS"),float(FMath::Clamp(Period,2.,30.)));
    Material->SetScalarParameterValue(TEXT("SimulationTime"),0.f);
    auto* Component=W2MakeMesh(Owner,Parent,Mesh,nullptr);
    Component->SetMaterial(0,Material);Component->SetBoundsScale(1.05f);Component->bReceivesDecals=false;
    Component->ComponentTags.Add(FCString::Strcmp(Which,TEXT("core"))==0?W2SurfCoreTag:W2SurfContextTag);
    Components.Add(Component);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WATER_V2_SURF which=%s vertices=%d triangles=%d mask=%dx%d"),Which,int32(Mesh.vertices.size()),int32(Mesh.indices.size()/3),Mask->GetSizeX(),Mask->GetSizeY());
}

void UpdateSurf(AActor* Owner,double TimeS,double CoreZCm,double ContextZCm) {
    if(!Owner)return;
    TInlineComponentArray<UProceduralMeshComponent*> Meshes(Owner);
    for(auto* Mesh:Meshes) {
        const bool Core=Mesh->ComponentHasTag(W2SurfCoreTag);if(!Core&&!Mesh->ComponentHasTag(W2SurfContextTag))continue;
        Mesh->SetRelativeLocation(FVector(0,0,Core?CoreZCm:ContextZCm));
        if(auto* Material=Cast<UMaterialInstanceDynamic>(Mesh->GetMaterial(0)))Material->SetScalarParameterValue(TEXT("SimulationTime"),float(TimeS));
    }
}
}
