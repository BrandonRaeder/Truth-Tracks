// MIT. Satellite-derived seabed under runtime coastal water (see TruthSatelliteSeabed.h).
#include "TruthSatelliteSeabed.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/Texture2D.h"
#include "ImageUtils.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include <openssl/sha.h>

namespace {
bool LoadVerified(const TSharedPtr<FJsonObject>& Spec,const TCHAR* FileKey,const TCHAR* HashKey,int64 MaxBytes,TArray<uint8>& Bytes) {
    FString File,Hash;
    if(!Spec->TryGetStringField(FileKey,File)||!Spec->TryGetStringField(HashKey,Hash))return false;
    if(!File.StartsWith(TEXT("data/rasters/"))||File.Contains(TEXT(".."))||File.Contains(TEXT("\\")))return false;
    const FString Path=FPaths::ProjectDir()/File;
    if(IFileManager::Get().FileSize(*Path)>MaxBytes||!FFileHelper::LoadFileToArray(Bytes,*Path))return false;
    uint8 Digest[SHA256_DIGEST_LENGTH];
    return SHA256(Bytes.GetData(),Bytes.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash;
}
FLinearColor Vec3(const TSharedPtr<FJsonObject>& O,const TCHAR* Key,bool& Ok) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;
    if(!O->TryGetArrayField(Key,A)||A->Num()!=3){Ok=false;return FLinearColor::Black;}
    return FLinearColor(float((*A)[0]->AsNumber()),float((*A)[1]->AsNumber()),float((*A)[2]->AsNumber()),0);
}
}

UProceduralMeshComponent* TruthBuildSatelliteSeabed(UObject* Outer,USceneComponent* Parent,const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject> *Spec=nullptr,*Water=nullptr,*Extent=nullptr,*Column=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("satellite_bathymetry_v1"),Spec))return nullptr;
    auto Invalid=[](const TCHAR* Why)->UProceduralMeshComponent*{UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SATELLITE_SEABED_INVALID %s"),Why);return nullptr;};
    if(Scene->HasField(TEXT("terrain_bathymetry")))return Invalid(TEXT("measured terrain_bathymetry present"));
    if(!Scene->TryGetObjectField(TEXT("water_surfaces"),Water)||!(*Spec)->TryGetObjectField(TEXT("extent_m"),Extent)||!(*Spec)->TryGetObjectField(TEXT("water_column"),Column))
        return Invalid(TEXT("missing water_surfaces/extent/water_column"));
    const auto& Vertices=(*Water)->GetArrayField(TEXT("vertices"));
    const auto& Indices=(*Water)->GetArrayField(TEXT("triangles"));
    if(Vertices.IsEmpty()||Indices.Num()%3||int32((*Spec)->GetNumberField(TEXT("vertex_count")))!=Vertices.Num())return Invalid(TEXT("vertex count mismatch"));
    TArray<uint8> DepthBytes,AlbedoBytes;
    if(!LoadVerified(*Spec,TEXT("depth_file"),TEXT("depth_sha256"),64ll*1024*1024,DepthBytes)||DepthBytes.Num()!=Vertices.Num()*4)return Invalid(TEXT("depth file"));
    if(!LoadVerified(*Spec,TEXT("albedo_file"),TEXT("albedo_sha256"),32ll*1024*1024,AlbedoBytes))return Invalid(TEXT("albedo file"));
    UTexture2D* Albedo=FImageUtils::ImportBufferAsTexture2D(AlbedoBytes);
    if(!Albedo||Albedo->GetSizeX()!=(*Spec)->GetIntegerField(TEXT("albedo_width"))||Albedo->GetSizeY()!=(*Spec)->GetIntegerField(TEXT("albedo_height")))return Invalid(TEXT("albedo size"));
    Albedo->SRGB=true;Albedo->AddressX=TA_Clamp;Albedo->AddressY=TA_Clamp;Albedo->Filter=TF_Trilinear;Albedo->UpdateResource();
    const float* Depth=reinterpret_cast<const float*>(DepthBytes.GetData());
    constexpr float GeometryCapM=6.f;
    TArray<FVector> V;TArray<FVector> N;TArray<FVector2D> UV;TArray<int32> T;TArray<FLinearColor> C;TArray<FVector2D> UV1,Empty;TArray<FProcMeshTangent> Tangents;
    V.Reserve(Vertices.Num());
    for(int32 I=0;I<Vertices.Num();++I) {
        const auto& P=Vertices[I]->AsArray();const float D=Depth[I];
        if(!FMath::IsFinite(D)||D<0||D>500)return Invalid(TEXT("depth value"));
        // The material applies the full water column from the true depth (UV1.x, metres); the mesh
        // itself sits at most GeometryCapM below the surface so the shared water material's own absorption/in-scatter
        // (tuned for bottomless water) does not count the column twice over optically deep water.
        V.Add(FVector(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,(P[2]->AsNumber()-FMath::Min(D,GeometryCapM))*100));
        UV1.Add(FVector2D(D,0));
        UV.Add(FVector2D(P[0]->AsNumber(),-P[1]->AsNumber()));
    }
    // Area-weighted vertex normals (regular 2 m water grid plus exact shoreline vertices); always facing up.
    N.Init(FVector::ZeroVector,V.Num());T.Reserve(Indices.Num());
    for(int32 I=0;I<Indices.Num();I+=3) {
        const int32 A=int32(Indices[I]->AsNumber()),B=int32(Indices[I+1]->AsNumber()),D=int32(Indices[I+2]->AsNumber());
        if(A<0||B<0||D<0||A>=V.Num()||B>=V.Num()||D>=V.Num())return Invalid(TEXT("triangle index"));
        FVector F=FVector::CrossProduct(V[B]-V[A],V[D]-V[A]);if(F.Z<0)F=-F;
        N[A]+=F;N[B]+=F;N[D]+=F;T.Append({A,B,D});
    }
    Tangents.Reserve(V.Num());
    for(FVector& Normal:N) {
        Normal=Normal.GetSafeNormal(UE_SMALL_NUMBER,FVector::UpVector);
        Tangents.Add(FProcMeshTangent((FVector::ForwardVector-Normal*Normal.X).GetSafeNormal(UE_SMALL_NUMBER,FVector::ForwardVector),false));
    }
    auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/SatelliteSeabedV1/M_SatelliteSeabedV1.M_SatelliteSeabedV1"));
    if(!Template)return Invalid(TEXT("material /Game/Materials/SatelliteSeabedV1/M_SatelliteSeabedV1 missing"));
    auto* Material=UMaterialInstanceDynamic::Create(Template,Outer);
    const double W=(*Extent)->GetNumberField(TEXT("west_m")),E=(*Extent)->GetNumberField(TEXT("east_m")),S=(*Extent)->GetNumberField(TEXT("south_m")),No=(*Extent)->GetNumberField(TEXT("north_m"));
    Material->SetTextureParameterValue(TEXT("SeabedAlbedo"),Albedo);
    Material->SetVectorParameterValue(TEXT("SeabedOrigin"),FLinearColor(W*100,-No*100,0,0));
    Material->SetVectorParameterValue(TEXT("SeabedSize"),FLinearColor((E-W)*100,(No-S)*100,1,1));
    Material->SetScalarParameterValue(TEXT("WaterLevelCm"),(*Spec)->GetNumberField(TEXT("water_level_local_m"))*100);
    bool Ok=true;
    Material->SetVectorParameterValue(TEXT("WaterAttenuationPerM"),Vec3(*Column,TEXT("attenuation_per_m"),Ok));
    Material->SetVectorParameterValue(TEXT("WaterBodyAlbedo"),Vec3(*Column,TEXT("body_albedo_linear"),Ok));
    Material->SetScalarParameterValue(TEXT("WaterSunPath"),(*Column)->GetNumberField(TEXT("sun_path")));
    if(!Ok)return Invalid(TEXT("water_column vectors"));
    auto* Mesh=NewObject<UProceduralMeshComponent>(Outer);
    Mesh->SetMobility(EComponentMobility::Movable);Mesh->SetupAttachment(Parent);Mesh->RegisterComponent();
    Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);Mesh->SetCastShadow(false);
    Mesh->CreateMeshSection_LinearColor(0,V,T,N,UV,UV1,Empty,Empty,C,Tangents,false);
    Mesh->SetMaterial(0,Material);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SATELLITE_SEABED vertices=%d triangles=%d status=%s"),V.Num(),T.Num()/3,*(*Spec)->GetStringField(TEXT("status")));
    return Mesh;
}
