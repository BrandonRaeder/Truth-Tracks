#include "TruthSimulation.h"
#include "TruthImageryTexture.h"
#include "ContextMesh.h"
#include "TruthMeshPartition.h"
#include "Engine/Texture2D.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
bool ReadHorizonFile(const FString& Relative,const FString& Hash,TArray<uint8>& Bytes) {
    FString Directory=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/horizon/"));FPaths::MakeStandardFilename(Directory);
    FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Relative);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);
    if(!Directory.EndsWith(TEXT("/")))Directory+=TEXT("/");
    const int64 Size=IFileManager::Get().FileSize(*Path);
    if(!Path.StartsWith(Directory)||Size<0||Size>48ll*1024*1024||Hash.Len()!=64||!FFileHelper::LoadFileToArray(Bytes,*Path))return false;
    uint8 Digest[SHA256_DIGEST_LENGTH];
    return SHA256(Bytes.GetData(),Bytes.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash;
}
}

bool ATruthSimulation::BuildDistantHorizon() {
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("distant_horizon"),Spec))return true;
    auto Fail=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_HORIZON_INVALID"));return false;};
    const auto S=*Spec;double Version=0,Lat=0,Lon=0,Origin=0,Radius=0,Join=0;bool Display=false;FString Datum;
    const TSharedPtr<FJsonObject> *Context=nullptr,*ContextMeshes=nullptr,*SourceMeshes=nullptr,*Meshes=nullptr,*Extent=nullptr,*CoreOrigin=nullptr;
    const TArray<TSharedPtr<FJsonValue>>* Bounds=nullptr;
    if(!S->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!S->TryGetBoolField(TEXT("display_only"),Display)||!Display||
       !S->TryGetNumberField(TEXT("latitude"),Lat)||!S->TryGetNumberField(TEXT("longitude"),Lon)||!S->TryGetNumberField(TEXT("origin_altitude_m"),Origin)||
       !FMath::IsNearlyEqual(Lat,Latitude,1e-8)||!FMath::IsNearlyEqual(Lon,Longitude,1e-8)||!FMath::IsNearlyEqual(Origin,WaterOriginM,1e-5)||
       !S->TryGetStringField(TEXT("vertical_datum"),Datum)||Datum!=TEXT("EGM2008 orthometric height (EPSG:3855)")||
       !S->TryGetNumberField(TEXT("radius_m"),Radius)||!FMath::IsFinite(Radius)||Radius<20000||Radius>150000||
       !S->TryGetNumberField(TEXT("join_width_m"),Join)||!FMath::IsFinite(Join)||Join<100||Join>2000||
       !LoadedScene->TryGetObjectField(TEXT("surroundings"),Context)||!(*Context)->TryGetObjectField(TEXT("meshes"),ContextMeshes)||
       !S->TryGetObjectField(TEXT("source_context_mesh_sha256"),SourceMeshes)||!S->TryGetObjectField(TEXT("meshes"),Meshes)||
       !S->TryGetObjectField(TEXT("imagery_extent_m"),Extent)||!S->TryGetArrayField(TEXT("inner_bounds_m"),Bounds)||Bounds->Num()!=4||!ContextWaterMaterial||!ContextImageryTexture||
       !LoadedScene->TryGetObjectField(TEXT("origin"),CoreOrigin))return Fail();
    FString CoreDatum;if(!(*CoreOrigin)->TryGetStringField(TEXT("vertical_datum"),CoreDatum)||CoreDatum!=Datum)return Fail();
    FString ImageHash,SourceImage;
    if(!S->TryGetStringField(TEXT("source_context_imagery_sha256"),SourceImage)||!(*Context)->TryGetStringField(TEXT("imagery_sha256"),ImageHash)||SourceImage!=ImageHash)return Fail();
    for(const TCHAR* Kind:{TEXT("land"),TEXT("water")}) {
        const TSharedPtr<FJsonObject>* Item=nullptr;FString Expected,Actual;
        if(!(*SourceMeshes)->TryGetStringField(Kind,Expected)||!(*ContextMeshes)->TryGetObjectField(Kind,Item)||!(*Item)->TryGetStringField(TEXT("sha256"),Actual)||Expected!=Actual)return Fail();
    }
    double B[4];for(int32 I=0;I<4;++I)if(!(*Bounds)[I]->TryGetNumber(B[I])||!FMath::IsFinite(B[I])||FMath::Abs(B[I])>40000)return Fail();
    if(B[2]<=B[0]||B[3]<=B[1])return Fail();
    double W=0,E=0,N=0,South=0;
    if(!(*Extent)->TryGetNumberField(TEXT("west_m"),W)||!(*Extent)->TryGetNumberField(TEXT("east_m"),E)||!(*Extent)->TryGetNumberField(TEXT("north_m"),N)||!(*Extent)->TryGetNumberField(TEXT("south_m"),South))return Fail();
    for(double V:{W,E,N,South})if(!FMath::IsFinite(V)||FMath::Abs(V)>200000)return Fail();
    if(W>=B[0]||E<=B[2]||South>=B[1]||N<=B[3])return Fail();
    TArray<truthcontext::Mesh> Geometry;
    for(const TCHAR* Kind:{TEXT("land"),TEXT("water")}) {
        const TSharedPtr<FJsonObject>* Item=nullptr;FString Path,Hash;TArray<uint8> Bytes;truthcontext::Mesh Mesh;std::string Error;
        if(!(*Meshes)->TryGetObjectField(Kind,Item)||!(*Item)->TryGetStringField(TEXT("file"),Path)||!(*Item)->TryGetStringField(TEXT("sha256"),Hash)||
           !ReadHorizonFile(Path,Hash,Bytes)||!Mesh.load(Bytes.GetData(),Bytes.Num(),Error,truthcontext::Bounds::Horizon))return Fail();
        if(!Mesh.avoids_rectangle(B[0],B[1],B[2],B[3]))return Fail();
        Geometry.Add(MoveTemp(Mesh));
    }
    FString ImagePath,Hash;TArray<uint8> ImageBytes;
    if(!S->TryGetStringField(TEXT("imagery_file"),ImagePath)||!S->TryGetStringField(TEXT("imagery_sha256"),Hash)||!ReadHorizonFile(ImagePath,Hash,ImageBytes))return Fail();
    auto* Image=TruthImportImagery(TArrayView64<const uint8>(ImageBytes.GetData(),ImageBytes.Num()),TEXT("horizon"));
    if(!Image||Image->GetSizeX()>4096||Image->GetSizeY()>4096)return Fail();
    auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_HorizonTerrain.M_HorizonTerrain"));
    if(!Template)return Fail();
    auto* Material=UMaterialInstanceDynamic::Create(Template,this);Material->SetTextureParameterValue(TEXT("TerrainTexture"),Image);
    Material->SetVectorParameterValue(TEXT("ImageOrigin"),FLinearColor(W*100,-N*100,0,0));
    Material->SetVectorParameterValue(TEXT("ImageSize"),FLinearColor((E-W)*100,(N-South)*100,1,1));
    Material->SetVectorParameterValue(TEXT("JoinBoundsMin"),FLinearColor(B[0]*100,-B[3]*100,0,0));
    Material->SetVectorParameterValue(TEXT("JoinBoundsMax"),FLinearColor(B[2]*100,-B[1]*100,0,0));
    Material->SetScalarParameterValue(TEXT("JoinWidthCm"),Join*100);
    // The existing outer image remains the colour reference at the exact join.
    // BuildSurroundings already validated and retained this texture.
    Material->SetTextureParameterValue(TEXT("JoinTexture"),ContextImageryTexture);
    const auto JoinExtent=(*Context)->GetObjectField(TEXT("imagery_extent_m"));
    Material->SetVectorParameterValue(TEXT("JoinImageOrigin"),FLinearColor(JoinExtent->GetNumberField(TEXT("west_m"))*100,-JoinExtent->GetNumberField(TEXT("north_m"))*100,0,0));
    Material->SetVectorParameterValue(TEXT("JoinImageSize"),FLinearColor((JoinExtent->GetNumberField(TEXT("east_m"))-JoinExtent->GetNumberField(TEXT("west_m")))*100,(JoinExtent->GetNumberField(TEXT("north_m"))-JoinExtent->GetNumberField(TEXT("south_m")))*100,1,1));
    int32 Components=0,Triangles=0;
    for(int32 Kind=0;Kind<Geometry.Num();++Kind) {
        const auto& Mesh=Geometry[Kind];if(Mesh.vertices.empty())continue;
        TArray<FVector> V,Ns;TArray<FVector2D> UV;TArray<FProcMeshTangent> Tangents;TArray<int32> Indices;TArray<FLinearColor> Colors;
        for(const auto& P:Mesh.vertices){V.Add(FVector(P.east,-P.north,P.up)*100);UV.Add(FVector2D(P.east,-P.north));Colors.Add(FLinearColor(0,0,0,1));}
        Ns.Init(FVector::ZeroVector,V.Num());
        for(size_t I=0;I<Mesh.indices.size();I+=3){const int32 A=Mesh.indices[I],B0=Mesh.indices[I+1],C=Mesh.indices[I+2];const FVector Normal=FVector::CrossProduct(V[C]-V[A],V[B0]-V[A]);Ns[A]+=Normal;Ns[B0]+=Normal;Ns[C]+=Normal;Indices.Append({A,B0,C});}
        for(auto& Normal:Ns){Normal=Normal.GetSafeNormal(1e-8,FVector::UpVector);Tangents.Add(FProcMeshTangent(FVector::ForwardVector,false));}
        const auto Partitioned=TruthPartitionMesh(this,RootComponent,V,Indices,Ns,UV,Tangents,false,1000000,&Colors);
        for(auto* Component:Partitioned){SceneComponents.Add(Component);Component->SetCastShadow(false);Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);Component->SetMaterial(0,Kind==1?ContextWaterMaterial.Get():Material);
            if(Kind==1){Component->SetMobility(EComponentMobility::Movable);ContextWaterMeshes.Add(Component);}}
        Components+=Partitioned.Num();Triangles+=Indices.Num()/3;
    }
    UpdateWater(0);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_HORIZON_READY components=%d triangles=%d radius_m=%.1f"),Components,Triangles,Radius);
    return true;
}
