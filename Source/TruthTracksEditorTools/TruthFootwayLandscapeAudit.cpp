// Original MIT. Actual editor mip0 data, not a regenerated expected-height proof.
#include "TruthFootwayLandscapeAudit.h"
#include "Landscape.h"
#include "LandscapeComponent.h"
#include "LandscapeDataAccess.h"
#include "LandscapeLayerInfoObject.h"
#include "Engine/Texture2D.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"

namespace {
TArray<TSharedPtr<FJsonValue>> FootVec(const FVector& P){return {MakeShared<FJsonValueNumber>(P.X),MakeShared<FJsonValueNumber>(P.Y),MakeShared<FJsonValueNumber>(P.Z)};}
bool FootSaveRaw(const FString& File,const void* P,int64 N){if(N<=0||N>17*1024*1024)return false;TArray<uint8> B;B.SetNumUninitialized(int32(N));FMemory::Memcpy(B.GetData(),P,N);return FFileHelper::SaveArrayToFile(B,*File);}
}

bool UTruthFootwayLandscapeAudit::SaveNativeFootwayAudit(AActor* Actor,const FString& FreshDirectory) {
    auto* L=Cast<ALandscape>(Actor);const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),Folder=FPaths::ConvertRelativePathToFull(FreshDirectory);
    if(!L||L->IsNaniteEnabled()||!L->ActorHasTag(TEXT("TruthTracksNativeTerrain"))||!FPaths::IsUnderDirectory(Folder,Root)||IFileManager::Get().DirectoryExists(*Folder)||
       !L->GetActorRotation().IsNearlyZero(1e-8)||L->LandscapeComponents.IsEmpty()||L->LandscapeComponents.Num()>1024)return false;
    // This adapter deliberately admits only the actual one-subsection square
    // topology authored by CreateNativeLandscape, no XY-offset/streaming proxy.
    int32 MaxX=0,MaxY=0;TSet<FIntPoint> Sections;
    for(ULandscapeComponent* C:L->LandscapeComponents){if(!C||C->ComponentSizeQuads!=63||C->SubsectionSizeQuads!=63||C->NumSubsections!=1||!C->GetHeightmap())return false;
        PRAGMA_DISABLE_DEPRECATION_WARNINGS
        if(C->XYOffsetmapTexture_DEPRECATED)return false;
        PRAGMA_ENABLE_DEPRECATION_WARNINGS
        const FIntPoint S=C->GetSectionBase();if(S.X<0||S.Y<0||S.X%63||S.Y%63||Sections.Contains(S))return false;Sections.Add(S);MaxX=FMath::Max(MaxX,S.X+63);MaxY=FMath::Max(MaxY,S.Y+63);}
    if(MaxX!=MaxY||MaxX<63||MaxX>2016||L->LandscapeComponents.Num()!=(MaxX/63)*(MaxY/63))return false;
    const int32 W=MaxX+1,H=MaxY+1;TArray<uint16> Heights;Heights.SetNumZeroed(W*H);TArray<uint8> Visibility,Seen;Visibility.SetNumZeroed(W*H);Seen.SetNumZeroed(W*H);TArray<float> Cm;Cm.SetNumZeroed(W*H);
    const FVector Origin=L->GetActorLocation(),Scale=L->GetActorScale3D();if(Scale.X<=0||Scale.Y<=0||Scale.Z<=0||Origin.Z!=0)return false;
    TArray<TSharedPtr<FJsonValue>> Rows;TSet<FString> Packages;Packages.Add(L->GetOutermost()->GetName());double MaxWorldErrorCm=0;int32 Hidden=0;
    TArray<ULandscapeComponent*> Ordered;for(ULandscapeComponent* C:L->LandscapeComponents)Ordered.Add(C);
    Ordered.Sort([](const ULandscapeComponent& A,const ULandscapeComponent& B){const auto X=A.GetSectionBase(),Y=B.GetSectionBase();return X.Y==Y.Y?X.X<Y.X:X.Y<Y.Y;});
    for(auto* C:Ordered){FLandscapeComponentDataInterface D(C,0,false);if(!D.GetRawHeightData())return false;
        bool HasVisibility=false;for(const auto& Allocation:C->GetWeightmapLayerAllocations(false))if(Allocation.LayerInfo==ALandscapeProxy::VisibilityLayer)HasVisibility=true;
        TArray<uint8> V;if(HasVisibility&&(!D.GetWeightmapTextureData(ALandscapeProxy::VisibilityLayer,V,false,true)||V.Num()!=64*64))return false;
        auto R=MakeShared<FJsonObject>();const auto S=C->GetSectionBase();R->SetNumberField(TEXT("section_x"),S.X);R->SetNumberField(TEXT("section_y"),S.Y);R->SetNumberField(TEXT("quads"),63);R->SetStringField(TEXT("heightmap"),C->GetHeightmap()->GetPathName());R->SetArrayField(TEXT("world_location_cm"),FootVec(C->GetComponentLocation()));R->SetArrayField(TEXT("world_scale"),FootVec(C->GetComponentScale()));R->SetBoolField(TEXT("visibility_allocated"),HasVisibility);
        Packages.Add(C->GetHeightmap()->GetOutermost()->GetName());TArray<TSharedPtr<FJsonValue>> Textures;for(UTexture2D* T:C->GetWeightmapTextures(false)){if(!T)return false;Textures.Add(MakeShared<FJsonValueString>(T->GetPathName()));Packages.Add(T->GetOutermost()->GetName());}R->SetArrayField(TEXT("weightmaps"),Textures);Rows.Add(MakeShared<FJsonValueObject>(R));
        for(int32 Y=0;Y<64;++Y)for(int32 X=0;X<64;++X){const int32 I=(S.Y+Y)*W+S.X+X;const uint16 Encoded=D.GetHeight(X,Y);const uint8 Vis=HasVisibility?V[Y*64+X]:0;const FVector P=D.GetWorldVertex(X,Y),Expected=Origin+Scale*FVector(S.X+X,S.Y+Y,(int32(Encoded)-32768)/128.);
            MaxWorldErrorCm=FMath::Max(MaxWorldErrorCm,(P-Expected).GetAbsMax());if(MaxWorldErrorCm>1e-4)return false;
            if(Seen[I]&&(Heights[I]!=Encoded||Visibility[I]!=Vis||Cm[I]!=float(P.Z)))return false;Seen[I]=1;Heights[I]=Encoded;Visibility[I]=Vis;Cm[I]=float(P.Z);}
    }
    for(int32 I=0;I<Seen.Num();++I){if(!Seen[I])return false;Hidden+=Visibility[I]>0;}
    auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("schema_version"),1);Proof->SetStringField(TEXT("model"),TEXT("native_landscape_mip0_footway_support_v1"));Proof->SetBoolField(TEXT("actual_mip0_readback"),true);Proof->SetNumberField(TEXT("width"),W);Proof->SetNumberField(TEXT("height"),H);Proof->SetNumberField(TEXT("max_world_vertex_error_cm"),MaxWorldErrorCm);Proof->SetNumberField(TEXT("hidden_nodes"),Hidden);Proof->SetArrayField(TEXT("origin_cm"),FootVec(Origin));Proof->SetArrayField(TEXT("scale"),FootVec(Scale));Proof->SetArrayField(TEXT("components"),Rows);
    TArray<FString> Sorted=Packages.Array();Sorted.Sort();TArray<TSharedPtr<FJsonValue>> PackageRows;for(const auto& P:Sorted)PackageRows.Add(MakeShared<FJsonValueString>(P));Proof->SetArrayField(TEXT("package_names"),PackageRows);
    Proof->SetBoolField(TEXT("non_nanite"),true);Proof->SetStringField(TEXT("scope"),TEXT("Saved editor mip0 source heights/visibility and component transforms. Package hashes are added after save. Not a GPU per-pixel depth readback or cooked/Pak proof."));
    FString Json;auto Writer=TJsonWriterFactory<>::Create(&Json);if(!FJsonSerializer::Serialize(Proof,Writer)||!IFileManager::Get().MakeDirectory(*Folder,true))return false;
    return FootSaveRaw(Folder/TEXT("height_u16.bin"),Heights.GetData(),Heights.Num()*sizeof(uint16))&&FootSaveRaw(Folder/TEXT("grid_f32_cm.bin"),Cm.GetData(),Cm.Num()*sizeof(float))&&FootSaveRaw(Folder/TEXT("visibility_u8.bin"),Visibility.GetData(),Visibility.Num())&&FFileHelper::SaveStringToFile(Json,*(Folder/TEXT("readback.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
