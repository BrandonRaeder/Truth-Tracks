// MIT. Street ground v1 (scene key street_ground_v1, tools/prepare_street_ground_v1.py): kerbs, drop kerbs, gutters,
// regional sidewalk paving, OSM carriageway surfaces and asphalt-to-verge shoulders, drawn from hash-bound layer meshes.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

class AActor;class USceneComponent;class UProceduralMeshComponent;class UMaterialInterface;

struct FTruthStreetGroundLayer {
    FString Kind,Class;
    TArray<FVector> V;TArray<FVector2D> UV,UV1;TArray<FLinearColor> C;TArray<int32> Tri;
    UMaterialInterface* Master=nullptr;TSharedPtr<FJsonObject> Material;
    bool bShadow=true,bCollision=false;
};

struct FTruthStreetGround {
    TArray<FTruthStreetGroundLayer> Layers;
    bool bReplaceSidewalk=false;       // replaces: ["sidewalk","curbs"] (absent when the scene has no sidewalk mesh)
    TMap<FString,TSet<int32>> Hide;    // asphalt / markings / markings_white / wear:<layer> triangle indices not drawn
    const TSet<int32>* Hidden(const FString& Mesh) const {return Hide.Find(Mesh);}
};

// Loads and validates the whole layer set (paths, sha256, sizes, indices, masters). Null when the key is absent, disabled
// (-TTNoStreetGround / TT_STREET_GROUND=0) or anything is invalid: road_surfaces sidewalk + curbs are then drawn as before.
TSharedPtr<FTruthStreetGround> TruthLoadStreetGround(const TSharedPtr<FJsonObject>& Scene);
// Removes hidden triangles (by original triangle index) from an index list.
// The hide lists index the scene's own triangle order. Source (optional, non-empty): scene triangle index of each triangle
// in Tri when an earlier filter already removed some (TruthInfraFilterRoad); without it Tri must still be the scene order.
void TruthStreetGroundFilter(const FTruthStreetGround* Ground,const FString& Mesh,TArray<int32>& Tri,const TArray<int32>* Source=nullptr);
TArray<UProceduralMeshComponent*> TruthBuildStreetGround(AActor* Owner,USceneComponent* Root,const FTruthStreetGround& Ground);
