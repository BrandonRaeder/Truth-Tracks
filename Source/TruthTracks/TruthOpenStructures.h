#pragma once
// MIT. Building structures v1 (tools/building_structures_v1.py):
//  * open_structure_v1: OSM building=roof / carport / canopy / open shelters drawn as a roof slab on posts (no walls).
//  * floating_v1: houseboats / floating homes (placement_v5.water_v5) on a pontoon hull + timber deck instead of a
//    foundation skirt down to the lake bed.
//  * shadow proxies: large procedural building meshes cast their virtual shadow through hidden, partitioned copies so no
//    single non-Nanite primitive covers many VSM pages (non-Nanite page-marking job queue stays within budget).
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

class UProceduralMeshComponent;
class USceneComponent;
class UMaterialInterface;
class UActorComponent;

namespace truthstructures {

struct FOpenSpec {
    bool bValid = false;
    TArray<FVector2D> PostsCm;   // UE XY (cm)
    double PostCm = 16, SlabCm = 20;
    FString Material = TEXT("steel");
};
bool ReadOpen(const TSharedPtr<FJsonObject>& Building, FOpenSpec& Out);

struct FFloatSpec {
    bool bValid = false;
    TArray<FVector2D> DeckCm;    // UE XY (cm), CCW in ENU
    TArray<int32> Triangles;
    double DeckThicknessCm = 25, HullBottomCm = 0;
};
bool ReadFloating(const TSharedPtr<FJsonObject>& Building, FFloatSpec& Out);

// Posts as boxes from the ground (Ground(xCm, yCm) in UE cm) to UnderZ; section `Section` of Mesh.
void BuildPosts(UObject* Outer, UProceduralMeshComponent* Mesh, int32 Section, const FOpenSpec& Spec, double UnderZ,
                TFunctionRef<double(double, double)> Ground);
// Deck slab (top at DeckTopZ) + pontoon hull down to Spec.HullBottomCm; sections Section (deck) and Section + 1 (hull).
void BuildFloating(UObject* Outer, UProceduralMeshComponent* Mesh, int32 Section, const FFloatSpec& Spec, double DeckTopZ);

// Hidden shadow-only partitioned copy of a large procedural mesh (XY bounds > MinExtentCm); the source stops casting.
int32 AddShadowProxies(UObject* Outer, USceneComponent* Root, UProceduralMeshComponent* Mesh, TArray<TObjectPtr<UActorComponent>>& Owned,
                       double CellCm = 1600, double MinExtentCm = 3200);

}
