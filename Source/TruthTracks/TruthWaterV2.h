// MIT. Water v2 (scene key `water_v2`, tools/prepare_water_v2.py): context-ring ocean overrides, context satellite
// seabed and deterministic surf-foam overlays. Display only; every file is sha256-checked under data/rasters/water_v2/.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "ContextMesh.h"

class AActor;
class UActorComponent;
class UObject;
class USceneComponent;
class UProceduralMeshComponent;

namespace truthwater2 {
struct FContextOverride {
    TMap<FString,truthcontext::Mesh> Meshes; // "land"/"water" replacements (repaired marine partition)
    bool bSeabed=false;                       // context satellite seabed present
};
// True when `water_v2.context` exists, matches the loaded surroundings meshes and all override files verify.
// False (with an error log when the key is present but invalid) otherwise: callers keep the stored surroundings.
bool ReadContext(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Surroundings,FContextOverride& Out);
// Opaque seabed under the context water (M_SatelliteSeabedV1, true depth in UV1). nullptr when absent/invalid.
UProceduralMeshComponent* BuildContextSeabed(UObject* Outer,USceneComponent* Parent,const TSharedPtr<FJsonObject>& Scene);
// Surf-foam overlay for `which` = "core" or "context". Components are tagged and appended to Components.
void BuildSurf(AActor* Owner,USceneComponent* Parent,const TSharedPtr<FJsonObject>& Scene,const TCHAR* Which,TArray<TObjectPtr<UActorComponent>>& Components);
// Explicit simulation clock + the water meshes' tide offsets (relative Z, cm).
void UpdateSurf(AActor* Owner,double TimeS,double CoreZCm,double ContextZCm);
}
