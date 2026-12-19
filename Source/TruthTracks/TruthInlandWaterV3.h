// MIT. Inland water v3 (scene key `inland_water_v3`, tools/prepare_inland_water_v3.py): shaped runtime-terrain banks,
// sloped river surfaces (replacing v2 planar terraces), context-ring lakes and shore sedge. Display only; every file is
// sha256-checked under data/rasters/inland_water_v3/ and the layer is bound to the rendered terrain heights.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "ProceduralMeshComponent.h"

class AActor;
class UActorComponent;
class USceneComponent;

namespace truthinland3 {
// Runtime terrain banks. Reset() at the start of every terrain build; Load() validates the layer against the loaded
// terrain (rendered heights sha) and keeps the patched quads; IsPatched() lets the terrain loop skip their two
// triangles; Append() adds the sub-grid geometry (Holes gets one false entry per new vertex).
void Reset();
bool Load(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Terrain);
bool IsPatched(int32 Quad);
void Append(const TSharedPtr<FJsonObject>& Terrain,TArray<FVector>& V,TArray<FVector>& N,TArray<FVector2D>& UV,
            TArray<FProcMeshTangent>& Tangents,TArray<int32>& Tri,TBitArray<>& Holes);
// Shaped ground height (cm) at a world point inside a patched quad; returns Fallback elsewhere.
double Height(double EastCm,double SouthCm,double Fallback);
// Water surfaces (sloped rivers, context lakes) and shore sedge. Returns the replaced v2 body ids (hide them) when the
// layer is valid; an empty set otherwise.
TSet<FString> Build(AActor* Owner,USceneComponent* Parent,const TSharedPtr<FJsonObject>& Scene,TArray<TObjectPtr<UActorComponent>>& Components,
                    double WindMps,double WindFromDeg);
void ApplyWind(AActor* Owner,double WindMps,double WindFromDeg);
void Update(AActor* Owner,double TimeS,double PreviousTimeS);
}
