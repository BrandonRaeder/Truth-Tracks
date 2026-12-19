// MIT. Inland water v4: photoreal lakes/rivers with M_InlandWaterV4 (tools/author_inland_water_v4.py) and the optional
// scene key `inland_water_v4` (tools/prepare_inland_water_v4.py: imagery+climate water optics, river flow fields from the
// inland_water_v3 flow lines, emergent reeds). Natively: an inland water level grid (core 2 m, context ring coarser) built
// from every rendered inland water surface, used for a per-pixel upwind fetch field (fetch-limited, sheltered-shore wind
// waves) and to keep vegetation off submerged ground (lowered v3 banks / beds, context-ring lakes). Display only.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

class AActor;
class UActorComponent;
class USceneComponent;
class UMaterialInterface;
class UMaterialInstanceDynamic;

namespace truthinland4 {
// V4 water material when enabled and authored (nullptr: callers keep M_InlandWater).
UMaterialInterface* Template();
// Reset per scene build; reads `inland_water_v4` (validated per file when used).
void Begin(const TSharedPtr<FJsonObject>& Scene);
// One rendered water surface, ENU metres (x east, y north, z up), triangle list. Context = context-ring lake;
// Standing = lake / pond (not a flowing river surface).
void AddSurface(const TArray<FVector>& EnuVertices,const TArray<int32>& Triangles,bool bContext,bool bStanding);
// Shore fade of a water vertex, raised to 1 within 4 m of the core terrain edge: a body clipped at the core/context seam
// has no shore there (no damping, foam line or calm water along the seam).
float SeamFade(double East,double North,float Fade);
// Per-vertex river flow (UV1 = UE-frame velocity m/s) and turbulence/depth (UV2) for a v3 surface; false = none (zeros).
bool SurfaceFlow(const FString& SurfaceId,const FString& MeshSha256,int32 VertexCount,TArray<FVector2D>& UV1,TArray<FVector2D>& UV2);
// Register a water material instance (optics override from the v4 layer, fetch field binding at ApplyWind).
void Register(UMaterialInstanceDynamic* Material,const FString& Id,bool bContext);
// After all surfaces: build grids, reeds; then apply wind.
// bBedSediment: the 1 m wet-sediment overlay for legacy ground materials (GroundClassV3 colours the bed itself, smoothly).
void Finish(AActor* Owner,USceneComponent* Parent,TArray<TObjectPtr<UActorComponent>>& Components,double WindMps,double WindFromDeg,bool bBedSediment=true);
void ApplyWind(double WindMps,double WindFromDeg);
// True when the ground (UE cm, X east / Y south) lies more than 5 cm below a rendered inland water surface.
bool Submerged(double XCm,double YCm,double GroundCm);
// Drop triangles (UE cm) whose centroid lies on rendered inland water less than ClearanceM above its surface: mapped
// winter ice roads / fords would otherwise float as paved strips on open water. Bridges (higher) are kept. Returns the
// number of dropped triangles.
int32 DropTrianglesOnWater(const TArray<FVector>& V,TArray<int32>& Triangles,double ClearanceM=.3);
}
