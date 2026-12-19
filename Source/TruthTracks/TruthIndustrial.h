// Original MIT. Industrial v1 (scene key industrial_v1, prepared by tools/prepare_industrial_v1.py; docs/INDUSTRIAL_V1.md):
// tanks / silos / chimneys / cooling + water towers, substations and solar arrays, fuel stations, parking stall markings
// and lot lights, pipelines / conveyors, port + tower cranes, container blocks, loading docks with trailers, sawtooth and
// barrel roofs, roof fans, greenhouses and industrial yard dressing. Instanced per (mesh, label class) from /Game/IndustrialV1
// (7 custom floats: main rgb, trim rgb, weathering). -TTNoIndustrial or env TT_INDUSTRIAL=0 disables (replaced buildings
// then keep their generic prisms).
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

class AActor;
class USceneComponent;
class UActorComponent;
class UProceduralMeshComponent;
class UHierarchicalInstancedStaticMeshComponent;

// Building record ids that industrial_v1 replaces with dedicated geometry (tanks, silos, chimneys, greenhouses...):
// the building loop skips them. Empty when industrial v1 is absent or disabled.
TSet<FString> TruthIndustrialReplacedBuildings(const TSharedPtr<FJsonObject>& Scene);

// Builds industrial_v1 after the buildings (building-supported objects take the rendered wall base of their building's
// procedural mesh) and before FinishFacadeInstances (roof overrides remove rooftop modules from the facade groups).
TArray<UActorComponent*> TruthBuildIndustrial(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
                                              TFunctionRef<double(double,double)> Ground,TFunctionRef<double(double,double)> Terrain,
                                              const TMap<FString,TObjectPtr<UProceduralMeshComponent>>& BuildingMeshes,
                                              TMap<FString,TObjectPtr<UHierarchicalInstancedStaticMeshComponent>>& FacadeGroups);
