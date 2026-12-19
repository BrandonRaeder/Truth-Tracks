// Original MIT. Port v1 (scene key port_v1, prepared by tools/prepare_port_v1.py; docs/PORT_V1.md): container stack yards,
// ship-to-shore gantry cranes (working / raised pose), RTG / RMG / straddle-carrier yard cranes, yard light masts and ships
// docked at the berths. The scene record is the whole contract (industrial-v1 part layout); this file only supports the
// objects (ground / each part on the ground / water level with tide follow) and instances them per (mesh, label class).
// -TTNoPorts or env TT_PORTS=0 disables.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

class AActor;
class USceneComponent;
class UActorComponent;

// True when port_v1 is present and enabled.
bool TruthPortsEnabled(const TSharedPtr<FJsonObject>& Scene);

// industrial_v1 object ids that port_v1 draws instead (cranes / container blocks inside a port terminal).
TSet<FString> TruthPortsSuppressedIndustrial(const TSharedPtr<FJsonObject>& Scene);

// Builds port_v1. Ships ("abs" support with tide_follow) are tagged TruthTracksFloating so they ride the live tide offset
// applied in ATruthSimulation::UpdateWater.
TArray<UActorComponent*> TruthBuildPorts(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
                                         TFunctionRef<double(double,double)> Ground);
