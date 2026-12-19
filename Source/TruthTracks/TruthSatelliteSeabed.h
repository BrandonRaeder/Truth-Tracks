#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

class UProceduralMeshComponent;
class USceneComponent;

// Opt-in satellite-derived seabed (scene key `satellite_bathymetry_v1`, tools/prepare_satellite_bathymetry_v1.py):
// an opaque display-only mesh under the runtime coastal water, sharing the water mesh's XY vertices/triangles,
// lowered by the per-vertex estimated depth and shaded by M_SatelliteSeabedV1 (bottom albedo + water column).
// Returns nullptr when the key is absent or invalid (invalid data logs TRUTHTRACKS_SATELLITE_SEABED_INVALID).
UProceduralMeshComponent* TruthBuildSatelliteSeabed(UObject* Outer,USceneComponent* Parent,const TSharedPtr<FJsonObject>& Scene);
