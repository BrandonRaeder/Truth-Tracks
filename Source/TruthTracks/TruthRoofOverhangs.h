// MIT. Roof overhangs v1 (tools/prepare_roof_overhangs_v1.py -> scene key roof_overhangs_v1).
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

namespace truthroofoverhang {
// Extends a prepared pitched roof (triangle soup V/Tri, UE cm, world) past the wall ring along each roof plane by the
// prepared per-edge depth. Eave tops are appended to V/Tri (roof section); fascia + soffit go to FV/FTri (wall-side
// section). Ring = wall ring at the base (UE cm, Z = base), WallTops = wall top heights above the base (cm).
// Returns the number of extended roof edges (0: no record, disabled by -TTNoRoofOverhangs / TT_ROOF_OVERHANGS=0).
int32 Extend(const TSharedPtr<FJsonObject>& Scene,const FString& BuildingId,const TArray<FVector>& Ring,const TArray<double>& WallTops,
             TArray<FVector>& V,TArray<int32>& Tri,TArray<FVector2D>& UV,TArray<FVector>& FV,TArray<int32>& FTri,TArray<FVector2D>& FUV);
}
