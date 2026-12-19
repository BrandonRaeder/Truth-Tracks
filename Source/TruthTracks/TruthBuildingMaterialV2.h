// Original MIT. Opt-in regional CC0 wall/roof materials (facade_detail/roof_detail.material_v2).
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
class UObject;class UMaterialInstanceDynamic;
namespace truthbuildingv2 {
// Returns a configured MID when Detail carries a valid material_v2 spec and its textures load; else nullptr.
UMaterialInstanceDynamic* Make(UObject* Outer,const TSharedPtr<FJsonObject>& Detail,bool Roof);
// Context ring: per legacy role bucket from scene building_material_v2.context_roles.
UMaterialInstanceDynamic* MakeContext(UObject* Outer,const TSharedPtr<FJsonObject>& Scene,const FString& V1Role,bool Roof);
}
