// Original MIT. Removed-object re-population (scene key removed_objects_3d_v1, prepared by tools/place_removed_objects_v1.py;
// docs/IMAGERY_DEGHOST_V1.md): static, labelled 3D vehicles / aircraft / boats / rail cars at the positions of the objects
// that imagery de-ghosting removed from the ground photo. Instanced per (mesh, label class, paint); each component is
// tagged tt_label:<class> (labels_v1 gives every placed object a stable id static_<n> by footprint). Meshes must come
// from /Game/Vehicles/ or /Game/RollingStockV1/. Disabled by -TTNoRemovedObjects or env TT_PLACE_REMOVED=0.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

class AActor;
class USceneComponent;
class UActorComponent;

TArray<UActorComponent*> TruthBuildRemovedObjects(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
                                                  TFunctionRef<double(double,double)> Ground);
