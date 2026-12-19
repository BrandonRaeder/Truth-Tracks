// Original MIT. Opaque vegetation v3 (scene key vegetation_opaque_v3, tools/prepare_veg_opaque_v3.py): render-mesh remap
// from a validated legacy alpha-card mesh to its opaque cut copy (tools/opaque_cutout_v3.py + author_veg_opaque_v3.py).
// The copy shares the legacy mesh's local space, so callers keep validating and placing with the legacy mesh (catalog
// heights, bounds, embed) and only render the remapped one. Absent key / missing or non-Nanite asset -> legacy mesh.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "Engine/StaticMesh.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

namespace TruthOpaqueVegV3 {
inline UStaticMesh* RenderMesh(const TSharedPtr<FJsonObject>& Scene,UStaticMesh* Legacy) {
    const TSharedPtr<FJsonObject>* Spec=nullptr;const TSharedPtr<FJsonObject>* Remap=nullptr;FString Path;
    if(!Legacy||!Scene||FParse::Param(FCommandLine::Get(),TEXT("TTOpaqueVegV3Off"))||!Scene->TryGetObjectField(TEXT("vegetation_opaque_v3"),Spec)||
       !(*Spec)->TryGetObjectField(TEXT("remap"),Remap)||!(*Remap)->TryGetStringField(Legacy->GetPathName(),Path))return Legacy;
    UStaticMesh* Mesh=LoadObject<UStaticMesh>(nullptr,*Path);
    if(!Mesh||!Mesh->HasValidNaniteData()){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_OPAQUE_VEG_V3_MISSING %s"),*Path);return Legacy;}
    return Mesh;
}
}
