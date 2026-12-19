// Original MIT. Building typology v1 (opt-in facade_detail.typology_v1 from tools/prepare_building_typology_v1.py):
// reflective interior-mapped glazing, coloured curtain mullions, rooftop penthouses/crowns and storefront awnings.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
class AActor;class UActorComponent;class UHierarchicalInstancedStaticMeshComponent;
namespace truthtypology {
struct FSpec {
    bool bGlazing=false;
    float Glass[12]={};          // M_GlazingV1 per-instance custom data (8/9 = pane size, set per pane)
    float Mullion[6]={};         // M_SolidV1 custom data for curtain frames
    double ReflectiveMinZ=0;     // metres above the wall base; lower openings keep thin glass + modelled rooms
};
using FGroups=TMap<FString,TObjectPtr<UHierarchicalInstancedStaticMeshComponent>>;
// True when typology_v1 is present and valid; bGlazing only when it carries a glazing block.
bool Read(const TSharedPtr<FJsonObject>& FacadeDetail,FSpec& Out);
// One reflective pane (+ coloured frame for curtain walls). Returns false when masters are missing (caller keeps legacy).
bool AddGlazing(AActor* Owner,FGroups& Groups,TArray<TObjectPtr<UActorComponent>>& Components,const FSpec& Spec,bool bCurtain,const FVector& Position,const FQuat& Rotation,double WidthM,double HeightM);
// typology_v1.modules boxes (penthouse, crown, awning); BaseZ in cm. Returns the number of instances added.
int32 AddModules(AActor* Owner,FGroups& Groups,TArray<TObjectPtr<UActorComponent>>& Components,const TSharedPtr<FJsonObject>& FacadeDetail,double BaseZ);
}
