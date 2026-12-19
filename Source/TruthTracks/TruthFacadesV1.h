// Original MIT. Facades v1 (scene key facades_v1 from tools/prepare_facades_v1.py; docs/FACADES_V1.md): recessed punched
// windows (wall reveals, frames with mullions / transoms / sashes, interior-mapped reflective panes with curtains, blinds and
// muntins), sills / lintels / surrounds, recessed doors, storefront frames and stall risers, and attached pieces (cornices,
// string courses, balconies, AC units, downpipes, gutters, fire escapes, grilles, entrance canopies, rooftop housings, water
// tanks, solar heaters, chimneys, dishes, antennas). Meshes / materials: /Game/Buildings/FacadesV1 (tools/author_facades_v1.py).
// -TTNoFacadesV1 or env TT_FACADES_V1=0 disables (legacy kit unchanged).
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

class AActor;
class UActorComponent;
class UHierarchicalInstancedStaticMeshComponent;
class UMaterialInterface;
class UMaterialInstanceDynamic;

namespace truthfacadesv1 {
using FGroups=TMap<FString,TObjectPtr<UHierarchicalInstancedStaticMeshComponent>>;
using FComponents=TArray<TObjectPtr<UActorComponent>>;

struct FSpec {
    double RecessCm=15;int32 FrameKind=1;float Frame[3]={.7f,.7f,.68f};
    int32 SillKind=0;double SillProjCm=0,SillHCm=0;int32 HeadKind=0;double HeadHCm=0;float Trim[3]={.5f,.47f,.4f};float TrimWeather=.3f;
    float Glass[16]={};int32 KindUpper=0,KindGround=0;
    double DoorRecessCm=20,ShopRecessCm=12;float Riser[3]={.1f,.1f,.1f};float ShopFrame[3]={.03f,.03f,.03f};
    const TArray<TSharedPtr<FJsonValue>>* Items=nullptr;
    // facades v2 wall record (M_WallV3): measured module tile (0 = keep), saturation, seed, weathering, streak share
    bool bWall=false;double TileM=0;float Sat=.8f,WallSeed=.5f,Grime=.3f,Splash=.4f,Efflor=0,Bio=0,NormalK=.8f,StreakP=0,WallTopM=10;double PlinthTileM=0;
};

bool Enabled();
// Spec of a facade record (building or building:part id) of this scene; false when absent, disabled, invalid or stale
// (the facade's opening counts per edge changed since tools/prepare_facades_v1.py ran).
bool Find(const TSharedPtr<FJsonObject>& Scene,const FString& Id,const TArray<TSharedPtr<FJsonValue>>& Edges,FSpec& Out);
// Punched window: frame + pane at the bottom of the reveal (Position = opening bottom-left on the wall plane, Out = outward
// unit vector, cm), sill and head trim. FloorHeightM decides ground-floor rooms.
void AddWindow(AActor* Owner,FGroups& Groups,FComponents& Components,const FSpec& S,const FVector& Position,const FQuat& Rotation,const FVector& Out,
               double WidthM,double HeightM,double Z0M,double FloorHeightM);
// Storefront: aluminium frame (1-3 lights + transom) at the reveal bottom, metal sill and a stall riser below the glass.
void AddStorefront(AActor* Owner,FGroups& Groups,FComponents& Components,const FSpec& S,const FVector& Position,const FQuat& Rotation,const FVector& Out,
                   double WidthM,double HeightM,double Z0M);
// Facades v2: wall MID on M_WallV3 that takes the scan textures / colour of the regional M_WallV2 instance Source and
// applies the record's module scale, saturation and weathering; nullptr when Source is not a regional wall or no record.
UMaterialInstanceDynamic* WallMaterial(AActor* Owner,UMaterialInterface* Source,const FSpec& S);
// Attached pieces (facades_v1 items); BaseZ = wall base (cm). Returns the number of instances added.
int32 AddItems(AActor* Owner,FGroups& Groups,FComponents& Components,const FSpec& S,double BaseZ);
// Shop-sign atlas cell (M_SF_Glyph v3, tools/shop_signs_v1.py) for a street-furniture fascia / blade item: the building's
// word from facades_v1.signs (OSM shop / amenity, country script) when present, else the v1 cell remapped to v3.
float SignCell(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Item,float V1Cell);
// Scene summary for the run log / audit.
void Summary(int32& Records,int32& Stale,int32& Items);
}
