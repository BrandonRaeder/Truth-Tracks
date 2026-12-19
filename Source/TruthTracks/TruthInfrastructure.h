// MIT. Infrastructure v1 (scene key infrastructure_v1, tools/prepare_infrastructure_v1.py; docs/INFRASTRUCTURE_V1.md):
// bridges, railways, power lines, piers, dams, turbines, masts, lighthouses, cranes, tunnel portals, aerialways, cliffs.
// One hash-bound TIF1 binary: Nanite kit instances (HISM per part x role x class, 8 custom floats: linear rgb, roughness,
// metallic, emissive, grime, structure id), procedural layers (decks, road tops on decks, ballast, embankments, dams ...),
// road_surfaces triangles replaced by decks, deck centrelines (lane path height remap + ContactRoad) and building records
// taken over by bridge supports. -TTNoInfrastructure or env TT_INFRASTRUCTURE=0 disables everything (scene as before).
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "TrafficCore.h"
#include <vector>

class AActor;class USceneComponent;class UMaterialInterface;class UActorComponent;

struct FTruthInfraDeck {int32 Gid=0;double HalfWidth=0;TArray<FVector> P;};   // P: ENU metres (absolute z)

struct FTruthInfrastructure {
    FString Sha;TArray<uint8> Bytes;
    int64 GroupsOffset=0,LayersOffset=0;int32 NumGroups=0,NumLayers=0;
    TMap<FString,TSet<int32>> Hide;TMap<FString,int32> SectionTriangles;
    TArray<FTruthInfraDeck> Decks;TSet<FString> SkipBuildings;
    TArray<FString> Roles,Classes;TMap<FString,FString> PartPaths;TArray<FString> PartNames;
    TMap<FIntPoint,TArray<FIntPoint>> DeckGrid;   // 20 m cells -> (deck, segment)
    // v2: trains (prepared deterministic replay), level crossings, wind turbines
    // v3 (rolling stock v1, tools/rolling_stock_v1.py): attachment modes 0 rigid in the car frame, 1 truck (own arc length on
    // the route), 2 wheelset (truck + spin about the axle = arc length / radius); custom data 20 floats (M_RS_Master layout).
    struct FAttach {int32 Part=0;uint8 Mode=0;FVector P=FVector::ZeroVector;FQuat Q=FQuat::Identity;FVector S=FVector::OneVector;double Radius=0;TArray<float> Cd;};
    struct FCar {int32 Part=0;double Length=20;FLinearColor Color;double BogieHalf=0;uint32 Flags=0;TArray<float> Cd;TArray<FAttach> Att;};
    struct FTrain {FString Id;int32 Route=0;TArray<FCar> Cars;int64 SvOffset=0;double ConsistM=0;};
    struct FGate {FVector Pivot,Down;double Length=4;};
    struct FCrossing {TArray<FGate> Gates;TArray<FVector> Lamps;TArray<FVector2D> Closures;};
    struct FTurbine {FVector Top;double K=1,D=100,Phase=0;FLinearColor Color;};
    double TrainDt=.1,TrainT0=0;int32 TrainTicks=0;int32 Version=1;
    TArray<TArray<FVector>> Routes;TArray<TArray<double>> RouteS;TArray<FTrain> Trains;TArray<FCrossing> Crossings;TArray<FTurbine> Turbines;
};

// Cached load + validation of the scene's infrastructure_v1 binary (null when absent, disabled or invalid).
TSharedPtr<const FTruthInfrastructure> TruthInfrastructure(const TSharedPtr<FJsonObject>& Scene);
// Removes road_surfaces triangles that a bridge deck replaces (Section = asphalt / sidewalk / markings / curbs / markings_white).
// KeptSource (optional): the scene triangle index of every triangle left in Tri, filled only when triangles were removed
// (empty = Tri still is the scene order). Later filters that index the scene order must use it (TruthStreetGroundFilter).
void TruthInfraFilterRoad(const TSharedPtr<FJsonObject>& Scene,const FString& Section,int32 SourceTriangles,TArray<int32>& Tri,TArray<int32>* KeptSource=nullptr);
// Lifts prepared lane path points that run along an elevated deck carriageway onto the deck (returns points changed).
int32 TruthInfraRemapPath(const TSharedPtr<FJsonObject>& Scene,std::vector<truthtraffic::Vec>& Points);
// True when a building record is drawn by the infrastructure layer instead (bridge supports / anchorages / pylons).
bool TruthInfraSkipBuilding(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Building);
// Spawns every instance group and procedural layer; deck carriageway triangles go to AddContactEnu (ENU metres).
TArray<UActorComponent*> TruthBuildInfrastructure(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
    TFunctionRef<void(const FVector&,const FVector&,const FVector&)> AddContactEnu,UMaterialInterface* PlainBase);
// v2 runtime: moves trains, crossing gates / warning lamps and turbine rotors to simulation time TimeS (seconds of the clip).
void TruthInfraUpdate(const AActor* Owner,double TimeS);
// v2 tracks: one tracks.csv row per train inside the scene (class train; position = consist centre on the rail top).
void TruthInfraSampleTracks(const AActor* Owner,int32 Frame,double TimeS,double NoiseSigmaM,FString& Lines);
