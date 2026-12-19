// Original TruthTracks weather v1/v2 surface + precipitation + night layer, MIT.
// v1: wet ground/facades/vegetation (darkening + gloss), puddles with deterministic rain ripples, snow cover / slush with
// tyre tracks (four DBuffer decals over the scene, /Game/Materials/WeatherV1), falling snow and vehicle spray (lit
// translucent camera-facing sprites on a world lattice / vehicle frame).
// v2 (/Game/Materials/WeatherV2): snow volume (raised snow layer over open ground from the surface mask, heightfield caps
// on core roofs and on vehicles), lit-window shares by building class and local clock (room instance custom data),
// storefront spill lights, road-class street-lamp supplement, camera white balance, settlement sky glow, dipped headlights
// in precipitation / fog. Spawned only when a weather scenario is requested, so the default render path is unchanged.
// Appearance scenario controls, not a hydrological, snowpack or occupancy model.
#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "TruthWeather.generated.h"

class FJsonObject;
class UDecalComponent;
class UProceduralMeshComponent;
class UMaterialInstanceDynamic;
class UTexture2D;
class USpotLightComponent;
class URectLightComponent;
class UStaticMesh;

struct FTruthWeatherSettings {
    double Wet=0,Puddles=0,Rain=0,Snow=0,Slush=0,Snowfall=0,Spray=0,WindMps=3,WindFromDeg=270;
    double SnowDepthM=0,LampDemand=0;   // v2: snow layer thickness (m), dipped-headlight demand 0..1 (precipitation / fog)
    int32 Seed=7;
    bool Any() const {return Wet>0||Puddles>0||Snow>0||Slush>0||Snowfall>0;}
};

// One spray source: the rear axle centre of a moving vehicle on a wet road (world cm), its heading and speed.
struct FTruthSprayEmitter {
    FVector RearCm=FVector::ZeroVector,Forward=FVector::ForwardVector,Right=FVector::RightVector;
    double SpeedMps=0,HalfTrackM=.8;
    uint32 Key=0;
};

// A lit ground-floor storefront (room instance of a commercial building): candidate for a spill rect light.
struct FTruthStorefront {
    FVector CentreCm=FVector::ZeroVector,Outward=FVector::ForwardVector;
    double WidthCm=200,HeightCm=250,Cool=.6;
};

UCLASS()
class TRUTHTRACKS_API ATruthWeatherEffects : public AActor {
    GENERATED_BODY()
public:
    ATruthWeatherEffects();
    bool Configure(const FTruthWeatherSettings& Settings,UTexture2D* Mask,UTexture2D* Aux,const FLinearColor& MaskGeo);
    bool Update(double TimeS,double SampleBinS,const FVector& CameraCm,const FVector& CameraRight,const FVector& CameraUp,const TArray<FTruthSprayEmitter>& Spray);
    TSharedPtr<FJsonObject> Manifest() const;
    const FTruthWeatherSettings& Settings() const {return Config;}
    // Sprite self-radiance (cd/m2 per unit albedo) from the scene illuminance proxy: lit translucency alone leaves tiny
    // sprites near black (coarse translucency lighting volume), so the scene's ambient level is also applied as emission.
    void SetSpriteRadiance(double FlakeCdM2,double SprayCdM2);

    // ---- v2 state (built by ATruthSimulation::BuildWeather / UpdateWeather in TruthWeather.cpp)
    TArray<uint8> MaskRaw;   // CPU copy of the surface mask: W*H BGRA mask plane, then W*H BGRA aux plane
    int32 MaskW=0,MaskH=0;double MaskExtent[4]={0,0,0,0};   // west, east, south, north (m)
    TSharedPtr<FJsonObject> V2;   // conditions "v2" block
    bool bV2=false,bNightRooms=false,bSnowStatic=false;
    FVector SnowCentreCm=FVector(1e12);
    int32 VehicleCapTargets=-1;
    // night
    UPROPERTY() TArray<TObjectPtr<UMaterialInstanceDynamic>> RoomMaterials;
    UPROPERTY() TArray<TObjectPtr<URectLightComponent>> StoreLights;
    UPROPERTY() TArray<TObjectPtr<USpotLightComponent>> LampLights;
    UPROPERTY() TArray<TObjectPtr<UActorComponent>> LampMeshes;
    UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> LampLens;
    TArray<double> LampLumens;
    TArray<FVector> LampPositions;
    TArray<FTruthStorefront> Storefronts;
    FVector StoreCentreCm=FVector(1e12);
    int32 RoomsLit=0,RoomsTotal=0,StorefrontsLit=0,LampsAdded=0,LampsWall=0;
    TMap<FString,int32> RoomClassCounts,RoomClassLit;
    FString LampSidecar;
    double WhiteBalanceK=0,WhiteTint=0,SkyGlowMcd=-1;
    // snow volume
    UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> SnowLayerMaterial;
    UPROPERTY() TArray<TObjectPtr<UProceduralMeshComponent>> SnowMeshes;
    UPROPERTY() TArray<TObjectPtr<UProceduralMeshComponent>> CapMeshes;
    TMap<const UStaticMesh*,TSharedPtr<TArray<FVector>>> CapCache;   // mesh-local cap triangles (3 vertices each)
    int32 SnowGroundTriangles=0,SnowRoofTriangles=0,SnowRoofBuildings=0,VehicleCaps=0,VehicleCapsNoCpuMesh=0,BuriedByDepth=0;
    double SnowFineStepM=0,SnowCoarseStepM=0;
    double MaskSample(int32 Plane,int32 Channel,double EastM,double NorthM) const;
    // Dataset labels v1.1: the per-pixel weather surface label material (/Game/Labels/M_TTLabel_surface) evaluates the same
    // decal functions as the render; this binds the scenario amounts, seed, surface mask textures and geo-reference.
    void BindSurfaceLabel(UMaterialInstanceDynamic* M) const;
private:
    UPROPERTY() TArray<TObjectPtr<UDecalComponent>> Decals;
    UPROPERTY() TArray<TObjectPtr<UMaterialInstanceDynamic>> DecalMaterials;
    UPROPERTY() TObjectPtr<UProceduralMeshComponent> FlakeMesh;
    UPROPERTY() TObjectPtr<UProceduralMeshComponent> SprayMesh;
    UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> FlakeMaterial;
    UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> SprayMaterial;
    UPROPERTY() TObjectPtr<UTexture2D> MaskTexture;
    UPROPERTY() TObjectPtr<UTexture2D> AuxTexture;
    FTruthWeatherSettings Config;
    FLinearColor Geo=FLinearColor::Transparent;
    bool bReady=false;
    double LastTimeS=0,LastBinS=0,FlakeRadiance=0;
    int32 Flakes=0,SprayPuffs=0,SprayVehicles=0;
    bool UpdateFlakes(double TimeS,double SampleBinS,const FVector& CameraCm,const FVector& CameraRight);
    bool UpdateSpray(double TimeS,const FVector& CameraCm,const FVector& CameraRight,const FVector& CameraUp,const TArray<FTruthSprayEmitter>& Spray);
};
