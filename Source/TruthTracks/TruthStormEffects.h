// Original TruthTracks deterministic storm appearance, MIT.
#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "TruthStormEffects.generated.h"

class FJsonObject;
class UProceduralMeshComponent;
class UPointLightComponent;
class UMaterialInterface;
class UMaterialInstanceDynamic;

// These are appearance scenario controls. RainAmount is not mm/hour and the
// prescribed lightning is not a solved discharge or radiative-transfer model.
struct FTruthStormSettings {
    bool bEnabled=false,bLightning=false;
    double RainAmount=.75,WindMps=18,WindFromDeg=270,LightningRateHz=.2;
    int32 Seed=42;
    double OriginAltitudeM=0,CloudBaseASLM=700;
};

UCLASS()
class TRUTHTRACKS_API ATruthStormEffects : public AActor {
    GENERATED_BODY()
public:
    ATruthStormEffects();
    bool Configure(const FTruthStormSettings& Settings);
    // Camera vectors use Unreal world centimetres/ESU. The optional floor
    // callback takes local ENU metres and returns local up metres. It clips
    // terrain/water but does not imply reliable roof or vessel interception.
    bool Update(double TimeS,double SampleBinS,const FVector& CameraWorldCm,const FVector& CameraRightWorld,
        const TFunction<double(double,double)>& FloorLocalM={});
    TSharedPtr<FJsonObject> Manifest() const;
    bool IsReady() const {return bReady;}
    FLinearColor CloudLightningPositionENU() const {return LightningPosition;}
    FLinearColor CloudLightningEmission() const {return LightningEmission;}
private:
    UPROPERTY() TObjectPtr<UProceduralMeshComponent> RainMesh;
    UPROPERTY() TObjectPtr<UProceduralMeshComponent> BoltMesh;
    UPROPERTY() TObjectPtr<UPointLightComponent> FlashLight;
    UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> RainMaterial;
    UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> BoltMaterial;
    FTruthStormSettings Config;
    bool bReady=false;
    double LastTimeS=0,LastBinS=0,LastFlashMean=0,LastRainRadiance=0,LastBoltRadiance=0;
    int32 RainStreaks=0,RainCandidates=0,RainFloorClipped=0;
    int64 LastBoltEvent=MIN_int64;
    FLinearColor LightningPosition=FLinearColor::Transparent,LightningEmission=FLinearColor::Transparent;
    TSharedPtr<FJsonObject> AssetsProof;
    bool UpdateRain(double TimeS,double SampleBinS,const FVector& CameraWorldCm,const FVector& CameraRightWorld,const TFunction<double(double,double)>& FloorLocalM);
    bool UpdateLightning(double TimeS,double SampleBinS,const FVector& CameraWorldCm,const FVector& CameraRightWorld);
};
