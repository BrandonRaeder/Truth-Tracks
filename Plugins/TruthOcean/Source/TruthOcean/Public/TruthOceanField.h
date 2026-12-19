#pragma once
#include "CoreMinimal.h"
#include "UObject/Object.h"
#include "TruthOceanField.generated.h"

class UTextureRenderTarget2D;
struct FTruthOceanRenderState;

// Original MIT project component. Unreal remains an external engine dependency.
UCLASS(BlueprintType)
class TRUTHOCEAN_API UTruthOceanField : public UObject {
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Water")
    bool Initialize(int32 Resolution=128,double WindSpeedU10=5,double FetchM=20000,double WindFromDegrees=270,int32 Seed=42);
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Water")
    bool Advance(double SimulationTime,bool WaitForRender=false);
    UFUNCTION(BlueprintPure,Category="TruthTracks|Water")
    UTextureRenderTarget2D* GetCascadeTexture(int32 Cascade) const;
    UFUNCTION(BlueprintPure,Category="TruthTracks|Water")
    FVector4 GetCascadeLengths() const;
    UFUNCTION(BlueprintPure,Category="TruthTracks|Water")
    double GetExpectedSignificantHeight() const {return ExpectedHs;}
    UFUNCTION(BlueprintPure,Category="TruthTracks|Water")
    double GetRealizedSignificantHeight() const {return RealizedHs;}
    double GetLastRequestedTime() const {return LastRequestedTime;}
    double GetLastEffectiveTime() const {return LastEffectiveTime;}
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Water")
    bool SaveGpuReferenceDump(const FString& Filename,double SimulationTime,bool IncludeMips=false);
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Water")
    bool SaveGpuSpatialReference(const FString& Filename,double SimulationTime,const TArray<FVector2D>& EastNorthPoints,int32 SamplingVersion=2);
private:
    UPROPERTY(Transient) TArray<TObjectPtr<UTextureRenderTarget2D>> Fields;
    TSharedPtr<FTruthOceanRenderState,ESPMode::ThreadSafe> RenderState;
    int32 Grid=0;
    double ExpectedHs=0,RealizedHs=0,LastRequestedTime=0,LastEffectiveTime=0;
    FVector4 Lengths=FVector4(0,0,0,0);
};
