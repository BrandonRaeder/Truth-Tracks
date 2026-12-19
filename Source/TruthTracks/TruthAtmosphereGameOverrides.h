// Original TruthTracks MRQ atmosphere ownership, MIT.
#pragma once
#include "CoreMinimal.h"
#include "MoviePipelineGameOverrideSetting.h"
#include "TruthAtmosphereGameOverrides.generated.h"

class FJsonObject;

// Wrap the engine's game overrides so its temporary cloud defaults unwind
// before TruthTracks' outer atmosphere settings restore the user's baseline.
UCLASS()
class TRUTHTRACKS_API UTruthAtmosphereGameOverrides : public UMoviePipelineGameOverrideSetting {
    GENERATED_BODY()
public:
    UPROPERTY(Transient) TObjectPtr<class ATruthSimulation> Simulation;
    virtual bool IgnoreTransientFilters() const override {return false;}
    virtual void SetupForPipelineImpl(UMoviePipeline* Pipeline) override;
    virtual void TeardownForPipelineImpl(UMoviePipeline* Pipeline) override;
private:
    struct FGuardValue {FString Value;uint32 Priority=0;TSharedPtr<FJsonObject> Proof;};
    TMap<FString,FGuardValue> Guard;
    TSharedPtr<FJsonObject> Proof;
    bool bSuperStarted=false;
    bool PopGuard(const TMap<FString,FGuardValue>& External);
};
