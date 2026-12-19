// Original MIT. A scene-owned, reversible native Landscape LOD0 lease.
#pragma once
#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "TruthFootwayLandscapeLease.generated.h"

class FJsonObject;
class ALandscape;
TRUTHTRACKS_API bool TruthFootwayNonNanite(const ALandscape* Landscape);

UCLASS()
class TRUTHTRACKS_API UTruthFootwayLandscapeLease : public UActorComponent {
    GENERATED_BODY()
public:
    bool Acquire(class ALandscape* InLandscape);
    bool IsHeld() const;
    bool IsHeldFor(const ALandscape* InLandscape) const;
    TSharedPtr<FJsonObject> Describe() const;
    void Release();
protected:
    virtual void OnUnregister() override;
    virtual void OnComponentDestroyed(bool bDestroyingHierarchy) override;
private:
    TWeakObjectPtr<class ALandscape> Landscape;
    TArray<TWeakObjectPtr<class ULandscapeComponent>> Components;
    TArray<int32> PriorForcedLOD;
    TArray<TWeakObjectPtr<class UTexture2D>> Heightmaps;
    TArray<bool> PriorForceResident,PriorIgnoreBias;
    int32 PriorMaxLOD=-1;
    bool bHeld=false;
};
