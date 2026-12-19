#pragma once
#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "TruthGameMode.generated.h"

UCLASS()
class TRUTHTRACKS_API ATruthGameMode : public AGameModeBase {
    GENERATED_BODY()
public:
    ATruthGameMode();
    virtual void BeginPlay() override;
};
