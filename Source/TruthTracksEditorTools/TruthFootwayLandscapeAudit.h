// Original MIT. Read-only source-height inspection of a saved native Landscape.
#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "TruthFootwayLandscapeAudit.generated.h"

UCLASS()
class TRUTHTRACKSEDITORTOOLS_API UTruthFootwayLandscapeAudit : public UBlueprintFunctionLibrary {
    GENERATED_BODY()
public:
    /** Read actual mip0 encoded heights and visibility, never change the actor. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool SaveNativeFootwayAudit(AActor* Actor,const FString& FreshDirectory);
};
