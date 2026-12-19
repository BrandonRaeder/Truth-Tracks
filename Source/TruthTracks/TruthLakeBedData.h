#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

TRUTHTRACKS_API FString TruthLakeWaterDigest(const TArray<TSharedPtr<FJsonValue>>& Bodies);
// Called after ordinary scene schema validation and before live state changes.
TRUTHTRACKS_API bool ValidateTruthLakeBed(const TSharedPtr<FJsonObject>& Scene,FString& Error);
