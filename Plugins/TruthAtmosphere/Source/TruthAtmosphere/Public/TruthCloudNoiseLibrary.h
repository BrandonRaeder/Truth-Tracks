// SPDX-License-Identifier: MIT
#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "TruthCloudNoiseLibrary.generated.h"

class UVolumeTexture;

// Small editor-authoring bridge; no source imagery, engine content or per-scene
// noise allocation. Runtime rendering uses the two saved shared volume assets.
UCLASS()
class TRUTHATMOSPHERE_API UTruthCloudNoiseLibrary : public UBlueprintFunctionLibrary {
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Atmosphere")
    static bool FillCloudNoise(UVolumeTexture* Target,const FString& RawFilename,int32 Dimension);
    UFUNCTION(BlueprintPure,Category="TruthTracks|Atmosphere")
    static FIntVector GetCloudNoiseDimensions(UVolumeTexture* Target);
    UFUNCTION(BlueprintPure,Category="TruthTracks|Atmosphere")
    static FIntVector GetCloudNoiseSourceDimensions(UVolumeTexture* Target);
    UFUNCTION(BlueprintPure,Category="TruthTracks|Atmosphere")
    static int32 GetCloudNoiseMipCount(UVolumeTexture* Target);
    UFUNCTION(BlueprintPure,Category="TruthTracks|Atmosphere")
    static FString GetCloudNoisePixelFormat(UVolumeTexture* Target);
};
