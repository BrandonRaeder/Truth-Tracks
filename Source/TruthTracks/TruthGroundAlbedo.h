// Original MIT. Optional hash-bound runtime grass/soil macro appearance.
#pragma once
#include "CoreMinimal.h"
#include "UObject/StrongObjectPtr.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Dom/JsonObject.h"
class UMaterialInterface;class UMaterialInstanceDynamic;
namespace truthalbedo {
bool IsMaterial(UMaterialInterface* Material);
bool MaterialProof(UMaterialInterface* Material,TSharedPtr<FJsonObject>& Record);
}
struct FTruthGroundAlbedo {
    bool Declared=false,Valid=true;
    bool Initialize(const TSharedPtr<FJsonObject>& Scene);
    UMaterialInterface* Material(const FString& Variant,bool Urban) const;
    bool Bind(UMaterialInstanceDynamic* Material,const FString& Consumer);
    bool Save(const FString& RunDirectory,const TSharedPtr<FJsonObject>& Manifest) const;
private:
    struct FBinding {FString Consumer;TStrongObjectPtr<UMaterialInstanceDynamic> Material;};   // strong: a bound context MID may be unused for rendering (ground class v3) and collected before a later run saves provenance
    TArray<FBinding> Bindings;
    TSharedPtr<FJsonObject> LoadedScene,Profile,Spec;
    TArray<uint8> ProfileBytes;
    bool ValidateInputs() const;
    bool Readback(const FBinding& Binding,TSharedPtr<FJsonObject>& Row) const;
};
