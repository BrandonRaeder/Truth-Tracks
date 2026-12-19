// Original MIT. Explicit V2 facade; existing V1 implementation stays unchanged.
#pragma once
#include "CoreMinimal.h"
#include "UObject/StrongObjectPtr.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Dom/JsonObject.h"
#include "TruthGroundAlbedo.h"
#include "Engine/Texture2D.h"
#include "UObject/StrongObjectPtr.h"
class UMaterialInterface;class UMaterialInstanceDynamic;class ALandscapeProxy;
struct FTruthGroundAlbedo;
namespace truthappearance {
bool IsMaterial(UMaterialInterface* Material);
bool MaterialProof(UMaterialInterface* Material,TSharedPtr<FJsonObject>& Record);
}
struct FTruthGroundAppearance {
    bool Declared=false,Valid=true,V2=false;
    bool Initialize(const TSharedPtr<FJsonObject>& Scene);
    UMaterialInterface* Material(const FString& Variant,bool Urban) const;
    bool Bind(UMaterialInstanceDynamic* Material,const FString& Consumer);
    bool BindNative(ALandscapeProxy* Landscape);
    bool Save(const FString& RunDirectory,const TSharedPtr<FJsonObject>& Manifest) const;
    bool WantsNative() const{return V2&&Mode==TEXT("native");}
    bool ModeMatches(bool Native) const{return !Declared||(V2?(Native==WantsNative()):!Native);}
    FString AuthorFile() const;
private:
    struct FBinding {FString Consumer;TStrongObjectPtr<UMaterialInstanceDynamic> Material;};   // strong: a bound context MID may be unused for rendering (ground class v3) and collected before a later run saves provenance
    TSharedPtr<FTruthGroundAlbedo> Legacy;
    TSharedPtr<FJsonObject> LoadedScene,Profile;
    TArray<uint8> ProfileBytes,SourceSceneBytes,ConfidenceBytes;
    TStrongObjectPtr<UTexture2D> Confidence;
    TArray<FBinding> Bindings;
    TWeakObjectPtr<ALandscapeProxy> NativeLandscape;
    FString Mode;
    bool ValidateInputs() const;
    bool Readback(const FBinding& Binding,TSharedPtr<FJsonObject>& Row) const;
};
