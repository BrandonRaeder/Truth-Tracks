// Original MIT. GroundClassV3: imagery-driven surface classes rendered with biome CC0 PBR sets.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
class UTexture;class UTexture2D;class UMaterialInterface;class UMaterialInstanceDynamic;
namespace truthgroundclass {
constexpr int32 ClassCount=16;
struct State {
    bool Declared=false,Valid=false;
    UTexture2D* Weights[4]={nullptr,nullptr,nullptr,nullptr};
    UTexture2D* Aux=nullptr;
    UTexture2D* Tint=nullptr;
    FLinearColor Origin,Size;
    FString Biome;
    TArray<TPair<FName,UTexture*>> Textures;
    TArray<TPair<FName,float>> Scalars;
    TArray<TPair<FName,FLinearColor>> Vectors;
};
// Reads ground_materials.surface_classes_v3 (hash-checked rasters, per-class asset bindings).
State Read(const TSharedPtr<FJsonObject>& Scene);
// Reads surroundings.surface_classes_v3 (context ring) with the same schema.
State ReadContext(const TSharedPtr<FJsonObject>& Scene);
UMaterialInterface* Material();
bool Bind(UMaterialInstanceDynamic* Dynamic,const State& Source);
TSharedPtr<FJsonObject> Manifest(const State& Source);
}
