// Original MIT. Optional urban paving mask/material binding; no geometry change.
#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "UObject/StrongObjectPtr.h"
#include "Materials/MaterialInstanceDynamic.h"
class UTexture2D;class UMaterialInterface;class UMaterialInstanceDynamic;
namespace truthurban {
struct Layer {
    bool Declared=false,Valid=true;
    UTexture2D* Texture=nullptr;
    TSharedPtr<FJsonObject> Spec;
};
struct Binding {
    FString Role;
    TStrongObjectPtr<UMaterialInstanceDynamic> Material;   // strong: the bound context MID can be unused for rendering (ground class v3) and was collected before a later run saved its provenance
    TWeakObjectPtr<UTexture2D> Texture;
    TSharedPtr<FJsonObject> Spec;
};
Layer Read(const TSharedPtr<FJsonObject>& Ground,const TSharedPtr<FJsonObject>& Extent,int32 Width,int32 Height);
UMaterialInterface* Material(const FString& Variant);
bool Bind(UMaterialInstanceDynamic* Dynamic,const Layer& Source,const FString& Role,Binding& Out);
bool Readback(const Binding& Bound,TSharedPtr<FJsonObject>& Proof);
}
