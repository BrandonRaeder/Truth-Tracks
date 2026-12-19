#pragma once
// Original MIT. Optional wall-only palette; source geometry/layout unchanged.
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "UObject/StrongObjectPtr.h"
#include "Materials/MaterialInterface.h"
class UMaterialInterface;
class UMaterialInstanceDynamic;
class UProceduralMeshComponent;

struct FTruthWallAppearance {
    bool Initialize(const TSharedPtr<FJsonObject>& Scene,FString& Error);
    bool Enabled() const {return bEnabled;}
    static bool Read(const TSharedPtr<FJsonObject>& Building,FString& Role,FLinearColor& Albedo);
    UMaterialInterface* Material(const FString& Role) const;
    bool CoreReadback(const FString& Id,const FString& Role,UMaterialInstanceDynamic* Material,const FLinearColor& Albedo);
    bool ContextReadback(const FString& Role,UMaterialInstanceDynamic* Material,UProceduralMeshComponent* Component);
    bool MatchesContext(const TSharedPtr<FJsonObject>& Data) const;
    bool Save(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest) const;
    static const TArray<FString>& Roles();
private:
    bool bEnabled=false;
    FString CatalogSha,RecipeSha;
    TArray<uint8> CatalogBytes;
    TMap<FString,TStrongObjectPtr<UMaterialInterface>> Templates;
    TArray<TSharedPtr<FJsonValue>> Bindings;
};
