#pragma once
// Original MIT. Optional roof-surface palette; source geometry/layout unchanged.
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "UObject/StrongObjectPtr.h"
#include "Materials/MaterialInterface.h"
class UMaterialInterface;
class UMaterialInstanceDynamic;
class UProceduralMeshComponent;

struct FTruthRoofSurface {
    bool Initialize(const TSharedPtr<FJsonObject>& Scene,FString& Error);
    bool Enabled() const {return bEnabled;}
    // One per core roof the building loop actually builds (massing_v1 parts, minus outlines they replace, infrastructure /
    // industrial replacements and degenerate footprints): the count CoreReadback must reach before Save.
    void ExpectCoreRoof(){++ExpectedCoreRoofs;}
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
    int32 ExpectedCore=0,ExpectedContext=0,ExpectedCoreRoofs=0;
    TSet<FString> CoreIds;
    TArray<uint8> CatalogBytes;
    TMap<FString,TStrongObjectPtr<UMaterialInterface>> Templates;
    TArray<TSharedPtr<FJsonValue>> Bindings;
    TArray<TWeakObjectPtr<UMaterialInstanceDynamic>> ActualMaterials;
};
