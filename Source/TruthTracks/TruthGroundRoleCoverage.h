// Original MIT. Appearance mask aliases; physical cover fields are untouched.
#pragma once
#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "TruthGroundRoleCoverage.generated.h"
class FJsonObject;
class UMaterialInstanceDynamic;
class UTexture2D;

UCLASS()
class TRUTHTRACKS_API UTruthGroundRoleCoverage : public UActorComponent {
    GENERATED_BODY()
public:
    static UTruthGroundRoleCoverage* Create(AActor* Owner,const TSharedPtr<FJsonObject>& Scene,bool& Valid);
    bool Bind(UMaterialInstanceDynamic* Material,bool Context,const FString& Consumer);
    bool HasContextCoverage() const { return Sets.Contains(TEXT("context")); }
    bool Save(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest) const;
private:
    bool Initialize(const TSharedPtr<FJsonObject>& Scene);
    bool Readbacks(TArray<TSharedPtr<class FJsonValue>>& Rows) const;
    UPROPERTY() TArray<TObjectPtr<UTexture2D>> Textures;
    TMap<FString,TMap<FString,UTexture2D*>> Sets;
    TArray<TWeakObjectPtr<UMaterialInstanceDynamic>> Materials;
    TArray<FString> Consumers,Owners;
    TArray<TSharedPtr<FJsonObject>> Inputs,MaskFiles;
    TSharedPtr<FJsonObject> Receipt;
};
