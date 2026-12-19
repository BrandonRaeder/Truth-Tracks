#pragma once
// Original MIT. Optional same-static-mesh material sway and bounded readback.
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
class UHierarchicalInstancedStaticMeshComponent;
class UMaterialInterface;

struct FTruthUrbanTreeSway {
    bool Initialize(const TSharedPtr<FJsonObject>& Scene,FString& Error);
    bool Enabled() const {return bEnabled;}
    bool Bind(UHierarchicalInstancedStaticMeshComponent* Group,const FString& Role,FString& Error);
    bool Expect(UHierarchicalInstancedStaticMeshComponent* Group,int32 Index,float Seed,float HeightCm,float AnchorCm);
    bool BeginRun(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest,bool WriteSamples,double FixedClockS);
    bool Sample(int32 Frame,int32 TemporalSample,double TimeS,double CurrentS,double PreviousS,double Strength);
    bool Close();
private:
    struct FGroup {
        TWeakObjectPtr<UHierarchicalInstancedStaticMeshComponent> Component;
        FString Role,Mesh;
        TArray<UMaterialInterface*> CloneMaterials;
        TArray<FVector3f> Expected;
    };
    bool bEnabled=false;
    TSharedPtr<FJsonObject> Catalog;
    TArray<uint8> CatalogBytes;
    FString CatalogSha;
    TMap<FString,TSharedPtr<FJsonObject>> MeshRows,MaterialRows;
    TArray<FGroup> Groups;
    TUniquePtr<FArchive> Samples;
    double FixedClock=-1,LastSubmitted=0;
    int64 Rows=0;
};
