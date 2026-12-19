#pragma once
#include "CoreMinimal.h"

struct FTruthForestGrassField {
    FString Name;
    class UHierarchicalInstancedStaticMeshComponent* Instances=nullptr;
    class UMaterialInstanceDynamic* Material=nullptr;
    TArray<FIntPoint> Cells;
    TArray<uint8> Mask;
    TArray<float> Heights;
    int32 Width=0,Height=0,MaskWidth=0,MaskHeight=0;
    double West=0,East=0,South=0,North=0;
    double MaskWest=0,MaskEast=0,MaskSouth=0,MaskNorth=0;
    bool Native=false;
    FIntPoint Selection=FIntPoint(MAX_int32,MAX_int32);
    double Range=0;
    double SampleHeight(double E,double N) const;
    double Coverage(double E,double N) const;
};
