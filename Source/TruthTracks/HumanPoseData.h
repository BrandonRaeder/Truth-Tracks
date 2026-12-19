#pragma once
// Original MIT explicit-clock landmark playback data. Original geometry is
// separately CC0. This prototype does not implement a navigation solver.
#include "CoreMinimal.h"
class UProceduralMeshComponent;
class UPoseableMeshComponent;
struct FTruthHumanPose {
    TArray<FVector> JointsM;
    FVector FeetM[2];
    double Yaw=0,FootYaw[2]={0,0};
    bool Stance[2]={false,false};
    bool bFootFrames=false; // Optional bicycle pedal plane; legacy paths unchanged.
    FVector FootForwardM[2]={FVector::ForwardVector,FVector::ForwardVector};
    FVector FootUpM[2]={FVector::UpVector,FVector::UpVector};
    FString State;
};
struct FTruthHuman {
    FString Id;
    int32 RiderIndex=INDEX_NONE; // Optional fixed-peg motorcycle attachment only.
    double Scale=1;
    TMap<FString,FLinearColor> Palette;
    TArray<FTruthHumanPose> Frames;
    UProceduralMeshComponent* Mesh=nullptr;
    UPoseableMeshComponent* SkeletalMesh=nullptr;
    TArray<FTransform> RefComponentTransforms;
};
