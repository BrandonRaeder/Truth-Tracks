#pragma once
// Original MIT prototype attachment data. Static joined bike, fixed pegs only.
#include "CoreMinimal.h"
#include "GroundVehicleSupport.h"
class UStaticMeshComponent;
class FJsonObject;
struct FTruthBicyclePart {
    FVector PivotM,MinM,MaxM;
    FString MeshPath;
    UStaticMeshComponent* Mesh=nullptr;
    FTransform SubmittedWorld=FTransform::Identity;
};
struct FTruthBicycleRider {
    FString PackId;
    TSharedPtr<FJsonObject> Profile,Preparation,Admission;
    TMap<FString,FTruthBicyclePart> Parts;
    double FrontRadiusM=0,RearRadiusM=0,GearRatio=0,TorsoLeanDeg=0;
    FVector CrankM,SeatM,GripsM[2],PedalOffsetsM[2],PedalUp[2];
};
struct FTruthRiderRoot { FVector PositionM; FQuat Rotation; double DistanceM=0; };
struct FTruthRiderAttachment {
    FString HumanId,TargetId,ModelId;
    int32 HumanIndex=INDEX_NONE;
    truthground::Dimensions Dimensions;
    TArray<FTruthRiderRoot> Frames;
    TSharedPtr<FJsonObject> Attachment,Model,Profile,Import;
    TMap<FString,FString> BoundJson;
    UStaticMeshComponent* Mesh=nullptr;
    TSharedPtr<FTruthBicycleRider> Bicycle; // Optional, separate admission path.
    double MaximumSpeedMps=0,ContactFitErrorM=0,SubmittedTimeS=-1,SupportPositionErrorM=0,SupportAngleErrorRad=0;
    bool SubmittedValid=false;
};
