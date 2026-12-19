#include "TruthSimulation.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END
namespace {
FVector SkinNative(FVector V){return FVector(V.X*100,-V.Y*100,V.Z*100);}
FVector SkinVector(const TArray<TSharedPtr<FJsonValue>>& A){return FVector(A[0]->AsNumber(),A[1]->AsNumber(),A[2]->AsNumber());}
FString SkinHash(const TArray<uint8>& Bytes){uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();}
FQuat SkinFrame(FVector Along) {
    Along.Normalize();FVector Forward=FVector::ForwardVector-Along*Along.X;
    if(Forward.SizeSquared()<1e-8)Forward=FVector::UpVector-Along*Along.Z;
    return FRotationMatrix::MakeFromXZ(Forward.GetSafeNormal(),Along).ToQuat();
}
}

bool ATruthSimulation::LoadHumanSkeletalAsset() {
    HumanSkeletalAsset.Reset();HumanSkeletalProofText.Empty();HumanSkeletalProofHash.Empty();
    FString Path;
    if(!FParse::Value(FCommandLine::Get(),TEXT("TTHumanSkeletal="),Path)) {
        if((!bUiPeopleOverride||ScenePeopleCount<=0)&&!bLaneRiderAssetWanted)return true;   // traffic v3 lane riders also need it
        Path=FPaths::ProjectDir()/TEXT("data/assets/humans/runtime_asset.json");
    }
    TArray<uint8> Bytes;
    if(IFileManager::Get().FileSize(*Path)>2ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||
       !FFileHelper::LoadFileToString(HumanSkeletalProofText,*Path)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(HumanSkeletalProofText),HumanSkeletalAsset)||!HumanSkeletalAsset)return false;
    bool Passed=false;FString MeshPath,PreparationFile,PreparationHash;
    if(!HumanSkeletalAsset->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!HumanSkeletalAsset->TryGetStringField(TEXT("mesh_path"),MeshPath)||!MeshPath.StartsWith(TEXT("/Game/Humans/Shared/"))||
       !HumanSkeletalAsset->TryGetStringField(TEXT("preparation_file"),PreparationFile)||!HumanSkeletalAsset->TryGetStringField(TEXT("preparation_sha256"),PreparationHash))return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    // The reference skeleton alone cannot identify skin weights, geometry or
    // material graphs. Bind the imported packages before accepting the proof.
    const auto VerifyPackage=[&](const TSharedPtr<FJsonObject>& Record)->bool {
        FString ObjectPath,Relative,Expected;
        if(!Record||!Record->TryGetStringField(TEXT("path"),ObjectPath)||!ObjectPath.StartsWith(TEXT("/Game/Humans/Shared/"))||
           !Record->TryGetStringField(TEXT("file"),Relative)||!Record->TryGetStringField(TEXT("sha256"),Expected))return false;
        FString Package,ObjectName;if(!ObjectPath.Split(TEXT("."),&Package,&ObjectName)||ObjectName.IsEmpty())return false;
        const FString File=FPaths::ConvertRelativePathToFull(Root/Relative);
        const FString FromPackage=FPaths::ConvertRelativePathToFull(Root/TEXT("Content")/(Package.Mid(6)+TEXT(".uasset")));
        TArray<uint8> PackageBytes;
        if(!FPaths::IsUnderDirectory(File,Root/TEXT("Content/Humans/Shared"))||!FPaths::IsSamePath(File,FromPackage)||
           IFileManager::Get().FileSize(*File)>128ll*1024*1024||!FFileHelper::LoadFileToArray(PackageBytes,*File)||SkinHash(PackageBytes)!=Expected)return false;
        return true;
    };
    const TSharedPtr<FJsonObject> *MeshRecord=nullptr,*SkeletonRecord=nullptr;
    const TArray<TSharedPtr<FJsonValue>>* Materials=nullptr;
    if(!HumanSkeletalAsset->TryGetObjectField(TEXT("mesh"),MeshRecord)||!(*MeshRecord)->HasTypedField<EJson::String>(TEXT("path"))||
       (*MeshRecord)->GetStringField(TEXT("path"))!=MeshPath||!VerifyPackage(*MeshRecord)||
       !HumanSkeletalAsset->TryGetObjectField(TEXT("skeleton"),SkeletonRecord)||!VerifyPackage(*SkeletonRecord)||
       !HumanSkeletalAsset->TryGetArrayField(TEXT("materials"),Materials)||Materials->Num()!=5)return false;
    for(const auto& Value:*Materials)if(!VerifyPackage(Value->AsObject()))return false;
    const FString Prep=FPaths::ConvertRelativePathToFull(Root/PreparationFile);TArray<uint8> PrepBytes;
    if(!FPaths::IsUnderDirectory(Prep,Root/TEXT("Saved/AssetStaging/humans_20261017"))||!FFileHelper::LoadFileToArray(PrepBytes,*Prep)||SkinHash(PrepBytes)!=PreparationHash)return false;
    TSharedPtr<FJsonObject> Preparation;FString Text;
    if(!FFileHelper::LoadFileToString(Text,*Prep)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Preparation)||!Preparation)return false;
    HumanSkeletalAsset->SetObjectField(TEXT("preparation"),Preparation);HumanSkeletalProofHash=SkinHash(Bytes);return true;
}

bool ATruthSimulation::BuildHumanSkeletalMesh(FTruthHuman& Human,int32 Index) {
    auto* Asset=LoadObject<USkeletalMesh>(nullptr,*HumanSkeletalAsset->GetStringField(TEXT("mesh_path")));if(!Asset)return false;
    const auto Bounds=Asset->GetImportedBounds();
    if(FMath::Abs(Bounds.Origin.Z-Bounds.BoxExtent.Z)>3||FMath::Abs(Bounds.BoxExtent.Z*2-175)>8)return false;
    const auto& Skeleton=Asset->GetRefSkeleton();Human.RefComponentTransforms.SetNum(Skeleton.GetNum());
    for(int32 Bone=0;Bone<Skeleton.GetNum();++Bone){const int32 Parent=Skeleton.GetParentIndex(Bone);Human.RefComponentTransforms[Bone]=Parent<0?Skeleton.GetRefBonePose()[Bone]:Skeleton.GetRefBonePose()[Bone]*Human.RefComponentTransforms[Parent];}
    const auto Preparation=HumanSkeletalAsset->GetObjectField(TEXT("preparation"));
    double MaximumReferenceError=0;
    for(const auto& Value:Preparation->GetObjectField(TEXT("rig"))->GetArrayField(TEXT("bones"))) {
        const auto Bone=Value->AsObject();const int32 BoneIndex=Skeleton.FindBoneIndex(FName(*Bone->GetStringField(TEXT("name"))));if(BoneIndex==INDEX_NONE)return false;
        const FVector Expected=SkinNative(SkinVector(Bone->GetArrayField(TEXT("head_enu_m"))));
        MaximumReferenceError=FMath::Max(MaximumReferenceError,(Human.RefComponentTransforms[BoneIndex].GetLocation()-Expected).Length()/100.);
    }
    if(MaximumReferenceError>.005){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_HUMAN_REFERENCE_REJECTED max_m=%.9f"),MaximumReferenceError);return false;}
    Human.SkeletalMesh=NewObject<UPoseableMeshComponent>(this);Human.SkeletalMesh->SetMobility(EComponentMobility::Movable);
    Human.SkeletalMesh->SetSkinnedAssetAndUpdate(Asset,true);Human.SkeletalMesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Human.SkeletalMesh->SetRenderCustomDepth(true);Human.SkeletalMesh->SetCustomDepthStencilValue(200+Index%54);
    Human.SkeletalMesh->RegisterComponent();SceneComponents.Add(Human.SkeletalMesh);
    if(!Human.SkeletalMesh->AllocateTransformData()||Human.SkeletalMesh->BoneSpaceTransforms.Num()!=Skeleton.GetNum())return false;
    const TMap<FString,FString> Roles={{TEXT("Skin"),TEXT("skin")},{TEXT("Shirt"),TEXT("shirt")},{TEXT("Trousers"),TEXT("trousers")},{TEXT("Hair"),TEXT("hair")},{TEXT("Shoes"),TEXT("shoe")}};
    for(int32 Slot=0;Slot<Asset->GetMaterials().Num();++Slot) {
        const FString Name=Asset->GetMaterials()[Slot].MaterialSlotName.ToString();const FString* SurfaceRole=Roles.Find(Name);if(!SurfaceRole)return false;
        auto* Dynamic=Human.SkeletalMesh->CreateDynamicMaterialInstance(Slot);if(!Dynamic)return false;
        Dynamic->SetVectorParameterValue(TEXT("BaseColor"),Human.Palette[*SurfaceRole]);FLinearColor Actual;
        if(!Dynamic->GetVectorParameterValue(FMaterialParameterInfo(TEXT("BaseColor")),Actual)||!Actual.Equals(Human.Palette[*SurfaceRole],1e-6))return false;
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_HUMAN_SKELETAL_READY id=%s bones=%d reference_error_m=%.9f"),*Human.Id,Skeleton.GetNum(),MaximumReferenceError);return true;
}

bool ATruthSimulation::UpdateHumanSkeletalMesh(FTruthHuman& Human,const FTruthHumanPose& Pose) {
    auto* Component=Human.SkeletalMesh;const auto* Asset=Cast<USkeletalMesh>(Component->GetSkinnedAsset());if(!Asset)return false;
    const auto& Skeleton=Asset->GetRefSkeleton();const int32 PelvisBone=Skeleton.FindBoneIndex(TEXT("pelvis"));if(PelvisBone==INDEX_NONE)return false;
    const FQuat Heading(FVector::UpVector,-Pose.Yaw);
    const FVector PelvisWorld=SkinNative(Pose.JointsM[HumanJointIndices[TEXT("pelvis")]]);
    const FTransform World(Heading,PelvisWorld-Heading.RotateVector(Human.RefComponentTransforms[PelvisBone].GetLocation()*Human.Scale),FVector(Human.Scale));
    Component->SetWorldTransform(World);
    const auto Preparation=HumanSkeletalAsset->GetObjectField(TEXT("preparation"));
    TMap<FName,TSharedPtr<FJsonObject>> Mappings;
    for(const auto& Value:Preparation->GetObjectField(TEXT("rig"))->GetArrayField(TEXT("bones"))){const auto Entry=Value->AsObject();Mappings.Add(FName(*Entry->GetStringField(TEXT("name"))),Entry);}
    const auto Joint=[&](const FString& Name){return World.InverseTransformPosition(SkinNative(Pose.JointsM[HumanJointIndices[Name]]));};
    TArray<FTransform> Desired;Desired.SetNum(Skeleton.GetNum());
    for(int32 Bone=0;Bone<Skeleton.GetNum();++Bone) {
        const int32 Parent=Skeleton.GetParentIndex(Bone);FTransform Target=Parent<0?Skeleton.GetRefBonePose()[Bone]:Skeleton.GetRefBonePose()[Bone]*Desired[Parent];
        const auto* Entry=Mappings.Find(Skeleton.GetBoneName(Bone));
        if(Entry) {
            const FString Mapping=(*Entry)->GetStringField(TEXT("mapping"));
            if(Mapping!=TEXT("root")) {
                const FVector RefHead=SkinNative(SkinVector((*Entry)->GetArrayField(TEXT("head_enu_m"))));
                const FVector RefTail=SkinNative(SkinVector((*Entry)->GetArrayField(TEXT("tail_enu_m"))));
                FVector Head=FVector::ZeroVector,Along=FVector::UpVector;
                FString From,To;
                if(Mapping.Split(TEXT("->"),&From,&To)) {
                    if(From==TEXT("neck_offset"))Head=Joint(TEXT("neck"))+FVector(0,0,-5.);
                    else Head=Joint(From);
                    Along=Joint(To)-Head;
                }else if(Mapping==TEXT("pelvis")){Head=Joint(TEXT("pelvis"));Along=Joint(TEXT("neck"))-Head;}
                else if(Mapping==TEXT("head+neck_direction")){Head=Joint(TEXT("head"));Along=Head-Joint(TEXT("neck"));}
                else if(Mapping.StartsWith(TEXT("hand_"))) {
                    const FString Side=Mapping.Contains(TEXT("left"))?TEXT("left"):TEXT("right");Head=Joint(TEXT("hand_")+Side);Along=Head-Joint(TEXT("elbow_")+Side);
                }else if(Mapping.StartsWith(TEXT("ankle_"))) {
                    const int32 Side=Mapping.Contains(TEXT("left"))?0:1;const FString SideName=Side==0?TEXT("left"):TEXT("right");
                    Head=Joint(TEXT("ankle_")+SideName);const double Yaw=Pose.FootYaw[Side];
                    const FVector RefDirection=RefTail-RefHead;
                    if(Pose.bFootFrames){
                        const FVector FootForward=SkinNative(Pose.FootForwardM[Side]).GetSafeNormal(),FootUp=SkinNative(Pose.FootUpM[Side]).GetSafeNormal();
                        Along=World.InverseTransformVectorNoScale(FootForward*FVector(RefDirection.X,RefDirection.Y,0).Length()+FootUp*RefDirection.Z);
                    }else Along=World.InverseTransformVectorNoScale(FVector(FMath::Cos(Yaw),-FMath::Sin(Yaw),0)*FVector(RefDirection.X,RefDirection.Y,0).Length()+FVector::UpVector*RefDirection.Z);
                }else return false;
                if(Along.IsNearlyZero()||!Human.RefComponentTransforms.IsValidIndex(Bone))return false;
                const FQuat Delta=SkinFrame(Along)*SkinFrame(RefTail-RefHead).Inverse();
                Target=FTransform((Delta*Human.RefComponentTransforms[Bone].GetRotation()).GetNormalized(),Head,Human.RefComponentTransforms[Bone].GetScale3D());
            }
        }
        if(Target.ContainsNaN())return false;Desired[Bone]=Target;
        Component->BoneSpaceTransforms[Bone]=Parent<0?Target:Target.GetRelativeTransform(Desired[Parent]);
    }
    Component->RefreshBoneTransforms();return true;
}

void ATruthSimulation::RecordHumanSkeletalSample(int32 OutputFrame,int32 TemporalSample,double TimeS) {
    for(const auto& Human:Humans)if(Human.SkeletalMesh) {
        const auto Pose=HumanPoseAt(Human,TimeS);double MaximumError=0;
        const TMap<FString,FString> Checks={{TEXT("pelvis"),TEXT("pelvis")},{TEXT("neck"),TEXT("neck")},{TEXT("head"),TEXT("head")},
            {TEXT("thigh_left"),TEXT("hip_left")},{TEXT("shin_left"),TEXT("knee_left")},{TEXT("foot_left"),TEXT("ankle_left")},
            {TEXT("thigh_right"),TEXT("hip_right")},{TEXT("shin_right"),TEXT("knee_right")},{TEXT("foot_right"),TEXT("ankle_right")},
            {TEXT("upperarm_left"),TEXT("shoulder_left")},{TEXT("forearm_left"),TEXT("elbow_left")},{TEXT("hand_left"),TEXT("hand_left")},
            {TEXT("upperarm_right"),TEXT("shoulder_right")},{TEXT("forearm_right"),TEXT("elbow_right")},{TEXT("hand_right"),TEXT("hand_right")}};
        bool Passed=FMath::Abs(HumanTimeS-TimeS)<1e-8&&Human.SkeletalMesh->IsVisible();
        for(const auto& Check:Checks) {
            const FVector Actual=Human.SkeletalMesh->GetBoneLocation(FName(*Check.Key),EBoneSpaces::WorldSpace);
            const FVector Expected=SkinNative(Pose.JointsM[HumanJointIndices[Check.Value]]);
            MaximumError=FMath::Max(MaximumError,(Actual-Expected).Length()/100.);Passed&=!Actual.ContainsNaN();
        }
        Passed&=MaximumError<1e-4;
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_HUMAN_SKIN_SAMPLE frame=%d sample=%d time=%.9f actual=%.9f id=%s max_bone_head_error_m=%.12g passed=%d"),OutputFrame,TemporalSample,TimeS,HumanTimeS,*Human.Id,MaximumError,Passed?1:0);
        bDatasetWriteError|=!Passed;
    }
}
