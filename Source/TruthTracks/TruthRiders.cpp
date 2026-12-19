// Original MIT. Explicit low-speed motorcycle visual attachment; no tyre model,
// traffic interaction, animated wheels/steering, or GPU skin-contact guarantee.
#include "TruthSimulation.h"
#include "Components/StaticMeshComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInterface.h"
#include <limits>
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END
namespace {
FString RiderHash(const TArray<uint8>& B){uint8 D[SHA256_DIGEST_LENGTH];return SHA256(B.GetData(),B.Num(),D)?BytesToHex(D,SHA256_DIGEST_LENGTH).ToLower():FString();}
bool RiderVector(const TSharedPtr<FJsonValue>& V,FVector& Out) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;double N[3];
    if(!V||!V->TryGetArray(A)||A->Num()!=3)return false;
    for(int32 I=0;I<3;++I)if(!(*A)[I]->TryGetNumber(N[I])||!FMath::IsFinite(N[I])||FMath::Abs(N[I])>1e6)return false;
    Out=FVector(N[0],N[1],N[2]);return true;
}
bool RiderQuaternion(const TSharedPtr<FJsonValue>& V,FQuat& Q) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;double N[4];
    if(!V||!V->TryGetArray(A)||A->Num()!=4)return false;
    for(int32 I=0;I<4;++I)if(!(*A)[I]->TryGetNumber(N[I])||!FMath::IsFinite(N[I]))return false;
    Q=FQuat(N[0],N[1],N[2],N[3]);if(FMath::Abs(Q.SizeSquared()-1)>1e-5)return false;Q.Normalize();return true;
}
bool RiderFile(const FString& Relative,const FString& Expected,int64 Limit,TArray<uint8>& Bytes) {
    if(Relative.IsEmpty()||FPaths::IsRelative(Relative)==false||Expected.Len()!=64)return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),Path=FPaths::ConvertRelativePathToFull(Root/Relative);
    return FPaths::IsUnderDirectory(Path,Root)&&IFileManager::Get().FileSize(*Path)>0&&IFileManager::Get().FileSize(*Path)<=Limit&&FFileHelper::LoadFileToArray(Bytes,*Path)&&RiderHash(Bytes)==Expected;
}
bool RiderJson(const FString& File,const FString& Hash,TSharedPtr<FJsonObject>& Json,FString& Text) {
    TArray<uint8> Bytes;if(!RiderFile(File,Hash,8ll*1024*1024,Bytes)||!FFileHelper::LoadFileToString(Text,*(FPaths::ProjectDir()/File)))return false;
    return FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Json)&&Json.IsValid();
}
FVector RiderNative(FVector P){return FVector(P.X*100,-P.Y*100,P.Z*100);}
FVector RiderEnu(FVector P){return FVector(P.X/100,-P.Y/100,P.Z/100);}
TArray<TSharedPtr<FJsonValue>> RiderArray(FVector P){return {MakeShared<FJsonValueNumber>(P.X),MakeShared<FJsonValueNumber>(P.Y),MakeShared<FJsonValueNumber>(P.Z)};}
TArray<TSharedPtr<FJsonValue>> RiderQuat(FQuat Q){return {MakeShared<FJsonValueNumber>(-Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(-Q.Z),MakeShared<FJsonValueNumber>(Q.W)};}
bool RiderWrite(FArchive* File,const TSharedRef<FJsonObject>& Record) {
    if(!File)return false;FString S;FJsonSerializer::Serialize(Record,TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&S));S+=TEXT("\n");FTCHARToUTF8 B(*S);File->Serialize((void*)B.Get(),B.Length());return !File->IsError();
}
}

void ATruthSimulation::ResetRiderAttachments() {
    CloseRiderFiles();for(auto& R:RiderAttachments){
        if(R.Bicycle)for(auto& Part:R.Bicycle->Parts)if(Part.Value.Mesh&&Part.Value.Mesh!=R.Mesh){SceneComponents.Remove(Part.Value.Mesh);Part.Value.Mesh->DestroyComponent();}
        if(R.Mesh){SceneComponents.Remove(R.Mesh);R.Mesh->DestroyComponent();}
    }RiderAttachments.Empty();
}
void ATruthSimulation::CloseRiderFiles() {
    for(auto* File:{&RiderPoseFile,&RiderSampleFile})if(*File){(*File)->Flush();bDatasetWriteError|=(*File)->IsError();File->Reset();}
}

bool ATruthSimulation::LoadRiderAttachment(FTruthHuman& Human,int32 HumanIndex,const TSharedPtr<FJsonObject>& Actor,const TSharedPtr<FJsonObject>& Clip) {
    if(!Actor->HasField(TEXT("attachment")))return true;
    double Version=0;const TSharedPtr<FJsonObject>* Source=nullptr;
    if(!Clip->TryGetNumberField(TEXT("attachment_version"),Version)||Version!=1||RiderAttachments.Num()>=8||!Actor->TryGetObjectField(TEXT("attachment"),Source))return false;
    FString RequestedMotion;if((*Source)->TryGetStringField(TEXT("motion"),RequestedMotion)&&RequestedMotion==TEXT("bicycle_pedaling_v1"))return LoadBicycleRiderAttachment(Human,HumanIndex,Actor,Clip);
    FTruthRiderAttachment R;R.HumanId=Human.Id;R.HumanIndex=HumanIndex;R.Attachment=*Source;
    FString Kind,Coordinates,Motion;double Low=0,High=0,Fit=0;
    if(!R.Attachment->TryGetStringField(TEXT("kind"),Kind)||Kind!=TEXT("ground_vehicle_visual")||
       !R.Attachment->TryGetStringField(TEXT("coordinates"),Coordinates)||Coordinates!=TEXT("vehicle_flu_m")||
       !R.Attachment->TryGetStringField(TEXT("motion"),Motion)||Motion!=TEXT("motorcycle_fixed_pegs")||
       !R.Attachment->TryGetStringField(TEXT("target_id"),R.TargetId)||!R.TargetId.StartsWith(TEXT("rider_vehicle_"))||R.TargetId.Len()>64||R.TargetId.Contains(TEXT(","))||R.TargetId.Contains(TEXT("\n"))||
       !R.Attachment->TryGetStringField(TEXT("model_id"),R.ModelId)||
       !R.Attachment->TryGetNumberField(TEXT("max_speed_mps"),R.MaximumSpeedMps)||!FMath::IsFinite(R.MaximumSpeedMps)||R.MaximumSpeedMps<=0||R.MaximumSpeedMps>8||
       !R.Attachment->TryGetNumberField(TEXT("stature_min_m"),Low)||!R.Attachment->TryGetNumberField(TEXT("stature_max_m"),High)||!FMath::IsFinite(Low)||!FMath::IsFinite(High)||Low<1.4||High>2.05||Low>High||Human.Scale*1.75<Low||Human.Scale*1.75>High||
       !R.Attachment->TryGetNumberField(TEXT("contact_fit_max_error_m"),Fit)||!FMath::IsFinite(Fit)||Fit<0||Fit>.015)return false;
    for(const auto& Existing:RiderAttachments)if(Existing.TargetId==R.TargetId)return false;
    R.ContactFitErrorM=Fit;
    auto Load=[&](const TCHAR* FileKey,const TCHAR* HashKey,TSharedPtr<FJsonObject>& Json)->bool {
        FString File,Hash,Text;if(!R.Attachment->TryGetStringField(FileKey,File)||!R.Attachment->TryGetStringField(HashKey,Hash)||!RiderJson(File,Hash,Json,Text))return false;R.BoundJson.Add(File,Text);return true;
    };
    TSharedPtr<FJsonObject> Catalog,Profiles,Preparation;
    if(!Load(TEXT("catalog_file"),TEXT("catalog_sha256"),Catalog)||!Load(TEXT("contact_profile_file"),TEXT("contact_profile_sha256"),Profiles)||
       !Load(TEXT("prepared_manifest_file"),TEXT("prepared_manifest_sha256"),Preparation))return false;
    bool Passed=false,Ready=false;double Schema=0;const TSharedPtr<FJsonObject>* Models=nullptr;
    if(!Catalog->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Catalog->TryGetBoolField(TEXT("runtime_ready"),Ready)||!Ready||
       !Catalog->TryGetNumberField(TEXT("schema_version"),Schema)||Schema!=1||!Catalog->TryGetObjectField(TEXT("models"),Models))return false;
    const TSharedPtr<FJsonObject>* Model=nullptr;if(!(*Models)->TryGetObjectField(R.ModelId,Model))return false;R.Model=*Model;
    FString Class,PrepFile,PrepHash,ImportFile,ImportHash,Text,ProfileId;
    if(!R.Model->TryGetBoolField(TEXT("runtime_ready"),Ready)||!Ready||!R.Model->TryGetStringField(TEXT("vehicle_class"),Class)||Class!=TEXT("motorcycle")||
       !R.Model->TryGetStringField(TEXT("preparation_manifest"),PrepFile)||!R.Model->TryGetStringField(TEXT("preparation_sha256"),PrepHash)||
       PrepFile!=R.Attachment->GetStringField(TEXT("prepared_manifest_file"))||PrepHash!=R.Attachment->GetStringField(TEXT("prepared_manifest_sha256"))||
       !R.Model->TryGetStringField(TEXT("import_report"),ImportFile)||!R.Model->TryGetStringField(TEXT("import_sha256"),ImportHash)||!RiderJson(ImportFile,ImportHash,R.Import,Text))return false;
    R.BoundJson.Add(ImportFile,Text);
    FString RequestedImport,RequestedImportHash;
    if(!R.Attachment->TryGetStringField(TEXT("import_report_file"),RequestedImport)||RequestedImport!=ImportFile||!R.Attachment->TryGetStringField(TEXT("import_report_sha256"),RequestedImportHash)||RequestedImportHash!=ImportHash)return false;
    // The common importer deliberately leaves fleet playback_ready false;
    // this distinct ground adapter requires the actual import/admission proof.
    double BoundError=0;
    if(!Preparation->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Preparation->TryGetBoolField(TEXT("runtime_admission_allowed"),Ready)||!Ready||
       !R.Import->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!R.Import->TryGetBoolField(TEXT("prepared_unreal_asset"),Ready)||!Ready||
       !R.Import->TryGetBoolField(TEXT("runtime_admission_allowed"),Ready)||!Ready||!R.Import->TryGetNumberField(TEXT("maximum_import_bound_error_m"),BoundError)||!FMath::IsFinite(BoundError)||BoundError<0||BoundError>=.001)return false;
    const TArray<TSharedPtr<FJsonValue>>* Entries=nullptr;
    if(!R.Attachment->TryGetStringField(TEXT("contact_profile_id"),ProfileId)||ProfileId!=R.ModelId||!Profiles->TryGetBoolField(TEXT("complete"),Ready)||!Ready||!Profiles->TryGetArrayField(TEXT("profiles"),Entries))return false;
    for(const auto& Entry:*Entries){const auto P=Entry->AsObject();FString Id;if(P&&P->TryGetStringField(TEXT("id"),Id)&&Id==ProfileId){if(R.Profile)return false;R.Profile=P;}}
    FString ProfileKind,ProfilePrep,ProfilePrepHash,ProfileSchema;
    if(!R.Profile||!R.Profile->TryGetStringField(TEXT("schema"),ProfileSchema)||ProfileSchema!=TEXT("truthtracks_rider_asset_contacts_v1")||!R.Profile->TryGetStringField(TEXT("kind"),ProfileKind)||ProfileKind!=TEXT("motorcycle")||
       !R.Profile->TryGetStringField(TEXT("manifest_file"),ProfilePrep)||!R.Profile->TryGetStringField(TEXT("manifest_sha256"),ProfilePrepHash)||ProfilePrep!=PrepFile||ProfilePrepHash!=PrepHash)return false;
    const TSharedPtr<FJsonObject>* Parts=nullptr;const TSharedPtr<FJsonObject>* Body=nullptr;
    if(!Preparation->TryGetObjectField(TEXT("parts"),Parts)||!(*Parts)->TryGetObjectField(TEXT("Body"),Body))return false;
    FString BodyFile,BodyHash;TArray<uint8> Bytes;
    if(!R.Attachment->TryGetStringField(TEXT("body_file"),BodyFile)||!R.Attachment->TryGetStringField(TEXT("body_sha256"),BodyHash)||
       (*Body)->GetStringField(TEXT("file"))!=BodyFile||(*Body)->GetStringField(TEXT("sha256"))!=BodyHash||
       R.Profile->GetObjectField(TEXT("body"))->GetStringField(TEXT("file"))!=BodyFile||R.Profile->GetObjectField(TEXT("body"))->GetStringField(TEXT("sha256"))!=BodyHash||
       !RiderFile(BodyFile,BodyHash,128ll*1024*1024,Bytes))return false;
    FVector D;if(!RiderVector(R.Model->TryGetField(TEXT("dimensions_m")),D)||D.X<1||D.X>3||D.Y<.2||D.Y>1.5||D.Z<.5||D.Z>2)return false;
    R.Dimensions={D.X,D.Y,D.Z,0};R.Model->TryGetNumberField(TEXT("wheelbase_m"),R.Dimensions.wheelbase);
    if(!FMath::IsFinite(R.Dimensions.wheelbase)||R.Dimensions.wheelbase<0||R.Dimensions.wheelbase>D.X)return false;
    Human.RiderIndex=RiderAttachments.Num();RiderAttachments.Add(MoveTemp(R));return true;
}

bool ATruthSimulation::LoadRiderRoot(const FTruthHuman& Human,const TSharedPtr<FJsonObject>& Source) {
    if(Human.RiderIndex==INDEX_NONE)return !Source->HasField(TEXT("vehicle_root"));
    const TSharedPtr<FJsonObject>* Root=nullptr;FTruthRiderRoot Sample;
    if(!Source->TryGetObjectField(TEXT("vehicle_root"),Root)||!RiderVector((*Root)->TryGetField(TEXT("position_enu_m")),Sample.PositionM)||
       !RiderQuaternion((*Root)->TryGetField(TEXT("quaternion_xyzw")),Sample.Rotation))return false;
    auto& R=RiderAttachments[Human.RiderIndex];
    if(R.Bicycle&&(!(*Root)->TryGetNumberField(TEXT("distance_m"),Sample.DistanceM)||!FMath::IsFinite(Sample.DistanceM)||FMath::Abs(Sample.DistanceM)>10000||(R.Frames.IsEmpty()&&FMath::Abs(Sample.DistanceM)>1e-9)))return false;
    if(!R.Frames.IsEmpty()) {
        if(R.Bicycle&&FMath::Abs(FMath::Abs(Sample.DistanceM-R.Frames.Last().DistanceM)-(Sample.PositionM-R.Frames.Last().PositionM).Length())>1e-5)return false;
        const auto& Last=R.Frames.Last();if((Sample.PositionM-Last.PositionM).Length()*HumanSampleHz>R.MaximumSpeedMps+1e-5||
           Last.Rotation.AngularDistance(Sample.Rotation)*HumanSampleHz>.5+1e-5)return false;
    }
    R.Frames.Add(Sample);return true;
}

bool ATruthSimulation::RiderTransformAt(const FTruthRiderAttachment& R,double TimeS,FTransform& Out,double* PositionError,double* AngleError) const {
    if(R.Frames.Num()<2)return false;const double Sample=FMath::Clamp(TimeS,0.,HumanClipDurationS)*HumanSampleHz;
    const int32 A=FMath::Min(FMath::FloorToInt(Sample),R.Frames.Num()-2);const double U=Sample-A;
    const FVector P=FMath::Lerp(R.Frames[A].PositionM,R.Frames[A+1].PositionM,U);
    const FQuat Requested=FQuat::Slerp(R.Frames[A].Rotation,R.Frames[A+1].Rotation,U).GetNormalized();const FVector Forward=Requested.GetForwardVector();
    const auto Body=truthground::support(ContactRoad,{P.X,P.Y,P.Z},{Forward.X,Forward.Y,Forward.Z},R.Dimensions);
    if(!Body.valid)return false;const auto F=Body.rotation.forward,Up=Body.rotation.up;
    const FQuat Q=FRotationMatrix::MakeFromXZ(FVector(F.x,-F.y,F.z),FVector(Up.x,-Up.y,Up.z)).ToQuat();
    const FQuat NativeRequested(-Requested.X,Requested.Y,-Requested.Z,Requested.W);
    const double PE=FMath::Abs(P.Z-Body.position.z),AE=Q.AngularDistance(NativeRequested);
    if(PositionError)*PositionError=PE;if(AngleError)*AngleError=AE;
    if(PE>.03||AE>FMath::DegreesToRadians(1.))return false;
    Out=FTransform(Q,FVector(Body.position.x*100,-Body.position.y*100,Body.position.z*100));return true;
}

bool ATruthSimulation::BuildRiderVisuals() {
    if(RiderAttachments.IsEmpty())return true;if(!HumanSkeletalAsset){SetStatus(TEXT("Attached riders require the verified normal-human skeletal asset."));return false;}
    if(bConnectedTraffic){SetStatus(TEXT("The first motorcycle/rider fixture requires native scene mode; connected SUMO traffic is not part of this attachment prototype."));return false;}
    for(auto& R:RiderAttachments) {
        for(const auto& Existing:Humans)if(Existing.Id==R.TargetId)return false;
        if(R.Bicycle){if(!BuildBicycleRiderVisual(R))return false;continue;}
        const auto& Human=Humans[R.HumanIndex];if(R.Frames.Num()!=Human.Frames.Num())return false;
        const auto Anchors=R.Profile->GetObjectField(TEXT("anchors"));FVector A[5];
        const TCHAR* Keys[]={TEXT("seat"),TEXT("left_grip"),TEXT("right_grip"),TEXT("left_foot"),TEXT("right_foot")};
        for(int32 I=0;I<5;++I)if(!RiderVector(Anchors->TryGetField(Keys[I]),A[I]))return false;
        const double ContactTolerance=FMath::Min(.015,R.ContactFitErrorM+1e-7);
        for(int32 I=0;I<Human.Frames.Num();++I) {
            const auto& Pose=Human.Frames[I];if(Pose.State!=TEXT("motorcycle_seated"))return false;
            if((Pose.JointsM[HumanJointIndices[TEXT("hand_left")]]-A[1]).Length()>ContactTolerance||(Pose.JointsM[HumanJointIndices[TEXT("hand_right")]]-A[2]).Length()>ContactTolerance||
               (Pose.FeetM[0]-A[3]).Length()>ContactTolerance||(Pose.FeetM[1]-A[4]).Length()>ContactTolerance||!Pose.Stance[0]||!Pose.Stance[1]||
               (Pose.JointsM[HumanJointIndices[TEXT("pelvis")]]-(A[0]+FVector(0,0,.1*Human.Scale))).Length()>.015)return false;
            for(int32 Side=0;Side<2;++Side)if((Pose.JointsM[HumanJointIndices[Side==0?TEXT("ankle_left"):TEXT("ankle_right")]]-Pose.FeetM[Side]-FVector(0,0,.08*Human.Scale)).Length()>.015)return false;
            for(const auto& Segment:TArray<TPair<FString,FString>>{{TEXT("hip_left"),TEXT("knee_left")},{TEXT("knee_left"),TEXT("ankle_left")},{TEXT("hip_right"),TEXT("knee_right")},{TEXT("knee_right"),TEXT("ankle_right")}})
                if(FMath::Abs((Pose.JointsM[HumanJointIndices[Segment.Key]]-Pose.JointsM[HumanJointIndices[Segment.Value]]).Length()-.46*Human.Scale)>.015)return false;
            for(const FString& Side:TArray<FString>{TEXT("left"),TEXT("right")}) {
                if(FMath::Abs((Pose.JointsM[HumanJointIndices[TEXT("shoulder_")+Side]]-Pose.JointsM[HumanJointIndices[TEXT("elbow_")+Side]]).Length()-.30*Human.Scale)>.015||
                   FMath::Abs((Pose.JointsM[HumanJointIndices[TEXT("elbow_")+Side]]-Pose.JointsM[HumanJointIndices[TEXT("hand_")+Side]]).Length()-.28*Human.Scale)>.015)return false;
            }
            FTransform Supported;if(!RiderTransformAt(R,I/HumanSampleHz,Supported))return false;
        }
        FString MeshPath;if(!R.Model->TryGetStringField(TEXT("mesh_path"),MeshPath)||!MeshPath.StartsWith(TEXT("/Game/Vehicles/Shared/")))return false;
        const FString PackagePrefix=TEXT("Content/Vehicles/Shared/")+R.ModelId+TEXT("/");const TSharedPtr<FJsonObject>* Packages=nullptr;
        if(!R.Attachment->TryGetObjectField(TEXT("package_sha256"),Packages)||(*Packages)->Values.IsEmpty()||(*Packages)->Values.Num()>128)return false;
        FString MeshPackage,ObjectName;if(!MeshPath.Split(TEXT("."),&MeshPackage,&ObjectName))return false;const FString MeshFile=TEXT("Content/")+MeshPackage.Mid(6)+TEXT(".uasset");
        if(!(*Packages)->HasField(MeshFile))return false;
        for(const auto& Pair:(*Packages)->Values){const FString File(*Pair.Key);FString Hash;TArray<uint8> Bytes;if(!File.StartsWith(PackagePrefix)||!File.EndsWith(TEXT(".uasset"))||!Pair.Value->TryGetString(Hash)||!RiderFile(File,Hash,128ll*1024*1024,Bytes))return false;}
        auto* Asset=LoadObject<UStaticMesh>(nullptr,*MeshPath);if(!Asset)return false;
        const auto B=Asset->GetBoundingBox();const FVector D(R.Dimensions.length,R.Dimensions.width,R.Dimensions.height);
        if(!(B.GetSize()/100.).Equals(D,.025)||FMath::Abs(B.Min.Z)>.5||FMath::Abs(B.GetCenter().X)>.5||FMath::Abs(B.GetCenter().Y)>.5)return false;
        const auto ImportBody=R.Import->GetObjectField(TEXT("parts"))->GetObjectField(TEXT("Body"));const auto Slots=ImportBody->GetArrayField(TEXT("static_material_readback"));
        if(ImportBody->GetStringField(TEXT("path"))!=MeshPath||Slots.Num()!=Asset->GetStaticMaterials().Num())return false;
        for(int32 I=0;I<Slots.Num();++I) {
            const auto S=Slots[I]->AsObject();const auto* M=Asset->GetMaterial(I);
            if(!M||M->GetPathName()!=S->GetStringField(TEXT("material"))||Asset->GetStaticMaterials()[I].MaterialSlotName.ToString()!=S->GetStringField(TEXT("material_slot_name")))return false;
            FString MP,Obj;if(!M->GetPathName().Split(TEXT("."),&MP,&Obj)||!(*Packages)->HasField(TEXT("Content/")+MP.Mid(6)+TEXT(".uasset")))return false;
        }
        R.Mesh=NewObject<UStaticMeshComponent>(this);R.Mesh->SetMobility(EComponentMobility::Movable);R.Mesh->SetStaticMesh(Asset);R.Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        R.Mesh->SetRenderCustomDepth(true);R.Mesh->SetCustomDepthStencilValue(170+R.HumanIndex);R.Mesh->RegisterComponent();SceneComponents.Add(R.Mesh);
    }
    return UpdateRiderVisuals(0);
}

bool ATruthSimulation::UpdateRiderVisuals(double TimeS) {
    bool Valid=true;for(auto& R:RiderAttachments) {
        FTransform Pose;R.SubmittedValid=R.Mesh&&RiderTransformAt(R,TimeS,Pose,&R.SupportPositionErrorM,&R.SupportAngleErrorRad);R.SubmittedTimeS=TimeS;
        if(R.Mesh) {
            R.SubmittedValid&=R.Mesh->GetAttachParent()==nullptr;
            R.Mesh->SetVisibility(R.SubmittedValid);
            if(R.SubmittedValid) {
                R.Mesh->SetWorldTransform(Pose);
                // UE's normal world setter can retain a previous rotator for
                // changes below 0.0001 degrees, even while position advances.
                // These unattached explicit-clock visuals need the requested
                // rotation and renderer propagation at every shutter sample.
                R.Mesh->SetRelativeRotationExact(Pose.Rotator(),false,nullptr,ETeleportType::TeleportPhysics);
                R.Mesh->UpdateComponentToWorld(EUpdateTransformFlags::None,ETeleportType::TeleportPhysics);
                if(R.Bicycle)R.SubmittedValid&=UpdateBicycleRiderParts(R,TimeS,R.Mesh->GetComponentTransform());
            }
        }
        if(R.Bicycle&&!R.SubmittedValid)for(auto& P:R.Bicycle->Parts)if(P.Value.Mesh)P.Value.Mesh->SetVisibility(false);
        Valid&=R.SubmittedValid;
    }
    if(!Valid){bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_RIDER_ROAD_SUPPORT_FAILED time=%.9f"),TimeS);}return Valid;
}

FTruthHumanPose ATruthSimulation::AttachRiderPose(const FTruthHuman& Human,FTruthHumanPose Pose,double TimeS) const {
    if(Human.RiderIndex==INDEX_NONE)return Pose;const auto& R=RiderAttachments[Human.RiderIndex];FTransform Root;
    if(R.Bicycle&&!BicycleLocalPoseAt(R,Human,TimeS,Pose)){Pose.JointsM.Init(FVector(std::numeric_limits<double>::quiet_NaN()),15);return Pose;}
    if(R.Mesh&&R.SubmittedValid&&FMath::Abs(R.SubmittedTimeS-TimeS)<1e-8)Root=R.Mesh->GetComponentTransform();
    else if(!RiderTransformAt(R,TimeS,Root)) {Pose.JointsM.Init(FVector(std::numeric_limits<double>::quiet_NaN()),15);return Pose;}
    const auto Point=[&](FVector Local){return RiderEnu(Root.TransformPosition(RiderNative(Local)));};
    const auto Yaw=[&](double Local){const FVector V=Root.TransformVectorNoScale(FVector(FMath::Cos(Local),-FMath::Sin(Local),0));return FMath::Atan2(-V.Y,V.X);};
    for(auto& P:Pose.JointsM)P=Point(P);for(int32 I=0;I<2;++I){Pose.FeetM[I]=Point(Pose.FeetM[I]);Pose.FootYaw[I]=Yaw(Pose.FootYaw[I]);
        if(Pose.bFootFrames){Pose.FootForwardM[I]=RiderEnu(Root.TransformVectorNoScale(RiderNative(Pose.FootForwardM[I]))).GetSafeNormal();Pose.FootUpM[I]=RiderEnu(Root.TransformVectorNoScale(RiderNative(Pose.FootUpM[I]))).GetSafeNormal();}
    }Pose.Yaw=Yaw(Pose.Yaw);return Pose;
}

bool ATruthSimulation::SaveRiderProvenance() {
    if(RiderAttachments.IsEmpty())return true;auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("schema_version"),1);
    Proof->SetStringField(TEXT("scope"),TEXT("Explicit prepared low-speed motorcycle corridor, fixed pegs and static joined bike. Native sampled road-footprint plane; no traffic avoidance, balancing/tyre/suspension dynamics, wheel/steering animation, finger grip, GPU skin-contact or garment collision guarantee."));
    Proof->SetStringField(TEXT("pose_composition"),TEXT("At every explicit shutter time, interpolate requested root, verify current road support, submit exact bike component transform, then transform local rider landmarks through that actual component. Export absolute ENU joints plus separate bike transforms."));
    TArray<TSharedPtr<FJsonValue>> Assignments;int32 Index=0;
    for(const auto& R:RiderAttachments) {
        auto Assignment=MakeShared<FJsonObject>();Assignment->SetStringField(TEXT("human_id"),R.HumanId);Assignment->SetObjectField(TEXT("attachment"),R.Attachment);Assignment->SetObjectField(TEXT("model"),R.Model);
        TArray<TSharedPtr<FJsonValue>> Files;for(const auto& Pair:R.BoundJson) {
            const FString Relative=FString::Printf(TEXT("rider_proof/%d_%d.json"),int32(&R-RiderAttachments.GetData()),Index++);
            const FString Path=RunDirectory/Relative;IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true);
            if(!FFileHelper::SaveStringToFile(Pair.Value,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
            auto F=MakeShared<FJsonObject>();F->SetStringField(TEXT("source_file"),Pair.Key);F->SetStringField(TEXT("saved_file"),Relative);TArray<uint8> Bytes;if(!FFileHelper::LoadFileToArray(Bytes,*Path))return false;F->SetStringField(TEXT("sha256"),RiderHash(Bytes));Files.Add(MakeShared<FJsonValueObject>(F));
        }Assignment->SetArrayField(TEXT("preserved_json"),Files);Assignments.Add(MakeShared<FJsonValueObject>(Assignment));
    }
    Proof->SetArrayField(TEXT("assignments"),Assignments);RunManifest->SetObjectField(TEXT("rider_attachments"),Proof);
    auto Sources=MakeShared<FJsonObject>();
    for(const TCHAR* Name:{TEXT("Source/TruthTracks/TruthRiders.cpp"),TEXT("Source/TruthTracks/RiderAttachmentData.h"),TEXT("Source/TruthTracks/TruthHumans.cpp"),TEXT("Source/TruthTracks/TruthHumanSkeletal.cpp"),TEXT("Source/TruthTracks/HumanPoseData.h"),TEXT("Source/TruthTracks/GroundVehicleSupport.h")}) {
        TArray<uint8> Bytes;if(!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/Name)))return false;Sources->SetStringField(Name,RiderHash(Bytes));
    }
    Proof->SetObjectField(TEXT("native_source_sha256"),Sources);
    bool HasBicycle=false;for(const auto& R:RiderAttachments)HasBicycle|=bool(R.Bicycle);
    if(HasBicycle){
        Proof->SetStringField(TEXT("scope"),TEXT("Explicit prepared low-speed motorcycle fixed-peg and optional six-part bicycle attachments. Bicycle wheels/crank/pedals and contact IK evaluate signed supported-root travel at each shutter time. Static chain, no navigation/traffic avoidance, balancing/tyre forces or GPU shoe/skin contact certification."));
        auto BicycleSources=MakeShared<FJsonObject>();TArray<uint8> Bytes;
        const FString Name=TEXT("Source/TruthTracks/TruthRiderParts.cpp");if(!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/Name)))return false;BicycleSources->SetStringField(Name,RiderHash(Bytes));Proof->SetObjectField(TEXT("bicycle_native_source_sha256"),BicycleSources);Proof->SetNumberField(TEXT("bicycle_attachment_version"),1);
    }
    RiderPoseFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("rider_vehicle_poses.jsonl"))));
    if(bExportRgb)RiderSampleFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("rider_render_samples.jsonl"))));
    return bool(RiderPoseFile)&&(!bExportRgb||bool(RiderSampleFile));
}

void ATruthSimulation::SampleRiderTracks(double TimeS,FString& TrackLines) {
    for(const auto& R:RiderAttachments) {
        FTransform Pose,A,B;if(!RiderTransformAt(R,TimeS,Pose)){bDatasetWriteError=true;continue;}const FVector P=RiderEnu(Pose.GetLocation());
        const double TA=FMath::Max(0.,TimeS-.001),TB=FMath::Min(HumanClipDurationS,TimeS+.001);FVector V=FVector::ZeroVector;
        if(TB>TA&&RiderTransformAt(R,TA,A)&&RiderTransformAt(R,TB,B))V=RiderEnu(B.GetLocation()-A.GetLocation())/(TB-TA);
        auto Noise=[this](){const double U=FMath::Max(double(NoiseRandom.FRand()),1e-8);return FMath::Sqrt(-2*FMath::Loge(U))*FMath::Cos(2*PI*NoiseRandom.FRand())*NoiseSigmaM;};
        TrackLines+=FString::Printf(TEXT("%d,%.9f,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n"),Frame,TimeS,*R.TargetId,R.Bicycle?TEXT("bicycle"):TEXT("motorcycle"),P.X,P.Y,P.Z,V.X,V.Y,V.Z,P.X+Noise(),P.Y+Noise(),P.Z+Noise());
        auto Record=MakeShared<FJsonObject>();Record->SetNumberField(TEXT("frame"),Frame);Record->SetNumberField(TEXT("time_s"),TimeS);Record->SetStringField(TEXT("target_id"),R.TargetId);Record->SetStringField(TEXT("model_id"),R.ModelId);
        Record->SetArrayField(TEXT("position_enu_m"),RiderArray(P));Record->SetArrayField(TEXT("quaternion_xyzw"),RiderQuat(Pose.GetRotation()));bDatasetWriteError|=!RiderWrite(RiderPoseFile.Get(),Record);
    }
}

void ATruthSimulation::RecordRiderRenderSample(int32 FrameIndex,int32 SampleIndex,double TimeS) {
    if(!RiderSampleFile)return;
    for(const auto& R:RiderAttachments) {
        FTransform Expected;const bool Evaluated=RiderTransformAt(R,TimeS,Expected);const bool Present=R.Mesh&&R.Mesh->IsVisible();
        const FTransform Actual=R.Mesh?R.Mesh->GetComponentTransform():FTransform::Identity;
        const double PositionError=Evaluated?(Actual.GetLocation()-Expected.GetLocation()).Length()/100.:1e9,AngleError=Evaluated?Actual.GetRotation().AngularDistance(Expected.GetRotation()):1e9;
        bool Valid=Present&&R.SubmittedValid&&Evaluated&&FMath::Abs(TimeS-R.SubmittedTimeS)<1e-8&&PositionError<1e-6&&AngleError<1e-6&&Actual.GetScale3D().Equals(FVector::OneVector,1e-8);
        auto Record=MakeShared<FJsonObject>();Record->SetNumberField(TEXT("frame"),FrameIndex);Record->SetNumberField(TEXT("sample"),SampleIndex);Record->SetNumberField(TEXT("time_s"),TimeS);Record->SetNumberField(TEXT("actual_time_s"),R.SubmittedTimeS);
        Record->SetStringField(TEXT("target_id"),R.TargetId);Record->SetStringField(TEXT("human_id"),R.HumanId);Record->SetArrayField(TEXT("actual_position_enu_m"),RiderArray(RiderEnu(Actual.GetLocation())));Record->SetArrayField(TEXT("actual_quaternion_xyzw"),RiderQuat(Actual.GetRotation()));
        Record->SetNumberField(TEXT("component_position_error_m"),PositionError);Record->SetNumberField(TEXT("component_angle_error_rad"),AngleError);Record->SetNumberField(TEXT("requested_support_position_error_m"),R.SupportPositionErrorM);Record->SetNumberField(TEXT("requested_support_angle_error_rad"),R.SupportAngleErrorRad);
        const auto& Human=Humans[R.HumanIndex];const auto Pose=HumanPoseAt(Human,TimeS);TArray<TSharedPtr<FJsonValue>> Joints,Feet;
        for(const auto& P:Pose.JointsM){Valid&=!P.ContainsNaN();Joints.Add(MakeShared<FJsonValueArray>(RiderArray(P)));}
        for(int32 I=0;I<2;++I)Feet.Add(MakeShared<FJsonValueArray>(RiderArray(Pose.FeetM[I])));
        Record->SetArrayField(TEXT("joints_enu_m"),Joints);Record->SetArrayField(R.Bicycle?TEXT("pedal_contact_targets_enu_m"):TEXT("peg_contact_targets_enu_m"),Feet);
        if(R.Bicycle)Valid&=RecordBicycleRiderParts(R,TimeS,Record);
        auto Bones=MakeShared<FJsonObject>();double BoneError=0;
        if(!Human.SkeletalMesh)Valid=false;
        else for(const FString& Joint:TArray<FString>{TEXT("hand_left"),TEXT("hand_right"),TEXT("pelvis")}) {
            const FVector P=RiderEnu(Human.SkeletalMesh->GetBoneLocation(FName(*Joint),EBoneSpaces::WorldSpace));
            BoneError=FMath::Max(BoneError,(P-Pose.JointsM[HumanJointIndices[Joint]]).Length());Bones->SetArrayField(Joint,RiderArray(P));Valid&=!P.ContainsNaN();
        }
        Record->SetObjectField(TEXT("actual_bone_heads_enu_m"),Bones);Record->SetNumberField(TEXT("maximum_checked_bone_head_error_m"),BoneError);Valid&=BoneError<1e-4;
        Record->SetArrayField(TEXT("actual_scale_xyz"),RiderArray(Actual.GetScale3D()));
        Record->SetBoolField(TEXT("component_present"),Present);Record->SetBoolField(TEXT("submitted_valid"),R.SubmittedValid);Record->SetBoolField(TEXT("independent_native_evaluation_valid"),Evaluated);
        Record->SetBoolField(TEXT("passed"),Valid);
        // Serialize the actual first invalid submission before latching the
        // export failure. A boolean short circuit must not erase its evidence.
        const bool Written=RiderWrite(RiderSampleFile.Get(),Record);
        if(!Valid||!Written)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_RIDER_SAMPLE_INVALID frame=%d sample=%d time=%.17g actual=%.17g present=%d submitted=%d evaluated=%d position_error_m=%.17g angle_error_rad=%.17g bone_error_m=%.17g scale=(%.17g,%.17g,%.17g) written=%d"),
            FrameIndex,SampleIndex,TimeS,R.SubmittedTimeS,Present?1:0,R.SubmittedValid?1:0,Evaluated?1:0,PositionError,AngleError,BoneError,Actual.GetScale3D().X,Actual.GetScale3D().Y,Actual.GetScale3D().Z,Written?1:0);
        bDatasetWriteError|=!Valid||!Written;
    }
}
