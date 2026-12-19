// Original MIT. Optional hash-bound articulated bicycle visual/contact adapter.
// Staged only: no tyre/balance/chain dynamics or GPU shoe-contact claim.
#include "TruthSimulation.h"
#include "Components/StaticMeshComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInterface.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END
namespace {
const TArray<FString>& BPRoles(){static const TArray<FString> V={TEXT("Frame"),TEXT("FrontWheel"),TEXT("RearWheel"),TEXT("Crank"),TEXT("LeftPedal"),TEXT("RightPedal")};return V;}
FString BPHash(const TArray<uint8>& B){uint8 D[SHA256_DIGEST_LENGTH];return SHA256(B.GetData(),B.Num(),D)?BytesToHex(D,SHA256_DIGEST_LENGTH).ToLower():FString();}
bool BPString(const TSharedPtr<FJsonObject>& O,const TCHAR* K,FString& V){return O&&O->TryGetStringField(K,V)&&!V.IsEmpty();}
bool BPNumber(const TSharedPtr<FJsonObject>& O,const TCHAR* K,double& V,double Low,double High){return O&&O->TryGetNumberField(K,V)&&FMath::IsFinite(V)&&V>=Low&&V<=High;}
bool BPTrue(const TSharedPtr<FJsonObject>& O,const TCHAR* K){bool V=false;return O&&O->TryGetBoolField(K,V)&&V;}
TSharedPtr<FJsonObject> BPObject(const TSharedPtr<FJsonObject>& O,const TCHAR* K){const TSharedPtr<FJsonObject>* V=nullptr;return O&&O->TryGetObjectField(K,V)?*V:nullptr;}
bool BPVector(const TSharedPtr<FJsonValue>& V,FVector& Out){const TArray<TSharedPtr<FJsonValue>>* A=nullptr;double N[3];if(!V||!V->TryGetArray(A)||A->Num()!=3)return false;for(int32 I=0;I<3;++I)if(!(*A)[I]->TryGetNumber(N[I])||!FMath::IsFinite(N[I])||FMath::Abs(N[I])>1e6)return false;Out=FVector(N[0],N[1],N[2]);return true;}
bool BPFile(const FString& Relative,const FString& Hash,int64 Limit,TArray<uint8>& Bytes){
    if(Relative.IsEmpty()||!FPaths::IsRelative(Relative)||Hash.Len()!=64)return false;
    for(TCHAR C:Hash)if(!FChar::IsDigit(C)&&(C<'a'||C>'f'))return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),Path=FPaths::ConvertRelativePathToFull(Root/Relative);
    const int64 Size=IFileManager::Get().FileSize(*Path);return FPaths::IsUnderDirectory(Path,Root)&&Size>0&&Size<=Limit&&FFileHelper::LoadFileToArray(Bytes,*Path)&&BPHash(Bytes)==Hash;
}
bool BPJson(const FString& File,const FString& Hash,TSharedPtr<FJsonObject>& O,FString& Text){TArray<uint8> Bytes;return BPFile(File,Hash,8ll*1024*1024,Bytes)&&FFileHelper::LoadFileToString(Text,*(FPaths::ProjectDir()/File))&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),O)&&O.IsValid();}
bool BPRef(FTruthRiderAttachment& R,const TSharedPtr<FJsonObject>& Parent,const TCHAR* Key,TSharedPtr<FJsonObject>& Out){auto Ref=BPObject(Parent,Key);FString File,Hash,Text;if(!BPString(Ref,TEXT("file"),File)||!BPString(Ref,TEXT("sha256"),Hash)||!BPJson(File,Hash,Out,Text))return false;R.BoundJson.Add(File,Text);return true;}
bool BPAttachedJson(FTruthRiderAttachment& R,const TCHAR* FileKey,const TCHAR* HashKey,TSharedPtr<FJsonObject>& Out){FString File,Hash,Text;if(!BPString(R.Attachment,FileKey,File)||!BPString(R.Attachment,HashKey,Hash)||!BPJson(File,Hash,Out,Text))return false;R.BoundJson.Add(File,Text);return true;}
bool BPMatchesRef(const TSharedPtr<FJsonObject>& Parent,const TCHAR* Key,const FString& File,const FString& Hash){auto R=BPObject(Parent,Key);FString F,H;return BPString(R,TEXT("file"),F)&&BPString(R,TEXT("sha256"),H)&&F==File&&H==Hash;}
bool BPKeys(const TSharedPtr<FJsonObject>& O){if(!O||O->Values.Num()!=6)return false;for(const auto& K:BPRoles())if(!O->HasField(K))return false;return true;}
FVector BPNative(FVector V){return FVector(V.X*100,-V.Y*100,V.Z*100);}
FVector BPEnu(FVector V){return FVector(V.X/100,-V.Y/100,V.Z/100);}
TArray<TSharedPtr<FJsonValue>> BPArray(FVector V){return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};}
TArray<TSharedPtr<FJsonValue>> BPQuat(FQuat Q){return {MakeShared<FJsonValueNumber>(-Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(-Q.Z),MakeShared<FJsonValueNumber>(Q.W)};}
bool BPDistance(const FTruthRiderAttachment& R,double Time,double Hz,double Duration,double& Distance){if(R.Frames.Num()<2||!FMath::IsFinite(Time))return false;const double S=FMath::Clamp(Time,0.,Duration)*Hz;const int32 I=FMath::Min(FMath::FloorToInt(S),R.Frames.Num()-2);Distance=FMath::Lerp(R.Frames[I].DistanceM,R.Frames[I+1].DistanceM,S-I);return FMath::IsFinite(Distance);}
bool BPTwoBone(FVector Root,FVector Target,double First,double Second,FVector Pole,FVector& Joint){
    const FVector Delta=Target-Root;const double Span=Delta.Length();if(!FMath::IsFinite(Span)||Span>First+Second+1e-8||Span<FMath::Abs(First-Second)+1e-8)return false;
    const FVector Along=Delta/Span;FVector Bend=Pole-Along*FVector::DotProduct(Pole,Along);
    if(Bend.Length()<1e-8){FVector Axis=FVector::ForwardVector;double Best=FMath::Abs(Along.X);if(FMath::Abs(Along.Y)<Best){Axis=FVector::RightVector;Best=FMath::Abs(Along.Y);}if(FMath::Abs(Along.Z)<Best)Axis=FVector::UpVector;Bend=Axis-Along*FVector::DotProduct(Axis,Along);}
    if(!Bend.Normalize())return false;const double A=(First*First-Second*Second+Span*Span)/(2*Span),H=FMath::Sqrt(FMath::Max(0.,First*First-A*A));Joint=Root+Along*A+Bend*H;return !Joint.ContainsNaN();
}
FTransform BPPartPose(const FTruthBicycleRider& B,const FString& PartRole,double Distance){
    const auto& P=B.Parts[PartRole];FVector Position=P.PivotM;double Angle=0;
    const double CrankAngle=Distance/B.RearRadiusM/B.GearRatio;
    if(PartRole==TEXT("FrontWheel"))Angle=Distance/B.FrontRadiusM;
    else if(PartRole==TEXT("RearWheel"))Angle=Distance/B.RearRadiusM;
    else if(PartRole==TEXT("Crank"))Angle=CrankAngle;
    else if(PartRole==TEXT("LeftPedal")||PartRole==TEXT("RightPedal"))Position=B.CrankM+FQuat(FVector(0,1,0),CrankAngle).RotateVector(Position-B.CrankM);
    return FTransform(FQuat(FVector(0,1,0),Angle),BPNative(Position));
}
}

bool ATruthSimulation::LoadBicycleRiderAttachment(FTruthHuman& Human,int32 HumanIndex,const TSharedPtr<FJsonObject>& Actor,const TSharedPtr<FJsonObject>& Clip){
    auto A=BPObject(Actor,TEXT("attachment"));FString Kind,Motion,Coordinates,Pack,Target,ModelId;double Version=0,Low=0,High=0,Speed=0,Fit=0;
    if(!A||!BPNumber(Clip,TEXT("attachment_version"),Version,1,1)||RiderAttachments.Num()>=8||!BPString(A,TEXT("kind"),Kind)||Kind!=TEXT("bicycle_articulated_visual")||!BPString(A,TEXT("motion"),Motion)||Motion!=TEXT("bicycle_pedaling_v1")||!BPString(A,TEXT("coordinates"),Coordinates)||Coordinates!=TEXT("vehicle_flu_m")||!BPString(A,TEXT("target_id"),Target)||!Target.StartsWith(TEXT("rider_vehicle_"))||Target.Len()>64||Target.Contains(TEXT(","))||Target.Contains(TEXT("\n"))||!BPString(A,TEXT("model_id"),ModelId)||!BPString(A,TEXT("visual_pack_id"),Pack)||Pack.Len()>64||!BPNumber(A,TEXT("max_speed_mps"),Speed,.01,8)||!BPNumber(A,TEXT("contact_fit_max_error_m"),Fit,0,.015)||!BPNumber(A,TEXT("stature_min_m"),Low,1.8,2)||!BPNumber(A,TEXT("stature_max_m"),High,Low,2)||Human.Scale*1.75<Low||Human.Scale*1.75>High)return false;
    for(TCHAR C:Pack)if(!FChar::IsAlnum(C)&&C!='_')return false;
    for(const auto& Existing:RiderAttachments)if(Existing.TargetId==Target)return false;
    FTruthRiderAttachment R;R.HumanId=Human.Id;R.HumanIndex=HumanIndex;R.TargetId=Target;R.ModelId=ModelId;R.Attachment=A;R.MaximumSpeedMps=Speed;R.ContactFitErrorM=Fit;R.Bicycle=MakeShared<FTruthBicycleRider>();auto& B=*R.Bicycle;
    TSharedPtr<FJsonObject> Catalog,Preparation,Admission,Profile,Recipe,OriginalReview,Partition,Equivalence,ParentProfile,ParentPreparation;
    if(!BPAttachedJson(R,TEXT("catalog_file"),TEXT("catalog_sha256"),Catalog)||!BPAttachedJson(R,TEXT("prepared_manifest_file"),TEXT("prepared_manifest_sha256"),Preparation)||!BPAttachedJson(R,TEXT("import_report_file"),TEXT("import_report_sha256"),R.Import)||!BPAttachedJson(R,TEXT("contact_profile_file"),TEXT("contact_profile_sha256"),Profile)||!BPAttachedJson(R,TEXT("admission_file"),TEXT("admission_sha256"),Admission))return false;
    auto Models=BPObject(Catalog,TEXT("models"));R.Model=BPObject(Models,*ModelId);FString VehicleClass,Id,Schema,Scope;double Bound=0;
    if(!BPTrue(Catalog,TEXT("passed"))||!BPTrue(Catalog,TEXT("runtime_ready"))||!BPTrue(R.Model,TEXT("runtime_ready"))||!BPString(R.Model,TEXT("vehicle_class"),VehicleClass)||VehicleClass!=TEXT("bicycle")||!BPTrue(Preparation,TEXT("passed"))||!BPTrue(Preparation,TEXT("runtime_admission_allowed"))||!BPString(Preparation,TEXT("id"),Id)||Id!=Pack||!BPTrue(R.Import,TEXT("passed"))||!BPTrue(R.Import,TEXT("prepared_unreal_asset"))||!BPTrue(R.Import,TEXT("runtime_admission_allowed"))||!BPNumber(R.Import,TEXT("maximum_import_bound_error_m"),Bound,0,.000999999)||!BPString(R.Import,TEXT("id"),Id)||Id!=Pack)return false;
    if(!BPString(Admission,TEXT("schema"),Schema)||Schema!=TEXT("truthtracks_bicycle_pack_admission_v1")||!BPTrue(Admission,TEXT("passed"))||!BPTrue(Admission,TEXT("material_specs_unchanged"))||!BPTrue(Admission,TEXT("source_rest_pose_unchanged"))||!BPString(Admission,TEXT("runtime_scope"),Scope)||Scope!=TEXT("optional_articulated_bicycle")||!BPString(Admission,TEXT("pack_id"),Id)||Id!=Pack||!BPString(Admission,TEXT("parent_static_model_id"),Id)||Id!=ModelId||!BPMatchesRef(Admission,TEXT("prepared_manifest"),A->GetStringField(TEXT("prepared_manifest_file")),A->GetStringField(TEXT("prepared_manifest_sha256"))))return false;
    if(!BPRef(R,Admission,TEXT("recipe"),Recipe)||!BPTrue(Recipe,TEXT("runtime_admission_allowed"))||!BPString(Recipe,TEXT("id"),Id)||Id!=Pack||!BPRef(R,Admission,TEXT("original_native_review"),OriginalReview)||!BPTrue(OriginalReview,TEXT("passed"))||!BPTrue(OriginalReview,TEXT("prepared_unreal_asset"))||!BPNumber(OriginalReview,TEXT("maximum_import_bound_error_m"),Bound,0,.000999999)||!BPRef(R,Admission,TEXT("partition"),Partition)||!BPTrue(Partition,TEXT("partition_complete"))||!BPRef(R,Admission,TEXT("actual_fbx_equivalence"),Equivalence)||!BPTrue(Equivalence,TEXT("passed"))||!BPTrue(Equivalence,TEXT("all_material_specs_identical")))return false;
    FString RecipeFile,RecipeHash,ImportRecipeHash,License,Author;
    if(!BPString(Preparation,TEXT("recipe_file"),RecipeFile)||!BPString(Preparation,TEXT("recipe_sha256"),RecipeHash)||!BPMatchesRef(Admission,TEXT("recipe"),RecipeFile,RecipeHash)||!BPString(R.Import,TEXT("recipe_sha256"),ImportRecipeHash)||ImportRecipeHash!=RecipeHash)return false;
    const auto Rights=BPObject(Preparation,TEXT("rights"));bool RightsPending=true;const TArray<TSharedPtr<FJsonValue>>* Conflicts=nullptr;
    if(!Rights||!BPString(Rights,TEXT("license_id"),License)||(License!=TEXT("CC0-1.0")&&License!=TEXT("CC-BY-3.0")&&License!=TEXT("CC-BY-4.0"))||!Rights->TryGetBoolField(TEXT("third_party_rights_pending"),RightsPending)||RightsPending||!Rights->TryGetArrayField(TEXT("conflicting_terms"),Conflicts)||!Conflicts->IsEmpty()||(License!=TEXT("CC0-1.0")&&!BPString(Rights,TEXT("author"),Author)))return false;
    const auto PParts=BPObject(Preparation,TEXT("parts")),IParts=BPObject(R.Import,TEXT("parts")),OldParts=BPObject(OriginalReview,TEXT("parts"));
    if(!BPKeys(PParts)||!BPKeys(IParts)||!BPKeys(OldParts)||!BPString(Profile,TEXT("schema"),Schema)||Schema!=TEXT("truthtracks_bicycle_articulation_profile_v1")||!BPString(Profile,TEXT("id"),Id)||Id!=ModelId||!BPString(Profile,TEXT("visual_pack_id"),Id)||Id!=Pack||!BPMatchesRef(Profile,TEXT("prepared_manifest"),A->GetStringField(TEXT("prepared_manifest_file")),A->GetStringField(TEXT("prepared_manifest_sha256")))||!BPMatchesRef(Profile,TEXT("admission"),A->GetStringField(TEXT("admission_file")),A->GetStringField(TEXT("admission_sha256")))||!BPRef(R,Profile,TEXT("parent_contact_profile"),ParentProfile)||!BPRef(R,Profile,TEXT("parent_static_manifest"),ParentPreparation))return false;
    FString ParentFile,ParentHash;
    if(!BPString(R.Model,TEXT("preparation_manifest"),ParentFile)||!BPString(R.Model,TEXT("preparation_sha256"),ParentHash)||!BPMatchesRef(Profile,TEXT("parent_static_manifest"),ParentFile,ParentHash)||!BPTrue(ParentPreparation,TEXT("passed")))return false;
    auto ParentBody=BPObject(BPObject(ParentPreparation,TEXT("parts")),TEXT("Body")),ProfileBody=BPObject(Profile,TEXT("parent_static_body"));FString File,Hash,ExpectedHash;
    if(!BPString(ParentBody,TEXT("file"),File)||!BPString(ParentBody,TEXT("sha256"),Hash)||!BPString(ProfileBody,TEXT("sha256"),ExpectedHash)||Hash!=ExpectedHash||!BPString(Admission,TEXT("parent_static_body_sha256"),ExpectedHash)||Hash!=ExpectedHash)return false;
    TArray<uint8> Bytes;if(!BPFile(File,Hash,32ll*1024*1024,Bytes))return false;
    const auto Pivots=BPObject(Profile,TEXT("pivots_flu_m")),Radii=BPObject(Profile,TEXT("wheel_radii_m")),Anchors=BPObject(Profile,TEXT("anchors")),Contacts=BPObject(Profile,TEXT("pedal_contacts"));
    FVector D;if(!BPKeys(Pivots)||!Anchors||!Contacts||!Radii||!BPNumber(Radii,TEXT("FrontWheel"),B.FrontRadiusM,.15,.55)||!BPNumber(Radii,TEXT("RearWheel"),B.RearRadiusM,.15,.55)||!BPNumber(Profile,TEXT("wheel_turns_per_crank_turn"),B.GearRatio,.5,6)||!BPNumber(Profile,TEXT("torso_lean_deg"),B.TorsoLeanDeg,0,55)||!BPVector(Anchors->TryGetField(TEXT("seat")),B.SeatM)||!BPVector(Anchors->TryGetField(TEXT("left_grip")),B.GripsM[0])||!BPVector(Anchors->TryGetField(TEXT("right_grip")),B.GripsM[1])||!BPVector(R.Model->TryGetField(TEXT("dimensions_m")),D)||D.X<1||D.X>3||D.Y<.2||D.Y>1.5||D.Z<.5||D.Z>2)return false;
    R.Dimensions={D.X,D.Y,D.Z,0};if(!BPNumber(Profile,TEXT("wheelbase_m"),R.Dimensions.wheelbase,.1,D.X))return false;
    for(const FString& PartRole:BPRoles()){
        FTruthBicyclePart P;auto Part=BPObject(PParts,*PartRole),Imported=BPObject(IParts,*PartRole),Reviewed=BPObject(OldParts,*PartRole);FString F,H,RH;
        if(!BPVector(Pivots->TryGetField(PartRole),P.PivotM)||!BPString(Part,TEXT("file"),F)||!BPString(Part,TEXT("sha256"),H)||!BPString(Imported,TEXT("sha256"),RH)||H!=RH||!BPString(Reviewed,TEXT("sha256"),RH)||H!=RH||!BPFile(F,H,32ll*1024*1024,Bytes)||!BPString(Imported,TEXT("path"),P.MeshPath)||!P.MeshPath.StartsWith(TEXT("/Game/Vehicles/Shared/")+Pack+TEXT("/")))return false;
        FVector Declared;if(!BPVector(Part->TryGetField(TEXT("position_flu_m")),Declared)||!Declared.Equals(P.PivotM,2e-7))return false;
        const TArray<TSharedPtr<FJsonValue>>* Bounds=nullptr;if(!Part->TryGetArrayField(TEXT("bounds_local_m"),Bounds)||Bounds->Num()!=2||!BPVector((*Bounds)[0],P.MinM)||!BPVector((*Bounds)[1],P.MaxM)||P.MinM.X>P.MaxM.X||P.MinM.Y>P.MaxM.Y||P.MinM.Z>P.MaxM.Z)return false;
        B.Parts.Add(PartRole,MoveTemp(P));
    }
    if(!B.Parts[TEXT("Frame")].PivotM.IsNearlyZero(1e-9)||FMath::Abs(B.Parts[TEXT("FrontWheel")].PivotM.X-B.Parts[TEXT("RearWheel")].PivotM.X-R.Dimensions.wheelbase)>1e-6)return false;B.CrankM=B.Parts[TEXT("Crank")].PivotM;
    for(int32 Side=0;Side<2;++Side){auto C=BPObject(Contacts,Side==0?TEXT("left"):TEXT("right"));if(!C||!BPVector(C->TryGetField(TEXT("offset_flu_m")),B.PedalOffsetsM[Side])||B.PedalOffsetsM[Side].Length()>.04||!BPVector(C->TryGetField(TEXT("up_flu")),B.PedalUp[Side])||FMath::Abs(B.PedalUp[Side].SizeSquared()-1)>1e-5||B.PedalUp[Side].Z<.8)return false;B.PedalUp[Side].Normalize();}
    B.PackId=Pack;B.Profile=Profile;B.Preparation=Preparation;B.Admission=Admission;R.Profile=Profile;
    Human.RiderIndex=RiderAttachments.Num();RiderAttachments.Add(MoveTemp(R));return true;
}

bool ATruthSimulation::BicycleLocalPoseAt(const FTruthRiderAttachment& R,const FTruthHuman& Human,double TimeS,FTruthHumanPose& Pose) const {
    if(!R.Bicycle)return false;double Distance=0;if(!BPDistance(R,TimeS,HumanSampleHz,HumanClipDurationS,Distance))return false;const auto& B=*R.Bicycle;
    const double Scale=Human.Scale,Theta=Distance/B.RearRadiusM/B.GearRatio,Lean=FMath::DegreesToRadians(B.TorsoLeanDeg);const FVector Torso(FMath::Sin(Lean),0,FMath::Cos(Lean)),Pelvis=B.SeatM+FVector(0,0,.1*Scale);
    Pose.JointsM.SetNum(15);const auto Put=[&](const FString& Name,FVector P){Pose.JointsM[HumanJointIndices[Name]]=P;};
    Put(TEXT("pelvis"),Pelvis);Put(TEXT("neck"),Pelvis+Torso*(.49*Scale));Put(TEXT("head"),Pelvis+Torso*(.625*Scale));
    for(int32 Side=0;Side<2;++Side){const FString S=Side==0?TEXT("left"):TEXT("right"),PartRole=Side==0?TEXT("LeftPedal"):TEXT("RightPedal");const double Sign=Side==0?1.:-1.;
        const FVector Pedal=B.CrankM+FQuat(FVector(0,1,0),Theta).RotateVector(B.Parts[PartRole].PivotM-B.CrankM),Sole=Pedal+B.PedalOffsetsM[Side],Up=B.PedalUp[Side];
        const FVector Hip=Pelvis+FVector(0,Sign*.09*Scale,0),Ankle=Sole+Up*(.08*Scale),Shoulder=Pelvis+Torso*(.435*Scale)+FVector(0,Sign*.19*Scale,0),Hand=B.GripsM[Side];FVector Knee,Elbow;
        if(!BPTwoBone(Hip,Ankle,.46*Scale,.46*Scale,FVector::ForwardVector,Knee)||!BPTwoBone(Shoulder,Hand,.30*Scale,.28*Scale,FVector(0,Sign,-.2),Elbow))return false;
        Put(TEXT("hip_")+S,Hip);Put(TEXT("knee_")+S,Knee);Put(TEXT("ankle_")+S,Ankle);Put(TEXT("shoulder_")+S,Shoulder);Put(TEXT("elbow_")+S,Elbow);Put(TEXT("hand_")+S,Hand);
        Pose.FeetM[Side]=Sole;Pose.Stance[Side]=true;Pose.FootYaw[Side]=0;Pose.FootUpM[Side]=Up;Pose.FootForwardM[Side]=(FVector::ForwardVector-Up*Up.X).GetSafeNormal();
    }
    Pose.State=TEXT("bicycle_pedaling");Pose.Yaw=0;Pose.bFootFrames=true;return true;
}

bool ATruthSimulation::BuildBicycleRiderVisual(FTruthRiderAttachment& R){
    if(!R.Bicycle||!HumanSkeletalAsset)return false;auto& B=*R.Bicycle;const auto& Human=Humans[R.HumanIndex];if(R.Frames.Num()!=Human.Frames.Num())return false;
    for(int32 I=0;I<Human.Frames.Num();++I){FTruthHumanPose Expected;if(!BicycleLocalPoseAt(R,Human,I/HumanSampleHz,Expected)||Human.Frames[I].State!=TEXT("bicycle_pedaling"))return false;for(int32 J=0;J<15;++J)if(!Human.Frames[I].JointsM[J].Equals(Expected.JointsM[J],1e-6))return false;for(int32 S=0;S<2;++S)if(!Human.Frames[I].FeetM[S].Equals(Expected.FeetM[S],1e-6)||!Human.Frames[I].Stance[S])return false;FTransform Supported;if(!RiderTransformAt(R,I/HumanSampleHz,Supported))return false;}
    const auto Packages=BPObject(R.Attachment,TEXT("package_sha256"));const FString Prefix=TEXT("Content/Vehicles/Shared/")+B.PackId+TEXT("/");if(!Packages||Packages->Values.IsEmpty()||Packages->Values.Num()>128)return false;int64 Total=0;
    for(const auto& Pair:Packages->Values){FString File(*Pair.Key),Hash;TArray<uint8> Bytes;if(!File.StartsWith(Prefix)||!File.EndsWith(TEXT(".uasset"))||!Pair.Value->TryGetString(Hash)||!BPFile(File,Hash,128ll*1024*1024,Bytes))return false;Total+=Bytes.Num();if(Total>512ll*1024*1024)return false;}
    auto IParts=BPObject(R.Import,TEXT("parts"));
    for(const FString& PartRole:BPRoles()){
        auto& P=B.Parts[PartRole];FString Package,Object;if(!P.MeshPath.Split(TEXT("."),&Package,&Object)||!Packages->HasField(TEXT("Content/")+Package.Mid(6)+TEXT(".uasset")))return false;
        auto* Asset=LoadObject<UStaticMesh>(nullptr,*P.MeshPath);if(!Asset)return false;const auto Bounds=Asset->GetBoundingBox();const FVector ExpectedMin(P.MinM.X,-P.MaxM.Y,P.MinM.Z),ExpectedMax(P.MaxM.X,-P.MinM.Y,P.MaxM.Z);if(!(Bounds.Min/100.).Equals(ExpectedMin,.001)||!(Bounds.Max/100.).Equals(ExpectedMax,.001))return false;
        auto Imported=BPObject(IParts,*PartRole);const TArray<TSharedPtr<FJsonValue>>* Slots=nullptr;if(!Imported->TryGetArrayField(TEXT("static_material_readback"),Slots)||Slots->Num()!=Asset->GetStaticMaterials().Num())return false;
        for(int32 I=0;I<Slots->Num();++I){auto S=(*Slots)[I]->AsObject();FString Material,Slot;auto* M=Asset->GetMaterial(I);if(!BPString(S,TEXT("material"),Material)||!BPString(S,TEXT("material_slot_name"),Slot)||!M||M->GetPathName()!=Material||Asset->GetStaticMaterials()[I].MaterialSlotName.ToString()!=Slot)return false;FString MP,MO;if(!Material.Split(TEXT("."),&MP,&MO)||!Packages->HasField(TEXT("Content/")+MP.Mid(6)+TEXT(".uasset")))return false;}
        P.Mesh=NewObject<UStaticMeshComponent>(this);P.Mesh->SetMobility(EComponentMobility::Movable);P.Mesh->SetStaticMesh(Asset);P.Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);P.Mesh->SetRenderCustomDepth(true);P.Mesh->SetCustomDepthStencilValue(170+R.HumanIndex);P.Mesh->RegisterComponent();SceneComponents.Add(P.Mesh);if(PartRole==TEXT("Frame"))R.Mesh=P.Mesh;
    }
    return true;
}

bool ATruthSimulation::UpdateBicycleRiderParts(FTruthRiderAttachment& R,double TimeS,const FTransform& Root){
    if(!R.Bicycle)return true;double Distance=0;if(!BPDistance(R,TimeS,HumanSampleHz,HumanClipDurationS,Distance))return false;bool Valid=true;
    for(const FString& PartRole:BPRoles()){auto& P=R.Bicycle->Parts[PartRole];if(!P.Mesh||P.Mesh->GetAttachParent()){Valid=false;continue;}const FTransform World=BPPartPose(*R.Bicycle,PartRole,Distance)*Root;P.Mesh->SetWorldTransform(World);P.Mesh->SetRelativeRotationExact(World.Rotator(),false,nullptr,ETeleportType::TeleportPhysics);P.Mesh->UpdateComponentToWorld(EUpdateTransformFlags::None,ETeleportType::TeleportPhysics);P.Mesh->SetVisibility(true);P.SubmittedWorld=World;}
    if(!Valid)for(auto& Pair:R.Bicycle->Parts)if(Pair.Value.Mesh)Pair.Value.Mesh->SetVisibility(false);return Valid;
}

bool ATruthSimulation::RecordBicycleRiderParts(const FTruthRiderAttachment& R,double TimeS,const TSharedRef<FJsonObject>& Record) const {
    if(!R.Bicycle)return true;double Distance=0;if(!R.Mesh||!BPDistance(R,TimeS,HumanSampleHz,HumanClipDurationS,Distance))return false;const auto& B=*R.Bicycle;const FTransform Root=R.Mesh->GetComponentTransform();bool Valid=true;TArray<TSharedPtr<FJsonValue>> Parts;
    for(const FString& PartRole:BPRoles()){const auto& P=B.Parts[PartRole];const FTransform Expected=BPPartPose(B,PartRole,Distance)*Root,Actual=P.Mesh?P.Mesh->GetComponentTransform():FTransform::Identity;const double PE=(Expected.GetLocation()-Actual.GetLocation()).Length()/100.,AE=Expected.GetRotation().AngularDistance(Actual.GetRotation());const bool Present=P.Mesh&&P.Mesh->IsVisible()&&P.Mesh->GetStaticMesh()&&P.Mesh->GetStaticMesh()->GetPathName()==P.MeshPath&&!P.Mesh->GetAttachParent();const bool Passed=Present&&PE<1e-6&&AE<1e-6&&Actual.GetScale3D().Equals(FVector::OneVector,1e-8);Valid&=Passed;
        auto O=MakeShared<FJsonObject>();O->SetStringField(TEXT("role"),PartRole);O->SetStringField(TEXT("mesh_path"),P.MeshPath);O->SetArrayField(TEXT("actual_position_enu_m"),BPArray(BPEnu(Actual.GetLocation())));O->SetArrayField(TEXT("actual_quaternion_xyzw"),BPQuat(Actual.GetRotation()));O->SetArrayField(TEXT("actual_scale_xyz"),BPArray(Actual.GetScale3D()));O->SetNumberField(TEXT("position_error_m"),PE);O->SetNumberField(TEXT("angle_error_rad"),AE);O->SetBoolField(TEXT("passed"),Passed);Parts.Add(MakeShared<FJsonValueObject>(O));}
    Record->SetArrayField(TEXT("bicycle_parts"),Parts);Record->SetNumberField(TEXT("bicycle_distance_m"),Distance);Record->SetNumberField(TEXT("crank_angle_unwrapped_rad"),Distance/B.RearRadiusM/B.GearRatio);Record->SetNumberField(TEXT("front_wheel_angle_unwrapped_rad"),Distance/B.FrontRadiusM);Record->SetNumberField(TEXT("rear_wheel_angle_unwrapped_rad"),Distance/B.RearRadiusM);
    auto Feet=MakeShared<FJsonObject>();const auto& Human=Humans[R.HumanIndex];FTruthHumanPose Local;if(!BicycleLocalPoseAt(R,Human,TimeS,Local)||!Human.SkeletalMesh)return false;
    for(int32 Side=0;Side<2;++Side){const FString S=Side==0?TEXT("left"):TEXT("right");const auto& Pedal=B.Parts[Side==0?TEXT("LeftPedal"):TEXT("RightPedal")];if(!Pedal.Mesh)return false;const FTransform PedalActual=Pedal.Mesh->GetComponentTransform();const FVector Ankle=Human.SkeletalMesh->GetBoneLocation(FName(*(TEXT("foot_")+S)),EBoneSpaces::WorldSpace),Up=PedalActual.TransformVectorNoScale(BPNative(B.PedalUp[Side])).GetSafeNormal(),DerivedSole=BPEnu(Ankle-Up*(8.*Human.Scale)),Expected=BPEnu(PedalActual.TransformPosition(BPNative(B.PedalOffsetsM[Side])));const double Error=(DerivedSole-Expected).Length();Valid&=!DerivedSole.ContainsNaN()&&Error<1e-4;auto F=MakeShared<FJsonObject>();F->SetArrayField(TEXT("actual_foot_bone_head_enu_m"),BPArray(BPEnu(Ankle)));F->SetArrayField(TEXT("bone_and_rig_offset_sole_enu_m"),BPArray(DerivedSole));F->SetArrayField(TEXT("pedal_surface_target_enu_m"),BPArray(Expected));F->SetNumberField(TEXT("surrogate_contact_error_m"),Error);Feet->SetObjectField(S,F);}
    Record->SetObjectField(TEXT("bicycle_foot_contacts"),Feet);Record->SetStringField(TEXT("bicycle_contact_scope"),TEXT("Actual foot bone head minus original rig ankle offset along the recorded pedal normal, compared with actual-part target. No GPU skin/sole pressure or clipping claim."));return Valid;
}
