// MIT. Traffic v3 native parts for prepared lane traffic (tools/prepare_traffic_v3.py scenes): per-vehicle lamp states
// (turn signals from the prepared intervals, reverse, brake, night tail/head), budgeted headlight spot lights that light
// the road at dusk/night, seated riders on two-wheelers (the verified normal-human skeletal asset posed once onto the
// catalogue rider anchors and attached to the bike body) and the vehicle_lamp_states.csv dataset file.
// Everything is driven by the prepared scene rows and the dataset clock: deterministic and replayable.
#include "TruthSimulation.h"
#include "Camera/CameraActor.h"
#include "Camera/PlayerCameraManager.h"
#include "Components/PoseableMeshComponent.h"
#include "Components/SpotLightComponent.h"
#include "TruthWeather.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "HAL/FileManager.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"

namespace {
constexpr double LampFlashHz=1.5;            // UN R6/R48: 90 +- 30 flashes per minute, 50 % duty
constexpr int32 HeadSpotBudget=24;           // spot lights per frame (camera-nearest moving vehicles)
constexpr int32 HeadSpotShadowBudget=4;      // nearest of them cast shadows
constexpr double HeadSpotRangeM=160.;
constexpr float HeadSpotCarCd=15000.f,HeadSpotTwoWheelCd=7000.f;   // low-beam hot-zone luminous intensity priors (both lamps)
FVector V3Native(const FVector& P){return FVector(P.X*100,-P.Y*100,P.Z*100);}
TArray<TSharedPtr<FJsonValue>> V3Array(const FVector& V){return {MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};}
bool V3Vec(const TSharedPtr<FJsonObject>& O,const TCHAR* K,FVector& Out) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;double N[3];
    if(!O||!O->TryGetArrayField(K,A)||A->Num()!=3)return false;
    for(int32 I=0;I<3;++I)if(!(*A)[I]->TryGetNumber(N[I])||!FMath::IsFinite(N[I])||FMath::Abs(N[I])>10)return false;
    Out=FVector(N[0],N[1],N[2]);return true;
}
FQuat V3Frame(FVector Along) {   // same bone frame convention as TruthHumanSkeletal.cpp
    Along.Normalize();FVector Forward=FVector::ForwardVector-Along*Along.X;
    if(Forward.SizeSquared()<1e-8)Forward=FVector::UpVector-Along*Along.Z;
    return FRotationMatrix::MakeFromXZ(Forward.GetSafeNormal(),Along).ToQuat();
}
// Exact two-bone solve; a target out of reach is pulled toward the root onto the reachable shell (clamp recorded).
bool V3TwoBone(FVector Root,FVector& Target,double A,double B,FVector Pole,FVector& Joint,double& Clamp) {
    FVector Delta=Target-Root;double Span=Delta.Length();
    const double Lo=FMath::Abs(A-B)+1e-4,Hi=A+B-1e-4;
    if(!FMath::IsFinite(Span)||Span<1e-6)return false;
    if(Span>Hi||Span<Lo){const double S=FMath::Clamp(Span,Lo,Hi);const FVector New=Root+Delta/Span*S;Clamp=FMath::Max(Clamp,(New-Target).Length());Target=New;Delta=Target-Root;Span=S;}
    const FVector Along=Delta/Span;FVector Bend=Pole-Along*FVector::DotProduct(Pole,Along);
    if(!Bend.Normalize())return false;
    const double X=(A*A-B*B+Span*Span)/(2*Span),H=FMath::Sqrt(FMath::Max(0.,A*A-X*X));
    Joint=Root+Along*X+Bend*H;return !Joint.ContainsNaN();
}
}

FTruthLampState ATruthSimulation::LaneLampStateAt(const FTruthTarget& Target,const truthtraffic::Path& Path,double TimeS) const {
    FTruthLampState L;double S=-1,V=0,S0=0,V0=0,S1=0,V1=0;
    Path.scheduleAt(TimeS,S,V);L.bActive=S>=0;L.Speed=V;
    const double T0=FMath::Max(0.,TimeS-.25),T1=TimeS+.25;Path.scheduleAt(T0,S0,V0);Path.scheduleAt(T1,S1,V1);L.Acceleration=(V1-V0)/(T1-T0);
    L.bParked=Path.scheduled()&&Path.speedLimit<=0;      // traffic v2 parked vehicles: lamps off
    double Night=FMath::Clamp(-LastSunAltitudeDeg/6.,0.,1.);L.Night=Night*Night*(3-2*Night);
    if(WeatherEffects)L.Night=FMath::Max(L.Night,WeatherEffects->Settings().LampDemand);   // weather v2: dipped headlights in rain / snow / fog
    L.bBrake=!L.bParked&&(V<.3||L.Acceleration<-.6);
    for(const FVector& E:Target.LampIndicator)if(TimeS>=E.X&&TimeS<E.Y) {   // later intervals override earlier ones
        L.bIndicatorLeft=E.Z<=0;L.bIndicatorRight=E.Z>=0;L.bHazard=E.Z==0;
        L.bFlashOn=FMath::Frac((TimeS-E.X)*LampFlashHz)<.5;                // flasher starts lit at the interval start
    }
    for(const FVector& E:Target.LampReverse)if(TimeS>=E.X&&TimeS<E.Y)L.bReverse=true;
    return L;
}

void ATruthSimulation::DestroyLaneTargetExtras(FTruthTarget& Target) {
    for(UActorComponent* C:{static_cast<UActorComponent*>(Target.RiderMesh),static_cast<UActorComponent*>(Target.HeadSpot)})
        if(C){SceneComponents.Remove(C);C->DestroyComponent();}
    Target.RiderMesh=nullptr;Target.HeadSpot=nullptr;
}

void ATruthSimulation::UpdateLaneHeadlights() {
    if(!bLaneTraffic)return;
    double Night=FMath::Clamp(-LastSunAltitudeDeg/6.,0.,1.);Night=Night*Night*(3-2*Night);
    if(WeatherEffects)Night=FMath::Max(Night,WeatherEffects->Settings().LampDemand);
    FVector Camera=FVector::ZeroVector;
    if(OverviewCamera)Camera=OverviewCamera->GetActorLocation();
    else if(const UWorld* World=GetWorld())if(const APlayerController* PC=World->GetFirstPlayerController())if(PC->PlayerCameraManager)Camera=PC->PlayerCameraManager->GetCameraLocation();
    TArray<TPair<double,int32>> Candidates;
    if(Night>.02)for(int32 I=0;I<Targets.Num()&&I<int32(TrafficVehicles.size());++I) {
        const auto& T=Targets[I];const auto& V=TrafficVehicles[I];
        if(!T.bGroundAsset||!T.Mesh||V.distance<0||TrafficPaths[V.path].speedLimit<=0)continue;   // inactive or parked
        const double D=(T.Mesh->GetComponentLocation()-Camera).Size()/100.;
        if(D<HeadSpotRangeM)Candidates.Add({D,I});
    }
    Candidates.Sort([](const TPair<double,int32>& A,const TPair<double,int32>& B){return A.Key<B.Key||(A.Key==B.Key&&A.Value<B.Value);});
    TMap<int32,int32> Rank;for(int32 R=0;R<Candidates.Num()&&R<HeadSpotBudget;++R)Rank.Add(Candidates[R].Value,R);
    for(int32 I=0;I<Targets.Num();++I) {
        auto& T=Targets[I];const int32* R=Rank.Find(I);
        if(!R){if(T.HeadSpot){SceneComponents.Remove(T.HeadSpot);T.HeadSpot->DestroyComponent();T.HeadSpot=nullptr;}continue;}
        if(!T.HeadSpot) {
            auto* Spot=NewObject<USpotLightComponent>(this);Spot->SetMobility(EComponentMobility::Movable);Spot->SetupAttachment(T.Mesh);
            Spot->SetRelativeLocation(T.HeadLampCm);Spot->SetRelativeRotation(FRotator(-3.5,0,0));   // low beam aimed ~1-4 deg down
            Spot->SetIntensityUnits(ELightUnits::Candelas);Spot->SetAttenuationRadius(HeadSpotRangeM*45);
            Spot->SetInnerConeAngle(14.f);Spot->SetOuterConeAngle(36.f);Spot->SetLightColor(FLinearColor(1.f,.93f,.84f));
            Spot->SetSourceRadius(6.f);Spot->SetSoftSourceRadius(4.f);Spot->bUseInverseSquaredFalloff=true;
            Spot->RegisterComponent();SceneComponents.Add(Spot);T.HeadSpot=Spot;
        }
        T.HeadSpot->SetIntensity(float(Night)*(T.VehicleClass==TEXT("motorcycle")?HeadSpotTwoWheelCd:HeadSpotCarCd));
        T.HeadSpot->SetCastShadows(*R<HeadSpotShadowBudget);
    }
}

bool ATruthSimulation::BuildLaneRider(FTruthTarget& Target,const TSharedPtr<FJsonObject>& Rider,const TSharedPtr<FJsonObject>& Profile,int32 Stencil) {
    if(!Target.Mesh||!Rider||!Profile)return false;
    if(!LaneRiderAsset) {
        if(HumanSkeletalAsset)LaneRiderAsset=HumanSkeletalAsset;
        else {
            // reuse the verified loader (hash-bound packages + preparation), then keep the result separate from scene humans
            bLaneRiderAssetWanted=true;const bool Ok=LoadHumanSkeletalAsset();bLaneRiderAssetWanted=false;
            LaneRiderAsset=HumanSkeletalAsset;if(LaneRiderAsset)LaneRiderAsset->SetStringField(TEXT("runtime_asset_proof_sha256"),HumanSkeletalProofHash);
            HumanSkeletalAsset.Reset();HumanSkeletalProofText.Empty();HumanSkeletalProofHash.Empty();
            if(!Ok||!LaneRiderAsset){LaneRiderAsset.Reset();UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LANE_RIDER_ASSET_UNAVAILABLE"));return false;}
        }
    }
    auto* Asset=LoadObject<USkeletalMesh>(nullptr,*LaneRiderAsset->GetStringField(TEXT("mesh_path")));if(!Asset)return false;
    const auto& Skeleton=Asset->GetRefSkeleton();TArray<FTransform> Ref;Ref.SetNum(Skeleton.GetNum());
    for(int32 B=0;B<Skeleton.GetNum();++B){const int32 P=Skeleton.GetParentIndex(B);Ref[B]=P<0?Skeleton.GetRefBonePose()[B]:Skeleton.GetRefBonePose()[B]*Ref[P];}
    const int32 PelvisBone=Skeleton.FindBoneIndex(TEXT("pelvis"));if(PelvisBone==INDEX_NONE)return false;
    // seated pose in the bike frame (FLU metres), same landmark rig as tools/human_motion.rider_pose
    double Stature=1.7,LeanDeg=10;Rider->TryGetNumberField(TEXT("stature_m"),Stature);Profile->TryGetNumberField(TEXT("torso_lean_deg"),LeanDeg);
    if(!FMath::IsFinite(Stature)||Stature<1.4||Stature>2.05||!FMath::IsFinite(LeanDeg)||LeanDeg<0||LeanDeg>55)return false;
    const double Scale=Stature/1.75,Lean=FMath::DegreesToRadians(LeanDeg);
    const TSharedPtr<FJsonObject>* AnchorObj=nullptr;if(!Profile->TryGetObjectField(TEXT("anchors_flu_m"),AnchorObj))return false;
    FVector Seat,Grip[2],Foot[2];
    if(!V3Vec(*AnchorObj,TEXT("seat"),Seat)||!V3Vec(*AnchorObj,TEXT("left_grip"),Grip[0])||!V3Vec(*AnchorObj,TEXT("right_grip"),Grip[1])||
       !V3Vec(*AnchorObj,TEXT("left_foot"),Foot[0])||!V3Vec(*AnchorObj,TEXT("right_foot"),Foot[1]))return false;
    TMap<FString,FVector> J;double Clamp=0;const FVector Torso(FMath::Sin(Lean),0,FMath::Cos(Lean)),Pelvis=Seat+FVector(0,0,.1*Scale);
    J.Add(TEXT("pelvis"),Pelvis);J.Add(TEXT("neck"),Pelvis+Torso*(.49*Scale));J.Add(TEXT("head"),Pelvis+Torso*(.625*Scale));
    for(int32 Side=0;Side<2;++Side) {
        const FString N=Side==0?TEXT("left"):TEXT("right");const double Sign=Side==0?1.:-1.;
        const FVector Hip=Pelvis+FVector(0,Sign*.09*Scale,0),Shoulder=Pelvis+Torso*(.435*Scale)+FVector(0,Sign*.19*Scale,0);
        FVector Ankle=Foot[Side]+FVector(0,0,.08*Scale),Hand=Grip[Side],Knee,Elbow;
        if(!V3TwoBone(Hip,Ankle,.46*Scale,.46*Scale,FVector(1,0,0),Knee,Clamp)||!V3TwoBone(Shoulder,Hand,.30*Scale,.28*Scale,FVector(0,Sign,-.2),Elbow,Clamp))return false;
        J.Add(TEXT("hip_")+N,Hip);J.Add(TEXT("knee_")+N,Knee);J.Add(TEXT("ankle_")+N,Ankle);J.Add(TEXT("shoulder_")+N,Shoulder);J.Add(TEXT("elbow_")+N,Elbow);J.Add(TEXT("hand_")+N,Hand);
    }
    // component placed in the bike body frame (native cm); bones solved in component space (TruthHumanSkeletal.cpp mapping)
    const FTransform Local(FQuat::Identity,V3Native(Pelvis)-Ref[PelvisBone].GetLocation()*Scale,FVector(Scale));
    auto Joint=[&](const FString& Name){return Local.InverseTransformPosition(V3Native(J[Name]));};
    auto* Mesh=NewObject<UPoseableMeshComponent>(this);Mesh->SetMobility(EComponentMobility::Movable);
    Mesh->SetSkinnedAssetAndUpdate(Asset,true);Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Mesh->SetRenderCustomDepth(true);Mesh->SetCustomDepthStencilValue(Stencil);Mesh->SetupAttachment(Target.Mesh);Mesh->SetRelativeTransform(Local);
    Mesh->RegisterComponent();SceneComponents.Add(Mesh);Target.RiderMesh=Mesh;
    if(!Mesh->AllocateTransformData()||Mesh->BoneSpaceTransforms.Num()!=Skeleton.GetNum())return false;
    const auto Preparation=LaneRiderAsset->GetObjectField(TEXT("preparation"));TMap<FName,TSharedPtr<FJsonObject>> Map;
    for(const auto& Value:Preparation->GetObjectField(TEXT("rig"))->GetArrayField(TEXT("bones"))){const auto E=Value->AsObject();Map.Add(FName(*E->GetStringField(TEXT("name"))),E);}
    auto SkinVec=[](const TArray<TSharedPtr<FJsonValue>>& A){return FVector(A[0]->AsNumber()*100,-A[1]->AsNumber()*100,A[2]->AsNumber()*100);};
    TArray<FTransform> Desired;Desired.SetNum(Skeleton.GetNum());
    for(int32 Bone=0;Bone<Skeleton.GetNum();++Bone) {
        const int32 Parent=Skeleton.GetParentIndex(Bone);FTransform T=Parent<0?Skeleton.GetRefBonePose()[Bone]:Skeleton.GetRefBonePose()[Bone]*Desired[Parent];
        if(const auto* Entry=Map.Find(Skeleton.GetBoneName(Bone))) {
            const FString Mapping=(*Entry)->GetStringField(TEXT("mapping"));
            if(Mapping!=TEXT("root")) {
                const FVector RefHead=SkinVec((*Entry)->GetArrayField(TEXT("head_enu_m"))),RefTail=SkinVec((*Entry)->GetArrayField(TEXT("tail_enu_m")));
                FVector Head,Along;FString From,To;
                if(Mapping.Split(TEXT("->"),&From,&To)){Head=From==TEXT("neck_offset")?Joint(TEXT("neck"))+FVector(0,0,-5.):Joint(From);Along=Joint(To)-Head;}
                else if(Mapping==TEXT("pelvis")){Head=Joint(TEXT("pelvis"));Along=Joint(TEXT("neck"))-Head;}
                else if(Mapping==TEXT("head+neck_direction")){Head=Joint(TEXT("head"));Along=Head-Joint(TEXT("neck"));}
                else if(Mapping.StartsWith(TEXT("hand_"))){const FString S=Mapping.Contains(TEXT("left"))?TEXT("left"):TEXT("right");Head=Joint(TEXT("hand_")+S);Along=Head-Joint(TEXT("elbow_")+S);}
                else if(Mapping.StartsWith(TEXT("ankle_"))){const FString S=Mapping.Contains(TEXT("left"))?TEXT("left"):TEXT("right");Head=Joint(TEXT("ankle_")+S);const FVector D=RefTail-RefHead;Along=FVector(1,0,0)*FVector(D.X,D.Y,0).Length()+FVector(0,0,1)*D.Z;}
                else return false;
                if(Along.IsNearlyZero())return false;
                const FQuat Delta=V3Frame(Along)*V3Frame(RefTail-RefHead).Inverse();
                T=FTransform((Delta*Ref[Bone].GetRotation()).GetNormalized(),Head,Ref[Bone].GetScale3D());
            }
        }
        if(T.ContainsNaN())return false;Desired[Bone]=T;Mesh->BoneSpaceTransforms[Bone]=Parent<0?T:T.GetRelativeTransform(Desired[Parent]);
    }
    Mesh->RefreshBoneTransforms();
    // clothing/skin palette (tools/prepare_human_population_clip.appearance via the prepared row)
    const TSharedPtr<FJsonObject>* Palette=nullptr;Rider->TryGetObjectField(TEXT("palette"),Palette);
    const TMap<FString,FString> Roles={{TEXT("Skin"),TEXT("skin")},{TEXT("Shirt"),TEXT("shirt")},{TEXT("Trousers"),TEXT("trousers")},{TEXT("Hair"),TEXT("hair")},{TEXT("Shoes"),TEXT("shoe")}};
    for(int32 Slot=0;Slot<Asset->GetMaterials().Num();++Slot) {
        const FString* SlotRole=Roles.Find(Asset->GetMaterials()[Slot].MaterialSlotName.ToString());FVector C;
        if(!SlotRole||!Palette||!V3Vec(*Palette,**SlotRole,C))continue;
        if(auto* D=Mesh->CreateDynamicMaterialInstance(Slot))D->SetVectorParameterValue(TEXT("BaseColor"),FLinearColor(FMath::Clamp(C.X,0.,1.),FMath::Clamp(C.Y,0.,1.),FMath::Clamp(C.Z,0.,1.)));
    }
    bool Helmet=false;Rider->TryGetBoolField(TEXT("helmet"),Helmet);FVector HelmetRgb(.02,.02,.022);
    if(Helmet) {   // open-face/full-face helmet proxy: ellipsoid over the skull (0.27 x 0.23 x 0.26 m), glossy shell colour
        auto* Sphere=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Sphere.Sphere"));V3Vec(Rider,TEXT("helmet_rgb"),HelmetRgb);
        if(Sphere&&BaseMaterial) {
            auto* H=NewObject<UStaticMeshComponent>(this);H->SetMobility(EComponentMobility::Movable);H->SetStaticMesh(Sphere);H->SetCollisionEnabled(ECollisionEnabled::NoCollision);
            const FVector Size=Sphere->GetBounds().BoxExtent*2;const FVector Centre=J[TEXT("head")]+Torso*(.075*Scale)+FVector(.01,0,0);
            H->SetupAttachment(Target.Mesh);H->SetRelativeLocation(V3Native(Centre));H->SetRelativeRotation(FRotator(-LeanDeg,0,0));
            H->SetRelativeScale3D(FVector(27/Size.X,23/Size.Y,26/Size.Z)*FMath::Pow(Scale,.3));
            auto* M=UMaterialInstanceDynamic::Create(BaseMaterial,this);M->SetVectorParameterValue(TEXT("BaseColor"),FLinearColor(HelmetRgb.X,HelmetRgb.Y,HelmetRgb.Z));H->SetMaterial(0,M);
            H->SetRenderCustomDepth(true);H->SetCustomDepthStencilValue(Stencil);H->ComponentTags.Add(TEXT("tt_label:rider"));H->RegisterComponent();SceneComponents.Add(H);Target.Parts.Add(H);
        }
    }
    auto Proof=MakeShared<FJsonObject>();Proof->Values=Rider->Values;
    Proof->SetStringField(TEXT("skeletal_mesh"),Asset->GetPathName());Proof->SetStringField(TEXT("runtime_asset_proof_sha256"),LaneRiderAsset->GetStringField(TEXT("runtime_asset_proof_sha256")));
    Proof->SetNumberField(TEXT("uniform_mesh_scale"),Scale);Proof->SetNumberField(TEXT("torso_lean_deg"),LeanDeg);Proof->SetNumberField(TEXT("ik_reach_clamp_m"),Clamp);
    auto Joints=MakeShared<FJsonObject>();for(const auto& Pair:J)Joints->SetArrayField(Pair.Key,V3Array(Pair.Value));
    Proof->SetObjectField(TEXT("joints_vehicle_flu_m"),Joints);Proof->SetObjectField(TEXT("anchors_flu_m"),*AnchorObj);
    Proof->SetStringField(TEXT("scope"),TEXT("Static seated pose (two-bone IK onto the catalogue seat/grip/foot anchors) rigidly attached to the bike body; world joints = ground_vehicle_poses.csv pose (incl. lean) applied to joints_vehicle_flu_m. No balance, foot-down, steering or head motion; helmet is an ellipsoid proxy."));
    Target.GroundAssignment->SetObjectField(TEXT("rider_v3"),Proof);
    return true;
}

bool ATruthSimulation::SaveLaneLampStates() {
    if(!bLaneTraffic||Targets.IsEmpty()||!RunManifest)return true;
    TUniquePtr<FArchive> File(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("vehicle_lamp_states.csv"))));
    if(!File)return false;
    FString Text=TEXT("frame,time_s,target_id,parked,brake,tail_level,head_level,indicator_left,indicator_right,indicator_lamp_lit,hazard,reverse,speed_mps\n");
    const int32 Frames=FMath::CeilToInt(DurationS*30-1e-8);int64 Rows=0,Signalling=0;
    auto Flush=[&](){FTCHARToUTF8 B(*Text);File->Serialize((void*)B.Get(),B.Length());Text.Reset();};
    for(int32 F=0;F<Frames;++F) {
        const double T=F/30.;
        for(int32 I=0;I<Targets.Num()&&I<int32(TrafficVehicles.size());++I) {
            const auto& Target=Targets[I];if(!Target.bGroundAsset)continue;
            const auto L=LaneLampStateAt(Target,TrafficPaths[TrafficVehicles[I].path],T);if(!L.bActive)continue;
            const double Lit=L.bParked?0.:L.Night;++Rows;Signalling+=(L.bIndicatorLeft||L.bIndicatorRight)?1:0;
            Text+=FString::Printf(TEXT("%d,%.9f,%s,%d,%d,%.4f,%.4f,%d,%d,%d,%d,%d,%.4f\n"),F,T,*Target.Id,L.bParked?1:0,L.bBrake?1:0,Lit,Lit,L.bIndicatorLeft?1:0,L.bIndicatorRight?1:0,L.bFlashOn?1:0,L.bHazard?1:0,L.bReverse?1:0,L.Speed);
        }
        if(Text.Len()>(1<<20))Flush();
    }
    Flush();File->Flush();const bool Ok=!File->IsError();File.Reset();
    int32 Riders=0,Mirrored=0;for(const auto& T:Targets){Riders+=T.RiderMesh?1:0;Mirrored+=T.bSteeringMirror?1:0;}
    auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("lamp_state_file"),TEXT("vehicle_lamp_states.csv"));Proof->SetNumberField(TEXT("lamp_state_rows"),double(Rows));
    Proof->SetNumberField(TEXT("signalling_rows"),double(Signalling));Proof->SetNumberField(TEXT("riders"),Riders);Proof->SetNumberField(TEXT("steering_mirrored_vehicles"),Mirrored);
    Proof->SetStringField(TEXT("lamp_state_model"),FString::Printf(TEXT("One row per active prepared vehicle per 30 Hz sample (same evaluation as the rendered lamps): brake when schedule speed < 0.3 m/s or deceleration < -0.6 m/s2; tail/head level = max(night factor smoothstep(clamp(-sun_altitude/6 deg)), weather v2 lamp demand in rain / snow / fog) unless parked; indicator_left/right = inside a prepared lamps.indicator interval (turns/lane changes, tools/prepare_traffic_v3.py), indicator_lamp_lit = %.1f Hz 50 %% flasher phase from the interval start; reverse = lamps.reverse interval (none simulated)."),LampFlashHz));
    Proof->SetStringField(TEXT("headlight_model"),FString::Printf(TEXT("Dusk/night: up to %d camera-nearest moving vehicles within %.0f m get a low-beam spot light (cars %.0f cd, two-wheelers %.0f cd x night factor; 14/36 deg cones aimed 3.5 deg down; nearest %d cast shadows) at the headlamp anchor; others emissive only. Candela priors, not measured beam patterns."),HeadSpotBudget,HeadSpotRangeM,HeadSpotCarCd,HeadSpotTwoWheelCd,HeadSpotShadowBudget));
    Proof->SetStringField(TEXT("two_wheeler_model"),TEXT("Two-wheelers ride the prepared lane schedules (single file, no filtering); body leans into turns by atan(v^2 kappa / g) (<= 30 deg, included in ground_vehicle_poses.csv); seated rider per ground_vehicle_assets.assignments[].rider_v3."));
    RunManifest->SetObjectField(TEXT("traffic_v3"),Proof);
    return Ok;
}
