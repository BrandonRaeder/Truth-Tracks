#include "TruthSimulation.h"
#include "Camera/CameraActor.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"

namespace {
TArray<TSharedPtr<FJsonValue>> Values(std::initializer_list<double> List) {
    TArray<TSharedPtr<FJsonValue>> Result;for(double V:List)Result.Add(MakeShared<FJsonValueNumber>(V));return Result;
}
TSharedPtr<FJsonObject> PoseJson(const FTransform& Pose) {
    const FVector P=Pose.GetLocation()/100;const FQuat Q=Pose.GetRotation();auto Object=MakeShared<FJsonObject>();
    Object->SetArrayField(TEXT("position_enu_m"),Values({P.X,-P.Y,P.Z}));
    Object->SetArrayField(TEXT("orientation_xyzw_enu"),Values({-Q.X,Q.Y,-Q.Z,Q.W}));return Object;
}
bool ReadPose(const TSharedPtr<FJsonObject>& Object,FTransform& Pose) {
    const TArray<TSharedPtr<FJsonValue>> *P=nullptr,*Q=nullptr;
    if(!Object||!Object->TryGetArrayField(TEXT("position_enu_m"),P)||!Object->TryGetArrayField(TEXT("orientation_xyzw_enu"),Q)||P->Num()!=3||Q->Num()!=4)return false;
    double V[7];for(int I=0;I<7;++I){const auto Value=I<3?(*P)[I]:(*Q)[I-3];if(Value->Type!=EJson::Number||!Value->TryGetNumber(V[I])||!FMath::IsFinite(V[I]))return false;}
    if(FMath::Max3(FMath::Abs(V[0]),FMath::Abs(V[1]),FMath::Abs(V[2]))>100000)return false;
    FQuat Rotation(-V[3],V[4],-V[5],V[6]);if(FMath::Abs(Rotation.SizeSquared()-1)>1.e-6)return false;
    Rotation.Normalize();Pose=FTransform(Rotation,FVector(V[0],-V[1],V[2])*100);return true;
}
// Camera path v2 (dataset rigs, tools/dataset_rigs_v1.py): keyframes in absolute dataset time, keyed by owner like the
// lane-traffic registries so the simulation header stays unchanged. Empty = version-1 two-pose path.
struct FCameraKeyV2 {double TimeS=0;FTransform Pose;};
TMap<const ATruthSimulation*,TArray<FCameraKeyV2>>& CameraKeysV2() {static TMap<const ATruthSimulation*,TArray<FCameraKeyV2>> R;return R;}
constexpr int32 MaxCameraKeysV2=200000;
}

void ATruthSimulation::CaptureCameraPathEndpoint(bool End) {
    if(bRunning||bPreparing||bDatasetRendering||!OverviewCamera)return;
    if(End){CameraPathEnd=OverviewCamera->GetActorTransform();bCameraPathEndSet=true;}
    else{CameraPathStart=OverviewCamera->GetActorTransform();bCameraPathStartSet=true;}
    SetStatus(End?TEXT("Camera path end saved. Enable the path and RGB export to record it."):TEXT("Camera path start saved. Fly to the end viewpoint, then save the end."));
}

bool ATruthSimulation::PrepareCameraPath() {
    FString Path;bool Enabled=bCameraPathEnabled;FTransform Start=CameraPathStart,End=CameraPathEnd;
    CameraKeysV2().Remove(this);
    auto Fail=[this](){CameraKeysV2().Remove(this);SetStatus(TEXT("Camera path rejected: RGB export and two valid scene-local poses are required."));UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_CAMERA_PATH_REJECTED"));if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return false;};
    if(FParse::Value(FCommandLine::Get(),TEXT("TTCameraPath="),Path)) {
        FString Text;TSharedPtr<FJsonObject> Object;const TSharedPtr<FJsonObject> *A=nullptr,*B=nullptr;double Version=0;
        if(!FFileHelper::LoadFileToString(Text,*Path)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Object)||!Object||!Object->HasTypedField<EJson::Number>(TEXT("version"))||!Object->TryGetNumberField(TEXT("version"),Version)||(Version!=1&&Version!=2))return Fail();
        if(Version==2) {   // keyframes: [{t_s, position_enu_m, orientation_xyzw_enu}], t_s strictly increasing, >= 2 keys
            const TArray<TSharedPtr<FJsonValue>>* Keys=nullptr;TArray<FCameraKeyV2> Parsed;
            if(!Object->TryGetArrayField(TEXT("keys"),Keys)||Keys->Num()<2||Keys->Num()>MaxCameraKeysV2)return Fail();
            for(const auto& Value:*Keys) {
                const TSharedPtr<FJsonObject> Key=Value.IsValid()?Value->AsObject():nullptr;FCameraKeyV2 K;
                if(!Key||!Key->HasTypedField<EJson::Number>(TEXT("t_s"))||!Key->TryGetNumberField(TEXT("t_s"),K.TimeS)||!FMath::IsFinite(K.TimeS)||K.TimeS<0||K.TimeS>86400||!ReadPose(Key,K.Pose))return Fail();
                if(!Parsed.IsEmpty()&&K.TimeS<=Parsed.Last().TimeS)return Fail();
                Parsed.Add(K);
            }
            Start=Parsed[0].Pose;End=Parsed.Last().Pose;CameraKeysV2().Add(this,MoveTemp(Parsed));
        } else if(!Object->TryGetObjectField(TEXT("start"),A)||!Object->TryGetObjectField(TEXT("end"),B)||!ReadPose(*A,Start)||!ReadPose(*B,End))return Fail();
        Enabled=true;
    } else if(Enabled&&(!bCameraPathStartSet||!bCameraPathEndSet))return Fail();
    if(Enabled&&(!bExportRgb||!ReadPose(PoseJson(Start),Start)||!ReadPose(PoseJson(End),End)))return Fail();
    bActiveCameraPath=Enabled;ActiveCameraStart=Enabled?Start:OverviewCamera->GetActorTransform();ActiveCameraEnd=Enabled?End:ActiveCameraStart;
    DatasetPreviousCameraTimeS=0;OverviewCamera->SetActorTransform(ActiveCameraStart);
    if(!Enabled)CameraKeysV2().Remove(this);
    const TArray<FCameraKeyV2>* KeysV2=CameraKeysV2().Find(this);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CAMERA_PATH enabled=%d distance_m=%.6f duration_s=%.6f version=%d keys=%d"),Enabled,FVector::Distance(ActiveCameraStart.GetLocation(),ActiveCameraEnd.GetLocation())/100,DurationS,KeysV2?2:1,KeysV2?KeysV2->Num():2);return true;
}

FTransform ATruthSimulation::DatasetCameraAt(double TimeS) const {
    if(const TArray<FCameraKeyV2>* Keys=bActiveCameraPath?CameraKeysV2().Find(this):nullptr) {
        // v2: piecewise-linear translation and shortest-arc slerp between neighbouring keys in absolute dataset time;
        // endpoints are held outside the key range (tools/camera_path.py at() is the exact reference evaluator).
        const auto& K=*Keys;
        if(TimeS<=K[0].TimeS)return K[0].Pose;
        if(TimeS>=K.Last().TimeS)return K.Last().Pose;
        int32 Lo=0,Hi=K.Num()-1;
        while(Hi-Lo>1){const int32 Mid=(Lo+Hi)/2;if(K[Mid].TimeS<=TimeS)Lo=Mid;else Hi=Mid;}
        const double U=(TimeS-K[Lo].TimeS)/(K[Hi].TimeS-K[Lo].TimeS);
        return FTransform(FQuat::Slerp(K[Lo].Pose.GetRotation(),K[Hi].Pose.GetRotation(),U).GetNormalized(),FMath::Lerp(K[Lo].Pose.GetLocation(),K[Hi].Pose.GetLocation(),U));
    }
    const double T=bActiveCameraPath?FMath::Clamp(TimeS/DurationS,0.,1.):0.;
    return FTransform(FQuat::Slerp(ActiveCameraStart.GetRotation(),ActiveCameraEnd.GetRotation(),T).GetNormalized(),FMath::Lerp(ActiveCameraStart.GetLocation(),ActiveCameraEnd.GetLocation(),T));
}

TSharedPtr<FJsonObject> ATruthSimulation::CameraPathManifest() const {
    auto Object=MakeShared<FJsonObject>();
    if(const TArray<FCameraKeyV2>* Keys=bActiveCameraPath?CameraKeysV2().Find(this):nullptr) {
        Object->SetNumberField(TEXT("version"),2);Object->SetBoolField(TEXT("enabled"),true);
        TArray<TSharedPtr<FJsonValue>> List;
        for(const auto& K:*Keys){auto Pose=PoseJson(K.Pose);Pose->SetNumberField(TEXT("t_s"),K.TimeS);List.Add(MakeShared<FJsonValueObject>(Pose));}
        Object->SetArrayField(TEXT("keys"),List);Object->SetObjectField(TEXT("start"),PoseJson(ActiveCameraStart));Object->SetObjectField(TEXT("end"),PoseJson(ActiveCameraEnd));Object->SetNumberField(TEXT("duration_s"),DurationS);
        Object->SetStringField(TEXT("interpolation"),TEXT("Keyframes in absolute dataset time t_s: linear translation and shortest-arc quaternion slerp between neighbouring keys; hold the first/last key outside the key range."));
        Object->SetStringField(TEXT("orientation_convention"),TEXT("Active local-to-world quaternion xyzw in right-handed ENU; camera local +X forward, +Y left, +Z up."));
        Object->SetStringField(TEXT("limitations"),TEXT("Collision checks are offline (tools/dataset_rigs_v1.py). Lake and coastal detail are centred on the first/last key; long paths can leave detailed or prepared terrain. Fixed optics."));return Object;
    }
    Object->SetNumberField(TEXT("version"),1);Object->SetBoolField(TEXT("enabled"),bActiveCameraPath);
    Object->SetObjectField(TEXT("start"),PoseJson(ActiveCameraStart));Object->SetObjectField(TEXT("end"),PoseJson(ActiveCameraEnd));Object->SetNumberField(TEXT("duration_s"),DurationS);
    Object->SetStringField(TEXT("interpolation"),TEXT("Linear translation and shortest-arc quaternion slerp over duration_s; hold endpoints outside [0,duration_s]."));
    Object->SetStringField(TEXT("orientation_convention"),TEXT("Active local-to-world quaternion xyzw in right-handed ENU; camera local +X forward, +Y left, +Z up."));
    Object->SetStringField(TEXT("limitations"),TEXT("No collision avoidance or automatic framing. Lake detail is frozen around the start camera; long paths can leave detailed or prepared terrain. Fixed optics."));return Object;
}
