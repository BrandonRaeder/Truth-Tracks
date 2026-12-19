// Original MIT. Crowd navigation layer runtime: loads a prepared crowd_navigation_v1 file (tools/prepare_crowd_v1.py),
// runs the deterministic truthcrowd::FSim and draws every pedestrian with shared Nanite pose meshes.
// Assets: crowd v2 (data/assets/crowd_v2/crowd_assets_v2.json; CC0 MakeHuman bodies: women, men, elderly, children; outfits;
// accessories) when imported, else crowd v1 (one CC0 body, three outfits). -TTCrowdAssetsV1 forces v1.
// Animation sharing: one instanced component per (appearance, pose); an agent shows exactly one instance whose pose index
// follows its travelled distance / stride (no foot sliding). Every visible instance is written with an explicit previous
// transform (its transform at the previous update), so motion vectors stay valid across pose-mesh switches.
// Accessories (hats, bags, backpacks, umbrellas) are rigid instances placed by per-pose attachment frames from the bake.
// v3 (data/assets/crowd_v3/crowd_assets_v3.json, preferred when imported; -TTCrowdAssetsV2 / -TTCrowdAssetsV1 force older sets):
// one Nanite instanced component per outfit whose material (M_CrowdV3) animates every vertex from a vertex-animation texture:
// per-instance custom data carries (rowA, rowB, tAB, rowC, wC) = two adjacent gait phases + a cross-faded idle/sit pose, and the
// same five values of the previous update drive the previous-frame WPO, so limbs have true per-vertex motion vectors and poses
// never snap. Seated agents, CC0 benches / cafe sets (crowd_v3.seating), queues, vehicle gap acceptance and regional appearance
// come from the crowd file's crowd_v3 block.
// v4 (data/assets/crowd_v4/crowd_assets_v4.json, preferred; -TTCrowdAssetsV3 forces v3): garment-consistent under-layers, protected
// face/hand detail, a heavy-body VAT pair blended by a per-agent BMI morph weight (custom data 31), cyclists (ride frames + CC0
// procedural city bike: frame / wheels / crank / pedals as instanced parts, helmet accessory) on the crowd_v4 cycling network, and
// pedestrian yield windows (crowd_v4.yield_crossings) at unsignalised crossings where the replayed vehicles stop.
#include "TruthSimulation.h"
#include "TruthCrowdSim.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "HAL/FileManager.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "HAL/IConsoleManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

// v7.2 diagnostic: 0 = the previous-frame pose data (motion vectors) equals the current frame's (isolates render artefacts of the
// PreviousFrameSwitch WPO path); 1 = normal
static TAutoConsoleVariable<int32> CVarTTCrowdPrevPose(TEXT("tt.Crowd.PrevPose"),1,TEXT("TruthTracks crowd: use the previous frame's pose for motion vectors (diagnostic)"));

namespace {
constexpr int32 NumAcc=7; // hat_cap, hat_beanie, hat_sun, backpack, shoulder_bag, umbrella, helmet (v4 bike helmet, hat index 3)
const TCHAR* AccNames[NumAcc]={TEXT("hat_cap"),TEXT("hat_beanie"),TEXT("hat_sun"),TEXT("backpack"),TEXT("shoulder_bag"),TEXT("umbrella"),TEXT("helmet")};
const double HatCrown[4]={.62,.80,.71,.80}; // crown height of each hat mesh in units of its radius
int32 HatAcc(int32 Hat){return Hat==3?6:Hat;}
struct FFrame {FVector P=FVector::ZeroVector,F=FVector(1,0,0),U=FVector(0,0,1);};
struct FPoseFrames {FFrame Head,Chest,Pelvis;FVector Hand=FVector::ZeroVector;};
struct FBodyInfo {double Stature=1.7,ScalpTop=1.7,HeadZ=1.5,HeadRadius=.09,BackDepth=.12,HipHalf=.17,LegScale=1,SeatContact=.45;TArray<FPoseFrames> Frames,FramesHold;};
constexpr int32 NumV3Floats=31; // 21 colours + 5 VAT pose floats + 5 previous VAT pose floats
constexpr int32 NumV4Floats=32; // v3 + morph weight
constexpr int32 NumV7Floats=56; // v7.4: v4 + foot fixes (per foot: local translation xyz, local yaw, local pivot xy) current 32-43 / previous 44-55
enum EBikePart {BikeFrame=0,BikeWheelR,BikeWheelF,BikeCrank,BikePedalL,BikePedalR,NumBikeParts};
}

struct FTruthCrowd {
    truthcrowd::FSim Sim;
    TArray<UInstancedStaticMeshComponent*> Components; // [Appearance*PosesPerApp+Pose]
    UInstancedStaticMeshComponent* Acc[NumAcc]={};
    int32 PosesPerApp=0,WalkPhases=24,IdleCount=5,NumApps=0,NumColor=15;bool bV2=false;
    TArray<int32> Slot,Shown,AccSlot[3];TArray<FTransform> LastXf,LastAccXf[3];TArray<uint8> LastVisible;
    TArray<int32> AppBody;TArray<uint8> AppHold;TArray<FBodyInfo> Bodies;TArray<FString> AppNames;
    FString File,FileHash,FileText,AssetsHash,HeightHash,AssetsPath;
    TSharedPtr<FJsonObject> Doc;
    // v3 (VAT) runtime.
    bool bV3=false;int32 RowsPerFrame=1;TArray<int32> AppRowBase;TArray<TArray<float>> LastVat;TArray<UInstancedStaticMeshComponent*> PropIsm;
    // v4
    bool bV4=false;TArray<int32> AppRows;int32 RideBase=-1,RideStop=-1,RidePhases=0;
    bool bV5=false;int32 GaitBase[truthcrowd::NumGaits]={},GaitPh[truthcrowd::NumGaits]={}; // v5 locomotion frames (first frame, phases; walk unused)
    UInstancedStaticMeshComponent* Bike[4]={}; // frame, wheel, crank, pedal
    TArray<int32> CycSlot;TArray<FTransform> LastBikeXf;FVector BikeRear=FVector::ZeroVector,BikeFront=FVector::ZeroVector,BikeBB=FVector::ZeroVector;double BikeCrank=17,BikePedalY=12.5,BikeWheelR=.35,BikeGear=2.4;
    int32 NumCyclists=0,YieldEdges=0,YieldWindows=0;FString CyclingSummary;
    int32 NumProps=0,NumSeats=0;FString AppearanceSummary;TSharedPtr<FJsonObject> V3Block;
    TUniquePtr<FArchive> Tracks;
    double LastTime=-1;int32 Requested=0,Effective=0;double TimeOfDayFactor=1,LocalSolarHour=12;
    int64 InitialChecksum=0;double InitSeconds=0;double AirTempProxyC=20;FString ClimateSource=TEXT("latitude/day-of-year proxy");
};

namespace {
// v7 turning-in-place clips (asset manifest 'turns'; index order = truthcrowd::NumTurns)
const TCHAR* const TurnNames[truthcrowd::NumTurns]={TEXT("turn_left_60"),TEXT("turn_left_90"),TEXT("turn_left_120"),TEXT("turn_left_180"),TEXT("turn_right_60"),TEXT("turn_right_90"),TEXT("turn_right_120"),TEXT("turn_right_180")};
const TCHAR* const DirNames[truthcrowd::NumDirs]={TEXT("side_left"),TEXT("side_right"),TEXT("back")};
FString CrowdSha(const TArray<uint8>& Bytes){uint8 H[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
FString CrowdTextSha(const FString& Text){FTCHARToUTF8 U(*Text);TArray<uint8> B;B.Append(reinterpret_cast<const uint8*>(U.Get()),U.Length());return CrowdSha(B);}
double TimeOfDay(double Hour) {
    static const double Curve[24]={.06,.04,.03,.03,.04,.08,.2,.5,.75,.7,.75,.85,1.,1.,.9,.85,.9,1.,.95,.7,.5,.35,.2,.1};
    const int32 A=int32(FMath::Fmod(Hour+24.,24.));const double U=FMath::Fmod(Hour+24.,24.)-A;return FMath::Lerp(Curve[A],Curve[(A+1)%24],U);
}
FVector BakeToLocal(const TArray<TSharedPtr<FJsonValue>>& A,int32 I){return FVector(A[I]->AsNumber()*100.,-A[I+1]->AsNumber()*100.,A[I+2]->AsNumber()*100.);}
FVector BakeDir(const TArray<TSharedPtr<FJsonValue>>& A,int32 I){return FVector(A[I]->AsNumber(),-A[I+1]->AsNumber(),A[I+2]->AsNumber()).GetSafeNormal();}
FFrame ParseFrame(const TArray<TSharedPtr<FJsonValue>>& A){FFrame F;F.P=BakeToLocal(A,0);F.F=BakeDir(A,3);F.U=BakeDir(A,6);return F;}
FTransform FrameXf(const FTransform& Agent,const FVector& LocalP,const FVector& LocalF,const FVector& LocalU,double Scale) {
    const FVector P=Agent.TransformPosition(LocalP);const FVector F=Agent.TransformVectorNoScale(LocalF).GetSafeNormal(),U=Agent.TransformVectorNoScale(LocalU).GetSafeNormal();
    return FTransform(FRotationMatrix::MakeFromXZ(F,U).ToQuat(),P,FVector(Scale));
}
}

void ATruthSimulation::DestroyCrowd() {
    if(!Crowd)return;
    for(auto* C:Crowd->Components)if(C){SceneComponents.Remove(C);C->DestroyComponent();}
    for(auto* C:Crowd->Acc)if(C){SceneComponents.Remove(C);C->DestroyComponent();}
    for(auto* C:Crowd->PropIsm)if(C){SceneComponents.Remove(C);C->DestroyComponent();}
    for(auto* C:Crowd->Bike)if(C){SceneComponents.Remove(C);C->DestroyComponent();}
    Crowd.Reset();
}

bool ATruthSimulation::LoadCrowd(bool Recording) {
    DestroyCrowd();
    FString Requested;
    if(!FParse::Value(FCommandLine::Get(),TEXT("TTCrowd="),Requested)) {
        const TSharedPtr<FJsonObject>* Key=nullptr;
        if(!LoadedScene||!LoadedScene->TryGetObjectField(TEXT("crowd_v1"),Key)||!(*Key)->TryGetStringField(TEXT("file"),Requested)) {
            // Interactive demo only: the crowd prepared next to the scene (tools/prepare_crowd_v1.py output name). Scripted
            // renders keep their explicit -TTCrowd= contract.
            const FString Sidecar=TEXT("data/crowds/")+FPaths::GetBaseFilename(LoadedScenePath)+TEXT("_crowd_v1.json");
            if(bAutoTest||bVisualTest||bDatasetTest||FParse::Param(FCommandLine::Get(),TEXT("TTWorldOnly"))||!FPaths::FileExists(FPaths::ProjectDir()/Sidecar))return true;
            Requested=Sidecar;
        }
    }
    const double T0=FPlatformTime::Seconds();
    auto Fail=[&](const FString& Why){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_CROWD_INVALID %s"),*Why);SetStatus(TEXT("Crowd layer rejected: ")+Why);Crowd.Reset();return false;};
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    const FString Path=FPaths::IsRelative(Requested)?FPaths::ConvertRelativePathToFull(Root/Requested):Requested;
    auto C=MakeShared<FTruthCrowd>();C->File=Path;
    TArray<uint8> Bytes;
    if(IFileManager::Get().FileSize(*Path)>64ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||!FFileHelper::LoadFileToString(C->FileText,*Path)||
       !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(C->FileText),C->Doc)||!C->Doc)return Fail(TEXT("unreadable crowd file ")+Path);
    C->FileHash=CrowdSha(Bytes);
    const auto& D=C->Doc;FString Model,SceneSha;
    if(!D->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("crowd_navigation_v1"))return Fail(TEXT("model"));
    const TSharedPtr<FJsonObject>* SceneRef=nullptr;
    if(!D->TryGetObjectField(TEXT("scene"),SceneRef)||!(*SceneRef)->TryGetStringField(TEXT("sha256"),SceneSha))return Fail(TEXT("scene binding"));
    const FString ActualScene=CrowdTextSha(LoadedSceneText);
    if(SceneSha!=ActualScene) {
        if(!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAllowStale")))return Fail(FString::Printf(TEXT("prepared for scene %s, loaded scene is %s; rerun tools/prepare_crowd_v1.py"),*SceneSha,*ActualScene));
        UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_CROWD_STALE_SCENE prepared=%s loaded=%s (diagnostic override)"),*SceneSha,*ActualScene);
    }
    auto& Nav=C->Sim.Nav;
    // Height raster.
    {const auto H=D->GetObjectField(TEXT("height"));TArray<uint8> HB;const FString HF=Root/H->GetStringField(TEXT("file"));
     if(!FFileHelper::LoadFileToArray(HB,*HF)||CrowdSha(HB)!=H->GetStringField(TEXT("sha256")))return Fail(TEXT("height raster hash"));
     Nav.X0=H->GetNumberField(TEXT("x0"));Nav.Y0=H->GetNumberField(TEXT("y0"));Nav.Cell=H->GetNumberField(TEXT("cell_m"));Nav.W=int32(H->GetNumberField(TEXT("width")));Nav.H=int32(H->GetNumberField(TEXT("height")));
     if(HB.Num()!=Nav.W*Nav.H*4)return Fail(TEXT("height raster size"));Nav.Heights.SetNumUninitialized(Nav.W*Nav.H);FMemory::Memcpy(Nav.Heights.GetData(),HB.GetData(),HB.Num());C->HeightHash=CrowdSha(HB);}
    {const TArray<TSharedPtr<FJsonValue>>* Radii=nullptr;if(D->TryGetArrayField(TEXT("node_radius"),Radii))for(const auto& V:*Radii)Nav.PreparedNodeRadius.Add(float(V->AsNumber()));}
    for(const auto& V:D->GetArrayField(TEXT("nodes"))){const auto& A=V->AsArray();Nav.Nodes.Add(FVector2D(A[0]->AsNumber(),A[1]->AsNumber()));}
    const auto& Weights=D->GetArrayField(TEXT("edge_weights"));int32 EI=0;
    for(const auto& V:D->GetArrayField(TEXT("edges"))){const auto& A=V->AsArray();truthcrowd::FEdge E;E.A=int32(A[0]->AsNumber());E.B=int32(A[1]->AsNumber());E.Kind=truthcrowd::EKind(uint8(A[2]->AsNumber()));
        E.LW=float(A[3]->AsNumber());E.RW=float(A[4]->AsNumber());E.Signal=int32(A[5]->AsNumber());E.Phase=int32(A[6]->AsNumber());E.Weight=Weights.IsValidIndex(EI)?float(Weights[EI]->AsNumber()):1.f;++EI;
        if(!Nav.Nodes.IsValidIndex(E.A)||!Nav.Nodes.IsValidIndex(E.B))return Fail(TEXT("edge index"));Nav.Edges.Add(E);}
    for(const auto& V:D->GetArrayField(TEXT("destinations"))){const auto O=V->AsObject();truthcrowd::FDest X;X.Edge=int32(O->GetNumberField(TEXT("edge")));X.T=O->GetNumberField(TEXT("t"));
        const auto& P=O->GetArrayField(TEXT("xy"));X.XY=FVector2D(P[0]->AsNumber(),P[1]->AsNumber());X.Z=float(O->GetNumberField(TEXT("z")));X.Weight=float(O->GetNumberField(TEXT("weight")));X.Facing=float(O->GetNumberField(TEXT("facing")));
        const FString K=O->GetStringField(TEXT("kind"));X.Kind=K==TEXT("plaza")?1:K==TEXT("boundary")?2:K==TEXT("waypoint")?3:K==TEXT("transit")?4:K==TEXT("seat")?5:0;if(!Nav.Edges.IsValidIndex(X.Edge))return Fail(TEXT("destination edge"));
        const TArray<TSharedPtr<FJsonValue>>* SeatRange=nullptr;if(O->TryGetArrayField(TEXT("seats"),SeatRange)&&SeatRange->Num()==2){X.SeatBegin=int32((*SeatRange)[0]->AsNumber());X.SeatEnd=int32((*SeatRange)[1]->AsNumber());}
        Nav.Dests.Add(X);}
    for(const auto& V:D->GetArrayField(TEXT("idle_spots"))){const auto O=V->AsObject();truthcrowd::FIdleSpot X;const auto& P=O->GetArrayField(TEXT("xy"));X.XY=FVector2D(P[0]->AsNumber(),P[1]->AsNumber());
        X.Z=float(O->GetNumberField(TEXT("z")));X.Radius=float(O->GetNumberField(TEXT("radius")));X.Weight=float(O->GetNumberField(TEXT("weight")));Nav.Idle.Add(X);}
    int32 TimelineSignals=0;
    for(const auto& V:D->GetArrayField(TEXT("signals"))){const auto O=V->AsObject();truthcrowd::FSignal S;S.Cycle=O->GetNumberField(TEXT("cycle_s"));S.Offset=O->GetNumberField(TEXT("offset_s"));
        const auto& Ph=O->GetArrayField(TEXT("phases"));for(int32 I=0;I<2&&I<Ph.Num();++I){const auto P=Ph[I]->AsObject();S.Start[I]=P->GetNumberField(TEXT("walk_start_s"));S.Walk[I]=P->GetNumberField(TEXT("walk_s"));S.Flash[I]=P->GetNumberField(TEXT("flash_s"));}
        const TArray<TSharedPtr<FJsonValue>>* Tl=nullptr;
        if(O->TryGetArrayField(TEXT("timeline"),Tl)&&Tl->Num()){for(const auto& E:*Tl){const auto& P=E->AsArray();S.TlT.Add(P[0]->AsNumber());S.TlS.Add(uint8(P[1]->AsNumber()));}++TimelineSignals;}
        if(!(S.Cycle>5))return Fail(TEXT("signal cycle"));Nav.Signals.Add(S);}
    for(const auto& V:D->GetArrayField(TEXT("obstacles"))){const auto& A=V->AsArray();truthcrowd::FObstacle O;O.XY=FVector2D(A[0]->AsNumber(),A[1]->AsNumber());O.R=float(A[2]->AsNumber());Nav.Obstacles.Add(O);}
    if(Nav.Edges.Num()<4||Nav.Dests.IsEmpty())return Fail(TEXT("empty navigation"));
    Nav.Finalize();
    // Asset manifest: v2 (MakeHuman bodies) when imported, else v1.
    const FString V2Path=Root/TEXT("data/assets/crowd_v2/crowd_assets_v2.json"),V3Path=Root/TEXT("data/assets/crowd_v3/crowd_assets_v3.json"),V4Path0=Root/TEXT("data/assets/crowd_v4/crowd_assets_v4.json");
    // v5 (same schema as v4 + v5 gait + locomotion-mode frames) is preferred when imported; -TTCrowdAssetsV4 forces the v4 set.
    // v7 (Rocketbox avatars + mocap, same schema + optional v7 fields) is the default since v7.2 when imported; -TTCrowdAssetsV5 (or an
    // older set's flag) selects the MakeHuman v5 set. -TTCrowdAssetsV7 is accepted (no-op).
    const FString V7Path=Root/TEXT("data/assets/crowd_v7/crowd_assets_v7.json");
    const bool UseV7=FPaths::FileExists(V7Path)&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV5"))&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV4"))&&
        !FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV3"))&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV2"))&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV1"));
    const FString V5Path=UseV7?V7Path:Root/TEXT("data/assets/crowd_v5/crowd_assets_v5.json");
    C->bV5=!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV4"))&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV3"))&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV2"))&&
        !FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV1"))&&FPaths::FileExists(V5Path);
    const FString V4Path=C->bV5?V5Path:V4Path0;
    const bool ForceV1=FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV1"));
    C->bV3=!ForceV1&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV2"))&&(FPaths::FileExists(V3Path)||FPaths::FileExists(V4Path));
    C->bV4=C->bV3&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdAssetsV3"))&&FPaths::FileExists(V4Path);
    if(C->bV3&&!C->bV4&&!FPaths::FileExists(V3Path))C->bV3=false;
    C->bV2=C->bV3||(!ForceV1&&FPaths::FileExists(V2Path)); // v3 bodies use the v2 body/outfit schema
    C->AssetsPath=C->bV4?V4Path:C->bV3?V3Path:C->bV2?V2Path:Root/TEXT("data/assets/crowd_v1/crowd_assets_v1.json");
    TArray<uint8> AB;FString AText;TSharedPtr<FJsonObject> Assets;
    if(!FFileHelper::LoadFileToArray(AB,*C->AssetsPath)||!FFileHelper::LoadFileToString(AText,*C->AssetsPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(AText),Assets)||!Assets)return Fail(TEXT("crowd asset manifest"));
    C->AssetsHash=CrowdSha(AB);
    C->WalkPhases=int32(Assets->GetNumberField(TEXT("phases")));
    TArray<FString> Idle;for(const auto& V:Assets->GetArrayField(TEXT("idle")))Idle.Add(V->AsString());
    C->IdleCount=Idle.Num();C->PosesPerApp=2*C->WalkPhases+C->IdleCount;
    TArray<FString> PoseNames;
    if(C->bV3){for(const auto& V:Assets->GetArrayField(TEXT("frames")))PoseNames.Add(V->AsString());C->PosesPerApp=PoseNames.Num();
        if(!C->bV4)C->RowsPerFrame=int32(Assets->GetObjectField(TEXT("vat"))->GetNumberField(TEXT("rows_per_frame")));
        else{C->RideBase=PoseNames.IndexOfByKey(FString(TEXT("ride_00")));C->RideStop=PoseNames.IndexOfByKey(FString(TEXT("ride_stop")));C->RidePhases=int32(Assets->GetNumberField(TEXT("ride_phases")));
            if(C->RideBase<0||C->RideStop<0||C->RidePhases<2)return Fail(TEXT("v4 ride frames"));
            if(C->bV5){const auto Lo=Assets->GetObjectField(TEXT("locomotion"));
                for(int32 G=1;G<truthcrowd::NumGaits;++G){const FString Name(truthcrowd::GaitNames[G]);const TSharedPtr<FJsonObject>* R=nullptr;if(!Lo->TryGetObjectField(Name,R))continue;
                    C->GaitBase[G]=PoseNames.IndexOfByKey(Name+TEXT("_00"));C->GaitPh[G]=int32((*R)->GetNumberField(TEXT("phases")));
                    if(C->GaitBase[G]<0||C->GaitPh[G]<2||C->GaitBase[G]+C->GaitPh[G]>PoseNames.Num())return Fail(TEXT("v5 locomotion frames ")+Name);}}}}
    else for(int32 P=0;P<C->PosesPerApp;++P)PoseNames.Add(P<2*C->WalkPhases?FString::Printf(TEXT("walk_%s_%02d"),P<C->WalkPhases?TEXT("slow"):TEXT("brisk"),P%C->WalkPhases):TEXT("idle_")+Idle[P-2*C->WalkPhases]);
    if(C->bV3&&(PoseNames.Num()<2*C->WalkPhases+C->IdleCount+1||PoseNames[2*C->WalkPhases+C->IdleCount]!=TEXT("idle_sit")))return Fail(TEXT("v3 frame list"));
    TMap<FString,TSharedPtr<FJsonObject>> MeshByName;
    truthcrowd::FConfig Config;
    TMap<int32,TSharedPtr<FJsonObject>> OutfitRegionPrior;FString AppearanceSubregion; // v7.1
    if(C->bV2) {
        C->NumColor=truthcrowd::NumColorFloats;
        for(const auto& BV:Assets->GetArrayField(TEXT("bodies"))) {
            const auto B=BV->AsObject();const int32 BI=Config.Bodies.Num();truthcrowd::FBodyDef Def;FBodyInfo Info;
            Def.Female=B->GetStringField(TEXT("sex"))==TEXT("female");const FString Age=B->GetStringField(TEXT("age"));Def.AgeClass=Age==TEXT("child")?0:Age==TEXT("elderly")?2:1;
            Def.StatureM=float(B->GetNumberField(TEXT("stature_m")));const auto St=B->GetObjectField(TEXT("strides_m"));Def.StrideM[0]=float(St->GetNumberField(TEXT("slow")));Def.StrideM[1]=float(St->GetNumberField(TEXT("brisk")));
            Info.Stature=Def.StatureM;Info.HeadZ=B->GetObjectField(TEXT("rest"))->GetNumberField(TEXT("head_z"));Info.HeadRadius=B->GetNumberField(TEXT("head_radius_m"));Info.ScalpTop=Info.Stature;
            {double V=0;if(B->TryGetNumberField(TEXT("scalp_radius_m"),V)&&V>0)Info.HeadRadius=V;if(B->TryGetNumberField(TEXT("scalp_top_m"),V)&&V>0)Info.ScalpTop=V;} // v7.3 hat fit: scalp (head skin) only, no hair volume
            Info.BackDepth=B->GetNumberField(TEXT("back_depth_m"));Info.HipHalf=B->GetNumberField(TEXT("hip_half_width_m"));Info.LegScale=B->GetNumberField(TEXT("leg_scale"));
            B->TryGetNumberField(TEXT("seat_contact_m"),Info.SeatContact);Def.LegScale=float(Info.LegScale);
            if(C->bV5)for(int32 G=1;G<truthcrowd::NumGaits;++G){double Sm=0;if(C->GaitPh[G]>0&&St->TryGetNumberField(FString(truthcrowd::GaitNames[G]),Sm))Def.LocoStride[G]=float(Sm);}
            if(C->bV5){static const TCHAR* Sets[4]={TEXT("slow"),TEXT("brisk"),TEXT("stroll"),TEXT("fast")};for(int32 K=0;K<4;++K){double Sm=0;if(St->TryGetNumberField(Sets[K],Sm))Def.WalkStride[K]=float(Sm);}
                // v7 (optional): natural cycle speeds / times, stop-start phases per walk set, turning-in-place clips.
                const TSharedPtr<FJsonObject>* Sp=nullptr;const TSharedPtr<FJsonObject>* Cs=nullptr;const TSharedPtr<FJsonObject>* Ph=nullptr;const TSharedPtr<FJsonObject>* Tu=nullptr;
                if(B->TryGetObjectField(TEXT("speeds_mps"),Sp)){for(int32 K=0;K<4;++K){double V=0;if((*Sp)->TryGetNumberField(Sets[K],V))Def.WalkSpeed[K]=float(V);}
                    for(int32 G=1;G<truthcrowd::NumGaits;++G){double V=0;if((*Sp)->TryGetNumberField(FString(truthcrowd::GaitNames[G]),V))Def.LocoSpeed[G]=float(V);}}
                if(B->TryGetObjectField(TEXT("cycle_s"),Cs))for(int32 K=0;K<4;++K){double V=0;if((*Cs)->TryGetNumberField(Sets[K],V))Def.WalkCycleS[K]=float(V);}
                if(B->TryGetObjectField(TEXT("stand_phases"),Ph))for(int32 K=0;K<4;++K){const TArray<TSharedPtr<FJsonValue>>* Pa=nullptr;if((*Ph)->TryGetArrayField(Sets[K],Pa)&&Pa->Num()==2){Def.StandPhase[K][0]=float((*Pa)[0]->AsNumber());Def.StandPhase[K][1]=float((*Pa)[1]->AsNumber());}}
                if(B->TryGetObjectField(TEXT("turns"),Tu))for(int32 K=0;K<truthcrowd::NumTurns;++K){const TSharedPtr<FJsonObject>* T1=nullptr;bool Ok=true;
                    if((*Tu)->TryGetObjectField(TurnNames[K],T1)&&(!(*T1)->TryGetBoolField(TEXT("usable"),Ok)||Ok)){Def.TurnRad[K]=float((*T1)->GetNumberField(TEXT("turn_rad")));Def.TurnSec[K]=float((*T1)->GetNumberField(TEXT("seconds")));}}
                const TSharedPtr<FJsonObject>* Dr=nullptr; // v7 directional stepping stride vectors (bake frame: x forward, y left)
                if(B->TryGetObjectField(TEXT("directional"),Dr))for(int32 K=0;K<truthcrowd::NumDirs;++K){const TSharedPtr<FJsonObject>* D1=nullptr;
                    if((*Dr)->TryGetObjectField(DirNames[K],D1)){const auto& V2=(*D1)->GetArrayField(TEXT("stride_vec_m"));Def.DirVec[K][0]=float(V2[0]->AsNumber());Def.DirVec[K][1]=float(V2[1]->AsNumber());
                        double Sec=0;if((*D1)->TryGetNumberField(TEXT("seconds"),Sec))Def.DirSec[K]=float(Sec);const TArray<TSharedPtr<FJsonValue>>* Sp2=nullptr; // v7.1
                        if((*D1)->TryGetArrayField(TEXT("stand_phases"),Sp2)&&Sp2->Num()==2){Def.DirStand[K][0]=float((*Sp2)[0]->AsNumber());Def.DirStand[K][1]=float((*Sp2)[1]->AsNumber());}}}}
            {const TSharedPtr<FJsonObject>* Sh=nullptr;double Ba=0,Bh=0;if(C->bV4&&B->TryGetObjectField(TEXT("shape"),Sh)&&(*Sh)->TryGetNumberField(TEXT("bmi_average_body"),Ba)&&(*Sh)->TryGetNumberField(TEXT("bmi_heavy_body"),Bh)){Def.BmiAvg=float(Ba);Def.BmiHeavy=float(Bh);}}
            for(int32 Hold=0;Hold<2;++Hold){const auto FO=B->GetObjectField(Hold?TEXT("frames_hold"):TEXT("frames"));auto& Out=Hold?Info.FramesHold:Info.Frames;Out.SetNum(C->PosesPerApp);
                for(int32 P=0;P<C->PosesPerApp;++P){const FString& N=PoseNames[P];
                    const TSharedPtr<FJsonObject>* R=nullptr;if(!FO->TryGetObjectField(N,R)){if(Hold)continue;return Fail(TEXT("missing attachment frames ")+N);}
                    Out[P].Head=ParseFrame((*R)->GetArrayField(TEXT("head")));Out[P].Chest=ParseFrame((*R)->GetArrayField(TEXT("chest")));Out[P].Pelvis=ParseFrame((*R)->GetArrayField(TEXT("pelvis")));
                    Out[P].Hand=BakeToLocal((*R)->GetArrayField(TEXT("hand_right")),0);
                    // v5: baked ground contact points (heel / ball per foot, bake frame metres) for the simulation's foot locking.
                    const TSharedPtr<FJsonObject>* Ct=nullptr;
                    if(C->bV5&&!Hold&&(*R)->TryGetObjectField(TEXT("contacts"),Ct))for(const TCHAR* Sd:{TEXT("left"),TEXT("right")}){const auto& V6=(*Ct)->GetArrayField(Sd);
                        for(int32 Q=0;Q<2;++Q)Def.Contacts.Add(FVector(V6[Q*3]->AsNumber(),V6[Q*3+1]->AsNumber(),V6[Q*3+2]->AsNumber()));}}}
            if(C->bV5&&Def.Contacts.Num()!=C->PosesPerApp*4)return Fail(TEXT("v5 contact points"));
            Config.Bodies.Add(Def);C->Bodies.Add(MoveTemp(Info));
            for(const auto& OV:B->GetArrayField(TEXT("outfits"))){const auto O=OV->AsObject();truthcrowd::FOutfitDef Od;Od.Body=BI;Od.Clo=float(O->GetNumberField(TEXT("clo")));
                bool Rain=false;O->TryGetBoolField(TEXT("rain"),Rain);Od.bRain=Rain;FString Hold;Od.bHold=O->TryGetStringField(TEXT("hold"),Hold)&&Hold==TEXT("right");
                const FString Bottom=O->GetStringField(TEXT("bottom"));Od.bSkirt=Bottom==TEXT("skirt")||Bottom==TEXT("dress");
                {double Tone=-1;if(O->TryGetNumberField(TEXT("skin_tone"),Tone))Od.Skin=float(Tone);} // v7 textured avatars
                {double Pr=1;if(O->TryGetNumberField(TEXT("prior"),Pr))Od.Prior=float(Pr);const TSharedPtr<FJsonObject>* Rp=nullptr; // v7.1 avatar / region garment priors
                 if(O->TryGetObjectField(TEXT("region_prior"),Rp))OutfitRegionPrior.Add(Config.OutfitDefs.Num(),*Rp);}
                Config.OutfitDefs.Add(Od);C->AppBody.Add(BI);C->AppHold.Add(Od.bHold);C->AppNames.Add(B->GetStringField(TEXT("key"))+TEXT("_")+O->GetStringField(TEXT("key")));}
        }
        if(C->bV3)for(const auto& V:Assets->GetArrayField(TEXT("outfits"))){const auto O=V->AsObject();MeshByName.Add(O->GetStringField(TEXT("body"))+TEXT("_")+O->GetStringField(TEXT("outfit")),O);}
        else for(const auto& V:Assets->GetArrayField(TEXT("meshes"))){const auto O=V->AsObject();MeshByName.Add(O->GetStringField(TEXT("body"))+TEXT("_")+O->GetStringField(TEXT("outfit"))+TEXT("/")+O->GetStringField(TEXT("name")),O);}
    } else {
        for(const auto& V:Assets->GetArrayField(TEXT("outfits")))C->AppNames.Add(V->AsString());
        for(const auto& V:Assets->GetArrayField(TEXT("meshes"))){const auto O=V->AsObject();MeshByName.Add(O->GetStringField(TEXT("outfit"))+TEXT("/")+O->GetStringField(TEXT("name")),O);}
    }
    C->NumApps=C->AppNames.Num();
    const bool VerifyPackages=!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdSkipPackageHash"));
    // Simulation configuration.
    int32 Count=int32(D->GetObjectField(TEXT("population"))->GetNumberField(TEXT("recommended")));FParse::Value(FCommandLine::Get(),TEXT("TTCrowdCount="),Count);
    int32 CrowdSeed=Seed;FParse::Value(FCommandLine::Get(),TEXT("TTCrowdSeed="),CrowdSeed);
    C->Requested=FMath::Clamp(Count,0,20000);
    C->LocalSolarHour=FMath::Fmod(EnvironmentUtc.GetHour()+EnvironmentUtc.GetMinute()/60.+Longitude/15.+48.,24.);
    int32 UseTod=1;FParse::Value(FCommandLine::Get(),TEXT("TTCrowdTimeOfDay="),UseTod);
    C->TimeOfDayFactor=UseTod?TimeOfDay(C->LocalSolarHour):1.;
    C->Effective=FMath::Max(0,FMath::RoundToInt(C->Requested*C->TimeOfDayFactor));
    // Clothing temperature: the crowd file's climate block (Koppen-Geiger class-typical coldest/warmest months from the scene's
    // ecology evidence) x season (hemisphere-aware) x local solar hour; v1 latitude proxy without it. No location tables.
    const double DayOfYear=EnvironmentUtc.GetDayOfYear();const double AbsLat=FMath::Abs(Latitude);
    const TSharedPtr<FJsonObject>* Climate=nullptr;
    if(D->TryGetObjectField(TEXT("climate"),Climate)&&Climate->IsValid()&&(*Climate)->HasField(TEXT("diurnal_half_range_c"))) {
        const double Cold=(*Climate)->GetNumberField(TEXT("coldest_month_c")),Warm=(*Climate)->GetNumberField(TEXT("warmest_month_c"));
        const double Peak=Latitude>=0?201.:18.;
        C->AirTempProxyC=(Cold+Warm)*.5+(Warm-Cold)*.5*FMath::Cos(2*PI*(DayOfYear-Peak)/365.25)+(*Climate)->GetNumberField(TEXT("diurnal_half_range_c"))*FMath::Cos(2*PI*(C->LocalSolarHour-15.)/24.);
        C->ClimateSource=TEXT("Koppen-Geiger ")+(*Climate)->GetStringField(TEXT("koppen_code"))+TEXT(" class-typical months x season x solar hour");
    } else {
        const double Season=FMath::Cos(2*PI*(DayOfYear-201)/365.25)*(Latitude>=0?1.:-1.);
        const double MeanC=28.-.45*FMath::Max(0.,AbsLat-15.)-0.004*FMath::Square(FMath::Max(0.,AbsLat-15.)),SwingC=FMath::Min(18.,.4*AbsLat);
        C->AirTempProxyC=MeanC+SwingC*Season;
    }
    {const double Decl=FMath::DegreesToRadians(23.44)*FMath::Sin(2*PI*(284.+DayOfYear)/365.);const double Ha=FMath::DegreesToRadians(15.*(C->LocalSolarHour-12.));const double La=FMath::DegreesToRadians(Latitude);
     Config.SunElevationDeg=FMath::RadiansToDegrees(FMath::Asin(FMath::Sin(La)*FMath::Sin(Decl)+FMath::Cos(La)*FMath::Cos(Decl)*FMath::Cos(Ha)));}
    double Rain=bStormEnabled?StormRainAmount:0.;FParse::Value(FCommandLine::Get(),TEXT("TTCrowdRain="),Rain);Config.RainAmount=FMath::Clamp(Rain,0.,1.);
    Config.AirTempC=C->AirTempProxyC;
    Config.Seed=CrowdSeed;Config.Warmth=FMath::Clamp((C->AirTempProxyC-8.)/20.,0.,1.);Config.Count=C->Effective;Config.Outfits=C->NumApps;Config.IdlePoses=C->IdleCount;
    // v3 layers of the crowd file (all optional): regional appearance, seats, queues, vehicle conflict windows, bus dwells.
    {const TSharedPtr<FJsonObject>* V3=nullptr;
     if(D->TryGetObjectField(TEXT("crowd_v3"),V3)&&V3->IsValid()) {
        C->V3Block=*V3;const auto& B3=*V3;
        const TSharedPtr<FJsonObject>* Ap=nullptr;
        if(B3->TryGetObjectField(TEXT("appearance"),Ap)&&Ap->IsValid()&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdGlobalAppearance"))) {
            const auto St=(*Ap)->GetObjectField(TEXT("stature_cm"));
            auto Pair=[&](const TCHAR* K,double* Out){const auto& A2=St->GetArrayField(K);Out[0]=A2[0]->AsNumber();Out[1]=A2[1]->AsNumber();};
            Pair(TEXT("adult_male"),Config.StatureCm[1][0]);Pair(TEXT("adult_female"),Config.StatureCm[1][1]);Pair(TEXT("elderly_male"),Config.StatureCm[2][0]);Pair(TEXT("elderly_female"),Config.StatureCm[2][1]);
            const auto Bmi=(*Ap)->GetObjectField(TEXT("bmi"));const auto& Men=Bmi->GetArrayField(TEXT("men"));const auto& Women=Bmi->GetArrayField(TEXT("women"));const auto& Bands=(*Ap)->GetArrayField(TEXT("bmi_bands_kg_m2"));
            for(int32 K=0;K<7&&K<Men.Num()&&K<Women.Num()&&K<Bands.Num();++K){Config.BmiP[0][K]=Men[K]->AsNumber();Config.BmiP[1][K]=Women[K]->AsNumber();Config.BmiBand[K][0]=Bands[K]->AsArray()[0]->AsNumber();Config.BmiBand[K][1]=Bands[K]->AsArray()[1]->AsNumber();}
            for(const auto& V:(*Ap)->GetArrayField(TEXT("skin_hair_components"))){const auto O=V->AsObject();truthcrowd::FConfig::FSkinComp K;K.W=O->GetNumberField(TEXT("weight"));K.Skin=O->GetNumberField(TEXT("skin"));K.Sd=O->GetNumberField(TEXT("skin_sd"));
                const auto& H=O->GetArrayField(TEXT("hair"));for(int32 I=0;I<5&&I<H.Num();++I)K.Hair[I]=H[I]->AsNumber();Config.SkinComps.Add(K);}
            Config.bRegional=Config.SkinComps.Num()>0;
            const auto Ctry=(*Ap)->GetObjectField(TEXT("country"));FString Iso,Sub;Ctry->TryGetStringField(TEXT("iso_a3"),Iso);Ctry->TryGetStringField(TEXT("subregion"),Sub);
            AppearanceSubregion=Sub;
            C->AppearanceSummary=FString::Printf(TEXT("%s/%s stature F%.1f M%.1f cm"),*Iso,*Sub,Config.StatureCm[1][1][0],Config.StatureCm[1][0][0]);
        }
        const TSharedPtr<FJsonObject>* Seating=nullptr;
        if(C->bV3&&B3->TryGetObjectField(TEXT("seating"),Seating)&&Seating->IsValid()) {
            for(const auto& V:(*Seating)->GetArrayField(TEXT("seats"))){const auto O=V->AsObject();truthcrowd::FSeat S;const auto& P2=O->GetArrayField(TEXT("xy"));const auto& A2=O->GetArrayField(TEXT("access"));
                S.XY=FVector2D(P2[0]->AsNumber(),P2[1]->AsNumber());S.Access=FVector2D(A2[0]->AsNumber(),A2[1]->AsNumber());S.Z=float(O->GetNumberField(TEXT("z")));S.Yaw=float(O->GetNumberField(TEXT("yaw")));
                S.Prop=int32(O->GetNumberField(TEXT("prop")));S.Edge=int32(O->GetNumberField(TEXT("edge")));if(!Nav.Edges.IsValidIndex(S.Edge))return Fail(TEXT("seat edge"));Nav.Seats.Add(S);}
            C->NumSeats=Nav.Seats.Num();C->NumProps=(*Seating)->GetArrayField(TEXT("props")).Num();
        }
        const TSharedPtr<FJsonObject>* Queues=nullptr;
        if(B3->TryGetObjectField(TEXT("queues"),Queues)&&Queues->IsValid())
            for(const auto& KV:(*Queues)->GetObjectField(TEXT("slots"))->Values){const int32 Dx=FCString::Atoi(*KV.Key);if(!Nav.Dests.IsValidIndex(Dx))continue;if(Nav.QueueSlots.Num()<=Dx)Nav.QueueSlots.SetNum(Dx+1);
                for(const auto& Q:KV.Value->AsArray()){const auto& Q2=Q->AsArray();Nav.QueueSlots[Dx].Add(FVector2D(Q2[0]->AsNumber(),Q2[1]->AsNumber()));}}
        const TSharedPtr<FJsonObject>* Veh=nullptr;
        if(B3->TryGetObjectField(TEXT("vehicles"),Veh)&&Veh->IsValid()&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdNoVehicleYield"))) {
            Nav.bVehicles=true;Nav.VehicleDurationS=(*Veh)->GetObjectField(TEXT("source"))->GetNumberField(TEXT("duration_s"));
            for(const auto& V:(*Veh)->GetArrayField(TEXT("crossing_windows"))){const auto& W3=V->AsArray();const int32 E=int32(W3[0]->AsNumber());if(!Nav.Edges.IsValidIndex(E))continue;
                if(Nav.Conflicts.Num()<=E)Nav.Conflicts.SetNum(E+1);Nav.Conflicts[E].Add(FVector2D(W3[1]->AsNumber(),W3[2]->AsNumber()));}
            for(const auto& KV:(*Veh)->GetObjectField(TEXT("bus_dwells"))->Values){const int32 Dx=FCString::Atoi(*KV.Key);if(!Nav.Dests.IsValidIndex(Dx))continue;if(Nav.Dwells.Num()<=Dx)Nav.Dwells.SetNum(Dx+1);
                for(const auto& W2:KV.Value->AsArray()){const auto& W3=W2->AsArray();Nav.Dwells[Dx].Add(FVector2D(W3[0]->AsNumber(),W3[1]->AsNumber()));}}
        }
     }}
    // v4 block: pedestrian yield windows and the cycling network (all optional).
    {const TSharedPtr<FJsonObject>* V4=nullptr;
     if(C->bV4&&D->TryGetObjectField(TEXT("crowd_v4"),V4)&&V4->IsValid()) {
        const TSharedPtr<FJsonObject>* Y=nullptr;
        if((*V4)->TryGetObjectField(TEXT("yield_crossings"),Y)&&Y->IsValid()&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdNoVehicleYield")))
            for(const auto& V:(*Y)->GetArrayField(TEXT("windows"))){const auto& W3=V->AsArray();const int32 E=int32(W3[0]->AsNumber());if(!Nav.Edges.IsValidIndex(E))continue;
                if(Nav.YieldWins.Num()<=E)Nav.YieldWins.SetNum(E+1);if(Nav.YieldWins[E].IsEmpty())++C->YieldEdges;Nav.YieldWins[E].Add(FVector2D(W3[1]->AsNumber(),W3[2]->AsNumber()));++C->YieldWindows;}
        const TSharedPtr<FJsonObject>* Cy=nullptr;
        if((*V4)->TryGetObjectField(TEXT("cycling"),Cy)&&Cy->IsValid()&&(*Cy)->GetArrayField(TEXT("edges")).Num()) {
            for(const auto& V:(*Cy)->GetArrayField(TEXT("nodes"))){const auto& A2=V->AsArray();Nav.CycNodes.Add(FVector2D(A2[0]->AsNumber(),A2[1]->AsNumber()));}
            for(const auto& V:(*Cy)->GetArrayField(TEXT("edges"))){const auto& A2=V->AsArray();truthcrowd::FCycEdge E;E.A=int32(A2[0]->AsNumber());E.B=int32(A2[1]->AsNumber());E.Kind=uint8(A2[2]->AsNumber());E.Signal=int32(A2[3]->AsNumber());
                if(!Nav.CycNodes.IsValidIndex(E.A)||!Nav.CycNodes.IsValidIndex(E.B))return Fail(TEXT("cycle edge index"));Nav.CycEdges.Add(E);}
            for(const auto& V:(*Cy)->GetArrayField(TEXT("signals"))){const auto O=V->AsObject();truthcrowd::FCycSignal Sg;Sg.Cycle=O->GetNumberField(TEXT("cycle_s"));
                for(const auto& T:O->GetArrayField(TEXT("timeline"))){const auto& A2=T->AsArray();Sg.TlT.Add(A2[0]->AsNumber());Sg.TlS.Add(uint8(A2[1]->AsNumber()));}Nav.CycSignals.Add(Sg);}
            const TSharedPtr<FJsonObject>* Vw=nullptr;
            if((*Cy)->TryGetObjectField(TEXT("vehicles"),Vw)&&Vw->IsValid()&&!FParse::Param(FCommandLine::Get(),TEXT("TTCrowdNoVehicleYield")))
                for(const auto& V:(*Vw)->GetArrayField(TEXT("windows"))){const auto& W3=V->AsArray();const int32 E=int32(W3[0]->AsNumber());if(!Nav.CycEdges.IsValidIndex(E))continue;
                    if(Nav.CycConflicts.Num()<=E)Nav.CycConflicts.SetNum(E+1);Nav.CycConflicts[E].Add(FVector2D(W3[1]->AsNumber(),W3[2]->AsNumber()));}
            for(const auto& V:(*Cy)->GetArrayField(TEXT("ped_crossings"))){const auto& A2=V->AsArray();const int32 Pe=int32(A2[0]->AsNumber());if(!Nav.Edges.IsValidIndex(Pe))continue;
                truthcrowd::FPedCycle X;X.CycEdge=int32(A2[1]->AsNumber());X.S=float(A2[2]->AsNumber());if(!Nav.CycEdges.IsValidIndex(X.CycEdge))continue;if(Nav.PedCycle.Num()<=Pe)Nav.PedCycle.SetNum(Pe+1);Nav.PedCycle[Pe].Add(X);}
            const auto Pri=(*Cy)->GetObjectField(TEXT("priors"));const auto Kf=Pri->GetObjectField(TEXT("kind_factor"));
            Nav.CycKindFactor[0]=float(Kf->GetNumberField(TEXT("cycleway")));Nav.CycKindFactor[1]=float(Kf->GetNumberField(TEXT("road_lane")));Nav.CycKindFactor[2]=float(Kf->GetNumberField(TEXT("shared_path")));Nav.CycKindFactor[3]=0;
            Nav.FinalizeCycling();
            int32 Cyc=FMath::RoundToInt(FMath::Min(400.,(*Cy)->GetNumberField(TEXT("expected_cyclists_midday"))*C->TimeOfDayFactor));FParse::Value(FCommandLine::Get(),TEXT("TTCrowdCyclists="),Cyc);
            Config.Cyclists=FMath::Clamp(Cyc,0,1000);Config.HelmetRate=Pri->GetNumberField(TEXT("helmet_rate"));
            const auto G=Assets->GetObjectField(TEXT("bike"))->GetObjectField(TEXT("geometry_reference"));Config.WheelR=G->GetNumberField(TEXT("wheel_r"));Config.Gear=G->GetNumberField(TEXT("gear"));
            auto V3d=[&](const TCHAR* K){const auto& A2=G->GetArrayField(K);return FVector(A2[0]->AsNumber()*100.,-A2[1]->AsNumber()*100.,A2[2]->AsNumber()*100.);};
            C->BikeRear=V3d(TEXT("rear_axle"));C->BikeFront=V3d(TEXT("front_axle"));C->BikeBB=V3d(TEXT("bb"));C->BikeCrank=G->GetNumberField(TEXT("crank"))*100.;C->BikePedalY=G->GetNumberField(TEXT("pedal_y"))*100.;
            C->BikeWheelR=Config.WheelR;C->BikeGear=Config.Gear;
            C->CyclingSummary=FString::Printf(TEXT("%s share=%.3f helmet=%.2f network_edges=%d signals=%d expected_midday=%.1f"),*Pri->GetStringField(TEXT("basis")),Pri->GetNumberField(TEXT("share")),Config.HelmetRate,
                Nav.CycEdges.Num(),Nav.CycSignals.Num(),(*Cy)->GetNumberField(TEXT("expected_cyclists_midday")));
        }
     }}
    Config.SitPose=C->IdleCount;
    // v7.1 region garment prior (avatar catalogue: region_prior {UN subregion: multiplier, default: multiplier}; the crowd file's
    // appearance subregion, 'default' without one). Nothing is keyed by scene.
    for(const auto& KV:OutfitRegionPrior){double M=1;if(!KV.Value->TryGetNumberField(AppearanceSubregion.IsEmpty()?FString(TEXT("default")):AppearanceSubregion,M))KV.Value->TryGetNumberField(TEXT("default"),M);
        if(Config.OutfitDefs.IsValidIndex(KV.Key))Config.OutfitDefs[KV.Key].Prior*=float(M);}
    {bool Var=false;Config.bAvatarVariety=Assets->TryGetBoolField(TEXT("avatar_variety"),Var)&&Var;}
    {bool Fi=false;Config.bFootIK=Assets->TryGetBoolField(TEXT("foot_ik"),Fi)&&Fi;} // v7.4 per-foot lock (baked leg weights)
    {bool Hf=true;Config.bHatsFitted=!Assets->TryGetBoolField(TEXT("hats_fitted"),Hf)||Hf;} // v7.2: crowd_v7 has no hat fit yet
    if(C->bV5) {
        // v5 frame layout for the shared pose blend (walk sets by name; idles after the v4 walk blocks; ride; locomotion modes).
        auto& L=Config.Layout;L.bValid=true;L.WalkPhases=C->WalkPhases;L.IdleBase=2*C->WalkPhases;L.IdleCount=C->IdleCount;L.RideBase=C->RideBase;L.RidePhases=C->RidePhases;L.RideStop=C->RideStop;
        static const TCHAR* Sets[4]={TEXT("walk_slow_00"),TEXT("walk_brisk_00"),TEXT("walk_stroll_00"),TEXT("walk_fast_00")};
        for(int32 K=0;K<4;++K)L.WalkSetBase[K]=PoseNames.IndexOfByKey(FString(Sets[K]));
        if(L.WalkSetBase[0]!=0||L.WalkSetBase[1]!=C->WalkPhases)return Fail(TEXT("v5 walk set layout"));
        for(int32 G=0;G<truthcrowd::NumGaits;++G){L.GaitBase[G]=C->GaitBase[G];L.GaitPh[G]=C->GaitPh[G];}
        const TSharedPtr<FJsonObject>* Tu=nullptr; // v7 turning-in-place frames
        if(Assets->TryGetObjectField(TEXT("turns"),Tu))for(int32 K=0;K<truthcrowd::NumTurns;++K){const TSharedPtr<FJsonObject>* T1=nullptr;
            if((*Tu)->TryGetObjectField(TurnNames[K],T1)){L.TurnBase[K]=PoseNames.IndexOfByKey(FString(TurnNames[K])+TEXT("_00"));L.TurnPh[K]=int32((*T1)->GetNumberField(TEXT("phases")));
                if(L.TurnBase[K]<0||L.TurnBase[K]+L.TurnPh[K]>PoseNames.Num())return Fail(TEXT("v7 turn frames ")+FString(TurnNames[K]));}}
        {double Sv=0;if(Assets->TryGetNumberField(TEXT("stand_speed_mps"),Sv)&&Sv>0)L.StandV=float(Sv);} // v7 stepping threshold
        {const TSharedPtr<FJsonObject>* Cu=nullptr; // v7.1 curved walks (sets slow / brisk / stroll / fast -> layout set index)
         static const TCHAR* CSets[4]={TEXT("slow"),TEXT("brisk"),TEXT("stroll"),TEXT("fast")};
         if(Assets->TryGetObjectField(TEXT("curves"),Cu))for(int32 K=0;K<4;++K){const TSharedPtr<FJsonObject>* C1=nullptr;if(!(*Cu)->TryGetObjectField(CSets[K],C1))continue;
            L.CurveBase[K][0]=PoseNames.IndexOfByKey((*C1)->GetStringField(TEXT("left")));L.CurveBase[K][1]=PoseNames.IndexOfByKey((*C1)->GetStringField(TEXT("right")));
            L.CurvePh=int32((*C1)->GetNumberField(TEXT("phases")));L.CurveRad=float((*C1)->GetNumberField(TEXT("turn_rad")));
            if(L.CurveBase[K][0]<0||L.CurveBase[K][1]<0||L.CurveBase[K][0]+L.CurvePh>PoseNames.Num()||L.CurveBase[K][1]+L.CurvePh>PoseNames.Num())return Fail(TEXT("v7.1 curve frames"));}}
        const TSharedPtr<FJsonObject>* Dr=nullptr; // v7 directional stepping frames
        if(Assets->TryGetObjectField(TEXT("directional"),Dr))for(int32 K=0;K<truthcrowd::NumDirs;++K){const TSharedPtr<FJsonObject>* D1=nullptr;
            if((*Dr)->TryGetObjectField(DirNames[K],D1)){L.DirBase[K]=PoseNames.IndexOfByKey(FString(DirNames[K])+TEXT("_00"));L.DirPh[K]=int32((*D1)->GetNumberField(TEXT("phases")));
                if(L.DirBase[K]<0||L.DirBase[K]+L.DirPh[K]>PoseNames.Num())return Fail(TEXT("v7 directional frames ")+FString(DirNames[K]));}}
    }
    // v5 locomotion scenario flags: -TTCrowdLocomotion="jog=2,run=1,sneak=50,crawl=50" (rate multipliers, 0 disables a mode),
    // -TTCrowdJaywalk=<rate> (default 0); jogging peaks follow the local solar hour.
    Config.LocalHour=C->LocalSolarHour;FParse::Value(FCommandLine::Get(),TEXT("TTCrowdJaywalk="),Config.JaywalkRate);
    {FString Loco;if(FParse::Value(FCommandLine::Get(),TEXT("TTCrowdLocomotion="),Loco,false)){TArray<FString> Parts;Loco.ParseIntoArray(Parts,TEXT(","));
        for(const FString& Pt:Parts){FString K,V;if(!Pt.Split(TEXT("="),&K,&V))return Fail(TEXT("TTCrowdLocomotion syntax ")+Pt);int32 Gi=-1;
            for(int32 G=0;G<truthcrowd::NumGaits;++G)if(K.TrimStartAndEnd()==FString(truthcrowd::GaitNames[G]))Gi=G;if(Gi<0)return Fail(TEXT("TTCrowdLocomotion mode ")+K);Config.LocoRate[Gi]=FCString::Atod(*V);}}}
    if(!C->bV2){const auto Strides=Assets->GetObjectField(TEXT("strides_m"));Config.StrideM[0]=Strides->GetNumberField(TEXT("slow"));Config.StrideM[1]=Strides->GetNumberField(TEXT("brisk"));}
    if(C->Effective==0){Crowd=C;UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROWD_READY agents=0 requested=%d tod=%.3f"),C->Requested,C->TimeOfDayFactor);return true;}
    C->Sim.Init(Config);C->InitialChecksum=C->Sim.Checksum();C->NumCyclists=C->Sim.Agents.Num()-C->Sim.FirstCyclist;
    // Instanced pose components (only appearances in use).
    const int32 NA=C->Sim.Agents.Num();
    TArray<int32> PerApp;PerApp.Init(0,C->NumApps);C->Slot.SetNum(NA);C->Shown.Init(-1,NA);C->LastXf.Init(FTransform::Identity,NA);C->LastVisible.Init(0,NA);
    for(int32 I=0;I<NA;++I){const int32 O=FMath::Clamp<int32>(C->Sim.Agents[I].Outfit,0,C->NumApps-1);C->Sim.Agents[I].Outfit=uint8(O);C->Slot[I]=PerApp[O]++;}
    const FTransform Hidden(FQuat::Identity,FVector(0,0,-1e7),FVector(1e-3));
    auto NewIsm=[&](UStaticMesh* Mesh,int32 Floats,int32 N){auto* Ism=NewObject<UInstancedStaticMeshComponent>(this);Ism->SetStaticMesh(Mesh);Ism->SetMobility(EComponentMobility::Movable);
        Ism->SetCollisionEnabled(ECollisionEnabled::NoCollision);Ism->SetCastShadow(true);Ism->NumCustomDataFloats=Floats;Ism->SetCanEverAffectNavigation(false);
        Ism->SetupAttachment(RootComponent);Ism->RegisterComponent();SceneComponents.Add(Ism);
        TArray<FTransform> Xf;Xf.Init(Hidden,N);Ism->AddInstances(Xf,false,true);Ism->SetHasPerInstancePrevTransforms(true);return Ism;};
    C->Components.Init(nullptr,C->bV3?C->NumApps:C->NumApps*C->PosesPerApp);
    if(C->bV3) {
        C->NumColor=C->bV4?(Config.bFootIK?NumV7Floats:NumV4Floats):NumV3Floats;C->AppRowBase.Init(0,C->NumApps);C->AppRows.Init(1,C->NumApps);C->LastVat.SetNum(NA);
        for(int32 O=0;O<C->NumApps;++O) {
            const auto* Rec=MeshByName.Find(C->AppNames[O]);if(!Rec)return Fail(TEXT("missing v3 outfit ")+C->AppNames[O]);
            C->AppRowBase[O]=int32((*Rec)->GetNumberField(TEXT("row_base")));C->AppRows[O]=C->bV4?int32((*Rec)->GetNumberField(TEXT("rows_per_frame"))):C->RowsPerFrame;
            if(!PerApp[O])continue;
            if(VerifyPackages){TArray<uint8> PB;if(!FFileHelper::LoadFileToArray(PB,*(Root/(*Rec)->GetStringField(TEXT("package"))))||CrowdSha(PB)!=(*Rec)->GetStringField(TEXT("package_sha256")))return Fail(TEXT("v3 outfit package hash ")+C->AppNames[O]);}
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,*(*Rec)->GetStringField(TEXT("mesh")));if(!Mesh)return Fail(TEXT("cannot load ")+C->AppNames[O]);
            C->Components[O]=NewIsm(Mesh,C->NumColor,PerApp[O]);
        }
        // CC0 seating props (static instances; accessory material: main + trim colours).
        if(C->V3Block.IsValid()&&C->NumProps) {
            TMap<FString,TArray<FTransform>> Items;TMap<FString,TArray<int32>> ItemProp;
            for(const auto& V:C->V3Block->GetObjectField(TEXT("seating"))->GetArrayField(TEXT("props"))){const auto O=V->AsObject();const double Z=O->GetNumberField(TEXT("z"));
                for(const auto& IV:O->GetArrayField(TEXT("items"))){const auto I=IV->AsObject();const auto& P2=I->GetArrayField(TEXT("xy"));const FString M=I->GetStringField(TEXT("mesh"));
                    Items.FindOrAdd(M).Add(FTransform(FRotator(0,-FMath::RadiansToDegrees(I->GetNumberField(TEXT("yaw"))),0),FVector(P2[0]->AsNumber()*100,-P2[1]->AsNumber()*100,(Z+Nav.HeightAt(FVector2D(P2[0]->AsNumber(),P2[1]->AsNumber()))-Z)*100+.5)));
                    ItemProp.FindOrAdd(M).Add(int32(O->GetNumberField(TEXT("id"))));}}
            const auto PropsRec=Assets->GetObjectField(TEXT("props"));
            for(auto& KV:Items) {
                const TSharedPtr<FJsonObject>* R=nullptr;if(!PropsRec->TryGetObjectField(KV.Key,R))return Fail(TEXT("missing prop mesh ")+KV.Key);
                if(VerifyPackages){TArray<uint8> PB;if(!FFileHelper::LoadFileToArray(PB,*(Root/(*R)->GetStringField(TEXT("package"))))||CrowdSha(PB)!=(*R)->GetStringField(TEXT("package_sha256")))return Fail(TEXT("prop package hash ")+KV.Key);}
                auto* Mesh=LoadObject<UStaticMesh>(nullptr,*(*R)->GetStringField(TEXT("mesh")));if(!Mesh)return Fail(TEXT("cannot load prop ")+KV.Key);
                auto* Ism=NewIsm(Mesh,truthcrowd::NumAccFloats,KV.Value.Num());Ism->SetHasPerInstancePrevTransforms(false);
                for(int32 I=0;I<KV.Value.Num();++I){Ism->UpdateInstanceTransform(I,KV.Value[I],false,false,true);
                    // Weathered timber / painted wood + dark metal (benches); light table/chair tops + black frames (cafe sets).
                    const uint32 H=uint32(ItemProp[KV.Key][I])*2654435761u;const float J=.85f+.3f*float(H%1000)/1000.f;
                    const bool Bench=KV.Key==TEXT("bench");
                    const float Data[6]={(Bench?.20f:.55f)*J,(Bench?.12f:.53f)*J,(Bench?.06f:.50f)*J,.035f,.037f,.04f};Ism->SetCustomData(I,TArrayView<const float>(Data,6),false);}
                Ism->MarkRenderStateDirty();C->PropIsm.Add(Ism);
            }
        }
    }
    else for(int32 O=0;O<C->NumApps;++O)for(int32 P=0;P<C->PosesPerApp;++P) {
        if(!PerApp[O])continue;
        const FString& Name=PoseNames[P];
        const auto* Rec=MeshByName.Find(C->AppNames[O]+TEXT("/")+Name);if(!Rec)return Fail(TEXT("missing pose mesh ")+C->AppNames[O]+TEXT("/")+Name);
        if(VerifyPackages){TArray<uint8> PB;if(!FFileHelper::LoadFileToArray(PB,*(Root/(*Rec)->GetStringField(TEXT("file"))))||CrowdSha(PB)!=(*Rec)->GetStringField(TEXT("sha256")))return Fail(TEXT("pose mesh package hash ")+Name);}
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*(*Rec)->GetStringField(TEXT("mesh")));if(!Mesh)return Fail(TEXT("cannot load ")+Name);
        C->Components[O*C->PosesPerApp+P]=NewIsm(Mesh,C->NumColor,PerApp[O]);
    }
    if(C->bV3)for(int32 I=0;I<NA;++I){const auto& A=C->Sim.Agents[I];TArray<float> Data(A.Color,truthcrowd::NumColorFloats);Data.SetNumZeroed(C->NumColor);
        FMemory::Memcpy(Data.GetData(),A.Color,sizeof(float)*truthcrowd::NumColorFloats);if(C->bV4)Data[31]=A.MorphW;C->Components[A.Outfit]->SetCustomData(C->Slot[I],Data,false);}
    // v4: bicycle parts (frame, wheels, crank, pedals) for every cyclist; paint colour per instance.
    if(C->bV4&&C->NumCyclists>0) {
        const auto BikeRec=Assets->GetObjectField(TEXT("bike"));const auto Parts=BikeRec->GetObjectField(TEXT("parts"));
        static const TCHAR* PartNames[4]={TEXT("frame"),TEXT("wheel"),TEXT("crank"),TEXT("pedal")};const int32 PerBike[4]={1,2,1,2};
        C->CycSlot.Init(-1,NA);int32 K=0;for(int32 I=0;I<NA;++I)if(C->Sim.Agents[I].bCyclist)C->CycSlot[I]=K++;
        for(int32 Pp=0;Pp<4;++Pp){const auto R=Parts->GetObjectField(PartNames[Pp]);
            if(VerifyPackages){TArray<uint8> PB;if(!FFileHelper::LoadFileToArray(PB,*(Root/R->GetStringField(TEXT("package"))))||CrowdSha(PB)!=R->GetStringField(TEXT("package_sha256")))return Fail(TEXT("bike package hash ")+FString(PartNames[Pp]));}
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,*R->GetStringField(TEXT("mesh")));if(!Mesh)return Fail(TEXT("cannot load bike part ")+FString(PartNames[Pp]));
            C->Bike[Pp]=NewIsm(Mesh,3,K*PerBike[Pp]);}
        for(int32 I=0;I<NA;++I){const int32 Cs=C->CycSlot[I];if(Cs<0)continue;const auto& A=C->Sim.Agents[I];const TArray<float> Paint(A.BikeColor,3);
            for(int32 Pp=0;Pp<4;++Pp)for(int32 Q=0;Q<PerBike[Pp];++Q)C->Bike[Pp]->SetCustomData(Cs*PerBike[Pp]+Q,Paint,false);}
        C->LastBikeXf.Init(FTransform::Identity,K*NumBikeParts);
        for(auto* Ism:C->Bike)if(Ism)Ism->MarkRenderStateDirty();
    }
    // v1/v2 pose-mesh sets only (one component per outfit x pose). v3/v4 have one VAT component per outfit (custom data set
    // above); this branch used to hang off the v4 bicycle block, so a v4 crowd without cyclists indexed NumApps components
    // as NumApps x PosesPerApp (array-index assertion).
    else if(!C->bV3)for(int32 I=0;I<NA;++I){const auto& A=C->Sim.Agents[I];TArray<float> Data(A.Color,C->NumColor);
        for(int32 P=0;P<C->PosesPerApp;++P)if(auto* Ism=C->Components[A.Outfit*C->PosesPerApp+P])Ism->SetCustomData(C->Slot[I],Data,false);}
    // Accessories: one component per type; slot per wearing agent (hats 0..2, bags 3..4, umbrella 5).
    int32 NumHat=0,NumBag=0,NumUmb=0;
    if(C->bV2) {
        for(int32 K=0;K<3;++K){C->AccSlot[K].Init(-1,NA);C->LastAccXf[K].Init(FTransform::Identity,NA);}
        int32 PerAcc[NumAcc]={};
        for(int32 I=0;I<NA;++I){const auto& A=C->Sim.Agents[I];
            if(A.Hat>=0){C->AccSlot[0][I]=PerAcc[HatAcc(A.Hat)]++;++NumHat;}
            if(A.Bag>=0){C->AccSlot[1][I]=PerAcc[3+A.Bag]++;++NumBag;}
            if(A.bUmbrella){C->AccSlot[2][I]=PerAcc[5]++;++NumUmb;}}
        const auto AccObj=Assets->GetObjectField(TEXT("accessories"));
        for(int32 K=0;K<NumAcc;++K){if(!PerAcc[K])continue;const auto R=K==6?Assets->GetObjectField(TEXT("props"))->GetObjectField(AccNames[K]):AccObj->GetObjectField(AccNames[K]);
            if(VerifyPackages){TArray<uint8> PB;if(!FFileHelper::LoadFileToArray(PB,*(Root/R->GetStringField(TEXT("package"))))||CrowdSha(PB)!=R->GetStringField(TEXT("package_sha256")))return Fail(TEXT("accessory package hash ")+FString(AccNames[K]));}
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,*R->GetStringField(TEXT("mesh")));if(!Mesh)return Fail(TEXT("cannot load accessory ")+FString(AccNames[K]));
            C->Acc[K]=NewIsm(Mesh,truthcrowd::NumAccFloats,PerAcc[K]);}
        for(int32 I=0;I<NA;++I){const auto& A=C->Sim.Agents[I];TArray<float> Data(A.AccColor,truthcrowd::NumAccFloats);
            if(A.Hat>=0)C->Acc[HatAcc(A.Hat)]->SetCustomData(C->AccSlot[0][I],Data,false);
            if(A.Bag>=0)C->Acc[3+A.Bag]->SetCustomData(C->AccSlot[1][I],Data,false);
            if(A.bUmbrella)C->Acc[5]->SetCustomData(C->AccSlot[2][I],Data,false);}
    }
    for(auto* Ism:C->Components)if(Ism)Ism->MarkRenderStateDirty();
    for(auto* Ism:C->Acc)if(Ism)Ism->MarkRenderStateDirty();
    C->InitSeconds=FPlatformTime::Seconds()-T0;Crowd=C;
    int32 NumGroups=0,NumStanding=0,NumChildren=0,NumElderly=0,NumFemale=0;for(const auto& G:C->Sim.Groups){NumGroups+=1;NumStanding+=G.bStanding;}
    for(const auto& A:C->Sim.Agents){NumChildren+=A.bChild;if(C->bV2){NumElderly+=Config.Bodies[A.Body].AgeClass==2;NumFemale+=Config.Bodies[A.Body].Female;}}
    int32 Live=0;for(auto* X:C->Components)Live+=X!=nullptr;
    {int32 Seated=0;for(const auto& A:C->Sim.Agents)Seated+=A.Mode==truthcrowd::EMode::Sit;
     UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROWD4_READY v4=%d cyclists=%d yield_edges=%d yield_windows=%d cycling=%s"),C->bV4?1:0,C->NumCyclists,C->YieldEdges,C->YieldWindows,*C->CyclingSummary);
     UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROWD3_READY vat=%d appearance=%s props=%d seats=%d seated_at_start=%d queue_stops=%d vehicle_windows=%d bus_dwell_stops=%d"),C->bV3?1:0,*C->AppearanceSummary,C->NumProps,C->NumSeats,Seated,
        [&]{int32 N=0;for(const auto& X:Nav.QueueSlots)N+=X.Num()>0;return N;}(),[&]{int32 N=0;for(const auto& X:Nav.Conflicts)N+=X.Num();return N;}(),[&]{int32 N=0;for(const auto& X:Nav.Dwells)N+=X.Num()>0;return N;}());}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROWD_READY assets=%s air_temp_c=%.1f rain=%.2f sun_el=%.1f agents=%d requested=%d tod_factor=%.3f solar_hour=%.2f groups=%d standing_groups=%d children=%d elderly=%d female=%d hats=%d bags=%d umbrellas=%d nodes=%d edges=%d dests=%d signals=%d timeline_signals=%d components=%d init_s=%.2f checksum=%lld file=%s"),
        C->bV5&&C->bV4?(C->AssetsPath.Contains(TEXT("crowd_v7"))?TEXT("v7"):TEXT("v5")):C->bV4?TEXT("v4"):C->bV3?TEXT("v3"):C->bV2?TEXT("v2"):TEXT("v1"),C->AirTempProxyC,Config.RainAmount,Config.SunElevationDeg,NA,C->Requested,C->TimeOfDayFactor,C->LocalSolarHour,NumGroups,NumStanding,NumChildren,NumElderly,NumFemale,NumHat,NumBag,NumUmb,
        Nav.Nodes.Num(),Nav.Edges.Num(),Nav.Dests.Num(),Nav.Signals.Num(),TimelineSignals,Live,C->InitSeconds,C->InitialChecksum,*Path);
    UpdateCrowd(0);
    return true;
}

namespace {
FFrame LerpFrame(const FFrame& A,const FFrame& B,double T){FFrame R;R.P=FMath::Lerp(A.P,B.P,T);R.F=FMath::Lerp(A.F,B.F,T).GetSafeNormal();R.U=FMath::Lerp(A.U,B.U,T).GetSafeNormal();return R;}
FPoseFrames LerpFrames(const FPoseFrames& A,const FPoseFrames& B,double T){FPoseFrames R;R.Head=LerpFrame(A.Head,B.Head,T);R.Chest=LerpFrame(A.Chest,B.Chest,T);R.Pelvis=LerpFrame(A.Pelvis,B.Pelvis,T);R.Hand=FMath::Lerp(A.Hand,B.Hand,T);return R;}
double Smooth01(double X){X=FMath::Clamp(X,0.,1.);return X*X*(3-2*X);}
}

void ATruthSimulation::UpdateCrowd(double TimeS) {
    if(!Crowd||Crowd->Sim.Agents.IsEmpty())return;
    auto& C=*Crowd;auto& Sim=C.Sim;Sim.EvaluateTo(FMath::Max(0.,TimeS));C.LastTime=TimeS;
    if(C.bV3) {
        // v3: one instance per agent in its outfit's VAT component. Pose = lerp(lerp(walk phase i, i+1, t), idle/sit pose, w):
        // the walk phase follows travelled distance / stride (planted feet), w follows the smoothed gait speed (walk <-> stand),
        // idle/sit poses cross-fade over IdleFade s. Previous-frame values feed the previous-frame WPO (per-vertex motion vectors).
        const double Alpha=Sim.Alpha(FMath::Max(0.,TimeS));const FTransform Hidden(FQuat::Identity,FVector(0,0,-1e7),FVector(1e-3));
        TArray<FTransform> Cur,Prev;Cur.SetNum(1);Prev.SetNum(1);TSet<UInstancedStaticMeshComponent*> Dirty;
        const int32 Ph=C.WalkPhases,R=C.RowsPerFrame,IdleBase=2*Ph;
        float Data[NumV7Floats]={};
        for(int32 I=0;I<Sim.Agents.Num();++I) {
            const auto& A=Sim.Agents[I];UInstancedStaticMeshComponent* Ism=C.Components[A.Outfit];if(!Ism)continue;
            const bool Visible=A.Mode!=truthcrowd::EMode::Inside&&A.PrevMode!=truthcrowd::EMode::Inside;
            FTransform Xf=Hidden;float Vat[5]={0,0,0,0,0};int32 FA=0,FB=0,FC=0;double T=0,W=0,CT=0;TArray<FTransform> BikeXf;
            const FBodyInfo& B=C.Bodies[C.AppBody[A.Outfit]];
            if(Visible) {
                // v5: rendered root = simulated position + the foot-lock offset (planted feet do not slide; crowd_tracks.csv render_dx/dy).
                const FVector2D P=FMath::Lerp(A.PrevPos+A.PrevRootOff,A.Pos+A.RootOff,Alpha);const double Yaw=A.PrevHeading+FMath::FindDeltaAngleRadians(A.PrevHeading,A.Heading)*Alpha;
                const double Gait=FMath::Lerp(A.PrevGaitDist,A.GaitDist,Alpha);const double Gs=FMath::Lerp(double(A.PrevGaitSpeed),double(A.GaitSpeed),Alpha);
                if(C.bV5) {
                    // v5: the simulation's pose blend (shared with the offline harness and the foot-slide audit; crowd_tracks.csv pose_*).
                    const truthcrowd::FPoseBlend Pb=Sim.PoseBlend(A,Alpha,TimeS);FA=Pb.A;FB=Pb.B;T=Pb.T;FC=Pb.C;W=Pb.W;CT=Pb.CT;
                } else {
                const bool Walker=A.Mode==truthcrowd::EMode::Walk||A.Mode==truthcrowd::EMode::WaitCross||A.Mode==truthcrowd::EMode::Ride;
                const int32 IdleFrom=Walker?0:FMath::Clamp<int32>(A.FromIdlePose,0,C.IdleCount),IdleTo=Walker?0:FMath::Clamp<int32>(A.IdlePose,0,C.IdleCount);
                const double U=Smooth01((TimeS-A.IdleSwitchT)/FMath::Max(.05f,A.IdleFade));
                const double WIdle=A.Mode==truthcrowd::EMode::Sit?1.:1.-Smooth01((Gs-.10)/.45);
                const double PhaseF=FMath::Frac(Gait/FMath::Max(.2f,A.Stride))*Ph;const int32 P0=FMath::Clamp(int32(PhaseF),0,Ph-1);
                if(A.Mode==truthcrowd::EMode::Ride&&C.RideBase>=0) {
                    // v4 cyclist: two adjacent pedalling frames by crank phase, cross-faded to the stopped-astride frame at low speed.
                    const double Pp=FMath::Lerp(A.PrevPedalPhase,A.PedalPhase,Alpha);const double Rf=FMath::Frac(Pp)*C.RidePhases;const int32 R0=FMath::Clamp(int32(Rf),0,C.RidePhases-1);
                    FA=C.RideBase+R0;FB=C.RideBase+(R0+1)%C.RidePhases;T=Rf-R0;FC=C.RideStop;W=1.-Smooth01((Gs-.3)/.9);
                }
                else if(WIdle>.999){FA=FB=IdleBase+IdleFrom;T=0;FC=IdleBase+IdleTo;W=U;}
                else{FA=A.GaitSet*Ph+P0;FB=A.GaitSet*Ph+(P0+1)%Ph;T=PhaseF-P0;FC=IdleBase+(U<.5?IdleFrom:IdleTo);W=WIdle;}
                }
                double Z=Sim.Nav.HeightAt(P)+.012;
                if(A.Mode==truthcrowd::EMode::Sit&&Sim.Nav.Seats.IsValidIndex(A.Seat)) {
                    // Seated: the baked seat contact (scaled) lands on the 0.45 m seat top; blends with the sit-down progress.
                    const auto& St=Sim.Nav.Seats[A.Seat];double S=Smooth01((TimeS-A.SitT0)/1.2);if(A.SitDir<0)S=1.-S;
                    Z=FMath::Lerp(Z,double(St.Z)+.45-B.SeatContact*A.Scale+.005,S);
                }
                const double LeanDeg=A.bCyclist?FMath::RadiansToDegrees(FMath::Lerp(double(A.PrevLean),double(A.Lean),Alpha)):0.;
                Xf=FTransform(FRotator(0,-FMath::RadiansToDegrees(Yaw),-LeanDeg),FVector(P.X*100,-P.Y*100,Z*100),
                    // v5: the residual girth scales the width only (v4 also scaled the fore-aft axis, so stance feet slid by (girth - 1) x stride).
                    FVector(C.bV5?A.Scale:A.Scale*A.Girth,A.Scale*A.Girth,A.Scale));
                const int32 Ro=C.AppRows.IsValidIndex(A.Outfit)?C.AppRows[A.Outfit]:R;
                Vat[0]=float(C.AppRowBase[A.Outfit]+FA*Ro);Vat[1]=float(C.AppRowBase[A.Outfit]+FB*Ro);Vat[2]=float(T);Vat[3]=float(C.AppRowBase[A.Outfit]+FC*Ro+CT);Vat[4]=float(W);
                if(C.CycSlot.IsValidIndex(I)&&C.CycSlot[I]>=0&&C.Bike[0]) {
                    // Bike parts in the agent frame (uniform stature scale; the bake bike is scaled by the body leg scale).
                    const double Kb=C.Bodies[C.AppBody[A.Outfit]].LegScale;const FTransform Agent(Xf.GetRotation(),Xf.GetTranslation(),FVector(A.Scale));
                    // v5: wheel angle = the simulation's wheel rotation (travelled distance / wheel radius; recorded as wheel_rot_rad).
                    const double Spin=C.bV5?FMath::Lerp(A.PrevWheelRot,A.WheelRot,Alpha):FMath::Lerp(A.PrevGaitDist,A.GaitDist,Alpha)/(C.BikeWheelR*Kb*A.Scale);
                    double Pp=FMath::Lerp(A.PrevPedalPhase,A.PedalPhase,Alpha);Pp=FMath::Frac(Pp);double Dp=FMath::Frac(2./3.-Pp+1.5)-.5;const double Crank=2*PI*(Pp+Dp*W);
                    FTransform Parts[NumBikeParts];
                    Parts[BikeFrame]=FTransform(FQuat::Identity,FVector::ZeroVector,FVector(Kb))*Agent;
                    Parts[BikeWheelR]=FTransform(FQuat(FVector(0,1,0),Spin),C.BikeRear*Kb,FVector(Kb))*Agent;
                    Parts[BikeWheelF]=FTransform(FQuat(FVector(0,1,0),Spin),C.BikeFront*Kb,FVector(Kb))*Agent;
                    Parts[BikeCrank]=FTransform(FQuat(FVector(0,1,0),Crank),C.BikeBB*Kb,FVector(Kb))*Agent;
                    for(int32 Sd=0;Sd<2;++Sd){const double Th=Crank+(Sd?PI:0.);const FVector Lp=C.BikeBB+FVector(C.BikeCrank*FMath::Sin(Th),Sd?C.BikePedalY:-C.BikePedalY,C.BikeCrank*FMath::Cos(Th));
                        Parts[BikePedalL+Sd]=FTransform(FQuat::Identity,Lp*Kb,FVector(Kb))*Agent;}
                    BikeXf=TArray<FTransform>(Parts,NumBikeParts);
                }
            }
            // v7.1 faces (crowd_v7 assets: Rocketbox blink / talk blendshapes in the VAT): blinks every 2.5-6 s per person (0.25 s), talking
            // while standing in a group or in the talking idle. Render-only appearance (labels / tracks unchanged), deterministic in time.
            float Face[2]={0,0};
            if(C.AssetsPath.Contains(TEXT("crowd_v7"))&&Visible&&!A.bCyclist) {
                const double Per=2.5+3.5*FMath::Frac(A.Id*.6180339887),Tb=FMath::Fmod(TimeS+Per*FMath::Frac(A.Id*.7548776662),Per);
                Face[0]=float(FMath::Max(0.,1.-FMath::Abs(Tb-.12)/.12));
                const bool Talking=(A.Mode==truthcrowd::EMode::Idle&&Sim.Groups.IsValidIndex(A.Group)&&Sim.Groups[A.Group].Members.Num()>1)||(A.IdlePose==4&&A.Mode!=truthcrowd::EMode::Walk);
                if(Talking){const double TalkPh=FMath::Frac(A.Id*.5698402910);Face[1]=float(FMath::Clamp(.5+.5*FMath::Sin(2*PI*(3.1*TimeS+TalkPh))*FMath::Sin(2*PI*(.37*TimeS+TalkPh))+.1,0.,.9));}
            }
            const bool HadPrev=C.LastVisible[I]&&Visible&&C.LastVat[I].Num()==19;
            // v7.4 per-foot lock: world correction (m) of each foot -> instance-local cm for the leg-weighted WPO
            float Foot[12]={0,0,0,0,0,0,0,0,0,0,0,0};
            if(Sim.Config.bFootIK&&Visible&&!A.bCyclist)for(int32 Ft=0;Ft<2;++Ft){const truthcrowd::FSim::FFootFix Fx=Sim.FootCorr(A,Ft,Alpha,TimeS);
                const FVector Lc=Xf.InverseTransformVector(FVector(Fx.T.X*100.,-Fx.T.Y*100.,Fx.T.Z*100.));const FVector Lp=Xf.InverseTransformPosition(FVector(Fx.Pv.X*100.,-Fx.Pv.Y*100.,Xf.GetLocation().Z));
                float* Fo=Foot+Ft*6;Fo[0]=float(Lc.X);Fo[1]=float(Lc.Y);Fo[2]=float(Lc.Z);Fo[3]=float(-Fx.Rot);Fo[4]=float(Lp.X);Fo[5]=float(Lp.Y);} // ENU yaw -> UE local (y flipped)
            const FTransform PrevXf=HadPrev?C.LastXf[I]:Xf;
            Cur[0]=Xf;Prev[0]=PrevXf;Ism->BatchUpdateInstancesTransforms(C.Slot[I],Cur,Prev,false,false,false);
            FMemory::Memcpy(Data,A.Color,sizeof(float)*truthcrowd::NumColorFloats);
            const bool UsePrev=HadPrev&&CVarTTCrowdPrevPose.GetValueOnGameThread()!=0;
            for(int32 K=0;K<5;++K){Data[21+K]=Vat[K];Data[26+K]=UsePrev?C.LastVat[I][K]:Vat[K];}
            Data[31]=A.MorphW;
            if(C.AssetsPath.Contains(TEXT("crowd_v7"))){Data[18]=Face[0];Data[19]=Face[1];Data[15]=UsePrev?C.LastVat[I][5]:Face[0];Data[16]=UsePrev?C.LastVat[I][6]:Face[1];} // v7.1 face weights
            if(C.NumColor>=NumV7Floats)for(int32 Kf=0;Kf<12;++Kf){Data[32+Kf]=Foot[Kf];Data[44+Kf]=UsePrev?C.LastVat[I][7+Kf]:Foot[Kf];}
            Ism->SetCustomData(C.Slot[I],TArrayView<const float>(Data,C.NumColor),false);Dirty.Add(Ism);
            if(C.CycSlot.IsValidIndex(I)&&C.CycSlot[I]>=0&&C.Bike[0]) {
                static const int32 PartIsm[NumBikeParts]={0,1,1,2,3,3},PartSub[NumBikeParts]={0,0,1,0,0,1},PartPer[4]={1,2,1,2};
                const int32 Cs=C.CycSlot[I];
                for(int32 Pp=0;Pp<NumBikeParts;++Pp){const FTransform X=BikeXf.Num()?BikeXf[Pp]:Hidden;const FTransform Pv=HadPrev&&BikeXf.Num()?C.LastBikeXf[Cs*NumBikeParts+Pp]:X;
                    Cur[0]=X;Prev[0]=Pv;UInstancedStaticMeshComponent* Bi=C.Bike[PartIsm[Pp]];Bi->BatchUpdateInstancesTransforms(Cs*PartPer[PartIsm[Pp]]+PartSub[Pp],Cur,Prev,false,false,false);Dirty.Add(Bi);
                    C.LastBikeXf[Cs*NumBikeParts+Pp]=X;}
            }
            // Accessories on blended attachment frames.
            const bool Hold=C.AppHold[A.Outfit]!=0;const auto& Frames=(Hold&&B.FramesHold.Num())?B.FramesHold:B.Frames;
            FPoseFrames Fr;const bool HasFr=Visible&&Frames.IsValidIndex(FMath::Max(FA,FMath::Max(FB,FC)));
            if(HasFr)Fr=LerpFrames(LerpFrames(Frames[FA],Frames[FB],T),Frames[FC],W);
            const FTransform AgentNoGirth(Xf.GetRotation(),Xf.GetTranslation(),FVector(A.Scale));const double K=A.Scale;
            for(int32 Kind=0;Kind<3;++Kind) {
                const int32 S=C.AccSlot[Kind].IsValidIndex(I)?C.AccSlot[Kind][I]:-1;if(S<0)continue;
                UInstancedStaticMeshComponent* AIsm=C.Acc[Kind==0?HatAcc(A.Hat):Kind==1?3+A.Bag:5];if(!AIsm)continue;FTransform AX=Hidden;
                if(HasFr) {
                    if(Kind==0){const double Rr=B.HeadRadius*1.06;const FVector Lp=Fr.Head.P+Fr.Head.U*100.*(B.ScalpTop-B.HeadZ-HatCrown[A.Hat]*Rr)+Fr.Head.F*100.*.008*B.LegScale;AX=FrameXf(AgentNoGirth,Lp,Fr.Head.F,Fr.Head.U,Rr*K);}
                    else if(Kind==1&&A.Bag==0){const FVector Lp=Fr.Chest.P-Fr.Chest.F*100.*(B.BackDepth*A.Girth+.07*B.LegScale);AX=FrameXf(AgentNoGirth,Lp,Fr.Chest.F,Fr.Chest.U,K*FMath::Max(.75,B.LegScale));}
                    else if(Kind==1){const FVector Left=FVector::CrossProduct(Fr.Pelvis.U,Fr.Pelvis.F).GetSafeNormal();const FVector Lp=Fr.Pelvis.P-Left*100.*(B.HipHalf*A.Girth+.05)-Fr.Pelvis.U*100.*.03;
                        const FVector Fh=FVector(Fr.Pelvis.F.X,Fr.Pelvis.F.Y,0).GetSafeNormal();AX=FrameXf(AgentNoGirth,Lp,Fh,FVector::UpVector,K);}
                    else{const FVector Fh=FVector(Fr.Chest.F.X,Fr.Chest.F.Y,0).GetSafeNormal();AX=FrameXf(AgentNoGirth,Fr.Hand,Fh,FVector::UpVector,FMath::Max(.85,K));}
                }
                const FTransform AP=HadPrev?C.LastAccXf[Kind][I]:AX;
                Cur[0]=AX;Prev[0]=AP;AIsm->BatchUpdateInstancesTransforms(S,Cur,Prev,false,false,false);Dirty.Add(AIsm);C.LastAccXf[Kind][I]=AX;
            }
            C.LastXf[I]=Xf;C.LastVisible[I]=Visible;{float V7[19]={Vat[0],Vat[1],Vat[2],Vat[3],Vat[4],Face[0],Face[1]};for(int32 Kf=0;Kf<12;++Kf)V7[7+Kf]=Foot[Kf];C.LastVat[I]=TArray<float>(V7,19);}
        }
        for(auto* Ism:Dirty)Ism->MarkRenderStateDirty();
        return;
    }
    const double Alpha=Sim.Alpha(FMath::Max(0.,TimeS));const FTransform Hidden(FQuat::Identity,FVector(0,0,-1e7),FVector(1e-3));
    TSet<UInstancedStaticMeshComponent*> Dirty;
    TArray<FTransform> Cur,Prev;Cur.SetNum(1);Prev.SetNum(1);
    auto Write=[&](UInstancedStaticMeshComponent* Ism,int32 Index,const FTransform& X,const FTransform& P){Cur[0]=X;Prev[0]=P;Ism->BatchUpdateInstancesTransforms(Index,Cur,Prev,false,false,false);Dirty.Add(Ism);};
    for(int32 I=0;I<Sim.Agents.Num();++I) {
        const auto& A=Sim.Agents[I];int32 Pose=-1;FTransform Xf=Hidden;
        const bool Visible=A.Mode!=truthcrowd::EMode::Inside&&A.PrevMode!=truthcrowd::EMode::Inside;
        if(Visible) {
            const FVector2D P=FMath::Lerp(A.PrevPos,A.Pos,Alpha);const double Yaw=A.PrevHeading+FMath::FindDeltaAngleRadians(A.PrevHeading,A.Heading)*Alpha;
            const double Gait=FMath::Lerp(A.PrevGaitDist,A.GaitDist,Alpha);const double Speed=(A.Pos-A.PrevPos).Size()/Sim.Config.Dt;
            if(A.Mode==truthcrowd::EMode::Idle||Speed<.18)Pose=2*C.WalkPhases+(A.Mode==truthcrowd::EMode::Idle?FMath::Clamp<int32>(A.IdlePose,0,C.IdleCount-1):(A.Id%3==0?1:0));
            else {const double Phase=FMath::Frac(Gait/FMath::Max(.2f,A.Stride));
                Pose=A.GaitSet*C.WalkPhases+FMath::Clamp(int32(Phase*C.WalkPhases),0,C.WalkPhases-1);}
            const double Z=Sim.Nav.HeightAt(P)+.012;
            Xf=FTransform(FRotator(0,-FMath::RadiansToDegrees(Yaw),0),FVector(P.X*100,-P.Y*100,Z*100),FVector(A.Scale*A.Girth,A.Scale*A.Girth,A.Scale));
        }
        // Previous transform for motion vectors: last update's transform (or the current one when the agent just appeared).
        const FTransform PrevXf=C.LastVisible[I]&&Visible?C.LastXf[I]:Xf;
        const int32 Base=A.Outfit*C.PosesPerApp;
        if(C.Shown[I]!=Pose&&C.Shown[I]>=0)Write(C.Components[Base+C.Shown[I]],C.Slot[I],Hidden,Hidden);
        if(Pose>=0)Write(C.Components[Base+Pose],C.Slot[I],Xf,PrevXf);
        C.Shown[I]=Pose;
        if(C.bV2) {
            const FBodyInfo& B=C.Bodies[C.AppBody[A.Outfit]];const bool Hold=C.AppHold[A.Outfit]!=0;
            const FPoseFrames* Fr=Pose>=0?&((Hold&&B.FramesHold.IsValidIndex(Pose))?B.FramesHold[Pose]:B.Frames[Pose]):nullptr;
            const FTransform AgentNoGirth(Xf.GetRotation(),Xf.GetTranslation(),FVector(A.Scale));
            const double K=A.Scale;
            for(int32 Kind=0;Kind<3;++Kind) {
                const int32 S=C.AccSlot[Kind][I];if(S<0)continue;
                UInstancedStaticMeshComponent* Ism=C.Acc[Kind==0?A.Hat:Kind==1?3+A.Bag:5];FTransform AX=Hidden;
                if(Fr) {
                    if(Kind==0){const double R=B.HeadRadius*1.06;const FVector Lp=Fr->Head.P+Fr->Head.U*100.*(B.ScalpTop-B.HeadZ-HatCrown[A.Hat]*R)+Fr->Head.F*100.*.008*B.LegScale;
                        AX=FrameXf(AgentNoGirth,Lp,Fr->Head.F,Fr->Head.U,R*K);}
                    else if(Kind==1&&A.Bag==0){const FVector Lp=Fr->Chest.P-Fr->Chest.F*100.*(B.BackDepth*A.Girth+.07*B.LegScale);AX=FrameXf(AgentNoGirth,Lp,Fr->Chest.F,Fr->Chest.U,K*FMath::Max(.75,B.LegScale));}
                    else if(Kind==1){const FVector Left=FVector::CrossProduct(Fr->Pelvis.U,Fr->Pelvis.F).GetSafeNormal();const FVector Lp=Fr->Pelvis.P-Left*100.*(B.HipHalf*A.Girth+.05)-Fr->Pelvis.U*100.*.03;
                        const FVector Fh=FVector(Fr->Pelvis.F.X,Fr->Pelvis.F.Y,0).GetSafeNormal();AX=FrameXf(AgentNoGirth,Lp,Fh,FVector::UpVector,K);}
                    else {const FVector Fh=FVector(Fr->Chest.F.X,Fr->Chest.F.Y,0).GetSafeNormal();AX=FrameXf(AgentNoGirth,Fr->Hand,Fh,FVector::UpVector,FMath::Max(.85,K));}
                }
                const FTransform AP=C.LastVisible[I]&&Visible?C.LastAccXf[Kind][I]:AX;
                Write(Ism,S,AX,AP);C.LastAccXf[Kind][I]=AX;
            }
        }
        C.LastXf[I]=Xf;C.LastVisible[I]=Visible;
    }
    for(auto* Ism:Dirty)Ism->MarkRenderStateDirty();
}

void ATruthSimulation::SampleCrowd(double TimeS) {
    if(!Crowd||!Crowd->Tracks||Crowd->Sim.Agents.IsEmpty())return;
    auto& Sim=Crowd->Sim;Sim.EvaluateTo(TimeS);const double Alpha=Sim.Alpha(TimeS);FString Lines;
    static const TCHAR* Modes[]={TEXT("walk"),TEXT("wait_crossing"),TEXT("idle"),TEXT("inside"),TEXT("sit"),TEXT("ride")};
    for(const auto& A:Sim.Agents) {
        if(A.Mode==truthcrowd::EMode::Inside)continue;
        const FVector2D P=FMath::Lerp(A.PrevPos,A.Pos,Alpha);const FVector2D V=(A.Pos-A.PrevPos)/Sim.Config.Dt;
        const double Yaw=A.PrevHeading+FMath::FindDeltaAngleRadians(A.PrevHeading,A.Heading)*Alpha;
        const truthcrowd::FPoseBlend Pb=Sim.Config.Layout.bValid?Sim.PoseBlend(A,Alpha,TimeS):truthcrowd::FPoseBlend{-1,-1,-1,0.f,0.f};
        const truthcrowd::FSim::FFootFix FlC=Sim.FootCorr(A,0,Alpha,TimeS),FrC=Sim.FootCorr(A,1,Alpha,TimeS); // v7.4 per-foot lock (world m)
        const bool HasBody=Sim.Config.Bodies.IsValidIndex(A.Body);const bool Fem=HasBody&&Sim.Config.Bodies[A.Body].Female;const int32 Age=HasBody?Sim.Config.Bodies[A.Body].AgeClass:(A.bChild?0:1);
        Lines+=FString::Printf(TEXT("%d,%.6f,crowd_%05d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.3f,%d,%d,%d,%d,%d,%d,%s,%d,%.3f,%d,%.3f,%.1f,%d,%d,%.1f,%.3f,%d,%.4f,%.4f,%s,%.4f,%.4f,%d,%d,%.4f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n"),Frame,TimeS,A.Id,A.Group,Modes[uint8(A.Mode)],P.X,P.Y,Sim.Nav.HeightAt(P),V.X,V.Y,Yaw,A.StatureM,A.Outfit,A.bChild?1:0,
            int32(A.Body),int32(A.Hat),int32(A.Bag),A.bUmbrella?1:0,Fem?TEXT("female"):TEXT("male"),Age,A.SkinIndex,int32(A.HairClass),A.Girth,A.Bmi,A.Seat,A.QueueDest,A.YieldWaitS,
            A.MorphW,A.bCyclist?1:0,FMath::Lerp(double(A.PrevLean),double(A.Lean),Alpha),FMath::Lerp(A.PrevPedalPhase,A.PedalPhase,Alpha),
            ANSI_TO_TCHAR(truthcrowd::LocomotionLabel(A,Sim.Config.Layout.StandV,Sim.Config.Layout.TurnBase[1]>=0)),FMath::Lerp(A.PrevGaitPhase,A.GaitPhase,Alpha),FMath::Lerp(A.PrevWheelRot,A.WheelRot,Alpha),Pb.A,Pb.B,double(Pb.T),Pb.C,double(Pb.W),FMath::Lerp(A.PrevRootOff.X,A.RootOff.X,Alpha),FMath::Lerp(A.PrevRootOff.Y,A.RootOff.Y,Alpha),double(Pb.CT),
            FlC.T.X,FlC.T.Y,FlC.T.Z,FlC.Rot,FlC.Pv.X,FlC.Pv.Y,FrC.T.X,FrC.T.Y,FrC.T.Z,FrC.Rot,FrC.Pv.X,FrC.Pv.Y);
    }
    FTCHARToUTF8 B(*Lines);Crowd->Tracks->Serialize((void*)B.Get(),B.Length());Crowd->Tracks->Flush();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROWD_TRACK frame=%d time=%.9f step=%lld checksum=%lld"),Frame,TimeS,Sim.StepIndex,Sim.Checksum());
}

bool ATruthSimulation::SaveCrowdProvenance() {
    if(!Crowd)return true;auto& C=*Crowd;
    auto Proof=MakeShared<FJsonObject>();
    Proof->SetStringField(TEXT("model"),TEXT("crowd_navigation_v1 deterministic 20 Hz social-force crowd on prepared footway graph"));
    Proof->SetStringField(TEXT("navigation_file"),TEXT("crowd_navigation.json"));Proof->SetStringField(TEXT("navigation_sha256"),C.FileHash);Proof->SetStringField(TEXT("source_path"),C.File);
    Proof->SetStringField(TEXT("height_raster_sha256"),C.HeightHash);Proof->SetStringField(TEXT("assets_manifest"),C.AssetsPath);Proof->SetStringField(TEXT("assets_manifest_sha256"),C.AssetsHash);
    Proof->SetStringField(TEXT("assets"),C.bV3?TEXT("crowd_vat_v3 (CC0 MakeHuman bodies with MakeHuman UVs, procedural CC0 garments, CC0 procedural skin/face/hand/eye/hair detail atlas; one Nanite mesh per outfit animated by a vertex-animation texture; CC0 benches/cafe sets)"):C.bV2?TEXT("crowd_pose_meshes_v2 (CC0 MakeHuman bodies: adult/elderly women and men, girls, boys; procedural CC0 garments and accessories)"):TEXT("crowd_pose_meshes_v1 (one CC0 body)"));
    Proof->SetNumberField(TEXT("seed"),C.Sim.Config.Seed);Proof->SetNumberField(TEXT("requested_count"),C.Requested);Proof->SetNumberField(TEXT("agents"),C.Sim.Agents.Num());
    Proof->SetNumberField(TEXT("time_of_day_factor"),C.TimeOfDayFactor);Proof->SetNumberField(TEXT("local_solar_hour"),C.LocalSolarHour);
    Proof->SetNumberField(TEXT("clothing_air_temperature_c"),C.AirTempProxyC);Proof->SetStringField(TEXT("clothing_climate_source"),C.ClimateSource);Proof->SetNumberField(TEXT("clothing_warmth"),C.Sim.Config.Warmth);
    Proof->SetNumberField(TEXT("rain_amount"),C.Sim.Config.RainAmount);Proof->SetNumberField(TEXT("sun_elevation_deg"),C.Sim.Config.SunElevationDeg);
    FString SignalSource;C.Doc->TryGetStringField(TEXT("signal_source"),SignalSource);Proof->SetStringField(TEXT("signal_source"),SignalSource);
    Proof->SetNumberField(TEXT("dt_s"),C.Sim.Config.Dt);Proof->SetNumberField(TEXT("preroll_s"),C.Sim.Config.PrerollS);Proof->SetStringField(TEXT("initial_checksum"),FString::Printf(TEXT("%lld"),C.InitialChecksum));
    Proof->SetStringField(TEXT("tracks_file"),TEXT("crowd_tracks.csv"));if(C.bV4)Proof->SetStringField(TEXT("assets"),C.bV5?TEXT("crowd_vat_v5 (v4 + v5 gait, locomotion-mode frames: jog, run, sprint, sneak, crawl, limp)"):TEXT("crowd_vat_v4 (v3 + garment-consistent under-layers, decimation-protected face/hands, heavy-body VAT pair, cycling frames, CC0 procedural city bike and bike helmet)"));
    Proof->SetStringField(TEXT("replay_contract"),TEXT("State is a pure function of (navigation file, asset manifest, seed, count, UTC, coordinates, rain amount, time): fixed-step simulation from pre-roll with deterministic snapshots; tracks and every render shutter evaluate the same states (positions linearly interpolated between 20 Hz steps)."));
    if(C.bV3)Proof->SetStringField(TEXT("animation"),FString::Printf(TEXT("GPU vertex animation (M_CrowdV3): every vertex blends two adjacent baked gait phases (2 strides x %d phases) and a cross-faded idle/sit pose (%d idles + sit) read from a half-float VAT; gait phase = travelled distance / (body stride x stature scale) so stance feet stay planted; walk/stand weight follows the smoothed gait speed; previous-frame pose values drive the previous-frame WPO, so motion vectors are per vertex; one Nanite instanced component per outfit (%d)."),C.WalkPhases,C.IdleCount,C.NumApps));
    else Proof->SetStringField(TEXT("animation"),FString::Printf(TEXT("Shared baked Nanite pose meshes (2 strides x %d phases + %d idles per appearance, %d appearances); pose phase = travelled distance / (body stride x stature scale), so stance feet do not slide; explicit per-instance previous transforms keep motion vectors across pose switches; per-instance clothing/skin/hair/eye colours; rigid accessories on baked attachment frames."),C.WalkPhases,C.IdleCount,C.NumApps));
    if(C.V3Block.IsValid()) {
        auto V3=MakeShared<FJsonObject>();
        const TSharedPtr<FJsonObject>* Ap=nullptr;if(C.V3Block->TryGetObjectField(TEXT("appearance"),Ap))V3->SetObjectField(TEXT("appearance"),*Ap);
        V3->SetBoolField(TEXT("regional_appearance_used"),C.Sim.Config.bRegional);V3->SetNumberField(TEXT("props"),C.NumProps);V3->SetNumberField(TEXT("seats"),C.NumSeats);
        {int32 Q=0;for(const auto& S:C.Sim.Nav.QueueSlots)Q+=S.Num()>0;V3->SetNumberField(TEXT("queue_stops"),Q);}V3->SetBoolField(TEXT("vehicle_gap_acceptance"),C.Sim.Nav.bVehicles);
        const TSharedPtr<FJsonObject>* Veh=nullptr;if(C.V3Block->TryGetObjectField(TEXT("vehicles"),Veh)&&Veh->IsValid())V3->SetObjectField(TEXT("vehicle_source"),(*Veh)->GetObjectField(TEXT("source")));
        V3->SetStringField(TEXT("per_agent_metadata"),TEXT("crowd_tracks.csv columns sex, age_class, skin_index (0 very light..1 very dark), hair_class (0 black,1 dark brown,2 brown,3 blond,4 red), girth, bmi, seat, queue_stop, yield_wait_s"));
        Proof->SetObjectField(TEXT("crowd_v3"),V3);
    }
    if(C.bV4) {
        auto V4=MakeShared<FJsonObject>();V4->SetNumberField(TEXT("cyclists"),C.NumCyclists);V4->SetStringField(TEXT("cycling"),C.CyclingSummary);
        V4->SetNumberField(TEXT("yield_crossing_edges"),C.YieldEdges);V4->SetNumberField(TEXT("yield_windows"),C.YieldWindows);
        const TSharedPtr<FJsonObject>* V4B=nullptr;if(C.Doc->TryGetObjectField(TEXT("crowd_v4"),V4B)&&V4B->IsValid()){const TSharedPtr<FJsonObject>* Cy=nullptr;if((*V4B)->TryGetObjectField(TEXT("cycling"),Cy))V4->SetObjectField(TEXT("cycling_priors"),(*Cy)->GetObjectField(TEXT("priors")));}
        V4->SetStringField(TEXT("body_shape"),TEXT("per-agent morph weight (crowd_tracks.csv morph_weight) on the MakeHuman CC0 maxweight target baked as a second VAT pair; BMI-calibrated by body volume; residual width scale only beyond 3x"));
        V4->SetStringField(TEXT("bicycle"),TEXT("original CC0 procedural city bike (tools/bake_crowd_v4_blender.py): frame, wheels spinning by travelled distance, crank by pedal phase, level pedals; bike + rider lean into turns (v^2 curvature)"));
        Proof->SetObjectField(TEXT("crowd_v4"),V4);
        if(C.bV5) {
            auto V5=MakeShared<FJsonObject>();
            V5->SetStringField(TEXT("gait"),TEXT("v5 gait (tools/crowd_gait.py, mesh-checked by tools/crowd_gait_check_blender.py): step width 0.13-0.18 m, feet never cross the midline, knees near straight at heel strike, arm swing in the sagittal plane (shoulder ~+10/-20 deg, elbow 16-40 deg), pelvis sway +-2.2 cm; heavy-body VAT posed with a wider stance"));
            V5->SetStringField(TEXT("locomotion"),TEXT("per agent per frame in crowd_tracks.csv 'locomotion' (stand/sit/cycle/walk/jog/run/sprint/sneak/crawl/limp) and 'gait_phase' (cycles of the mode stride); modes chosen from context (joggers on paths at commute/leisure hours, runners catching a WALK phase or a bus dwell, children catching up / short bursts, persistent limp prior, rare sneak/crawl episodes); each mode has its own baked cycle and stride so stance feet stay planted"));
            auto Rates=MakeShared<FJsonObject>();for(int32 G=0;G<truthcrowd::NumGaits;++G)Rates->SetNumberField(FString(truthcrowd::GaitNames[G]),C.Sim.Config.LocoRate[G]);
            V5->SetObjectField(TEXT("locomotion_rate_multipliers"),Rates);V5->SetNumberField(TEXT("jaywalk_rate"),C.Sim.Config.JaywalkRate);
            V5->SetStringField(TEXT("waiting"),TEXT("pedestrians waiting at crossings take personal spots spread along the kerb and back onto the footway (radii + 0.18-0.48 m), face the crossing with small offsets and glances toward traffic, and react to WALK after a per-agent delay (~0.5-2.5 s, some distracted up to ~4.5 s)"));
            Proof->SetObjectField(TEXT("crowd_v5"),V5);
        }
        Proof->SetStringField(TEXT("limitations"),TEXT("Replayed vehicles yield only inside scheduled windows at unsignalised marked crossings (pedestrian_crossings_v1); elsewhere pedestrians gap-accept. Vehicles do not react to cyclists (cyclists wait for gaps and obey the approach signal). Garments are body-offset shells; fingers rigid; faces/hands use a procedural CC0 atlas; skin/hair mixtures are coarse subregion priors; cycling share and helmet use are national/subregion priors; cyclists only use mapped cycling infrastructure; no steering articulation."));
    }
    else if(C.bV3)Proof->SetStringField(TEXT("limitations"),TEXT("Pedestrians gap-accept against the replayed vehicles, but replayed vehicles do not yield to pedestrians; outside the traffic replay window nothing is known about vehicles. Garments are body-offset shells (no cloth simulation); fingers are rigid; faces/hands/hair are textured with a procedural CC0 atlas (no photographic skin); skin-tone and hair-colour mixtures are coarse subregion priors (stature and BMI are national NCD-RisC statistics); no cyclists; girth scales the whole body width (single average-weight body per sex/age)."));
    else Proof->SetStringField(TEXT("limitations"),TEXT("Agents do not yield to vehicles at unsignalised crossings; pose quantised to baked phases (no inter-pose blending); limb motion between pose meshes has no per-vertex motion vectors; garments are body-offset shells (no cloth simulation); stature/age/sex priors are global, not regional; no sitting (benches are not rendered)."));
    RunManifest->SetObjectField(TEXT("crowd"),Proof);
    if(!FFileHelper::SaveStringToFile(C.FileText,*(RunDirectory/TEXT("crowd_navigation.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
    C.Tracks.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("crowd_tracks.csv"))));if(!C.Tracks)return false;
    const FString Header=TEXT("frame,time_s,target_id,group,state,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,heading_rad,stature_m,outfit,child,body,hat,bag,umbrella,sex,age_class,skin_index,hair_class,girth,bmi,seat,queue_stop,yield_wait_s,morph_weight,cyclist,lean_rad,pedal_phase,locomotion,gait_phase,wheel_rot_rad,pose_a,pose_b,pose_t,pose_c,pose_w,render_dx,render_dy,pose_ct,foot_l_dx,foot_l_dy,foot_l_dz,foot_l_rot,foot_l_px,foot_l_py,foot_r_dx,foot_r_dy,foot_r_dz,foot_r_rot,foot_r_px,foot_r_py\n");
    FTCHARToUTF8 B(*Header);C.Tracks->Serialize((void*)B.Get(),B.Length());return true;
}

void ATruthSimulation::RecordCrowdRenderSample(int32 OutputFrame,int32 TemporalSample,double TimeS) {
    if(!Crowd||Crowd->Sim.Agents.IsEmpty())return;
    const bool Passed=FMath::Abs(Crowd->LastTime-TimeS)<1e-8;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROWD_SAMPLE frame=%d sample=%d time=%.9f actual=%.9f visible=%d step=%lld checksum=%lld passed=%d"),OutputFrame,TemporalSample,TimeS,Crowd->LastTime,Crowd->Sim.VisibleCount(),Crowd->Sim.StepIndex,Crowd->Sim.Checksum(),Passed?1:0);
    bDatasetWriteError|=!Passed;
}

// wildlife v1 (TruthWildlife.cpp): read access to the crowd simulation (leashed-dog owners, people threats). FTruthCrowd stays private here.
truthcrowd::FSim* TruthCrowdSimOf(FTruthCrowd* Crowd){return Crowd?&Crowd->Sim:nullptr;}
