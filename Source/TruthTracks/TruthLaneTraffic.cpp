// MIT. Prepared lane-level traffic (scene key lane_traffic_v1, tools/prepare_lanes_v1.py).
// Each prepared trip is one target with its own exact path and a 10 Hz (distance, speed) schedule produced
// by the deterministic IDM/MOBIL/signal simulation; negative distance = not in the scene. The native
// fixed-step kernel replays the schedule (TrafficCore.h), so tracks, poses and motion_replay.bin keep their
// existing formats and hash-checked provenance.
#include "TruthSimulation.h"
#include "TruthInfrastructure.h"
#include "Components/StaticMeshComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString LaneHash(const TArray<uint8>& Bytes) {
    uint8 Digest[SHA256_DIGEST_LENGTH];
    if(!SHA256(Bytes.GetData(),Bytes.Num(),Digest))return FString();
    return BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower();
}
struct FReader {
    const TArray<uint8>& Bytes;int64 Offset=0;bool Ok=true;
    template<typename T> T Get(){T Value{};if(Offset+int64(sizeof(T))>Bytes.Num()){Ok=false;return Value;}FMemory::Memcpy(&Value,Bytes.GetData()+Offset,sizeof(T));Offset+=sizeof(T);return Value;}
};
}

// traffic v2 per-vehicle appearance (tools/vehicle_appearance_v2.py rows), keyed by owner + target index
static TMap<const AActor*,TArray<TSharedPtr<FJsonObject>>>& LaneAppearanceRegistry() {static TMap<const AActor*,TArray<TSharedPtr<FJsonObject>>> R;return R;}
TSharedPtr<FJsonObject> TruthLaneAppearance(const AActor* Owner,int32 Index) {
    const auto* List=LaneAppearanceRegistry().Find(Owner);
    return List&&List->IsValidIndex(Index)?(*List)[Index]:nullptr;
}
// traffic v3: full prepared vehicle rows (lamps, steering_mirror, rider), keyed by owner + target index
static TMap<const AActor*,TArray<TSharedPtr<FJsonObject>>>& LaneRowRegistry() {static TMap<const AActor*,TArray<TSharedPtr<FJsonObject>>> R;return R;}
TSharedPtr<FJsonObject> TruthLaneRow(const AActor* Owner,int32 Index) {
    const auto* List=LaneRowRegistry().Find(Owner);
    return List&&List->IsValidIndex(Index)?(*List)[Index]:nullptr;
}

bool ATruthSimulation::LoadLaneTraffic(const TSharedPtr<FJsonObject>& Json) {
    LaneAppearanceRegistry().Remove(this);LaneRowRegistry().Remove(this);
    bLaneTraffic=false;LaneTrafficModels.Empty();LaneTrafficKey.Reset();LaneTrafficDurationS=0;
    const TSharedPtr<FJsonObject>* Key=nullptr;
    if(!Json->TryGetObjectField(TEXT("lane_traffic_v1"),Key)||FParse::Param(FCommandLine::Get(),TEXT("TTLegacyTraffic")))return true;
    FString Relative,Hash;
    const TArray<TSharedPtr<FJsonValue>>* Vehicles=nullptr;
    if(!(*Key)->TryGetStringField(TEXT("file"),Relative)||!(*Key)->TryGetStringField(TEXT("sha256"),Hash)||Hash.Len()!=64||
       !(*Key)->TryGetArrayField(TEXT("vehicles"),Vehicles)||Vehicles->IsEmpty()||Vehicles->Num()>2000) {SetStatus(TEXT("Invalid lane_traffic_v1 scene key."));return false;}
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    FString Path=FPaths::ConvertRelativePathToFull(Root/Relative);FPaths::NormalizeFilename(Path);
    TArray<uint8> Bytes;
    if(!FPaths::IsUnderDirectory(Path,Root)||IFileManager::Get().FileSize(*Path)>512ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||LaneHash(Bytes)!=Hash) {
        SetStatus(TEXT("Lane traffic binary missing, too large or checksum mismatch. Re-run tools/prepare_lanes_v1.py."));return false;
    }
    FReader R{Bytes};
    const uint32 Magic=R.Get<uint32>(),Version=R.Get<uint32>(),Count=R.Get<uint32>(),Ticks=R.Get<uint32>();const double Dt=R.Get<double>();
    if(!R.Ok||Magic!=0x314C5454||Version!=1||Count!=uint32(Vehicles->Num())||Ticks<2||Ticks>360001||!(Dt>0&&Dt<=1)) {SetStatus(TEXT("Lane traffic binary header rejected."));return false;}
    std::vector<truthtraffic::Path> Paths;Paths.reserve(Count);
    for(uint32 I=0;I<Count;++I) {
        const uint32 N=R.Get<uint32>();
        if(!R.Ok||N<2||N>2000000){SetStatus(TEXT("Lane traffic path rejected."));return false;}
        std::vector<truthtraffic::Vec> Points;Points.reserve(N);
        for(uint32 J=0;J<N;++J) {
            const double X=R.Get<double>(),Y=R.Get<double>(),Z=R.Get<double>();
            if(!FMath::IsFinite(X)||!FMath::IsFinite(Y)||!FMath::IsFinite(Z)||FMath::Abs(X)>100000||FMath::Abs(Y)>100000||FMath::Abs(Z)>12000){SetStatus(TEXT("Lane traffic path outside supported bounds."));return false;}
            Points.push_back({X,Y,Z});
        }
        TruthInfraRemapPath(Json,Points);   // infrastructure v1: trips along elevated bridge decks ride on the deck
        auto Prepared=truthtraffic::makeExactPath(Points,30.);
        if(Prepared.points.size()<2){SetStatus(TEXT("Degenerate lane traffic path."));return false;}
        Prepared.scheduleDt=Dt;Prepared.scheduleS.resize(Ticks);Prepared.scheduleV.resize(Ticks);
        for(uint32 K=0;K<Ticks;++K) {
            const double S=R.Get<double>(),V=R.Get<double>();
            if(!FMath::IsFinite(S)||!FMath::IsFinite(V)||S>Prepared.length()+.5||V<-1e-6||V>80){SetStatus(TEXT("Lane traffic schedule rejected."));return false;}
            Prepared.scheduleS[K]=S<0?-1.:FMath::Min(S,Prepared.length());Prepared.scheduleV[K]=V;
        }
        Paths.push_back(MoveTemp(Prepared));
    }
    if(!R.Ok||R.Offset!=Bytes.Num()){SetStatus(TEXT("Lane traffic binary truncated or has trailing bytes."));return false;}
    for(const auto& Value:*Vehicles) {
        const auto Row=Value->AsObject();FString Model;
        if(!Row||!Row->TryGetStringField(TEXT("model_id"),Model)){SetStatus(TEXT("Lane traffic vehicle row rejected."));return false;}
        LaneTrafficModels.Add(Model);LaneRowRegistry().FindOrAdd(this).Add(Row);
        {const TSharedPtr<FJsonObject>* Look=nullptr;LaneAppearanceRegistry().FindOrAdd(this).Add(Row->TryGetObjectField(TEXT("appearance"),Look)?*Look:nullptr);}
        bool Parked=false;Row->TryGetBoolField(TEXT("parked"),Parked);
        if(Parked)Paths[LaneTrafficModels.Num()-1].speedLimit=0;   // traffic v2 parked vehicle: static trip, lamps off
        if(Parked&&FParse::Param(FCommandLine::Get(),TEXT("TTNoParkedCars")))   // demo default: the parked trip never enters the scene
            for(double& S:Paths[LaneTrafficModels.Num()-1].scheduleS)S=-1.;
    }
    TrafficPaths=MoveTemp(Paths);TrafficLaneWidths.assign(TrafficPaths.size(),4.);
    bLaneTraffic=true;LaneTrafficDurationS=(Ticks-1)*Dt;LaneTrafficKey=*Key;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LANE_TRAFFIC_LOADED vehicles=%d duration=%.2f sha256=%s"),int32(Count),LaneTrafficDurationS,*Hash);
    return true;
}

bool ATruthSimulation::PrepareLaneTrafficRun(bool bRecord) {
    if(!bLaneTraffic||TargetCount==0)return true;
    if(bConnectedTraffic){SetStatus(TEXT("Prepared lane traffic and connected SUMO clips are exclusive."));return false;}
    if(TargetCount!=LaneTrafficModels.Num())UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LANE_TRAFFIC_COUNT requested=%d prepared=%d (prepared population is used)"),TargetCount,LaneTrafficModels.Num());
    TargetCount=LaneTrafficModels.Num();
    if(bRecord&&DurationS+ExposureS>LaneTrafficDurationS+1e-6) {
        SetStatus(FString::Printf(TEXT("Prepared lane traffic covers %.1f s; shorten the recording or prepare a longer schedule."),LaneTrafficDurationS));return false;
    }
    return true;
}

bool ATruthSimulation::PlaceLaneTrafficVehicles() {
    if(!GroundVehicleCatalog||Targets.Num()!=int32(TrafficPaths.size())){SetStatus(TEXT("Prepared lane traffic needs the ground-vehicle catalog for its prepared models."));return false;}
    TrafficVehicles.clear();
    for(int32 I=0;I<Targets.Num();++I) {
        truthtraffic::Vehicle V;ConfigureGroundVehicleMotion(Targets[I],V);
        V.path=size_t(I);V.time=0;TrafficPaths[I].scheduleAt(0.,V.distance,V.speed);
        TrafficVehicles.push_back(V);
    }
    return true;
}

void ATruthSimulation::BuildLaneSignals() {
    LaneSignalGroups.Empty();LaneSignalMaterials.Empty();
    if(!bLaneTraffic||!LaneTrafficKey)return;
    const TArray<TSharedPtr<FJsonValue>>* Heads=nullptr;
    if(!LaneTrafficKey->TryGetArrayField(TEXT("signals"),Heads)||Heads->IsEmpty())return;
    auto* Cylinder=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
    auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
    auto* Sphere=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Sphere.Sphere"));
    auto* LensBase=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_StreetLampLens.M_StreetLampLens"));
    if(!Cylinder||!Cube||!Sphere||!LensBase||!BaseMaterial){UE_LOG(LogTemp,Error,TEXT("Traffic signal meshes/materials unavailable"));return;}
    // traffic v2 signal heads (tools/signal_heads_v2_blender.py, original meshes): housing + visors, backplate with
    // border, domed lenses; regional style per head (mount, orientation, colours). Missing assets -> lanes_v1 primitives.
    auto* HeadV2=LoadObject<UStaticMesh>(nullptr,TEXT("/Game/Traffic2/Signals/SM_SignalHeadV2.SM_SignalHeadV2"));
    auto* PlateV2=LoadObject<UStaticMesh>(nullptr,TEXT("/Game/Traffic2/Signals/SM_SignalBackplateV2.SM_SignalBackplateV2"));
    auto* LensV2=LoadObject<UStaticMesh>(nullptr,TEXT("/Game/Traffic2/Signals/SM_SignalLensV2.SM_SignalLensV2"));
    const bool bV2=HeadV2&&PlateV2&&LensV2;
    auto Tint=[this](const FLinearColor& C){auto* M=UMaterialInstanceDynamic::Create(BaseMaterial,this);M->SetVectorParameterValue(TEXT("BaseColor"),C);return M;};
    auto* Metal=Tint(FLinearColor(.05f,.055f,.06f));
    auto Group=[this](UStaticMesh* Mesh,UMaterialInterface* Material) {
        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);C->SetupAttachment(RootComponent);
        C->SetMobility(EComponentMobility::Static);C->SetStaticMesh(Mesh);C->SetMaterial(0,Material);
        C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->bAutoRebuildTreeOnInstanceChanges=false;C->RegisterComponent();SceneComponents.Add(C);return C;
    };
    auto* Poles=Group(Cylinder,Metal);auto* Arms=Group(Cylinder,Metal);auto* Housings=Group(Cube,Metal);
    Poles->ComponentTags.Add(TEXT("tt_label:signal_pole"));Arms->ComponentTags.Add(TEXT("tt_label:signal_pole"));Housings->ComponentTags.Add(TEXT("tt_label:traffic_light"));   // dataset labels v1
    TMap<FString,UHierarchicalInstancedStaticMeshComponent*> StyleHeads,StylePlates;
    const FVector CylinderSize=Cylinder->GetBounds().BoxExtent*2,CubeSize=Cube->GetBounds().BoxExtent*2,SphereSize=Sphere->GetBounds().BoxExtent*2;
    auto Rgb=[](const TSharedPtr<FJsonObject>& O,const TCHAR* F,FLinearColor& C)->bool{
        const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!O||!O->TryGetArrayField(F,A)||A->Num()!=3)return false;
        C=FLinearColor((*A)[0]->AsNumber(),(*A)[1]->AsNumber(),(*A)[2]->AsNumber());return true;};
    TMap<FString,int32> GroupIndex;
    for(const auto& Value:*Heads) {
        const auto H=Value->AsObject();if(!H)continue;
        const auto& P=H->GetArrayField(TEXT("position"));const auto& F=H->GetArrayField(TEXT("facing_enu"));
        const TArray<TSharedPtr<FJsonValue>>* ArmField=nullptr;
        if(P.Num()<2||F.Num()<2||!H->TryGetArrayField(TEXT("arm_enu"),ArmField)||ArmField->Num()<2)continue;
        const FString Key=H->GetStringField(TEXT("group"));
        int32* Found=GroupIndex.Find(Key);
        if(!Found) {
            FLaneSignalGroup G;
            for(const auto& S:H->GetArrayField(TEXT("states"))){const auto& Pair=S->AsArray();if(Pair.Num()==2){G.Times.Add(Pair[0]->AsNumber());G.Codes.Add(int32(Pair[1]->AsNumber()));}}
            for(int32 L=0;L<3;++L){auto* M=UMaterialInstanceDynamic::Create(LensBase,this);G.Lamps[L]=LaneSignalMaterials.Add(M);}
            Found=&GroupIndex.Add(Key,LaneSignalGroups.Add(MoveTemp(G)));
        }
        const int32 GroupId=*Found;
        const FVector Base(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,RenderedTerrainHeight(P[0]->AsNumber()*100,-P[1]->AsNumber()*100)); // rendered ground
        const FVector Facing=FVector(F[0]->AsNumber(),-F[1]->AsNumber(),0).GetSafeNormal();
        const FVector Arm=FVector((*ArmField)[0]->AsNumber(),-(*ArmField)[1]->AsNumber(),0).GetSafeNormal();
        const double SpanM=H->GetNumberField(TEXT("span_m"));
        auto AddLamp=[&](UStaticMesh* Mesh,const FTransform& Transform,int32 L) {
            auto* Lamp=NewObject<UStaticMeshComponent>(this);Lamp->SetupAttachment(RootComponent);Lamp->SetMobility(EComponentMobility::Static);
            Lamp->SetStaticMesh(Mesh);Lamp->SetCollisionEnabled(ECollisionEnabled::NoCollision);Lamp->SetCastShadow(false);
            Lamp->SetMaterial(0,LaneSignalMaterials[LaneSignalGroups[GroupId].Lamps[L]]);
            Lamp->SetWorldTransform(Transform);Lamp->RegisterComponent();SceneComponents.Add(Lamp);
        };
        if(!bV2) {   // lanes_v1 primitive heads
            const double Span=FMath::Clamp(SpanM*100*.55+150,250.,750.),Height=560;
            Poles->AddInstance(FTransform(FQuat::Identity,Base+FVector(0,0,Height*.5),FVector(18/CylinderSize.X,18/CylinderSize.Y,Height/CylinderSize.Z)),true);
            const FVector Top=Base+FVector(0,0,Height-25);
            Arms->AddInstance(FTransform(FQuat::FindBetweenNormals(FVector::UpVector,Arm),Top+Arm*Span*.5,FVector(11/CylinderSize.X,11/CylinderSize.Y,Span/CylinderSize.Z)),true);
            for(const FVector Mount0:{Top+Arm*Span*.92-FVector(0,0,55),Base+FVector(0,0,300)}) {
                const FQuat Rotation=Facing.Rotation().Quaternion();
                Housings->AddInstance(FTransform(Rotation,Mount0,FVector(26/CubeSize.X,34/CubeSize.Y,100/CubeSize.Z)),true);
                for(int32 L=0;L<3;++L)AddLamp(Sphere,FTransform(Rotation,Mount0+Facing*14+FVector(0,0,(1-L)*31),FVector(5/SphereSize.X,22/SphereSize.Y,22/SphereSize.Z)),L);
            }
            ++LaneSignalHeadCount;continue;
        }
        const TSharedPtr<FJsonObject>* StyleObj=nullptr;H->TryGetObjectField(TEXT("style"),StyleObj);
        const TSharedPtr<FJsonObject> Style=StyleObj?*StyleObj:nullptr;
        FString Mount=TEXT("post"),Orientation=TEXT("vertical"),StyleName=TEXT("post");
        if(Style){Style->TryGetStringField(TEXT("mount"),Mount);Style->TryGetStringField(TEXT("orientation"),Orientation);Style->TryGetStringField(TEXT("style"),StyleName);}
        if(!StyleHeads.Contains(StyleName)) {
            FLinearColor Housing(.018f,.019f,.02f),Plate(.012f,.012f,.013f),Border(.62f,.62f,.6f);
            Rgb(Style,TEXT("housing_rgb"),Housing);
            StyleHeads.Add(StyleName,Group(HeadV2,Tint(Housing)));
            if(!Style||(Rgb(Style,TEXT("backplate_rgb"),Plate)&&Rgb(Style,TEXT("border_rgb"),Border))) {
                auto* Plates=Group(PlateV2,Tint(Plate));Plates->SetMaterial(1,Tint(Border));StylePlates.Add(StyleName,Plates);
            }
        }
        UHierarchicalInstancedStaticMeshComponent* HeadGroup=StyleHeads[StyleName];
        UHierarchicalInstancedStaticMeshComponent* PlateGroup=StylePlates.Contains(StyleName)?StylePlates[StyleName]:nullptr;
        const bool bHorizontal=Orientation==TEXT("horizontal");
        const double Yaw=Facing.Rotation().Yaw;
        const FQuat Rotation=FRotator(0,Yaw,bHorizontal?90.:0.).Quaternion();
        auto AddHead=[&](const FVector& Centre) {
            HeadGroup->AddInstance(FTransform(Rotation,Centre),true);
            if(PlateGroup)PlateGroup->AddInstance(FTransform(Rotation,Centre),true);
            // aspects red (0), amber (1), green (2): top -> bottom, or (horizontal) the approaching driver's right -> left
            for(int32 L=0;L<3;++L) {
                const FVector Local=bHorizontal?FVector(1.5,(L-1)*36.,0):FVector(1.5,0,(1-L)*36.);
                AddLamp(LensV2,FTransform(FRotator(0,Yaw,0).Quaternion(),Centre+FRotator(0,Yaw,0).RotateVector(Local)),L);
            }
        };
        const int32 Lanes=FMath::Clamp(int32(H->GetNumberField(TEXT("lanes"))),1,4);
        if(Mount==TEXT("mast_arm")) {
            const double Height=620,Reach=FMath::Clamp(SpanM*100+60,350.,1400.);
            Poles->AddInstance(FTransform(FQuat::Identity,Base+FVector(0,0,Height*.5),FVector(24/CylinderSize.X,24/CylinderSize.Y,Height/CylinderSize.Z)),true);
            const FVector Top=Base+FVector(0,0,Height-30);
            Arms->AddInstance(FTransform(FQuat::FindBetweenNormals(FVector::UpVector,Arm),Top+Arm*Reach*.5,FVector(14/CylinderSize.X,14/CylinderSize.Y,Reach/CylinderSize.Z)),true);
            const int32 Over=FMath::Min(Lanes,3);
            for(int32 I=0;I<Over;++I)AddHead(Top+Arm*(Reach*(.35+.6*(I+.5)/Over))-FVector(0,0,bHorizontal?45:75));
            AddHead(Base+FVector(0,0,330)+Facing*20);                          // pole-mounted near-side repeater
        } else {
            const double Height=360;
            Poles->AddInstance(FTransform(FQuat::Identity,Base+FVector(0,0,Height*.5),FVector(14/CylinderSize.X,14/CylinderSize.Y,Height/CylinderSize.Z)),true);
            AddHead(Base+FVector(0,0,Height-70)+Facing*20);
            if(SpanM>7.5) {                                                       // cantilever over wide approaches
                const double Reach=FMath::Clamp(SpanM*100*.6,300.,800.);
                const FVector Foot=Base-Arm*40,Top=Foot+FVector(0,0,560);
                Poles->AddInstance(FTransform(FQuat::Identity,Foot+FVector(0,0,290),FVector(20/CylinderSize.X,20/CylinderSize.Y,580/CylinderSize.Z)),true);
                Arms->AddInstance(FTransform(FQuat::FindBetweenNormals(FVector::UpVector,Arm),Top+Arm*Reach*.5,FVector(12/CylinderSize.X,12/CylinderSize.Y,Reach/CylinderSize.Z)),true);
                AddHead(Top+Arm*(Reach-60)-FVector(0,0,70));
            }
        }
        ++LaneSignalHeadCount;
    }
    TArray<UHierarchicalInstancedStaticMeshComponent*> All={Poles,Arms,Housings};
    for(auto& Pair:StyleHeads)All.Add(Pair.Value);
    for(auto& Pair:StylePlates)All.Add(Pair.Value);
    for(auto* C:All){C->bAutoRebuildTreeOnInstanceChanges=true;C->BuildTreeIfOutdated(false,true);}
    for(auto& G:LaneSignalGroups)G.Shown=-1;
    UpdateLaneSignals(0);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LANE_SIGNALS heads=%d groups=%d v2_meshes=%d"),LaneSignalHeadCount,LaneSignalGroups.Num(),bV2?1:0);
}

void TruthUpdateRoadPaintNight(const AActor* Owner,float Night);   // TruthRoadWear.cpp

void ATruthSimulation::UpdateLaneSignals(double TimeS) {
    UpdateLaneHeadlights();   // traffic v3 headlight spot budget (TruthLaneTrafficV3.cpp)
    {double Night=FMath::Clamp(-LastSunAltitudeDeg/6.,0.,1.);TruthUpdateRoadPaintNight(this,float(Night*Night*(3-2*Night)));}
    static const FLinearColor LampColours[3]={FLinearColor(1.f,.03f,.01f),FLinearColor(1.f,.42f,.0f),FLinearColor(.05f,1.f,.35f)};
    for(auto& G:LaneSignalGroups) {
        int32 Code=0;
        for(int32 I=0;I<G.Times.Num();++I){if(G.Times[I]<=TimeS+1e-9)Code=G.Codes[I];else break;}
        if(Code==G.Shown)continue;
        G.Shown=Code;
        // Aspect order top->bottom: red (0), yellow (1), green (2). Lit LED lens ~ daytime-visible luminance prior.
        for(int32 L=0;L<3;++L) {
            const float Level=(L==0&&Code==0)||(L==1&&Code==1)||(L==2&&Code==2)?6000.f:12.f;
            if(auto* M=LaneSignalMaterials.IsValidIndex(G.Lamps[L])?LaneSignalMaterials[G.Lamps[L]].Get():nullptr)M->SetVectorParameterValue(TEXT("Radiance"),LampColours[L]*Level);
        }
    }
}

void ATruthSimulation::SaveLaneTrafficProvenance(const TSharedRef<FJsonObject>& Manifest) const {
    if(!bLaneTraffic||!LaneTrafficKey)return;
    auto Proof=MakeShared<FJsonObject>();
    for(const auto& Pair:LaneTrafficKey->Values)if(Pair.Key!=TEXT("signals"))Proof->Values.Add(Pair.Key,Pair.Value);
    Proof->SetStringField(TEXT("runtime"),TEXT("Native fixed-step replay of the prepared per-trip schedules (cubic Hermite distance between 10 Hz states); tracks/poses only while a trip is inside the scene"));
    Manifest->SetObjectField(TEXT("lane_traffic"),Proof);
    Manifest->SetStringField(TEXT("motion_model"),TEXT("lanes_v1: IDM car following, MOBIL lane changes, fixed-time signals, stop/yield/priority gap acceptance and conflict-zone reservations on an inferred lane graph; prepared 10 Hz schedules replayed natively at 120 Hz"));
    Manifest->SetStringField(TEXT("traffic_limitations"),TEXT("Inferred lanes, turn assignments, junction geometry and fixed-time signal plans (not surveyed or measured controller programs); synthetic Poisson boundary demand; trips enter/leave at the scene-extract edge (variable target lifetimes); no pedestrians/cyclists interaction, parking or U-turns; kinematic path following without tyre/suspension dynamics."));
    Manifest->SetStringField(TEXT("target_lifetime_model"),TEXT("lane_traffic_v1.vehicles[].active_s"));
}
