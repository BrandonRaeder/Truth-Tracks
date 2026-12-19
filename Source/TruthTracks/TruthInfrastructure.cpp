// MIT. Infrastructure v1 runtime (see TruthInfrastructure.h). Binary TIF1 (tools/infrastructure_v1.py Out.write):
//   'TIF1' u32 version
//   u32 groups; per group: u16 part, u16 role, u16 class, u16 flags (1 = shadow), f32 cull_m, u32 n;
//        n x (f64 x y z ENU m, f32 qx qy qz qw ENU rotation, f32 sx sy sz, f32 cd[8])
//   u32 layers; per layer: u16 role, u16 class, u32 structure id, u32 flags (1 contact, 2 shadow), f64 origin xyz, u32 nv, u32 nt;
//        nv x (f32 p xyz relative ENU, f32 n xyz ENU, f32 uv, u8 rgba = sqrt(linear albedo), grime), nt x u32 abc (CCW from outside, ENU)
//   u32 hide sections; per: u16 len + name, u32 n, n x u32 triangle index into road_surfaces.<name>
//   u32 decks; per: u32 structure id, f32 half width, u32 n, n x f64 xyz (ENU m)
//   u32 skipped buildings; per: u16 len + record id
// ENU -> UE: position (x, -y, z) * 100, quaternion (-qx, qy, -qz, qw), normals (x, -y, z). Kit meshes /Game/InfrastructureV1/SM_INF_<part>
// (tools/author_infrastructure_v1.py) carry a material slot "main" that takes the role material MI_INF_<Role> (per-instance colour
// from custom data 0-2); other slots keep their authored defaults. Labels: components are tagged tt_label:<class>; instanced
// components also tt_igroup (TruthLabels reads the per-instance structure id, custom float 7), layers tt_group:infra_<id>.
#include "TruthInfrastructure.h"
#include "GameFramework/Actor.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "ProceduralMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformMisc.h"
#include "Algo/BinarySearch.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "TruthMeshPartition.h"
#include "Components/SpotLightComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "UObject/UObjectIterator.h"
#include "Engine/World.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

UMaterialInterface* TruthRoadAppearanceMaterial(const TSharedPtr<FJsonObject>& Scene,const TCHAR* Field,const TCHAR* Sub);   // TruthRoadWear.cpp
void TruthRegisterRoadPaint(const AActor* Owner,UMaterialInstanceDynamic* Material);                                          // night parameter

namespace {
constexpr int32 GroupRecord=84,VertexRecord=36,LayerHeader=44;
constexpr int32 RsCustom=20,AttachRecord=48;   // v3 rolling stock: custom floats per instance; attachment record (u16 part, u8 mode, u8 pad, 3f p, 4f q, 3f s, f radius)
struct FInfraRuntime {
    TSharedPtr<const FTruthInfrastructure> Data;
    // v3 rolling stock: one ISM per (train, part) with world-space instances and per-instance previous transforms (motion vectors)
    // Last = transform at LastTime; PrevUsed = the previous transform given to the renderer for LastTime (repeat calls at the same
    // simulation time - warm-up, label / RGB passes - must not collapse previous onto current: GPU velocity spans one time step)
    struct FRsItem {UInstancedStaticMeshComponent* Ism=nullptr;int32 Index=0,Car=0,Att=-1;FTransform Last,PrevUsed;bool LastVis=false;};
    struct FTrainComps {TArray<UInstancedStaticMeshComponent*> Cars;TArray<FRsItem> Items;TArray<UInstancedStaticMeshComponent*> Isms;USpotLightComponent* Head=nullptr;};
    struct FCrossingComps {TArray<UInstancedStaticMeshComponent*> Gates;UInstancedStaticMeshComponent* Lamps=nullptr;};
    struct FTurbineComps {UInstancedStaticMeshComponent *Nacelle=nullptr,*Hub=nullptr,*Blades=nullptr;};
    TArray<FTrainComps> Trains;TArray<FCrossingComps> Crossings;TArray<FTurbineComps> Turbines;double LastTrainTime=-1e30;
    // night: window interiors (M_RS_Master `Night`) and lead-cab headlight spots follow the sun (smoothstep of -altitude / 6 deg)
    TWeakObjectPtr<UMaterialInstanceDynamic> GlazingMid;TWeakObjectPtr<UDirectionalLightComponent> Sun;bool bSunSearched=false;float LastNight=-1;
    double WindMps=6,WindFromDeg=270;
};
TMap<const AActor*,FInfraRuntime>& InfraRuntime(){static TMap<const AActor*,FInfraRuntime> M;return M;}
FVector Ue(const FVector& E){return FVector(E.X*100,-E.Y*100,E.Z*100);}
// point + horizontal tangent (ENU) on a route at arc length S (clamped)
FVector RouteAt(const TArray<FVector>& P,const TArray<double>& S,double At,FVector* Tangent=nullptr) {
    const double X=FMath::Clamp(At,0.,S.Last());int32 K=FMath::Clamp(Algo::UpperBound(S,X),1,S.Num()-1);
    const double U=(X-S[K-1])/FMath::Max(S[K]-S[K-1],1e-9);
    if(Tangent)*Tangent=(P[K]-P[K-1]).GetSafeNormal();
    return FMath::Lerp(P[K-1],P[K],U);
}
bool ScheduleAt(const FTruthInfrastructure& I,const FTruthInfrastructure::FTrain& T,double TimeS,double& Sh,double& V) {
    const double F=(TimeS-I.TrainT0)/I.TrainDt;if(F<0||F>I.TrainTicks-1)return false;
    const int32 A=FMath::Min(FMath::FloorToInt(F),I.TrainTicks-2);const double U=F-A;
    const float* D=reinterpret_cast<const float*>(I.Bytes.GetData()+T.SvOffset);
    Sh=FMath::Lerp(double(D[2*A]),double(D[2*A+2]),U);V=FMath::Lerp(double(D[2*A+1]),double(D[2*A+3]),U);return true;
}
FString Sha(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];SHA256(B.GetData(),B.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
template<typename T> T Rd(const TArray<uint8>& B,int64 O){T V;FMemory::Memcpy(&V,B.GetData()+O,sizeof(T));return V;}
bool Disabled(){return FParse::Param(FCommandLine::Get(),TEXT("TTNoInfrastructure"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_INFRASTRUCTURE"))==TEXT("0");}
FString Cap(const FString& S){FString R;bool Up=true;for(TCHAR C:S){if(C==TEXT('_')){Up=true;continue;}R.AppendChar(Up?FChar::ToUpper(C):C);Up=false;}return R;}

TSharedPtr<FTruthInfrastructure> Parse(const TSharedPtr<FJsonObject>& Key,FString& Error) {
    auto R=MakeShared<FTruthInfrastructure>();FString Rel,Hash;
    if(!Key->TryGetStringField(TEXT("file"),Rel)||!Key->TryGetStringField(TEXT("sha256"),Hash)||!Rel.StartsWith(TEXT("data/infrastructure_v1/"))||
       Rel.Contains(TEXT(".."))||Rel.Contains(TEXT("\\"))||Rel.Contains(TEXT(":"))||Hash.Len()!=64){Error=TEXT("bad file record");return nullptr;}
    const FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Rel);const int64 Size=IFileManager::Get().FileSize(*Path);
    TArray<uint8>& B=R->Bytes;
    if(Size<24||Size>1024ll*1024*1024||!FFileHelper::LoadFileToArray(B,*Path)){Error=TEXT("missing ")+Rel;return nullptr;}
    if(Sha(B)!=Hash.ToLower()){Error=TEXT("sha256 mismatch ")+Rel;return nullptr;}
    R->Sha=Hash;
    for(const TCHAR* F:{TEXT("roles"),TEXT("classes")}) {
        const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!Key->TryGetArrayField(F,A)){Error=FString(TEXT("missing "))+F;return nullptr;}
        for(const auto& V:*A)(FCString::Strcmp(F,TEXT("roles"))==0?R->Roles:R->Classes).Add(V->AsString());
    }
    const TSharedPtr<FJsonObject>* Parts=nullptr;if(!Key->TryGetObjectField(TEXT("parts"),Parts)){Error=TEXT("missing parts");return nullptr;}
    for(const auto& P:(*Parts)->Values){const FString V=P.Value->AsString();if(!V.StartsWith(TEXT("/Game/InfrastructureV1/"))&&!V.StartsWith(TEXT("/Game/RollingStockV1/"))){Error=TEXT("part path");return nullptr;}R->PartNames.Add(FString(P.Key));R->PartPaths.Add(FString(P.Key),V);}
    const TSharedPtr<FJsonObject>* Sec=nullptr;
    if(Key->TryGetObjectField(TEXT("road_sections"),Sec))for(const auto& P:(*Sec)->Values)R->SectionTriangles.Add(FString(P.Key),int32(P.Value->AsNumber()));
    if(B.Num()<12||FMemory::Memcmp(B.GetData(),"TIF1",4)!=0||Rd<uint32>(B,4)<1||Rd<uint32>(B,4)>3){Error=TEXT("bad magic / version");return nullptr;}
    R->Version=int32(Rd<uint32>(B,4));
    int64 O=8;
    auto Need=[&](int64 N){return O+N<=B.Num();};
    if(!Need(4)){Error=TEXT("truncated");return nullptr;}
    R->NumGroups=int32(Rd<uint32>(B,O));O+=4;R->GroupsOffset=O;
    for(int32 G=0;G<R->NumGroups;++G) {
        if(!Need(16)){Error=TEXT("group header");return nullptr;}
        const uint16 Part=Rd<uint16>(B,O),Role=Rd<uint16>(B,O+2),Cls=Rd<uint16>(B,O+4);const uint32 N=Rd<uint32>(B,O+12);O+=16;
        if(Part>=R->PartNames.Num()||Role>=R->Roles.Num()||Cls>=R->Classes.Num()||N>4000000||!Need(int64(N)*GroupRecord)){Error=TEXT("group record");return nullptr;}
        O+=int64(N)*GroupRecord;
    }
    if(!Need(4)){Error=TEXT("truncated layers");return nullptr;}
    R->NumLayers=int32(Rd<uint32>(B,O));O+=4;R->LayersOffset=O;
    for(int32 L=0;L<R->NumLayers;++L) {
        if(!Need(LayerHeader)){Error=TEXT("layer header");return nullptr;}
        const uint16 Role=Rd<uint16>(B,O),Cls=Rd<uint16>(B,O+2);const uint32 NV=Rd<uint32>(B,O+36),NT=Rd<uint32>(B,O+40);O+=LayerHeader;
        if(Role>=R->Roles.Num()||Cls>=R->Classes.Num()||NV>8000000||NT>16000000||!Need(int64(NV)*VertexRecord+int64(NT)*12)){Error=TEXT("layer record");return nullptr;}
        for(uint32 I=0;I<NT*3;++I)if(Rd<uint32>(B,O+int64(NV)*VertexRecord+int64(I)*4)>=NV){Error=TEXT("layer index");return nullptr;}
        O+=int64(NV)*VertexRecord+int64(NT)*12;
    }
    if(!Need(4)){Error=TEXT("truncated hide");return nullptr;}
    const uint32 NH=Rd<uint32>(B,O);O+=4;
    for(uint32 K=0;K<NH;++K) {
        if(!Need(2)){Error=TEXT("hide");return nullptr;}const uint16 Len=Rd<uint16>(B,O);O+=2;if(Len>64||!Need(Len+4)){Error=TEXT("hide name");return nullptr;}
        FString Name;for(uint16 J=0;J<Len;++J)Name.AppendChar(TCHAR(B[O+J]));O+=Len;
        const uint32 N=Rd<uint32>(B,O);O+=4;if(!Need(int64(N)*4)){Error=TEXT("hide indices");return nullptr;}
        auto& S=R->Hide.Add(Name);S.Reserve(N);for(uint32 J=0;J<N;++J)S.Add(int32(Rd<uint32>(B,O+int64(J)*4)));O+=int64(N)*4;
    }
    if(!Need(4)){Error=TEXT("truncated decks");return nullptr;}
    const uint32 ND=Rd<uint32>(B,O);O+=4;
    for(uint32 K=0;K<ND;++K) {
        if(!Need(12)){Error=TEXT("deck");return nullptr;}
        FTruthInfraDeck D;D.Gid=int32(Rd<uint32>(B,O));D.HalfWidth=Rd<float>(B,O+4);const uint32 N=Rd<uint32>(B,O+8);O+=12;
        if(N>200000||!Need(int64(N)*24)){Error=TEXT("deck points");return nullptr;}
        for(uint32 J=0;J<N;++J){const double X=Rd<double>(B,O),Y=Rd<double>(B,O+8),Z=Rd<double>(B,O+16);O+=24;if(!FMath::IsFinite(X+Y+Z)){Error=TEXT("deck point");return nullptr;}D.P.Add(FVector(X,Y,Z));}
        const int32 DI=R->Decks.Add(MoveTemp(D));const auto& Dk=R->Decks[DI];
        for(int32 J=0;J+1<Dk.P.Num();++J) {
            const FVector A=Dk.P[J],Bv=Dk.P[J+1];const double M=Dk.HalfWidth+2;
            for(int32 X=FMath::FloorToInt((FMath::Min(A.X,Bv.X)-M)/20);X<=FMath::FloorToInt((FMath::Max(A.X,Bv.X)+M)/20);++X)
                for(int32 Y=FMath::FloorToInt((FMath::Min(A.Y,Bv.Y)-M)/20);Y<=FMath::FloorToInt((FMath::Max(A.Y,Bv.Y)+M)/20);++Y)
                    R->DeckGrid.FindOrAdd(FIntPoint(X,Y)).Add(FIntPoint(DI,J));
        }
    }
    if(!Need(4)){Error=TEXT("truncated skip");return nullptr;}
    const uint32 NS=Rd<uint32>(B,O);O+=4;
    for(uint32 K=0;K<NS;++K){if(!Need(2)){Error=TEXT("skip");return nullptr;}const uint16 Len=Rd<uint16>(B,O);O+=2;if(!Need(Len)){Error=TEXT("skip id");return nullptr;}
        FString Id;for(uint16 J=0;J<Len;++J)Id.AppendChar(TCHAR(B[O+J]));O+=Len;R->SkipBuildings.Add(Id);}
    if(Rd<uint32>(B,4)>=2) {
        if(!Need(16)){Error=TEXT("trains header");return nullptr;}
        R->TrainDt=Rd<float>(B,O);R->TrainT0=Rd<double>(B,O+4);R->TrainTicks=int32(Rd<uint32>(B,O+12));O+=16;
        if(!(R->TrainDt>0)||R->TrainTicks<1||R->TrainTicks>2000000){Error=TEXT("train clock");return nullptr;}
        if(!Need(4)){Error=TEXT("routes");return nullptr;}const uint32 NR=Rd<uint32>(B,O);O+=4;
        for(uint32 K=0;K<NR;++K) {
            if(!Need(4)){Error=TEXT("route");return nullptr;}const uint32 N=Rd<uint32>(B,O);O+=4;if(N<2||N>500000||!Need(int64(N)*24)){Error=TEXT("route points");return nullptr;}
            TArray<FVector> P;TArray<double> S;double Acc=0;
            for(uint32 J=0;J<N;++J){const FVector V(Rd<double>(B,O),Rd<double>(B,O+8),Rd<double>(B,O+16));O+=24;if(J)Acc+=FVector::Dist2D(V,P.Last());P.Add(V);S.Add(Acc);}
            R->Routes.Add(MoveTemp(P));R->RouteS.Add(MoveTemp(S));
        }
        if(!Need(4)){Error=TEXT("trains");return nullptr;}const uint32 NT=Rd<uint32>(B,O);O+=4;
        for(uint32 K=0;K<NT;++K) {
            if(!Need(2)){Error=TEXT("train id");return nullptr;}const uint16 Len=Rd<uint16>(B,O);O+=2;if(!Need(Len+8)){Error=TEXT("train");return nullptr;}
            FTruthInfrastructure::FTrain T;for(uint16 J=0;J<Len;++J)T.Id.AppendChar(TCHAR(B[O+J]));O+=Len;
            T.Route=int32(Rd<uint32>(B,O));const uint32 NC=Rd<uint32>(B,O+4);O+=8;
            if(T.Route>=R->Routes.Num()||NC==0||NC>400||!Need(int64(NC)*18)){Error=TEXT("train cars");return nullptr;}
            for(uint32 J=0;J<NC;++J){FTruthInfrastructure::FCar Car;if(!Need(18)){Error=TEXT("car");return nullptr;}
                Car.Part=Rd<uint16>(B,O);Car.Length=Rd<float>(B,O+2);Car.Color=FLinearColor(Rd<float>(B,O+6),Rd<float>(B,O+10),Rd<float>(B,O+14));O+=18;
                if(Car.Part>=R->PartNames.Num()){Error=TEXT("car part");return nullptr;}
                if(R->Version>=3) {   // v3: bogie half spacing, flags, body custom data, attachments
                    if(!Need(8+4*RsCustom+2)){Error=TEXT("car v3");return nullptr;}
                    Car.BogieHalf=Rd<float>(B,O);Car.Flags=Rd<uint32>(B,O+4);O+=8;
                    Car.Cd.SetNum(RsCustom);for(int32 Q=0;Q<RsCustom;++Q)Car.Cd[Q]=Rd<float>(B,O+4*Q);O+=4*RsCustom;
                    const uint16 NA=Rd<uint16>(B,O);O+=2;if(NA>256||!Need(int64(NA)*(AttachRecord+4*RsCustom))){Error=TEXT("car attachments");return nullptr;}
                    for(uint16 Q=0;Q<NA;++Q) {
                        FTruthInfrastructure::FAttach A;A.Part=Rd<uint16>(B,O);A.Mode=Rd<uint8>(B,O+2);
                        A.P=FVector(Rd<float>(B,O+4),Rd<float>(B,O+8),Rd<float>(B,O+12));
                        A.Q=FQuat(Rd<float>(B,O+16),Rd<float>(B,O+20),Rd<float>(B,O+24),Rd<float>(B,O+28));A.Q.Normalize();
                        A.S=FVector(Rd<float>(B,O+32),Rd<float>(B,O+36),Rd<float>(B,O+40));A.Radius=Rd<float>(B,O+44);O+=AttachRecord;
                        A.Cd.SetNum(RsCustom);for(int32 W=0;W<RsCustom;++W)A.Cd[W]=Rd<float>(B,O+4*W);O+=4*RsCustom;
                        if(A.Part>=R->PartNames.Num()||A.Mode>2||(A.Mode==2&&!(A.Radius>.05))){Error=TEXT("attachment");return nullptr;}
                        Car.Att.Add(MoveTemp(A));
                    }
                }
                T.ConsistM+=Car.Length;T.Cars.Add(MoveTemp(Car));}
            if(!Need(int64(R->TrainTicks)*8)){Error=TEXT("train schedule");return nullptr;}T.SvOffset=O;O+=int64(R->TrainTicks)*8;
            R->Trains.Add(MoveTemp(T));
        }
        if(!Need(4)){Error=TEXT("crossings");return nullptr;}const uint32 NX=Rd<uint32>(B,O);O+=4;
        for(uint32 K=0;K<NX;++K) {
            FTruthInfrastructure::FCrossing X;
            if(!Need(4)){Error=TEXT("gates");return nullptr;}const uint32 NG=Rd<uint32>(B,O);O+=4;if(NG>16||!Need(int64(NG)*40)){Error=TEXT("gate");return nullptr;}
            for(uint32 J=0;J<NG;++J){FTruthInfrastructure::FGate G;G.Pivot=FVector(Rd<double>(B,O),Rd<double>(B,O+8),Rd<double>(B,O+16));G.Down=FVector(Rd<float>(B,O+24),Rd<float>(B,O+28),Rd<float>(B,O+32));G.Length=Rd<float>(B,O+36);O+=40;X.Gates.Add(G);}
            if(!Need(4)){Error=TEXT("lamps");return nullptr;}const uint32 NL=Rd<uint32>(B,O);O+=4;if(NL>64||!Need(int64(NL)*24)){Error=TEXT("lamp");return nullptr;}
            for(uint32 J=0;J<NL;++J){X.Lamps.Add(FVector(Rd<double>(B,O),Rd<double>(B,O+8),Rd<double>(B,O+16)));O+=24;}
            if(!Need(4)){Error=TEXT("closures");return nullptr;}const uint32 NC=Rd<uint32>(B,O);O+=4;if(NC>10000||!Need(int64(NC)*8)){Error=TEXT("closure");return nullptr;}
            for(uint32 J=0;J<NC;++J){X.Closures.Add(FVector2D(Rd<float>(B,O),Rd<float>(B,O+4)));O+=8;}
            R->Crossings.Add(MoveTemp(X));
        }
        if(!Need(4)){Error=TEXT("turbines");return nullptr;}const uint32 NW=Rd<uint32>(B,O);O+=4;if(!Need(int64(NW)*48)){Error=TEXT("turbine");return nullptr;}
        for(uint32 K=0;K<NW;++K){FTruthInfrastructure::FTurbine W;W.Top=FVector(Rd<double>(B,O),Rd<double>(B,O+8),Rd<double>(B,O+16));W.K=Rd<float>(B,O+24);W.D=Rd<float>(B,O+28);W.Phase=Rd<float>(B,O+32);
            W.Color=FLinearColor(Rd<float>(B,O+36),Rd<float>(B,O+40),Rd<float>(B,O+44));O+=48;R->Turbines.Add(W);}
    }
    if(O!=B.Num()){Error=TEXT("trailing bytes");return nullptr;}
    return R;
}
}

TSharedPtr<const FTruthInfrastructure> TruthInfrastructure(const TSharedPtr<FJsonObject>& Scene) {
    static TSharedPtr<FTruthInfrastructure> Cached;static FString CachedSha;
    const TSharedPtr<FJsonObject>* Key=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("infrastructure_v1"),Key)||Disabled())return nullptr;
    FString Hash;(*Key)->TryGetStringField(TEXT("sha256"),Hash);
    if(Cached&&Hash==CachedSha)return Cached;
    FString Error;Cached=Parse(*Key,Error);CachedSha=Cached?Hash:FString();
    if(!Cached){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INFRASTRUCTURE_V1_INVALID %s (layer not drawn)"),*Error);}
    else {UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INFRASTRUCTURE_V1_LOADED groups=%d layers=%d decks=%d hide_sections=%d skip_buildings=%d sha256=%s"),
                Cached->NumGroups,Cached->NumLayers,Cached->Decks.Num(),Cached->Hide.Num(),Cached->SkipBuildings.Num(),*Hash);}
    return Cached;
}

void TruthInfraFilterRoad(const TSharedPtr<FJsonObject>& Scene,const FString& Section,int32 SourceTriangles,TArray<int32>& Tri,TArray<int32>* KeptSource) {
    const auto I=TruthInfrastructure(Scene);if(!I)return;
    const TSet<int32>* H=I->Hide.Find(Section);if(!H||H->IsEmpty())return;
    const int32* Expected=I->SectionTriangles.Find(Section);
    if(!Expected||*Expected!=SourceTriangles){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INFRASTRUCTURE_V1_STALE_HIDE section=%s expected=%d actual=%d (re-run tools/prepare_infrastructure_v1.py)"),*Section,Expected?*Expected:-1,SourceTriangles);return;}
    TArray<int32> Kept;Kept.Reserve(Tri.Num());int32 Removed=0;
    if(KeptSource){KeptSource->Reset();KeptSource->Reserve(Tri.Num()/3);}
    for(int32 K=0;K+2<Tri.Num();K+=3){if(H->Contains(K/3)){++Removed;continue;}Kept.Add(Tri[K]);Kept.Add(Tri[K+1]);Kept.Add(Tri[K+2]);if(KeptSource)KeptSource->Add(K/3);}
    Tri=MoveTemp(Kept);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INFRASTRUCTURE_V1_ROAD_HIDDEN section=%s triangles=%d"),*Section,Removed);
}

int32 TruthInfraRemapPath(const TSharedPtr<FJsonObject>& Scene,std::vector<truthtraffic::Vec>& Points) {
    const auto I=TruthInfrastructure(Scene);if(!I||I->Decks.IsEmpty()||Points.size()<2)return 0;
    int32 Changed=0;const double CosMax=FMath::Cos(FMath::DegreesToRadians(35.));
    for(size_t K=0;K<Points.size();++K) {
        const auto& P=Points[K];const auto& A=Points[K>0?K-1:K];const auto& Bp=Points[K+1<Points.size()?K+1:K];
        FVector2D T(Bp.x-A.x,Bp.y-A.y);if(!T.Normalize())continue;
        const TArray<FIntPoint>* Cell=I->DeckGrid.Find(FIntPoint(FMath::FloorToInt(P.x/20),FMath::FloorToInt(P.y/20)));if(!Cell)continue;
        double Best=1e30,BestZ=0;
        for(const FIntPoint& DS:*Cell) {
            const auto& D=I->Decks[DS.X];const FVector S0=D.P[DS.Y],S1=D.P[DS.Y+1];
            FVector2D Dir(S1.X-S0.X,S1.Y-S0.Y);const double L=Dir.Size();if(L<1e-6)continue;Dir/=L;
            if(FMath::Abs(FVector2D::DotProduct(Dir,T))<CosMax)continue;
            const double U=FMath::Clamp(((P.x-S0.X)*Dir.X+(P.y-S0.Y)*Dir.Y)/L,0.,1.);
            const double Qx=S0.X+(S1.X-S0.X)*U,Qy=S0.Y+(S1.Y-S0.Y)*U,Qz=S0.Z+(S1.Z-S0.Z)*U;
            const double Lat=FMath::Sqrt(FMath::Square(P.x-Qx)+FMath::Square(P.y-Qy));
            if(Lat>D.HalfWidth||P.z>Qz+1.0)continue;     // outside the carriageway, or a path on a higher level
            if(Lat<Best){Best=Lat;BestZ=Qz;}
        }
        if(Best<1e29&&FMath::Abs(Points[K].z-BestZ)>.02){Points[K].z=BestZ;++Changed;}
    }
    return Changed;
}

bool TruthInfraSkipBuilding(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Building) {
    const auto I=TruthInfrastructure(Scene);if(!I||I->SkipBuildings.IsEmpty()||!Building)return false;
    FString Id;return Building->TryGetStringField(TEXT("id"),Id)&&I->SkipBuildings.Contains(Id);
}

TArray<UActorComponent*> TruthBuildInfrastructure(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
    TFunctionRef<void(const FVector&,const FVector&,const FVector&)> AddContactEnu,UMaterialInterface* PlainBase) {
    TArray<UActorComponent*> Out;
    const auto Ip=TruthInfrastructure(Scene);if(!Ip)return Out;const FTruthInfrastructure& I=*Ip;const TArray<uint8>& B=I.Bytes;
    TMap<FString,UMaterialInterface*> RoleMats;TSet<FString> Missing;
    auto Named=[&](const FString& Name,bool Night)->UMaterialInterface* {
        if(auto* F=RoleMats.Find(Name))return *F;
        UMaterialInterface* M=LoadObject<UMaterialInterface>(nullptr,*FString::Printf(TEXT("/Game/InfrastructureV1/%s.%s"),*Name,*Name));
        if(M&&Night){auto* D=UMaterialInstanceDynamic::Create(M,Owner);TruthRegisterRoadPaint(Owner,D);M=D;}   // lamp lenses glow at night
        if(!M)Missing.Add(Name);
        RoleMats.Add(Name,M);return M;
    };
    auto RoleMat=[&](const FString& Role,bool Vc){return Named(FString::Printf(TEXT("MI_INF_%s%s"),Vc?TEXT("VC_"):TEXT(""),*Cap(Role)),Role==TEXT("lens"));};
    // ---- instance groups
    int64 O=I.GroupsOffset;int64 Instances=0;int32 Components=0;
    TMap<FString,UStaticMesh*> Meshes;
    for(int32 G=0;G<I.NumGroups;++G) {
        const uint16 Part=Rd<uint16>(B,O),Role=Rd<uint16>(B,O+2),Cls=Rd<uint16>(B,O+4),Flags=Rd<uint16>(B,O+6);const float Cull=Rd<float>(B,O+8);const uint32 N=Rd<uint32>(B,O+12);O+=16;
        const int64 Start=O;O+=int64(N)*GroupRecord;
        const FString& PartName=I.PartNames[Part];const FString& Path=I.PartPaths[PartName];
        UStaticMesh* Mesh=nullptr;if(auto* F=Meshes.Find(Path))Mesh=*F;else{Mesh=LoadObject<UStaticMesh>(nullptr,*Path);Meshes.Add(Path,Mesh);}
        if(!Mesh){Missing.Add(Path);continue;}
        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Static);
        C->SetStaticMesh(Mesh);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCanEverAffectNavigation(false);
        C->SetCastShadow((Flags&1)!=0);C->InstanceStartCullDistance=0;C->InstanceEndCullDistance=Cull>0?int32(Cull*100):0;
        C->bAutoRebuildTreeOnInstanceChanges=false;C->SetNumCustomDataFloats(8);
        if(UMaterialInterface* M=RoleMat(I.Roles[Role],false)){const int32 Slot=Mesh->GetMaterialIndex(FName(TEXT("main")));C->SetMaterial(Slot==INDEX_NONE?0:Slot,M);}
        const int32 LensSlot=Mesh->GetMaterialIndex(FName(TEXT("lens")));
        if(LensSlot!=INDEX_NONE&&I.Roles[Role]!=TEXT("lens"))if(UMaterialInterface* M=Named(TEXT("MI_INF_Slot_Lens"),true))C->SetMaterial(LensSlot,M);
        C->ComponentTags.Add(FName(*(TEXT("tt_label:")+I.Classes[Cls])));C->ComponentTags.Add(FName(TEXT("tt_igroup")));
        C->RegisterComponent();
        TArray<FTransform> X;X.Reserve(N);TArray<float> D;D.Reserve(N*8);
        for(uint32 K=0;K<N;++K) {
            const int64 R=Start+int64(K)*GroupRecord;
            const double Px=Rd<double>(B,R),Py=Rd<double>(B,R+8),Pz=Rd<double>(B,R+16);
            float Q[4],S[3],Cd[8];FMemory::Memcpy(Q,B.GetData()+R+24,16);FMemory::Memcpy(S,B.GetData()+R+40,12);FMemory::Memcpy(Cd,B.GetData()+R+52,32);
            if(!FMath::IsFinite(Px+Py+Pz)||FMath::Abs(Px)>200000||FMath::Abs(Py)>200000)continue;
            FQuat UQ(-Q[0],Q[1],-Q[2],Q[3]);UQ.Normalize();
            X.Emplace(UQ,FVector(Px*100,-Py*100,Pz*100),FVector(S[0],S[1],S[2]));D.Append(Cd,8);
        }
        if(X.IsEmpty()){C->DestroyComponent();continue;}
        C->AddInstances(X,false,false,false);static_cast<UInstancedStaticMeshComponent*>(C)->SetCustomData(0,X.Num()-1,D,false);
        C->bAutoRebuildTreeOnInstanceChanges=true;C->BuildTreeIfOutdated(false,true);
        Out.Add(C);Instances+=X.Num();++Components;
    }
    // ---- procedural layers
    UMaterialInterface* Asphalt=TruthRoadAppearanceMaterial(Scene,TEXT("asphalt"),nullptr);
    if(!Asphalt)Asphalt=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_Surface_asphalt.M_Surface_asphalt"));
    UMaterialInterface* PaintV2=TruthRoadAppearanceMaterial(Scene,TEXT("paint"),nullptr);
    O=I.LayersOffset;int64 Tris=0,Contact=0;
    for(int32 L=0;L<I.NumLayers;++L) {
        const uint16 Role=Rd<uint16>(B,O),Cls=Rd<uint16>(B,O+2);const uint32 Gid=Rd<uint32>(B,O+4),Flags=Rd<uint32>(B,O+8);
        const double Ox=Rd<double>(B,O+12),Oy=Rd<double>(B,O+20),Oz=Rd<double>(B,O+28);const uint32 NV=Rd<uint32>(B,O+36),NT=Rd<uint32>(B,O+40);O+=LayerHeader;
        const int64 VO=O,TO=O+int64(NV)*VertexRecord;O=TO+int64(NT)*12;
        TArray<FVector> V,N;TArray<FVector2D> UV;TArray<FLinearColor> Col;TArray<int32> Tri;TArray<FProcMeshTangent> Tan;
        V.Reserve(NV);N.Reserve(NV);UV.Reserve(NV);Col.Reserve(NV);Tan.Reserve(NV);
        for(uint32 K=0;K<NV;++K) {
            const int64 R=VO+int64(K)*VertexRecord;float F[8];FMemory::Memcpy(F,B.GetData()+R,32);const uint8* Cc=B.GetData()+R+32;
            const FVector P((Ox+F[0])*100,-(Oy+F[1])*100,(Oz+F[2])*100);V.Add(P);
            FVector Nn(F[3],-F[4],F[5]);Nn=Nn.GetSafeNormal(1e-6,FVector::UpVector);N.Add(Nn);UV.Add(FVector2D(F[6],F[7]));
            Col.Add(FLinearColor(Cc[0]/255.f,Cc[1]/255.f,Cc[2]/255.f,Cc[3]/255.f));
            FVector T=FVector::CrossProduct(FVector::UpVector,Nn);if(!T.Normalize())T=FVector::ForwardVector;Tan.Add(FProcMeshTangent(T,false));
        }
        Tri.SetNumUninitialized(NT*3);for(uint32 K=0;K<NT*3;++K)Tri[K]=int32(Rd<uint32>(B,TO+int64(K)*4));
        if(Tri.IsEmpty())continue;
        if(Flags&1) {
            for(int32 K=0;K+2<Tri.Num();K+=3){auto E=[&](int32 Q){return FVector(V[Q].X/100,-V[Q].Y/100,V[Q].Z/100);};AddContactEnu(E(Tri[K]),E(Tri[K+1]),E(Tri[K+2]));++Contact;}
        }
        const FString& RoleName=I.Roles[Role];const FString& ClassName=I.Classes[Cls];
        UMaterialInterface* M=nullptr;
        if(RoleName==TEXT("asphalt")&&ClassName==TEXT("road"))M=Asphalt;
        else if(RoleName.StartsWith(TEXT("paint_"))&&ClassName==TEXT("road_marking")) {
            const FLinearColor Paint=RoleName==TEXT("paint_yellow")?FLinearColor(.56,.37,.04):FLinearColor(.6,.6,.58);
            if(PaintV2){auto* D=UMaterialInstanceDynamic::Create(PaintV2,Owner);D->SetVectorParameterValue(TEXT("PaintColor"),Paint);TruthRegisterRoadPaint(Owner,D);M=D;}
            else if(PlainBase){auto* D=UMaterialInstanceDynamic::Create(PlainBase,Owner);D->SetVectorParameterValue(TEXT("BaseColor"),Paint);M=D;}
        }
        if(!M)M=RoleMat(RoleName,true);
        const auto Parts=TruthPartitionMesh(Owner,Root,V,Tri,N,UV,Tan,false,6400,&Col);
        for(auto* C:Parts) {
            if(M)C->SetMaterial(0,M);C->SetCastShadow((Flags&2)!=0);
            C->ComponentTags.Add(FName(*(TEXT("tt_label:")+ClassName)));C->ComponentTags.Add(FName(*FString::Printf(TEXT("tt_group:infra_%u"),Gid)));
            Out.Add(C);
        }
        Tris+=NT;
    }
    // ---- v2 runtime: trains, crossing gates / lamps, turbine rotors (movable components; motion vectors per vertex)
    auto& RT=InfraRuntime().FindOrAdd(Owner);RT=FInfraRuntime();RT.Data=Ip;
    auto MoverFor=[&](const FString& Part,const FString& Role,const FString& Cls,const FString& Group,int32 Instances,const FLinearColor& Col,double Emis)->UInstancedStaticMeshComponent* {
        const FString* Path=I.PartPaths.Find(Part);UStaticMesh* Mesh=Path?LoadObject<UStaticMesh>(nullptr,**Path):nullptr;
        if(!Mesh){Missing.Add(Part);return nullptr;}
        auto* C=NewObject<UInstancedStaticMeshComponent>(Owner);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Movable);C->SetStaticMesh(Mesh);
        C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCanEverAffectNavigation(false);C->SetNumCustomDataFloats(8);
        if(UMaterialInterface* M=RoleMat(Role,false)){const int32 Slot=Mesh->GetMaterialIndex(FName(TEXT("main")));C->SetMaterial(Slot==INDEX_NONE?0:Slot,M);}
        C->ComponentTags.Add(FName(*(TEXT("tt_label:")+Cls)));if(!Group.IsEmpty())C->ComponentTags.Add(FName(*(TEXT("tt_group:")+Group)));
        C->RegisterComponent();
        for(int32 K=0;K<Instances;++K){C->AddInstance(FTransform::Identity,false);const float D[8]={float(Col.R),float(Col.G),float(Col.B),.45f,.3f,float(Emis),.3f,0.f};C->SetCustomData(K,D,false);}
        Out.Add(C);return C;
    };
    const FTransform HiddenXf(FQuat::Identity,FVector(0,0,-1e7),FVector(1e-3));
    for(const auto& T:I.Trains) {
        FInfraRuntime::FTrainComps TC;
        if(I.Version>=3) {
            // rolling stock v1: bodies + trucks / wheelsets / pantographs / end gear / loads, authored materials (M_RS_Master)
            TMap<int32,UInstancedStaticMeshComponent*> ByPart;
            auto IsmFor=[&](int32 Part)->UInstancedStaticMeshComponent* {
                if(auto** F=ByPart.Find(Part))return *F;
                const FString& Name=I.PartNames[Part];const FString* Path=I.PartPaths.Find(Name);UStaticMesh* Mesh=Path?LoadObject<UStaticMesh>(nullptr,**Path):nullptr;
                if(!Mesh){Missing.Add(Name);ByPart.Add(Part,nullptr);return nullptr;}
                auto* C=NewObject<UInstancedStaticMeshComponent>(Owner);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Movable);
                C->SetUsingAbsoluteLocation(true);C->SetUsingAbsoluteRotation(true);C->SetUsingAbsoluteScale(true);C->SetStaticMesh(Mesh);
                C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCanEverAffectNavigation(false);C->SetNumCustomDataFloats(RsCustom);
                C->ComponentTags.Add(FName(TEXT("tt_label:train")));C->ComponentTags.Add(FName(*(TEXT("tt_group:")+T.Id)));
                C->RegisterComponent();C->SetWorldTransform(FTransform::Identity);Out.Add(C);ByPart.Add(Part,C);TC.Isms.Add(C);return C;
            };
            for(int32 J=0;J<T.Cars.Num();++J) {
                const auto& Car=T.Cars[J];
                auto Add=[&](int32 Part,int32 Att,const TArray<float>& Cd){auto* C=IsmFor(Part);if(!C)return;const int32 Ix=C->AddInstance(HiddenXf,false);
                    C->SetCustomData(Ix,Cd,false);FInfraRuntime::FRsItem It;It.Ism=C;It.Index=Ix;It.Car=J;It.Att=Att;TC.Items.Add(It);};
                Add(Car.Part,-1,Car.Cd);
                for(int32 A=0;A<Car.Att.Num();++A)Add(Car.Att[A].Part,A,Car.Att[A].Cd);
            }
            for(auto* C:TC.Isms) {
                // one shared dynamic glazing material per actor: its Night parameter lights the interiors after dusk
                const int32 Slot=C->GetStaticMesh()->GetMaterialIndex(FName(TEXT("window")));
                if(Slot!=INDEX_NONE) {
                    if(!RT.GlazingMid.IsValid())if(UMaterialInterface* Gm=C->GetMaterial(Slot))RT.GlazingMid=UMaterialInstanceDynamic::Create(Gm,Owner);
                    if(RT.GlazingMid.IsValid())C->SetMaterial(Slot,RT.GlazingMid.Get());
                }
                C->SetHasPerInstancePrevTransforms(true);C->MarkRenderStateDirty();
            }
            // lead-cab headlight: one unshadowed spot per train (on when its lead cab shows head lamps)
            if(T.Cars.Num()&&T.Cars[0].Cd.Num()>11&&T.Cars[0].Cd[11]>0) {
                auto* L=NewObject<USpotLightComponent>(Owner);L->SetupAttachment(Root);L->SetMobility(EComponentMobility::Movable);
                L->SetUsingAbsoluteLocation(true);L->SetUsingAbsoluteRotation(true);L->SetIntensityUnits(ELightUnits::Candelas);L->SetIntensity(60000.f);
                L->SetLightColor(FLinearColor(1.f,.93f,.82f));L->SetInnerConeAngle(5.f);L->SetOuterConeAngle(16.f);L->SetAttenuationRadius(35000.f);
                L->SetCastShadows(false);L->SetVisibility(false);L->RegisterComponent();TC.Head=L;   // not a primitive: not in the label inventory
            }
        }
        else for(const auto& Car:T.Cars)TC.Cars.Add(MoverFor(I.PartNames[Car.Part],TEXT("paint"),TEXT("train"),T.Id,1,Car.Color,0));
        RT.Trains.Add(MoveTemp(TC));
    }
    for(const auto& X:I.Crossings) {
        FInfraRuntime::FCrossingComps XC;
        for(int32 G=0;G<X.Gates.Num();++G)XC.Gates.Add(MoverFor(TEXT("gate_boom"),TEXT("paint"),TEXT("railway_equipment"),FString(),1,FLinearColor(.8,.05,.04),0));
        XC.Lamps=X.Lamps.Num()?MoverFor(TEXT("sphere"),TEXT("lens"),TEXT("railway_equipment"),FString(),X.Lamps.Num(),FLinearColor(.9,.05,.02),0):nullptr;
        RT.Crossings.Add(MoveTemp(XC));
    }
    for(const auto& W:I.Turbines) {
        FInfraRuntime::FTurbineComps WC;
        WC.Nacelle=MoverFor(TEXT("wt_nacelle"),TEXT("paint"),TEXT("wind_turbine"),FString(),1,W.Color,0);
        WC.Hub=MoverFor(TEXT("wt_hub"),TEXT("paint"),TEXT("wind_turbine"),FString(),1,W.Color,0);
        WC.Blades=MoverFor(TEXT("wt_blade"),TEXT("paint"),TEXT("wind_turbine"),FString(),3,W.Color,0);
        RT.Turbines.Add(WC);
    }
    {const TCHAR* Cmd=FCommandLine::Get();FParse::Value(Cmd,TEXT("TTWxWind="),RT.WindMps);FParse::Value(Cmd,TEXT("TTWxWindFrom="),RT.WindFromDeg);}
    TruthInfraUpdate(Owner,0.);
    for(const FString& Mm:Missing)UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INFRASTRUCTURE_V1_ASSET_MISSING %s (run tools/run_author_infrastructure_v1.py)"),*Mm);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INFRASTRUCTURE_V1_BUILT instance_components=%d instances=%lld layers=%d triangles=%lld contact_triangles=%lld missing_assets=%d"),
           Components,Instances,I.NumLayers,Tris,Contact,Missing.Num());
    return Out;
}

void TruthInfraUpdate(const AActor* Owner,double TimeS) {
    FInfraRuntime* RT=InfraRuntime().Find(Owner);if(!RT||!RT->Data)return;const FTruthInfrastructure& I=*RT->Data;
    const FTransform HiddenXf(FQuat::Identity,FVector(0,0,-1e7),FVector(1e-3));
    const bool NewTime=FMath::Abs(TimeS-RT->LastTrainTime)>1e-7;RT->LastTrainTime=TimeS;
    if(!RT->bSunSearched&&Owner->GetWorld()) {
        RT->bSunSearched=true;
        for(TObjectIterator<UDirectionalLightComponent> It;It;++It)if(It->GetWorld()==Owner->GetWorld()&&It->IsUsedAsAtmosphereSunLight()&&It->GetAtmosphereSunLightIndex()==0){RT->Sun=*It;break;}
    }
    float Night=0;
    if(RT->Sun.IsValid()){const double AltDeg=FMath::RadiansToDegrees(FMath::Asin(FMath::Clamp(-RT->Sun->GetDirection().Z,-1.,1.)));const double U=FMath::Clamp(-AltDeg/6.,0.,1.);Night=float(U*U*(3-2*U));}
    if(Night!=RT->LastNight){RT->LastNight=Night;if(RT->GlazingMid.IsValid())RT->GlazingMid->SetScalarParameterValue(TEXT("Night"),Night);}
    for(int32 K=0;K<I.Trains.Num()&&K<RT->Trains.Num();++K) {
        const auto& T=I.Trains[K];const auto& P=I.Routes[T.Route];const auto& S=I.RouteS[T.Route];double Sh=0,V=0;
        const bool Active=ScheduleAt(I,T,TimeS,Sh,V);double Ahead=0;
        if(I.Version>=3) {
            // car bodies ride between their bogie centres; trucks / wheelsets follow the route at their own arc length
            // (they swivel under the body on curves); wheelsets spin by arc length / radius; rigid parts follow the body
            auto& TC=RT->Trains[K];const int32 NC=T.Cars.Num();
            TArray<FTransform> CarXf;CarXf.SetNum(NC);TArray<double> CarSc;CarSc.SetNum(NC);TArray<bool> CarIn;CarIn.Init(false,NC);
            for(int32 J=0;J<NC;++J) {
                const auto& Car=T.Cars[J];const double L=Car.Length;const double Sc=Sh-Ahead-L/2;Ahead+=L;CarSc[J]=Sc;
                CarIn[J]=Active&&Sc-L/2>=0&&Sc+L/2<=S.Last();if(!CarIn[J])continue;
                const double Bg=Car.BogieHalf>.5?Car.BogieHalf:FMath::Min(L/2-.45,L>15?L/2-3.65:L/2-2.25);
                const FVector Front=RouteAt(P,S,Sc+Bg),Rear=RouteAt(P,S,Sc-Bg);const FVector Mid=(Front+Rear)/2;
                FQuat Q=FRotationMatrix::MakeFromXZ((Ue(Front)-Ue(Rear)).GetSafeNormal(),FVector::UpVector).ToQuat();
                if(Car.Flags&1)Q=Q*FQuat(FVector::UpVector,PI);
                CarXf[J]=FTransform(Q,Ue(Mid));
            }
            TArray<FTransform> Cur,Pv;Cur.SetNum(1);Pv.SetNum(1);
            for(auto& It:TC.Items) {
                FTransform X=HiddenXf;
                if(CarIn[It.Car]) {
                    const auto& Car=T.Cars[It.Car];
                    if(It.Att<0)X=CarXf[It.Car];
                    else {
                        const auto& A=Car.Att[It.Att];
                        if(A.Mode==0)X=FTransform(FQuat(-A.Q.X,A.Q.Y,-A.Q.Z,A.Q.W),FVector(A.P.X,-A.P.Y,A.P.Z)*100,A.S)*CarXf[It.Car];
                        else {
                            const double Sa=CarSc[It.Car]+((Car.Flags&1)?-A.P.X:A.P.X);FVector Tg;const FVector Pa=RouteAt(P,S,Sa,&Tg);
                            FQuat Q=FRotationMatrix::MakeFromXZ(FVector(Tg.X,-Tg.Y,Tg.Z).GetSafeNormal(),FVector::UpVector).ToQuat();
                            if(A.Mode==2)Q=Q*FQuat(FVector(0,1,0),FMath::Fmod(Sa/A.Radius,2*PI));   // rolling forward: top of the wheel moves +x
                            X=FTransform(Q,Ue(Pa+FVector(0,0,A.P.Z)),A.S);
                        }
                    }
                }
                const bool Vis=CarIn[It.Car];
                if(NewTime){It.PrevUsed=(It.LastVis&&Vis)?It.Last:X;}
                else if(!Vis||!It.LastVis)It.PrevUsed=X;
                Cur[0]=X;Pv[0]=It.PrevUsed;
                It.Ism->BatchUpdateInstancesTransforms(It.Index,Cur,Pv,false,false,false);
                It.Last=X;It.LastVis=Vis;
            }
            if(auto* L=TC.Head) {
                const bool On=Active&&Night>.02&&Sh>0&&Sh<S.Last();L->SetVisibility(On);
                if(On){FVector Tg;const FVector Pf=RouteAt(P,S,Sh,&Tg);const FVector Fw(Tg.X,-Tg.Y,Tg.Z);
                    L->SetWorldLocationAndRotation(Ue(Pf)+Fw.GetSafeNormal()*40.+FVector(0,0,130.),FRotationMatrix::MakeFromXZ((Fw.GetSafeNormal()-FVector(0,0,.035)).GetSafeNormal(),FVector::UpVector).ToQuat());}
            }
            // no MarkRenderStateDirty: TransformChanged already sends incremental instance updates; recreating the proxy every
            // frame would drop the per-instance previous transforms (zero GPU velocity)
            continue;
        }
        for(int32 J=0;J<T.Cars.Num()&&J<RT->Trains[K].Cars.Num();++J) {
            auto* C=RT->Trains[K].Cars[J];const double L=T.Cars[J].Length;const double Sc=Sh-Ahead-L/2;Ahead+=L;
            if(!C)continue;
            const bool In=Active&&Sc-L/2>=0&&Sc+L/2<=S.Last();C->SetVisibility(In);if(!In)continue;
            const double Bg=FMath::Min(L/2-.45,L>15?L/2-3.65:L/2-2.25);
            const FVector Front=RouteAt(P,S,Sc+Bg),Rear=RouteAt(P,S,Sc-Bg);const FVector Mid=(Front+Rear)/2;
            const FVector Fwd=Ue(Front)-Ue(Rear);
            C->SetWorldLocationAndRotation(Ue(Mid),FRotationMatrix::MakeFromXZ(Fwd.GetSafeNormal(),FVector::UpVector).ToQuat());
        }
    }
    for(int32 K=0;K<I.Crossings.Num()&&K<RT->Crossings.Num();++K) {
        const auto& X=I.Crossings[K];double Closed=0;bool Warn=false;
        for(const FVector2D& Cl:X.Closures)if(TimeS>=Cl.X&&TimeS<=Cl.Y+8.){Warn=TimeS<=Cl.Y;Closed=FMath::Max(Closed,FMath::Clamp(FMath::Min((TimeS-Cl.X-5.)/8.,(Cl.Y+8.-TimeS)/8.),0.,1.));}
        const double Ang=FMath::DegreesToRadians(82.)*(1-Closed);   // 82 deg raised -> horizontal down (lowering 8 s after 5 s of lights)
        for(int32 G=0;G<X.Gates.Num()&&G<RT->Crossings[K].Gates.Num();++G) {
            auto* C=RT->Crossings[K].Gates[G];if(!C)continue;const auto& Gt=X.Gates[G];
            const FVector Dir=Gt.Down*FMath::Cos(Ang)+FVector(0,0,1)*FMath::Sin(Ang);
            C->SetWorldLocationAndRotation(Ue(Gt.Pivot),FRotationMatrix::MakeFromXZ(Ue(Dir).GetSafeNormal(),Ue(FVector(0,0,1)-Dir*Dir.Z).GetSafeNormal()).ToQuat());
            C->SetWorldScale3D(FVector(Gt.Length,1,1));
        }
        if(auto* Lm=RT->Crossings[K].Lamps) {
            const bool Phase=FMath::Frac(TimeS*1.)<.5;
            for(int32 J=0;J<X.Lamps.Num();++J) {
                Lm->UpdateInstanceTransform(J,FTransform(FQuat::Identity,Ue(X.Lamps[J]),FVector(.28)),true,false,true);
                Lm->SetCustomDataValue(J,5,Warn&&((J%2==0)==Phase)?3.f:0.f,false);
            }
            Lm->MarkRenderStateDirty();
        }
    }
    // turbines: rotor faces the wind (from-direction); omega = TSR 7 x V / R between cut-in 3 m/s and cut-out 25 m/s, rated 12 m/s
    const double FromRad=FMath::DegreesToRadians(RT->WindFromDeg);const FVector Into(FMath::Sin(FromRad),FMath::Cos(FromRad),0);   // ENU: wind from bearing
    const double Vw=RT->WindMps;
    for(int32 K=0;K<I.Turbines.Num()&&K<RT->Turbines.Num();++K) {
        const auto& W=I.Turbines[K];const auto& WC=RT->Turbines[K];if(!WC.Nacelle)continue;
        const double R=W.D/2;const double Omega=(Vw<3||Vw>25)?.02:7.*FMath::Min(Vw,12.)/R;
        const double Az=W.Phase+Omega*TimeS;
        const FVector X=Into;const FQuat Yaw=FRotationMatrix::MakeFromXZ(Ue(X).GetSafeNormal(),FVector::UpVector).ToQuat();
        WC.Nacelle->SetWorldLocationAndRotation(Ue(W.Top),Yaw);WC.Nacelle->SetWorldScale3D(FVector(W.K));
        const FVector HubE=W.Top+X*(4.6*W.K)+FVector(0,0,1.9*W.K);
        if(WC.Hub){WC.Hub->SetWorldLocationAndRotation(Ue(HubE),Yaw*FQuat(FVector::ForwardVector,-Az));WC.Hub->SetWorldScale3D(FVector(1.3*W.K));}
        if(WC.Blades) {
            WC.Blades->SetWorldLocationAndRotation(Ue(HubE+X*(.4*W.K)),Yaw*FQuat(FVector::ForwardVector,-Az));WC.Blades->SetWorldScale3D(FVector(R));
            for(int32 B=0;B<3;++B)WC.Blades->UpdateInstanceTransform(B,FTransform(FQuat(FVector::ForwardVector,-2*PI*B/3)),false,false,true);
            WC.Blades->MarkRenderStateDirty();
        }
    }
}

void TruthInfraSampleTracks(const AActor* Owner,int32 Frame,double TimeS,double NoiseSigmaM,FString& Lines) {
    FInfraRuntime* RT=InfraRuntime().Find(Owner);if(!RT||!RT->Data)return;const FTruthInfrastructure& I=*RT->Data;
    for(const auto& T:I.Trains) {
        double Sh=0,V=0;if(!ScheduleAt(I,T,TimeS,Sh,V))continue;
        const auto& P=I.Routes[T.Route];const auto& S=I.RouteS[T.Route];
        // centre of the cars actually drawn (a car is drawn only while it lies wholly on the prepared tracks), so the track
        // agrees with the rendered / labelled extent while a consist enters or leaves the scene
        double Front=-1e30,Rear=1e30,Ahead=0;
        for(const auto& Car:T.Cars){const double L=Car.Length;const double Sc=Sh-Ahead-L/2;Ahead+=L;
            if(Sc-L/2>=0&&Sc+L/2<=S.Last()){Front=FMath::Max(Front,Sc+L/2);Rear=FMath::Min(Rear,Sc-L/2);}}
        if(Front<Rear)continue;                                          // nothing of this train on the prepared tracks
        FVector Tg;const FVector C=RouteAt(P,S,(Front+Rear)/2,&Tg);const FVector Vel=Tg*V;
        FRandomStream Rng(int32(GetTypeHash(T.Id)^uint32(Frame*2654435761u)));
        auto N=[&](){const double U=FMath::Max(double(Rng.FRand()),1e-8);return FMath::Sqrt(-2*FMath::Loge(U))*FMath::Cos(2*PI*Rng.FRand())*NoiseSigmaM;};
        Lines+=FString::Printf(TEXT("%d,%.9f,%s,train,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n"),Frame,TimeS,*T.Id,C.X,C.Y,C.Z+2.,Vel.X,Vel.Y,Vel.Z,C.X+N(),C.Y+N(),C.Z+2.+N());
    }
}
