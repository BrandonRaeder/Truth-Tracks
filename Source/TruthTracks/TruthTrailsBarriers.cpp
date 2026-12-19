// MIT. Trails & barriers v1 (scene key trails_barriers_v1, tools/prepare_trails_barriers_v1.py; docs/TRAILS_BARRIERS_V1.md):
// OSM tracks / paths / footways / bridleways / cycleways / steps as narrow ribbons draped on the rendered terrain and shaded
// by M_TrailSurfaceV1 (imagery colour, CC0 scan detail, ruts, centre strip, roots, exposed rock, puddles, ragged dithered
// edges), plus fences / walls / hedges / guard rails / gates / cattle grids / steps treads / boardwalks / trail furniture as
// instanced Engine cube / cylinder pieces shaded by M_BarrierV1 (tools/author_trails_barriers_v1.py) and hedge plants
// (the CC0 shrub meshes). Ribbon binary TTR1: magic, uint32 vertices, uint32 triangles, per vertex float32 x y (ENU m) +
// uv0..uv3 (8 float32) + uint8 rgba, then uint32 indices (counter-clockwise in ENU). Optional layer: anything unusable is
// skipped with a warning; -TTNoTrails / TT_TRAILS=0 disables it (the ground classes keep drawing the imagery as before).
// TruthTrailsClear() answers "is this point on a drawn trail" for grass / shrub placement (no tufts or bushes on the tread).
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "ProceduralMeshComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/Texture.h"
#include "Dom/JsonObject.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformMisc.h"
#include "TruthInlandWaterV4.h"
#include "TruthOpaqueVegV3.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
const TCHAR* TrailMaster=TEXT("/Game/Materials/TrailsBarriersV1/M_TrailSurfaceV1.M_TrailSurfaceV1");
const TCHAR* TrailDecal=TEXT("/Game/Materials/TrailsBarriersV1/M_TrailDecalV1.M_TrailDecalV1");
const TCHAR* BarrierMaster=TEXT("/Game/Materials/TrailsBarriersV1/M_BarrierV1.M_BarrierV1");

bool TbDisabled(){return FParse::Param(FCommandLine::Get(),TEXT("TTNoTrails"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_TRAILS"))==TEXT("0");}
FString TbSha(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];SHA256(B.GetData(),B.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
double TbNum(const TSharedPtr<FJsonObject>& O,const TCHAR* K,double D){double V=D;return O&&O->TryGetNumberField(K,V)&&FMath::IsFinite(V)?V:D;}
FLinearColor TbVec(const TSharedPtr<FJsonObject>& O,const TCHAR* K,FLinearColor D) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!O||!O->TryGetArrayField(K,A)||A->Num()<3)return D;
    return FLinearColor((*A)[0]->AsNumber(),(*A)[1]->AsNumber(),(*A)[2]->AsNumber(),1.);
}
template<class T> T* TbLoad(const FString& Path){return Path.StartsWith(TEXT("/Game/"))?LoadObject<T>(nullptr,*Path):nullptr;}

struct FTbLayer {TArray<FVector> V;TArray<FVector2D> UV[4];TArray<FColor> C;TArray<int32> Tri;};

bool TbLoadLayer(const TSharedPtr<FJsonObject>& O,FTbLayer& L,FString& Error) {
    FString Rel,Hash;
    if(!O->TryGetStringField(TEXT("file"),Rel)||!O->TryGetStringField(TEXT("sha256"),Hash)||!Rel.StartsWith(TEXT("data/trails_barriers_v1/"))||
       Rel.Contains(TEXT(".."))||Rel.Contains(TEXT("\\"))||Rel.Contains(TEXT(":"))||Hash.Len()!=64){Error=TEXT("bad file record");return false;}
    const FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Rel);const int64 Size=IFileManager::Get().FileSize(*Path);
    TArray<uint8> B;
    if(Size<12||Size>512ll*1024*1024||!FFileHelper::LoadFileToArray(B,*Path)){Error=FString::Printf(TEXT("missing %s"),*Rel);return false;}
    if(TbSha(B)!=Hash.ToLower()){Error=FString::Printf(TEXT("sha256 mismatch %s"),*Rel);return false;}
    if(FMemory::Memcmp(B.GetData(),"TTR1",4)!=0){Error=TEXT("bad magic");return false;}
    uint32 NV=0,NT=0;FMemory::Memcpy(&NV,B.GetData()+4,4);FMemory::Memcpy(&NT,B.GetData()+8,4);
    if(NV==0||NV>6000000||NT>8000000||int64(B.Num())!=12+int64(NV)*44+int64(NT)*12){Error=TEXT("bad layer size");return false;}
    L.V.SetNumUninitialized(NV);L.C.SetNumUninitialized(NV);for(auto& U:L.UV)U.SetNumUninitialized(NV);
    for(uint32 I=0;I<NV;++I) {
        const uint8* P=B.GetData()+12+int64(I)*44;float F[10];FMemory::Memcpy(F,P,40);
        for(float X:F)if(!FMath::IsFinite(X)||FMath::Abs(X)>100000.f){Error=TEXT("non-finite vertex");return false;}
        L.V[I]=FVector(F[0]*100.,-F[1]*100.,0.);
        for(int32 K=0;K<4;++K)L.UV[K][I]=FVector2D(F[2+2*K],F[3+2*K]);
        L.C[I]=FColor(P[40],P[41],P[42],P[43]);
    }
    L.Tri.SetNumUninitialized(NT*3);
    for(uint32 I=0;I<NT*3;++I){uint32 K=0;FMemory::Memcpy(&K,B.GetData()+12+int64(NV)*44+int64(I)*4,4);if(K>=NV){Error=TEXT("index out of range");return false;}L.Tri[I]=int32(K);}
    return true;
}

// ---- trail clearance index (grass / shrub placement): segments hashed into 4 m cells
struct FTbSeg{FVector2D A,B;float Hw,Strip;};
struct FTbClearIndex {const FJsonObject* Key=nullptr;TArray<FTbSeg> Segs;TMap<FIntPoint,TArray<int32>> Cells;};
FTbClearIndex& ClearIndex(){static FTbClearIndex I;return I;}

const FTbClearIndex* Clearance(const TSharedPtr<FJsonObject>& Scene) {
    FTbClearIndex& I=ClearIndex();
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Scene||TbDisabled()||!Scene->TryGetObjectField(TEXT("trails_barriers_v1"),Spec))return nullptr;
    if(I.Key==Spec->Get())return &I;
    I=FTbClearIndex();I.Key=Spec->Get();
    const TArray<TSharedPtr<FJsonValue>>* Ways=nullptr;
    if(!(*Spec)->TryGetArrayField(TEXT("clearance"),Ways))return &I;
    for(const auto& WV:*Ways) {
        const auto W=WV->AsObject();if(!W)continue;
        const TArray<TSharedPtr<FJsonValue>>* P=nullptr;if(!W->TryGetArrayField(TEXT("p"),P)||P->Num()<4)continue;
        const float Hw=float(TbNum(W,TEXT("hw"),.5)),Strip=float(TbNum(W,TEXT("strip"),0.));
        for(int32 K=0;K+3<P->Num();K+=2) {
            const FVector2D A((*P)[K]->AsNumber(),(*P)[K+1]->AsNumber()),B((*P)[K+2]->AsNumber(),(*P)[K+3]->AsNumber());
            const int32 S=I.Segs.Add({A,B,Hw,Strip});
            const double R=Hw+.5;
            for(int32 X=FMath::FloorToInt((FMath::Min(A.X,B.X)-R)/4.);X<=FMath::FloorToInt((FMath::Max(A.X,B.X)+R)/4.);++X)
                for(int32 Y=FMath::FloorToInt((FMath::Min(A.Y,B.Y)-R)/4.);Y<=FMath::FloorToInt((FMath::Max(A.Y,B.Y)+R)/4.);++Y)I.Cells.FindOrAdd(FIntPoint(X,Y)).Add(S);
        }
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TRAILS_CLEARANCE segments=%d cells=%d"),I.Segs.Num(),I.Cells.Num());
    return &I;
}
}


namespace { const FJsonObject* GTreadMaskKey=nullptr; }

// Soil treads drawn by GroundClassV3 (pixel-exact, same lighting / colour pipeline as the ground): RG8 over the class grid
// extent at ~0.4 m. R = signed distance to the tread edge (t + 3.2 m) * 40, G = feather in cm (0 = no tread).
UTexture2D* TruthTrailsTreadMask(const TSharedPtr<FJsonObject>& Scene,double West,double East,double South,double North) {
    GTreadMaskKey=nullptr;
    const TSharedPtr<FJsonObject>* Spec=nullptr;const TArray<TSharedPtr<FJsonValue>>* Ways=nullptr;
    if(!Scene||TbDisabled()||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_TRAILS_GROUND"))==TEXT("0")||
       !Scene->TryGetObjectField(TEXT("trails_barriers_v1"),Spec)||!(*Spec)->TryGetArrayField(TEXT("clearance"),Ways)||!(East>West&&North>South))return nullptr;
    const double Cell=.4;
    const int32 W=FMath::Clamp(FMath::CeilToInt((East-West)/Cell),16,4096),H=FMath::Clamp(FMath::CeilToInt((North-South)/Cell),16,4096);
    const double Dx=(East-West)/W,Dy=(North-South)/H;
    TArray<uint8> Px;Px.SetNumUninitialized(W*H*2);for(int32 I=0;I<W*H;++I){Px[2*I]=255;Px[2*I+1]=0;}
    TArray<float> Best;Best.Init(3.2f,W*H);int32 Ways2=0;
    for(const auto& WV:*Ways) {
        const auto O=WV->AsObject();bool bRel=false;
        if(!O||!O->TryGetBoolField(TEXT("rel"),bRel)||!bRel)continue;
        const TArray<TSharedPtr<FJsonValue>>* P=nullptr;const TArray<TSharedPtr<FJsonValue>>* TW=nullptr;
        if(!O->TryGetArrayField(TEXT("p"),P)||!O->TryGetArrayField(TEXT("tw"),TW)||P->Num()<4||TW->Num()*2!=P->Num())continue;
        const double Fe=FMath::Clamp(TbNum(O,TEXT("fe"),.4),.05,2.5);++Ways2;
        for(int32 K=0;K+1<TW->Num();++K) {
            const FVector2D A((*P)[2*K]->AsNumber(),(*P)[2*K+1]->AsNumber()),B((*P)[2*K+2]->AsNumber(),(*P)[2*K+3]->AsNumber());
            const double Ha=(*TW)[K]->AsNumber(),Hb=(*TW)[K+1]->AsNumber(),R=FMath::Max(Ha,Hb)+Fe+.6;
            const int32 X0=FMath::Max(0,FMath::FloorToInt((FMath::Min(A.X,B.X)-R-West)/Dx)),X1=FMath::Min(W-1,FMath::CeilToInt((FMath::Max(A.X,B.X)+R-West)/Dx));
            const int32 Y0=FMath::Max(0,FMath::FloorToInt((North-FMath::Max(A.Y,B.Y)-R)/Dy)),Y1=FMath::Min(H-1,FMath::CeilToInt((North-FMath::Min(A.Y,B.Y)+R)/Dy));
            const FVector2D D=B-A;const double L2=D.SizeSquared();
            for(int32 Y=Y0;Y<=Y1;++Y)for(int32 X=X0;X<=X1;++X) {
                const FVector2D Q(West+(X+.5)*Dx,North-(Y+.5)*Dy);
                const double T=L2>1e-9?FMath::Clamp(FVector2D::DotProduct(Q-A,D)/L2,0.,1.):0.;
                const double Tv=FVector2D::Distance(Q,A+D*T)-(Ha+(Hb-Ha)*T);
                const int32 I=Y*W+X;
                if(Tv<Best[I]){Best[I]=float(Tv);Px[2*I]=uint8(FMath::Clamp(FMath::RoundToInt((Tv+3.2)*40.),0,255));Px[2*I+1]=uint8(FMath::Clamp(FMath::RoundToInt(Fe*100.),1,255));}
            }
        }
    }
    if(!Ways2)return nullptr;
    UTexture2D* T=UTexture2D::CreateTransient(W,H,PF_R8G8,NAME_None,TConstArrayView64<uint8>(Px.GetData(),Px.Num()));
    if(!T)return nullptr;
    T->SRGB=false;T->Filter=TF_Bilinear;T->AddressX=TA_Clamp;T->AddressY=TA_Clamp;T->UpdateResource();
    const TSharedPtr<FJsonObject>* Key=nullptr;Scene->TryGetObjectField(TEXT("trails_barriers_v1"),Key);GTreadMaskKey=Key?Key->Get():nullptr;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TRAILS_TREAD_MASK %dx%d cell=%.2fm ways=%d"),W,H,Dx,Ways2);
    return T;
}

// Point (UE cm) on a drawn trail tread (within half width + MarginCm, outside a grassy centre strip)?
bool TruthTrailsClear(const TSharedPtr<FJsonObject>& Scene,double XCm,double YCm,double MarginCm) {
    const FTbClearIndex* I=Clearance(Scene);
    if(!I||I->Segs.IsEmpty())return false;
    const FVector2D Q(XCm*.01,-YCm*.01);
    const TArray<int32>* Cell=I->Cells.Find(FIntPoint(FMath::FloorToInt(Q.X/4.),FMath::FloorToInt(Q.Y/4.)));
    if(!Cell)return false;
    for(int32 S:*Cell) {
        const FTbSeg& G=I->Segs[S];const FVector2D D=G.B-G.A;const double L2=D.SizeSquared();
        const double T=L2>1e-9?FMath::Clamp(FVector2D::DotProduct(Q-G.A,D)/L2,0.,1.):0.;
        const double Dist=FVector2D::Distance(Q,G.A+D*T);
        if(Dist<=G.Hw+MarginCm*.01&&Dist>=G.Strip)return true;
    }
    return false;
}

// Grass placement mask (row 0 = north edge of [West, East] x [South, North] metres): zero on trail treads.
int32 TruthTrailsClearMask(const TSharedPtr<FJsonObject>& Scene,TArray<uint8>& Mask,int32 W,int32 H,double West,double East,double South,double North) {
    const FTbClearIndex* I=Clearance(Scene);
    if(!I||I->Segs.IsEmpty()||W<=0||H<=0||Mask.Num()!=W*H)return 0;
    int32 Cleared=0;const double Dx=(East-West)/W,Dy=(North-South)/H;
    for(const FTbSeg& G:I->Segs) {
        const double R=G.Hw;
        const int32 X0=FMath::Max(0,FMath::FloorToInt((FMath::Min(G.A.X,G.B.X)-R-West)/Dx)),X1=FMath::Min(W-1,FMath::CeilToInt((FMath::Max(G.A.X,G.B.X)+R-West)/Dx));
        const int32 Y0=FMath::Max(0,FMath::FloorToInt((North-FMath::Max(G.A.Y,G.B.Y)-R)/Dy)),Y1=FMath::Min(H-1,FMath::CeilToInt((North-FMath::Min(G.A.Y,G.B.Y)+R)/Dy));
        const FVector2D D=G.B-G.A;const double L2=D.SizeSquared();
        for(int32 Y=Y0;Y<=Y1;++Y)for(int32 X=X0;X<=X1;++X) {
            const FVector2D Q(West+(X+.5)*Dx,North-(Y+.5)*Dy);
            const double T=L2>1e-9?FMath::Clamp(FVector2D::DotProduct(Q-G.A,D)/L2,0.,1.):0.;
            const double Dist=FVector2D::Distance(Q,G.A+D*T);
            if(Dist>R||Dist<G.Strip)continue;
            uint8& M=Mask[Y*W+X];
            // full clearance on the tread, a soft verge over the outer 30 %
            const uint8 Keep=uint8(FMath::Clamp((Dist-R*.7)/(R*.3),0.,1.)*M);
            if(Keep<M){M=Keep;++Cleared;}
        }
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TRAILS_GRASS_CLEARED pixels=%d"),Cleared);
    return Cleared;
}

TArray<UActorComponent*> TruthBuildTrailsBarriers(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,UMaterialInstanceDynamic* Ground,TFunctionRef<double(double,double)> Height) {
    TArray<UActorComponent*> Result;
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("trails_barriers_v1"),Spec))return Result;
    if(TbDisabled()){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1 disabled"));return Result;}
    const double OffsetCm=FMath::Clamp(TbNum(*Spec,TEXT("offset_m"),.03),0.,.2)*100.;
    // diagnostics: TT_TRAILS_OFFSET_CM overrides the drape offset, TT_TRAILS_EDGE=hard renders binary edges (no dithered fade)
    const FString OffEnv=FPlatformMisc::GetEnvironmentVariable(TEXT("TT_TRAILS_OFFSET_CM"));
    const double DrapeCm=OffEnv.IsEmpty()?OffsetCm:FMath::Clamp(FCString::Atod(*OffEnv),0.,20.);
    const bool bHardEdge=FPlatformMisc::GetEnvironmentVariable(TEXT("TT_TRAILS_EDGE"))==TEXT("hard");
    // ---------------- ribbons
    int64 Tris=0;int32 Components=0;
    UMaterialInterface* Master=LoadObject<UMaterialInterface>(nullptr,TrailMaster);
    UMaterialInterface* DecalMaster=FPlatformMisc::GetEnvironmentVariable(TEXT("TT_TRAILS_DECAL"))==TEXT("0")?nullptr:LoadObject<UMaterialInterface>(nullptr,TrailDecal);
    if(Master&&!DecalMaster)UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1_NO_DECAL soft margin off (M_TrailDecalV1 missing or TT_TRAILS_DECAL=0)"));
    // weather v2 (TruthWeather.cpp parses the same switches): wetness darkens treads, puddles collect in ruts / trail lows
    double WxWet=0,WxPuddles=0;FParse::Value(FCommandLine::Get(),TEXT("TTWxWet="),WxWet);FParse::Value(FCommandLine::Get(),TEXT("TTWxPuddles="),WxPuddles);
    const TArray<TSharedPtr<FJsonValue>>* Layers=nullptr;
    if(!Master)UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1_FALLBACK trail material missing (tools/run_author_trails_barriers_v1.py)"));
    UTexture* Image=nullptr;FLinearColor ImageOrigin(0,0,0,0),ImageSize(100000,100000,1,1);
    if(Ground) {
        Ground->GetTextureParameterValue(FMaterialParameterInfo(TEXT("TerrainTexture")),Image);
        Ground->GetVectorParameterValue(FMaterialParameterInfo(TEXT("ImageOrigin")),ImageOrigin);
        Ground->GetVectorParameterValue(FMaterialParameterInfo(TEXT("ImageSize")),ImageSize);
    }
    if(Master&&(*Spec)->TryGetArrayField(TEXT("layers"),Layers)&&Layers->Num()<=64) {
        int32 LayerIndex=0;
        for(const auto& Value:*Layers) {
            const TSharedPtr<FJsonObject> O=Value->AsObject();if(!O)continue;
            FString Name,Label=TEXT("path");O->TryGetStringField(TEXT("name"),Name);O->TryGetStringField(TEXT("label"),Label);
            FTbLayer L;FString Error;
            if(!TbLoadLayer(O,L,Error)){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1_FALLBACK %s: %s (layer skipped)"),*Name,*Error);continue;}
            bool bRelLayer=false;O->TryGetBoolField(TEXT("relative"),bRelLayer);
            const bool bGroundTread=bRelLayer&&GTreadMaskKey==Spec->Get();   // drawn pixel-exact by GroundClassV3 (TreadMask): no decal
            const double Off=DrapeCm+.1*(LayerIndex++%6);     // crossing layers never share a depth (v3: 0.6 cm drape: no parallax lip)
            for(FVector& P:L.V)P.Z=Height(P.X,P.Y)+Off;
            TArray<double> Lift;Lift.Init(0.,L.V.Num());
            for(int32 I=0;I+2<L.Tri.Num();I+=3) {
                const int32 A=L.Tri[I],B=L.Tri[I+1],C=L.Tri[I+2];
                const FVector Pa=L.V[A],Pb=L.V[B],Pc=L.V[C];
                const FVector Samples[4]={(Pa+Pb+Pc)/3.,(Pa+Pb)/2.,(Pb+Pc)/2.,(Pc+Pa)/2.};
                double Need=0;for(const FVector& S:Samples)Need=FMath::Max(Need,Height(S.X,S.Y)+Off-S.Z);
                if(Need>0){Lift[A]=FMath::Max(Lift[A],Need);Lift[B]=FMath::Max(Lift[B],Need);Lift[C]=FMath::Max(Lift[C],Need);}
            }
            for(int32 I=0;I<L.V.Num();++I)L.V[I].Z+=FMath::Min(Lift[I],40.);
            truthinland4::DropTrianglesOnWater(L.V,L.Tri);
            if(L.Tri.IsEmpty())continue;
            TArray<FVector> N;N.Init(FVector::ZeroVector,L.V.Num());
            for(int32 I=0;I+2<L.Tri.Num();I+=3) {
                const int32 A=L.Tri[I],B=L.Tri[I+1],C=L.Tri[I+2];
                const FVector Normal=FVector::CrossProduct(L.V[C]-L.V[A],L.V[B]-L.V[A]);
                N[A]+=Normal;N[B]+=Normal;N[C]+=Normal;
            }
            for(FVector& X:N)X=X.GetSafeNormal(1e-8,FVector::UpVector);
            auto* M=UMaterialInstanceDynamic::Create(Master,Owner);
            const TSharedPtr<FJsonObject>* MatSpec=nullptr;TSharedPtr<FJsonObject> S=O->TryGetObjectField(TEXT("material"),MatSpec)?*MatSpec:MakeShared<FJsonObject>();
            FString Scan=TEXT("brown_mud_dry"),Rock=TEXT("rocks_ground_09");S->TryGetStringField(TEXT("scan"),Scan);S->TryGetStringField(TEXT("rock_scan"),Rock);
            auto SetTex=[&](const TCHAR* Param,const FString& Id,const TCHAR* Kind){
                const FString T=FString::Printf(TEXT("T_%s_%s"),*Id,Kind);
                if(UTexture* X=LoadObject<UTexture>(nullptr,*FString::Printf(TEXT("/Game/Materials/SurfacesV3/%s.%s"),*T,*T)))M->SetTextureParameterValue(Param,X);
                else UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1_TEXTURE_MISSING %s"),*T);};
            SetTex(TEXT("BaseTex"),Scan,TEXT("color"));SetTex(TEXT("NormalTex"),Scan,TEXT("normal"));SetTex(TEXT("RoughTex"),Scan,TEXT("roughness"));
            SetTex(TEXT("RockTex"),Rock,TEXT("color"));SetTex(TEXT("RockNTex"),Rock,TEXT("normal"));
            M->SetScalarParameterValue(TEXT("TileM"),TbNum(S,TEXT("tile_m"),2.));M->SetScalarParameterValue(TEXT("RockTileM"),TbNum(S,TEXT("rock_tile_m"),2.));
            M->SetScalarParameterValue(TEXT("HueKeep"),TbNum(S,TEXT("hue_keep"),.15));
            M->SetVectorParameterValue(TEXT("ScanMean"),TbVec(S,TEXT("scan_mean"),FLinearColor(.2f,.2f,.2f)));
            M->SetVectorParameterValue(TEXT("RockMean"),TbVec(S,TEXT("rock_mean"),FLinearColor(.2f,.2f,.2f)));
            M->SetVectorParameterValue(TEXT("RockAlb"),TbVec(S,TEXT("rock_albedo"),FLinearColor(.22f,.21f,.19f)));
            if(Image){M->SetTextureParameterValue(TEXT("TerrainTexture"),Image);M->SetVectorParameterValue(TEXT("ImageOrigin"),ImageOrigin);M->SetVectorParameterValue(TEXT("ImageSize"),ImageSize);}
            M->SetScalarParameterValue(TEXT("PhotoStrength"),Image?1.f:0.f);M->SetScalarParameterValue(TEXT("EdgeHard"),bHardEdge?1.f:0.f);
            M->SetScalarParameterValue(TEXT("DebugFlat"),FPlatformMisc::GetEnvironmentVariable(TEXT("TT_TRAILS_FLAT"))==TEXT("1")?1.f:0.f);
            M->SetScalarParameterValue(TEXT("WxWet"),float(FMath::Clamp(WxWet,0.,1.)));M->SetScalarParameterValue(TEXT("WxPuddles"),float(FMath::Clamp(WxPuddles,0.,1.)));
            UMaterialInstanceDynamic* MD=nullptr;
            if(DecalMaster&&!bGroundTread){MD=UMaterialInstanceDynamic::Create(DecalMaster,Owner);MD->CopyParameterOverrides(M);}
            if(bGroundTread){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TRAILS_LAYER %s drawn by the ground (TreadMask)"),*Name);Tris+=L.Tri.Num()/3;continue;}
            TMap<FIntPoint,TArray<int32>> Groups;
            for(int32 I=0;I+2<L.Tri.Num();I+=3){const FVector P=(L.V[L.Tri[I]]+L.V[L.Tri[I+1]]+L.V[L.Tri[I+2]])/3;Groups.FindOrAdd(FIntPoint(FMath::FloorToInt(P.X/6400.),FMath::FloorToInt(P.Y/6400.))).Add(I);}
            TArray<FIntPoint> Keys;Groups.GetKeys(Keys);Keys.Sort([](const FIntPoint& A,const FIntPoint& B){return A.X==B.X?A.Y<B.Y:A.X<B.X;});
            for(const FIntPoint& Key:Keys) {
                TMap<int32,int32> Remap;TArray<FVector> PV,PN;TArray<FVector2D> PU[4];TArray<FColor> PC;TArray<int32> PT;TArray<FProcMeshTangent> PB;
                for(int32 Start:Groups[Key])for(int32 J=0;J<3;++J) {
                    const int32 Old=L.Tri[Start+J];
                    if(const int32* Found=Remap.Find(Old)){PT.Add(*Found);continue;}
                    const int32 New=PV.Num();Remap.Add(Old,New);PT.Add(New);PV.Add(L.V[Old]);PN.Add(N[Old]);PC.Add(L.C[Old]);
                    for(int32 K=0;K<4;++K)PU[K].Add(L.UV[K][Old]);
                    PB.Add(FProcMeshTangent(FVector::CrossProduct(FVector::RightVector,N[Old]).GetSafeNormal(1e-8,FVector::ForwardVector),false));
                }
                const bool bCore=!MD||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_TRAILS_CORE"))==TEXT("1");   // v3: decal only (labels from tread geometry)
                if(bCore){
                auto* C=NewObject<UProceduralMeshComponent>(Owner);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Static);
                C->bUseAsyncCooking=true;C->ComponentTags.Add(FName(*(TEXT("tt_label:")+Label)));C->ComponentTags.Add(TEXT("TruthTracksTrails"));
                C->RegisterComponent();
                C->CreateMeshSection(0,PV,PT,PN,PU[0],PU[1],PU[2],PU[3],PC,PB,false);
                C->SetMaterial(0,M);C->SetCastShadow(false);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
                C->bReceivesDecals=false;                       // the tread core keeps its own surface; the soft decal lands on the ground
                Result.Add(C);++Components;
                }
                if(MD) {   // soft margin: same strip as a DBuffer mesh decal (no depth write: no Lumen / AO step at the edge)
                    auto* E=NewObject<UProceduralMeshComponent>(Owner);E->SetupAttachment(Root);E->SetMobility(EComponentMobility::Static);
                    E->bUseAsyncCooking=true;E->ComponentTags.Add(FName(*(TEXT("tt_label:")+Label)));E->ComponentTags.Add(TEXT("TruthTracksTrailsDecal"));
                    E->RegisterComponent();
                    E->CreateMeshSection(0,PV,PT,PN,PU[0],PU[1],PU[2],PU[3],PC,PB,false);
                    E->SetMaterial(0,MD);E->SetCastShadow(false);E->SetCollisionEnabled(ECollisionEnabled::NoCollision);
                    E->TranslucencySortPriority=1;
                    Result.Add(E);++Components;
                }
            }
            Tris+=L.Tri.Num()/3;
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TRAILS_LAYER %s label=%s triangles=%d"),*Name,*Label,L.Tri.Num()/3);
        }
    }
    // ---------------- instanced pieces (barriers, treads, boardwalks, furniture, hedges)
    int32 Instances=0,Skipped=0,GroupCount=0;
    const TSharedPtr<FJsonObject>* GroupsObj=nullptr;
    UMaterialInterface* BarrierBase=LoadObject<UMaterialInterface>(nullptr,BarrierMaster);
    if((*Spec)->TryGetObjectField(TEXT("groups"),GroupsObj)) {
        UStaticMesh* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
        UStaticMesh* Cylinder=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
        TArray<UStaticMesh*> Shrubs;
        for(int32 I=0;I<8;++I){const FString P=FString::Printf(TEXT("/Game/Vegetation/Meshes/SM_shrub_%02d_%c.SM_shrub_%02d_%c"),I<4?2:4,TCHAR('a'+I%4),I<4?2:4,TCHAR('a'+I%4));
            if(UStaticMesh* M=LoadObject<UStaticMesh>(nullptr,*P))Shrubs.Add(M);}
        for(const auto& KV:(*GroupsObj)->Values) {
            const TSharedPtr<FJsonObject> G=KV.Value->AsObject();if(!G)continue;
            FString Shape,MeshKind,Label=TEXT("fence_wall");G->TryGetStringField(TEXT("shape"),Shape);G->TryGetStringField(TEXT("mesh"),MeshKind);G->TryGetStringField(TEXT("label"),Label);
            const TArray<TSharedPtr<FJsonValue>>* PA=nullptr;if(!G->TryGetArrayField(TEXT("pieces"),PA)||PA->Num()%10)continue;
            const bool bLevel=G->HasField(TEXT("level"))&&G->GetBoolField(TEXT("level"));
            const bool bStepped=G->HasField(TEXT("stepped"))&&G->GetBoolField(TEXT("stepped"));   // masonry / board panels: level courses on slopes
            bool bShadow=true;G->TryGetBoolField(TEXT("shadow"),bShadow);
            const double CullM=TbNum(G,TEXT("cull_m"),600.);
            if(Shape==TEXT("shrub")) {
                if(Shrubs.IsEmpty()){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1_FALLBACK hedge meshes missing"));continue;}
                TArray<UHierarchicalInstancedStaticMeshComponent*> HC;HC.Init(nullptr,Shrubs.Num());
                for(int32 I=0;I+9<PA->Num();I+=10) {
                    auto F=[&](int32 K){return (*PA)[I+K]->AsNumber();};
                    const int32 Var=FMath::Clamp(int32(F(7)*Shrubs.Num()),0,Shrubs.Num()-1);UStaticMesh* Legacy=Shrubs[Var];
                    if(!HC[Var]) {
                        UStaticMesh* Render=TruthOpaqueVegV3::RenderMesh(Scene,Legacy);
                        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);C->SetStaticMesh(Render);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Static);
                        if(UMaterialInterface* Mat=Render->GetMaterial(0)){auto* D=UMaterialInstanceDynamic::Create(Mat,Owner);D->SetScalarParameterValue(TEXT("ShrubWindStrength"),0.f);C->SetMaterial(0,D);}
                        C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->NumCustomDataFloats=3;C->InstanceEndCullDistance=int32(CullM*100);
                        C->bAutoRebuildTreeOnInstanceChanges=false;C->ComponentTags.Add(FName(*(TEXT("tt_label:")+Label)));C->RegisterComponent();HC[Var]=C;Result.Add(C);++GroupCount;
                    }
                    const FBoxSphereBounds B=Legacy->GetBounds();
                    const double X=F(0)*100,Y=-F(1)*100,Gz=Height(X,Y);
                    if(truthinland4::Submerged(X,Y,Gz)){++Skipped;continue;}
                    const double Sz=F(5)*100/FMath::Max(1.,B.BoxExtent.Z*2),Sxy=F(6)*100/FMath::Max(1.,2*FMath::Max(B.BoxExtent.X,B.BoxExtent.Y));
                    const double Yaw=FMath::RadiansToDegrees(FMath::Atan2(-(F(3)-F(1)),F(2)-F(0)));
                    const double MinZ=B.Origin.Z-B.BoxExtent.Z;
                    const int32 Idx=HC[Var]->AddInstance(FTransform(FRotator(0,Yaw+F(7)*997.,0),FVector(X,Y,Gz-4-MinZ*Sz),FVector(Sxy,Sxy,Sz)),false);
                    HC[Var]->SetCustomDataValue(Idx,0,float(F(8)),false);HC[Var]->SetCustomDataValue(Idx,1,float(F(5)*100),false);HC[Var]->SetCustomDataValue(Idx,2,float(Gz-4),false);
                    ++Instances;
                }
                for(auto* C:HC)if(C){C->bAutoRebuildTreeOnInstanceChanges=true;C->BuildTreeIfOutdated(false,true);}
                continue;
            }
            UStaticMesh* Mesh=MeshKind==TEXT("cylinder")?Cylinder:Cube;
            if(!Mesh||!BarrierBase){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1_FALLBACK %s: mesh / M_BarrierV1 missing"),*KV.Key);continue;}
            auto* M=UMaterialInstanceDynamic::Create(BarrierBase,Owner);
            M->SetScalarParameterValue(TEXT("Kind"),TbNum(G,TEXT("kind"),0.));M->SetScalarParameterValue(TEXT("Pitch"),TbNum(G,TEXT("pitch"),.06));
            M->SetScalarParameterValue(TEXT("BarW"),TbNum(G,TEXT("bar"),.004));
            M->SetScalarParameterValue(TEXT("Rot90"),G->HasField(TEXT("rot90"))&&G->GetBoolField(TEXT("rot90"))?1.f:0.f);
            M->SetScalarParameterValue(TEXT("RoughP"),TbNum(G,TEXT("rough"),.55));
            const TSharedPtr<FJsonObject>* ScanObj=nullptr;bool bScan=false;
            if(G->TryGetObjectField(TEXT("scan"),ScanObj)) {
                FString Cp,Np,Rp;(*ScanObj)->TryGetStringField(TEXT("color"),Cp);(*ScanObj)->TryGetStringField(TEXT("normal"),Np);(*ScanObj)->TryGetStringField(TEXT("roughness"),Rp);
                UTexture* Ct=TbLoad<UTexture>(Cp);UTexture* Nt=TbLoad<UTexture>(Np);UTexture* Rt=TbLoad<UTexture>(Rp);
                if(Ct&&Nt&&Rt) {
                    M->SetTextureParameterValue(TEXT("BaseTex"),Ct);M->SetTextureParameterValue(TEXT("NormalTex"),Nt);M->SetTextureParameterValue(TEXT("RoughTex"),Rt);
                    M->SetScalarParameterValue(TEXT("TileM"),TbNum(*ScanObj,TEXT("tile_m"),2.));M->SetVectorParameterValue(TEXT("ScanMean"),TbVec(*ScanObj,TEXT("scan_mean"),FLinearColor(.2f,.2f,.2f)));
                    bScan=true;
                } else UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1_TEXTURE_MISSING %s"),*Cp);
            }
            M->SetScalarParameterValue(TEXT("HasScan"),bScan?1.f:0.f);
            auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);C->SetStaticMesh(Mesh);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Static);
            C->SetMaterial(0,M);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCastShadow(bShadow);C->SetCanEverAffectNavigation(false);
            C->NumCustomDataFloats=6;C->InstanceStartCullDistance=0;C->InstanceEndCullDistance=int32(CullM*100);C->bAutoRebuildTreeOnInstanceChanges=false;
            C->ComponentTags.Add(FName(*(TEXT("tt_label:")+Label)));C->ComponentTags.Add(TEXT("TruthTracksBarriers"));C->RegisterComponent();
            Result.Add(C);++GroupCount;
            const FVector Ext=Mesh->GetBounds().BoxExtent*2;             // 100 cm Engine shapes
            TArray<FTransform> X;TArray<float> D;X.Reserve(PA->Num()/10);D.Reserve(PA->Num()/10*6);
            for(int32 I=0;I+9<PA->Num();I+=10) {
                auto F=[&](int32 K){return (*PA)[I+K]->AsNumber();};
                const FVector2D A(F(0)*100,-F(1)*100),B(F(2)*100,-F(3)*100);
                const double Z0=F(4)*100,Hc=FMath::Max(F(5)*100,.1),Tc=FMath::Max(F(6)*100,.1);
                const float Rgb[3]={float(F(7)),float(F(8)),float(F(9))};
                FTransform T;FVector Size;
                if(Shape==TEXT("post")) {
                    const double Ga=Height(A.X,A.Y);
                    if(truthinland4::Submerged(A.X,A.Y,Ga)&&Label!=TEXT("path")){++Skipped;continue;}
                    const FVector2D Dir=(B-A).GetSafeNormal();
                    T=FTransform(FRotator(0,FMath::RadiansToDegrees(FMath::Atan2(Dir.Y,Dir.X)),0),FVector(A.X,A.Y,Ga+Z0+Hc*.5),FVector(Tc/Ext.X,Tc/Ext.Y,Hc/Ext.Z));
                    Size=FVector(Tc,Tc,Hc)*.01;
                } else {
                    const FVector2D Mid=(A+B)*.5;
                    double Ga=Height(A.X,A.Y),Gb=Height(B.X,B.Y);
                    if(bLevel){Ga=Gb=Height(Mid.X,Mid.Y);}
                    if(truthinland4::Submerged(Mid.X,Mid.Y,Height(Mid.X,Mid.Y))&&Label!=TEXT("path")){++Skipped;continue;}
                    const FVector Pa(A.X,A.Y,Ga+Z0),Pb(B.X,B.Y,Gb+Z0);const FVector Ax=Pb-Pa;const double Len=Ax.Size();
                    if(Len<.5){++Skipped;continue;}
                    if(Shape==TEXT("rod")) {
                        if(MeshKind==TEXT("cylinder")) {
                            T=FTransform(FQuat::FindBetweenNormals(FVector::UpVector,Ax/Len),(Pa+Pb)*.5,FVector(Tc/Ext.X,Tc/Ext.Y,Len/Ext.Z));
                            Size=FVector(Tc,Tc,Len)*.01;
                        } else {
                            const FRotator R=(Ax/Len).Rotation();
                            T=FTransform(R,(Pa+Pb)*.5,FVector(Len/Ext.X,Tc/Ext.Y,Hc/Ext.Z));Size=FVector(Len,Tc,Hc)*.01;
                        }
                    } else if(bStepped) {                                        // level box: bottom at the lower end, top at the mid ground
                        const double Gm=(Ga+Gb)*.5,Bot=FMath::Min(Ga,Gb)+Z0,Top=Gm+Z0+Hc,Hs=FMath::Max(Top-Bot,1.);
                        const FVector2D D2=B-A;const double L2=D2.Size();
                        T=FTransform(FRotator(0,FMath::RadiansToDegrees(FMath::Atan2(D2.Y,D2.X)),0),FVector((A.X+B.X)*.5,(A.Y+B.Y)*.5,Bot+Hs*.5),FVector((L2+Tc*.15)/Ext.X,Tc/Ext.Y,Hs/Ext.Z));
                        Size=FVector(L2,Tc,Hs)*.01;
                    } else {                                                     // box: bottom edge A->B, height up
                        const FRotator R=(Ax/Len).Rotation();
                        const FVector Up=FRotationMatrix(R).GetUnitAxis(EAxis::Z);
                        T=FTransform(R,(Pa+Pb)*.5+Up*Hc*.5,FVector(Len/Ext.X,Tc/Ext.Y,Hc/Ext.Z));Size=FVector(Len,Tc,Hc)*.01;
                    }
                }
                X.Add(T);D.Append({Rgb[0],Rgb[1],Rgb[2],float(Size.X),float(Size.Y),float(Size.Z)});
            }
            if(!X.IsEmpty()){C->AddInstances(X,false,false,false);static_cast<UInstancedStaticMeshComponent*>(C)->SetCustomData(0,X.Num()-1,D,false);Instances+=X.Num();}
            C->bAutoRebuildTreeOnInstanceChanges=true;C->BuildTreeIfOutdated(false,true);
        }
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TRAILS_BARRIERS_V1 ribbon_components=%d ribbon_triangles=%lld piece_groups=%d instances=%d skipped=%d"),
           Components,Tris,GroupCount,Instances,Skipped);
    return Result;
}
