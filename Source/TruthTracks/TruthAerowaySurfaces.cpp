// MIT. Aeroway surfaces v1 (scene key aeroway_surfaces_v1, tools/prepare_aeroway_surfaces_v1.py): airfield pavement
// layers (runways, taxiways, aprons) draped on the rendered terrain and shaded by M_AerowaySurfaceV1
// (tools/author_aeroway_surfaces_v1.py: imagery colour, CC0 scan detail, slab joints, tyre rubber, painted markings).
// Layer binary TAS1: magic, uint32 vertices, uint32 triangles, per vertex float32 x y (ENU m) + uv0..uv3 (8 float32) +
// uint8 rgba, then uint32 indices (counter-clockwise in ENU). Optional layer: anything unusable is skipped with a warning
// (the ground classes keep drawing the airfield as before); -TTNoAeroway / TT_AEROWAY=0 disables it.
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "ProceduralMeshComponent.h"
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
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
const TCHAR* AerowayMaster=TEXT("/Game/Materials/AerowayV1/M_AerowaySurfaceV1.M_AerowaySurfaceV1");

FString AwSha(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];SHA256(B.GetData(),B.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
double AwNum(const TSharedPtr<FJsonObject>& O,const TCHAR* K,double D){double V=D;return O&&O->TryGetNumberField(K,V)&&FMath::IsFinite(V)?V:D;}
FLinearColor AwVec(const TSharedPtr<FJsonObject>& O,const TCHAR* K,FLinearColor D) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!O||!O->TryGetArrayField(K,A)||A->Num()<2)return D;
    return FLinearColor((*A)[0]->AsNumber(),(*A)[1]->AsNumber(),A->Num()>2?(*A)[2]->AsNumber():0.,A->Num()>3?(*A)[3]->AsNumber():1.);
}

struct FAwLayer {
    TArray<FVector> V;TArray<FVector2D> UV[4];TArray<FColor> C;TArray<int32> Tri;
};

bool AwLoad(const TSharedPtr<FJsonObject>& O,FAwLayer& L,FString& Error) {
    FString Rel,Hash;
    if(!O->TryGetStringField(TEXT("file"),Rel)||!O->TryGetStringField(TEXT("sha256"),Hash)||!Rel.StartsWith(TEXT("data/aeroway_surfaces_v1/"))||
       Rel.Contains(TEXT(".."))||Rel.Contains(TEXT("\\"))||Rel.Contains(TEXT(":"))||Hash.Len()!=64){Error=TEXT("bad file record");return false;}
    const FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Rel);const int64 Size=IFileManager::Get().FileSize(*Path);
    TArray<uint8> B;
    if(Size<12||Size>512ll*1024*1024||!FFileHelper::LoadFileToArray(B,*Path)){Error=FString::Printf(TEXT("missing %s"),*Rel);return false;}
    if(AwSha(B)!=Hash.ToLower()){Error=FString::Printf(TEXT("sha256 mismatch %s"),*Rel);return false;}
    if(FMemory::Memcmp(B.GetData(),"TAS1",4)!=0){Error=TEXT("bad magic");return false;}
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
}

TArray<UActorComponent*> TruthBuildAerowaySurfaces(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,UMaterialInstanceDynamic* Ground,TFunctionRef<double(double,double)> Height) {
    TArray<UActorComponent*> Result;
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("aeroway_surfaces_v1"),Spec))return Result;
    if(FParse::Param(FCommandLine::Get(),TEXT("TTNoAeroway"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_AEROWAY"))==TEXT("0")){
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_AEROWAY_SURFACES_V1 disabled"));return Result;}
    UMaterialInterface* Master=LoadObject<UMaterialInterface>(nullptr,AerowayMaster);
    if(!Master){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_AEROWAY_SURFACES_V1_FALLBACK material missing (tools/run_author_aeroway_surfaces_v1.py)"));return Result;}
    const TArray<TSharedPtr<FJsonValue>>* Layers=nullptr;
    if(!(*Spec)->TryGetArrayField(TEXT("layers"),Layers)||Layers->Num()>64){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_AEROWAY_SURFACES_V1_FALLBACK layers"));return Result;}
    const double OffsetCm=FMath::Clamp(AwNum(*Spec,TEXT("offset_m"),.025),0.,.2)*100.;
    // photo detail far away: the scene imagery bound on the runtime ground material (same texture, same extent)
    UTexture* Image=nullptr;FLinearColor ImageOrigin(0,0,0,0),ImageSize(100000,100000,1,1);
    if(Ground) {
        Ground->GetTextureParameterValue(FMaterialParameterInfo(TEXT("TerrainTexture")),Image);
        Ground->GetVectorParameterValue(FMaterialParameterInfo(TEXT("ImageOrigin")),ImageOrigin);
        Ground->GetVectorParameterValue(FMaterialParameterInfo(TEXT("ImageSize")),ImageSize);
    }
    int64 Total=0;int32 Components=0;
    for(const auto& Value:*Layers) {
        const TSharedPtr<FJsonObject> O=Value->AsObject();if(!O)continue;
        FString Name;O->TryGetStringField(TEXT("name"),Name);
        FAwLayer L;FString Error;
        if(!AwLoad(O,L,Error)){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_AEROWAY_SURFACES_V1_FALLBACK %s: %s (layer skipped)"),*Name,*Error);continue;}
        // drape on the rendered terrain; lift triangles whose interior the terrain would poke through (centroid, edge midpoints)
        for(FVector& P:L.V)P.Z=Height(P.X,P.Y)+OffsetCm;
        TArray<double> Lift;Lift.Init(0.,L.V.Num());
        for(int32 I=0;I+2<L.Tri.Num();I+=3) {
            const int32 A=L.Tri[I],B=L.Tri[I+1],C=L.Tri[I+2];
            const FVector Pa=L.V[A],Pb=L.V[B],Pc=L.V[C];
            const FVector Samples[4]={(Pa+Pb+Pc)/3.,(Pa+Pb)/2.,(Pb+Pc)/2.,(Pc+Pa)/2.};
            double Need=0;for(const FVector& S:Samples)Need=FMath::Max(Need,Height(S.X,S.Y)+OffsetCm-S.Z);
            if(Need>0){Lift[A]=FMath::Max(Lift[A],Need);Lift[B]=FMath::Max(Lift[B],Need);Lift[C]=FMath::Max(Lift[C],Need);}
        }
        for(int32 I=0;I<L.V.Num();++I)L.V[I].Z+=FMath::Min(Lift[I],50.);
        truthinland4::DropTrianglesOnWater(L.V,L.Tri);
        if(L.Tri.IsEmpty())continue;
        TArray<FVector> N;N.Init(FVector::ZeroVector,L.V.Num());
        for(int32 I=0;I+2<L.Tri.Num();I+=3) {
            const int32 A=L.Tri[I],B=L.Tri[I+1],C=L.Tri[I+2];
            const FVector Normal=FVector::CrossProduct(L.V[C]-L.V[A],L.V[B]-L.V[A]);   // UE front face (mirrored ENU)
            N[A]+=Normal;N[B]+=Normal;N[C]+=Normal;
        }
        for(FVector& X:N)X=X.GetSafeNormal(1e-8,FVector::UpVector);
        // material instance per layer (one per runway: its frame lives in full-precision parameters)
        auto* M=UMaterialInstanceDynamic::Create(Master,Owner);
        const TSharedPtr<FJsonObject>* MatSpec=nullptr;TSharedPtr<FJsonObject> S=O->TryGetObjectField(TEXT("material"),MatSpec)?*MatSpec:MakeShared<FJsonObject>();
        FString Scan=TEXT("concrete_floor_03");S->TryGetStringField(TEXT("scan"),Scan);
        for(const TPair<const TCHAR*,const TCHAR*>& Tex:{TPair<const TCHAR*,const TCHAR*>(TEXT("BaseTex"),TEXT("color")),TPair<const TCHAR*,const TCHAR*>(TEXT("NormalTex"),TEXT("normal")),TPair<const TCHAR*,const TCHAR*>(TEXT("RoughTex"),TEXT("roughness"))}) {
            const FString TexName=FString::Printf(TEXT("T_%s_%s"),*Scan,Tex.Value);
            if(UTexture* T=LoadObject<UTexture>(nullptr,*FString::Printf(TEXT("/Game/Materials/SurfacesV3/%s.%s"),*TexName,*TexName)))M->SetTextureParameterValue(Tex.Key,T);
            else UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_AEROWAY_SURFACES_V1_TEXTURE_MISSING %s"),*TexName);
        }
        const FLinearColor Strip=AwVec(S,TEXT("strip_joints"),FLinearColor(6,7.5,0,0)),Apron=AwVec(S,TEXT("apron_joints"),FLinearColor(5,5,0,0));
        M->SetScalarParameterValue(TEXT("TileM"),AwNum(S,TEXT("tile_m"),2.5));
        M->SetScalarParameterValue(TEXT("StripJU"),Strip.R);M->SetScalarParameterValue(TEXT("StripJV"),Strip.G);
        M->SetScalarParameterValue(TEXT("ApronJU"),Apron.R);M->SetScalarParameterValue(TEXT("ApronJV"),Apron.G);
        M->SetScalarParameterValue(TEXT("JointW"),AwNum(S,TEXT("joint_w"),.016));M->SetScalarParameterValue(TEXT("SlabVar"),AwNum(S,TEXT("slab_var"),.035));
        M->SetScalarParameterValue(TEXT("LaneSeamM"),AwNum(S,TEXT("lane_seam_m"),0.));M->SetScalarParameterValue(TEXT("HueKeep"),AwNum(S,TEXT("hue_keep"),.12));
        M->SetScalarParameterValue(TEXT("RoughMul"),AwNum(S,TEXT("rough"),1.));
        M->SetVectorParameterValue(TEXT("ScanMean"),AwVec(S,TEXT("scan_mean"),FLinearColor(.2,.2,.2)));
        const TSharedPtr<FJsonObject>* Rwy=nullptr;
        if(O->TryGetObjectField(TEXT("runway"),Rwy)) {
            const TArray<TSharedPtr<FJsonValue>>* Ends=nullptr;float E0=0,E1=0;
            if((*Rwy)->TryGetArrayField(TEXT("ends_valid"),Ends)&&Ends->Num()==2){E0=(*Ends)[0]->AsBool()?1.f:0.f;E1=(*Ends)[1]->AsBool()?1.f:0.f;}
            M->SetScalarParameterValue(TEXT("IsRunway"),1.f);
            M->SetVectorParameterValue(TEXT("RwyDir"),AwVec(*Rwy,TEXT("dir_ue"),FLinearColor(1,0,0,0)));
            M->SetScalarParameterValue(TEXT("RwyS0"),AwNum(*Rwy,TEXT("s0"),0.));M->SetScalarParameterValue(TEXT("RwyC0"),AwNum(*Rwy,TEXT("c0"),0.));
            M->SetScalarParameterValue(TEXT("RwyLen"),AwNum(*Rwy,TEXT("length_m"),0.));M->SetScalarParameterValue(TEXT("RwyHW"),AwNum(*Rwy,TEXT("half_width_m"),22.5));
            M->SetVectorParameterValue(TEXT("RwyEnds"),FLinearColor(E0,E1,0,0));
        }
        if(Image){M->SetTextureParameterValue(TEXT("TerrainTexture"),Image);M->SetVectorParameterValue(TEXT("ImageOrigin"),ImageOrigin);M->SetVectorParameterValue(TEXT("ImageSize"),ImageSize);}
        M->SetScalarParameterValue(TEXT("PhotoStrength"),Image?1.f:0.f);
        // 64 m partitions (culling / caster bounds), four UV channels + byte colours (no sRGB conversion)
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
            auto* C=NewObject<UProceduralMeshComponent>(Owner);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Static);
            C->bUseAsyncCooking=true;C->ComponentTags.Add(TEXT("tt_label:paved_area"));C->ComponentTags.Add(TEXT("TruthTracksAerowaySurfaces"));
            C->RegisterComponent();
            C->CreateMeshSection(0,PV,PT,PN,PU[0],PU[1],PU[2],PU[3],PC,PB,false);
            C->SetMaterial(0,M);C->SetCastShadow(false);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
            Result.Add(C);++Components;
        }
        Total+=L.Tri.Num()/3;
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_AEROWAY_SURFACES_V1_LAYER %s triangles=%d photo=%d"),*Name,L.Tri.Num()/3,Image!=nullptr);
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_AEROWAY_SURFACES_V1 components=%d triangles=%lld"),Components,Total);
    return Result;
}
