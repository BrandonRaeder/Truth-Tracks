// MIT. Street ground v1 layers (see TruthStreetGround.h). Layer binary TSG1 (tools/street_ground_v1.py): magic, uint32
// vertices, uint32 triangles, per vertex float32 x y z (ENU m, absolute rendered height) u v u1 v1 + uint8 rgba (rgb = sqrt
// of the linear albedo, a = fade), then uint32 indices (counter-clockwise from the visible side in ENU). Hide list TSH1:
// magic, uint32 lists, per list uint32 name length, name, uint32 count, uint32 indices.
#include "TruthStreetGround.h"
#include "GameFramework/Actor.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/Texture.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformMisc.h"
#include "TruthMeshPartition.h"
#include "TruthGroundShadows.h"
#include "TruthInlandWaterV4.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
const TCHAR* SurfaceMaster=TEXT("/Game/Materials/StreetGroundV1/M_StreetSurfaceV1.M_StreetSurfaceV1");
const TCHAR* EdgeMaster=TEXT("/Game/Materials/StreetGroundV1/M_StreetEdgeV1.M_StreetEdgeV1");

FString Sha(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];SHA256(B.GetData(),B.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}

bool LoadFile(const TSharedPtr<FJsonObject>& O,TArray<uint8>& B,FString& Error) {
    FString Rel,Hash;
    if(!O->TryGetStringField(TEXT("file"),Rel)||!O->TryGetStringField(TEXT("sha256"),Hash)||!Rel.StartsWith(TEXT("data/street_ground_v1/"))||
       Rel.Contains(TEXT(".."))||Rel.Contains(TEXT("\\"))||Rel.Contains(TEXT(":"))||Hash.Len()!=64){Error=TEXT("bad file record");return false;}
    const FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Rel);const int64 Size=IFileManager::Get().FileSize(*Path);
    if(Size<12||Size>512ll*1024*1024||!FFileHelper::LoadFileToArray(B,*Path)){Error=FString::Printf(TEXT("missing %s"),*Rel);return false;}
    if(Sha(B)!=Hash.ToLower()){Error=FString::Printf(TEXT("sha256 mismatch %s"),*Rel);return false;}
    return true;
}

template<typename T> T Read(const TArray<uint8>& B,int64 Offset){T V;FMemory::Memcpy(&V,B.GetData()+Offset,sizeof(T));return V;}

bool ParseLayer(const TArray<uint8>& B,FTruthStreetGroundLayer& L,FString& Error) {
    if(FMemory::Memcmp(B.GetData(),"TSG1",4)!=0){Error=TEXT("bad magic");return false;}
    const uint32 NV=Read<uint32>(B,4),NT=Read<uint32>(B,8);
    if(NV==0||NV>4000000||NT>6000000||int64(B.Num())!=12+int64(NV)*32+int64(NT)*12){Error=TEXT("bad layer size");return false;}
    L.V.SetNumUninitialized(NV);L.UV.SetNumUninitialized(NV);L.UV1.SetNumUninitialized(NV);L.C.SetNumUninitialized(NV);
    for(uint32 I=0;I<NV;++I) {
        const int64 O=12+int64(I)*32;float F[7];FMemory::Memcpy(F,B.GetData()+O,28);
        for(float X:F)if(!FMath::IsFinite(X)||FMath::Abs(X)>100000.f){Error=TEXT("non-finite vertex");return false;}
        L.V[I]=FVector(F[0]*100.,-F[1]*100.,F[2]*100.);L.UV[I]=FVector2D(F[3],F[4]);L.UV1[I]=FVector2D(F[5],F[6]);
        const uint8* C=B.GetData()+O+28;L.C[I]=FLinearColor(C[0]/255.f,C[1]/255.f,C[2]/255.f,C[3]/255.f);
    }
    L.Tri.SetNumUninitialized(NT*3);
    for(uint32 I=0;I<NT*3;++I){const uint32 K=Read<uint32>(B,12+int64(NV)*32+int64(I)*4);if(K>=NV){Error=TEXT("index out of range");return false;}L.Tri[I]=int32(K);}
    return true;
}

bool ParseHide(const TArray<uint8>& B,TMap<FString,TSet<int32>>& Out,FString& Error) {
    if(B.Num()<8||FMemory::Memcmp(B.GetData(),"TSH1",4)!=0){Error=TEXT("bad hide magic");return false;}
    const uint32 N=Read<uint32>(B,4);int64 O=8;
    for(uint32 K=0;K<N;++K) {
        if(O+4>B.Num()){Error=TEXT("hide truncated");return false;}
        const uint32 Len=Read<uint32>(B,O);O+=4;if(Len>64||O+Len+4>B.Num()){Error=TEXT("hide name");return false;}
        FString Name;for(uint32 J=0;J<Len;++J)Name.AppendChar(TCHAR(B[O+J]));O+=Len;
        const uint32 Count=Read<uint32>(B,O);O+=4;if(O+int64(Count)*4>B.Num()){Error=TEXT("hide indices");return false;}
        TSet<int32>& S=Out.Add(Name);S.Reserve(Count);
        for(uint32 J=0;J<Count;++J)S.Add(int32(Read<uint32>(B,O+int64(J)*4)));
        O+=int64(Count)*4;
    }
    return O==B.Num();
}

double Num(const TSharedPtr<FJsonObject>& O,const TCHAR* K,double D){double V=D;return O&&O->TryGetNumberField(K,V)&&FMath::IsFinite(V)?V:D;}
FLinearColor Vec(const TSharedPtr<FJsonObject>& O,const TCHAR* K,FLinearColor D) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!O||!O->TryGetArrayField(K,A)||A->Num()<3)return D;
    return FLinearColor((*A)[0]->AsNumber(),(*A)[1]->AsNumber(),(*A)[2]->AsNumber(),1);
}
}

TSharedPtr<FTruthStreetGround> TruthLoadStreetGround(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("street_ground_v1"),Spec))return nullptr;
    if(FParse::Param(FCommandLine::Get(),TEXT("TTNoStreetGround"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_STREET_GROUND"))==TEXT("0")){
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_STREET_GROUND_V1 disabled"));return nullptr;}
    // optional layer: never rejects a scene; anything unusable falls back to the previous road surfaces with a warning
    auto Fail=[](const FString& Why){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_STREET_GROUND_V1_FALLBACK %s (previous road surfaces drawn)"),*Why);return TSharedPtr<FTruthStreetGround>();};
    UMaterialInterface* Masters[2]={LoadObject<UMaterialInterface>(nullptr,SurfaceMaster),LoadObject<UMaterialInterface>(nullptr,EdgeMaster)};
    if(!Masters[0]||!Masters[1])return Fail(TEXT("materials missing (tools/run_author_street_ground_v1.py)"));
    auto G=MakeShared<FTruthStreetGround>();
    const TArray<TSharedPtr<FJsonValue>>* Layers=nullptr;const TSharedPtr<FJsonObject>* Hide=nullptr;
    if(!(*Spec)->TryGetArrayField(TEXT("layers"),Layers)||Layers->Num()>256||!(*Spec)->TryGetObjectField(TEXT("hide"),Hide))return Fail(TEXT("layers / hide missing"));
    FString Error;bool HasSidewalk=false;
    for(const auto& Value:*Layers) {
        const TSharedPtr<FJsonObject> O=Value->AsObject();if(!O)return Fail(TEXT("layer record"));
        FTruthStreetGroundLayer L;TArray<uint8> B;
        if(!O->TryGetStringField(TEXT("kind"),L.Kind)||!O->TryGetStringField(TEXT("cls"),L.Class)||!LoadFile(O,B,Error)||!ParseLayer(B,L,Error))return Fail(L.Kind+TEXT(" ")+L.Class+TEXT(": ")+Error);
        const TSharedPtr<FJsonObject>* M=nullptr;if(!O->TryGetObjectField(TEXT("material"),M))return Fail(TEXT("material spec"));
        L.Material=*M;FString Master;(*M)->TryGetStringField(TEXT("master"),Master);L.Master=Masters[Master==TEXT("edge")?1:0];
        O->TryGetBoolField(TEXT("shadow"),L.bShadow);O->TryGetBoolField(TEXT("collision"),L.bCollision);
        HasSidewalk|=L.Kind==TEXT("sidewalk");
        G->Layers.Add(MoveTemp(L));
    }
    const TArray<TSharedPtr<FJsonValue>>* Replaces=nullptr;
    if((*Spec)->TryGetArrayField(TEXT("replaces"),Replaces))for(const auto& R:*Replaces)G->bReplaceSidewalk|=R->AsString()==TEXT("sidewalk");
    if(G->bReplaceSidewalk&&!HasSidewalk)return Fail(TEXT("replaces the sidewalk but has no sidewalk layer"));
    TArray<uint8> HB;if(!LoadFile(*Hide,HB,Error)||!ParseHide(HB,G->Hide,Error))return Fail(TEXT("hide: ")+Error);
    int64 Tris=0;for(const auto& L:G->Layers)Tris+=L.Tri.Num()/3;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_STREET_GROUND_V1 layers=%d triangles=%lld hidden_asphalt=%d"),G->Layers.Num(),Tris,G->Hide.Contains(TEXT("asphalt"))?G->Hide[TEXT("asphalt")].Num():0);
    return G;
}

void TruthStreetGroundFilter(const FTruthStreetGround* Ground,const FString& Mesh,TArray<int32>& Tri,const TArray<int32>* Source) {
    const TSet<int32>* H=Ground?Ground->Hidden(Mesh):nullptr;
    if(!H||H->IsEmpty())return;
    // 2026-11-17: an earlier filter (bridge-deck sections) shifts the positions in Tri; the hide list addressed the shifted
    // positions, so wrong asphalt triangles were hidden (ground showing through the road) and resurfaced ones stayed.
    const bool Mapped=Source&&Source->Num()==Tri.Num()/3;
    TArray<int32> Kept;Kept.Reserve(Tri.Num());
    for(int32 I=0;I+2<Tri.Num();I+=3)if(!H->Contains(Mapped?(*Source)[I/3]:I/3)){Kept.Add(Tri[I]);Kept.Add(Tri[I+1]);Kept.Add(Tri[I+2]);}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_STREET_GROUND_V1_HIDDEN mesh=%s triangles=%d"),*Mesh,(Tri.Num()-Kept.Num())/3);
    Tri=MoveTemp(Kept);
}

TArray<UProceduralMeshComponent*> TruthBuildStreetGround(AActor* Owner,USceneComponent* Root,const FTruthStreetGround& Ground) {
    TArray<UProceduralMeshComponent*> Result;int64 Total=0;
    for(const FTruthStreetGroundLayer& Src:Ground.Layers) {
        TArray<FVector> V=Src.V;TArray<int32> Tri=Src.Tri;
        truthinland4::DropTrianglesOnWater(V,Tri);   // as for road_surfaces: no paved strips on open water
        if(Tri.IsEmpty())continue;
        // smooth per-vertex normals; tangents from the UV gradient (u = along the street / kerb)
        TArray<FVector> N,TU,TV;N.Init(FVector::ZeroVector,V.Num());TU.Init(FVector::ZeroVector,V.Num());TV.Init(FVector::ZeroVector,V.Num());
        for(int32 I=0;I+2<Tri.Num();I+=3) {
            const int32 A=Tri[I],B=Tri[I+1],C=Tri[I+2];
            const FVector E1=V[B]-V[A],E2=V[C]-V[A];const FVector Normal=FVector::CrossProduct(E2,E1);   // UE front face (mirrored ENU)
            N[A]+=Normal;N[B]+=Normal;N[C]+=Normal;
            const FVector2D D1=Src.UV[B]-Src.UV[A],D2=Src.UV[C]-Src.UV[A];const double Det=D1.X*D2.Y-D1.Y*D2.X;
            if(FMath::Abs(Det)>1e-12) {
                const FVector T=(E1*D2.Y-E2*D1.Y)/Det,Bt=(E2*D1.X-E1*D2.X)/Det;
                for(int32 K:{A,B,C}){TU[K]+=T;TV[K]+=Bt;}
            }
        }
        TArray<FProcMeshTangent> Tangents;Tangents.Reserve(V.Num());
        for(int32 I=0;I<V.Num();++I) {
            N[I]=N[I].GetSafeNormal(1e-8,FVector::UpVector);
            FVector T=TU[I]-N[I]*FVector::DotProduct(TU[I],N[I]);
            if(!T.Normalize())T=FVector::CrossProduct(FVector::RightVector,N[I]).GetSafeNormal(1e-8,FVector::ForwardVector);
            Tangents.Add(FProcMeshTangent(T,FVector::DotProduct(FVector::CrossProduct(N[I],T),TV[I])<0));
        }
        auto* M=UMaterialInstanceDynamic::Create(Src.Master,Owner);const auto& S=Src.Material;FString Scan=TEXT("concrete_floor_03");S->TryGetStringField(TEXT("scan"),Scan);
        for(const TPair<const TCHAR*,const TCHAR*>& Tex:{TPair<const TCHAR*,const TCHAR*>(TEXT("BaseTex"),TEXT("color")),TPair<const TCHAR*,const TCHAR*>(TEXT("NormalTex"),TEXT("normal")),TPair<const TCHAR*,const TCHAR*>(TEXT("RoughTex"),TEXT("roughness"))}) {
            const FString Name=FString::Printf(TEXT("T_%s_%s"),*Scan,Tex.Value);
            if(UTexture* T=LoadObject<UTexture>(nullptr,*FString::Printf(TEXT("/Game/Materials/SurfacesV3/%s.%s"),*Name,*Name)))M->SetTextureParameterValue(Tex.Key,T);
            else UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_STREET_GROUND_V1_TEXTURE_MISSING %s"),*Name);
        }
        M->SetScalarParameterValue(TEXT("TileM"),Num(S,TEXT("tile_m"),2.));M->SetScalarParameterValue(TEXT("Pattern"),Num(S,TEXT("pattern"),0.));
        M->SetScalarParameterValue(TEXT("JointU"),Num(S,TEXT("joint_u"),0.));M->SetScalarParameterValue(TEXT("JointV"),Num(S,TEXT("joint_v"),0.));
        M->SetScalarParameterValue(TEXT("JointW"),Num(S,TEXT("joint_w"),0.));M->SetScalarParameterValue(TEXT("SlabVar"),Num(S,TEXT("slab_var"),0.));
        M->SetScalarParameterValue(TEXT("HueKeep"),Num(S,TEXT("hue_keep"),.15));M->SetScalarParameterValue(TEXT("RoughMul"),Num(S,TEXT("rough"),1.));
        M->SetScalarParameterValue(TEXT("StripeM"),Num(S,TEXT("stripe_m"),.5));
        M->SetVectorParameterValue(TEXT("ScanMean"),Vec(S,TEXT("scan_mean"),FLinearColor(.2,.2,.2)));
        M->SetVectorParameterValue(TEXT("PaintA"),Vec(S,TEXT("paint_a"),FLinearColor(.02,.02,.02)));M->SetVectorParameterValue(TEXT("PaintB"),Vec(S,TEXT("paint_b"),FLinearColor(.7,.7,.68)));
        // street surfaces v2: wear role per layer kind (tools/author_street_ground_v1.py) and the dataset label of each layer
        // (the shared master would otherwise label kerbs / gutters / carriageways as sidewalk and edge fades as kerb)
        const bool Unpaved=Src.Class==TEXT("gravel")||Src.Class==TEXT("dirt");
        const float Role=Src.Kind==TEXT("sidewalk")?1.f:(Src.Kind==TEXT("kerb")||Src.Kind==TEXT("edging"))?2.f:Src.Kind==TEXT("gutter")?3.f:Src.Kind==TEXT("carriageway")?4.f:0.f;
        M->SetScalarParameterValue(TEXT("Role"),Role);
        const TCHAR* Label=Role==1.f?TEXT("sidewalk"):Role==2.f?TEXT("kerb"):Role==3.f?TEXT("road"):Role==4.f?(Unpaved?TEXT("unpaved_road"):TEXT("road")):(Unpaved?TEXT("unpaved_road"):TEXT("terrain"));
        const auto Components=TruthPartitionMesh(Owner,Root,V,Tri,N,Src.UV,Tangents,Src.bCollision,6400,&Src.C,&Src.UV1);
        for(auto* C:Components){C->SetMaterial(0,M);C->SetCastShadow(Src.bShadow);C->ComponentTags.Add(FName(FString(TEXT("tt_label:"))+Label));if(Src.bShadow)TruthRegisterGroundLayer(C);Result.Add(C);}   // VSM: near-camera shadows only (TruthGroundShadows.h)
        Total+=Tri.Num()/3;
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_STREET_GROUND_V1_BUILT components=%d triangles=%lld"),Result.Num(),Total);
    return Result;
}
