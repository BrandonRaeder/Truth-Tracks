// Original MIT. Facades v1 native binding (see TruthFacadesV1.h). The scene record is the contract: tools/facades_v1.py
// decides styles and places the attached pieces; this file instances them and draws the per-opening window kit.
#include "TruthFacadesV1.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "GameFramework/Actor.h"
#include "HAL/PlatformMisc.h"
#include "Misc/CommandLine.h"
#include "Misc/Crc.h"
#include "Misc/Parse.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/Texture.h"

namespace truthfacadesv1 {
namespace {
TWeakPtr<FJsonObject> GScene;
TMap<FString,TSharedPtr<FJsonObject>> GSpecs;
TArray<FString> GMeshes;
TMap<FString,int32> GSigns;
bool GItemsOk=true;
int32 GStale=0,GItems=0;
constexpr int32 MaxSceneItems=700000;

double Num(const TArray<TSharedPtr<FJsonValue>>& A,int32 I,double D=0) {
    double V=D;if(A.IsValidIndex(I)&&A[I].IsValid()&&A[I]->TryGetNumber(V)&&FMath::IsFinite(V))return V;return D;
}
float Clamp01(double V){return float(FMath::Clamp(V,0.,1.));}

void Load(const TSharedPtr<FJsonObject>& Scene) {
    if(GScene.IsValid()&&GScene.Pin()==Scene)return;
    GScene=Scene;GSpecs.Reset();GMeshes.Reset();GSigns.Reset();GItemsOk=true;GStale=0;GItems=0;
    const TSharedPtr<FJsonObject>* Key=nullptr;double Version=0;
    if(!Scene||!Scene->TryGetObjectField(TEXT("facades_v1"),Key)||!(*Key)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1)return;
    const TArray<TSharedPtr<FJsonValue>>* Meshes=nullptr;const TSharedPtr<FJsonObject>* Buildings=nullptr;
    if(!(*Key)->TryGetArrayField(TEXT("meshes"),Meshes)||!(*Key)->TryGetObjectField(TEXT("buildings"),Buildings)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FACADES_V1_INVALID"));return;}
    const TSharedPtr<FJsonObject>* Signs=nullptr;
    if((*Key)->TryGetObjectField(TEXT("signs"),Signs))for(const auto& Pair:(*Signs)->Values){double C=-1;if(Pair.Value->TryGetNumber(C)&&C>=0&&C<240)GSigns.Add(FString(Pair.Key),int32(C));}
    for(const auto& V:*Meshes){FString M;if(V->TryGetString(M)&&M.Len()<40&&!M.Contains(TEXT("/")))GMeshes.Add(M);else GMeshes.Add(FString());}
    for(const auto& Pair:(*Buildings)->Values){
        const TSharedPtr<FJsonObject>* O=nullptr;if(!Pair.Value->TryGetObject(O))continue;
        GSpecs.Add(FString(Pair.Key),*O);const TArray<TSharedPtr<FJsonValue>>* I=nullptr;if((*O)->TryGetArrayField(TEXT("i"),I))GItems+=I->Num();
    }
    // the window kit replaces the legacy frame / glass: without the authored assets the record would leave open holes
    for(const TCHAR* Required:{TEXT("/Game/Buildings/FacadesV1/SM_FAC_pane.SM_FAC_pane"),TEXT("/Game/Buildings/FacadesV1/SM_FAC_frame_casement.SM_FAC_frame_casement"),TEXT("/Game/Buildings/FacadesV1/SM_FAC_box.SM_FAC_box")})
        if(!LoadObject<UStaticMesh>(nullptr,Required)){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_FACADES_V1_ASSET_MISSING %s (facades v1 off)"),Required);GSpecs.Reset();GItems=0;return;}
    if(GItems>MaxSceneItems){GItemsOk=false;UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_FACADES_V1_ITEM_BUDGET items=%d cap=%d (attached pieces skipped)"),GItems,MaxSceneItems);}
}

UHierarchicalInstancedStaticMeshComponent* Group(AActor* Owner,FGroups& Groups,FComponents& Components,const FString& Mesh,int32 Floats) {
    const FString Key=TEXT("FacadesV1/")+Mesh;
    if(const auto* Found=Groups.Find(Key))return Found->Get();
    const FString Path=FString::Printf(TEXT("/Game/Buildings/FacadesV1/SM_FAC_%s.SM_FAC_%s"),*Mesh,*Mesh);
    auto* Asset=LoadObject<UStaticMesh>(nullptr,*Path);
    if(!Asset){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_FACADES_V1_ASSET_MISSING %s"),*Mesh);Groups.Add(Key,nullptr);return nullptr;}
    auto* H=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);H->SetupAttachment(Owner->GetRootComponent());H->SetStaticMesh(Asset);
    H->SetCollisionEnabled(ECollisionEnabled::NoCollision);H->bAutoRebuildTreeOnInstanceChanges=false;
    H->InstancingRandomSeed=FMath::Max(1,int32(FCrc::StrCrc32(*Key)&0x7fffffff));
    H->SetNumCustomDataFloats(Floats);
    const bool Pane=Mesh==TEXT("pane");
    H->SetCastShadow(Mesh!=TEXT("streak"));if(Mesh==TEXT("streak"))H->bAffectDistanceFieldLighting=false;   // panes too: the reveal holes must not let sunlight through the building's shadow
    // Thin panes / hollow frames in the mesh-distance-field scene make Lumen's software reflection rays re-hit the facade
    // (dark self-reflection; see TruthBuildingTypology.cpp): kept out of distance-field lighting like the typology glazing.
    if(Pane||Mesh.StartsWith(TEXT("frame_"))||Mesh==TEXT("rail")||Mesh==TEXT("fire_escape"))H->bAffectDistanceFieldLighting=false;
    static const TSet<FString> Small={TEXT("ac_split"),TEXT("ac_window"),TEXT("pipe"),TEXT("rail"),TEXT("dish"),TEXT("antenna")};
    if(Small.Contains(Mesh))H->SetCullDistances(0,60000);
    H->RegisterComponent();Components.Add(H);Groups.Add(Key,H);
    return H;
}

void Add(UHierarchicalInstancedStaticMeshComponent* H,const FTransform& T,TArrayView<const float> Data) {
    if(!H)return;const int32 Index=H->AddInstance(T,true);if(Index!=INDEX_NONE)H->SetCustomData(Index,Data,false);
}

void Box(AActor* Owner,FGroups& Groups,FComponents& Components,const FVector& Pos,const FQuat& Rot,const FVector& Scale,const float* Rgb,float Rough,float Metal,float Weather) {
    const float D[7]={Rgb[0],Rgb[1],Rgb[2],Rough,Metal,0.f,Weather};
    Add(Group(Owner,Groups,Components,TEXT("box"),7),FTransform(Rot,Pos,Scale),MakeArrayView(D,7));
}
}

bool Enabled() {
    static int32 Cached=-1;
    if(Cached<0)Cached=(FParse::Param(FCommandLine::Get(),TEXT("TTNoFacadesV1"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_FACADES_V1"))==TEXT("0"))?0:1;
    return Cached==1;
}

bool Find(const TSharedPtr<FJsonObject>& Scene,const FString& Id,const TArray<TSharedPtr<FJsonValue>>& Edges,FSpec& Out) {
    Out=FSpec();if(!Enabled()||Id.IsEmpty())return false;
    Load(Scene);
    const TSharedPtr<FJsonObject>* Found=GSpecs.Find(Id);if(!Found)return false;
    const auto& R=*Found;const TArray<TSharedPtr<FJsonValue>> *N=nullptr,*W=nullptr,*G=nullptr,*D=nullptr,*S=nullptr;
    if(!R->TryGetArrayField(TEXT("n"),N)||N->Num()!=Edges.Num()||!R->TryGetArrayField(TEXT("w"),W)||W->Num()<14||!R->TryGetArrayField(TEXT("g"),G)||G->Num()<16
       ||!R->TryGetArrayField(TEXT("d"),D)||D->Num()<1||!R->TryGetArrayField(TEXT("s"),S)||S->Num()<7){++GStale;return false;}
    for(int32 I=0;I<Edges.Num();++I){
        const TSharedPtr<FJsonObject>* E=nullptr;const TArray<TSharedPtr<FJsonValue>>* O=nullptr;
        if(!Edges[I]->TryGetObject(E)||!(*E)->TryGetArrayField(TEXT("openings"),O)||O->Num()!=int32(Num(*N,I,-1))){++GStale;return false;}
    }
    const auto& w=*W;const auto& g=*G;
    Out.RecessCm=FMath::Clamp(Num(w,0,.15),0.,.5)*100;Out.FrameKind=FMath::Clamp(int32(Num(w,1,1)),0,4);
    for(int32 K=0;K<3;++K){Out.Frame[K]=Clamp01(Num(w,2+K,.6));Out.Trim[K]=Clamp01(Num(w,10+K,.5));}
    Out.SillKind=FMath::Clamp(int32(Num(w,5,0)),0,2);Out.SillProjCm=FMath::Clamp(Num(w,6,0),0.,.3)*100;Out.SillHCm=FMath::Clamp(Num(w,7,0),0.,.3)*100;
    Out.HeadKind=FMath::Clamp(int32(Num(w,8,0)),0,3);Out.HeadHCm=FMath::Clamp(Num(w,9,0),0.,.6)*100;Out.TrimWeather=Clamp01(Num(w,13,.3));
    const double Lo[16]={0,0,0,0,0,0,0,1,0,0,0,1,1,0,0,0},Hi[16]={1,1,1,1,3,1,1,8,0,0,2,12,8,1,1,3};
    for(int32 K=0;K<16;++K)Out.Glass[K]=float(FMath::Clamp(Num(g,K,0),Lo[K],Hi[K]));
    Out.KindUpper=int32(Out.Glass[4]);Out.KindGround=FMath::Clamp(int32(Num(g,16,Out.KindUpper)),0,3);
    Out.DoorRecessCm=FMath::Clamp(Num(*D,0,.2),0.,.5)*100;
    Out.ShopRecessCm=FMath::Clamp(Num(*S,0,.12),0.,.4)*100;for(int32 K=0;K<3;++K){Out.Riser[K]=Clamp01(Num(*S,1+K,.1));Out.ShopFrame[K]=Clamp01(Num(*S,4+K,.03));}
    if(GItemsOk)R->TryGetArrayField(TEXT("i"),Out.Items);
    const TArray<TSharedPtr<FJsonValue>>* M=nullptr;   // facades v2 wall record
    if(R->TryGetArrayField(TEXT("m"),M)&&M->Num()>=10){const auto& m=*M;Out.bWall=true;
        Out.TileM=FMath::Clamp(Num(m,0,0),0.,8.);Out.Sat=float(FMath::Clamp(Num(m,1,.8),0.,1.2));Out.WallSeed=Clamp01(Num(m,2,.5));Out.Grime=Clamp01(Num(m,3,.3));
        Out.Splash=Clamp01(Num(m,4,.4));Out.Efflor=Clamp01(Num(m,5,0));Out.Bio=Clamp01(Num(m,6,0));Out.NormalK=float(FMath::Clamp(Num(m,7,.8),0.,2.));
        Out.StreakP=Clamp01(Num(m,8,0));Out.WallTopM=float(FMath::Clamp(Num(m,9,10),0.,1000.));Out.PlinthTileM=FMath::Clamp(Num(m,10,0),0.,8.);}
    return true;
}

void AddWindow(AActor* Owner,FGroups& Groups,FComponents& Components,const FSpec& S,const FVector& P,const FQuat& Rot,const FVector& Out,
               double W,double H,double Z0,double FloorH) {
    static const TCHAR* Frames[5]={TEXT("frame_fixed"),TEXT("frame_casement"),TEXT("frame_transom"),TEXT("frame_sash"),TEXT("frame_ribbon")};
    int32 Kind=S.FrameKind;
    if(W<.75)Kind=Kind==3?3:0;else if(W>=2.3)Kind=4;
    if(Kind==3&&H<W*.9)Kind=1;                                    // a squat opening is never a double-hung sash
    const double Lum=(S.Frame[0]+S.Frame[1]+S.Frame[2])/3;const bool Anod=Lum>.25&&Lum<.5;
    const float FrameData[7]={S.Frame[0],S.Frame[1],S.Frame[2],Anod?.32f:.45f,Anod?.75f:0.f,0.f,.12f};
    const double D=FMath::Min(S.RecessCm,FMath::Min(W,H)*100*.3);
    Add(Group(Owner,Groups,Components,Frames[Kind],7),FTransform(Rot,P-Out*D,FVector(W,1,H)),MakeArrayView(FrameData,7));
    float Gl[16];FMemory::Memcpy(Gl,S.Glass,sizeof(Gl));
    const bool Ground=Z0<FloorH*.9;Gl[4]=float(Ground?S.KindGround:S.KindUpper);Gl[8]=float(W);Gl[9]=float(H);
    if(Kind==4&&Gl[7]<1.5f)Gl[7]=1;
    Add(Group(Owner,Groups,Components,TEXT("pane"),16),FTransform(Rot,P-Out*(D+3.5),FVector(W,1,H)),MakeArrayView(Gl,16));
    const FVector Along=Rot.GetAxisX(),Up=FVector::UpVector;const FVector Mid=P+Along*(W*50);
    if(S.StreakP>0) {   // facades v2: grime streak below the sill (modulate card), deterministic per window position
        const uint32 Hs=FCrc::MemCrc32(&P,sizeof(FVector));const float U0=float(Hs&1023)/1023.f,U1=float((Hs>>10)&1023)/1023.f;
        if(U0<S.StreakP){const double Drop=S.SillKind?S.SillHCm:0;const float SD[7]={.35f+.4f*U1,0.f,float(4+W*3),0,0,0,0};
            Add(Group(Owner,Groups,Components,TEXT("streak"),7),FTransform(Rot,Mid-Up*Drop,FVector(W*(.75+.2*U1),1,.6+1.2*U1)),MakeArrayView(SD,7));}
    }
    if(S.SillKind==1) {          // stone / precast sill: through the reveal, projecting, with ears into the jambs
        Box(Owner,Groups,Components,Mid-Out*D-Up*S.SillHCm,Rot,FVector(W+.12,(D+S.SillProjCm)/100,S.SillHCm/100),S.Trim,.8f,0,S.TrimWeather);
    } else if(S.SillKind==2) {   // pressed-metal sill
        const float Metal[3]={.3f,.31f,.31f};Box(Owner,Groups,Components,Mid-Out*D-Up*S.SillHCm,Rot,FVector(W+.04,(D+S.SillProjCm)/100,S.SillHCm/100),Metal,.45f,.6f,.15f);
    }
    if(S.HeadKind>=1&&S.HeadHCm>1) {
        const double Ear=S.HeadKind==2?.12:.1;
        Box(Owner,Groups,Components,Mid+Up*(H*100),Rot,FVector(W+2*Ear,.025,S.HeadHCm/100),S.Trim,.8f,0,S.TrimWeather);
        if(S.HeadKind==2) {      // architrave: jamb bands down to the sill (or a flat band when there is no sill)
            for(const double X:{-W*50-Ear*50,W*50+Ear*50})Box(Owner,Groups,Components,Mid+Along*X,Rot,FVector(Ear,.02,H),S.Trim,.8f,0,S.TrimWeather);
            if(S.SillKind==0)Box(Owner,Groups,Components,Mid-Up*10,Rot,FVector(W+2*Ear,.02,.1),S.Trim,.8f,0,S.TrimWeather);
        } else if(S.HeadKind==3)Box(Owner,Groups,Components,Mid+Up*(H*100+S.HeadHCm),Rot,FVector(W+2*Ear+.16,.09,.06),S.Trim,.75f,0,S.TrimWeather);
    }
}

void AddStorefront(AActor* Owner,FGroups& Groups,FComponents& Components,const FSpec& S,const FVector& P,const FQuat& Rot,const FVector& Out,
                   double W,double H,double Z0) {
    const TCHAR* Mesh=W>=3.2?TEXT("frame_shop3"):W>=1.8?TEXT("frame_shop2"):TEXT("frame_shop1");
    const double Lum=(S.ShopFrame[0]+S.ShopFrame[1]+S.ShopFrame[2])/3;const bool Anod=Lum>.25&&Lum<.5;
    const float FrameData[7]={S.ShopFrame[0],S.ShopFrame[1],S.ShopFrame[2],Anod?.3f:.4f,Anod?.8f:.1f,0.f,.08f};
    Add(Group(Owner,Groups,Components,Mesh,7),FTransform(Rot,P-Out*S.ShopRecessCm,FVector(W,1,H)),MakeArrayView(FrameData,7));
    const FVector Along=Rot.GetAxisX(),Up=FVector::UpVector;const FVector Mid=P+Along*(W*50);
    Box(Owner,Groups,Components,Mid-Out*S.ShopRecessCm-Up*3,Rot,FVector(W+.04,(S.ShopRecessCm+3)/100,.03),S.ShopFrame,.4f,Anod?.8f:.1f,.1f);
    if(Z0>.1)Box(Owner,Groups,Components,Mid-Up*(Z0*100),Rot,FVector(W+.1,.035,Z0-.03),S.Riser,.6f,0,.35f);   // stall riser
}

int32 AddItems(AActor* Owner,FGroups& Groups,FComponents& Components,const FSpec& S,double BaseZ) {
    if(!S.Items)return 0;int32 Count=0;
    for(const auto& V:*S.Items) {
        const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!V->TryGetArray(A)||A->Num()<15)continue;
        const int32 M=int32(Num(*A,0,-1));if(!GMeshes.IsValidIndex(M)||GMeshes[M].IsEmpty())continue;
        const double X=Num(*A,1,1e9),Y=Num(*A,2,1e9),Z=Num(*A,3,1e9),Yaw=Num(*A,4,0),SX=Num(*A,5,0),SY=Num(*A,6,0),SZ=Num(*A,7,0);
        if(!FMath::IsFinite(X+Y+Z)||FMath::Abs(X)>100000||FMath::Abs(Y)>100000||FMath::Abs(Z)>2000||FMath::Min3(SX,SY,SZ)<.001||FMath::Max3(SX,SY,SZ)>500)continue;
        float D[7];for(int32 K=0;K<7;++K)D[K]=float(FMath::Clamp(Num(*A,8+K,0),-1.,10.));
        Add(Group(Owner,Groups,Components,GMeshes[M],7),FTransform(FRotator(0,-Yaw,0).Quaternion(),FVector(X*100,-Y*100,BaseZ+Z*100),FVector(SX,SY,SZ)),MakeArrayView(D,7));
        ++Count;
    }
    return Count;
}

UMaterialInstanceDynamic* WallMaterial(AActor* Owner,UMaterialInterface* Source,const FSpec& S) {
    if(!S.bWall||!Source)return nullptr;
    UMaterialInterface* Base=Source->GetBaseMaterial();if(!Base||Base->GetName()!=TEXT("M_WallV2"))return nullptr;
    static TWeakObjectPtr<UMaterialInterface> Cached;if(!Cached.IsValid())Cached=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Buildings/FacadesV1/M_WallV3.M_WallV3"));
    if(!Cached.IsValid())return nullptr;
    UTexture *C=nullptr,*N=nullptr,*R=nullptr;if(!Source->GetTextureParameterValue(FMaterialParameterInfo(FName(TEXT("ColorTex"))),C)||!C||!Source->GetTextureParameterValue(FMaterialParameterInfo(FName(TEXT("NormalTex"))),N)||!N)return nullptr;
    Source->GetTextureParameterValue(FMaterialParameterInfo(FName(TEXT("RoughTex"))),R);
    float Tile=2;Source->GetScalarParameterValue(FMaterialParameterInfo(FName(TEXT("TileM"))),Tile);FLinearColor Mul(1,1,1,1);Source->GetVectorParameterValue(FMaterialParameterInfo(FName(TEXT("ColorMul"))),Mul);
    auto* M=UMaterialInstanceDynamic::Create(Cached.Get(),Owner);
    M->SetTextureParameterValue(TEXT("ColorTex"),C);M->SetTextureParameterValue(TEXT("NormalTex"),N);if(R)M->SetTextureParameterValue(TEXT("RoughTex"),R);
    M->SetScalarParameterValue(TEXT("TileM"),S.TileM>.05?float(S.TileM):Tile);M->SetVectorParameterValue(TEXT("ColorMul"),Mul);
    M->SetScalarParameterValue(TEXT("Sat"),S.Sat);M->SetScalarParameterValue(TEXT("Seed"),S.WallSeed);M->SetScalarParameterValue(TEXT("Grime"),S.Grime);
    M->SetScalarParameterValue(TEXT("Splash"),S.Splash);M->SetScalarParameterValue(TEXT("Efflor"),S.Efflor);M->SetScalarParameterValue(TEXT("Bio"),S.Bio);
    M->SetScalarParameterValue(TEXT("NormalK"),S.NormalK);M->SetScalarParameterValue(TEXT("WallTop"),S.WallTopM);
    return M;
}

float SignCell(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Item,float V1Cell) {
    if(Enabled()&&Item){Load(Scene);FString Bld;const TArray<TSharedPtr<FJsonValue>>* XY=nullptr;
        if(Item->TryGetStringField(TEXT("bld"),Bld)) {   // per shopfront (tools/prepare_facades_v1.py sign_key), else per building
            if(Item->TryGetArrayField(TEXT("xy"),XY)&&XY->Num()>=2){const FString Key=FString::Printf(TEXT("%s@%d,%d"),*Bld,FMath::FloorToInt(Num(*XY,0)*10+.5),FMath::FloorToInt(Num(*XY,1)*10+.5));
                if(const int32* C=GSigns.Find(Key))return float(*C);}
            if(const int32* C=GSigns.Find(Bld))return float(*C);}}
    const int32 C=FMath::Clamp(FMath::RoundToInt(V1Cell),0,63);   // v1 atlas: 0-31 Latin, 32-63 CJK
    return float(C<32?C%16:160+C%16);
}

void Summary(int32& Records,int32& Stale,int32& Items){Records=GSpecs.Num();Stale=GStale;Items=GItemsOk?GItems:0;}
}
