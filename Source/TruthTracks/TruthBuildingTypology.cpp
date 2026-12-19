// Original MIT. Building typology v1 native binding (see TruthBuildingTypology.h). Legacy facade paths are untouched
// unless a building carries facade_detail.typology_v1; missing masters fall back to the legacy modules.
#include "TruthBuildingTypology.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "GameFramework/Actor.h"
#include "Materials/MaterialInterface.h"
#include "Misc/Crc.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

namespace truthtypology {
static const TCHAR* GlazingPath=TEXT("/Game/Buildings/TypologyV1/M_GlazingV1.M_GlazingV1");
static const TCHAR* SolidPath=TEXT("/Game/Buildings/TypologyV1/M_SolidV1.M_SolidV1");

static bool Rgb(const TSharedPtr<FJsonObject>& O,const TCHAR* Key,float* Out) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!O->TryGetArrayField(Key,A)||A->Num()!=3)return false;
    for(int32 I=0;I<3;++I){double V=0;if(!(*A)[I]->TryGetNumber(V)||!FMath::IsFinite(V))return false;Out[I]=float(FMath::Clamp(V,0.,1.));}
    return true;
}
static float Num(const TSharedPtr<FJsonObject>& O,const TCHAR* Key,double Default,double Lo,double Hi) {
    double V=Default;O->TryGetNumberField(Key,V);return float(FMath::IsFinite(V)?FMath::Clamp(V,Lo,Hi):Default);
}

bool Read(const TSharedPtr<FJsonObject>& F,FSpec& Out) {
    Out=FSpec();const TSharedPtr<FJsonObject>* T=nullptr;
    if(!F||!F->TryGetObjectField(TEXT("typology_v1"),T))return false;
    const TSharedPtr<FJsonObject>* G=nullptr;
    if(!(*T)->TryGetObjectField(TEXT("glazing"),G))return true;   // null glazing: modules only
    const auto& Gl=*G;
    if(!Rgb(Gl,TEXT("tint"),Out.Glass)||!Rgb(Gl,TEXT("spandrel_rgb"),Out.Glass+5)||!Rgb(Gl,TEXT("mullion_rgb"),Out.Mullion))return true;
    Out.Glass[3]=Num(Gl,TEXT("metal"),.15,0,1);Out.Glass[4]=Num(Gl,TEXT("spandrel"),0,0,.6);
    Out.Glass[10]=Num(Gl,TEXT("interior"),.7,0,1.5);Out.Glass[11]=Num(Gl,TEXT("room_depth_m"),4,1,10);
    Out.Mullion[3]=.38f;Out.Mullion[4]=.55f;Out.Mullion[5]=0;
    Out.ReflectiveMinZ=Num(Gl,TEXT("reflective_min_z_m"),0,0,1000);Out.bGlazing=true;
    return true;
}

static UHierarchicalInstancedStaticMeshComponent* Group(AActor* Owner,FGroups& Groups,TArray<TObjectPtr<UActorComponent>>& Components,const FString& Key,const FString& Mesh,const TCHAR* MaterialPath,int32 Floats,bool bShadow) {
    if(const auto* Found=Groups.Find(Key))return Found->Get();
    auto* Asset=LoadObject<UStaticMesh>(nullptr,*(TEXT("/Game/Buildings/Kit/SM_")+Mesh));auto* Material=LoadObject<UMaterialInterface>(nullptr,MaterialPath);
    if(!Asset||!Material){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_TYPOLOGY_V1_ASSET_MISSING %s"),*Key);Groups.Add(Key,nullptr);return nullptr;}
    auto* H=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);H->SetupAttachment(Owner->GetRootComponent());H->SetStaticMesh(Asset);
    H->SetCollisionEnabled(ECollisionEnabled::NoCollision);H->bAutoRebuildTreeOnInstanceChanges=false;
    H->InstancingRandomSeed=FMath::Max(1,int32(FCrc::StrCrc32(*Key)&0x7fffffff));
    for(int32 Slot=0;Slot<FMath::Max(1,H->GetNumMaterials());++Slot)H->SetMaterial(Slot,Material);
    H->SetNumCustomDataFloats(Floats);H->SetCastShadow(bShadow);
    // Thin mirror panes in the mesh-distance-field scene make Lumen's software reflection rays re-hit neighbouring panes
    // (dark self-reflection, the black-tower look under a bright hazy sky). Glazing stays out of the DF scene; reflections
    // then come from screen traces and the sky. -TTGlassDF restores the old behaviour for A/B checks.
    // Curtain frames are thin hollow rectangles whose coarse mesh distance field closes over the pane: excluded too.
    if((MaterialPath==GlazingPath||Key.Contains(TEXT("Frame")))&&!FParse::Param(FCommandLine::Get(),TEXT("TTGlassDF")))H->bAffectDistanceFieldLighting=false;
    H->RegisterComponent();Components.Add(H);Groups.Add(Key,H);
    return H;
}

static void Add(UHierarchicalInstancedStaticMeshComponent* H,const FTransform& T,TArrayView<const float> Data) {
    const int32 Index=H->AddInstance(T,true);if(Index!=INDEX_NONE)H->SetCustomData(Index,Data,false);
}

bool AddGlazing(AActor* Owner,FGroups& Groups,TArray<TObjectPtr<UActorComponent>>& Components,const FSpec& Spec,bool bCurtain,const FVector& Position,const FQuat& Rotation,double WidthM,double HeightM) {
    if(!Spec.bGlazing)return false;
    auto* Glass=Group(Owner,Groups,Components,bCurtain?TEXT("TypologyV1/CurtainGlass"):TEXT("TypologyV1/VisionGlass"),bCurtain?TEXT("CurtainGlass"):TEXT("VisionGlass"),GlazingPath,12,true);
    auto* Frame=bCurtain?Group(Owner,Groups,Components,TEXT("TypologyV1/CurtainFrame"),TEXT("CurtainFrame"),SolidPath,6,true):nullptr;
    if(!Glass||(bCurtain&&!Frame))return false;
    float Data[12];FMemory::Memcpy(Data,Spec.Glass,sizeof(Data));
    const double Pane=bCurtain?.96:.88;Data[8]=float(WidthM*Pane);Data[9]=float(HeightM*Pane);   // kit glass spans 2-98 % (curtain) / 6-94 % (vision)
    const FTransform T(Rotation,Position,FVector(WidthM,1,HeightM));
    Add(Glass,T,MakeArrayView(Data));if(Frame)Add(Frame,T,MakeArrayView(Spec.Mullion));
    return true;
}

int32 AddModules(AActor* Owner,FGroups& Groups,TArray<TObjectPtr<UActorComponent>>& Components,const TSharedPtr<FJsonObject>& F,double BaseZ) {
    const TSharedPtr<FJsonObject>* T=nullptr;const TArray<TSharedPtr<FJsonValue>>* Modules=nullptr;
    if(!F||!F->TryGetObjectField(TEXT("typology_v1"),T)||!(*T)->TryGetArrayField(TEXT("modules"),Modules)||Modules->IsEmpty())return 0;
    auto* Box=Group(Owner,Groups,Components,TEXT("TypologyV1/Box"),TEXT("RoofParapet"),SolidPath,6,true);
    if(!Box)return 0;
    int32 Count=0;
    for(const auto& Value:*Modules) {
        const TSharedPtr<FJsonObject>* M=nullptr;const TArray<TSharedPtr<FJsonValue>> *P=nullptr,*S=nullptr;
        if(!Value->TryGetObject(M)||!(*M)->TryGetArrayField(TEXT("position_m"),P)||P->Num()!=3||!(*M)->TryGetArrayField(TEXT("scale"),S)||S->Num()!=3)continue;
        float Data[6]={.4f,.4f,.4f,.6f,0,0};if(!Rgb(*M,TEXT("rgb"),Data))continue;
        Data[3]=Num(*M,TEXT("roughness"),.6,.02,1);Data[4]=Num(*M,TEXT("metallic"),0,0,1);Data[5]=Num(*M,TEXT("louvre"),0,0,1);
        const double X=(*P)[0]->AsNumber(),Y=(*P)[1]->AsNumber(),Z=(*P)[2]->AsNumber(),SX=(*S)[0]->AsNumber(),SY=(*S)[1]->AsNumber(),SZ=(*S)[2]->AsNumber();
        if(!FMath::IsFinite(X+Y+Z+SX+SY+SZ)||FMath::Abs(X)>100000||FMath::Abs(Y)>100000||FMath::Abs(Z)>2000||FMath::Min3(SX,SY,SZ)<.01||FMath::Max3(SX,SY,SZ)>500)continue;
        const FRotator R(0,-Num(*M,TEXT("yaw_degrees"),0,-360,360),Num(*M,TEXT("roll_degrees"),0,-60,60));
        Add(Box,FTransform(R.Quaternion(),FVector(X*100,-Y*100,BaseZ+Z*100),FVector(SX,SY,SZ)),MakeArrayView(Data));++Count;
    }
    return Count;
}
}
