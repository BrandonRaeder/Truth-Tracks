// Original MIT. Port v1 runtime (see TruthPorts.h).
#include "TruthPorts.h"
#include "GameFramework/Actor.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/PlatformMisc.h"
#include "TruthInlandWaterV4.h"

namespace {
bool Disabled() {
    return FParse::Param(FCommandLine::Get(),TEXT("TTNoPorts"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_PORTS"))==TEXT("0");
}
const TSharedPtr<FJsonObject>* Spec(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* S=nullptr;
    if(!Scene||Disabled()||!Scene->TryGetObjectField(TEXT("port_v1"),S))return nullptr;
    double Version=0;if(!(*S)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1)return nullptr;
    return S;
}
double PNum(const TArray<TSharedPtr<FJsonValue>>& A,int32 I,double D=0) {
    double V=D;if(A.IsValidIndex(I)&&A[I].IsValid()&&A[I]->TryGetNumber(V)&&FMath::IsFinite(V))return V;return D;
}
bool AllowedMesh(const FString& Path) {
    return (Path.StartsWith(TEXT("/Game/PortV1/"))||Path.StartsWith(TEXT("/Game/IndustrialV1/"))||Path.StartsWith(TEXT("/Game/Vehicles/CommercialFleetV1/")))&&!Path.Contains(TEXT(".."));
}
}

bool TruthPortsEnabled(const TSharedPtr<FJsonObject>& Scene){return Spec(Scene)!=nullptr;}

TSet<FString> TruthPortsSuppressedIndustrial(const TSharedPtr<FJsonObject>& Scene) {
    TSet<FString> Out;const TSharedPtr<FJsonObject>* S=Spec(Scene);const TArray<TSharedPtr<FJsonValue>>* A=nullptr;
    if(S&&(*S)->TryGetArrayField(TEXT("industrial_suppress"),A))for(const auto& V:*A){FString Id;if(V->TryGetString(Id))Out.Add(Id);}
    return Out;
}

TArray<UActorComponent*> TruthBuildPorts(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
                                         TFunctionRef<double(double,double)> Ground) {
    TArray<UActorComponent*> Out;const TSharedPtr<FJsonObject>* S=Spec(Scene);
    if(!S)return Out;
    const TSharedPtr<FJsonObject>* Meshes=nullptr;const TArray<TSharedPtr<FJsonValue>>* Objects=nullptr;
    if(!(*S)->TryGetObjectField(TEXT("meshes"),Meshes)||!(*S)->TryGetArrayField(TEXT("objects"),Objects)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_PORTS_INVALID"));return Out;}
    struct FGroup{UHierarchicalInstancedStaticMeshComponent* C=nullptr;TArray<FTransform> X;TArray<float> D;};
    TMap<FString,FGroup> Groups;TSet<FString> Missing;int32 Placed=0,Parts=0,Skipped=0,Submerged=0;TMap<FString,int32> PerClass;
    auto Group=[&](const FString& Mesh,const FString& Cls,bool bFloat)->FGroup* {
        const FString Key=Mesh+TEXT("|")+Cls+(bFloat?TEXT("|float"):TEXT(""));
        if(FGroup* G=Groups.Find(Key))return G->C?G:nullptr;
        FGroup& G=Groups.Add(Key);FString Path;
        if(!(*Meshes)->TryGetStringField(Mesh,Path)||!AllowedMesh(Path)){Missing.Add(Mesh);return nullptr;}
        auto* Asset=LoadObject<UStaticMesh>(nullptr,*Path);if(!Asset){Missing.Add(Path);return nullptr;}
        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);C->SetupAttachment(Root);
        C->SetMobility(bFloat?EComponentMobility::Movable:EComponentMobility::Static);
        C->SetStaticMesh(Asset);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCanEverAffectNavigation(false);C->SetCastShadow(true);
        C->InstanceStartCullDistance=0;C->InstanceEndCullDistance=0;   // ports are large structures: never culled
        C->bAutoRebuildTreeOnInstanceChanges=false;C->SetNumCustomDataFloats(7);
        // Ships carry no tt_label tag: data/labels/labels_v1.json mesh rules give them class "ship" with the subtype attribute
        // (moving fleet ships stay native-classified). Everything else is labelled by its class tag.
        if(Cls!=TEXT("ship"))C->ComponentTags.Add(FName(*(TEXT("tt_label:")+Cls)));
        C->ComponentTags.Add(TEXT("TruthTracksPorts"));
        if(bFloat)C->ComponentTags.Add(TEXT("TruthTracksFloating"));   // follows the live tide like the water mesh (TruthWater.cpp)
        C->RegisterComponent();Out.Add(C);G.C=C;return &G;
    };
    // Ships hang under one root each for fixed / tide-following hulls; the tide update moves the floating root only.
    USceneComponent* ShipRoots[2]={nullptr,nullptr};
    auto ShipRoot=[&](bool bFloat)->USceneComponent* {
        USceneComponent*& R=ShipRoots[bFloat?1:0];
        if(!R){R=NewObject<USceneComponent>(Owner);R->SetupAttachment(Root);R->SetMobility(EComponentMobility::Movable);
            R->ComponentTags.Add(TEXT("TruthTracksPorts"));if(bFloat)R->ComponentTags.Add(TEXT("TruthTracksFloating"));R->RegisterComponent();Out.Add(R);}
        return R;
    };
    for(const auto& V:*Objects) {
        const TSharedPtr<FJsonObject>* O=nullptr;if(!V->TryGetObject(O)){++Skipped;continue;}
        FString Cls,Sup;const TArray<TSharedPtr<FJsonValue>> *XY=nullptr,*PartList=nullptr;
        if(!(*O)->TryGetStringField(TEXT("cls"),Cls)||!(*O)->TryGetStringField(TEXT("sup"),Sup)||!(*O)->TryGetArrayField(TEXT("xy"),XY)||XY->Num()!=2||
           !(*O)->TryGetArrayField(TEXT("parts"),PartList)){++Skipped;continue;}
        const double X=PNum(*XY,0)*100,Y=-PNum(*XY,1)*100;double Yaw=0,R=0;(*O)->TryGetNumberField(TEXT("yaw"),Yaw);(*O)->TryGetNumberField(TEXT("r"),R);
        if(FMath::Abs(X)>1e7||FMath::Abs(Y)>1e7||!FMath::IsFinite(Yaw)){++Skipped;continue;}
        double BaseZ=0;bool bFloat=false;
        if(Sup==TEXT("ground")) {
            BaseZ=Ground(X,Y);const double Rc=FMath::Clamp(R,0.,200.)*100;
            if(Rc>50)for(int32 K=0;K<8;++K){const double A=K*PI/4;BaseZ=FMath::Min(BaseZ,Ground(X+Rc*FMath::Cos(A),Y+Rc*FMath::Sin(A)));}
            if(truthinland4::Submerged(X,Y,BaseZ)){++Submerged;continue;}
        } else if(Sup==TEXT("abs")) {   // water level (local m) for docked vessels
            double Z=0;if(!(*O)->TryGetNumberField(TEXT("z"),Z)||!FMath::IsFinite(Z)||FMath::Abs(Z)>20000){++Skipped;continue;}BaseZ=Z*100;
            (*O)->TryGetBoolField(TEXT("tide_follow"),bFloat);
        } else if(Sup!=TEXT("ground_each")){++Skipped;continue;}
        const FQuat ObjQ=FRotator(0,-Yaw,0).Quaternion();bool Any=false;
        for(const auto& PV:*PartList) {
            const TArray<TSharedPtr<FJsonValue>>* P=nullptr;if(!PV->TryGetArray(P)||P->Num()<17)continue;
            FString Mesh;if(!(*P)[0]->TryGetString(Mesh))continue;
            const FVector Local(PNum(*P,1)*100,-PNum(*P,2)*100,PNum(*P,3)*100);
            auto Sc=[&](int32 I){const double SV=PNum(*P,I,1);return FMath::Sign(SV==0?1.:SV)*FMath::Clamp(FMath::Abs(SV),.001,2000.);};
            FVector Pos=FVector(X,Y,0)+ObjQ.RotateVector(FVector(Local.X,Local.Y,0));
            if(Sup==TEXT("ground_each")){const double G0=Ground(Pos.X,Pos.Y);if(truthinland4::Submerged(Pos.X,Pos.Y,G0)){++Submerged;continue;}Pos.Z=G0+Local.Z;}
            else Pos.Z=BaseZ+Local.Z;
            if(Pos.ContainsNaN()||FMath::Abs(Pos.Z)>=1e7)continue;
            if(Mesh.StartsWith(TEXT("ship:"))) {
                // Fleet hull materials are not flagged for instanced meshes: one plain component per ship (a few per scene).
                FString Path;if(!(*Meshes)->TryGetStringField(Mesh,Path)||!AllowedMesh(Path)){Missing.Add(Mesh);continue;}
                auto* Asset=LoadObject<UStaticMesh>(nullptr,*Path);if(!Asset){Missing.Add(Path);continue;}
                auto* C=NewObject<UStaticMeshComponent>(Owner);C->SetupAttachment(ShipRoot(bFloat));
                C->SetMobility(EComponentMobility::Movable);C->SetStaticMesh(Asset);
                C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCanEverAffectNavigation(false);C->SetCastShadow(true);
                C->SetRelativeTransform(FTransform(ObjQ*FRotator(PNum(*P,5),-PNum(*P,4),-PNum(*P,6)).Quaternion(),Pos,FVector(Sc(7),Sc(8),Sc(9))));
                C->ComponentTags.Add(TEXT("TruthTracksPorts"));
                C->RegisterComponent();Out.Add(C);++Parts;Any=true;continue;
            }
            FGroup* G=Group(Mesh,Cls,bFloat);if(!G)continue;
            G->X.Emplace(ObjQ*FRotator(PNum(*P,5),-PNum(*P,4),-PNum(*P,6)).Quaternion(),Pos,FVector(Sc(7),Sc(8),Sc(9)));
            for(int32 I=10;I<17;++I)G->D.Add(float(PNum(*P,I,.5)));
            ++Parts;Any=true;
        }
        if(Any){++Placed;PerClass.FindOrAdd(Cls)++;}
    }
    for(auto& Pair:Groups) {
        FGroup& G=Pair.Value;if(!G.C||G.X.IsEmpty())continue;
        G.C->AddInstances(G.X,false,false,false);
        static_cast<UInstancedStaticMeshComponent*>(G.C)->SetCustomData(0,G.X.Num()-1,G.D,false);
        G.C->bAutoRebuildTreeOnInstanceChanges=true;G.C->BuildTreeIfOutdated(false,true);
    }
    for(const FString& M:Missing)UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_PORTS_ASSET_MISSING %s"),*M);
    FString Classes;for(const auto& Pair:PerClass)Classes+=FString::Printf(TEXT(" %s=%d"),*Pair.Key,Pair.Value);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PORTS objects=%d parts=%d components=%d skipped=%d submerged=%d missing=%d%s"),
           Placed,Parts,Out.Num(),Skipped,Submerged,Missing.Num(),*Classes);
    return Out;
}
