// MIT. See TruthGroundShadows.h.
#include "TruthGroundShadows.h"
#include "TruthOpenStructures.h"
#include "ProceduralMeshComponent.h"
#include "GameFramework/Actor.h"
#include "Engine/World.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

namespace {
struct FGroundShadowState {
    TArray<TWeakObjectPtr<UProceduralMeshComponent>> Layers;
    TArray<TWeakObjectPtr<UActorComponent>> Proxies;
    FVector Centre=FVector(1e12);bool bDirty=true;int32 Casters=0,ProxyCount=0;
};
TMap<TWeakObjectPtr<const UWorld>,FGroundShadowState>& States(){static TMap<TWeakObjectPtr<const UWorld>,FGroundShadowState> S;return S;}
double RangeCm(){
    static double Range=-1;
    if(Range<0){double M=40;FParse::Value(FCommandLine::Get(),TEXT("TTGroundShadowRange="),M);Range=FMath::Clamp(M,0.,2000.)*100;}
    return Range;
}
}

void TruthRegisterGroundLayer(UProceduralMeshComponent* Component){
    if(!Component||!Component->GetWorld())return;
    Component->SetCastShadow(false);
    auto& S=States().FindOrAdd(Component->GetWorld());S.Layers.Add(Component);S.bDirty=true;
}

void TruthUpdateGroundShadows(AActor* Owner,const FVector& CameraCm){
    if(!Owner||!Owner->GetWorld())return;
    auto* S=States().Find(Owner->GetWorld());if(!S)return;
    const double Range=RangeCm();
    if(!S->bDirty&&FVector::Dist(CameraCm,S->Centre)<FMath::Max(Range*.5,100.))return;
    S->bDirty=false;S->Centre=CameraCm;
    for(const auto& P:S->Proxies)if(UActorComponent* C=P.Get())C->DestroyComponent();
    S->Proxies.Reset();S->Casters=0;
    S->Layers.RemoveAll([](const TWeakObjectPtr<UProceduralMeshComponent>& L){return !L.IsValid();});
    TArray<TObjectPtr<UActorComponent>> Made;
    for(const auto& L:S->Layers){
        UProceduralMeshComponent* M=L.Get();M->SetCastShadow(false);
        if(Range<=0||!M->IsVisible()||M->Bounds.GetBox().ComputeSquaredDistanceToPoint(CameraCm)>FMath::Square(Range))continue;
        M->SetCastShadow(true);++S->Casters;
        truthstructures::AddShadowProxies(Owner,Owner->GetRootComponent(),M,Made,1600,1600);   // wider than 16 m: proxies cast, the piece stops
    }
    for(const auto& C:Made)S->Proxies.Add(C.Get());
    S->ProxyCount=Made.Num();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GROUND_SHADOWS layers=%d near_casters=%d proxies=%d range_m=%.0f"),S->Layers.Num(),S->Casters,S->ProxyCount,Range/100);
}

void TruthGroundShadowStats(const UWorld* World,int32& Layers,int32& Casters,int32& Proxies,double& RangeM){
    const auto* S=States().Find(World);Layers=S?S->Layers.Num():0;Casters=S?S->Casters:0;Proxies=S?S->ProxyCount:0;RangeM=RangeCm()/100;
}
