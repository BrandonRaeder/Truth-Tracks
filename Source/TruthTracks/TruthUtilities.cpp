#include "TruthSimulation.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"

void ATruthSimulation::BuildUtilities() {
    const TSharedPtr<FJsonObject>* U=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("utilities"),U))return;
    if((*U)->GetArrayField(TEXT("poles")).IsEmpty())return;
    auto* Cylinder=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
    auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
    if(!Cylinder||!Cube||!BaseMaterial)return;
    auto Material=[this](FLinearColor Color) {auto* M=UMaterialInstanceDynamic::Create(BaseMaterial,this);M->SetVectorParameterValue(TEXT("BaseColor"),Color);return M;};
    auto* Wood=Material(FLinearColor(.14f,.075f,.032f));auto* Wire=Material(FLinearColor(.012f,.015f,.017f));auto* Ceramic=Material(FLinearColor(.23f,.30f,.25f));
    auto Group=[this](UStaticMesh* Mesh,UMaterialInterface* M) {
        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);C->SetupAttachment(RootComponent);
        C->SetMobility(EComponentMobility::Static);C->SetStaticMesh(Mesh);C->SetMaterial(0,M);
        C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCastShadow(true);
        C->bAutoRebuildTreeOnInstanceChanges=false;C->RegisterComponent();SceneComponents.Add(C);return C;
    };
    auto* Poles=Group(Cylinder,Wood);auto* Arms=Group(Cube,Wood);auto* Wires=Group(Cylinder,Wire);auto* Insulators=Group(Cylinder,Ceramic);
    for(auto* C:{Poles,Arms,Insulators})C->ComponentTags.Add(TEXT("tt_label:utility_pole"));Wires->ComponentTags.Add(TEXT("tt_label:overhead_wire"));   // dataset labels v1
    const FVector Size=Cylinder->GetBounds().BoxExtent*2;
    auto Segment=[&Size](UHierarchicalInstancedStaticMeshComponent* Group,const FVector& A,const FVector& B,double Diameter) {
        const FVector D=B-A;if(D.IsNearlyZero())return;
        Group->AddInstance(FTransform(FQuat::FindBetweenNormals(FVector::UpVector,D.GetSafeNormal()),(A+B)*.5,FVector(Diameter/Size.X,Diameter/Size.Y,D.Size()/Size.Z)),true);
    };
    TMap<FString,FVector> Tops;TMap<FString,FVector> Along;TMap<FString,int32> CableCounts;
    const auto& PoleData=(*U)->GetArrayField(TEXT("poles"));const auto& Spans=(*U)->GetArrayField(TEXT("spans"));
    for(const auto& V:PoleData) {
        auto P=V->AsObject();const auto& XY=P->GetArrayField(TEXT("position"));const FString Id=P->GetStringField(TEXT("id"));
        FVector A(XY[0]->AsNumber()*100,-XY[1]->AsNumber()*100,0);A.Z=RenderedTerrainHeight(A.X,A.Y); // rendered ground, not the bilinear DEM
        FVector B=A+FVector(0,0,P->GetNumberField(TEXT("height_m"))*100);
        Segment(Poles,A,B,28);Tops.Add(Id,B-FVector(0,0,15));
    }
    int32 Rendered=0,Rejected=0;
    for(const auto& V:Spans) {
        const auto S=V->AsObject();const FString AId=S->GetStringField(TEXT("a")),BId=S->GetStringField(TEXT("b"));
        const FVector A=Tops[AId],B=Tops[BId],D=(B-A).GetSafeNormal2D(),Right(-D.Y,D.X,0);
        const double Sag=S->GetNumberField(TEXT("sag_m"))*100,Diameter=S->GetNumberField(TEXT("diameter_m"))*100;
        const int32 Cables=S->GetIntegerField(TEXT("cables")),Steps=FMath::Clamp(FMath::CeilToInt((B-A).Size()/200),8,64);
        auto At=[&](int32 Cable,int32 Step) {const double T=double(Step)/Steps;return FMath::Lerp(A,B,T)+Right*(Cables==1?0:(double(Cable)/(Cables-1)-.5)*160)-FVector(0,0,4*Sag*T*(1-T));};
        bool Clear=true;
        for(int32 C=0;C<Cables;++C)for(int32 I=0;I<=Steps;++I) {const FVector P=At(C,I);if(P.Z-TerrainHeight(P.X,P.Y)<650)Clear=false;}
        if(!Clear){++Rejected;continue;}
        for(int32 C=0;C<Cables;++C)for(int32 I=0;I<Steps;++I)Segment(Wires,At(C,I),At(C,I+1),Diameter);
        // One crossarm orientation per pole; bends/junction hardware remains a
        // generic visual prior. Wire endpoints retain each span's direction.
        if(!Along.Contains(AId))Along.Add(AId,D);if(!Along.Contains(BId))Along.Add(BId,D);
        CableCounts.FindOrAdd(AId)=FMath::Max(CableCounts.FindRef(AId),Cables);CableCounts.FindOrAdd(BId)=FMath::Max(CableCounts.FindRef(BId),Cables);
        ++Rendered;
    }
    for(const auto& Pair:Along) {
        const FVector D=Pair.Value,Right(-D.Y,D.X,0),Top=Tops[Pair.Key];const int32 Count=CableCounts[Pair.Key];
        Arms->AddInstance(FTransform(Right.Rotation().Quaternion(),Top-FVector(0,0,30),FVector(2,.16,.18)),true);
        for(int32 I=0;I<Count;++I) {const FVector P=Top+Right*(Count==1?0:(double(I)/(Count-1)-.5)*160);Segment(Insulators,P-FVector(0,0,23),P,12);}
    }
    for(auto* C:{Poles,Arms,Wires,Insulators}){C->bAutoRebuildTreeOnInstanceChanges=true;C->BuildTreeIfOutdated(false,true);}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_UTILITIES poles=%d spans=%d rejected_clearance=%d wire_segments=%d"),PoleData.Num(),Rendered,Rejected,Wires->GetInstanceCount());
}
