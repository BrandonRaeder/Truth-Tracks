// Original MIT. See TruthRemovedObjects.h.
#include "TruthRemovedObjects.h"
#include "GameFramework/Actor.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/PlatformMisc.h"

namespace {
double RNum(const TArray<TSharedPtr<FJsonValue>>& A,int32 I,double D=0) {
    double V=D;if(A.IsValidIndex(I)&&A[I].IsValid()&&A[I]->TryGetNumber(V)&&FMath::IsFinite(V))return V;return D;
}
bool AllowedMesh(const FString& Path) {
    return (Path.StartsWith(TEXT("/Game/Vehicles/"))||Path.StartsWith(TEXT("/Game/RollingStockV1/")))&&!Path.Contains(TEXT(".."));
}
}

TArray<UActorComponent*> TruthBuildRemovedObjects(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
                                                  TFunctionRef<double(double,double)> Ground) {
    TArray<UActorComponent*> Out;
    if(!Scene||FParse::Param(FCommandLine::Get(),TEXT("TTNoRemovedObjects"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_PLACE_REMOVED"))==TEXT("0"))return Out;
    const TSharedPtr<FJsonObject>* S=nullptr;double Version=0;const TArray<TSharedPtr<FJsonValue>>* Objects=nullptr;
    if(!Scene->TryGetObjectField(TEXT("removed_objects_3d_v1"),S))return Out;
    if(!(*S)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!(*S)->TryGetArrayField(TEXT("objects"),Objects)){
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_REMOVED_OBJECTS_INVALID"));return Out;}
    struct FGroup{UHierarchicalInstancedStaticMeshComponent* C=nullptr;TArray<FTransform> X;};
    TMap<FString,FGroup> Groups;TSet<FString> Missing;int32 Placed=0,Skipped=0;
    auto Group=[&](const FString& Path,const FString& Cls,const TArray<int32>& Slots,const FLinearColor* Paint,bool bFloat=false)->FGroup* {
        const FString Key=Path+TEXT("|")+Cls+(Paint?TEXT("|")+Paint->ToFColor(false).ToHex():FString())+(bFloat?TEXT("|float"):TEXT(""));
        if(FGroup* G=Groups.Find(Key))return G->C?G:nullptr;
        FGroup& G=Groups.Add(Key);
        if(!AllowedMesh(Path)){Missing.Add(Path);return nullptr;}
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Path);if(!Mesh){Missing.Add(Path);return nullptr;}
        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);C->SetupAttachment(Root);C->SetMobility(bFloat?EComponentMobility::Movable:EComponentMobility::Static);
        C->SetStaticMesh(Mesh);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCanEverAffectNavigation(false);C->SetCastShadow(true);
        if(Paint)for(const int32 Index:Slots)if(Index>=0&&Index<C->GetNumMaterials())if(UMaterialInterface* Original=C->GetMaterial(Index)) {
            auto* D=UMaterialInstanceDynamic::Create(Original,Owner);D->SetVectorParameterValue(TEXT("PaintColor"),*Paint);D->SetScalarParameterValue(TEXT("PaintAmount"),1.f);
            const float Lum=.2126f*Paint->R+.7152f*Paint->G+.0722f*Paint->B;
            D->SetScalarParameterValue(TEXT("Metallic"),Lum>.4f&&Lum<.6f?.75f:.3f);D->SetScalarParameterValue(TEXT("Roughness"),.32f);C->SetMaterial(Index,D);
        }
        C->InstanceStartCullDistance=0;C->InstanceEndCullDistance=Cls==TEXT("aircraft")||Cls==TEXT("boat")||Cls==TEXT("train")?0:250000;
        C->bAutoRebuildTreeOnInstanceChanges=false;
        C->ComponentTags.Add(FName(*(TEXT("tt_label:")+Cls)));C->ComponentTags.Add(TEXT("TruthTracksRemovedObjects"));
        if(bFloat)C->ComponentTags.Add(TEXT("TruthTracksFloating"));   // follows the live tide like the water mesh (TruthWater.cpp)
        C->RegisterComponent();Out.Add(C);G.C=C;return &G;
    };
    for(const auto& V:*Objects) {
        const TSharedPtr<FJsonObject>* O=nullptr;FString Cls,Sup;const TArray<TSharedPtr<FJsonValue>> *XY=nullptr,*Parts=nullptr,*PaintA=nullptr,*SlotA=nullptr;
        if(!V->TryGetObject(O)||!(*O)->TryGetStringField(TEXT("cls"),Cls)||!(*O)->TryGetStringField(TEXT("sup"),Sup)||!(*O)->TryGetArrayField(TEXT("xy"),XY)||XY->Num()!=2||
           !(*O)->TryGetArrayField(TEXT("parts"),Parts)){++Skipped;continue;}
        const double X=RNum(*XY,0)*100,Y=-RNum(*XY,1)*100;double Yaw=0,Z=0;(*O)->TryGetNumberField(TEXT("yaw"),Yaw);(*O)->TryGetNumberField(TEXT("z"),Z);
        if(FMath::Abs(X)>1e7||FMath::Abs(Y)>1e7||!FMath::IsFinite(Yaw)||!FMath::IsFinite(Z)||FMath::Abs(Z)>20000){++Skipped;continue;}
        // -TTNoParkedCars (demo default, tools/launch_demo.ps1): no static road vehicles; aircraft, boats, trains stay
        if(FParse::Param(FCommandLine::Get(),TEXT("TTNoParkedCars"))){FString Cat;(*O)->TryGetStringField(TEXT("catalog"),Cat);if(Cat==TEXT("ground"))continue;}
        double BaseZ=0;
        if(Sup==TEXT("ground"))BaseZ=Ground(X,Y)+Z*100;
        else if(Sup==TEXT("abs"))BaseZ=Z*100;
        else{++Skipped;continue;}
        FLinearColor Paint;bool bPaint=false;TArray<int32> Slots;
        if((*O)->TryGetArrayField(TEXT("paint"),PaintA)&&PaintA->Num()==3){Paint=FLinearColor(RNum(*PaintA,0,.5),RNum(*PaintA,1,.5),RNum(*PaintA,2,.5));bPaint=true;}
        if((*O)->TryGetArrayField(TEXT("paint_slots"),SlotA))for(const auto& SV:*SlotA){double I=-1;if(SV->TryGetNumber(I))Slots.Add(int32(I));}
        bool bTide=false;(*O)->TryGetBoolField(TEXT("tide_follow"),bTide);   // boat on tidal water: z is the datum water level
        const FQuat ObjQ=FRotator(0,-Yaw,0).Quaternion();bool Any=false;
        for(int32 K=0;K<Parts->Num();++K) {
            const TArray<TSharedPtr<FJsonValue>>* P=nullptr;FString Path;if(!(*Parts)[K]->TryGetArray(P)||P->Num()<10||!(*P)[0]->TryGetString(Path))continue;
            const FVector Local(RNum(*P,1)*100,-RNum(*P,2)*100,RNum(*P,3)*100);
            auto Sc=[&](int32 I){const double S=RNum(*P,I,1);return FMath::Sign(S==0?1.:S)*FMath::Clamp(FMath::Abs(S),.001,100.);};
            const FVector Pos=FVector(X,Y,BaseZ)+ObjQ.RotateVector(Local);
            const bool Body=K==0;   // body part carries the paint; wheels / propellers keep their own materials
            FGroup* G=Group(Path,Cls,Slots,Body&&bPaint?&Paint:nullptr,bTide);if(!G)continue;
            G->X.Emplace(ObjQ*FRotator(RNum(*P,5),-RNum(*P,4),-RNum(*P,6)).Quaternion(),Pos,FVector(Sc(7),Sc(8),Sc(9)));Any=true;
        }
        if(Any)++Placed;
    }
    for(auto& Pair:Groups)if(Pair.Value.C&&!Pair.Value.X.IsEmpty()){Pair.Value.C->AddInstances(Pair.Value.X,false);Pair.Value.C->BuildTreeIfOutdated(false,true);}
    for(const FString& M:Missing)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_REMOVED_OBJECTS_ASSET_MISSING %s"),*M);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_REMOVED_OBJECTS placed=%d skipped=%d groups=%d"),Placed,Skipped,Groups.Num());
    return Out;
}
