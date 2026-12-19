#include "TruthSimulation.h"
#include "TruthInlandWaterV4.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"

void ATruthSimulation::BuildRocks() {
    const TSharedPtr<FJsonObject>* Rocks=nullptr;if(!LoadedScene->TryGetObjectField(TEXT("rocks"),Rocks))return;
    const auto& Instances=(*Rocks)->GetArrayField(TEXT("instances"));if(Instances.IsEmpty())return;
    const bool Clustered=(*Rocks)->GetIntegerField(TEXT("version"))==2;
    const TCHAR* Paths[]={TEXT("/Game/Nature/Rocks/SM_Boulder01.SM_Boulder01"),TEXT("/Game/Nature/Rocks/SM_Rock07.SM_Rock07"),TEXT("/Game/Nature/Rocks/SM_Rock09.SM_Rock09")};
    TArray<UHierarchicalInstancedStaticMeshComponent*> Groups;Groups.Init(nullptr,3);
    for(const auto& Value:Instances){const auto Item=Value->AsObject();const auto& P=Item->GetArrayField(TEXT("position_enu_m"));const auto& N=Item->GetArrayField(TEXT("normal_enu"));
        const int32 Variant=Clustered?Item->GetIntegerField(TEXT("variant")):0;
        auto*& Group=Groups[Variant];
        if(!Group){
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,Paths[Variant]);
            if(!Mesh){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_ROCK_ASSET_MISSING variant=%d"),Variant);return;}
            if(Clustered){
                const auto& D=(*Rocks)->GetArrayField(TEXT("variants"))[Variant]->AsObject()->GetArrayField(TEXT("dimensions_m"));
                const FVector Expected(D[0]->AsNumber(),D[1]->AsNumber(),D[2]->AsNumber());
                if(!Expected.Equals(Mesh->GetBounds().BoxExtent*.02,.02)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_ROCK_ASSET_MISSING variant=%d reason=bounds_mismatch"),Variant);return;}
            }
            Group=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);Group->SetStaticMesh(Mesh);Group->SetMobility(EComponentMobility::Static);
            Group->SetupAttachment(RootComponent);Group->SetCollisionEnabled(ECollisionEnabled::NoCollision);Group->bAutoRebuildTreeOnInstanceChanges=false;
            Group->NumCustomDataFloats=3;Group->RegisterComponent();SceneComponents.Add(Group);
        }
        FVector Location(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,P[2]->AsNumber()*100);const FVector Normal(N[0]->AsNumber(),-N[1]->AsNumber(),N[2]->AsNumber());
        if(Clustered){
            // tools/generate_rocks.py embeds the rock in the BILINEAR DEM; the runtime terrain is the triangle split of the
            // same grid (+ inland_water_v3 banks): up to ~1.7 m apart on curved 30 m cells (rocks floating / buried,
            // tools/scene_qa_v1.py object_floating). Keep the fitted embedding relative to the rendered surface.
            const double Ground=RenderedTerrainHeight(Location.X,Location.Y);
            if(truthinland4::Submerged(Location.X,Location.Y,Ground))continue; // lowered bank / bed under inland water
            Location.Z+=Ground-TerrainHeight(Location.X,Location.Y);
        }
        const FQuat Rotation=FQuat::FindBetweenNormals(FVector::UpVector,Normal.GetSafeNormal())*FQuat(FVector::UpVector,FMath::DegreesToRadians(Item->GetNumberField(TEXT("yaw_deg"))));
        const int32 Index=Group->AddInstance(FTransform(Rotation,Location,FVector(Item->GetNumberField(TEXT("scale")))),true);
        const auto& Colour=Item->GetArrayField(TEXT("tint_linear_rgb"));for(int32 Channel=0;Channel<3;++Channel)Group->SetCustomDataValue(Index,Channel,Colour[Channel]->AsNumber(),false);
    }
    for(int32 Variant=0;Variant<Groups.Num();++Variant)if(auto* Group=Groups[Variant]){
        Group->bAutoRebuildTreeOnInstanceChanges=true;Group->BuildTreeIfOutdated(false,true);Group->MarkRenderStateDirty();
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ROCK_VARIANT variant=%d instances=%d"),Variant,Group->GetInstanceCount());
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ROCKS instances=%d"),Instances.Num());
}
