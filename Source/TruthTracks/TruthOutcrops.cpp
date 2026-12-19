#include "TruthSimulation.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "LandscapeProxy.h"
#include "LandscapeComponent.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

bool ATruthSimulation::BuildOutcrops() {
    for(bool Shore:{false,true}) {
    const TSharedPtr<FJsonObject>* Layer=nullptr;if(!LoadedScene->TryGetObjectField(Shore?TEXT("shore_outcrops"):TEXT("outcrops"),Layer))continue;
    const auto& Instances=(*Layer)->GetArrayField(TEXT("instances"));if(Instances.IsEmpty())continue;
    const bool Diverse=(*Layer)->GetIntegerField(TEXT("version"))==2;
    TArray<TSharedPtr<FJsonValue>> Assets;
    if(Diverse)Assets=(*Layer)->GetArrayField(TEXT("variants"));else Assets.Add(MakeShared<FJsonValueObject>((*Layer)->GetObjectField(TEXT("asset_provenance"))));
    for(int32 Variant=0;Variant<Assets.Num();++Variant){
    const auto Asset=Assets[Variant]->AsObject();
    auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Asset->GetStringField(TEXT("mesh")));
    const auto& D=Asset->GetArrayField(TEXT("dimensions_m"));const FVector Expected(D[0]->AsNumber(),D[1]->AsNumber(),D[2]->AsNumber());
    if(!Mesh||!Expected.Equals(Mesh->GetBounds().BoxExtent*.02,.001)||Asset->GetStringField(TEXT("mesh_revision_guid"))!=Mesh->GetLightingGuid().ToString(EGuidFormats::DigitsWithHyphens)){
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_OUTCROP_ASSET_INVALID"));SetStatus(TEXT("Outcrop asset missing or changed. Reprepare the scene before recording."));return false;
    }
    auto* Group=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);Group->SetStaticMesh(Mesh);Group->SetMobility(EComponentMobility::Static);
    if(!Shore)Group->ComponentTags.Add(TEXT("TruthTracksOutcrops"));
    if(Shore)Group->ComponentTags.Add(TEXT("TruthTracksShoreOutcrops"));
    if(Shore||Diverse){
        if(!FParse::Param(FCommandLine::Get(),Shore?TEXT("TTShoreScanMaterial"):TEXT("TTOutcropScanMaterial"))) {
            UMaterialInstanceDynamic* Ground=RuntimeGroundMaterial;
            if(!Ground&&NativeGroundLandscape&&!NativeGroundLandscape->LandscapeComponents.IsEmpty())
                Ground=Cast<UMaterialInstanceDynamic>(NativeGroundLandscape->LandscapeComponents[0]->GetMaterialInstance(0,true));
            auto* Template=LoadObject<UMaterialInterface>(nullptr,bLakeWetFilm?TEXT("/Game/Nature/Rocks/M_WetShoreOutcrop.M_WetShoreOutcrop"):TEXT("/Game/Nature/Rocks/M_ShoreOutcrop.M_ShoreOutcrop"));
            float NaturalEnabled=0;
            if(!Ground||!Template||!Ground->GetScalarParameterValue(FMaterialParameterInfo(TEXT("NaturalSurfacesEnabled")),NaturalEnabled)||NaturalEnabled<.5f){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SHORE_MATERIAL_INVALID"));return false;}
            auto* Material=UMaterialInstanceDynamic::Create(Template,this);Material->CopyMaterialUniformParameters(Ground);
            ApplyLakeWetness(Material);
            Group->SetMaterial(0,Material);
            if(Shore){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SHORE_MATERIAL ground_parameters=1 native=%d"),NativeGroundLandscape!=nullptr);}
            else {UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_OUTCROP_MATERIAL ground_parameters=1 native=%d variant=%d"),NativeGroundLandscape!=nullptr,Variant);}
        }
    }
    Group->SetupAttachment(RootComponent);Group->SetCollisionEnabled(ECollisionEnabled::NoCollision);Group->bAutoRebuildTreeOnInstanceChanges=false;
    Group->NumCustomDataFloats=3;Group->RegisterComponent();SceneComponents.Add(Group);
    for(const auto& Value:Instances){const auto Item=Value->AsObject();const auto& P=Item->GetArrayField(TEXT("position_enu_m"));const auto& N=Item->GetArrayField(TEXT("normal_enu"));
        if(Diverse&&Item->GetIntegerField(TEXT("variant"))!=Variant)continue;
        const FVector Location(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,P[2]->AsNumber()*100),Normal(N[0]->AsNumber(),-N[1]->AsNumber(),N[2]->AsNumber());
        const FQuat Rotation=FQuat::FindBetweenNormals(FVector::UpVector,Normal.GetSafeNormal())*FQuat(FVector::UpVector,FMath::DegreesToRadians(Item->GetNumberField(TEXT("yaw_deg"))));
        const int32 Index=Group->AddInstance(FTransform(Rotation,Location,FVector(Item->GetNumberField(TEXT("scale")))),true);
        const auto& Colour=Item->GetArrayField(TEXT("tint_linear_rgb"));for(int32 Channel=0;Channel<3;++Channel)Group->SetCustomDataValue(Index,Channel,Colour[Channel]->AsNumber(),false);
    }
    Group->bAutoRebuildTreeOnInstanceChanges=true;Group->BuildTreeIfOutdated(false,true);Group->MarkRenderStateDirty();
    if(!Shore)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_OUTCROP_VARIANT variant=%d instances=%d"),Variant,Group->GetInstanceCount());
    }
    if(Shore){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SHORE_OUTCROPS instances=%d"),Instances.Num());}
    else {UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_OUTCROPS instances=%d"),Instances.Num());}
    }
    return true;
}

void ATruthSimulation::SaveShoreOutcropAudit(const FString& Name) const {
    if(RunDirectory.IsEmpty())return;
    for(bool Shore:{false,true}){
    if(!LoadedScene->HasField(Shore?TEXT("shore_outcrops"):TEXT("outcrops")))continue;
    TArray<TSharedPtr<FJsonValue>> Rows;TInlineComponentArray<UHierarchicalInstancedStaticMeshComponent*> Groups(this);
    for(auto* Group:Groups)if(Group->ComponentTags.Contains(Shore?TEXT("TruthTracksShoreOutcrops"):TEXT("TruthTracksOutcrops"))) {
        for(int I=0;I<Group->GetInstanceCount();++I) {
            FTransform Transform;if(!Group->GetInstanceTransform(I,Transform,true))continue;
            const FVector P=Transform.GetLocation(),S=Transform.GetScale3D();const FQuat Q=Transform.GetRotation();auto Row=MakeShared<FJsonObject>();
            auto Values=[](std::initializer_list<double> Numbers){TArray<TSharedPtr<FJsonValue>> Out;for(double V:Numbers)Out.Add(MakeShared<FJsonValueNumber>(V));return Out;};
            Row->SetArrayField(TEXT("position_enu_m"),Values({P.X*.01,-P.Y*.01,P.Z*.01}));Row->SetArrayField(TEXT("scale"),Values({S.X,S.Y,S.Z}));
            Row->SetArrayField(TEXT("quaternion_ue"),Values({Q.X,Q.Y,Q.Z,Q.W}));
            if(!Shore)Row->SetStringField(TEXT("mesh"),Group->GetStaticMesh()->GetPathName());
            if(Group->PerInstanceSMCustomData.Num()>I*3+2)Row->SetArrayField(TEXT("tint_linear_rgb"),Values({Group->PerInstanceSMCustomData[I*3],Group->PerInstanceSMCustomData[I*3+1],Group->PerInstanceSMCustomData[I*3+2]}));
            Rows.Add(MakeShared<FJsonValueObject>(Row));
        }
    }
    auto Object=MakeShared<FJsonObject>();Object->SetArrayField(TEXT("instances"),Rows);FString Json;
    FJsonSerializer::Serialize(Object,TJsonWriterFactory<>::Create(&Json));const bool Saved=FFileHelper::SaveStringToFile(Json,*(RunDirectory/(Shore?Name:TEXT("outcrop_capture.json"))));
    if(Shore){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SHORE_OUTCROP_AUDIT saved=%d instances=%d"),Saved,Rows.Num());}
    else {UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_OUTCROP_AUDIT saved=%d instances=%d"),Saved,Rows.Num());}
    }
}
