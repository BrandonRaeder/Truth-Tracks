#include "TruthAuthoringLibrary.h"
#include "Engine/StaticMesh.h"
#include "NaniteAssemblyDataBuilder.h"
#include "StaticMeshCompiler.h"
#include "StaticMeshAttributes.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"

bool UTruthAuthoringLibrary::BuildVegetationAssembly(UStaticMesh* Mesh,UStaticMesh* Part,const FString& NodesFile,const FString& AuditFile) {
    FString Text;TSharedPtr<FJsonObject> Root;
    if(!Mesh||!Part||Mesh==Part||Part->IsNaniteAssembly()||!Part->HasValidNaniteData()||
       IFileManager::Get().FileSize(*NodesFile)>16*1024*1024||!FFileHelper::LoadFileToString(Text,*NodesFile)||
       !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Root)||!Root.IsValid())return false;
    const TArray<TSharedPtr<FJsonValue>>* Nodes=nullptr;double Schema=0;
    if(!Root->TryGetNumberField(TEXT("schema_version"),Schema)||Schema!=1||!Root->TryGetArrayField(TEXT("nodes"),Nodes)||Nodes->IsEmpty()||Nodes->Num()>16000)return false;
    FStaticMeshCompilingManager::Get().FinishCompilation({Mesh,Part});
    FNaniteAssemblyDataBuilder Builder;const int32 PartIndex=Builder.AddPart(FSoftObjectPath(Part));
    for(const auto& Material:Mesh->GetStaticMaterials())Builder.AddMaterialSlot(Material.MaterialInterface.Get());
    for(int32 I=0;I<Part->GetStaticMaterials().Num();++I) {
        const int32 Slot=Builder.AddMaterialSlot(Part->GetMaterial(I));Builder.RemapPartMaterial(PartIndex,I,Slot);
    }
    for(const auto& Value:*Nodes) {
        const auto Item=Value->AsObject();if(!Item.IsValid())return false;
        const TArray<TSharedPtr<FJsonValue>>* P=nullptr;const TArray<TSharedPtr<FJsonValue>>* Q=nullptr;double Scale=0;
        if(!Item->TryGetArrayField(TEXT("translation_cm"),P)||P->Num()!=3||!Item->TryGetArrayField(TEXT("rotation_xyzw"),Q)||Q->Num()!=4||
           !Item->TryGetNumberField(TEXT("scale"),Scale)||!FMath::IsFinite(Scale)||Scale<.1||Scale>5)return false;
        FVector3f Position;float Quaternion[4];
        for(int32 I=0;I<3;++I){double V;if(!(*P)[I]->TryGetNumber(V)||!FMath::IsFinite(V)||FMath::Abs(V)>10000)return false;Position[I]=V;}
        for(int32 I=0;I<4;++I){double V;if(!(*Q)[I]->TryGetNumber(V)||!FMath::IsFinite(V))return false;Quaternion[I]=V;}
        const FQuat4f Rotation(Quaternion[0],Quaternion[1],Quaternion[2],Quaternion[3]);
        if(FMath::Abs(Rotation.SizeSquared()-1.f)>.0001f)return false;
        Builder.AddNode(PartIndex,FTransform3f(Rotation,Position,FVector3f(Scale)));
    }
    auto PartSettings=Part->GetNaniteSettings();
    if(PartSettings.ShapePreservation!=ENaniteShapePreservation::PreserveArea) {
        PartSettings.ShapePreservation=ENaniteShapePreservation::PreserveArea;Part->SetNaniteSettings(PartSettings);
        Part->PostEditChange();FStaticMeshCompilingManager::Get().FinishCompilation({Part});Part->MarkPackageDirty();
    }
    if(!Builder.ApplyToStaticMesh(*Mesh))return false;
    auto Settings=Mesh->GetNaniteSettings();Settings.bEnabled=true;Settings.ShapePreservation=ENaniteShapePreservation::PreserveArea;
    Settings.MaxEdgeLengthFactor=0;Mesh->SetNaniteSettings(Settings);Mesh->RecacheNaniteAssemblyReferences();
    Mesh->PostEditChange();FStaticMeshCompilingManager::Get().FinishCompilation({Mesh});Mesh->MarkPackageDirty();
    if(!Mesh->HasValidNaniteData()||!Mesh->IsNaniteAssembly())return false;
    auto Audit=MakeShared<FJsonObject>();Audit->SetBoolField(TEXT("passed"),true);Audit->SetStringField(TEXT("mesh"),Mesh->GetPathName());
    Audit->SetStringField(TEXT("part"),Part->GetPathName());Audit->SetNumberField(TEXT("nodes"),Nodes->Num());
    // Assembly bounds include material displacement padding and transformed
    // part boxes. They cannot be used as physical tree height/root pivots.
    const auto* BaseDescription=Mesh->GetMeshDescription(0);const auto* PartDescription=Part->GetMeshDescription(0);
    if(!BaseDescription||!PartDescription)return false;
    FBox3f GeometryBounds(ForceInit);const FStaticMeshConstAttributes BaseAttributes(*BaseDescription),PartAttributes(*PartDescription);
    for(const FVertexID Id:BaseDescription->Vertices().GetElementIDs())GeometryBounds+=BaseAttributes.GetVertexPositions()[Id];
    for(const auto& Node:Builder.GetData().Nodes)for(const FVertexID Id:PartDescription->Vertices().GetElementIDs())
        GeometryBounds+=Node.Transform.TransformPosition(PartAttributes.GetVertexPositions()[Id]);
    Audit->SetNumberField(TEXT("geometry_height_m"),(GeometryBounds.Max.Z-GeometryBounds.Min.Z)*.01);
    Audit->SetNumberField(TEXT("geometry_min_z_m"),GeometryBounds.Min.Z*.01);
    Audit->SetNumberField(TEXT("conservative_bounds_height_m"),Mesh->GetBounds().BoxExtent.Z*.02);
    Audit->SetStringField(TEXT("representation"),TEXT("Original opaque needles, static Nanite assembly with area preservation; voxel build excluded after expensive authoring experiment; not skeletal wind or measured species"));
    FString Json;FJsonSerializer::Serialize(Audit,TJsonWriterFactory<>::Create(&Json));
    return FFileHelper::SaveStringToFile(Json,*AuditFile,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
