#include "TruthAuthoringLibrary.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshResources.h"
#include "StaticMeshCompiler.h"
#include "Rendering/NaniteResources.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"

bool UTruthAuthoringLibrary::ConfigureVegetationShape(UStaticMesh* Mesh,int32 Mode,const FString& AuditFile) {
    if(!Mesh||Mode<0||Mode>2)return false;
    const double Start=FPlatformTime::Seconds();
    FStaticMeshCompilingManager::Get().FinishCompilation({Mesh});
    auto Settings=Mesh->GetNaniteSettings();Settings.bEnabled=true;
    Settings.ShapePreservation=static_cast<ENaniteShapePreservation>(Mode);
    Mesh->SetNaniteSettings(Settings);Mesh->PostEditChange();
    FStaticMeshCompilingManager::Get().FinishCompilation({Mesh});
    if(!Mesh->HasValidNaniteData()||!Mesh->GetRenderData())return false;
    const auto& Resources=*Mesh->GetRenderData()->NaniteResourcesPtr;
    auto Record=MakeShared<FJsonObject>();Record->SetBoolField(TEXT("passed"),true);
    Record->SetStringField(TEXT("mesh"),Mesh->GetPathName());Record->SetNumberField(TEXT("shape_mode"),Mode);
    Record->SetBoolField(TEXT("assembly"),Mesh->IsNaniteAssembly());Record->SetNumberField(TEXT("compile_seconds"),FPlatformTime::Seconds()-Start);
    Record->SetNumberField(TEXT("input_triangles"),Resources.NumInputTriangles);Record->SetNumberField(TEXT("clusters"),Resources.NumClusters);
    Record->SetNumberField(TEXT("root_data_bytes"),Resources.RootData.Num());Record->SetNumberField(TEXT("streamable_bytes"),Resources.StreamablePages.GetBulkDataSize());
    Record->SetNumberField(TEXT("hierarchy_nodes"),Resources.HierarchyNodes.Num());
    Record->SetStringField(TEXT("voxel_materials_mask"),FString::Printf(TEXT("%llu"),Resources.VoxelMaterialsMask));
    Record->SetBoolField(TEXT("compiled_voxels"),Resources.VoxelMaterialsMask!=0);
    Record->SetNumberField(TEXT("voxel_rays"),Settings.NumRays);Record->SetBoolField(TEXT("voxel_ndf"),Settings.bVoxelNDF);
    Record->SetBoolField(TEXT("voxel_opacity"),Settings.bVoxelOpacity);
    Mesh->MarkPackageDirty();FString Json;FJsonSerializer::Serialize(Record,TJsonWriterFactory<>::Create(&Json));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOLIAGE_SHAPE_READY mesh=%s mode=%d voxels=%d seconds=%.2f"),*Mesh->GetPathName(),Mode,Resources.VoxelMaterialsMask!=0,FPlatformTime::Seconds()-Start);
    return FFileHelper::SaveStringToFile(Json,*AuditFile,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
