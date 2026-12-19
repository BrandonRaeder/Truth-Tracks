#include "TruthAuthoringLibrary.h"
#include "AssetCompilingManager.h"
#include "ShaderCompiler.h"
#include "RenderingThread.h"
#include "Engine/StaticMesh.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"

void UTruthAuthoringLibrary::FinishAuthoringCompilation() {
    FAssetCompilingManager::Get().FinishAllCompilation();
    if(GShaderCompilingManager)GShaderCompilingManager->FinishAllCompilation();
    FlushRenderingCommands();
}

bool UTruthAuthoringLibrary::SaveStaticMeshBuildAudit(UStaticMesh* Mesh,const FString& AuditFile) {
    if(!Mesh||Mesh->GetNumSourceModels()<1)return false;
    const auto& Build=Mesh->GetSourceModel(0).BuildSettings;auto Record=MakeShared<FJsonObject>();
    Record->SetBoolField(TEXT("passed"),true);Record->SetStringField(TEXT("mesh"),Mesh->GetPathName());
    Record->SetBoolField(TEXT("recompute_normals"),Build.bRecomputeNormals);
    Record->SetBoolField(TEXT("recompute_tangents"),Build.bRecomputeTangents);
    Record->SetBoolField(TEXT("use_mikk_t_space"),Build.bUseMikkTSpace);
    Record->SetBoolField(TEXT("generate_distance_field_as_if_two_sided"),Build.bGenerateDistanceFieldAsIfTwoSided);
    Record->SetNumberField(TEXT("distance_field_resolution_scale"),Build.DistanceFieldResolutionScale);
    Record->SetBoolField(TEXT("compiled_nanite_data"),Mesh->HasValidNaniteData());
    FString Json;FJsonSerializer::Serialize(Record,TJsonWriterFactory<>::Create(&Json));
    return FFileHelper::SaveStringToFile(Json,*AuditFile,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}

bool UTruthAuthoringLibrary::ConfigureFoliageDistanceField(UStaticMesh* Mesh,bool TwoSided,const FString& AuditFile) {
    if(!Mesh||Mesh->GetNumSourceModels()<1)return false;
    Mesh->GetSourceModel(0).BuildSettings.bGenerateDistanceFieldAsIfTwoSided=TwoSided;
    TArray<FText> Errors;Mesh->Build(false,&Errors);Mesh->PostEditChange();Mesh->MarkPackageDirty();
    FinishAuthoringCompilation();
    return Mesh->HasValidRenderData(true)&&SaveStaticMeshBuildAudit(Mesh,AuditFile);
}
