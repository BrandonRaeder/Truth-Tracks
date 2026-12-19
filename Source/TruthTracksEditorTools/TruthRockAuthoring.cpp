#include "TruthAuthoringLibrary.h"
#include "Engine/StaticMesh.h"
#include "MeshDescription.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"

bool UTruthAuthoringLibrary::ExportRockSupportMesh(UStaticMesh* Mesh,const FString& AuditFile) {
    if(!Mesh||Mesh->GetNumSourceModels()<1||!Mesh->GetSourceModel(0).BuildSettings.BuildScale3D.Equals(FVector::OneVector))return false;
    const auto* Description=Mesh->GetMeshDescription(0);if(!Description)return false;
    TSharedRef<FJsonObject> Root=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Vertices,Triangles;TMap<FVertexID,int32> Index;
    for(const FVertexID Id:Description->Vertices().GetElementIDs()){
        const FVector3f P=Description->GetVertexPosition(Id);Index.Add(Id,Vertices.Num());
        TArray<TSharedPtr<FJsonValue>> Row;Row.Add(MakeShared<FJsonValueNumber>(P.X/100.));Row.Add(MakeShared<FJsonValueNumber>(P.Y/100.));Row.Add(MakeShared<FJsonValueNumber>(P.Z/100.));
        Vertices.Add(MakeShared<FJsonValueArray>(Row));
    }
    for(const FTriangleID Id:Description->Triangles().GetElementIDs())for(const FVertexID Vertex:Description->GetTriangleVertices(Id))Triangles.Add(MakeShared<FJsonValueNumber>(Index[Vertex]));
    Root->SetArrayField(TEXT("vertices_ue_local_m"),Vertices);Root->SetArrayField(TEXT("triangles"),Triangles);
    // A serialized revision token makes stale placement proofs fail closed
    // after any reimport, even if the new geometry has identical bounds.
    Mesh->SetLightingGuid();Mesh->MarkPackageDirty();
    Root->SetStringField(TEXT("mesh_revision_guid"),Mesh->GetLightingGuid().ToString(EGuidFormats::DigitsWithHyphens));
    Root->SetStringField(TEXT("source"),TEXT("Imported StaticMesh LOD0 MeshDescription; BuildScale3D verified as one"));
    FString Text;return FJsonSerializer::Serialize(Root,TJsonWriterFactory<>::Create(&Text))&&FFileHelper::SaveStringToFile(Text,*AuditFile);
}
