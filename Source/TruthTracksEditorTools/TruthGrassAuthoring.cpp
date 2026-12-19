#include "TruthAuthoringLibrary.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshAttributes.h"
#include "MeshDescription.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "StaticMeshResources.h"

bool UTruthAuthoringLibrary::BuildGrassLODs(UStaticMesh* Mesh,const FString& AuditFile) {
    if(!Mesh||!Mesh->GetMeshDescription(0))return false;
    const FMeshDescription Original=*Mesh->GetMeshDescription(0);
    // Keep complete disconnected blades: generic mesh reduction can blend the
    // attachment UVs between leaves and invalidate terrain contact/wind roots.
    const int Divisors[]={1,4,16,64,128};
    const float Screens[]={1.f,.28f,.14f,.065f,.025f};
    Mesh->SetNumSourceModels(5);Mesh->bAutoComputeLODScreenSize=false;
    TArray<TSharedPtr<FJsonValue>> Levels;
    for(int Level=0;Level<5;++Level) {
        FMeshDescription D=Original;FStaticMeshAttributes A(D);
        auto UV=A.GetVertexInstanceUVs();auto Positions=A.GetVertexPositions();
        if(UV.GetNumChannels()<3)return false;
        TArray<FTriangleID> Remove;
        for(auto Triangle:D.Triangles().GetElementIDs()) {
            const auto VI=D.GetTriangleVertexInstances(Triangle)[0];
            // UV2.y is constant per complete blade and deterministic after import.
            uint32 Key=uint32(FMath::RoundToInt(UV.Get(VI,2).Y*997));
            Key^=Key>>16;Key*=0x7feb352du;Key^=Key>>15;Key*=0x846ca68bu;Key^=Key>>16;
            if(Key%Divisors[Level])Remove.Add(Triangle);
        }
        if(Level)D.DeleteTriangles(Remove);
        if(D.Triangles().Num()==0)return false;
        FElementIDRemappings Remap;D.Compact(Remap);
        auto& Source=Mesh->GetSourceModel(Level);
        Source.BuildSettings=Mesh->GetSourceModel(0).BuildSettings;
        Source.BuildSettings.bUseFullPrecisionUVs=true;
        Source.ReductionSettings.PercentTriangles=1.f;Source.ReductionSettings.PercentVertices=1.f;
        Source.ScreenSize.Default=Screens[Level];
        auto Row=MakeShared<FJsonObject>();Row->SetNumberField(TEXT("lod"),Level);
        Row->SetNumberField(TEXT("triangles"),D.Triangles().Num());Row->SetNumberField(TEXT("retention_divisor"),Divisors[Level]);
        Row->SetNumberField(TEXT("screen_size"),Screens[Level]);Levels.Add(MakeShared<FJsonValueObject>(Row));
        Mesh->CreateMeshDescription(Level,MoveTemp(D));Mesh->CommitMeshDescription(Level);
    }
    TArray<FText> Errors;Mesh->Build(false,&Errors);Mesh->PostEditChange();Mesh->MarkPackageDirty();
    if(!Errors.IsEmpty()||!Mesh->HasValidRenderData(true)||Mesh->GetRenderData()->LODResources.Num()!=5)return false;
    // Every compiled lower-LOD position and attachment must be an exact member
    // of LOD0. This catches simplification and half-precision UV regressions.
    const auto& Base=Mesh->GetRenderData()->LODResources[0].VertexBuffers;
    TMap<FIntVector,TArray<uint32>> Lookup;
    auto Key=[](FVector3f P){return FIntVector(FMath::RoundToInt(P.X*10000),FMath::RoundToInt(P.Y*10000),FMath::RoundToInt(P.Z*10000));};
    for(uint32 I=0;I<Base.PositionVertexBuffer.GetNumVertices();++I)Lookup.FindOrAdd(Key(Base.PositionVertexBuffer.VertexPosition(I))).Add(I);
    int Checked=0;
    for(int L=1;L<5;++L) {
        const auto& Buffers=Mesh->GetRenderData()->LODResources[L].VertexBuffers;
        for(uint32 I=0;I<Buffers.PositionVertexBuffer.GetNumVertices();++I) {
            const auto* Candidates=Lookup.Find(Key(Buffers.PositionVertexBuffer.VertexPosition(I)));if(!Candidates)return false;
            bool Match=false;
            for(uint32 J:*Candidates) {
                bool Same=true;for(int C=0;C<3;++C)Same&=Buffers.StaticMeshVertexBuffer.GetVertexUV(I,C).Equals(Base.StaticMeshVertexBuffer.GetVertexUV(J,C),.00001f);
                Match|=Same;
            }
            if(!Match)return false;++Checked;
        }
        Levels[L]->AsObject()->SetNumberField(TEXT("compiled_triangles"),Mesh->GetRenderData()->LODResources[L].GetNumTriangles());
    }
    auto Audit=MakeShared<FJsonObject>();Audit->SetStringField(TEXT("mesh"),Mesh->GetPathName());Audit->SetArrayField(TEXT("levels"),Levels);
    Audit->SetNumberField(TEXT("compiled_subset_vertices_checked"),Checked);Audit->SetBoolField(TEXT("passed"),Checked>0);
    Audit->SetStringField(TEXT("model"),TEXT("Nested deterministic complete-blade subsets; LOD0 geometry and all retained root/wind UVs unchanged. Density reduces with distance; not botanical calibration."));
    FString Text;FJsonSerializer::Serialize(Audit,TJsonWriterFactory<>::Create(&Text));
    return Checked>0&&FFileHelper::SaveStringToFile(Text,*AuditFile,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}

bool UTruthAuthoringLibrary::PrepareGrassMesh(UStaticMesh* Mesh,const FString& AuditFile) {
    if(!Mesh)return false;
    auto* Description=Mesh->GetMeshDescription(0);if(!Description)return false;
    FStaticMeshAttributes Attributes(*Description);auto Positions=Attributes.GetVertexPositions();auto UVs=Attributes.GetVertexInstanceUVs();
    TMap<FVertexID,int> Indices;TArray<int> Parents;TMap<FIntVector,int> Welded;
    auto Root=[&](int I){while(Parents[I]!=I){Parents[I]=Parents[Parents[I]];I=Parents[I];}return I;};
    for(auto ID:Description->Vertices().GetElementIDs()) {
        const auto P=Positions[ID];const int I=Parents.Num();Parents.Add(I);Indices.Add(ID,I);
        const FIntVector Key(FMath::RoundToInt(P.X*10000),FMath::RoundToInt(P.Y*10000),FMath::RoundToInt(P.Z*10000));
        if(const auto* Other=Welded.Find(Key))Parents[I]=Root(*Other);else Welded.Add(Key,I);
    }
    for(auto ID:Description->Triangles().GetElementIDs()) {
        const auto V=Description->GetTriangleVertices(ID);
        for(int I=1;I<3;++I)Parents[Root(Indices[V[I]])]=Root(Indices[V[0]]);
    }
    TMap<int,TArray<FVertexID>> Blades;for(const auto& Pair:Indices)Blades.FindOrAdd(Root(Pair.Value)).Add(Pair.Key);
    UVs.SetNumChannels(3);
    TArray<TSharedPtr<FJsonValue>> Items;double OldRootMin=1,OldRootMax=0;int Vertices=0;
    TMap<FIntVector,FVector> ExpectedRoot;TMap<FIntVector,double> ExpectedHeight;
    auto PositionKey=[](FVector P){return FIntVector(FMath::RoundToInt(P.X*10000),FMath::RoundToInt(P.Y*10000),FMath::RoundToInt(P.Z*10000));};
    // Sorted roots make the audit and per-blade color independent of TMap order.
    TArray<int> Keys;Blades.GetKeys(Keys);Keys.Sort();
    for(int Key:Keys) {
        const auto& Blade=Blades[Key];double Low=DBL_MAX,High=-DBL_MAX;
        for(auto ID:Blade){Low=FMath::Min(Low,double(Positions[ID].Z));High=FMath::Max(High,double(Positions[ID].Z));}
        // Includes tall wetland graminoids; offsets retain full-precision cm.
        if(High-Low<1||High-Low>150)return false;
        FVector Base=FVector::ZeroVector,Ends[2];int Count=0;
        for(auto ID:Blade)if(FMath::Abs(Positions[ID].Z-Low)<.0001){const auto VI=Description->GetVertexVertexInstanceIDs(ID)[0];const int Side=UVs.Get(VI,0).X<.5?0:1;Ends[Side]=FVector(Positions[ID]);Base+=FVector(Positions[ID]);++Count;}
        if(Count!=2)return false;Base/=Count;
        auto Item=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> RootJson;
        for(double Value:{Base.X,Base.Y,Base.Z})RootJson.Add(MakeShared<FJsonValueNumber>(Value));
        Item->SetArrayField(TEXT("root_cm"),RootJson);Item->SetNumberField(TEXT("height_cm"),High-Low);
        TArray<TSharedPtr<FJsonValue>> VertexJson,AttachmentJson;
        for(auto ID:Blade) {
            const auto FirstVI=Description->GetVertexVertexInstanceIDs(ID)[0];
            const FVector P(Positions[ID]),Attachment=FMath::Lerp(Ends[0],Ends[1],double(UVs.Get(FirstVI,0).X)),Offset=P-Attachment;
            ExpectedRoot.Add(PositionKey(P),Attachment);ExpectedHeight.Add(PositionKey(P),High-Low);
            for(auto VI:Description->GetVertexVertexInstanceIDs(ID)) {
                if(FMath::Abs(P.Z-Low)<.0001){OldRootMin=FMath::Min(OldRootMin,double(UVs.Get(VI,0).Y));OldRootMax=FMath::Max(OldRootMax,double(UVs.Get(VI,0).Y));}
                UVs.Set(VI,0,FVector2f(UVs.Get(VI,0).X,(P.Z-Low)/(High-Low)));
                UVs.Set(VI,1,FVector2f(Offset.X,Offset.Y));
                UVs.Set(VI,2,FVector2f(Offset.Z,double(Key%997)/997.));
            }
            TArray<TSharedPtr<FJsonValue>> XYZ;for(double Value:{P.X,P.Y,P.Z})XYZ.Add(MakeShared<FJsonValueNumber>(Value));VertexJson.Add(MakeShared<FJsonValueArray>(XYZ));++Vertices;
            TArray<TSharedPtr<FJsonValue>> RootXYZ;for(double Value:{Attachment.X,Attachment.Y,Attachment.Z})RootXYZ.Add(MakeShared<FJsonValueNumber>(Value));AttachmentJson.Add(MakeShared<FJsonValueArray>(RootXYZ));
        }
        Item->SetArrayField(TEXT("vertices_cm"),VertexJson);Item->SetArrayField(TEXT("attachments_cm"),AttachmentJson);Items.Add(MakeShared<FJsonValueObject>(Item));
    }
    Mesh->GetSourceModel(0).BuildSettings.bUseFullPrecisionUVs=true;
    Mesh->CommitMeshDescription(0);Mesh->SetPositiveBoundsExtension(FVector(3,3,50));Mesh->SetNegativeBoundsExtension(FVector(3,3,50));
    TArray<FText> Errors;Mesh->Build(false,&Errors);Mesh->PostEditChange();Mesh->MarkPackageDirty();
    if(!Mesh->HasValidRenderData(true))return false;
    const auto& Buffers=Mesh->GetRenderData()->LODResources[0].VertexBuffers;
    double OffsetError=0,WeightError=0,RootWeight=0;int RootVertices=0;
    for(uint32 I=0;I<Buffers.PositionVertexBuffer.GetNumVertices();++I) {
        const FVector P(Buffers.PositionVertexBuffer.VertexPosition(I));const auto Key=PositionKey(P);
        const auto* Base=ExpectedRoot.Find(Key);if(!Base)return false;
        const auto XY=Buffers.StaticMeshVertexBuffer.GetVertexUV(I,1),Z=Buffers.StaticMeshVertexBuffer.GetVertexUV(I,2),UV=Buffers.StaticMeshVertexBuffer.GetVertexUV(I,0);
        OffsetError=FMath::Max(OffsetError,(P-FVector(XY.X,XY.Y,Z.X)-*Base).Length());
        WeightError=FMath::Max(WeightError,FMath::Abs(UV.Y-(P.Z-Base->Z)/ExpectedHeight[Key]));
        if(FMath::Abs(P.Z-Base->Z)<.0001){++RootVertices;RootWeight=FMath::Max(RootWeight,double(FMath::Abs(UV.Y)));}
    }
    auto Audit=MakeShared<FJsonObject>();Audit->SetNumberField(TEXT("blades"),Items.Num());Audit->SetNumberField(TEXT("vertices"),Vertices);
    Audit->SetNumberField(TEXT("imported_root_uv0_y_min"),OldRootMin);Audit->SetNumberField(TEXT("imported_root_uv0_y_max"),OldRootMax);
    Audit->SetNumberField(TEXT("built_offset_error_cm"),OffsetError);Audit->SetNumberField(TEXT("built_height_weight_error"),WeightError);
    Audit->SetNumberField(TEXT("built_root_wind_weight_max"),RootWeight);Audit->SetNumberField(TEXT("built_root_vertices_checked"),RootVertices);
    Audit->SetStringField(TEXT("uv0"),TEXT("cross-blade U; actual normalized height, zero at root"));
    Audit->SetStringField(TEXT("uv1"),TEXT("actual imported local vertex-minus-root XY centimetres"));
    Audit->SetStringField(TEXT("uv2"),TEXT("actual imported local vertex-minus-root Z centimetres; blade color random"));
    Audit->SetArrayField(TEXT("geometry"),Items);FString Text;FJsonSerializer::Serialize(Audit,TJsonWriterFactory<>::Create(&Text));
    return OffsetError<.0001&&WeightError<.00001&&RootWeight==0&&RootVertices>0&&FFileHelper::SaveStringToFile(Text,*AuditFile,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
