#include "TruthAuthoringLibrary.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshAttributes.h"
#include "StaticMeshResources.h"
#include "Misc/FileHelper.h"
#include "TextureImportUtils.h"
#include "Engine/Texture2D.h"
#include "ImageCore.h"
#include "Serialization/JsonSerializer.h"

bool UTruthAuthoringLibrary::PrepareFoliageColorAtlas(UTexture2D* Texture,const FString& AuditFile) {
    if(!Texture||!Texture->SRGB)return false;
    FImage Source,Pixels;if(!Texture->Source.GetMipImage(Source,0))return false;
    if(Source.Format==ERawImageFormat::RGBA16) {
        // This source PNG contains sRGB code values. ImageCore's generic
        // RGBA16 conversion treats them as linear and would encode gamma twice.
        Pixels.Init(Source.SizeX,Source.SizeY,1,ERawImageFormat::BGRA8,EGammaSpace::sRGB);
        const uint16* Input=reinterpret_cast<const uint16*>(Source.RawData.GetData());
        for(int64 Index=0;Index<Pixels.RawData.Num();Index+=4) {
            Pixels.RawData[Index]=static_cast<uint8>((static_cast<uint32>(Input[Index+2])+128)/257);
            Pixels.RawData[Index+1]=static_cast<uint8>((static_cast<uint32>(Input[Index+1])+128)/257);
            Pixels.RawData[Index+2]=static_cast<uint8>((static_cast<uint32>(Input[Index])+128)/257);
            Pixels.RawData[Index+3]=static_cast<uint8>((static_cast<uint32>(Input[Index+3])+128)/257);
        }
    } else Source.CopyTo(Pixels,ERawImageFormat::BGRA8,EGammaSpace::sRGB);
    const TArray64<uint8> Before=Pixels.RawData;
    // Use majority-coverage texels as RGB seeds. Antialiased PNG edges contain
    // near-white RGB even at nonzero alpha; exact-zero-only infill misses them.
    // Alpha is restored afterwards, so this never expands the opacity mask.
    for(int64 Index=0;Index<Before.Num();Index+=4) {
        if(Before[Index+3]<128) {Pixels.RawData[Index]=255;Pixels.RawData[Index+1]=255;Pixels.RawData[Index+2]=255;Pixels.RawData[Index+3]=0;}
        else Pixels.RawData[Index+3]=255;
    }
    UE::TextureUtilitiesCommon::FillZeroAlphaPNGData(Pixels.SizeX,Pixels.SizeY,TSF_BGRA8,Pixels.RawData.GetData(),true);
    int64 Changed=0;int64 TransparentWhite=0;
    for(int64 Index=0;Index<Before.Num();Index+=4) {
        Pixels.RawData[Index+3]=Before[Index+3];
        if(Before[Index+3]>=128&&(Before[Index]!=Pixels.RawData[Index]||Before[Index+1]!=Pixels.RawData[Index+1]||Before[Index+2]!=Pixels.RawData[Index+2]))return false;
        if(Before[Index]!=Pixels.RawData[Index]||Before[Index+1]!=Pixels.RawData[Index+1]||Before[Index+2]!=Pixels.RawData[Index+2])++Changed;
        if(Pixels.RawData[Index+3]==0&&Pixels.RawData[Index]==255&&Pixels.RawData[Index+1]==255&&Pixels.RawData[Index+2]==255)++TransparentWhite;
    }
    Texture->Source.Init(Pixels);Texture->PostEditChange();Texture->MarkPackageDirty();
    auto Report=MakeShared<FJsonObject>();Report->SetNumberField(TEXT("changed_low_coverage_rgb_pixels"),Changed);Report->SetNumberField(TEXT("remaining_transparent_white_pixels"),TransparentWhite);
    Report->SetNumberField(TEXT("seed_minimum_alpha_8bit"),128);
    Report->SetNumberField(TEXT("width"),Pixels.SizeX);Report->SetNumberField(TEXT("height"),Pixels.SizeY);
    Report->SetNumberField(TEXT("source_imagecore_format"),static_cast<int32>(Source.Format));
    Report->SetStringField(TEXT("encoding"),TEXT("Source sRGB code values quantized to BGRA8 without an extra gamma encode"));
    Report->SetStringField(TEXT("texture"),Texture->GetPathName());Report->SetBoolField(TEXT("alpha_and_majority_coverage_rgb_preserved_after_8bit_conversion"),true);
    FString Text;FJsonSerializer::Serialize(Report,TJsonWriterFactory<>::Create(&Text));
    // White neighbouring opaque texels can legitimately extend white into the
    // transparent border; record that count rather than asserting it is zero.
    return FFileHelper::SaveStringToFile(Text,*AuditFile,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)
        &&FFileHelper::SaveArrayToFile(Before,*(AuditFile+TEXT(".original.bgra8")))
        &&FFileHelper::SaveArrayToFile(Pixels.RawData,*(AuditFile+TEXT(".prepared.bgra8")));
}

bool UTruthAuthoringLibrary::ExportMeshUvAudit(UStaticMesh* Mesh,const FString& AuditFile,int32 UVChannel) {
    if(!Mesh||Mesh->GetNumSourceModels()<1)return false;
    const FMeshDescription* Description=Mesh->GetMeshDescription(0);if(!Description)return false;
    const FStaticMeshConstAttributes Attributes(*Description);
    const auto UVs=Attributes.GetVertexInstanceUVs();if(UVChannel<0||UVs.GetNumChannels()<=UVChannel)return false;
    TArray<float> Values;Values.Reserve(Description->VertexInstances().Num()*2);
    for(const FVertexInstanceID Id:Description->VertexInstances().GetElementIDs()) {
        const FVector2f UV=UVs.Get(Id,UVChannel);if(!FMath::IsFinite(UV.X)||!FMath::IsFinite(UV.Y))return false;
        Values.Add(UV.X);Values.Add(UV.Y);
    }
    TArray<float> Positions;
    for(const FVertexID Id:Description->Vertices().GetElementIDs()) {
        const auto P=Description->GetVertexPosition(Id);Positions.Add(P.X);Positions.Add(P.Y);Positions.Add(P.Z);
    }
    TArray<float> Corners;
    for(const FTriangleID Triangle:Description->Triangles().GetElementIDs()) {
        const int32 Group=Description->GetTrianglePolygonGroup(Triangle).GetValue();
        for(const FVertexInstanceID Id:Description->GetTriangleVertexInstances(Triangle)) {
            const auto P=Description->GetVertexPosition(Description->GetVertexInstanceVertex(Id));const auto UV=UVs.Get(Id,UVChannel);
            Corners.Append({P.X,P.Y,P.Z,UV.X,UV.Y,static_cast<float>(Group)});
        }
    }
    if(UVs.GetNumChannels()>1&&Mesh->GetRenderData()&&Mesh->GetRenderData()->LODResources.Num()) {
        const auto& Buffers=Mesh->GetRenderData()->LODResources[0].VertexBuffers;TArray<float> Wind;
        for(uint32 I=0;I<Buffers.PositionVertexBuffer.GetNumVertices();++I) {
            const auto P=Buffers.PositionVertexBuffer.VertexPosition(I);const auto UV=Buffers.StaticMeshVertexBuffer.GetVertexUV(I,1);
            Wind.Append({P.X,P.Y,P.Z,UV.X,UV.Y});
        }
        if(!FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Wind.GetData()),Wind.Num()*sizeof(float)),*(AuditFile+TEXT(".uv1_compiled.f32"))))return false;
    }
    return FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Values.GetData()),Values.Num()*sizeof(float)),*AuditFile)
        &&FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Corners.GetData()),Corners.Num()*sizeof(float)),*(AuditFile+TEXT(".corners.f32")))
        &&FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(Positions.GetData()),Positions.Num()*sizeof(float)),*(AuditFile+TEXT(".positions.f32")));
}
