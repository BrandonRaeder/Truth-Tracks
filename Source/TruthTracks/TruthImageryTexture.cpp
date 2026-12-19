#include "TruthImageryTexture.h"
#include "Engine/Texture2D.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
#include "TextureResource.h"
#include "RenderingThread.h"
#include "RHI.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString Hash(const uint8* Data,int64 Size) {
    uint8 Digest[SHA256_DIGEST_LENGTH];
    if(!SHA256(Data,Size,Digest))return {};
    return BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower();
}
TArray<FImage> Mips(FImage&& Base) {
    TArray<FImage> Result;Result.Add(MoveTemp(Base));
    while(Result.Last().SizeX>1||Result.Last().SizeY>1) {
        const auto& Previous=Result.Last();FImage Next;
        // ImageCore filters in linear light; clamped edges and Box avoid
        // ringing. Its resampler also covers odd-sized edge pixels.
        FImageCore::ResizeImageAllocDest(Previous,Next,FMath::Max(1,Previous.SizeX/2),FMath::Max(1,Previous.SizeY/2),FImageCore::EResizeImageFilter::Box);
        Result.Add(MoveTemp(Next));
    }
    return Result;
}
bool SelfTest() {
    FImage Checker(2,2,ERawImageFormat::BGRA8,EGammaSpace::sRGB);
    Checker.AsBGRA8()[0]=Checker.AsBGRA8()[3]=FColor::Black;
    Checker.AsBGRA8()[1]=Checker.AsBGRA8()[2]=FColor::White;
    const auto Chain=Mips(MoveTemp(Checker));const auto P=Chain.Last().AsBGRA8()[0];
    if(Chain.Num()!=2||P.R<187||P.R>189||P.G!=P.R||P.B!=P.R||P.A!=255)return false;
    // An isolated final-column sample must survive odd-size reduction.
    FImage Odd(3,1,ERawImageFormat::BGRA8,EGammaSpace::sRGB);
    Odd.AsBGRA8()[0]=Odd.AsBGRA8()[1]=FColor::Black;Odd.AsBGRA8()[2]=FColor::White;
    const auto OddChain=Mips(MoveTemp(Odd));const auto Q=OddChain.Last().AsBGRA8()[0];
    if(OddChain.Num()!=2||Q.R<155||Q.R>157||Q.A!=255)return false;
    FImage Thin(1,17,ERawImageFormat::BGRA8,EGammaSpace::sRGB);
    for(auto& C:Thin.AsBGRA8())C=FColor(29,143,211,255);
    const auto ThinChain=Mips(MoveTemp(Thin));
    if(ThinChain.Num()!=5)return false;
    for(const auto& Level:ThinChain)for(const auto& C:Level.AsBGRA8())if(C!=FColor(29,143,211,255))return false;
    return true;
}
}

UTexture2D* TruthImportImagery(TArrayView64<const uint8> Bytes,const TCHAR* Role) {
    const bool Legacy=FParse::Param(FCommandLine::Get(),TEXT("TTLegacyImageryMips"));
    const bool Audit=FParse::Param(FCommandLine::Get(),TEXT("TTImageryMipAudit"));
    if(Legacy) {
        auto* Texture=FImageUtils::ImportBufferAsTexture2D(Bytes);
        if(Texture)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_IMAGERY_MIPS role=%s mode=legacy width=%d height=%d mips=%d"),Role,Texture->GetSizeX(),Texture->GetSizeY(),Texture->GetNumMips());
        return Texture;
    }
    FImage Source;
    if(!FImageUtils::DecompressImage(Bytes.GetData(),Bytes.Num(),Source)||Source.SizeX<1||Source.SizeY<1||Source.SizeX>8192||Source.SizeY>8192||Source.NumSlices!=1||Source.Format!=ERawImageFormat::BGRA8||Source.GammaSpace!=EGammaSpace::sRGB) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_IMAGERY_MIPS_INVALID role=%s reason=unsupported_rgb_image"),Role);return nullptr;
    }
    const FString SourcePixels=Hash(Source.RawData.GetData(),Source.RawData.Num());
    auto Chain=Mips(MoveTemp(Source));
    auto* Texture=UTexture2D::CreateTransient(Chain[0].SizeX,Chain[0].SizeY,PF_B8G8R8A8);
    if(!Texture)return nullptr;
    Texture->SRGB=true;Texture->NeverStream=true;Texture->Filter=TF_Trilinear;Texture->AddressX=TA_Clamp;Texture->AddressY=TA_Clamp;
    auto* Platform=Texture->GetPlatformData();int64 Total=0;TArray<TSharedPtr<FJsonValue>> Levels;
    for(int32 I=0;I<Chain.Num();++I) {
        const auto& Image=Chain[I];
        if(I>0)Platform->Mips.Add(new FTexture2DMipMap(Image.SizeX,Image.SizeY,1));
        auto& Mip=Platform->Mips[I];Mip.BulkData.Lock(LOCK_READ_WRITE);
        void* Data=Mip.BulkData.Realloc(Image.RawData.Num());FMemory::Memcpy(Data,Image.RawData.GetData(),Image.RawData.Num());
        Mip.BulkData.Unlock();Total+=Image.RawData.Num();
        if(Audit) {
            auto Item=MakeShared<FJsonObject>();Item->SetNumberField(TEXT("width"),Image.SizeX);Item->SetNumberField(TEXT("height"),Image.SizeY);
            Item->SetNumberField(TEXT("bytes"),Image.RawData.Num());Item->SetStringField(TEXT("sha256"),Hash(Image.RawData.GetData(),Image.RawData.Num()));
            Levels.Add(MakeShared<FJsonValueObject>(Item));
        }
    }
    Texture->UpdateResource();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_IMAGERY_MIPS role=%s mode=linear_box width=%d height=%d mips=%d bytes=%lld"),Role,Chain[0].SizeX,Chain[0].SizeY,Chain.Num(),Total);
    if(Audit) {
        // Audit only: wait for actual GPU texture allocation and inspect its
        // mip count. This does not claim pixel/readback or sampler-LOD proof.
        uint32 GpuMips=0;
        ENQUEUE_RENDER_COMMAND(TruthImageryMipCount)([Texture,&GpuMips](FRHICommandListImmediate&){
            auto* Resource=Texture->GetResource();if(Resource&&Resource->TextureRHI.IsValid())GpuMips=Resource->TextureRHI->GetDesc().NumMips;
        });
        FlushRenderingCommands();
        const bool Tests=SelfTest();
        auto Record=MakeShared<FJsonObject>();Record->SetStringField(TEXT("role"),Role);Record->SetStringField(TEXT("source_sha256"),Hash(Bytes.GetData(),Bytes.Num()));
        Record->SetStringField(TEXT("source_decoded_bgra_sha256"),SourcePixels);Record->SetArrayField(TEXT("levels"),Levels);
        Record->SetNumberField(TEXT("gpu_mips"),GpuMips);Record->SetNumberField(TEXT("total_bytes"),Total);Record->SetBoolField(TEXT("self_tests_passed"),Tests);
        Record->SetBoolField(TEXT("passed"),Tests&&GpuMips==uint32(Chain.Num())&&SourcePixels==Levels[0]->AsObject()->GetStringField(TEXT("sha256")));
        FString Text;auto Writer=TJsonWriterFactory<>::Create(&Text);FJsonSerializer::Serialize(Record,Writer);
        const FString Folder=FPaths::ProjectSavedDir()/TEXT("ImageryMips");IFileManager::Get().MakeDirectory(*Folder,true);
        const bool Saved=FFileHelper::SaveStringToFile(Text,*(Folder/(FString(Role)+TEXT("_")+Record->GetStringField(TEXT("source_sha256")).Left(16)+TEXT(".json"))));
        if(!Saved||!Record->GetBoolField(TEXT("passed")))UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_IMAGERY_MIPS_INVALID role=%s reason=audit"),Role);
    }
    return Texture;
}
