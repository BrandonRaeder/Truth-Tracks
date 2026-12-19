// SPDX-License-Identifier: MIT
#include "TruthCloudNoiseLibrary.h"
#include "Engine/VolumeTexture.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "PixelFormat.h"

bool UTruthCloudNoiseLibrary::FillCloudNoise(UVolumeTexture* Target,const FString& RawFilename,int32 Dimension) {
#if WITH_EDITOR
    if(!Target||(Dimension!=128&&Dimension!=32))return false;
    const FString Expected=Dimension==128?TEXT("/Game/Materials/Textures/T_TruthCloudShape128.T_TruthCloudShape128"):TEXT("/Game/Materials/Textures/T_TruthCloudErosion32.T_TruthCloudErosion32");
    if(Target->GetPathName()!=Expected)return false;
    FString Path=FPaths::ConvertRelativePathToFull(RawFilename);FPaths::NormalizeFilename(Path);
    FString Allowed=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("Diagnostics/cloud_noise"));FPaths::NormalizeDirectoryName(Allowed);
    if(!Path.StartsWith(Allowed+TEXT("/"),ESearchCase::IgnoreCase)||Path.Contains(TEXT("/../")))return false;
    TArray<uint8> Bytes;
    if(!FFileHelper::LoadFileToArray(Bytes,*Path)||Bytes.Num()!=Dimension*Dimension*Dimension*4)return false;
    const bool Passed=Target->UpdateSourceFromFunction([&](int32 X,int32 Y,int32 Z,void* Output){
        FMemory::Memcpy(Output,Bytes.GetData()+(((Z*Dimension+Y)*Dimension+X)*4),4);
    },Dimension,Dimension,Dimension,TSF_BGRA8);
    if(!Passed)return false;
    Target->PreEditChange(nullptr);
    Target->SetModernSettingsForNewOrChangedTexture();
    Target->SRGB=false;Target->CompressionSettings=TC_VectorDisplacementmap;
    Target->MipGenSettings=TMGS_SimpleAverage;Target->NeverStream=true;
    Target->Filter=TF_Trilinear;Target->AddressMode=TA_Wrap;
    Target->PostEditChange();Target->BlockOnAnyAsyncBuild();Target->MarkPackageDirty();return true;
#else
    return false;
#endif
}

FIntVector UTruthCloudNoiseLibrary::GetCloudNoiseDimensions(UVolumeTexture* Target) {
#if WITH_EDITOR
    // GetSize* deliberately returns a checkerboard placeholder until an
    // editor platform-data build completes. This is an audit, not a preview.
    if(Target)Target->BlockOnAnyAsyncBuild();
#endif
    return Target?FIntVector(Target->GetSizeX(),Target->GetSizeY(),Target->GetSizeZ()):FIntVector::ZeroValue;
}
FIntVector UTruthCloudNoiseLibrary::GetCloudNoiseSourceDimensions(UVolumeTexture* Target) {
#if WITH_EDITORONLY_DATA
    if(Target)return FIntVector(Target->Source.GetSizeX(),Target->Source.GetSizeY(),Target->Source.GetNumSlices());
#endif
    return FIntVector::ZeroValue;
}
int32 UTruthCloudNoiseLibrary::GetCloudNoiseMipCount(UVolumeTexture* Target) {return Target?Target->GetNumMips():0;}
FString UTruthCloudNoiseLibrary::GetCloudNoisePixelFormat(UVolumeTexture* Target) {return Target?GetPixelFormatString(Target->GetPixelFormat()):TEXT("None");}
