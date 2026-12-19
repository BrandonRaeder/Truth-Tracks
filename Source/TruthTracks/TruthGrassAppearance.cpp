#include "TruthSimulation.h"
#include "Engine/Texture2D.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "ImageUtils.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString GrassSourceHash(const FString& Path) {
    TUniquePtr<FArchive> Reader(IFileManager::Get().CreateFileReader(*Path));
    if(!Reader||Reader->TotalSize()>512ll*1024*1024)return FString();
    SHA256_CTX Context;bool Valid=SHA256_Init(&Context)==1;
    TArray<uint8> Buffer;Buffer.SetNumUninitialized(1024*1024);
    while(Valid&&Reader->Tell()<Reader->TotalSize()) {
        const int64 Count=FMath::Min<int64>(Buffer.Num(),Reader->TotalSize()-Reader->Tell());
        Reader->Serialize(Buffer.GetData(),Count);Valid=!Reader->IsError()&&SHA256_Update(&Context,Buffer.GetData(),Count)==1;
    }
    uint8 Hash[SHA256_DIGEST_LENGTH];
    Valid=Valid&&SHA256_Final(Hash,&Context)==1;
    return Valid?BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower():FString();
}
}

bool ATruthSimulation::BuildGrassAppearance() {
    GrassAppearanceTexture=nullptr;GrassMaterial->SetScalarParameterValue(TEXT("GrassAppearanceEnabled"),0);
    const auto Ground=LoadedScene->GetObjectField(TEXT("ground_materials"));const TSharedPtr<FJsonObject>* Style=nullptr;
    if(!Ground->TryGetObjectField(TEXT("grass_appearance"),Style))return true;
    auto Invalid=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GRASS_APPEARANCE_INVALID"));return false;};
    if((*Style)->GetStringField(TEXT("source_mask_sha256"))!=Ground->GetStringField(TEXT("mask_sha256")))return Invalid();
    FString NaturalHash;
    if((*Style)->TryGetStringField(TEXT("source_natural_mask_sha256"),NaturalHash)) {
        const TSharedPtr<FJsonObject>* Natural=nullptr;
        if(!Ground->TryGetObjectField(TEXT("natural_surfaces"),Natural)||(*Natural)->GetStringField(TEXT("sha256"))!=NaturalHash)return Invalid();
    }
    FString ImagePath;
    if(!TerrainData||!TerrainData->TryGetStringField(TEXT("imagery_file"),ImagePath)||GrassSourceHash(FPaths::ProjectDir()/ImagePath)!=(*Style)->GetStringField(TEXT("source_imagery_sha256")))return Invalid();
    const FString Path=FPaths::ProjectDir()/(*Style)->GetStringField(TEXT("file"));TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];
    if(IFileManager::Get().FileSize(*Path)>2ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||!SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=(*Style)->GetStringField(TEXT("sha256")))return Invalid();
    GrassAppearanceTexture=FImageUtils::ImportBufferAsTexture2D(Bytes);
    if(!GrassAppearanceTexture||GrassAppearanceTexture->GetSizeX()!=(*Style)->GetIntegerField(TEXT("width"))||GrassAppearanceTexture->GetSizeY()!=(*Style)->GetIntegerField(TEXT("height")))return Invalid();
    GrassAppearanceTexture->SRGB=false;GrassAppearanceTexture->AddressX=TA_Clamp;GrassAppearanceTexture->AddressY=TA_Clamp;GrassAppearanceTexture->UpdateResource();
    GrassMaterial->SetTextureParameterValue(TEXT("GrassAppearance"),GrassAppearanceTexture);GrassMaterial->SetScalarParameterValue(TEXT("GrassAppearanceEnabled"),1);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_APPEARANCE width=%d height=%d"),GrassAppearanceTexture->GetSizeX(),GrassAppearanceTexture->GetSizeY());return true;
}
