#include "TruthSimulation.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

bool ATruthSimulation::BuildGrassForms() {
    GrassForms.Empty();GrassFormsProvenance.Reset();GrassFormsWidth=GrassFormsHeight=0;
    if(FParse::Param(FCommandLine::Get(),TEXT("TTGrassLegacyForms")))return true;
    const auto Ground=LoadedScene->GetObjectField(TEXT("ground_materials"));const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Ground->TryGetObjectField(TEXT("grass_forms"),Spec))return true;
    auto Invalid=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GRASS_FORMS_INVALID"));return false;};
    const TSharedPtr<FJsonObject> *Cover=nullptr,*SourceRecord=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("landcover_raster"),Cover)||!(*Cover)->HasTypedField<EJson::Object>(TEXT("source"))||!LoadedScene->TryGetObjectField(TEXT("source"),SourceRecord)||!(*SourceRecord)->HasTypedField<EJson::String>(TEXT("raw_sha256")))return Invalid();
    if((*Spec)->GetStringField(TEXT("source_mask_sha256"))!=Ground->GetStringField(TEXT("mask_sha256"))||
       (*Spec)->GetStringField(TEXT("source_landcover_sha256"))!=(*Cover)->GetObjectField(TEXT("source"))->GetStringField(TEXT("sha256"))||
       (*Spec)->GetStringField(TEXT("source_osm_sha256"))!=(*SourceRecord)->GetStringField(TEXT("raw_sha256")))return Invalid();
    for(const auto& Pair:{TPair<FString,FString>(TEXT("source_natural_mask_sha256"),TEXT("natural_surfaces")),TPair<FString,FString>(TEXT("source_climate_sha256"),TEXT("ecology"))}) {
        FString Expected;const auto SourceOwner=Pair.Value==TEXT("ecology")?LoadedScene:Ground;const TSharedPtr<FJsonObject>* Source=nullptr;
        const bool HasSource=SourceOwner->TryGetObjectField(Pair.Value,Source),HasExpected=(*Spec)->TryGetStringField(Pair.Key,Expected);
        if(HasSource!=HasExpected||(HasSource&&(*Source)->GetStringField(TEXT("sha256"))!=Expected))return Invalid();
    }
    const FString Path=FPaths::ProjectDir()/(*Spec)->GetStringField(TEXT("file"));TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];FImage Image,BGRA;
    if(IFileManager::Get().FileSize(*Path)>2ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||
       !SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=(*Spec)->GetStringField(TEXT("sha256"))||
       !FImageUtils::DecompressImage(Bytes.GetData(),Bytes.Num(),Image))return Invalid();
    Image.CopyTo(BGRA,ERawImageFormat::BGRA8,Image.GammaSpace);
    if(BGRA.SizeX!=(*Spec)->GetIntegerField(TEXT("width"))||BGRA.SizeY!=(*Spec)->GetIntegerField(TEXT("height")))return Invalid();
    const int MaxForm=(*Spec)->GetIntegerField(TEXT("schema_version"))==2?4:3;
    for(const FColor& P:BGRA.AsBGRA8())if(P.R>MaxForm||P.G>30||P.B>2||P.A!=255)return Invalid();
    GrassFormsWidth=BGRA.SizeX;GrassFormsHeight=BGRA.SizeY;GrassForms.Reserve(GrassFormsWidth*GrassFormsHeight);
    for(const FColor& P:BGRA.AsBGRA8())GrassForms.Add(P.R);
    GrassFormsProvenance=*Spec;UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_FORMS width=%d height=%d"),GrassFormsWidth,GrassFormsHeight);return true;
}

int ATruthSimulation::GrassFormAt(double East,double North) const {
    if(GrassForms.IsEmpty())return 0;
    const double U=(East-GrassWest)/(GrassEast-GrassWest),V=(GrassNorth-North)/(GrassNorth-GrassSouth);
    if(U<0||V<0||U>=1||V>=1)return 0;
    return GrassForms[FMath::FloorToInt(V*GrassFormsHeight)*GrassFormsWidth+FMath::FloorToInt(U*GrassFormsWidth)];
}
