#include "TruthSimulation.h"
#include "TruthLakeBedData.h"
#include "Engine/Texture2D.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "LandscapeProxy.h"
#include "HAL/IConsoleManager.h"
#include "Misc/CommandLine.h"
#include "Misc/Compression.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString Digest(const TArray<uint8>& Bytes){uint8 Hash[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),Hash);return BytesToHex(Hash,sizeof(Hash)).ToLower();}
template<class T> void Append(TArray<uint8>& Bytes,const T& V){static_assert(PLATFORM_LITTLE_ENDIAN,"Wetness format requires little-endian serialization");Bytes.Append(reinterpret_cast<const uint8*>(&V),sizeof(V));}
FString WaterDigest(const TArray<TSharedPtr<FJsonValue>>& Bodies){
    TArray<uint8> Bytes;Append(Bytes,uint32(Bodies.Num()));
    for(const auto& Value:Bodies){const auto Body=Value->AsObject();FTCHARToUTF8 Id(*Body->GetStringField(TEXT("id")));Append(Bytes,uint32(Id.Length()));Bytes.Append(reinterpret_cast<const uint8*>(Id.Get()),Id.Length());
        Append(Bytes,Body->GetNumberField(TEXT("water_level_local_m")));const auto& Regions=Body->GetArrayField(TEXT("regions"));Append(Bytes,uint32(Regions.Num()));
        for(const auto& R:Regions){const auto Region=R->AsObject();const auto& Holes=Region->GetArrayField(TEXT("holes"));Append(Bytes,uint32(Holes.Num()+1));
            auto Ring=[&](const TArray<TSharedPtr<FJsonValue>>& Points){Append(Bytes,uint32(Points.Num()));for(const auto& P:Points){const auto& XY=P->AsArray();Append(Bytes,XY[0]->AsNumber());Append(Bytes,XY[1]->AsNumber());}};
            Ring(Region->GetArrayField(TEXT("exterior")));for(const auto& Hole:Holes)Ring(Hole->AsArray());
        }
    }return Digest(Bytes);
}
float FilmEnabled(){return FParse::Param(FCommandLine::Get(),TEXT("TTWetFilmOff"))?0.f:1.f;}
}

FString TruthLakeWaterDigest(const TArray<TSharedPtr<FJsonValue>>& Bodies){return WaterDigest(Bodies);}

bool ATruthSimulation::BuildLakeWetness(){
    LakeWetnessTexture=nullptr;bLakeWetFilm=FParse::Param(FCommandLine::Get(),TEXT("TTWetFilm"));
    const TSharedPtr<FJsonObject>* Spec=nullptr;if(!LoadedScene->TryGetObjectField(TEXT("lake_wetness"),Spec)){bLakeWetFilm=false;return true;}
    bool Requested=false;(*Spec)->TryGetBoolField(TEXT("enable_material"),Requested);bLakeWetFilm|=Requested;
    auto Fail=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WETNESS_INVALID"));return false;};
    const auto Ground=LoadedScene->GetObjectField(TEXT("ground_materials"));
    const TSharedPtr<FJsonObject>* Inland=nullptr;TArray<TSharedPtr<FJsonValue>> EmptyBodies;
    const auto& Bodies=LoadedScene->TryGetObjectField(TEXT("inland_water"),Inland)?(*Inland)->GetArrayField(TEXT("bodies")):EmptyBodies;
    double Version=0;if(!(*Spec)->TryGetNumberField(TEXT("version"),Version)||(Version!=1&&Version!=2))return Fail();
    const bool HasStage=Version==2;double StageOwner=0,StageMin=0,StageMax=0;
    if(HasStage){const TSharedPtr<FJsonObject>* Stage=nullptr;FString Hash,Day,Datum;
        const TArray<TSharedPtr<FJsonValue>>* Range=nullptr;
        if(!LoadedScene->TryGetObjectField(TEXT("wetland_hydrology"),Stage)||
           !(*Spec)->TryGetStringField(TEXT("source_stage_sha256"),Hash)||Hash!=(*Stage)->GetStringField(TEXT("sha256"))||
           !(*Spec)->TryGetStringField(TEXT("surface_day"),Day)||Day!=(*Stage)->GetStringField(TEXT("surface_day"))||
           !(*Spec)->TryGetStringField(TEXT("vertical_datum"),Datum)||Datum!=(*Stage)->GetStringField(TEXT("vertical_datum"))||
           Datum!=TerrainData->GetStringField(TEXT("vertical_datum"))||Datum!=LoadedScene->GetObjectField(TEXT("origin"))->GetStringField(TEXT("vertical_datum"))||
           !(*Spec)->TryGetNumberField(TEXT("stage_body_index_plus_one"),StageOwner)||StageOwner!=Bodies.Num()+1||
           !(*Spec)->TryGetArrayField(TEXT("stage_level_range_local_m"),Range)||Range->Num()!=2)return Fail();
        StageMin=(*Range)[0]->AsNumber();StageMax=(*Range)[1]->AsNumber();
        if(!FMath::IsFinite(StageMin)||!FMath::IsFinite(StageMax)||StageMin>StageMax||FMath::Abs(StageMin)>100||FMath::Abs(StageMax)>100)return Fail();
    }
    if((*Spec)->GetStringField(TEXT("source_mask_sha256"))!=Ground->GetStringField(TEXT("mask_sha256"))||(*Spec)->GetStringField(TEXT("source_water_sha256"))!=WaterDigest(Bodies))return Fail();
    const TSharedPtr<FJsonObject>* Natural=nullptr;FString Expected;
    if(Ground->TryGetObjectField(TEXT("natural_surfaces"),Natural)!=(*Spec)->TryGetStringField(TEXT("source_natural_mask_sha256"),Expected)||
        (Natural&&(*Natural)->GetStringField(TEXT("sha256"))!=Expected))return Fail();
    TArray<uint8> Heights;Heights.Reserve(TerrainData->GetArrayField(TEXT("heights_m")).Num()*sizeof(double));
    for(const auto& Value:TerrainData->GetArrayField(TEXT("heights_m")))Append(Heights,Value->AsNumber());
    if(Digest(Heights)!=(*Spec)->GetStringField(TEXT("source_rendered_dem_sha256")))return Fail();
    const FString Path=FPaths::ProjectDir()/(*Spec)->GetStringField(TEXT("file"));TArray<uint8> Bytes;
    if(IFileManager::Get().FileSize(*Path)>32ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||Bytes.Num()<16||Digest(Bytes)!=(*Spec)->GetStringField(TEXT("sha256"))||FMemory::Memcmp(Bytes.GetData(),HasStage?"TTWET002":"TTWET001",8))return Fail();
    uint32 W,H;FMemory::Memcpy(&W,Bytes.GetData()+8,4);FMemory::Memcpy(&H,Bytes.GetData()+12,4);
    if(W!=(*Spec)->GetIntegerField(TEXT("width"))||H!=(*Spec)->GetIntegerField(TEXT("height"))||W<2||H<2||W>1024||H>1024)return Fail();
    TArray<uint8> Raw;Raw.SetNumUninitialized(W*H*16);
    if(!FCompression::UncompressMemory(NAME_Zlib,Raw.GetData(),Raw.Num(),Bytes.GetData()+16,Bytes.Num()-16))return Fail();
    int32 Supported=0;
    for(uint32 I=0;I<W*H;++I){float P[4];FMemory::Memcpy(P,Raw.GetData()+I*16,16);
        for(float V:P)if(!FMath::IsFinite(V))return Fail();
        if(P[1]<0||P[1]>8.00001||P[2]<0||P[2]>1||P[3]<0||P[3]>Bodies.Num()+(HasStage?1:0)||P[3]!=FMath::FloorToFloat(P[3]))return Fail();
        if(P[3]>0){++Supported;if(P[2]!=1)return Fail();
            if(HasStage&&P[3]==StageOwner){if(P[0]<StageMin-.000001||P[0]>StageMax+.000001)return Fail();}
            else if(FMath::Abs(P[0]-Bodies[int32(P[3])-1]->AsObject()->GetNumberField(TEXT("water_level_local_m")))>.001)return Fail();}
        else if(P[0]!=0||P[2]!=0||P[1]!=8)return Fail();
    }
    if(Supported!=(*Spec)->GetIntegerField(TEXT("supported_texels")))return Fail();
    if(bLakeWetFilm){const auto* Substrate=IConsoleManager::Get().FindConsoleVariable(TEXT("r.Substrate"));const auto* Format=IConsoleManager::Get().FindConsoleVariable(TEXT("r.Substrate.ProjectGBufferFormat"));
        if(!Substrate||Substrate->GetInt()!=1||!Format||Format->GetInt()!=1){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WETNESS_REQUIRES_SUBSTRATE"));return false;}}
    LakeWetnessTexture=UTexture2D::CreateTransient(W,H,PF_A32B32G32R32F,NAME_None,TConstArrayView64<uint8>(Raw.GetData(),Raw.Num()));if(!LakeWetnessTexture)return Fail();
    LakeWetnessTexture->SRGB=false;LakeWetnessTexture->Filter=TF_Bilinear;LakeWetnessTexture->AddressX=TA_Clamp;LakeWetnessTexture->AddressY=TA_Clamp;LakeWetnessTexture->UpdateResource();
    const auto E=(*Spec)->GetObjectField(TEXT("extent_m"));LakeWetnessOrigin=FLinearColor(E->GetNumberField(TEXT("west_m"))*100,-E->GetNumberField(TEXT("north_m"))*100,0,0);
    LakeWetnessSize=FLinearColor((E->GetNumberField(TEXT("east_m"))-E->GetNumberField(TEXT("west_m")))*100,(E->GetNumberField(TEXT("north_m"))-E->GetNumberField(TEXT("south_m")))*100,1,1);
    LakeWetnessDimensions=FLinearColor(W,H,1.f/W,1.f/H);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LAKE_WETNESS loaded=1 width=%u height=%u supported=%d film=%d"),W,H,Supported,bLakeWetFilm);return true;
}
void ATruthSimulation::ApplyLakeWetness(UMaterialInstanceDynamic* Material) const {
    if(!Material)return;
    Material->SetScalarParameterValue(TEXT("WetEnabled"),bLakeWetFilm?FilmEnabled():0.f);
    if(!LakeWetnessTexture)return;
    Material->SetTextureParameterValue(TEXT("LakeWetnessField"),LakeWetnessTexture);
    Material->SetVectorParameterValue(TEXT("WetOrigin"),LakeWetnessOrigin);Material->SetVectorParameterValue(TEXT("WetSize"),LakeWetnessSize);Material->SetVectorParameterValue(TEXT("WetDimensions"),LakeWetnessDimensions);
    Material->SetScalarParameterValue(TEXT("WetFilmScale"),FParse::Param(FCommandLine::Get(),TEXT("TTWetCoatOff"))?0.f:1.f);
    Material->SetScalarParameterValue(TEXT("WetDampScale"),FParse::Param(FCommandLine::Get(),TEXT("TTWetDampOff"))?0.f:1.f);
}
void ATruthSimulation::ApplyNativeLakeWetness(ALandscapeProxy* Landscape) const {
    Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("WetEnabled"),bLakeWetFilm?FilmEnabled():0.f);
    if(!LakeWetnessTexture)return;
    Landscape->SetLandscapeMaterialTextureParameterValue(TEXT("LakeWetnessField"),LakeWetnessTexture);
    Landscape->SetLandscapeMaterialVectorParameterValue(TEXT("WetOrigin"),LakeWetnessOrigin);Landscape->SetLandscapeMaterialVectorParameterValue(TEXT("WetSize"),LakeWetnessSize);Landscape->SetLandscapeMaterialVectorParameterValue(TEXT("WetDimensions"),LakeWetnessDimensions);
    Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("WetFilmScale"),FParse::Param(FCommandLine::Get(),TEXT("TTWetCoatOff"))?0.f:1.f);
    Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("WetDampScale"),FParse::Param(FCommandLine::Get(),TEXT("TTWetDampOff"))?0.f:1.f);
}
