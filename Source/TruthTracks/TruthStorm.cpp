// Original TruthTracks storm lifecycle and recorded-shutter integration, MIT.
#include "TruthSimulation.h"
#include "TruthStormEffects.h"
#include "Camera/CameraActor.h"
#include "Engine/World.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
#include "Policies/CondensedJsonPrintPolicy.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString StormDigest(const TArray<uint8>& Bytes){uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();}
bool ValidStormPath(const FString& Path){return !Path.IsEmpty()&&!Path.StartsWith(TEXT("/"))&&!Path.Contains(TEXT(":"))&&!Path.Contains(TEXT(".."))&&!Path.Contains(TEXT("\\"));}
bool StormFileMatches(const FString& Path,const FString& Hash,int64 Limit){TArray<uint8> Bytes;return ValidStormPath(Path)&&IFileManager::Get().FileSize(*(FPaths::ProjectDir()/Path))>0&&IFileManager::Get().FileSize(*(FPaths::ProjectDir()/Path))<=Limit&&FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/Path))&&StormDigest(Bytes)==Hash;}
bool StormAssets(TSharedPtr<FJsonObject>& Spec,FString& Text) {
    const FString File=FPaths::ProjectDir()/TEXT("data/assets/atmosphere/storm_materials.json");
    if(IFileManager::Get().FileSize(*File)<=0||IFileManager::Get().FileSize(*File)>131072||!FFileHelper::LoadFileToString(Text,*File)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Spec)||!Spec)return false;
    bool Passed=false;const TSharedPtr<FJsonObject>* Materials=nullptr;const TSharedPtr<FJsonObject>* Sources=nullptr;
    if(!Spec->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Spec->TryGetObjectField(TEXT("materials"),Materials)||(*Materials)->Values.Num()!=2||!Spec->TryGetObjectField(TEXT("source_sha256"),Sources)||(*Sources)->Values.IsEmpty())return false;
    for(const auto& Pair:TArray<TPair<const TCHAR*,const TCHAR*>>{{TEXT("rain"),TEXT("M_TruthRain")},{TEXT("lightning"),TEXT("M_TruthLightning")}}) {
        const TSharedPtr<FJsonObject>* Item=nullptr;FString Path,AssetFile,Hash;
        const FString Expected=FString(TEXT("/Game/Materials/"))+Pair.Value+TEXT(".")+Pair.Value;
        if(!(*Materials)->TryGetObjectField(Pair.Key,Item)||!(*Item)->TryGetStringField(TEXT("path"),Path)||Path!=Expected||!(*Item)->TryGetStringField(TEXT("file"),AssetFile)||AssetFile!=FString(TEXT("Content/Materials/"))+Pair.Value+TEXT(".uasset")||!(*Item)->TryGetStringField(TEXT("sha256"),Hash)||!StormFileMatches(AssetFile,Hash,4*1024*1024))return false;
    }
    for(const auto& Pair:(*Sources)->Values){FString Hash;if(!Pair.Value->TryGetString(Hash)||!StormFileMatches(FString(*Pair.Key),Hash,1024*1024))return false;}
    return true;
}
}

void ATruthSimulation::UpdateStormEffects(double TimeS) {
    bStormInvalid=!FMath::IsFinite(StormRainAmount)||StormRainAmount<0||StormRainAmount>1||!FMath::IsFinite(StormWindMps)||StormWindMps<0||StormWindMps>60||!FMath::IsFinite(StormWindFromDeg)||StormWindFromDeg<0||StormWindFromDeg>360||!FMath::IsFinite(StormLightningRateHz)||StormLightningRateHz<0||StormLightningRateHz>1;
    auto Bind=[this](FLinearColor Position,FLinearColor Emission){if(CloudMaterial){CloudMaterial->SetVectorParameterValue(TEXT("StormLightningPositionENU"),Position);CloudMaterial->SetVectorParameterValue(TEXT("StormLightningEmission"),Emission);}};
    if(bStormInvalid){Bind(FLinearColor::Transparent,FLinearColor::Transparent);return;}
    if(!bStormEnabled&&!StormEffects){Bind(FLinearColor::Transparent,FLinearColor::Transparent);return;}
    if(!StormEffects){StormEffects=GetWorld()->SpawnActor<ATruthStormEffects>();bStormDirty=true;}
    if(!StormEffects){bStormInvalid=true;return;}
    if(bStormDirty||!StormEffects->IsReady()) {
        FTruthStormSettings Settings;Settings.bEnabled=bStormEnabled;Settings.bLightning=bStormLightning;Settings.RainAmount=StormRainAmount;Settings.WindMps=StormWindMps;Settings.WindFromDeg=StormWindFromDeg==360?0:StormWindFromDeg;Settings.LightningRateHz=StormLightningRateHz;Settings.Seed=StormSeed;Settings.OriginAltitudeM=CloudOriginAltitudeM;Settings.CloudBaseASLM=CloudBaseM;
        if(!StormEffects->Configure(Settings)){bStormInvalid=true;Bind(FLinearColor::Transparent,FLinearColor::Transparent);return;}bStormDirty=false;
    }
    const FVector Camera=OverviewCamera?OverviewCamera->GetActorLocation():FVector::ZeroVector;
    const FVector Right=OverviewCamera?OverviewCamera->GetActorRightVector():FVector::RightVector;
    const double Bin=bDatasetRendering?ExposureS/FMath::Max(1,ImageTemporalSamples):0.;
    const auto Floor=[this](double East,double North){return FMath::Max(TerrainHeight(East*100,-North*100)/100.,ReadWaterLevelM()-WaterOriginM);};
    bStormInvalid=!StormEffects->Update(TimeS,Bin,Camera,Right,Floor);
    Bind(StormEffects->CloudLightningPositionENU(),StormEffects->CloudLightningEmission());
}

bool ATruthSimulation::SaveStormProvenance() {
    StormSampleFile.Reset();UpdateStormEffects(0);if(!RunManifest||bStormInvalid)return false;
    auto Proof=StormEffects?StormEffects->Manifest():MakeShared<FJsonObject>();Proof->SetBoolField(TEXT("enabled"),bStormEnabled);
    Proof->SetStringField(TEXT("scope"),TEXT("Original deterministic optical rain ribbons, prescribed lightning and localized cloud emission. Rain intensity is an appearance control, not calibrated mm/hour. Terrain/mean-water clipping only; no wave-crest/drop collision, roof/ship shelter interception, splashes, lightning discharge physics or coupled cloud microphysics."));
    if(bStormEnabled) {
        TSharedPtr<FJsonObject> Spec;FString Text;if(!StormAssets(Spec,Text)||!StormEffects||!StormEffects->IsReady())return false;
        Proof->SetObjectField(TEXT("material_spec"),Spec);Proof->SetStringField(TEXT("material_spec_file"),TEXT("storm_material_spec.json"));
        if(!FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("storm_material_spec.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
        auto Sources=MakeShared<FJsonObject>();
        for(const TCHAR* File:{TEXT("Source/TruthTracks/TruthStorm.cpp"),TEXT("Source/TruthTracks/TruthStormEffects.cpp"),TEXT("Source/TruthTracks/TruthStormEffects.h"),TEXT("Source/TruthTracks/TruthStormMath.h"),TEXT("Source/TruthTracks/TruthClouds.cpp"),TEXT("Source/TruthTracks/TruthDataset.cpp")}){TArray<uint8> Bytes;if(!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/File)))return false;Sources->SetStringField(File,StormDigest(Bytes));}
        Proof->SetObjectField(TEXT("native_source_sha256"),Sources);
        if(bExportRgb){StormSampleFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("storm_samples.jsonl"))));if(!StormSampleFile)return false;Proof->SetStringField(TEXT("sample_file"),TEXT("storm_samples.jsonl"));}
    }
    RunManifest->SetObjectField(TEXT("storm_effects"),Proof);return true;
}

void ATruthSimulation::RecordStormSample(int32 ImageFrame,int32 Sample,double TimeS) {
    if(!StormSampleFile)return;
    auto Fail=[this](){bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_STORM_SAMPLE_INVALID"));};
    if(bStormInvalid||!StormEffects||!StormEffects->IsReady()){Fail();return;}
    auto Row=StormEffects->Manifest();double ActualTime=0,ActualBin=0;
    if(!Row->TryGetNumberField(TEXT("time_s"),ActualTime)||ActualTime!=TimeS||!Row->TryGetNumberField(TEXT("sample_bin_s"),ActualBin)||ActualBin!=ExposureS/ImageTemporalSamples){Fail();return;}
    bool Bound=false;
    if(CloudPreset>0) {
        FLinearColor Position,Emission;
        Bound=CloudMaterial&&CloudMaterial->GetVectorParameterValue(FMaterialParameterInfo(TEXT("StormLightningPositionENU")),Position)&&CloudMaterial->GetVectorParameterValue(FMaterialParameterInfo(TEXT("StormLightningEmission")),Emission)&&Position==StormEffects->CloudLightningPositionENU()&&Emission==StormEffects->CloudLightningEmission();
        if(!Bound){Fail();return;}
    }
    Row->SetNumberField(TEXT("frame"),ImageFrame);Row->SetNumberField(TEXT("temporal_sample"),Sample);Row->SetBoolField(TEXT("cloud_glow_bound"),Bound);
    FString Json;if(!FJsonSerializer::Serialize(Row.ToSharedRef(),TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&Json))){Fail();return;}
    Json+=TEXT("\n");FTCHARToUTF8 Bytes(*Json);StormSampleFile->Serialize((void*)Bytes.Get(),Bytes.Length());bDatasetWriteError|=StormSampleFile->IsError();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_STORM_SAMPLE frame=%d sample=%d time=%.12f bin=%.12f glow_bound=%d"),ImageFrame,Sample,TimeS,ActualBin,Bound);
}
