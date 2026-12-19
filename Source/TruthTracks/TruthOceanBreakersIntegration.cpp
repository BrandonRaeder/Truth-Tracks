// Original TruthTracks integration and recorded optical-spray provenance, MIT.
#include "TruthSimulation.h"
#include "TruthOceanBreakers.h"
#include "TruthOceanField.h"
#include "Camera/CameraActor.h"
#include "Engine/World.h"
#include "HAL/FileManager.h"
#include "Policies/CondensedJsonPrintPolicy.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
struct FSeaMaskRing {TArray<FVector2D> Points;FBox2D Bounds=FBox2D(ForceInit);};
struct FSeaMaskRegion {FSeaMaskRing Exterior;TArray<FSeaMaskRing> Holes;};
FSeaMaskRing SeaRing(const TArray<TSharedPtr<FJsonValue>>& Values){
    FSeaMaskRing Result;for(const auto& Value:Values){const auto& P=Value->AsArray();if(P.Num()<2)continue;
        const FVector2D Point(P[0]->AsNumber(),P[1]->AsNumber());Result.Points.Add(Point);Result.Bounds+=Point;}
    return Result;
}
bool InsideSeaRing(const FSeaMaskRing& Ring,const FVector2D& Point){
    if(Ring.Points.Num()<3||!Ring.Bounds.IsInsideOrOn(Point))return false;
    bool Inside=false;for(int32 I=0,J=Ring.Points.Num()-1;I<Ring.Points.Num();J=I++){
        const auto A=Ring.Points[I],B=Ring.Points[J];if((A.Y>Point.Y)!=(B.Y>Point.Y)&&Point.X<(B.X-A.X)*(Point.Y-A.Y)/(B.Y-A.Y)+A.X)Inside=!Inside;}
    return Inside;
}
FString BreakerDigest(const TArray<uint8>& Bytes){uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return {};return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();}
bool BreakerFile(const FString& Relative,const FString& Hash,int64 Limit=1024*1024){
    if(Relative.IsEmpty()||FPaths::IsRelative(Relative)==false||Relative.Contains(TEXT(".."))||Hash.Len()!=64)return false;
    const FString File=FPaths::ProjectDir()/Relative;if(IFileManager::Get().FileSize(*File)>Limit)return false;
    TArray<uint8> Bytes;return FFileHelper::LoadFileToArray(Bytes,*File)&&BreakerDigest(Bytes)==Hash;
}
bool BreakerSpec(TSharedPtr<FJsonObject>& Spec,FString& Text){
    if(!FFileHelper::LoadFileToString(Text,*(FPaths::ProjectDir()/TEXT("data/assets/atmosphere/sea_spray_material.json")))||
       !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Spec)||!Spec)return false;
    bool Passed=false;const TSharedPtr<FJsonObject>* Material=nullptr;const TSharedPtr<FJsonObject>* Sources=nullptr;FString Path,File,Hash;
    if(!Spec->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Spec->TryGetObjectField(TEXT("material"),Material)||
       !(*Material)->TryGetStringField(TEXT("path"),Path)||Path!=TEXT("/Game/Materials/M_TruthSeaSpray.M_TruthSeaSpray")||
       !(*Material)->TryGetStringField(TEXT("file"),File)||File!=TEXT("Content/Materials/M_TruthSeaSpray.uasset")||
       !(*Material)->TryGetStringField(TEXT("sha256"),Hash)||!BreakerFile(File,Hash,4*1024*1024)||
       !Spec->TryGetObjectField(TEXT("source_sha256"),Sources)||(*Sources)->Values.Num()!=3)return false;
    for(const TCHAR* Source:{TEXT("tools/sea_spray_material.py"),TEXT("tools/author_sea_spray_material.py"),TEXT("tools/audit_sea_spray_material.py")})
        if(!(*Sources)->TryGetStringField(Source,Hash)||!BreakerFile(Source,Hash))return false;
    return true;
}
}

void ATruthSimulation::UpdateOceanBreakers(double TimeS){
    bOceanBreakerInvalid=false;
    const bool Enabled=HasSpectralCoast()&&SpectralOceanField&&!bSpectralOceanInvalid&&OceanBreakerStrength>0&&!GetCoastalWaterMaterials().IsEmpty();
    if(!Enabled&&!OceanBreakerEffects)return;
    truthocean::Parameters Parameters;Parameters.grid=OceanGrid;Parameters.wind_u10_mps=OceanWindU10;
    Parameters.fetch_m=OceanFetchM;Parameters.wind_from_deg=OceanWindFromDeg;Parameters.seed=uint32(OceanSeed);
    if(!OceanBreakerEffects)OceanBreakerEffects=GetWorld()->SpawnActor<ATruthOceanBreakers>();
    if(!OceanBreakerEffects||!OceanBreakerEffects->Configure(Parameters,ReadWaterLevelM()-WaterOriginM,Enabled,OceanBreakerStrength)){bOceanBreakerInvalid=true;return;}
    if(!OverviewCamera)return;
    TArray<FSeaMaskRegion> Regions;
    const TSharedPtr<FJsonObject>* Coast=nullptr;const TArray<TSharedPtr<FJsonValue>>* Values=nullptr;
    if(Enabled&&LoadedScene->TryGetObjectField(TEXT("coast"),Coast)){
        if((*Coast)->TryGetArrayField(TEXT("water_regions"),Values)){
            for(const auto& Value:*Values){const auto Region=Value->AsObject();const TArray<TSharedPtr<FJsonValue>>* Exterior=nullptr;const TArray<TSharedPtr<FJsonValue>>* Holes=nullptr;
                if(!Region||!Region->TryGetArrayField(TEXT("exterior"),Exterior))continue;
                FSeaMaskRegion Item;Item.Exterior=SeaRing(*Exterior);if(Region->TryGetArrayField(TEXT("holes"),Holes))for(const auto& Hole:*Holes)Item.Holes.Add(SeaRing(Hole->AsArray()));Regions.Add(MoveTemp(Item));}
        }else if((*Coast)->TryGetArrayField(TEXT("water_polygons"),Values))for(const auto& Value:*Values){FSeaMaskRegion Item;Item.Exterior=SeaRing(Value->AsArray());Regions.Add(MoveTemp(Item));}
    }
    const auto WaterMask=[&Regions](double East,double North){const FVector2D Point(East,North);for(const auto& Region:Regions){
        if(!InsideSeaRing(Region.Exterior,Point))continue;bool Hole=false;for(const auto& Ring:Region.Holes)if(InsideSeaRing(Ring,Point)){Hole=true;break;}if(!Hole)return true;}return false;};
    const double Bin=bDatasetRendering?ExposureS/FMath::Max(1,ImageTemporalSamples):0.;
    bOceanBreakerInvalid=!OceanBreakerEffects->Update(TimeS,OverviewCamera->GetActorLocation(),OverviewCamera->GetActorRightVector(),OverviewCamera->GetActorUpVector(),Bin,WaterMask);
}

bool ATruthSimulation::SaveOceanBreakerProvenance(const TSharedPtr<FJsonObject>& OceanProof){
    UpdateOceanBreakers(0);if(bOceanBreakerInvalid)return false;
    auto Proof=OceanBreakerEffects?OceanBreakerEffects->Describe():MakeShared<FJsonObject>();
    Proof->SetBoolField(TEXT("enabled"),OceanBreakerStrength>0);Proof->SetNumberField(TEXT("strength"),OceanBreakerStrength);
    if(OceanBreakerStrength>0){
        if(!OceanBreakerEffects||!OceanBreakerEffects->IsReady())return false;
        TSharedPtr<FJsonObject> Spec;FString Text;if(!BreakerSpec(Spec,Text))return false;
        Proof->SetObjectField(TEXT("material_spec"),Spec);Proof->SetStringField(TEXT("material_spec_file"),TEXT("sea_spray_material_spec.json"));
        if(!FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("sea_spray_material_spec.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
        auto Sources=MakeShared<FJsonObject>();
        for(const TCHAR* File:{TEXT("Source/TruthTracks/TruthOceanBreakers.h"),TEXT("Source/TruthTracks/TruthOceanBreakers.cpp"),TEXT("Source/TruthTracks/TruthBreakerMath.h"),TEXT("Source/TruthTracks/TruthOceanBreakersIntegration.cpp")}){
            TArray<uint8> Bytes;if(!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/File)))return false;Sources->SetStringField(File,BreakerDigest(Bytes));
        }
        Proof->SetObjectField(TEXT("native_source_sha256"),Sources);
        if(bExportRgb){Proof->SetStringField(TEXT("sample_file"),TEXT("ocean_breaker_samples.jsonl"));
            if(!FFileHelper::SaveStringToFile(TEXT(""),*(RunDirectory/TEXT("ocean_breaker_samples.jsonl")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;}
    }
    OceanProof->SetObjectField(TEXT("wave_breakers"),Proof);return true;
}

void ATruthSimulation::RecordOceanBreakerSample(int32 ImageFrame,int32 Sample,double TimeS){
    if(OceanBreakerStrength<=0)return;
    auto Fail=[this](){bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_OCEAN_BREAKER_SAMPLE_INVALID"));};
    if(bOceanBreakerInvalid||!OceanBreakerEffects||!OceanBreakerEffects->IsReady()){Fail();return;}
    auto Row=OceanBreakerEffects->Describe();double ActualTime=0,Bin=0;bool Readback=false;
    if(!Row->TryGetNumberField(TEXT("time_s"),ActualTime)||ActualTime!=TimeS||!Row->TryGetNumberField(TEXT("sample_bin_s"),Bin)||
       Bin!=ExposureS/ImageTemporalSamples||!Row->TryGetBoolField(TEXT("material_readback_valid"),Readback)||!Readback){Fail();return;}
    Row->SetNumberField(TEXT("frame"),ImageFrame);Row->SetNumberField(TEXT("temporal_sample"),Sample);
    FString Text;if(!FJsonSerializer::Serialize(Row.ToSharedRef(),TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&Text))){Fail();return;}
    Text+=TEXT("\n");if(!FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("ocean_breaker_samples.jsonl")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,&IFileManager::Get(),FILEWRITE_Append)){Fail();return;}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_OCEAN_BREAKER_SAMPLE frame=%d sample=%d time=%.12f"),ImageFrame,Sample,TimeS);
}
