#include "TruthSimulation.h"
#include "TruthTideData.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "Serialization/JsonSerializer.h"

void ATruthSimulation::LoadTides() {
    TideSamples.clear();TideError.Empty();bTidesEnabled=false;
    const TSharedPtr<FJsonObject>* O=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("coastal_tides"),O)) {
        ParseTruthTides(*O,Latitude,Longitude,TideSamples,TideError);
        bTidesEnabled=!TideSamples.empty() && !FParse::Param(FCommandLine::Get(),TEXT("TTStaticWater"));
    }
}

bool ATruthSimulation::TideCoverage(double Duration) const {
    double Height=0;const double Start=EnvironmentUtc.ToUnixTimestamp()+EnvironmentUtc.GetMillisecond()/1000.;
    return !bTidesEnabled || (truthtide::at(TideSamples,Start,Height) && truthtide::at(TideSamples,Start+Duration,Height));
}

FString ATruthSimulation::TideStatus() const {
    if(!TideError.IsEmpty())return TEXT("Tide snapshot rejected: ")+TideError;
    if(TideSamples.empty())return TEXT("Static water: no supported tide snapshot. Download predictions for the applied UTC date.");
    if(!bTidesEnabled)return TEXT("Static water selected. Downloaded tides retained.");
    const auto Station=LoadedScene->GetObjectField(TEXT("coastal_tides"))->GetObjectField(TEXT("station"));
    if(!bTideCovered)return TEXT("UTC is outside the tide snapshot. Static preview only; download predictions before recording.");
    return FString::Printf(TEXT("Tide %.3f m NAVD88 · %s (%.1f km proxy). No surge; bounded coastal domain."),ReadWaterLevelM(),*Station->GetStringField(TEXT("name")),Station->GetNumberField(TEXT("distance_m"))/1000);
}

TSharedPtr<FJsonObject> ATruthSimulation::WaterLevelManifest() const {
    auto O=MakeShared<FJsonObject>();
    O->SetStringField(TEXT("mode"),bTidesEnabled?TEXT("nearby_station_prediction"):TEXT("static"));
    FString Datum=TEXT("Unresolved source vertical datum");
    if(TerrainData)TerrainData->TryGetStringField(TEXT("vertical_datum"),Datum);
    O->SetStringField(TEXT("datum"),bTidesEnabled?TEXT("NAVD88"):Datum);O->SetNumberField(TEXT("static_level_m"),WaterBaseM);
    O->SetNumberField(TEXT("initial_applied_level_m"),ReadWaterLevelM());
    O->SetStringField(TEXT("surface"),NativeOcean?TEXT("native_ocean"):RuntimeWaterMesh?TEXT("runtime_water"):TEXT("none"));
    O->SetStringField(TEXT("interpolation"),bTidesEnabled?TEXT("Linear six-minute NOAA samples; UTC = environment_utc + simulation seconds; no extrapolation; nearest millimetre applied"):TEXT("Constant source-datum base plane; no tide prediction or vertical datum transformation"));
    O->SetStringField(TEXT("limitations"),FString(bTidesEnabled?TEXT("Nearby station proxy, not locally modeled/observed water. "):TEXT("Static preview plane, not measured local sea level. "))+TEXT("Native quadtree tiles approximate the prepared boundary; runtime triangles follow it more closely. No storm surge, flood propagation, erosion, river or vessel coupling. Optional wetness shading is an artistic band, without drying history. Surface waves and optics are preview priors. Readback is the API base plane, not GPU wave displacement."));
    if(!TideSamples.empty()) {
        O->SetObjectField(TEXT("station"),LoadedScene->GetObjectField(TEXT("coastal_tides"))->GetObjectField(TEXT("station")));
        O->SetNumberField(TEXT("first_prediction_unix_s"),TideSamples.front().first);O->SetNumberField(TEXT("last_prediction_unix_s"),TideSamples.back().first);
        O->SetStringField(TEXT("snapshot"),TEXT("scene.json:coastal_tides"));
    }
    return O;
}

void ATruthSimulation::PrepareTides() {
    if(bPreparing || bRunning || bDatasetRendering || !LoadedScene)return;
    const TSharedPtr<FJsonObject>* Coast=nullptr;FString Status,Datum;
    if(!LoadedScene->TryGetObjectField(TEXT("coast"),Coast) || !(*Coast)->TryGetStringField(TEXT("status"),Status) || Status!=TEXT("resolved") ||
       !LoadedScene->GetObjectField(TEXT("terrain"))->TryGetStringField(TEXT("vertical_datum"),Datum) || !Datum.Replace(TEXT(" "),TEXT("")).Contains(TEXT("NAVD88"))) {
        SetStatus(TEXT("Tide downloads require a resolved coast and NAVD88 terrain."));return;
    }
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    IFileManager::Get().MakeDirectory(*(Root/TEXT("data/preparation")),true);
    PreparedScenePath=Root/TEXT("data/preparation")/(TEXT("tides_")+FGuid::NewGuid().ToString(EGuidFormats::Digits)+TEXT(".json"));
    const FString Args=FString::Printf(TEXT("\"%s\" --latitude %.10f --longitude %.10f --utc %s --output \"%s\""),*(Root/TEXT("tools/prepare_tides.py")),Latitude,Longitude,*EnvironmentUtc.ToIso8601(),*PreparedScenePath);
    FString Python=FPlatformMisc::GetEnvironmentVariable(TEXT("TRUTHTRACKS_PYTHON"));if(Python.IsEmpty())Python=Root/TEXT(".venv/Scripts/python.exe");
    PreparationProcess=FPlatformProcess::CreateProc(*Python,*Args,false,true,true,nullptr,0,*Root,nullptr);
    if(!PreparationProcess.IsValid()){SetStatus(TEXT("Python could not start for tide preparation."));return;}
    bPreparing=bPreparingTides=true;PreparationStatusPath.Empty();LastPreparationMessage.Empty();
    SetStatus(TEXT("Downloading NOAA predictions for the applied UTC date. Existing water settings retained until validated."));
}

void ATruthSimulation::CompleteTidePreparation(int32 ExitCode) {
    bPreparingTides=false;
    FString Json,Error;TSharedPtr<FJsonObject> Tides;truthtide::Curve Candidate;
    if(ExitCode!=0 || !FFileHelper::LoadFileToString(Json,*PreparedScenePath) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json),Tides) ||
       !ParseTruthTides(Tides,Latitude,Longitude,Candidate,Error)) {
        SetStatus(TEXT("Tide download failed validation. Previous snapshot retained. ")+Error);
        if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;
    }
    LoadedScene->SetObjectField(TEXT("coastal_tides"),Tides);
    LoadedSceneText.Empty();FJsonSerializer::Serialize(LoadedScene.ToSharedRef(),TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&LoadedSceneText));
    LoadTides();WaterTimeS=0;UpdateWater(0);SetStatus(TideStatus());
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TIDE_REFRESH samples=%llu snapshot=%s"),static_cast<unsigned long long>(TideSamples.size()),*PreparedScenePath);
    if(bAutoTest && FParse::Param(FCommandLine::Get(),TEXT("TTRefreshTides")))StartRun();
}
