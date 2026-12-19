// Original TruthTracks scenario wind controls and replay provenance, MIT.
#include "TruthSimulation.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Layout/SExpandableArea.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Text/STextBlock.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
bool WindNumber(const TSharedPtr<FJsonObject>& Object,const TCHAR* Key,double Expected) {
    double Value=0;return Object&&Object->TryGetNumberField(Key,Value)&&FMath::IsFinite(Value)&&Value==Expected;
}
bool WindHash(const FString& File,const FString& Expected,int64 Limit,TArray<uint8>* Out=nullptr) {
    const int64 Size=IFileManager::Get().FileSize(*File);if(Size<0||Size>Limit)return false;
    TArray<uint8> Bytes;if(!FFileHelper::LoadFileToArray(Bytes,*File))return false;
    uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=Expected)return false;
    if(Out)*Out=MoveTemp(Bytes);return true;
}
bool WindInput(const TSharedPtr<SEditableTextBox>& Box,double& Value,double Low,double High) {
    return Box&&LexTryParseString(Value,*Box->GetText().ToString())&&FMath::IsFinite(Value)&&Value>=Low&&Value<=High;
}
}

void ATruthSimulation::ParseAircraftWeatherCommandLine() {
    const TCHAR* Command=FCommandLine::Get();bAircraftWind=FParse::Param(Command,TEXT("TTAircraftWind"));
    if(FParse::Value(Command,TEXT("TTAircraftWindU10="),AircraftWindU10))bAircraftWind=true;
    FParse::Value(Command,TEXT("TTAircraftWindFrom="),AircraftWindFromDeg);
    FParse::Value(Command,TEXT("TTAircraftWindRoughness="),AircraftWindRoughnessM);
    FParse::Value(Command,TEXT("TTAircraftTurbulenceRMS="),AircraftTurbulenceRmsMps);
    FParse::Value(Command,TEXT("TTAircraftWindSeed="),AircraftWindSeed);
    FParse::Value(Command,TEXT("TTAircraftWindWarmup="),AircraftWindWarmupS);
    FParse::Value(Command,TEXT("TTAircraftMaxCrab="),AircraftMaxCrabDeg);
    if(AircraftWindFromDeg==360)AircraftWindFromDeg=0;
    bAircraftWindRequested=bAircraftWind;
}

TSharedPtr<FJsonObject> ATruthSimulation::AircraftWeatherManifest() const {
    auto Settings=MakeShared<FJsonObject>();
    Settings->SetNumberField(TEXT("u10_mps"),AircraftWindU10);Settings->SetNumberField(TEXT("from_deg"),AircraftWindFromDeg);
    Settings->SetNumberField(TEXT("roughness_m"),AircraftWindRoughnessM);Settings->SetNumberField(TEXT("turbulence_rms_mps"),AircraftTurbulenceRmsMps);
    Settings->SetNumberField(TEXT("seed"),AircraftWindSeed);Settings->SetNumberField(TEXT("warmup_s"),AircraftWindWarmupS);Settings->SetNumberField(TEXT("max_crab_deg"),AircraftMaxCrabDeg);
    Settings->SetNumberField(TEXT("profile_top_m"),200);Settings->SetNumberField(TEXT("integral_scale_m"),100);
    Settings->SetNumberField(TEXT("shortest_wavelength_m"),20);Settings->SetNumberField(TEXT("longest_wavelength_m"),600);return Settings;
}

FString ATruthSimulation::AircraftWeatherPrepareArguments() const {
    if(!bAircraftWind||AircraftCount==0)return FString();
    return FString::Printf(TEXT(" --aircraft-wind-u10 %.17g --aircraft-wind-from %.17g --aircraft-wind-roughness %.17g --aircraft-turbulence-rms %.17g --aircraft-wind-seed %d --aircraft-wind-warmup %.17g --aircraft-max-crab %.17g"),AircraftWindU10,AircraftWindFromDeg,AircraftWindRoughnessM,AircraftTurbulenceRmsMps,AircraftWindSeed,AircraftWindWarmupS,AircraftMaxCrabDeg);
}

bool ATruthSimulation::FleetWindMatches() const {
    if(!FleetManifest)return false;
    if(AircraftCount==0)return !FleetManifest->HasField(TEXT("aircraft_wind"));
    const TSharedPtr<FJsonObject>* Applied=nullptr;
    if(!bAircraftWind)return !FleetManifest->HasField(TEXT("aircraft_wind"));
    if(!FleetManifest->TryGetObjectField(TEXT("aircraft_wind"),Applied))return false;
    const auto Expected=AircraftWeatherManifest();
    if((*Applied)->Values.Num()!=Expected->Values.Num())return false;
    for(const auto& Field:Expected->Values)if(!WindNumber(*Applied,*Field.Key,Field.Value->AsNumber()))return false;
    return true; // Tick calls this predicate: full file audits run at load/save.
}

bool ATruthSimulation::PreserveAircraftWeather(const FString& Destination) const {
    if(!FleetManifest)return false;
    const TArray<TSharedPtr<FJsonValue>>* Actors=nullptr;
    if(!FleetManifest->TryGetArrayField(TEXT("actors"),Actors))return false;
    const bool Enabled=FleetManifest->HasField(TEXT("aircraft_wind"));
    const TSharedPtr<FJsonObject>* Settings=nullptr;
    if(Enabled&&!FleetManifest->TryGetObjectField(TEXT("aircraft_wind"),Settings))return false;
    if(Enabled) {
        const TSharedPtr<FJsonObject>* Sources=nullptr;if(!FleetManifest->TryGetObjectField(TEXT("generator_sources"),Sources))return false;
        for(const TCHAR* Name:{TEXT("flight_wind.py"),TEXT("flight_dynamics.py"),TEXT("prepare_fleet.py")}) {
            FString Hash;if(!(*Sources)->TryGetStringField(Name,Hash)||!WindHash(FPaths::ProjectDir()/TEXT("tools")/Name,Hash,1024*1024))return false;
        }
    }
    int32 Count=0;
    for(const auto& Value:*Actors) {
        const auto Actor=Value->AsObject();FString Class,Id;
        if(!Actor||!Actor->TryGetStringField(TEXT("class"),Class)||!Actor->TryGetStringField(TEXT("id"),Id))return false;
        if(Class!=TEXT("aircraft")){if(Actor->HasField(TEXT("wind_environment")))return false;continue;}
        if(!Enabled){if(Actor->HasField(TEXT("wind_environment")))return false;continue;}
        ++Count;
        const TSharedPtr<FJsonObject>* Wind=nullptr;const TSharedPtr<FJsonObject>* Parameters=nullptr;const TSharedPtr<FJsonObject>* History=nullptr;
        FString Kind,File,Hash;
        if(!Actor->TryGetObjectField(TEXT("wind_environment"),Wind)||!(*Wind)->TryGetStringField(TEXT("kind"),Kind)||Kind!=TEXT("truthtracks_flight_wind_v1")||
           !(*Wind)->TryGetObjectField(TEXT("parameters"),Parameters)||!(*Wind)->TryGetObjectField(TEXT("history"),History)||
           (*Parameters)->Values.Num()!=(*Settings)->Values.Num())return false;
        for(const auto& Field:(*Settings)->Values)if(!WindNumber(*Parameters,*Field.Key,Field.Value->AsNumber()))return false;
        if(Id.Len()>64||Id.Contains(TEXT("/"))||Id.Contains(TEXT("\\"))||Id.Contains(TEXT(".."))||
           !(*History)->TryGetStringField(TEXT("file"),File)||File!=TEXT("flight_wind/")+Id+TEXT(".bin")||!(*History)->TryGetStringField(TEXT("sha256"),Hash)||
           !WindNumber(*History,TEXT("samples"),FleetClip.ticks)||!WindNumber(*History,TEXT("sample_hz"),120))return false;
        TArray<uint8> Bytes;if(!WindHash(FleetClipDirectory/File,Hash,256ll*1024*1024,&Bytes)||Bytes.Num()<12)return false;
        uint32 Rows=0,Columns=0;FMemory::Memcpy(&Rows,Bytes.GetData()+4,4);FMemory::Memcpy(&Columns,Bytes.GetData()+8,4);
        if(FMemory::Memcmp(Bytes.GetData(),"TFW1",4)||Rows!=FleetClip.ticks||Columns!=28||int64(Bytes.Num())!=12ll+int64(Rows)*Columns*8)return false;
        const TArray<TSharedPtr<FJsonValue>>* Names=nullptr;if(!(*History)->TryGetArrayField(TEXT("columns"),Names)||Names->Num()!=28)return false;
        for(uint32 Row=0;Row<Rows;++Row) {
            double Data[28];FMemory::Memcpy(Data,Bytes.GetData()+12+int64(Row)*28*8,sizeof(Data));
            for(double Number:Data)if(!FMath::IsFinite(Number))return false;
            if(FMath::Abs(Data[0]-double(Row)/120)>1e-9||FMath::Abs(Data[1]-Data[2]-1./120)>2e-6||Data[27]<0||Data[27]>1e-6)return false;
            for(int32 Axis=0;Axis<3;++Axis)if(FMath::Abs(Data[7+Axis]-Data[10+Axis])>2e-12||FMath::Abs(Data[13+Axis]+Data[16+Axis]-Data[7+Axis])>2e-12)return false;
        }
        if(!Destination.IsEmpty()) {
            IFileManager::Get().MakeDirectory(*(Destination/TEXT("flight_wind")),true);
            if(!FFileHelper::SaveArrayToFile(Bytes,*(Destination/File)))return false;
        }
    }
    return !Enabled||Count==AircraftCount;
}

bool ATruthSimulation::ApplyAircraftWeatherSettings() {
    if(bRunning||bPreparing||bDatasetRendering){SetStatus(TEXT("Stop the simulation and preparation before changing physical aircraft wind."));return false;}
    double Speed,Direction,Roughness,Turbulence,Warmup,Crab;int64 NewSeed=0;
    if(!WindInput(AircraftWindSpeedInput,Speed,0,60)||!WindInput(AircraftWindDirectionInput,Direction,0,360)||
       !WindInput(AircraftWindRoughnessInput,Roughness,1e-5,1)||!WindInput(AircraftWindTurbulenceInput,Turbulence,0,10)||
       !WindInput(AircraftWindWarmupInput,Warmup,5,120)||FMath::Abs(Warmup*120-FMath::RoundToDouble(Warmup*120))>1e-7||
       !WindInput(AircraftWindCrabInput,Crab,5,60)||!AircraftWindSeedInput||!LexTryParseString(NewSeed,*AircraftWindSeedInput->GetText().ToString())||NewSeed<MIN_int32||NewSeed>MAX_int32) {
        SetStatus(TEXT("Aircraft wind: U10 0–60 m/s, direction 0–360°, roughness 0.00001–1 m, gust RMS 0–10 m/s, warmup 5–120 s aligned to 120 Hz, crab 5–60° and a 32-bit seed."));return false;
    }
    if(Direction==360)Direction=0;
    const bool Changed=bAircraftWind!=bAircraftWindRequested||AircraftWindU10!=Speed||AircraftWindFromDeg!=Direction||AircraftWindRoughnessM!=Roughness||AircraftTurbulenceRmsMps!=Turbulence||AircraftWindWarmupS!=Warmup||AircraftMaxCrabDeg!=Crab||AircraftWindSeed!=NewSeed;
    bAircraftWind=bAircraftWindRequested;AircraftWindU10=Speed;AircraftWindFromDeg=Direction;AircraftWindRoughnessM=Roughness;
    AircraftTurbulenceRmsMps=Turbulence;AircraftWindWarmupS=Warmup;AircraftMaxCrabDeg=Crab;AircraftWindSeed=int32(NewSeed);
    // Retain the old immutable clip/route-placement metadata, but force the
    // matching predicate to demand new aircraft physics when settings differ.
    if(Changed&&EnvironmentManifest){EnvironmentManifest->SetBoolField(TEXT("aircraft_wind_enabled"),bAircraftWind);EnvironmentManifest->SetObjectField(TEXT("aircraft_wind_settings"),AircraftWeatherManifest());}
    SetStatus(Changed?TEXT("Aircraft wind saved. Start to prepare matching physical motion; gliders, helicopters and multirotors currently require calm mode."):TEXT("Aircraft wind settings already applied."));return true;
}

TSharedRef<SWidget> ATruthSimulation::BuildAircraftWeatherControls() {
    auto Box=SNew(SVerticalBox).IsEnabled_Lambda([this](){return !bRunning&&!bPreparing&&!bDatasetRendering;});
    Box->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bAircraftWindRequested?ECheckBoxState::Checked:ECheckBoxState::Unchecked;})
        .OnCheckStateChanged_Lambda([this](ECheckBoxState State){bAircraftWindRequested=State==ECheckBoxState::Checked;})[SNew(STextBlock).Text(FText::FromString(TEXT("Physical fixed-wing wind and gusts")))]];
    const auto Field=[&Box](const TCHAR* Label,double Value,TSharedPtr<SEditableTextBox>& Input){
        Box->AddSlot().AutoHeight().Padding(0,3)[SNew(STextBlock).Text(FText::FromString(Label))];
        Box->AddSlot().AutoHeight()[SAssignNew(Input,SEditableTextBox).Text(FText::FromString(FString::Printf(TEXT("%.17g"),Value)))];
    };
    Field(TEXT("Mean wind at 10 m (m/s)"),AircraftWindU10,AircraftWindSpeedInput);Field(TEXT("Wind FROM true north (degrees)"),AircraftWindFromDeg,AircraftWindDirectionInput);
    Field(TEXT("Surface roughness z0 (m)"),AircraftWindRoughnessM,AircraftWindRoughnessInput);Field(TEXT("Gust vector RMS (m/s)"),AircraftTurbulenceRmsMps,AircraftWindTurbulenceInput);
    Field(TEXT("Gust seed"),AircraftWindSeed,AircraftWindSeedInput);Field(TEXT("Physical warmup (seconds)"),AircraftWindWarmupS,AircraftWindWarmupInput);Field(TEXT("Maximum crab angle (degrees)"),AircraftMaxCrabDeg,AircraftWindCrabInput);
    Box->AddSlot().AutoHeight().Padding(0,4)[SNew(SButton).Text(FText::FromString(TEXT("Apply aircraft wind"))).OnClicked_Lambda([this](){ApplyAircraftWeatherSettings();return FReply::Handled();})];
    Box->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text(FText::FromString(TEXT("Scenario neutral log profile capped at 200 m with seeded finite-band gusts. Uses JSBSim aerodynamic wind. Weather calibration, rotorcraft wind, takeoff and landing remain unsupported.")))];
    return SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[SNew(STextBlock).Text(FText::FromString(TEXT("Aircraft physical weather")))].BodyContent()[Box];
}
