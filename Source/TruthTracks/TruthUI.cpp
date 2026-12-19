#include "TruthSimulation.h"
#include "Engine/World.h"
#include "Engine/GameViewportClient.h"
#include "GameFramework/PlayerController.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Text/STextBlock.h"
#include "Styling/CoreStyle.h"

void ATruthSimulation::CreatePanel() {
    if(!GEngine || !GEngine->GameViewport) return;
    bDatasetMode=bVisualTest;
    auto Column=SNew(SVerticalBox).IsEnabled_Lambda([this](){return !bDatasetRendering;});
    auto Header=SNew(SVerticalBox).IsEnabled_Lambda([this](){return !bDatasetRendering&&!bPreparing;});auto Footer=SNew(SVerticalBox);
    auto Text=[](const TCHAR* Value) {return SNew(STextBlock).Text(FText::FromString(Value)).AutoWrapText(true);};
    auto Field=[](TSharedRef<SVerticalBox> Parent,const TCHAR* Label,const FString& Default,TSharedPtr<SEditableTextBox>& Out) {
        Parent->AddSlot().AutoHeight().Padding(0,4)[SNew(STextBlock).Text(FText::FromString(Label))];
        Parent->AddSlot().AutoHeight()[SAssignNew(Out,SEditableTextBox).Text(FText::FromString(Default))];
    };
    Header->AddSlot().AutoHeight().Padding(0,0,0,10)[SNew(STextBlock).Text(FText::FromString(TEXT("TRUTH TRACKS"))).Font(FCoreStyle::GetDefaultFontStyle("Bold",20))];
    auto Tabs=SNew(SHorizontalBox);
    for(int32 I=0;I<2;++I) Tabs->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(I?TEXT("Dataset"):TEXT("Demo"))).OnClicked_Lambda([this,I](){if(bRunning) FinishRun();SetFlyCamera(false);bDatasetMode=I==1;ApplyPreviewExposure();return FReply::Handled();})];
    Header->AddSlot().AutoHeight()[Tabs];
    Header->AddSlot().AutoHeight().Padding(0,8)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(bDatasetMode?TEXT("DATASET · Generate a scene and record motion tracks"):TEXT("DEMO · Explore a location and change its atmosphere"));})];
    Header->AddSlot().AutoHeight()[BuildExploreControls()];
    auto SceneControls=SNew(SVerticalBox).IsEnabled_Lambda([this](){return !bRunning && !bPreparing;});
    auto Presets=SNew(SHorizontalBox);
    FString PresetText;TSharedPtr<FJsonObject> PresetData;
    if(FFileHelper::LoadFileToString(PresetText,*(FPaths::ProjectDir()/TEXT("data/location_presets.json"))) && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(PresetText),PresetData) && PresetData.IsValid() && PresetData->HasTypedField<EJson::Array>(TEXT("presets"))) {
        for(const auto& Value:PresetData->GetArrayField(TEXT("presets"))) {
            const auto L=Value->AsObject();if(!L.IsValid())continue;
            const double Lat=L->GetNumberField(TEXT("latitude")),Lon=L->GetNumberField(TEXT("longitude"));
            Presets->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(L->GetStringField(TEXT("label")))).OnClicked_Lambda([this,Lat,Lon](){
                LatitudeInput->SetText(FText::FromString(FString::SanitizeFloat(Lat)));LongitudeInput->SetText(FText::FromString(FString::SanitizeFloat(Lon)));
                SetStatus(TEXT("Location coordinates selected. Choose an area size, then prepare the GPS location."));return FReply::Handled();
            })];
        }
    }
    SceneControls->AddSlot().AutoHeight()[Text(TEXT("Location bookmarks · set coordinates"))];
    SceneControls->AddSlot().AutoHeight()[Presets];
    Field(SceneControls,TEXT("Latitude / longitude (decimal degrees)"),FString::SanitizeFloat(Latitude),LatitudeInput);
    SceneControls->AddSlot().AutoHeight().Padding(0,3)[SAssignNew(LongitudeInput,SEditableTextBox).Text(FText::FromString(FString::SanitizeFloat(Longitude)))];
    Field(SceneControls,TEXT("Scene radius (50–600 m)"),FString::SanitizeFloat(RadiusM),RadiusInput);
    auto Sizes=SNew(SHorizontalBox);
    for(int32 R:{150,300,600})Sizes->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(FString::Printf(TEXT("%d m radius"),R))).OnClicked_Lambda([this,R](){RadiusInput->SetText(FText::AsNumber(R));SetStatus(TEXT("Requested area size changed. Prepare the GPS location to apply it."));return FReply::Handled();})];
    SceneControls->AddSlot().AutoHeight().Padding(0,4)[Sizes];
    SceneControls->AddSlot().AutoHeight().Padding(0,2)[SNew(SButton).IsEnabled_Lambda([this](){return !bRunning&&!bPreparing&&!bDatasetRendering;})
        .Text(FText::FromString(TEXT("Go to these coordinates (demo scene build)")))
        .ToolTipText(FText::FromString(TEXT("Build the demo scene at the latitude / longitude above with this radius (same chain as Demo > Update scene here) and move the camera there. A pasted \"lat, lon\" pair in the latitude field also works.")))
        .OnClicked_Lambda([this](){const FString A=LatitudeInput->GetText().ToString().TrimStartAndEnd();
            ExploreCoordinates(A.Contains(TEXT(","))||A.Contains(TEXT(" "))?A:A+TEXT(" ")+LongitudeInput->GetText().ToString());return FReply::Handled();})];
    Field(SceneControls,TEXT("Distant scenery radius (km; 0 off, 2–20)"),TEXT("10"),ContextRadiusInput);
    Field(SceneControls,TEXT("Skyline radius (km; 0 off, 20–150)"),TEXT("0"),HorizonRadiusInput);
    Field(SceneControls,TEXT("Surrounding buildings / trees radius (km; 0 off, 1–5)"),TEXT("2"),FeatureRadiusInput);
    Field(SceneControls,TEXT("Surrounding tree spacing (8–30 m; larger is faster)"),TEXT("12"),TreeSpacingInput);
    SceneControls->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){
        const TSharedPtr<FJsonObject>* Context=nullptr;const double R=LoadedScene&&LoadedScene->TryGetObjectField(TEXT("surroundings"),Context)?(*Context)->GetNumberField(TEXT("radius_m")):0;
        const TSharedPtr<FJsonObject>* Features=nullptr;const double F=Context&&(*Context)->TryGetObjectField(TEXT("features"),Features)?(*Features)->GetNumberField(TEXT("radius_m")):0;
        const TSharedPtr<FJsonObject>* Horizon=nullptr;const double H=LoadedScene&&LoadedScene->TryGetObjectField(TEXT("distant_horizon"),Horizon)?(*Horizon)->GetNumberField(TEXT("radius_m")):0;
        return FText::FromString(FString::Printf(TEXT("Loaded simulation area: %.0f m across. Nearby terrain/water: %.1f km radius. Buildings/trees: %.1f km radius. Skyline: %.1f km radius. Requested sizes apply on preparation."),RadiusM*2,R/1000,F/1000,H/1000));})];
    SceneControls->AddSlot().AutoHeight().Padding(0,5)[SNew(SCheckBox).IsChecked_Lambda([this](){return bPrepareGeneratedLakebeds?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bPrepareGeneratedLakebeds=State==ECheckBoxState::Checked;})[Text(TEXT("Generate missing lakebeds"))]];
    SceneControls->AddSlot().AutoHeight()[Text(TEXT("Generated depths are estimates, labeled in exports. Applies when preparing a location."))];
    SceneControls->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bPrepareWetBanks?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bPrepareWetBanks=State==ECheckBoxState::Checked;})[Text(TEXT("Wet shores and submerged ground"))]];
    SceneControls->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bPrepareDetailedBuildings?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bPrepareDetailedBuildings=State==ECheckBoxState::Checked;})[Text(TEXT("Detailed buildings"))]];
    SceneControls->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bPrepareUrbanCanopy?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bPrepareUrbanCanopy=State==ECheckBoxState::Checked;})[Text(TEXT("Extra trees from maps and imagery"))]];
    SceneControls->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bPreparePedestrianSurfaces?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bPreparePedestrianSurfaces=State==ECheckBoxState::Checked;})[Text(TEXT("Mapped footways (runtime terrain only)"))]];
    SceneControls->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bPrepareGroundAlbedo?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bPrepareGroundAlbedo=State==ECheckBoxState::Checked;})[Text(TEXT("Natural ground shading (runtime terrain)"))]];
    SceneControls->AddSlot().AutoHeight().Padding(0,6)[SNew(SButton).Text(FText::FromString(TEXT("Prepare location only (advanced options below; no demo extras)"))).OnClicked_Lambda([this](){PrepareLocation();return FReply::Handled();})];
    SceneControls->AddSlot().AutoHeight()[Text(TEXT("Finer open regional elevation and aerial imagery where supported. Global fallback: 30 m surface elevation / 10 m satellite imagery. Actual source spacing and display limits are recorded with each scene."))];
    auto Cached=SNew(SVerticalBox);
    Field(Cached,TEXT("Cached scene file"),FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/scenes")/(SceneName+TEXT(".json"))),SceneInput);
    Cached->AddSlot().AutoHeight().Padding(0,4)[SNew(SButton).Text(FText::FromString(TEXT("Load cached scene"))).OnClicked_Lambda([this](){if(LoadScene(SceneInput->GetText().ToString())) BuildScene();return FReply::Handled();})];
    SceneControls->AddSlot().AutoHeight()[Cached];Column->AddSlot().AutoHeight()[SceneControls];
    auto CameraControls=SNew(SVerticalBox).IsEnabled_Lambda([this](){return !(bRunning&&bRecording)&&!bDatasetRendering&&!bPreparing;});
    CameraControls->AddSlot().AutoHeight().Padding(0,4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(FString::Printf(TEXT("Grass detail distance: %.0f m · shorter is faster"),GrassCullEndM));})];
    auto GrassRanges=SNew(SHorizontalBox);
    for(int32 R:{18,32,64})GrassRanges->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(FString::Printf(TEXT("%d m"),R))).OnClicked_Lambda([this,R](){SetGrassRange(R);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[GrassRanges];
    auto Cameras=SNew(SHorizontalBox);const TArray<FString> Modes={TEXT("Ground"),TEXT("Aerial"),TEXT("High altitude")};
    for(int32 I=0;I<3;++I) Cameras->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(Modes[I])).OnClicked_Lambda([this,I](){CameraPreset(I);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight().Padding(0,8)[Cameras];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect street lighting"))).IsEnabled_Lambda([this](){return !StreetLights.IsEmpty();}).OnClicked_Lambda([this](){CameraPreset(3);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect utility poles and wires"))).IsEnabled_Lambda([this](){return LoadedScene && LoadedScene->HasField(TEXT("utilities")) && !LoadedScene->GetObjectField(TEXT("utilities"))->GetArrayField(TEXT("poles")).IsEmpty();}).OnClicked_Lambda([this](){CameraPreset(11);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect demo vehicle"))).IsEnabled_Lambda([this](){return !Targets.IsEmpty() && !(bRunning && bRecording);}).OnClicked_Lambda([this](){CameraPreset(7);return FReply::Handled();})];
    for(int32 Mode:{12,13})CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(Mode==12?TEXT("Follow ship prototype"):TEXT("Follow aircraft prototype"))).IsEnabled_Lambda([this](){return !FleetTargets.IsEmpty()&&!(bRunning&&bRecording);}).OnClicked_Lambda([this,Mode](){CameraPreset(Mode);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect building facade"))).IsEnabled_Lambda([this](){return LoadedScene && LoadedScene->HasField(TEXT("building_inspection"));}).OnClicked_Lambda([this](){CameraPreset(8);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect inferred roof equipment"))).OnClicked_Lambda([this](){CameraPreset(9);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect mapped natural shoreline"))).IsEnabled_Lambda([this](){return LoadedScene && LoadedScene->HasField(TEXT("coastal_surface"));}).OnClicked_Lambda([this](){CameraPreset(10);return FReply::Handled();})];
    auto GroundViews=SNew(SHorizontalBox);const TArray<FString> SurfaceNames={TEXT("Inspect grass"),TEXT("Soil"),TEXT("Sand / gravel")};
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect lake"))).IsEnabled_Lambda([this](){
        const TSharedPtr<FJsonObject>* Inland=nullptr;if(!LoadedScene||!LoadedScene->TryGetObjectField(TEXT("inland_water"),Inland))return false;
        for(const auto& Value:(*Inland)->GetArrayField(TEXT("bodies")))if(Value->AsObject()->HasField(TEXT("inspection")))return true;return false;
    }).OnClicked_Lambda([this](){CameraPreset(16);return FReply::Handled();})];
    auto LakeControls=SNew(SVerticalBox).IsEnabled_Lambda([this](){return !InlandWaterMaterials.IsEmpty()&&!(bRunning&&bRecording)&&!bDatasetRendering;});
    Field(LakeControls,TEXT("Lake wind at 10 m (0-12 m/s)"),FString::SanitizeFloat(LakeWindSpeed),LakeWindInput);
    Field(LakeControls,TEXT("Wind from bearing (0-360 degrees true)"),FString::SanitizeFloat(LakeWindFromDeg),LakeWindDirectionInput);
    LakeControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Apply lake wind"))).OnClicked_Lambda([this](){
        double Speed=0,Direction=0;
        if(LexTryParseString(Speed,*LakeWindInput->GetText().ToString())&&LexTryParseString(Direction,*LakeWindDirectionInput->GetText().ToString())&&FMath::IsFinite(Speed)&&FMath::IsFinite(Direction)&&Speed>=0&&Speed<=12&&Direction>=0&&Direction<=360){LakeWindSpeed=Speed;LakeWindFromDeg=Direction;ApplyLakeWind();}
        LakeWindInput->SetText(FText::FromString(FString::SanitizeFloat(LakeWindSpeed)));LakeWindDirectionInput->SetText(FText::FromString(FString::SanitizeFloat(LakeWindFromDeg)));return FReply::Handled();
    })];
    LakeControls->AddSlot().AutoHeight()[Text(TEXT("Scenario wind for lakes; loaded-area fetch estimate. No currents or shallow-water model."))];
    CameraControls->AddSlot().AutoHeight()[LakeControls];
    SyncOceanFields();
    auto OceanControls=SNew(SVerticalBox).IsEnabled_Lambda([this](){
        const TSharedPtr<FJsonObject>* Coast=nullptr;FString Status;
        return !bRunning&&!bPreparing&&!bDatasetRendering&&LoadedScene&&LoadedScene->TryGetObjectField(TEXT("coast"),Coast)&&(*Coast)->TryGetStringField(TEXT("status"),Status)&&Status==TEXT("resolved");
    });
    OceanControls->AddSlot().AutoHeight().Padding(0,8,0,3)[Text(TEXT("Coastal waves"))];
    OceanControls->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bOceanSpectralRequested?ECheckBoxState::Checked:ECheckBoxState::Unchecked;})
        .OnCheckStateChanged_Lambda([this](ECheckBoxState State){bOceanSpectralRequested=State==ECheckBoxState::Checked;})[Text(TEXT("Use spectral coastal waves"))]];
    auto OceanPresets=SNew(SHorizontalBox);
    for(int32 I=0;I<3;++I) {
        const double Wind=I==0?2.:I==1?8.:18.,FetchKm=I==0?5.:I==1?50.:200.;
        const FString Label=I==0?TEXT("Calm"):I==1?TEXT("Moderate"):TEXT("Storm");
        OceanPresets->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(Label))
            .ToolTipText(FText::FromString(FString::Printf(TEXT("Scenario wind %.0f m/s, fetch %.0f km. Keeps your wind direction, resolution and wave seed. Press Apply coastal waves to use it."),Wind,FetchKm)))
            .OnClicked_Lambda([this,I](){SelectOceanPreset(I);return FReply::Handled();})];
    }
    OceanControls->AddSlot().AutoHeight()[OceanPresets];
    Field(OceanControls,TEXT("Wind at 10 m (0–35 m/s)"),FString::SanitizeFloat(OceanWindU10),OceanWindInput);
    Field(OceanControls,TEXT("Wind from bearing (0–360 degrees true)"),FString::SanitizeFloat(OceanWindFromDeg),OceanDirectionInput);
    Field(OceanControls,TEXT("Open-water fetch (0.1–1000 km)"),FString::SanitizeFloat(OceanFetchM/1000.),OceanFetchInput);
    Field(OceanControls,TEXT("Wave resolution (64 / 128 / 256 / 512)"),FString::FromInt(OceanGrid),OceanGridInput);
    auto OceanQuality=SNew(SHorizontalBox);
    for(int32 Grid:{64,128,256,512})OceanQuality->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::AsNumber(Grid)).ToolTipText(FText::FromString(Grid==512?TEXT("Highest surface resolution; scenery only. Matching ship response supports up to 256."):TEXT("Wave resolution. Higher values cost more GPU and vessel preparation time."))).OnClicked_Lambda([this,Grid](){OceanGridInput->SetText(FText::FromString(FString::FromInt(Grid)));SetStatus(Grid==512?TEXT("512 selected for scenery. Choose 256 or below to include ships, then apply coastal waves."):TEXT("Wave resolution selected. Apply coastal waves to use it; higher resolution costs more GPU time."));return FReply::Handled();})];
    OceanControls->AddSlot().AutoHeight()[OceanQuality];
    Field(OceanControls,TEXT("Wave seed (integer; repeatable wave realization)"),FString::FromInt(OceanSeed),OceanSeedInput);
    Field(OceanControls,TEXT("Whitecap / foam strength (0–2; 0 off)"),FString::SanitizeFloat(OceanFoamStrength),OceanFoamStrengthInput);
    Field(OceanControls,TEXT("Whitecap slope threshold (0.05–1)"),FString::SanitizeFloat(OceanFoamThreshold),OceanFoamThresholdInput);
    Field(OceanControls,TEXT("Fine surface detail (0–2)"),FString::SanitizeFloat(OceanMicroDetail),OceanMicroDetailInput);
    Field(OceanControls,TEXT("Water darkening (1–8)"),FString::SanitizeFloat(OceanWaterDarkening),OceanDarkeningInput);
    Field(OceanControls,TEXT("Breaking crest / spray strength (0–2; 0 off)"),FString::SanitizeFloat(OceanBreakerStrength),OceanBreakersInput);
    SyncOceanFields();
    OceanControls->AddSlot().AutoHeight().Padding(0,4)[SNew(SButton).Text(FText::FromString(TEXT("Apply coastal waves"))).OnClicked_Lambda([this](){ApplyOceanSettings();return FReply::Handled();})];
    OceanControls->AddSlot().AutoHeight()[Text(TEXT("Scenario conditions for coastal water. Higher resolution represents finer waves. Apply while stopped; vessel motion is prepared for the selected waves when the simulation starts."))];
    CameraControls->AddSlot().AutoHeight()[OceanControls];
    CameraControls->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){
        const TSharedPtr<FJsonObject>* Coast=nullptr;FString Status;
        if(!LoadedScene||!LoadedScene->TryGetObjectField(TEXT("coast"),Coast)||!(*Coast)->TryGetStringField(TEXT("status"),Status)||Status!=TEXT("resolved"))return FText::FromString(TEXT("Coastal controls become available at a resolved coastline. Inland lakes and wetlands use their own surface models."));
        if(!bSpectralOcean)return FText::FromString(TEXT("Applied coastal surface: lightweight waves. Enable spectral waves and apply to use the wind, fetch, resolution and seed above."));
        return FText::FromString(FString::Printf(TEXT("Applied coastal surface: spectral waves. Wind %.1f m/s from %.0f°, fetch %.1f km, grid %d, seed %d.%s"),OceanWindU10,OceanWindFromDeg,OceanFetchM/1000.,OceanGrid,OceanSeed,bRunning?TEXT(" Stop the simulation to change it."):TEXT("")));
    })];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect rock detail"))).IsEnabled_Lambda([this](){const TSharedPtr<FJsonObject>* Rocks=nullptr;return LoadedScene && LoadedScene->TryGetObjectField(TEXT("rocks"),Rocks) && (*Rocks)->HasField(TEXT("inspection"));}).OnClicked_Lambda([this](){CameraPreset(17);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect rock outcrop"))).IsEnabled_Lambda([this](){const TSharedPtr<FJsonObject>* Outcrops=nullptr;return LoadedScene && LoadedScene->TryGetObjectField(TEXT("outcrops"),Outcrops) && (*Outcrops)->HasField(TEXT("inspection"));}).OnClicked_Lambda([this](){CameraPreset(18);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect shrubs"))).IsEnabled_Lambda([this](){const TSharedPtr<FJsonObject>* Layer=nullptr;return LoadedScene&&LoadedScene->TryGetObjectField(TEXT("shrubs"),Layer)&&(*Layer)->HasField(TEXT("inspection"));}).OnClicked_Lambda([this](){CameraPreset(19);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Inspect rocky shoreline"))).IsEnabled_Lambda([this](){const TSharedPtr<FJsonObject>* Layer=nullptr;return LoadedScene&&LoadedScene->TryGetObjectField(TEXT("shore_outcrops"),Layer)&&(*Layer)->HasField(TEXT("inspection"));}).OnClicked_Lambda([this](){CameraPreset(20);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text_Lambda([this](){return FText::FromString(bShrubWindEnabled?TEXT("Shrub wind: enabled"):TEXT("Shrub wind: still"));}).IsEnabled_Lambda([this](){return (ShrubProvenance.IsValid()||UnderstoryProvenance.IsValid())&&!bRunning&&!bDatasetRendering;}).OnClicked_Lambda([this](){bShrubWindEnabled=!bShrubWindEnabled;if(ShrubProvenance.IsValid())ShrubProvenance->SetBoolField(TEXT("wind_enabled"),bShrubWindEnabled);if(UnderstoryProvenance.IsValid())UnderstoryProvenance->SetBoolField(TEXT("wind_enabled"),bShrubWindEnabled);return FReply::Handled();})];
    for(int32 I=0;I<3;++I) GroundViews->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(SurfaceNames[I])).IsEnabled_Lambda([this](){return LoadedScene && LoadedScene->HasTypedField<EJson::Object>(TEXT("ground_materials"));}).OnClicked_Lambda([this,I](){CameraPreset(4+I);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[GroundViews];
    for(int32 Mode:{14,15})CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(Mode==14?TEXT("Inspect mapped / inferred rock"):TEXT("Inspect persistent snow / ice"))).IsEnabled_Lambda([this,Mode](){
        const TSharedPtr<FJsonObject> *Ground=nullptr,*Natural=nullptr;
        return LoadedScene && LoadedScene->TryGetObjectField(TEXT("ground_materials"),Ground) && (*Ground)->TryGetObjectField(TEXT("natural_surfaces"),Natural) && (*Natural)->GetObjectField(TEXT("inspection_points"))->HasField(Mode==14?TEXT("rock"):TEXT("snow"));
    }).OnClicked_Lambda([this,Mode](){CameraPreset(Mode);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight().Padding(0,4)[Text(TEXT("Fly camera and speed: top of this panel. Free flight has no collision."))];
    Field(CameraControls,TEXT("Sun / moon date and time (UTC)"),EnvironmentUtc.ToIso8601(),DateInput);
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Visibility_Lambda([this](){return bDatasetMode?EVisibility::Collapsed:EVisibility::Visible;}).Text_Lambda([this](){return FText::FromString(bDemoAutoExposure?TEXT("Demo exposure: eye adaptation"):TEXT("Demo exposure: manual camera"));}).OnClicked_Lambda([this](){bDemoAutoExposure=!bDemoAutoExposure;ApplyPreviewExposure();return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight().Padding(0,4)[SNew(SButton).Text(FText::FromString(TEXT("Apply time at this location"))).OnClicked_Lambda([this](){ApplyEnvironment();return FReply::Handled();})];
    Field(CameraControls,TEXT("Artificial skyglow (mcd/m², 0 = natural sky)"),FString::SanitizeFloat(SkyGlowMcd),SkyGlowInput);
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Apply skyglow override"))).OnClicked_Lambda([this](){double Value=0;if(!LexTryParseString(Value,*SkyGlowInput->GetText().ToString())||!FMath::IsFinite(Value)||Value<0||Value>100){SetStatus(TEXT("Skyglow must be 0–100 mcd/m²."));return FReply::Handled();}SkyGlowMcd=Value;bManualSkyGlow=true;ApplyEnvironment(false);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Use local lighting estimate"))).OnClicked_Lambda([this](){bManualSkyGlow=false;ApplyEnvironment(false);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(bManualSkyGlow?TEXT("Skyglow: manual override. Global nighttime-light data integration is pending."):TEXT("Skyglow: local lamp-density estimate; surrounding cities are not included yet."));})];
    CameraControls->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(TideStatus());})];
    CameraControls->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){
        const TSharedPtr<FJsonObject>* Stage=nullptr;const TSharedPtr<FJsonObject>* Source=nullptr;FString Day,Quality;
        if(!LoadedScene||!LoadedScene->TryGetObjectField(TEXT("wetland_hydrology"),Stage)||!(*Stage)->TryGetStringField(TEXT("surface_day"),Day))return FText::GetEmpty();
        if((*Stage)->TryGetObjectField(TEXT("source"),Source))(*Source)->TryGetStringField(TEXT("status"),Quality);
        return FText::FromString(FString::Printf(TEXT("Wetland water: daily model %s · %s. Fixed source date; changing lighting UTC does not refresh it. Re-prepare the location for another date."),*Day,*Quality));})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).IsEnabled_Lambda([this](){return !bPreparing;}).Text(FText::FromString(TEXT("Download tides for applied UTC date"))).OnClicked_Lambda([this](){PrepareTides();return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).IsEnabled_Lambda([this](){return !bPreparing && !TideSamples.empty();}).Text_Lambda([this](){return FText::FromString(bTidesEnabled?TEXT("Water level: predicted tide"):TEXT("Water level: static"));}).OnClicked_Lambda([this](){bTidesEnabled=!bTidesEnabled;WaterTimeS=0;UpdateWater(0);return FReply::Handled();})];
    auto Weather=SNew(SHorizontalBox);const TArray<FString> WeatherNames={TEXT("Clear"),TEXT("Haze"),TEXT("Fog")};
    for(int32 I=0;I<3;++I) Weather->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(WeatherNames[I])).IsEnabled_Lambda([this](){return !(bRunning&&bRecording)&&!bPreparing&&!bDatasetRendering;}).OnClicked_Lambda([this,I](){const double Range=I==0?30000.:I==1?5000.:200.;if(ApplyFogSettings(true,Range,FogReferenceAltitudeASLM,FogScaleHeightM,FogAlbedo,FogPhaseG,FogViewDistanceM)){WeatherMode=I;SyncFogFields();}return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[Weather];
    AddAtmosphereControls(CameraControls);
    CameraControls->AddSlot().AutoHeight().Padding(0,4)[SNew(SButton).Text_Lambda([this](){return FText::FromString(bStreetLightsEnabled?TEXT("Streetlights: automatic at dusk"):TEXT("Streetlights: disabled"));}).OnClicked_Lambda([this](){bStreetLightsEnabled=!bStreetLightsEnabled;ApplyEnvironment(false);return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text_Lambda([this](){return FText::FromString(bGrassEnabled?TEXT("Near-field grass: enabled"):TEXT("Near-field grass: disabled"));}).OnClicked_Lambda([this](){bGrassEnabled=!bGrassEnabled;return FReply::Handled();})];
    CameraControls->AddSlot().AutoHeight()[SNew(SButton).Text_Lambda([this](){return FText::FromString(bGrassWindEnabled?TEXT("Grass wind: enabled"):TEXT("Grass wind: still"));}).OnClicked_Lambda([this](){bGrassWindEnabled=!bGrassWindEnabled;return FReply::Handled();})];
    auto Optics=SNew(SVerticalBox);
    Field(Optics,TEXT("Exposure (ms) / aperture (f-number)"),FString::SanitizeFloat(ExposureS*1000),ExposureInput);
    Optics->AddSlot().AutoHeight().Padding(0,3)[SAssignNew(ApertureInput,SEditableTextBox).Text(FText::FromString(FString::SanitizeFloat(Aperture)))];
    Field(Optics,TEXT("ISO (manual exposure; no automatic night boost)"),FString::SanitizeFloat(CameraIso),IsoInput);
    Field(Optics,TEXT("Focal length (mm) / focus distance (m)"),FString::SanitizeFloat(FocalMm),FocalInput);
    Optics->AddSlot().AutoHeight().Padding(0,3)[SAssignNew(FocusInput,SEditableTextBox).Text(FText::FromString(FString::SanitizeFloat(FocusM)))];
    Optics->AddSlot().AutoHeight().Padding(0,4)[SNew(SButton).Text(FText::FromString(TEXT("Apply camera settings"))).OnClicked_Lambda([this](){ApplyCameraSettings();return FReply::Handled();})];
    Optics->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Daylight start: ISO 100, f/8, 2 ms")))
        .ToolTipText(FText::FromString(TEXT("Apply a manual exposure starting point for sunlit outdoor scenes. Keeps focal length and focus distance. Adjust for the actual light and desired shutter blur.")))
        .OnClicked_Lambda([this](){IsoInput->SetText(FText::FromString(TEXT("100")));ApertureInput->SetText(FText::FromString(TEXT("8")));ExposureInput->SetText(FText::FromString(TEXT("2")));ApplyCameraSettings();return FReply::Handled();})];
    Optics->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(FString::Printf(TEXT("Manual EV100 %.2f. Demo eye adaptation can override preview brightness."),FMath::Log2(Aperture*Aperture/ExposureS*100/CameraIso)));})];
    CameraControls->AddSlot().AutoHeight()[Optics];Column->AddSlot().AutoHeight()[CameraControls];
    auto RunControls=SNew(SVerticalBox).IsEnabled_Lambda([this](){return !bRunning && !bPreparing && !bDatasetRendering;});
    BoatModelOptions.Empty();LargeShipModelOptions.Empty();AircraftModelOptions.Empty();FleetModelLabels.Empty();AircraftPaintModels.Empty();
    FString FleetText;TSharedPtr<FJsonObject> FleetCatalog;
    const FString FleetPath=FPaths::ProjectDir()/TEXT("data/assets/vehicles/fleet_catalog.json");
    if(IFileManager::Get().FileSize(*FleetPath)<=4ll*1024*1024&&FFileHelper::LoadFileToString(FleetText,*FleetPath)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FleetText),FleetCatalog)&&FleetCatalog&&FleetCatalog->HasTypedField<EJson::Object>(TEXT("models"))) {
        const auto Models=FleetCatalog->GetObjectField(TEXT("models"));TArray<FString> Keys;for(const auto& Pair:Models->Values)Keys.Add(FString(*Pair.Key));Keys.Sort();
        for(const auto& Key:Keys) {
            const auto Model=Models->TryGetField(Key)->AsObject();bool Geometry=false,Playback=false;FString FleetRole,Label;
            if(!Model||!Model->TryGetBoolField(TEXT("geometry_ready"),Geometry)||!Geometry||!Model->TryGetBoolField(TEXT("playback_ready"),Playback)||!Playback||!Model->TryGetStringField(TEXT("fleet_role"),FleetRole)||!Model->TryGetStringField(TEXT("display_name"),Label))continue;
            auto* Options=FleetRole==TEXT("boat")?&BoatModelOptions:FleetRole==TEXT("large_ship")?&LargeShipModelOptions:FleetRole==TEXT("aircraft")?&AircraftModelOptions:nullptr;
            if(Options){Options->Add(MakeShared<FString>(Key));FleetModelLabels.Add(Key,Label);}
            if(FleetRole==TEXT("aircraft")&&Model->HasTypedField<EJson::Object>(TEXT("solid_paint")))AircraftPaintModels.Add(Key);
        }
    }
    auto ModelChoice=[this,RunControls](const TCHAR* Label,TArray<TSharedPtr<FString>>& Options,FString& Selected) {
        RunControls->AddSlot().AutoHeight().Padding(0,4)[SNew(STextBlock).Text(FText::FromString(Label))];
        FString* Id=&Selected;TSharedPtr<FString> Initial;for(const auto& Value:Options)if(*Value==Selected)Initial=Value;
        RunControls->AddSlot().AutoHeight()[SNew(SComboBox<TSharedPtr<FString>>).OptionsSource(&Options).InitiallySelectedItem(Initial)
            .OnGenerateWidget_Lambda([this](TSharedPtr<FString> Item){return SNew(STextBlock).Text(FText::FromString(Item?FleetModelLabels.FindRef(*Item):TEXT("Unavailable model")));})
            .OnSelectionChanged_Lambda([this,Id](TSharedPtr<FString> Item,ESelectInfo::Type){if(Item){if(*Id!=*Item&&(Id==&BoatModelId||Id==&LargeShipModelId))ShipFleetModelIds.Empty();*Id=*Item;if(Id==&AircraftModelId&&!AircraftPaintModels.Contains(*Id))AircraftPaint=TEXT("Source");}})
            [SNew(STextBlock).AutoWrapText(true).Text_Lambda([this,Id](){const FString* Label=FleetModelLabels.Find(*Id);return FText::FromString(Label?*Label:TEXT("Unavailable model"));})]];
    };
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FLEET_UI aircraft_models=%d paint_models=%d catalog_bytes=%lld"),AircraftModelOptions.Num(),AircraftPaintModels.Num(),IFileManager::Get().FileSize(*FleetPath));
    RunControls->AddSlot().AutoHeight().Padding(0,6)[SNew(SButton).Text_Lambda([this](){return FText::FromString(bConnectedTraffic?TEXT("Traffic: connected SUMO (experimental)"):TEXT("Traffic: bounded native lanes"));}).OnClicked_Lambda([this](){bConnectedTraffic=!bConnectedTraffic;return FReply::Handled();})];
    RunControls->AddSlot().AutoHeight()[Text(TEXT("Connected Demo prepares 120 seconds with vehicle arrivals/departures. Dataset recording requires physical motion checks to pass. Lane geometry and road alignment remain under development."))];
    Field(RunControls,TEXT("Ground vehicles (0–500)"),FString::FromInt(TargetCount),CountInput);
    RunControls->AddSlot().AutoHeight().Padding(0,3)[SNew(SButton)
        .Text_Lambda([this](){return FText::FromString(GroundVehiclePaint==TEXT("Source")?TEXT("Vehicle colors: imported finishes"):TEXT("Vehicle colors: varied body paint"));})
        .IsEnabled_Lambda([this](){return !bRunning&&!bDatasetRendering&&!bPreparing;})
        .OnClicked_Lambda([this](){SetGroundVehiclePaint(GroundVehiclePaint==TEXT("Source")?TEXT("Varied"):TEXT("Source"));return FReply::Handled();})];
    RunControls->AddSlot().AutoHeight().Padding(0,4)[Text(TEXT("Small displacement boats"))];
    RunControls->AddSlot().AutoHeight()[SAssignNew(ShipInput,SEditableTextBox).Text(FText::FromString(FString::FromInt(ShipCount)))
        .OnTextChanged_Lambda([this](const FText& Value){int32 Count=0;if(!LexTryParseString(Count,*Value.ToString())||Count!=ShipCount)ShipFleetModelIds.Empty();})];
    ModelChoice(TEXT("Boat model"),BoatModelOptions,BoatModelId);
    RunControls->AddSlot().AutoHeight().Padding(0,4)[Text(TEXT("Large displacement ships"))];
    RunControls->AddSlot().AutoHeight()[SAssignNew(LargeShipInput,SEditableTextBox).Text(FText::FromString(FString::FromInt(LargeShipCount)))
        .OnTextChanged_Lambda([this](const FText& Value){int32 Count=0;if(!LexTryParseString(Count,*Value.ToString())||Count!=LargeShipCount)ShipFleetModelIds.Empty();})];
    RunControls->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Visibility_Lambda([this](){return ShipFleetModelIds.IsEmpty()?EVisibility::Collapsed:EVisibility::Visible;})
        .Text_Lambda([this](){return FText::FromString(FString::Printf(TEXT("Loaded mixed ship selection: %d vessels. Changing a ship count or model returns to the two role selections."),ShipFleetModelIds.Num()));})];
    ModelChoice(TEXT("Ship model"),LargeShipModelOptions,LargeShipModelId);
    Field(RunControls,TEXT("Aircraft overflights"),FString::FromInt(AircraftCount),AircraftInput);
    RunControls->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bShipWakes?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bShipWakes=State==ECheckBoxState::Checked;UpdateVesselWakes(WaterTimeS);})[Text(TEXT("Ship wakes · experimental optical model"))]];
    RunControls->AddSlot().AutoHeight()[SNew(SCheckBox).IsEnabled_Lambda([this](){return !HasSpectralCoast();}).ToolTipText(FText::FromString(TEXT("Spectral coastal waves use their matching ship response automatically. This alternative response model applies to lightweight coastal waves."))).IsChecked_Lambda([this](){return bLinearShipSeakeeping?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bLinearShipSeakeeping=State==ECheckBoxState::Checked;})[Text(TEXT("Hull-based ship waves · experimental, slower preparation"))]];
    ModelChoice(TEXT("Aircraft model"),AircraftModelOptions,AircraftModelId);
    AircraftPaintOptions.Empty();AircraftPaintLabels.Empty();
    for(const auto& Pair:TArray<TPair<FString,FString>>{{TEXT("Source"),TEXT("Imported finish")},{TEXT("Varied"),TEXT("Varied solid colors")},{TEXT("White"),TEXT("White")},{TEXT("Blue"),TEXT("Blue")},{TEXT("Red"),TEXT("Red")},{TEXT("Yellow"),TEXT("Yellow")},{TEXT("Gray"),TEXT("Dark gray")}}){AircraftPaintOptions.Add(MakeShared<FString>(Pair.Key));AircraftPaintLabels.Add(Pair.Key,Pair.Value);}
    TSharedPtr<FString> InitialPaint;for(const auto& Item:AircraftPaintOptions)if(*Item==AircraftPaint)InitialPaint=Item;
    RunControls->AddSlot().AutoHeight().Padding(0,4)[Text(TEXT("Aircraft solid paint"))];
    RunControls->AddSlot().AutoHeight()[SNew(SComboBox<TSharedPtr<FString>>).OptionsSource(&AircraftPaintOptions).InitiallySelectedItem(InitialPaint)
        .IsEnabled_Lambda([this](){return AircraftPaintModels.Contains(AircraftModelId);})
        .OnGenerateWidget_Lambda([this](TSharedPtr<FString> Item){return SNew(STextBlock).Text(FText::FromString(Item?AircraftPaintLabels.FindRef(*Item):TEXT("Imported finish")));})
        .OnSelectionChanged_Lambda([this](TSharedPtr<FString> Item,ESelectInfo::Type){if(Item)AircraftPaint=*Item;})
        [SNew(STextBlock).Text_Lambda([this](){return FText::FromString(AircraftPaintLabels.FindRef(AircraftPaint));})]];
    RunControls->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(AircraftPaintModels.Contains(AircraftModelId)?TEXT("Optional solid exterior colors. Imported finish is the default; glass, tyres and other details are preserved."):TEXT("This aircraft uses its imported finish. Solid paint requires reviewed untextured exterior materials."));})];
    RunControls->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Scenery only: set all vehicle counts to zero"))).OnClicked_Lambda([this](){
        TargetCount=ShipCount=LargeShipCount=AircraftCount=0;ShipFleetModelIds.Empty();bConnectedTraffic=false;
        for(auto Input:{CountInput,ShipInput,LargeShipInput,AircraftInput})if(Input)Input->SetText(FText::FromString(TEXT("0")));
        return FReply::Handled();})];
    RunControls->AddSlot().AutoHeight()[Text(TEXT("Zero vehicles records the environment and camera. Object tracks are empty; enable RGB export for images."))];
    RunControls->AddSlot().AutoHeight()[Text(TEXT("Ships and aircraft: experimental, uncalibrated motion profiles. Up to 32 combined. Ships require mapped water, verified depth and room for the entire route. Fleet demos stop at the selected duration."))];
    RunControls->AddSlot().AutoHeight()[BuildAircraftWeatherControls()];
    RunControls->AddSlot().AutoHeight()[BuildScenePeopleControls()];
    Field(RunControls,TEXT("Run duration (seconds)"),FString::SanitizeFloat(DurationS),DurationInput);
    auto Dataset=SNew(SVerticalBox).Visibility_Lambda([this](){return bDatasetMode?EVisibility::Visible:EVisibility::Collapsed;});
    Field(Dataset,TEXT("Observation noise (sigma, metres)"),TEXT("1.0"),NoiseInput);
    Dataset->AddSlot().AutoHeight().Padding(0,6)[SNew(SButton).Text_Lambda([this](){return FText::FromString(bExportRgb?TEXT("Export RGB sequence and tracks"):TEXT("Export tracks only"));}).OnClicked_Lambda([this](){bExportRgb=!bExportRgb;return FReply::Handled();})];
    auto Images=SNew(SVerticalBox).Visibility_Lambda([this](){return bExportRgb?EVisibility::Visible:EVisibility::Collapsed;});
    Field(Images,TEXT("Image width / height (64-4096 pixels)"),FString::FromInt(ImageWidth),ImageWidthInput);
    Images->AddSlot().AutoHeight()[SAssignNew(ImageHeightInput,SEditableTextBox).Text(FText::FromString(FString::FromInt(ImageHeight)))];
    Field(Images,TEXT("Image frame rate (1-120 FPS)"),FString::FromInt(ImageFps),ImageFpsInput);
    Field(Images,TEXT("Temporal quality samples (1-64)"),FString::FromInt(ImageTemporalSamples),ImageSamplesInput);
    Images->AddSlot().AutoHeight()[SNew(SCheckBox).IsEnabled_Lambda([this](){return !bRunning&&!bDatasetRendering;}).IsChecked_Lambda([this](){return bStableRenderSampling?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bStableRenderSampling=State==ECheckBoxState::Checked;})[Text(TEXT("Reduce rendering flicker"))]];
    Images->AddSlot().AutoHeight()[Text(TEXT("Reuses random shading samples between frames. Residual grain can remain; this is separate from sensor noise."))];
    Images->AddSlot().AutoHeight()[Text(TEXT("RGB PNGs render after motion recording. Exposure must fit the frame interval. Sensor width is preserved; active sensor height follows image shape. Depth, identity masks, rolling shutter and sensor noise remain pending."))];
    Dataset->AddSlot().AutoHeight()[Images];
    Dataset->AddSlot().AutoHeight()[Text(TEXT("Camera path: fly to each viewpoint, press Esc, then save it. The path spans the recording duration. No collision avoidance; lake detail stays centred on the start."))];
    auto PathButtons=SNew(SHorizontalBox);
    PathButtons->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(TEXT("Save path start"))).OnClicked_Lambda([this](){CaptureCameraPathEndpoint(false);return FReply::Handled();})];
    PathButtons->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(TEXT("Save path end"))).OnClicked_Lambda([this](){CaptureCameraPathEndpoint(true);return FReply::Handled();})];
    Dataset->AddSlot().AutoHeight()[PathButtons];
    Dataset->AddSlot().AutoHeight()[SNew(SButton).IsEnabled_Lambda([this](){return bCameraPathStartSet&&bCameraPathEndSet;}).Text_Lambda([this](){return FText::FromString(bCameraPathEnabled?TEXT("Camera path: enabled"):TEXT("Camera path: disabled"));}).OnClicked_Lambda([this](){bCameraPathEnabled=!bCameraPathEnabled;if(bCameraPathEnabled)bExportRgb=true;return FReply::Handled();})];
    Dataset->AddSlot().AutoHeight()[SNew(STextBlock).Text_Lambda([this](){return FText::FromString(FString::Printf(TEXT("Start: %s · End: %s · reset on scene change"),bCameraPathStartSet?TEXT("saved"):TEXT("missing"),bCameraPathEndSet?TEXT("saved"):TEXT("missing")));})];
    Dataset->AddSlot().AutoHeight().Padding(0,6)[Text(TEXT("30 Hz CSV truth + noisy tracks and JSON provenance are always saved."))];
    RunControls->AddSlot().AutoHeight()[Dataset];Field(RunControls,TEXT("Random seed"),FString::FromInt(Seed),SeedInput);
    Footer->AddSlot().AutoHeight().Padding(0,8)[SNew(SButton).IsEnabled_Lambda([this](){return !bRunning && !bPreparing && !bDatasetRendering;}).Text_Lambda([this](){return FText::FromString(bDatasetMode?TEXT("Record dataset"):TEXT("Start demo simulation on this scene (vehicles / people)"));}).OnClicked_Lambda([this](){StartRun(bDatasetMode);return FReply::Handled();})];
    Column->AddSlot().AutoHeight()[RunControls];
    Footer->AddSlot().AutoHeight()[SNew(SButton).IsEnabled_Lambda([this](){return bRunning||bDatasetRendering;}).Text_Lambda([this](){return FText::FromString(bDatasetRendering?TEXT("Cancel image render"):bDatasetMode?TEXT("Stop and save"):TEXT("Stop demo simulation"));}).OnClicked_Lambda([this](){if(bDatasetRendering)CancelDatasetRender();else FinishRun();return FReply::Handled();})];
    Footer->AddSlot().AutoHeight().Padding(0,10)[SAssignNew(StatusLabel,STextBlock).AutoWrapText(true).Text(FText::FromString(TEXT("Ready. Select a location or explore this scene.")))];
    Footer->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){
        const TSharedPtr<FJsonObject>* Profile=nullptr;
        const bool Swiss=LoadedScene && LoadedScene->TryGetObjectField(TEXT("raster_profile"),Profile) && (*Profile)->GetStringField(TEXT("id"))==TEXT("swiss_open");
        FString Credits=Swiss?TEXT("OpenStreetMap contributors / ODbL. Terrain and imagery ©swisstopo, modified."):TEXT("OpenStreetMap contributors / ODbL.");
        const TSharedPtr<FJsonObject>* Terrain=nullptr;const TSharedPtr<FJsonObject>* Source=nullptr;FString Attribution,License;
        if(!Swiss && LoadedScene && LoadedScene->TryGetObjectField(TEXT("terrain"),Terrain) &&
           (*Terrain)->TryGetObjectField(TEXT("imagery_source"),Source) &&
           (*Source)->TryGetStringField(TEXT("attribution"),Attribution) && !Attribution.IsEmpty() && Attribution.Len()<=240) {
            Credits+=TEXT(" Display imagery: ")+Attribution+TEXT(", modified");
            if((*Source)->TryGetStringField(TEXT("license"),License) && !License.IsEmpty() && License.Len()<=80)Credits+=TEXT(" / ")+License;
            Credits+=TEXT(".");
        }
        return FText::FromString(Credits+TEXT(" Prototype visuals; see run provenance for limitations."));
    })];
    Footer->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this]{return FText::FromString(bNativeWindActive?TEXT("Assets: Poly Haven (CC0); experimental trees: Epic PVE examples (Unreal Engine terms). "):TEXT("Assets: Powered by Poly Haven (CC0)."));})];
    Footer->AddSlot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this]{return FText::FromString(FleetTargets.ContainsByPredicate([](const FTruthFleetTarget& Target){return Target.ModelId==TEXT("NASA_GlobalHawk");})?TEXT("UAV geometry: NASA 3D Resources, modified and unbranded. No NASA endorsement; flight dynamics are uncalibrated."):TEXT(""));})];
    Panel=SNew(SBox).HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(20)[SNew(SBox).WidthOverride(380).MaxDesiredHeight(950)[SNew(SBorder).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).Padding(20).BorderBackgroundColor(FLinearColor(.018,.023,.034,1))[SNew(SVerticalBox)+SVerticalBox::Slot().AutoHeight()[Header]+SVerticalBox::Slot().FillHeight(1)[SNew(SScrollBox)+SScrollBox::Slot()[Column]]+SVerticalBox::Slot().AutoHeight()[Footer]]]];
    GEngine->GameViewport->AddViewportWidgetContent(Panel.ToSharedRef(),10);
    CreateExploreOverlay();
    CreateBuildOverlay();
    ApplyPreviewExposure();
    if(auto* PC=GetWorld()->GetFirstPlayerController()) {PC->bShowMouseCursor=true;PC->SetInputMode(FInputModeGameAndUI());}
}
