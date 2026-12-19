// Original TruthTracks implementation, MIT.
#include "TruthSimulation.h"
#include "Dom/JsonObject.h"
#include "CloudAppearancePresets.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "Camera/PlayerCameraManager.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Layout/SExpandableArea.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Text/STextBlock.h"

namespace {
void Put(const TSharedPtr<SEditableTextBox>& Input,double Value){if(Input)Input->SetText(FText::FromString(FString::SanitizeFloat(Value)));}
bool Read(const TSharedPtr<SEditableTextBox>& Input,double& Value,double Minimum,double Maximum){return Input&&LexTryParseString(Value,*Input->GetText().ToString())&&FMath::IsFinite(Value)&&Value>=Minimum&&Value<=Maximum;}
}

void ATruthSimulation::ResetAtmospherePreviewHistory() {
    if(auto* PC=GetWorld()->GetFirstPlayerController())if(PC->PlayerCameraManager)PC->PlayerCameraManager->SetGameCameraCutThisFrame();
}

void ATruthSimulation::SyncAtmosphereFields() {
    SyncCloudFields();SyncFogFields();SyncStormFields();
}

void ATruthSimulation::SyncCloudFields() {
    CloudPendingPreset=CloudPreset;CloudPendingQuality=CloudQuality;
    Put(CloudCoverageInput,CloudCoverage);Put(CloudBaseInput,CloudBaseM);Put(CloudThicknessInput,CloudThicknessM);Put(CloudExtinctionInput,CloudExtinctionPerM);
    Put(CloudWindInput,CloudWindMps);Put(CloudDirectionInput,CloudWindFromDeg);
    if(CloudSeedInput)CloudSeedInput->SetText(FText::FromString(FString::FromInt(CloudSeed)));
    Put(CirrusCoverageInput,CloudCirrusCoverage);Put(CirrusBaseInput,CloudCirrusBaseM);Put(CirrusThicknessInput,CloudCirrusThicknessM);
}

void ATruthSimulation::SyncFogFields() {
    bFogPendingEnabled=bFogEnabled;
    Put(FogRangeInput,FogOpticalRangeM);Put(FogReferenceInput,FogReferenceAltitudeASLM);Put(FogHeightInput,FogScaleHeightM);
    Put(FogAlbedoInput,FogAlbedo);Put(FogPhaseInput,FogPhaseG);Put(FogDistanceInput,FogViewDistanceM);
}

void ATruthSimulation::SyncStormFields() {
    bStormPendingEnabled=bStormEnabled;bStormPendingLightning=bStormLightning;
    Put(StormRainInput,StormRainAmount);Put(StormWindInput,StormWindMps);Put(StormDirectionInput,StormWindFromDeg);Put(StormRateInput,StormLightningRateHz);
    if(StormSeedInput)StormSeedInput->SetText(FText::FromString(FString::FromInt(StormSeed)));
}

bool ATruthSimulation::ApplyStormControls() {
    if((bRunning&&bRecording)||bPreparing||bDatasetRendering){SetStatus(TEXT("Stop recording before changing rain or lightning."));return false;}
    double Rain,Wind,Direction,Rate;int64 NewSeed=0;
    if(!Read(StormRainInput,Rain,0,1)||!Read(StormWindInput,Wind,0,60)||!Read(StormDirectionInput,Direction,0,360)||!Read(StormRateInput,Rate,0,1)||!StormSeedInput||!LexTryParseString(NewSeed,*StormSeedInput->GetText().ToString())||NewSeed<MIN_int32||NewSeed>MAX_int32){SetStatus(TEXT("Storm controls: rain intensity 0–1, wind 0–60 m/s, bearing 0–360 degrees, lightning rate 0–1/s and a 32-bit seed."));return false;}
    bStormEnabled=bStormPendingEnabled;bStormLightning=bStormPendingLightning;StormRainAmount=Rain;StormWindMps=Wind;StormWindFromDeg=Direction==360?0:Direction;StormLightningRateHz=Rate;StormSeed=int32(NewSeed);bStormDirty=true;
    UpdateStormEffects(WaterTimeS);if(bStormInvalid){SetStatus(TEXT("Rain/lightning configuration failed. Check the original weather materials and run diagnostics."));return false;}
    SyncStormFields();ResetAtmospherePreviewHistory();SetStatus(TEXT("Rain and lightning applied. Rain intensity and flashes are appearance scenarios."));return true;
}

void ATruthSimulation::SelectCloudPresetUI(int32 Preset) {
    if((bRunning&&bRecording)||bPreparing||bDatasetRendering||Preset<0||Preset>7)return;
    CloudPendingPreset=Preset;
    if(Preset==0)return;
    const auto* Value=truthcloudpreset::get(Preset,truthcloudpreset::default_model(Preset));
    Put(CloudCoverageInput,Value->coverage);Put(CloudBaseInput,Value->base_m);Put(CloudThicknessInput,Value->thickness_m);
    Put(CloudExtinctionInput,Value->extinction_per_m);Put(CirrusCoverageInput,Value->cirrus_coverage);
    SetStatus(TEXT("Cloud preset selected. Apply clouds to use these settings."));
}

bool ATruthSimulation::ApplyCloudControls() {
    if((bRunning&&bRecording)||bPreparing||bDatasetRendering){SetStatus(TEXT("Stop recording before changing clouds."));return false;}
    double Coverage,Base,Thickness,Extinction,Wind,Direction,Upper,UpperBase,UpperThickness;int64 NewSeed=0;
    if(!Read(CloudCoverageInput,Coverage,0,1)||!Read(CloudBaseInput,Base,0,20000)||!Read(CloudThicknessInput,Thickness,100,20000)||
       !Read(CloudExtinctionInput,Extinction,0,.15)||!Read(CloudWindInput,Wind,0,100)||!Read(CloudDirectionInput,Direction,0,360)||
       !Read(CirrusCoverageInput,Upper,0,1)||!Read(CirrusBaseInput,UpperBase,1000,24000)||!Read(CirrusThicknessInput,UpperThickness,100,10000)||
       !CloudSeedInput||!LexTryParseString(NewSeed,*CloudSeedInput->GetText().ToString())||NewSeed<MIN_int32||NewSeed>MAX_int32||
       CloudPendingPreset<0||CloudPendingPreset>7||CloudPendingQuality<0||CloudPendingQuality>2) {
        SetStatus(TEXT("Check cloud ranges: cover 0-1, base 0-20000 m, thickness 100-20000 m, extinction 0-0.15 /m, wind 0-100 m/s and bearing 0-360 degrees. Upper cirrus base 1000-24000 m, thickness 100-10000 m; seed is a 32-bit integer."));return false;
    }
    if(CloudPendingPreset!=CloudPreset)CloudModel=truthcloudpreset::default_model(CloudPendingPreset);
    CloudPreset=CloudPendingPreset;CloudQuality=CloudPendingQuality;CloudSeed=int32(NewSeed);CloudCoverage=Coverage;CloudBaseM=Base;CloudThicknessM=Thickness;
    CloudExtinctionPerM=Extinction;CloudWindMps=Wind;CloudWindFromDeg=Direction==360?0:Direction;
    CloudCirrusCoverage=Upper;CloudCirrusBaseM=UpperBase;CloudCirrusThicknessM=UpperThickness;
    ApplyClouds(CloudOriginAltitudeM,CloudPlanetRadiusKm);UpdateClouds(WaterTimeS);
    if(EnvironmentManifest)EnvironmentManifest->SetObjectField(TEXT("cloud_settings"),CloudSettingsManifest());
    if(!bCloudsInvalid)ResetAtmospherePreviewHistory();
    SyncCloudFields();
    if(!bCloudsInvalid)SetStatus(TEXT("Clouds applied. Altitudes are metres above sea level; cloud wind is independent of surface wind."));
    return !bCloudsInvalid;
}

bool ATruthSimulation::ApplyFogControls() {
    if((bRunning&&bRecording)||bPreparing||bDatasetRendering){SetStatus(TEXT("Stop recording before changing fog."));return false;}
    double Range,Reference,Height,Albedo,Phase,Distance;
    if(!Read(FogRangeInput,Range,20,200000)||!Read(FogReferenceInput,Reference,-500,20000)||!Read(FogHeightInput,Height,10,20000)||
       !Read(FogAlbedoInput,Albedo,0,1)||!Read(FogPhaseInput,Phase,-.9,.9)||!Read(FogDistanceInput,Distance,100,50000)) {
        SetStatus(TEXT("Check fog ranges: optical range 20-200000 m, reference altitude -500-20000 m, scale height 10-20000 m, albedo 0-1, phase -0.9-0.9, view distance 100-50000 m."));return false;
    }
    if(!ApplyFogSettings(bFogPendingEnabled,Range,Reference,Height,Albedo,Phase,Distance))return false;
    SyncFogFields();return true;
}

void ATruthSimulation::AddAtmosphereControls(TSharedRef<SVerticalBox> Parent) {
    auto Text=[](const TCHAR* Value){return SNew(STextBlock).Text(FText::FromString(Value)).AutoWrapText(true);};
    auto Field=[](TSharedRef<SVerticalBox> Box,const TCHAR* Label,double Value,TSharedPtr<SEditableTextBox>& Input){
        Box->AddSlot().AutoHeight().Padding(0,3)[SNew(STextBlock).Text(FText::FromString(Label))];
        Box->AddSlot().AutoHeight()[SAssignNew(Input,SEditableTextBox).Text(FText::FromString(FString::SanitizeFloat(Value)))];
    };
    auto Box=SNew(SVerticalBox).IsEnabled_Lambda([this](){return LoadedScene&&!(bRunning&&bRecording)&&!bPreparing&&!bDatasetRendering;});
    Box->AddSlot().AutoHeight().Padding(0,8,0,3)[Text(TEXT("Clouds"))];
    auto Presets=SNew(SHorizontalBox);const TCHAR* Names[]={TEXT("Clear"),TEXT("Cumulus"),TEXT("Strato"),TEXT("Storm"),TEXT("Cirrus"),TEXT("Fair"),TEXT("Broken"),TEXT("Overcast")};
    for(int32 I=0;I<8;++I)Presets->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(Names[I])).OnClicked_Lambda([this,I](){SelectCloudPresetUI(I);return FReply::Handled();})];
    Box->AddSlot().AutoHeight()[Presets];
    Box->AddSlot().AutoHeight()[SNew(STextBlock).Text_Lambda([this](){const TCHAR* Labels[]={TEXT("Clear"),TEXT("Cumulus"),TEXT("Stratocumulus"),TEXT("Storm"),TEXT("Cirrus"),TEXT("Fair-weather cumulus"),TEXT("Broken cumulus"),TEXT("Overcast stratus")};return FText::FromString(FString::Printf(TEXT("Selected cloud type: %s"),Labels[FMath::Clamp(CloudPendingPreset,0,7)]));})];
    Field(Box,TEXT("Cloud cover (0-1)"),CloudCoverage,CloudCoverageInput);
    auto CloudAdvanced=SNew(SVerticalBox);
    Field(CloudAdvanced,TEXT("Cloud base above sea level (m)"),CloudBaseM,CloudBaseInput);
    Field(CloudAdvanced,TEXT("Cloud thickness (m)"),CloudThicknessM,CloudThicknessInput);
    Field(CloudAdvanced,TEXT("Cloud extinction (0-0.15 /m)"),CloudExtinctionPerM,CloudExtinctionInput);
    Field(CloudAdvanced,TEXT("Cloud wind speed (0-100 m/s)"),CloudWindMps,CloudWindInput);
    Field(CloudAdvanced,TEXT("Cloud wind from bearing (degrees true)"),CloudWindFromDeg,CloudDirectionInput);
    CloudAdvanced->AddSlot().AutoHeight().Padding(0,3)[Text(TEXT("Cloud seed"))];
    CloudAdvanced->AddSlot().AutoHeight()[SAssignNew(CloudSeedInput,SEditableTextBox).Text(FText::FromString(FString::FromInt(CloudSeed)))];
    Field(CloudAdvanced,TEXT("Upper cirrus cover (0-1; 0 disables)"),CloudCirrusCoverage,CirrusCoverageInput);
    Field(CloudAdvanced,TEXT("Upper cirrus base above sea level (m)"),CloudCirrusBaseM,CirrusBaseInput);
    Field(CloudAdvanced,TEXT("Upper cirrus thickness (m)"),CloudCirrusThicknessM,CirrusThicknessInput);
    Box->AddSlot().AutoHeight()[SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[Text(TEXT("Cloud altitude, wind and upper layer"))].BodyContent()[CloudAdvanced]];
    auto Quality=SNew(SHorizontalBox);const TCHAR* QualityNames[]={TEXT("Fast"),TEXT("Balanced"),TEXT("High")};
    for(int32 I=0;I<3;++I)Quality->AddSlot().FillWidth(1)[SNew(SButton).Text(FText::FromString(QualityNames[I])).OnClicked_Lambda([this,I](){CloudPendingQuality=I;return FReply::Handled();})];
    Box->AddSlot().AutoHeight()[Quality];
    Box->AddSlot().AutoHeight()[SNew(STextBlock).Text_Lambda([this](){const TCHAR* Labels[]={TEXT("Fast"),TEXT("Balanced"),TEXT("High")};return FText::FromString(FString::Printf(TEXT("Selected preview quality: %s"),Labels[FMath::Clamp(CloudPendingQuality,0,2)]));})];
    Box->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Apply clouds"))).OnClicked_Lambda([this](){ApplyCloudControls();return FReply::Handled();})];
    Box->AddSlot().AutoHeight()[Text(TEXT("Cloud presets are weather scenarios. Cloud wind can differ from lake, ocean and ground wind. RGB export uses explicit cloud time and its own rendering quality."))];
    Box->AddSlot().AutoHeight().Padding(0,8,0,3)[Text(TEXT("Fog layer"))];
    Box->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bFogPendingEnabled?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bFogPendingEnabled=State==ECheckBoxState::Checked;})[Text(TEXT("Enable fog layer"))]];
    Field(Box,TEXT("Fog optical range at reference height (m)"),FogOpticalRangeM,FogRangeInput);
    auto FogAdvanced=SNew(SVerticalBox);
    Field(FogAdvanced,TEXT("Fog reference altitude above sea level (m)"),FogReferenceAltitudeASLM,FogReferenceInput);
    Field(FogAdvanced,TEXT("Fog density e-folding height (m)"),FogScaleHeightM,FogHeightInput);
    Field(FogAdvanced,TEXT("Fog scattering albedo (0-1)"),FogAlbedo,FogAlbedoInput);
    Field(FogAdvanced,TEXT("Fog scattering direction (-0.9 to 0.9)"),FogPhaseG,FogPhaseInput);
    Field(FogAdvanced,TEXT("Volumetric fog drawing distance (m)"),FogViewDistanceM,FogDistanceInput);
    FogAdvanced->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Use location elevation as fog reference"))).OnClicked_Lambda([this](){if(LoadedScene)Put(FogReferenceInput,LoadedScene->GetObjectField(TEXT("origin"))->GetNumberField(TEXT("altitude_m")));return FReply::Handled();})];
    Box->AddSlot().AutoHeight()[SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[Text(TEXT("Fog height, scattering and drawing distance"))].BodyContent()[FogAdvanced]];
    Box->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Apply fog"))).OnClicked_Lambda([this](){ApplyFogControls();return FReply::Handled();})];
    Box->AddSlot().AutoHeight()[Text(TEXT("Optical range describes 5% transmission through the fog layer at its reference height. Clear-air atmospheric scattering remains additional."))];
    auto Storm=SNew(SVerticalBox);
    Storm->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bStormPendingEnabled?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bStormPendingEnabled=State==ECheckBoxState::Checked;})[Text(TEXT("Enable rain / storm effects"))]];
    Storm->AddSlot().AutoHeight()[SNew(SCheckBox).IsChecked_Lambda([this](){return bStormPendingLightning?ECheckBoxState::Checked:ECheckBoxState::Unchecked;}).OnCheckStateChanged_Lambda([this](ECheckBoxState State){bStormPendingLightning=State==ECheckBoxState::Checked;})[Text(TEXT("Lightning flashes and scene lighting"))]];
    Field(Storm,TEXT("Rain intensity (0–1)"),StormRainAmount,StormRainInput);
    Field(Storm,TEXT("Rain wind (m/s)"),StormWindMps,StormWindInput);Field(Storm,TEXT("Rain wind from (degrees true)"),StormWindFromDeg,StormDirectionInput);
    Field(Storm,TEXT("Lightning events per second (0–1)"),StormLightningRateHz,StormRateInput);
    Storm->AddSlot().AutoHeight()[Text(TEXT("Storm seed"))];Storm->AddSlot().AutoHeight()[SAssignNew(StormSeedInput,SEditableTextBox).Text(FText::FromString(FString::FromInt(StormSeed)))];
    Storm->AddSlot().AutoHeight()[SNew(SButton).Text(FText::FromString(TEXT("Apply rain and lightning"))).OnClicked_Lambda([this](){ApplyStormControls();return FReply::Handled();})];
    Storm->AddSlot().AutoHeight()[Text(TEXT("Use Storm clouds and a shorter fog range for a thunderstorm. Rain is an optical approximation; roof/ship shelter, splashes and discharge physics are not simulated."))];
    Box->AddSlot().AutoHeight()[SNew(SExpandableArea).InitiallyCollapsed(true).HeaderContent()[Text(TEXT("Rain and lightning"))].BodyContent()[Storm]];
    Parent->AddSlot().AutoHeight()[Box];SyncAtmosphereFields();
}
