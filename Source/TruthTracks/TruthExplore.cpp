// Demo exploration: free-fly camera (creative-mode style), fly HUD, "Random location" and "Update scene here".
// Both scene buttons run the generic location chain (tools/demo_location_v1.py); nothing here names a place.
#include "TruthSimulation.h"
#include "TruthRadarPoints.h"
#include "Engine/World.h"
#include "Engine/GameViewportClient.h"
#include "GameFramework/PlayerController.h"
#include "Camera/CameraActor.h"
#include "Camera/PlayerCameraManager.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Notifications/SProgressBar.h"
#include "Widgets/Input/SCheckBox.h"
#include "Misc/ConfigCacheIni.h"
#include "UObject/UObjectGlobals.h"
#include "Widgets/Input/SSlider.h"
#include "Widgets/Text/STextBlock.h"
#include "Styling/CoreStyle.h"
#include "Misc/Parse.h"
#include "UnrealClient.h"
#include "GameFramework/PlayerInput.h"
#if PLATFORM_WINDOWS
#include "Windows/AllowWindowsPlatformTypes.h"
#include <Windows.h>
#include "Windows/HideWindowsPlatformTypes.h"
#endif

namespace {
constexpr double FlySpeedMinMps=1,FlySpeedMaxMps=1000,FlySprint=4;
double SliderToSpeed(float V){return FlySpeedMinMps*FMath::Pow(FlySpeedMaxMps/FlySpeedMinMps,double(FMath::Clamp(V,0.f,1.f)));}
float SpeedToSlider(double S){return float(FMath::Loge(FMath::Clamp(S,FlySpeedMinMps,FlySpeedMaxMps)/FlySpeedMinMps)/FMath::Loge(FlySpeedMaxMps/FlySpeedMinMps));}
FString SpeedText(double Mps){return Mps<10?FString::Printf(TEXT("%.1f m/s"),Mps):FString::Printf(TEXT("%.0f m/s"),Mps);}
}

void ATruthSimulation::SetFlySpeed(double Mps){FlySpeedMps=FMath::Clamp(Mps,FlySpeedMinMps,FlySpeedMaxMps);}

void ATruthSimulation::TickFlyCamera(float DeltaSeconds) {
    auto* PC=GetWorld()->GetFirstPlayerController();if(!PC||!OverviewCamera) return;
    if(!bFlyTickOrdered) {
        // Read this frame's mouse/keys after the controller has processed them: a varying tick order
        // alternates zero and doubled mouse deltas, which reads as look jitter.
        AddTickPrerequisiteActor(PC);bFlyTickOrdered=true;
    }
    if(!bFlyCamera) {
        if(!bDatasetMode&&!bAutoTest&&!bVisualTest&&PC->WasInputKeyJustPressed(EKeys::F))SetFlyCamera(true);
        return;
    }
    if(PC->WasInputKeyJustPressed(EKeys::Escape)) {SetFlyCamera(false);return;}
    // Only a real stall (> 0.25 s, e.g. a scene rebuild) is shortened; ordinary slow frames keep the full distance.
    const double Dt=FMath::Clamp(double(DeltaSeconds),0.,.25);
    // Mouse look: raw per-frame deltas (no smoothing, so the view never lags the hand); pitch stops short of the pole.
    float X=0,Y=0;PC->GetInputMouseDelta(X,Y);
    FRotator Rotation=OverviewCamera->GetActorRotation();
    Rotation.Yaw=FRotator::NormalizeAxis(Rotation.Yaw+X*FlyLookDegPerCount);
    Rotation.Pitch=FMath::Clamp(Rotation.Pitch+Y*FlyLookDegPerCount,-89.5f,89.5f);Rotation.Roll=0;
    OverviewCamera->SetActorRotation(Rotation);
    if(PC->WasInputKeyJustPressed(EKeys::MouseScrollUp))SetFlySpeed(FlySpeedMps*1.25);
    if(PC->WasInputKeyJustPressed(EKeys::MouseScrollDown))SetFlySpeed(FlySpeedMps/1.25);
    auto Down=[PC](std::initializer_list<FKey> Keys){for(const FKey& K:Keys)if(PC->IsInputKeyDown(K))return 1.;return 0.;};
    // Creative-mode flight: WASD in the horizontal plane relative to yaw, Space / Ctrl (or C) straight up / down.
    const FRotationMatrix Yaw(FRotator(0,Rotation.Yaw,0));
    const FVector Horizontal=(Yaw.GetUnitAxis(EAxis::X)*(Down({EKeys::W,EKeys::Up})-Down({EKeys::S,EKeys::Down}))
        +Yaw.GetUnitAxis(EAxis::Y)*(Down({EKeys::D,EKeys::Right})-Down({EKeys::A,EKeys::Left}))).GetSafeNormal2D();
    const double Vertical=Down({EKeys::SpaceBar,EKeys::E})-Down({EKeys::LeftControl,EKeys::RightControl,EKeys::C,EKeys::Q});
    const double Speed=FlySpeedMps*100*(Down({EKeys::LeftShift,EKeys::RightShift})>0?FlySprint:1);
    const FVector Target=FVector(Horizontal.X,Horizontal.Y,Vertical)*Speed;
    // Frame-rate independent exponential approach: ~95 % of the target in 0.3 s, stops in ~0.25 s.
    const double Tau=Target.IsNearlyZero()?.08:.10;
    FlyVelocity+=(Target-FlyVelocity)*(1-FMath::Exp(-Dt/Tau));
    if(Target.IsNearlyZero()&&FlyVelocity.SizeSquared()<1)FlyVelocity=FVector::ZeroVector;
    OverviewCamera->AddActorWorldOffset(FlyVelocity*Dt);
}

bool ATruthSimulation::CameraGeodetic(double& Lat,double& Lon,double& AglM) const {
    if(!OverviewCamera||!LoadedScene)return false;
    // Inverse of tools/prepare_scene.py local_point (WGS84 curvature at the scene origin); UE axes are east / south / up.
    const FVector P=OverviewCamera->GetActorLocation();
    const double E=P.X/100,N=-P.Y/100,Phi=FMath::DegreesToRadians(Latitude),E2=6.69437999014e-3,S2=FMath::Square(FMath::Sin(Phi));
    const double Nr=6378137./FMath::Sqrt(1-E2*S2),Mr=6378137.*(1-E2)/FMath::Pow(1-E2*S2,1.5);
    Lat=Latitude+FMath::RadiansToDegrees(N/Mr);Lon=Longitude+FMath::RadiansToDegrees(E/(Nr*FMath::Cos(Phi)));
    if(Lon>180)Lon-=360;if(Lon<-180)Lon+=360;
    AglM=(P.Z-TerrainHeight(P.X,P.Y))/100;
    return FMath::IsFinite(Lat)&&FMath::IsFinite(Lon)&&FMath::Abs(Lat)<=85;
}

TSharedRef<SWidget> ATruthSimulation::BuildExploreControls() {
    auto Box=SNew(SVerticalBox).Visibility_Lambda([this](){return bDatasetMode?EVisibility::Collapsed:EVisibility::Visible;});
    auto Row=SNew(SHorizontalBox).IsEnabled_Lambda([this](){return !bRunning&&!bPreparing&&!bDatasetRendering;});
    Row->AddSlot().FillWidth(1).Padding(0,0,3,0)[SNew(SButton).HAlign(HAlign_Center).Text(FText::FromString(TEXT("Random location")))
        .ToolTipText(FText::FromString(TEXT("Pick a random populated place on land worldwide and build it with the standard location chain (imagery, OpenStreetMap, de-ghosting, traffic, people).")))
        .OnClicked_Lambda([this](){ExploreLocation(true);return FReply::Handled();})];
    Row->AddSlot().FillWidth(1).Padding(3,0,0,0)[SNew(SButton).HAlign(HAlign_Center).Text(FText::FromString(TEXT("Update scene here")))
        .ToolTipText(FText::FromString(TEXT("Rebuild the scene centred on the point below the camera, keeping the camera where it is.")))
        .OnClicked_Lambda([this](){ExploreLocation(false);return FReply::Handled();})];
    Box->AddSlot().AutoHeight().Padding(0,8,0,2)[Row];
    // Go to typed GPS coordinates: same demo build as "Update scene here" (world-only when -TTWorldOnly), at the Scene tab radius
    Box->AddSlot().AutoHeight().Padding(0,8,0,2)[SNew(STextBlock).Text(FText::FromString(TEXT("Go to GPS coordinates (decimal degrees: lat, lon)")))];
    auto Goto=SNew(SHorizontalBox).IsEnabled_Lambda([this](){return !bRunning&&!bPreparing&&!bDatasetRendering;});
    Goto->AddSlot().FillWidth(1).Padding(0,0,3,0)[SAssignNew(GotoInput,SEditableTextBox).HintText(FText::FromString(TEXT("e.g. 38.86725, -104.68676")))
        .OnTextCommitted_Lambda([this](const FText& T,ETextCommit::Type How){if(How==ETextCommit::OnEnter)ExploreCoordinates(T.ToString());})];
    Goto->AddSlot().AutoWidth()[SNew(SButton).HAlign(HAlign_Center).Text(FText::FromString(TEXT("Go to coordinates")))
        .ToolTipText(FText::FromString(TEXT("Build the scene at the typed coordinates (same chain as Update scene here, Scene tab radius) and move the camera there. Enter in the field does the same.")))
        .OnClicked_Lambda([this](){if(GotoInput)ExploreCoordinates(GotoInput->GetText().ToString());return FReply::Handled();})];
    Box->AddSlot().AutoHeight()[Goto];
    GConfig->GetBool(TEXT("TruthTracks.Demo"),TEXT("RemovePhotographedVehicles"),bDemoDeghost,GGameUserSettingsIni);
    Box->AddSlot().AutoHeight().Padding(0,4,0,0)[SNew(SCheckBox).IsChecked_Lambda([this](){return bDemoDeghost?ECheckBoxState::Checked:ECheckBoxState::Unchecked;})
        .ToolTipText(FText::FromString(TEXT("Remove cars, aircraft and boats photographed in the aerial imagery of the detailed area (and place 3D ones where the demo runs vehicles). Off: the imagery is used as photographed; builds are several minutes faster.")))
        .OnCheckStateChanged_Lambda([this](ECheckBoxState S){bDemoDeghost=S==ECheckBoxState::Checked;
            GConfig->SetBool(TEXT("TruthTracks.Demo"),TEXT("RemovePhotographedVehicles"),bDemoDeghost,GGameUserSettingsIni);GConfig->Flush(false,GGameUserSettingsIni);})
        [SNew(STextBlock).Text(FText::FromString(TEXT("Remove photographed vehicles from imagery (slower)")))]];
    GConfig->GetBool(TEXT("TruthTracks.Demo"),TEXT("SkipCityTraffic"),bDemoSkipCityTraffic,GGameUserSettingsIni);
    Box->AddSlot().AutoHeight().Padding(0,4,0,0)[SNew(SCheckBox).IsChecked_Lambda([this](){return bDemoSkipCityTraffic?ECheckBoxState::Checked:ECheckBoxState::Unchecked;})
        .ToolTipText(FText::FromString(TEXT("The moving road traffic is prepared by a single-threaded simulation that takes 30-40 minutes in a dense downtown. On: scenes with more than 300 mapped roads in the detailed area are built without it (lanes, markings and signals are still built; Start then runs the simple per-road cars, Ground vehicles 0 = none). Off: every build simulates traffic.")))
        .OnCheckStateChanged_Lambda([this](ECheckBoxState S){bDemoSkipCityTraffic=S==ECheckBoxState::Checked;
            GConfig->SetBool(TEXT("TruthTracks.Demo"),TEXT("SkipCityTraffic"),bDemoSkipCityTraffic,GGameUserSettingsIni);GConfig->Flush(false,GGameUserSettingsIni);})
        [SNew(STextBlock).Text(FText::FromString(TEXT("Skip traffic simulation in large cities (faster builds)")))]];
    Box->AddSlot().AutoHeight()[SNew(STextBlock).Text_Lambda([this](){return FText::FromString(FString::Printf(TEXT("Builds use a %.0f m scene radius (Scene tab)%s."),ExploreRadiusM(),FParse::Param(FCommandLine::Get(),TEXT("TTWorldOnly"))?TEXT(", world only: no vehicles, people or animals"):TEXT("")));})];
    Box->AddSlot().AutoHeight()[SNew(SButton).Visibility_Lambda([this](){return bPreparingExplore?EVisibility::Visible:EVisibility::Collapsed;})
        .Text(FText::FromString(TEXT("Cancel scene build"))).OnClicked_Lambda([this](){CancelExplore();return FReply::Handled();})];
    Box->AddSlot().AutoHeight().Padding(0,6,0,0)[SNew(SButton).Text(FText::FromString(TEXT("Fly camera (F) · Esc to return"))).OnClicked_Lambda([this](){SetFlyCamera(true);return FReply::Handled();})];
    Box->AddSlot().AutoHeight().Padding(0,4,0,0)[BuildGoogleTilesControls()];   // demo-only comparison view (TruthGoogleTiles.cpp)
    Box->AddSlot().AutoHeight().Padding(0,4,0,0)[UTruthRadarPointsSubsystem::BuildPanelControls(GetWorld(),[this](){return LoadedScenePath;})];   // radar scatterer heat map (TruthRadarPoints.cpp)
    Box->AddSlot().AutoHeight().Padding(0,4,0,0)[SNew(STextBlock).Text_Lambda([this](){return FText::FromString(TEXT("Fly speed: ")+SpeedText(FlySpeedMps)+TEXT(" (Shift ×4, mouse wheel adjusts)"));})];
    Box->AddSlot().AutoHeight().Padding(0,2,0,0)[SNew(SBox).HeightOverride(22)[SNew(SSlider).SliderBarColor(FLinearColor(.35f,.45f,.6f)).SliderHandleColor(FLinearColor(.85f,.9f,1.f)).Value_Lambda([this](){return SpeedToSlider(FlySpeedMps);}).OnValueChanged_Lambda([this](float V){SetFlySpeed(SliderToSpeed(V));})]];
    Box->AddSlot().AutoHeight()[SNew(STextBlock).Text(FText::FromString(TEXT("1 m/s                                                       1000 m/s"))).Font(FCoreStyle::GetDefaultFontStyle("Regular",8))];
    return Box;
}

void ATruthSimulation::CreateExploreOverlay() {
    if(!GEngine||!GEngine->GameViewport||ExploreOverlay)return;
    auto Line=[](TFunction<FString()> Get,int32 Size,const ANSICHAR* Weight="Regular"){
        return SNew(STextBlock).Font(FCoreStyle::GetDefaultFontStyle(Weight,Size)).ColorAndOpacity(FLinearColor(.92f,.95f,1.f)).Text_Lambda([Get](){return FText::FromString(Get());});};
    ExploreOverlay=SNew(SBox).HAlign(HAlign_Right).VAlign(VAlign_Bottom).Padding(20).Visibility(EVisibility::HitTestInvisible)
        [SNew(SBorder).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(0,0,0,.55f)).Padding(FMargin(14,10))
            .Visibility_Lambda([this](){return bDatasetMode||bDatasetRendering?EVisibility::Collapsed:EVisibility::HitTestInvisible;})
            [SNew(SVerticalBox)
                +SVerticalBox::Slot().AutoHeight()[Line([this](){
                    auto* PC=GetWorld()?GetWorld()->GetFirstPlayerController():nullptr;
                    const bool Sprint=bFlyCamera&&PC&&(PC->IsInputKeyDown(EKeys::LeftShift)||PC->IsInputKeyDown(EKeys::RightShift));
                    return FString::Printf(TEXT("%s  %s%s  ·  moving %s"),bFlyCamera?TEXT("FLYING"):TEXT("CAMERA"),*SpeedText(FlySpeedMps),Sprint?TEXT(" ×4 SPRINT"):TEXT(""),*SpeedText(FlyVelocity.Size()/100));},15,"Bold")]
                +SVerticalBox::Slot().AutoHeight().Padding(0,3,0,0)[Line([this](){
                    double Lat,Lon,Agl;if(!CameraGeodetic(Lat,Lon,Agl))return FString();
                    const FVector P=OverviewCamera->GetActorLocation();
                    return FString::Printf(TEXT("%.5f, %.5f  ·  %.0f m above ground  ·  %.2f km from scene centre"),Lat,Lon,Agl,FVector2D(P.X,P.Y).Size()/100000);},11)]
                +SVerticalBox::Slot().AutoHeight().Padding(0,6,0,0)[Line([this](){
                    return bFlyCamera?FString(TEXT("WASD move  ·  Space up  ·  Ctrl / C down  ·  Shift sprint\nMouse look  ·  Wheel speed  ·  Esc show controls")):FString(TEXT("F or the Fly camera button: start flying"));},11)]
                +SVerticalBox::Slot().AutoHeight().Padding(0,6,0,0)[Line([this](){return bPreparingExplore?TEXT("Building scene: ")+LastPreparationMessage:FString();},11)]
            ]];
    GEngine->GameViewport->AddViewportWidgetContent(ExploreOverlay.ToSharedRef(),9);
}

double ATruthSimulation::ExploreRadiusM() const {
    double R=0;
    // 795 m = tools/prepare_location.py MAX_RADIUS_M (e.g. a whole container terminal inside the detailed core)
    if(RadiusInput&&LexTryParseString(R,*RadiusInput->GetText().ToString())&&FMath::IsFinite(R)&&R>=50&&R<=795)return R;
    return FMath::Clamp(RadiusM>0?RadiusM:400.,50.,795.);
}

void ATruthSimulation::ExploreCoordinates(const FString& Text) {
    // "38.86724976099407, -104.68676422237513", "38.867 -104.687", "38.867;-104.687": two decimal-degree numbers
    FString S=Text.TrimStartAndEnd();S.ReplaceInline(TEXT(","),TEXT(" "));S.ReplaceInline(TEXT(";"),TEXT(" "));S.ReplaceInline(TEXT("\t"),TEXT(" "));
    TArray<FString> Parts;S.ParseIntoArray(Parts,TEXT(" "),true);
    double Lat=0,Lon=0;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GOTO text=\"%s\" parts=%d"),*Text,Parts.Num());
    if(Parts.Num()!=2||!LexTryParseString(Lat,*Parts[0])||!LexTryParseString(Lon,*Parts[1])||!FMath::IsFinite(Lat)||!FMath::IsFinite(Lon)){
        SetStatus(FString::Printf(TEXT("Go to coordinates: expected exactly two numbers (latitude, longitude in decimal degrees, e.g. 38.86725, -104.68676); read \"%s\". Clear the field and paste just the pair."),*Text.Left(120)));return;}
    if(FMath::Abs(Lat)>85||FMath::Abs(Lon)>180){SetStatus(TEXT("Go to coordinates: latitude must be within ±85° and longitude within ±180°."));return;}
    StartExploreBuild(false,false,Lat,Lon);
}

void ATruthSimulation::ExploreLocation(bool bRandom) {
    double Lat=0,Lon=0,Agl=0;
    if(!bRandom&&!CameraGeodetic(Lat,Lon,Agl)){SetStatus(TEXT("Load a scene first; the camera position has no geographic reference yet."));return;}
    StartExploreBuild(bRandom,!bRandom,Lat,Lon);
}

void ATruthSimulation::StartExploreBuild(bool bRandom,bool bRestoreCamera,double Lat,double Lon) {
    if(bPreparing||bRunning&&bRecording||bDatasetRendering){SetStatus(TEXT("Wait for the current preparation or recording to finish."));return;}
    if(!bSceneUnloaded) {  // a retry from the loading view keeps the camera of the first attempt
        bExploreRestoreCamera=bRestoreCamera&&LoadedScene&&OverviewCamera;
        if(bExploreRestoreCamera) {
            double OriginAltM=0;LoadedScene->GetObjectField(TEXT("origin"))->TryGetNumberField(TEXT("altitude_m"),OriginAltM);
            ExploreCameraAbsZCm=OverviewCamera->GetActorLocation().Z+OriginAltM*100;ExploreCameraRotation=OverviewCamera->GetActorRotation();
        }
    }
    FString Name=bRandom?TEXT("explore_random_")+FDateTime::UtcNow().ToString(TEXT("%Y%m%dT%H%M%S")):FString::Printf(TEXT("explore_%.5f_%.5f_r%d"),Lat,Lon,FMath::RoundToInt(ExploreRadiusM()));
    Name.ReplaceInline(TEXT("."),TEXT("_"));Name.ReplaceInline(TEXT("-"),TEXT("m"));
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    FString Args=bRandom?FString::Printf(TEXT("\"%s\" --random --name %s --utc %s"),*(Root/TEXT("tools/demo_location_v1.py")),*Name,*EnvironmentUtc.ToIso8601())
        :FString::Printf(TEXT("\"%s\" --name %s --latitude %.8f --longitude %.8f --utc %s"),*(Root/TEXT("tools/demo_location_v1.py")),*Name,Lat,Lon,*EnvironmentUtc.ToIso8601());
    Args+=FString::Printf(TEXT(" --radius %.1f"),ExploreRadiusM());
    Args+=bDemoDeghost?TEXT(" --deghost core"):TEXT(" --deghost off");
    Args+=bDemoSkipCityTraffic?TEXT(" --traffic auto"):TEXT(" --traffic on");
    if(FParse::Param(FCommandLine::Get(),TEXT("TTWorldOnly")))Args+=TEXT(" --world-only");
    FString Python=FPlatformMisc::GetEnvironmentVariable(TEXT("TRUTHTRACKS_PYTHON"));if(Python.IsEmpty())Python=Root/TEXT(".venv/Scripts/python.exe");
    // the scene is unloaded and the world not rendered while it builds: de-ghosting may use the GPU (>= 4 GB VRAM free)
    FPlatformMisc::SetEnvironmentVar(TEXT("TT_DEGHOST_DEVICE"),TEXT("shared"));
    PreparationProcess=FPlatformProcess::CreateProc(*Python,*Args,false,true,true,nullptr,0,*Root,nullptr);
    FPlatformMisc::SetEnvironmentVar(TEXT("TT_DEGHOST_DEVICE"),TEXT(""));
    if(!PreparationProcess.IsValid()){SetStatus(TEXT("Python could not start. Set TRUTHTRACKS_PYTHON to your Python executable."));return;}
    PreparationStatusPath=Root/TEXT("data/preparation")/(Name+TEXT(".status.json"));LastPreparationMessage.Empty();PreparationPollElapsed=0;
    bPreparing=bPreparingExplore=true;ExploreStartedS=FPlatformTime::Seconds();
    bExploreFailed=false;ExploreFailMessage.Empty();ExploreProgress=0;ExploreRemainingS=-1;ExploreStep=0;ExploreSteps=0;ExploreStage=TEXT("Starting");
    bExploreLastRandom=bRandom;bExploreLastRestore=bRestoreCamera;ExploreTargetLat=Lat;ExploreTargetLon=Lon;ExploreTargetRadiusM=ExploreRadiusM();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_START random=%d name=%s lat=%.6f lon=%.6f radius=%.0f"),bRandom,*Name,Lat,Lon,ExploreTargetRadiusM);
    UnloadSceneForBuild();
    SetStatus(bRandom?TEXT("Random location: choosing a place and building it."):FString::Printf(TEXT("Building the scene at %.5f, %.5f (%.0f m radius)."),Lat,Lon,ExploreTargetRadiusM));
}

void ATruthSimulation::UnloadSceneForBuild() {
    if(bSceneUnloaded)return;
    ExplorePreviousScene=SceneInput?SceneInput->GetText().ToString():FString();
    if(OverviewCamera)ExplorePreviousCamera=OverviewCamera->GetActorTransform();
    if(bRunning)FinishRun();
    if(bFlyCamera)SetFlyCamera(false);
    ClearSceneContent();
    bSceneUnloaded=true;
    if(GEngine&&GEngine->GameViewport)GEngine->GameViewport->bDisableWorldRendering=true;
    CollectGarbage(GARBAGE_COLLECTION_KEEPFLAGS);
}

bool ATruthSimulation::RestorePreviousScene() {
    bSceneUnloaded=false;bExploreFailed=false;
    if(GEngine&&GEngine->GameViewport)GEngine->GameViewport->bDisableWorldRendering=false;
    if(ExplorePreviousScene.IsEmpty()||!LoadScene(ExplorePreviousScene)){SetStatus(TEXT("The previous scene could not be reloaded; load a cached scene from the Scene tab."));return false;}
    BuildScene();if(SceneInput)SceneInput->SetText(FText::FromString(ExplorePreviousScene));SyncLocationFields();
    if(OverviewCamera)OverviewCamera->SetActorTransform(ExplorePreviousCamera);
    if(auto* PC=GetWorld()->GetFirstPlayerController())if(PC->PlayerCameraManager)PC->PlayerCameraManager->SetGameCameraCutThisFrame();
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTWorldOnly")))StartRun(false);
    return true;
}

void ATruthSimulation::PollExploreStatus() {
    FString Text;TSharedPtr<FJsonObject> Status;
    if(!FFileHelper::LoadFileToString(Text,*PreparationStatusPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Status)||!Status)return;
    FString Message;double V=0;
    if(Status->TryGetStringField(TEXT("message"),Message))LastPreparationMessage=Message;
    Status->TryGetStringField(TEXT("stage"),ExploreStage);
    if(Status->TryGetNumberField(TEXT("progress"),V))ExploreProgress=FMath::Max(ExploreProgress,FMath::Clamp(V,0.,1.));
    ExploreRemainingS=Status->TryGetNumberField(TEXT("remaining_s"),V)?V:-1;
    if(Status->TryGetNumberField(TEXT("step"),V))ExploreStep=static_cast<int32>(V);
    if(Status->TryGetNumberField(TEXT("steps"),V))ExploreSteps=static_cast<int32>(V);
    if(Status->TryGetNumberField(TEXT("latitude"),V))ExploreTargetLat=V;
    if(Status->TryGetNumberField(TEXT("longitude"),V))ExploreTargetLon=V;
}

void ATruthSimulation::TickExploreBuild(float DeltaSeconds) {
    if(!bPreparingExplore)return;
    if((ExplorePollElapsed+=DeltaSeconds)>=.5){ExplorePollElapsed=0;PollExploreStatus();}
    if(bPreparing&&!FPlatformProcess::IsProcRunning(PreparationProcess)) {
        int32 ExitCode=-1;FPlatformProcess::GetProcReturnCode(PreparationProcess,&ExitCode);FPlatformProcess::CloseProc(PreparationProcess);bPreparing=false;
        PollExploreStatus();CompleteExplorePreparation(ExitCode);
    }
}

void ATruthSimulation::CancelExplore() {
    if(!bPreparingExplore)return;
    if(PreparationProcess.IsValid()&&FPlatformProcess::IsProcRunning(PreparationProcess))FPlatformProcess::TerminateProc(PreparationProcess,true);
    if(PreparationProcess.IsValid())FPlatformProcess::CloseProc(PreparationProcess);
    bPreparing=bPreparingExplore=false;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_CANCELLED seconds=%.0f"),FPlatformTime::Seconds()-ExploreStartedS);
    if(RestorePreviousScene())SetStatus(TEXT("Scene build cancelled; the previous scene is back."));
}

void ATruthSimulation::CompleteExplorePreparation(int32 ExitCode) {
    bPreparingExplore=false;
    FString Text,State,Scene,Message;TSharedPtr<FJsonObject> Status;
    if(FFileHelper::LoadFileToString(Text,*PreparationStatusPath)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Status)&&Status) {
        Status->TryGetStringField(TEXT("state"),State);Status->TryGetStringField(TEXT("scene"),Scene);Status->TryGetStringField(TEXT("message"),Message);
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_DONE exit=%d state=%s scene=%s seconds=%.0f"),ExitCode,*State,*Scene,FPlatformTime::Seconds()-ExploreStartedS);
    const FString Path=Scene.IsEmpty()?FString():FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Scene);
    if(ExitCode!=0||State!=TEXT("complete")||Scene.IsEmpty()||!LoadScene(Path)) {
        // the loading view stays up with the failing step's message: Back to previous scene / Retry
        bExploreFailed=true;ExploreFailMessage=Message.IsEmpty()?FString::Printf(TEXT("The build exited with code %d; see data/preparation."),ExitCode):Message;
        SetStatus(TEXT("Scene build failed: ")+ExploreFailMessage);return;
    }
    if(GEngine&&GEngine->GameViewport)GEngine->GameViewport->bDisableWorldRendering=false;
    BuildScene();bSceneUnloaded=false;bExploreFailed=false;
    if(SceneInput)SceneInput->SetText(FText::FromString(Path));SyncLocationFields();
    if(bExploreRestoreCamera&&OverviewCamera) {
        // "Update scene here": the new origin is the ground point below the camera; keep its absolute height and view.
        double OriginAltM=0;LoadedScene->GetObjectField(TEXT("origin"))->TryGetNumberField(TEXT("altitude_m"),OriginAltM);
        OverviewCamera->SetActorLocationAndRotation(FVector(0,0,FMath::Max(ExploreCameraAbsZCm-OriginAltM*100,TerrainHeight(0,0)+200)),ExploreCameraRotation);
    } else CameraPreset(1);  // a new place: the overview of the scene around the target
    if(auto* PC=GetWorld()->GetFirstPlayerController())if(PC->PlayerCameraManager)PC->PlayerCameraManager->SetGameCameraCutThisFrame();
    // -TTWorldOnly: scenery only, nothing trackable is started.
    const bool WorldOnly=FParse::Param(FCommandLine::Get(),TEXT("TTWorldOnly"));
    if(!WorldOnly)StartRun(false);
    LastPreparationMessage.Empty();
    SetStatus(Message+(WorldOnly?TEXT(" World-only view. Press F to fly."):TEXT(" Demo simulation running.")));
}

void ATruthSimulation::CreateBuildOverlay() {
    if(BuildOverlay||!GEngine||!GEngine->GameViewport)return;
    auto Clock=[](double S){S=FMath::Max(0.,S);return FString::Printf(TEXT("%d:%02d"),static_cast<int32>(S)/60,static_cast<int32>(S)%60);};
    auto Line=[](TFunction<FString()> F,int32 Size,FLinearColor C){
        return SNew(STextBlock).AutoWrapText(true).Font(FCoreStyle::GetDefaultFontStyle("Regular",Size)).ColorAndOpacity(C).Text_Lambda([F](){return FText::FromString(F());});};
    const FLinearColor White=FLinearColor::White,Soft(.75f,.8f,.9f),Dim(.65f,.7f,.8f);
    auto Buttons=SNew(SHorizontalBox);
    Buttons->AddSlot().AutoWidth().Padding(0,0,8,0)[SNew(SButton).Visibility_Lambda([this](){return bExploreFailed?EVisibility::Collapsed:EVisibility::Visible;})
        .Text(FText::FromString(TEXT("Cancel and go back"))).OnClicked_Lambda([this](){CancelExplore();return FReply::Handled();})];
    Buttons->AddSlot().AutoWidth().Padding(0,0,8,0)[SNew(SButton).Visibility_Lambda([this](){return bExploreFailed?EVisibility::Visible:EVisibility::Collapsed;})
        .Text(FText::FromString(TEXT("Back to previous scene"))).OnClicked_Lambda([this](){if(RestorePreviousScene())SetStatus(TEXT("Previous scene restored."));return FReply::Handled();})];
    Buttons->AddSlot().AutoWidth()[SNew(SButton).Visibility_Lambda([this](){return bExploreFailed?EVisibility::Visible:EVisibility::Collapsed;})
        .Text(FText::FromString(TEXT("Retry"))).OnClicked_Lambda([this](){StartExploreBuild(bExploreLastRandom,bExploreLastRestore,ExploreTargetLat,ExploreTargetLon);return FReply::Handled();})];
    BuildOverlay=SNew(SBorder).Visibility_Lambda([this](){return bSceneUnloaded?EVisibility::Visible:EVisibility::Collapsed;})
        .BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(.02f,.025f,.035f,1.f)).HAlign(HAlign_Center).VAlign(VAlign_Center)
    [SNew(SBox).WidthOverride(720)[SNew(SVerticalBox)
        +SVerticalBox::Slot().AutoHeight()[Line([this](){return bExploreFailed?FString(TEXT("Scene build failed")):FString(TEXT("Building scene"));},24,White)]
        +SVerticalBox::Slot().AutoHeight().Padding(0,6,0,0)[Line([this](){return FString::Printf(TEXT("%.5f, %.5f  ·  %.0f m radius%s"),ExploreTargetLat,ExploreTargetLon,ExploreTargetRadiusM,
            FParse::Param(FCommandLine::Get(),TEXT("TTWorldOnly"))?TEXT("  ·  world only"):TEXT(""));},14,Soft)]
        +SVerticalBox::Slot().AutoHeight().Padding(0,18,0,4)[Line([this](){return ExploreSteps>0?FString::Printf(TEXT("Step %d of %d  ·  %s"),FMath::Max(1,ExploreStep),ExploreSteps,*ExploreStage):ExploreStage;},14,White)]
        +SVerticalBox::Slot().AutoHeight().Padding(0,4)[SNew(SBox).HeightOverride(18)[SNew(SProgressBar).Percent_Lambda([this](){return TOptional<float>(static_cast<float>(ExploreProgress));})
            .FillColorAndOpacity(FLinearColor(.35f,.6f,1.f))]]
        +SVerticalBox::Slot().AutoHeight().Padding(0,4)[Line([this,Clock](){const double El=FPlatformTime::Seconds()-ExploreStartedS;
            const FString Left=ExploreRemainingS>=0&&!bExploreFailed?TEXT("  ·  about ")+Clock(ExploreRemainingS)+TEXT(" remaining"):FString();
            return FString::Printf(TEXT("%.0f %%  ·  elapsed %s%s"),ExploreProgress*100,*Clock(El),*Left);},12,Soft)]
        +SVerticalBox::Slot().AutoHeight().Padding(0,10,0,0)[Line([this](){return bExploreFailed?ExploreFailMessage:LastPreparationMessage;},11,Dim)]
        +SVerticalBox::Slot().AutoHeight().Padding(0,18,0,0)[Buttons]]];
    GEngine->GameViewport->AddViewportWidgetContent(BuildOverlay.ToSharedRef(),30);
}

// -TTExploreSelfTest[=build]: drives the real controller input path (keys, mouse, wheel) and logs measured flight, then
// with "=build" presses "Update scene here" and waits for the rebuilt scene. Screenshots: Saved/ExploreSelfTest/.
void ATruthSimulation::TickExploreSelfTest(float DeltaSeconds) {
    // TT_GOTO_TEXT="lat, lon" (environment: no command-line quoting of the comma / space): 8 s after start, type the text
    // into the Go to field and run what its button runs (once)
    static double GotoClock=0;static bool GotoDone=false;const FString GotoText=FPlatformMisc::GetEnvironmentVariable(TEXT("TT_GOTO_TEXT"));
    if(!GotoDone&&!GotoText.IsEmpty()&&GotoInput&&LoadedScene&&(GotoClock+=DeltaSeconds)>8) {
        GotoDone=true;GotoInput->SetText(FText::FromString(GotoText));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GOTO_TEST text=\"%s\""),*GotoText);
        ExploreCoordinates(GotoInput->GetText().ToString());
    }
    FString Mode;
    const bool On=FParse::Value(FCommandLine::Get(),TEXT("TTExploreSelfTest="),Mode)||FParse::Param(FCommandLine::Get(),TEXT("TTExploreSelfTest"));
    auto* PC=GetWorld()->GetFirstPlayerController();if(!On||!PC||!OverviewCamera||ExploreTest.Step<0)return;
    auto& T=ExploreTest;T.Time+=DeltaSeconds;
    auto Key=[PC](const FKey& K,bool Pressed){PC->InputKey(FInputKeyParams(K,Pressed?IE_Pressed:IE_Released,1.0));};
    auto Tap=[&](const FKey& K,int32 N){for(int32 I=0;I<N;++I){Key(K,true);Key(K,false);}};
    auto Shot=[](const TCHAR* Name){const FString Path=FPaths::ProjectSavedDir()/TEXT("ExploreSelfTest")/Name;FScreenshotRequest::RequestScreenshot(Path,true,false);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST_SHOT %s"),*Path);};
    const FVector P=OverviewCamera->GetActorLocation();
    // This runs before TickFlyCamera: the step since the last sample belongs to the previous frame's delta time.
    if(T.bSampling&&T.PrevDt>0)T.Speeds.Add((P-T.LastPos).Size()/T.PrevDt/100);
    T.LastPos=P;T.PrevDt=FMath::Min(DeltaSeconds,.25f);
    auto Log=[&](const TCHAR* What){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST %s t=%.2f pos_m=(%.1f,%.1f,%.1f) yaw=%.1f pitch=%.1f speed_setting=%.1f velocity_mps=%.2f flying=%d"),What,T.Time,P.X/100,P.Y/100,P.Z/100,OverviewCamera->GetActorRotation().Yaw,OverviewCamera->GetActorRotation().Pitch,FlySpeedMps,FlyVelocity.Size()/100,bFlyCamera);};
    auto Moved=[&](){return FString::Printf(TEXT("horizontal_m=%.2f up_m=%.2f"),FVector2D(P-T.Start).Size()/100,(P.Z-T.Start.Z)/100);};
    auto At=[&](int32 Step,double Start){if(T.Next!=Step||T.Time<Start)return false;++T.Next;return true;};
    if(At(0,8)){Log(TEXT("start"));Shot(TEXT("00_panel.png"));}
    else if(At(1,10))Tap(EKeys::F,1);
    else if(At(2,11)){Log(TEXT("fly_on"));SetFlySpeed(25);T.Start=P;Key(EKeys::W,true);}
    else if(At(3,11.5))T.bSampling=true;
    else if(At(4,13.5)){T.bSampling=false;Key(EKeys::W,false);Log(TEXT("w_held_2.5s"));
        double Mean=0,Var=0,Worst=0;for(double V:T.Speeds)Mean+=V;Mean/=FMath::Max(1,T.Speeds.Num());for(double V:T.Speeds){Var+=FMath::Square(V-Mean);Worst=FMath::Max(Worst,FMath::Abs(V-Mean));}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST smooth frames=%d fps=%.1f mean_mps=%.3f cv=%.4f worst_dev_mps=%.3f %s"),T.Speeds.Num(),T.Speeds.Num()/2.,Mean,FMath::Sqrt(Var/FMath::Max(1,T.Speeds.Num()))/FMath::Max(Mean,1e-6),Worst,*Moved());
        Shot(TEXT("01_flying.png"));}
    else if(At(5,14.5)){T.Start=P;Key(EKeys::SpaceBar,true);}
    else if(At(6,15.5))Key(EKeys::SpaceBar,false);
    else if(At(7,16.5)){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST space_1s %s"),*Moved());T.Start=P;Key(EKeys::LeftControl,true);}
    else if(At(8,17.5))Key(EKeys::LeftControl,false);
    else if(At(9,18.5)){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST ctrl_1s %s"),*Moved());T.Start=P;Key(EKeys::C,true);}
    else if(At(10,19.5))Key(EKeys::C,false);
    else if(At(11,20.5)){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST c_1s %s"),*Moved());Tap(EKeys::MouseScrollUp,1);}
    else if(At(12,20.7))Tap(EKeys::MouseScrollUp,1);
    else if(At(13,20.9))Tap(EKeys::MouseScrollUp,1);
    else if(At(14,21.2)){Log(TEXT("wheel_up_x3"));T.Yaw0=OverviewCamera->GetActorRotation().Yaw;}
    else if(T.Next==15&&T.Time<22.2) {
#if PLATFORM_WINDOWS
        // Real OS mouse motion (the path a hand on the mouse takes): 10 px right per frame.
        INPUT In={};In.type=INPUT_MOUSE;In.mi.dx=10;In.mi.dy=0;In.mi.dwFlags=MOUSEEVENTF_MOVE;::SendInput(1,&In,sizeof(INPUT));T.MousePx+=10;
#endif
    }
    else if(At(15,22.2)){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST mouse_x os_pixels=%d yaw_change=%.1f"),T.MousePx,FRotator::NormalizeAxis(OverviewCamera->GetActorRotation().Yaw-T.Yaw0));T.Start=P;Key(EKeys::LeftShift,true);Key(EKeys::D,true);}
    else if(At(16,23.2)){Key(EKeys::LeftShift,false);Key(EKeys::D,false);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST sprint_strafe_1s %s"),*Moved());}
    else if(At(17,23.4))Tap(EKeys::MouseScrollDown,1);
    else if(At(18,23.6))Tap(EKeys::MouseScrollDown,1);
    else if(At(19,24.5)){Log(TEXT("wheel_down_x2"));Shot(TEXT("02_hud.png"));}
    else if(At(20,25.5))Tap(EKeys::Escape,1);
    else if(At(21,26.5)){Log(TEXT("escaped"));
        if(Mode!=TEXT("build")){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST_COMPLETE"));T.Step=-1;FPlatformMisc::RequestExit(false);return;}
        // "Update scene here" from a raised viewpoint 300 m east of the scene centre.
        OverviewCamera->SetActorLocation(FVector(30000,0,TerrainHeight(30000,0)+12000));
        double Lat,Lon,Agl;CameraGeodetic(Lat,Lon,Agl);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST update_here lat=%.6f lon=%.6f agl_m=%.1f"),Lat,Lon,Agl);
        ExploreLocation(false);}
    else if(T.Next==22&&!bPreparingExplore&&T.Time>40){++T.Next;T.Time=40;
        double Lat,Lon,Agl;CameraGeodetic(Lat,Lon,Agl);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST rebuilt scene=%s origin=(%.6f,%.6f) camera=(%.6f,%.6f) agl_m=%.1f running=%d"),*SceneName,Latitude,Longitude,Lat,Lon,Agl,bRunning);}
    else if(At(23,60))Shot(TEXT("03_rebuilt.png"));
    else if(At(24,63)){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_EXPLORE_TEST_COMPLETE"));T.Step=-1;FPlatformMisc::RequestExit(false);}
}
