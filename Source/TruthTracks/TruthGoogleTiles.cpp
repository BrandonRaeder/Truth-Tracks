// Google Photorealistic 3D Tiles: demo-only visual comparison (Demo tab button / G), strictly either/or with the Truth
// Tracks scene. Third-party imagery under Google's Map Tiles API terms: NEVER training data. The layer is
// - lazy: no Cesium actor, tile request or API-key read before the first press;
// - capture-proof: destroyed before any recording, dataset render (MRQ), label pass, visual/bench test, Dataset tab or
//   scene change (GoogleTilesBlocked is checked at the top of Tick, and StartRun(true) / InitializeDatasetRecording /
//   StartDatasetRender / ClearSceneContent destroy it explicitly), and it cannot be created while any of those is active;
// - not kept: Cesium's request cache is pruned to 0 items on every request (Config/DefaultEngine.ini) and cleared on teardown.
// Key: TRUTHTRACKS_GOOGLE_TILES_KEY, else %LOCALAPPDATA%\TruthTracks\google_tiles_key.txt; sent as a request header (not
// in the tileset URL, which Cesium logs), held in memory only until the tileset is created, never written or logged.
// Heights: scene origin altitude is EGM2008 orthometric, Google tiles are WGS84 ellipsoidal: origin height = H + N
// (tools/geoid_height_v1.py, EGM2008 grid; N unknown -> 0 with a warning on screen).
#include "TruthSimulation.h"
#include "Engine/World.h"
#include "Engine/GameViewportClient.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "Components/PrimitiveComponent.h"
#include "Materials/Material.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "UnrealClient.h"
#include "Async/Async.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Text/STextBlock.h"
#include "Styling/CoreStyle.h"
#include "MoviePipelineQueueEngineSubsystem.h"
#if TT_WITH_CESIUM   // Cesium for Unreal present (TruthTracks.Build.cs); otherwise the stubs at the end
#include "CesiumGeoreference.h"
#include "Cesium3DTileset.h"
#include "CesiumCreditSystem.h"
#include "CesiumRuntimeSettings.h"
#ifdef GetEnvironmentVariable   // <Windows.h> leaks in through the Cesium headers in the game target
#undef GetEnvironmentVariable
#endif

namespace {
const TCHAR* GoogleTilesUrl=TEXT("https://tile.googleapis.com/v1/3dtiles/root.json");
FString GoogleTilesKeyFile(){return FPlatformMisc::GetEnvironmentVariable(TEXT("LOCALAPPDATA"))/TEXT("TruthTracks/google_tiles_key.txt");}
FString ReadGoogleTilesKey() {
    FString Key=FPlatformMisc::GetEnvironmentVariable(TEXT("TRUTHTRACKS_GOOGLE_TILES_KEY")).TrimStartAndEnd();
    if(Key.IsEmpty()&&FFileHelper::LoadFileToString(Key,*GoogleTilesKeyFile())){TArray<FString> Lines;Key.ParseIntoArrayLines(Lines,true);Key=Lines.IsEmpty()?FString():Lines[0].TrimStartAndEnd();}
    return Key;
}
bool IsSkyPrimitive(const UPrimitiveComponent* P) {   // sky domes stay: the view keeps the same sky and atmosphere
    for(int32 I=0;I<P->GetNumMaterials();++I)if(const UMaterialInterface* M=P->GetMaterial(I))if(const UMaterial* Base=M->GetMaterial();Base&&Base->bIsSky)return true;
    return false;
}
}

bool ATruthSimulation::GoogleTilesBlocked() const {
    const auto* Queue=GEngine?GEngine->GetEngineSubsystem<UMoviePipelineQueueEngineSubsystem>():nullptr;
    return bDatasetMode||bDatasetRendering||bDatasetRenderPending||bRecording||bExportRgb||bDatasetTest||bVisualTest||bAutoTest||bSceneSwitchTest
        ||bSceneUnloaded||bEndingPlay||(Queue&&Queue->IsRendering());
}

TSharedRef<SWidget> ATruthSimulation::BuildGoogleTilesControls() {
    return SNew(SButton).IsEnabled_Lambda([this](){return !bRunning&&!bPreparing&&!bDatasetRendering&&!bGoogleTilesStarting;})
        .Text_Lambda([this](){return FText::FromString(bGoogleTilesStarting?TEXT("Google 3D tiles: loading…"):bGoogleTilesShown?TEXT("Show Truth Tracks scene (G)"):TEXT("Compare with Google 3D tiles (G)"));})
        .ToolTipText(FText::FromString(TEXT("Demo only: switch the view between this Truth Tracks scene and Google Photorealistic 3D Tiles of the same place (visual comparison, never recorded or exported). Needs a Map Tiles API key in %LOCALAPPDATA%\\TruthTracks\\google_tiles_key.txt.")))
        .OnClicked_Lambda([this](){ToggleGoogleTiles();return FReply::Handled();});
}

void ATruthSimulation::ToggleGoogleTiles() {
    auto Say=[this](const FString& M,double Seconds=8){GoogleTilesMessage=M;GoogleTilesMessageUntilS=FPlatformTime::Seconds()+Seconds;SetStatus(M);};
    if(!GoogleTilesOverlay&&GEngine&&GEngine->GameViewport) {
        auto Line=[](TFunction<FString()> Get,int32 Size,const ANSICHAR* Weight="Regular"){
            return SNew(STextBlock).Font(FCoreStyle::GetDefaultFontStyle(Weight,Size)).ColorAndOpacity(FLinearColor(.95f,.96f,1.f)).AutoWrapText(true).Text_Lambda([Get](){return FText::FromString(Get());});};
        // bottom-left: the radar legend uses the right edge, the explore HUD the bottom-right corner
        GoogleTilesOverlay=SNew(SBox).HAlign(HAlign_Left).VAlign(VAlign_Bottom).Padding(FMargin(20,0,0,56)).Visibility(EVisibility::HitTestInvisible)
            [SNew(SBox).MaxDesiredWidth(560).Visibility_Lambda([this](){return bGoogleTilesShown||bGoogleTilesStarting||FPlatformTime::Seconds()<GoogleTilesMessageUntilS?EVisibility::HitTestInvisible:EVisibility::Collapsed;})
                [SNew(SBorder).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(0,0,0,.6f)).Padding(FMargin(12,8))
                    [SNew(SVerticalBox)
                        +SVerticalBox::Slot().AutoHeight()[Line([this](){return bGoogleTilesShown?FString(TEXT("Google")):FString();},18,"Bold")]
                        +SVerticalBox::Slot().AutoHeight()[Line([this](){return bGoogleTilesShown?FString::Printf(TEXT("Photorealistic 3D Tiles · comparison view, not Truth Tracks data, never recorded · G returns%s"),
                            bGoogleGeoidKnown?*FString::Printf(TEXT(" · heights +%.2f m EGM2008 geoid"),GoogleGeoidM):TEXT(" · geoid offset unknown, heights may be off by tens of metres")):FString();},10)]
                        +SVerticalBox::Slot().AutoHeight()[Line([this](){return FPlatformTime::Seconds()<GoogleTilesMessageUntilS||bGoogleTilesStarting?GoogleTilesMessage:FString();},10)]
                    ]]];
        GEngine->GameViewport->AddViewportWidgetContent(GoogleTilesOverlay.ToSharedRef(),11);
    }
    if(GoogleTilesBlocked()){Say(TEXT("Google 3D tiles are a Demo-tab comparison only: not available while recording, exporting, rendering or in the Dataset tab."));return;}
    if(bGoogleTilesStarting)return;
    if(GoogleTileset){ShowGoogleTiles(!bGoogleTilesShown);return;}
    const TSharedPtr<FJsonObject>* Origin=nullptr;double Lat=0,Lon=0;
    if(!LoadedScene||!LoadedScene->TryGetObjectField(TEXT("origin"),Origin)||!(*Origin)->TryGetNumberField(TEXT("latitude"),Lat)||!(*Origin)->TryGetNumberField(TEXT("longitude"),Lon)){Say(TEXT("Google 3D tiles: load a scene first (no geographic origin yet)."));return;}
    GoogleTilesKey=ReadGoogleTilesKey();
    if(GoogleTilesKey.IsEmpty()){Say(FString::Printf(TEXT("Google 3D tiles: no API key. Put a Map Tiles API key on one line in %s (or set TRUTHTRACKS_GOOGLE_TILES_KEY) and press G again."),*GoogleTilesKeyFile()),15);return;}
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    FString Python=FPlatformMisc::GetEnvironmentVariable(TEXT("TRUTHTRACKS_PYTHON"));if(Python.IsEmpty())Python=Root/TEXT(".venv/Scripts/python.exe");
    const FString Args=FString::Printf(TEXT("\"%s\" --latitude %.8f --longitude %.8f"),*(Root/TEXT("tools/geoid_height_v1.py")),Lat,Lon);
    // the geoid lookup (a few seconds of Python) runs while the tileset already streams; its height is applied when it returns
    GoogleGeoidJob=Async(EAsyncExecution::Thread,[Python,Args,Root](){
        int32 Code=-1;FString Out,Err;TSharedPtr<FJsonObject> Json;double N=0;
        if(FPlatformProcess::ExecProcess(*Python,*Args,&Code,&Out,&Err,*Root)&&Code==0&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Out),Json)&&Json&&Json->TryGetNumberField(TEXT("geoid_undulation_m"),N)&&FMath::IsFinite(N)&&FMath::Abs(N)<120)return N;
        return double(NAN);});
    bGoogleGeoidPending=true;bGoogleGeoidKnown=false;GoogleGeoidM=0;
    double AltM=0;(*Origin)->TryGetNumberField(TEXT("altitude_m"),AltM);
    FActorSpawnParameters P;P.ObjectFlags|=RF_Transient;P.SpawnCollisionHandlingOverride=ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
    // UE origin = scene origin; Cesium's local frame is east / south / up like the scene's (tools/prepare_scene.py local_point)
    ACesiumGeoreference* Geo=GetWorld()->SpawnActor<ACesiumGeoreference>(P);GoogleGeoreference=Geo;
    Geo->SetOriginPlacement(EOriginPlacement::CartographicOrigin);
    Geo->SetOriginLongitudeLatitudeHeight(FVector(Lon,Lat,AltM));
    // Cesium opens its request database (ProjectUserDir/cesium-request-cache.sqlite) with the first tileset of the process and
    // creates the file even at 0 kept items: delete any leftover from an earlier session first (fails harmlessly once open)
    IFileManager::Get().Delete(*(FPaths::ProjectUserDir()/TEXT("cesium-request-cache.sqlite")),false,false,true);
    ACesium3DTileset* Tiles=GetWorld()->SpawnActor<ACesium3DTileset>(P);GoogleTileset=Tiles;
    Tiles->SetActorHiddenInGame(true);   // loads hidden: the Truth Tracks view stays until enough tiles are in
    Tiles->SetGeoreference(Geo);
    Tiles->SetCreatePhysicsMeshes(false);Tiles->ShowCreditsOnScreen=true;   // Google + data-provider credits on screen
    // Whole surroundings at low detail, the view at full detail: no frustum / fog culling (tiles behind the camera stay
    // resident, so looking back is instant) but culled tiles at a coarse error; more parallel requests; 3 GB in-memory tile
    // cache (RAM/VRAM only; the on-disk request cache stays off, Config/DefaultEngine.ini).
    Tiles->MaximumScreenSpaceError=24;
    Tiles->EnableFrustumCulling=false;Tiles->EnableFogCulling=false;
    Tiles->EnforceCulledScreenSpaceError=true;Tiles->CulledScreenSpaceError=96;
    Tiles->PreloadAncestors=true;Tiles->PreloadSiblings=true;Tiles->ForbidHoles=false;
    Tiles->MaximumSimultaneousTileLoads=48;Tiles->LoadingDescendantLimit=40;
    Tiles->MaximumCachedBytes=3ll*1024*1024*1024;
    Tiles->SetTilesetSource(ETilesetSource::FromUrl);
    Tiles->SetRequestHeaders({{TEXT("X-Goog-Api-Key"),GoogleTilesKey}});GoogleTilesKey.Empty();
    Tiles->SetUrl(GoogleTilesUrl);
    bGoogleTilesStarting=true;GoogleTilesPressS=FPlatformTime::Seconds();GoogleTilesLoggedPct=0;
    GoogleTilesMessage=TEXT("Google 3D tiles: loading the surroundings…");
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GOOGLE_TILES_CREATED lat=%.6f lon=%.6f origin_orthometric_m=%.2f (geoid pending)"),Lat,Lon,AltM);
}

void ATruthSimulation::TickGoogleTiles() {
    auto* PC=GetWorld()?GetWorld()->GetFirstPlayerController():nullptr;
    if(PC&&!bDatasetMode&&!bAutoTest&&!bVisualTest&&PC->WasInputKeyJustPressed(EKeys::G))ToggleGoogleTiles();
    const double Now=FPlatformTime::Seconds(),Since=Now-GoogleTilesPressS;
    if(bGoogleGeoidPending&&GoogleGeoidJob.IsReady()) {
        bGoogleGeoidPending=false;const double N=GoogleGeoidJob.Get();GoogleGeoidJob=TFuture<double>();
        bGoogleGeoidKnown=FMath::IsFinite(N);GoogleGeoidM=bGoogleGeoidKnown?N:0;
        const TSharedPtr<FJsonObject> Origin=LoadedScene?LoadedScene->GetObjectField(TEXT("origin")):nullptr;
        double AltM=0;if(Origin)Origin->TryGetNumberField(TEXT("altitude_m"),AltM);
        if(GoogleGeoreference&&bGoogleGeoidKnown)Cast<ACesiumGeoreference>(GoogleGeoreference)->SetOriginHeight(AltM+GoogleGeoidM);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GOOGLE_TILES_GEOID geoid_m=%.2f known=%d after_s=%.1f"),GoogleGeoidM,bGoogleGeoidKnown?1:0,Since);
        if(!bGoogleGeoidKnown){GoogleTilesMessage=TEXT("Geoid height unavailable (tools/geoid_height_v1.py failed): tiles placed without the EGM2008 offset.");GoogleTilesMessageUntilS=Now+10;}
    }
    if(GoogleTileset&&GoogleTilesLoggedPct<100) {   // load timing in the log: 25 / 50 / 75 / 100 % of the selected tiles
        const float Pct=Cast<ACesium3DTileset>(GoogleTileset)->GetLoadProgress();
        while(GoogleTilesLoggedPct<100&&Pct>=GoogleTilesLoggedPct+25){GoogleTilesLoggedPct+=25;UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GOOGLE_TILES_LOADED pct=%d after_s=%.1f"),GoogleTilesLoggedPct,Since);}
    }
    // switch in once most of the view has loaded (and the geoid height is applied), or after 15 s regardless
    if(bGoogleTilesStarting&&GoogleTileset&&((Cast<ACesium3DTileset>(GoogleTileset)->GetLoadProgress()>=60&&!bGoogleGeoidPending&&Since>1)||Since>15)) {
        bGoogleTilesStarting=false;if(bGoogleGeoidKnown||!bGoogleGeoidPending)GoogleTilesMessage.Empty();
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GOOGLE_TILES_SHOWN after_s=%.1f progress=%.0f"),Since,Cast<ACesium3DTileset>(GoogleTileset)->GetLoadProgress());
        ShowGoogleTiles(true);
    }
    if(FParse::Param(FCommandLine::Get(),TEXT("TTGoogleTilesShots")))TickGoogleTilesShots();
    // components created while the Google view is up (streamed lake / coastal detail, grass tiers) stay hidden too
    if(bGoogleTilesShown&&FPlatformTime::Seconds()>=GoogleTilesRescanS)HideSceneForGoogleTiles();
}

void ATruthSimulation::TickGoogleTilesShots() {
    // Visual check for a person (Saved/Runs, outside any dataset): Truth Tracks view, Google view once loaded, then quit.
    const double Now=FPlatformTime::Seconds();
    auto Shot=[this](const TCHAR* Name){FScreenshotRequest::RequestScreenshot(GoogleShotDir/Name,true,false);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GOOGLE_TILES_SHOT %s progress=%.1f"),*(GoogleShotDir/Name),GoogleTileset?Cast<ACesium3DTileset>(GoogleTileset)->GetLoadProgress():-1.f);};
    if(GoogleShotStep==0&&LoadedScene&&!bPreparing&&OverviewCamera){GoogleShotStep=1;GoogleShotS=Now;GoogleShotDir=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("Runs")/(TEXT("google_tiles_")+FDateTime::Now().ToString(TEXT("%Y%m%dT%H%M%S"))));}
    else if(GoogleShotStep==1&&Now>GoogleShotS+20){Shot(TEXT("truth_tracks.png"));GoogleShotStep=2;}
    else if(GoogleShotStep==2&&Now>GoogleShotS+23&&!FScreenshotRequest::IsScreenshotRequested()){ToggleGoogleTiles();GoogleShotStep=3;GoogleShotS=Now;}
    else if(GoogleShotStep==3&&GoogleTileset&&bGoogleTilesShown&&((Cast<ACesium3DTileset>(GoogleTileset)->GetLoadProgress()>=100&&Now>GoogleShotS+15)||Now>GoogleShotS+120)){Shot(TEXT("google_tiles.png"));GoogleShotStep=4;GoogleShotS=Now;}
    else if(GoogleShotStep==3&&!bGoogleTilesStarting&&!GoogleTileset&&Now>GoogleShotS+5){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GOOGLE_TILES_SHOT_FAILED %s"),*GoogleTilesMessage);FPlatformMisc::RequestExitWithStatus(false,3);}
    else if(GoogleShotStep==4&&Now>GoogleShotS+3&&!FScreenshotRequest::IsScreenshotRequested()){ToggleGoogleTiles();GoogleShotStep=5;GoogleShotS=Now;}
    else if(GoogleShotStep==5&&Now>GoogleShotS+3){Shot(TEXT("truth_tracks_after_toggle.png"));GoogleShotStep=6;GoogleShotS=Now;}
    else if(GoogleShotStep==6&&Now>GoogleShotS+3&&!FScreenshotRequest::IsScreenshotRequested())FPlatformMisc::RequestExit(false);
}

void ATruthSimulation::HideSceneForGoogleTiles() {
    GoogleTilesRescanS=FPlatformTime::Seconds()+1;
    for(TActorIterator<AActor> It(GetWorld());It;++It) {
        AActor* A=*It;if(A==GoogleTileset||A==GoogleGeoreference||A->IsA<ACesiumCreditSystem>())continue;
        TInlineComponentArray<UPrimitiveComponent*> Prims(A);
        for(UPrimitiveComponent* C:Prims)if(C&&!C->bHiddenInGame&&C!=NightSkyMesh&&!IsSkyPrimitive(C)){C->SetHiddenInGame(true);GoogleHiddenComponents.Add(C);}
    }
}

void ATruthSimulation::ShowGoogleTiles(bool bShow) {
    if(!GoogleTileset)return;
    if(bShow&&GoogleTilesBlocked())bShow=false;
    bGoogleTilesShown=bShow;
    if(bShow){HideSceneForGoogleTiles();GoogleTileset->SetActorHiddenInGame(false);}
    else {
        GoogleTileset->SetActorHiddenInGame(true);   // kept loaded and following the camera for instant toggling
        for(const auto& C:GoogleHiddenComponents)if(C.IsValid())C->SetHiddenInGame(false);
        GoogleHiddenComponents.Empty();
    }
    SetStatus(bShow?TEXT("Showing Google Photorealistic 3D Tiles (comparison only). G or the Demo button returns to the Truth Tracks scene."):TEXT("Showing the Truth Tracks scene."));
}

void ATruthSimulation::DestroyGoogleTiles(const TCHAR* Reason) {
    const bool Had=GoogleTileset||GoogleGeoreference||bGoogleTilesStarting,HadTileset=GoogleTileset!=nullptr;
    if(GoogleTileset)ShowGoogleTiles(false);   // restores the scene components hidden for the Google view
    for(const auto& C:GoogleHiddenComponents)if(C.IsValid())C->SetHiddenInGame(false);
    GoogleHiddenComponents.Empty();bGoogleTilesShown=false;bGoogleTilesStarting=false;bGoogleGeoidPending=false;GoogleTilesKey.Empty();GoogleGeoidJob=TFuture<double>();
    if(GoogleTileset)GoogleTileset->Destroy();
    if(GoogleGeoreference)GoogleGeoreference->Destroy();
    GoogleTileset=nullptr;GoogleGeoreference=nullptr;
    if(!Had)return;
    if(UWorld* World=GetWorld())for(TActorIterator<ACesiumCreditSystem> It(World);It;++It)It->Destroy();   // its on-screen credits widget goes with it
    if(HadTileset)UCesiumRuntimeSettings::ClearRequestCache();   // (opening the cache before any request would create its file)
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GOOGLE_TILES_DESTROYED reason=%s"),Reason);
}

#else   // built without Cesium for Unreal: the comparison button explains how to enable it; nothing else changes

bool ATruthSimulation::GoogleTilesBlocked() const {return true;}
TSharedRef<SWidget> ATruthSimulation::BuildGoogleTilesControls() {
    return SNew(SButton).IsEnabled(false).Text(FText::FromString(TEXT("Google 3D tiles: needs Cesium for Unreal")))
        .ToolTipText(FText::FromString(TEXT("Install the Cesium for Unreal plugin (Fab, free) into Plugins/ and rebuild to enable the demo-only Google 3D Tiles comparison.")));
}
void ATruthSimulation::ToggleGoogleTiles() {SetStatus(TEXT("Google 3D tiles need the Cesium for Unreal plugin (not in this build)."));}
void ATruthSimulation::TickGoogleTiles() {}
void ATruthSimulation::TickGoogleTilesShots() {}
void ATruthSimulation::HideSceneForGoogleTiles() {}
void ATruthSimulation::ShowGoogleTiles(bool) {}
void ATruthSimulation::DestroyGoogleTiles(const TCHAR*) {}
#endif
