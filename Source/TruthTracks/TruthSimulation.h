#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "TrafficCore.h"
#include "TrafficClip.h"
#include "FleetClip.h"
#include "MotorClip.h"
#include "VehicleContact.h"
#include "GroundVehicleSupport.h"
#include "HumanPoseData.h"
#include "RiderAttachmentData.h"
#include "TideCurve.h"
#include "ForestGrassField.h"
#include "AdaptiveLakeMesh.h"
#include "Async/Future.h"
#include <memory>
#include "MovieRenderPipelineDataTypes.h"
#include "TruthUrbanPaving.h"
#include "TruthSimulation.generated.h"

struct FTruthGroundAppearance;
struct FTruthWallAppearance;
struct FTruthRoofSurface;
struct FTruthUrbanTreeSway;
struct FTruthCrowd;
struct FTruthWildlife;
struct FTruthCropStream;  // TruthCropScatter.cpp: camera-streamed scatter tiles
// Wildlife label info (TruthWildlife.cpp -> TruthLabels.cpp): one instanced component per animal model.
struct FTruthWildlifeLabel {class UPrimitiveComponent* Component=nullptr;FString Class,Attr;};
class UStaticMeshComponent;
class UMaterialInterface;
class UMaterialInstanceDynamic;
class UTexture2D;
class SEditableTextBox;
class STextBlock;
namespace truthsky {struct State;}

struct FTruthRoute {
    FString Id;
    TArray<FVector> Points;
    double SpeedMps = 11.18;
    double WidthM = 7.4;
    double LengthCm = 0;
};
// Traffic v2 catalog rig (TruthGroundVehicles.cpp): separate wheels and emissive lamp slots on the body mesh.
struct FTruthGroundWheel {
    UStaticMeshComponent* Mesh = nullptr;
    double RadiusM = .3;
    bool bSteer = false;
    FVector CentreCm = FVector::ZeroVector;
    FVector ScaleRel = FVector::OneVector;
};
struct FTruthGroundLamp {
    UMaterialInstanceDynamic* Material = nullptr;
    int32 Slot = 0;
    uint8 Roles = 0; // 1 brake, 2 tail, 4 head, 8 indicator, 16 reverse (traffic v3)
    float Last = -1.f, LastLeft = -1.f, LastRight = -1.f;
};
// traffic v3 lamp state of one vehicle at one dataset time (TruthLaneTrafficV3.cpp); also written to vehicle_lamp_states.csv
struct FTruthLampState {
    bool bActive = false, bParked = false, bBrake = false, bIndicatorLeft = false, bIndicatorRight = false, bFlashOn = false, bReverse = false, bHazard = false;
    double Night = 0, Speed = 0, Acceleration = 0;
};
struct FTruthTarget {
    FString Id;
    UStaticMeshComponent* Mesh = nullptr;
    TArray<UStaticMeshComponent*> Parts;
    UStaticMeshComponent* Wheels[4] = {};
    UStaticMeshComponent* Calipers[4] = {};
    double InitialDistance = 0;
    bool bDetailed = false;
    bool bGroundAsset = false;
    FString ModelId, VehicleClass=TEXT("car");
    truthground::Dimensions GroundDimensions;
    truthground::Support GroundSupport;
    TSharedPtr<FJsonObject> GroundAssignment;
    truthcontact::Pose ContactPose;
    TArray<FTruthGroundWheel> GroundWheels;
    TArray<FTruthGroundLamp> GroundLamps;
    double GroundRigWheelbaseM = 0;
    // traffic v3: lamp intervals (x = t_on, y = t_off, z = -1 left / +1 right / 0 both) from the prepared row, mirrored
    // steering-side variant, seated rider (two-wheelers), budgeted headlight spot
    TArray<FVector> LampIndicator, LampReverse;
    bool bSteeringMirror = false;
    class UPoseableMeshComponent* RiderMesh = nullptr;
    class USpotLightComponent* HeadSpot = nullptr;
    FVector HeadLampCm = FVector::ZeroVector;
};
// lanes_v1 traffic-signal aspect group (TruthLaneTraffic.cpp): state timeline + indices into LaneSignalMaterials.
struct FLaneSignalGroup {
    TArray<double> Times;
    TArray<int32> Codes;
    int32 Lamps[3] = {-1,-1,-1};
    int32 Shown = -1;
};
struct FTruthFleetRotor {
    FString Id,PartName;
    UStaticMeshComponent* Mesh=nullptr;
    FVector AxisFlu=FVector::ForwardVector;
    double Rpm=0,PhaseRad=0;
    int32 MotorTrack=INDEX_NONE;
};
struct FTruthFleetTarget {
    FString Id,Class,ModelId;
    UStaticMeshComponent* Root=nullptr;
    TArray<FTruthFleetRotor> Rotors;
    TArray<UStaticMeshComponent*> Parts;
    TArray<UStaticMeshComponent*> Gear;          // aircraft gear v1 (data/assets/vehicles/aircraft_gear_v1.json), also in Parts
    double GearGroundZ=0,GearMaxHeightM=0;       // shown while root z - GearGroundZ <= GearMaxHeightM
};

UCLASS()
class TRUTHTRACKS_API ATruthSimulation : public AActor {
    GENERATED_BODY()
    friend class UTruthAtmosphereGameOverrides;
public:
    ATruthSimulation();
    virtual void BeginPlay() override;
    virtual void Tick(float DeltaSeconds) override;
    virtual void EndPlay(const EEndPlayReason::Type Reason) override;
    UPROPERTY(EditAnywhere, Interp, Category="Dataset") double DatasetTimeS=0;
    UPROPERTY(EditAnywhere, Interp, Category="Dataset") double DatasetSequenceTimeS=0;
    UFUNCTION() void SetDatasetTimeS(double TimeS);
    UFUNCTION() void OnDatasetRenderFinished(FMoviePipelineOutputData Results);
    void RecordDatasetRenderSample(const FMoviePipelineRenderPassMetrics& State,const class FSceneView& View);
    void PrepareDatasetRenderSample(FMoviePipelineRenderPassMetrics& State);
private:
    void CaptureCameraPathEndpoint(bool End);
    bool PrepareCameraPath();
    FTransform DatasetCameraAt(double TimeS) const;
    TSharedPtr<FJsonObject> CameraPathManifest() const;
    bool bCameraPathEnabled=false,bCameraPathStartSet=false,bCameraPathEndSet=false,bActiveCameraPath=false;
    FTransform CameraPathStart=FTransform::Identity,CameraPathEnd=FTransform::Identity;
    FTransform ActiveCameraStart=FTransform::Identity,ActiveCameraEnd=FTransform::Identity;
    double DatasetPreviousCameraTimeS=0;
    bool InitializeDatasetRecording();
    void RecordDatasetState();
    bool FinishDatasetRecording(bool Complete,bool Failed);
    void StartDatasetRender();
    void CancelDatasetRender();
    // dataset labels v1 (TruthLabels.cpp, opt-in -TTLabels): second MRQ pass at mid-exposure (semantic stencil, depth,
    // normals, velocity) + instance registry; RGB images and their metadata are unchanged.
    friend struct FTruthLabels;
    TSharedPtr<struct FTruthLabels> Labels;
    bool StartLabelRender();
    void RecordLabelSample(const FMoviePipelineRenderPassMetrics& State,const class FSceneView& View);
    bool FinishLabelRender(const FMoviePipelineOutputData& Results);
    bool LabelPhase(FMoviePipelineOutputData& Results);   // top of OnDatasetRenderFinished; true = label job scheduled
    bool IsLabelRendering() const;
    // dataset optics v2 (TruthDatasetOptics.cpp): -TTRawOptics = no vignette / grain / bloom / fringe / lens flare /
    // eye adaptation, linear (tone curve off) half-float EXR RGB; -TTOrthoCamera=<json> = third MRQ pass, true nadir
    // orthographic RGB of the same replay at mid-exposure (after RGB and labels).
    bool bRawOptics=false;
    void ApplyRawOptics(class UCineCameraComponent* Cine);
    void ConfigureRgbWriter(class UMoviePipelinePrimaryConfig* Config,bool bLinear);
    struct FOrthoCamera{bool bEnabled=false,bRendering=false,bDone=false;double CenterE=0,CenterN=0,HeightM=3000,WidthM=1000,NearM=1,FarM=-1;int32 Px=4000;
        FMoviePipelineOutputData RgbResults;int32 SavedSamples=1,FramesRecorded=0,LastFrame=-1;TUniquePtr<FArchive> SampleFile;
        uint8 SavedMode=0;FTransform SavedCamera=FTransform::Identity;float SavedOrthoWidth=0,SavedNear=0,SavedFar=0;bool SavedAuto=true;int32 SavedW=0,SavedH=0;};
    FOrthoCamera Ortho;
    bool OrthoPhase(FMoviePipelineOutputData& Results);   // after LabelPhase; true = ortho job scheduled
    bool StartOrthoRender();
    bool FinishOrthoRender(const FMoviePipelineOutputData& Results);
    void RecordOrthoSample(const FMoviePipelineRenderPassMetrics& State,const class FSceneView& View);
public:
    bool IsOrthoRendering() const {return Ortho.bRendering;}
    bool IsRawOptics() const {return bRawOptics;}
private:
    void ApplyNativeVisuals(const std::vector<truthtraffic::Vehicle>& Vehicles);
    bool bExportRgb=false,bDatasetTest=false,bDatasetRendering=false,bDatasetRenderPending=false;
    bool bDatasetWriteError=false,bDatasetCancelled=false;
    int32 ImageWidth=1280,ImageHeight=800,ImageFps=30,ImageTemporalSamples=8;
    bool bStableRenderSampling=true;
    int64 DatasetStateCount=0,DatasetCachedIndex=-1;
    TUniquePtr<FArchive> DatasetStateFile,DatasetAuditFile,DatasetSampleFile;
    std::vector<truthtraffic::Vehicle> DatasetStateA,DatasetStateB;
    UPROPERTY() TObjectPtr<class ULevelSequence> DatasetSequence;
    float OriginalSensorHeight=22.5f;
    TSharedPtr<SEditableTextBox> ImageWidthInput,ImageHeightInput,ImageFpsInput,ImageSamplesInput;
    void CreatePanel();
    void BuildScene();
    bool LoadScene(const FString& Path);
    void StartRun(bool bRecord = true);
    void FinishRun();
    void SampleFrame();
    void UpdateVisualTargets(double TimeS);
    bool BuildDetailedCar(FTruthTarget& Target, const FLinearColor& Paint, int32 Stencil);
    void UpdateCarWheels(FTruthTarget& Target, const truthtraffic::Path& Path, double Distance);
    void SaveVehicleVisualAudit(const FString& Name) const;
    truthcontact::Pose NativeVehiclePose(const truthtraffic::Vehicle& Vehicle) const;
    bool LoadGroundVehicleCatalog();
    bool BuildGroundVehicle(FTruthTarget& Target,int32 Index,int32 Stencil);
    truthground::Support GroundVehiclePose(const FTruthTarget& Target,const truthtraffic::Vehicle& Vehicle) const;
    void ConfigureGroundVehicleMotion(FTruthTarget& Target,truthtraffic::Vehicle& Vehicle) const;
    void UpdateGroundVehicleRig(FTruthTarget& Target,const truthtraffic::Vehicle& Vehicle);
    bool SaveGroundVehicleProvenance();
    // traffic v3 (TruthLaneTrafficV3.cpp): lamp states, seated riders, headlight spots, lamp-state dataset file
    FTruthLampState LaneLampStateAt(const FTruthTarget& Target,const truthtraffic::Path& Path,double TimeS) const;
    bool BuildLaneRider(FTruthTarget& Target,const TSharedPtr<FJsonObject>& Rider,const TSharedPtr<FJsonObject>& Anchors,int32 Stencil);
    void DestroyLaneTargetExtras(FTruthTarget& Target);
    void UpdateLaneHeadlights();
    bool SaveLaneLampStates();
    TSharedPtr<FJsonObject> LaneRiderAsset;
    bool bLaneRiderAssetWanted=false;
    void SetGroundVehiclePaint(const FString& Value);
    FString GroundVehiclePaint=TEXT("Varied"),GroundVehicleModel=TEXT("Varied");
    TSharedPtr<FJsonObject> GroundVehicleCatalog;
    TArray<FString> GroundVehicleIds;
    FString GroundVehicleCatalogText,GroundVehicleCatalogHash;
    TUniquePtr<FArchive> GroundPoseFile;
    int64 GroundUnsupportedSamples=0;
    void ResetRiderAttachments();
    void CloseRiderFiles();
    bool LoadRiderAttachment(FTruthHuman& Human,int32 HumanIndex,const TSharedPtr<FJsonObject>& Actor,const TSharedPtr<FJsonObject>& Clip);
    bool LoadRiderRoot(const FTruthHuman& Human,const TSharedPtr<FJsonObject>& Source);
    bool BuildRiderVisuals();
    bool RiderTransformAt(const FTruthRiderAttachment& Rider,double TimeS,FTransform& Out,double* PositionError=nullptr,double* AngleError=nullptr) const;
    bool UpdateRiderVisuals(double TimeS);
    FTruthHumanPose AttachRiderPose(const FTruthHuman& Human,FTruthHumanPose Pose,double TimeS) const;
    bool SaveRiderProvenance();
    void SampleRiderTracks(double TimeS,FString& TrackLines);
    void RecordRiderRenderSample(int32 Frame,int32 Sample,double TimeS);
    bool LoadBicycleRiderAttachment(FTruthHuman& Human,int32 HumanIndex,const TSharedPtr<FJsonObject>& Actor,const TSharedPtr<FJsonObject>& Clip);
    bool BuildBicycleRiderVisual(FTruthRiderAttachment& Rider);
    bool BicycleLocalPoseAt(const FTruthRiderAttachment& Rider,const FTruthHuman& Human,double TimeS,FTruthHumanPose& Pose) const;
    bool UpdateBicycleRiderParts(FTruthRiderAttachment& Rider,double TimeS,const FTransform& Root);
    bool RecordBicycleRiderParts(const FTruthRiderAttachment& Rider,double TimeS,const TSharedRef<FJsonObject>& Record) const;
    TArray<FTruthRiderAttachment> RiderAttachments;
    TUniquePtr<FArchive> RiderPoseFile,RiderSampleFile;
    TSharedRef<SWidget> BuildScenePeopleControls();
    bool RunScenePeopleUIAudit();
    bool EnsureScenePeopleReady(bool bRecord);
    void CompleteScenePeoplePreparation(int32 ExitCode);
    void InvalidateScenePeople();
    FString ScenePeopleRequestKey(bool bRecord,double& RequiredDurationS) const;
    bool bUiPeopleOverride=false,bPreparingPeople=false,bScenePeopleControlsInitialized=false;
    int32 ScenePeopleCount=0,ScenePeopleSeed=42;
    double ScenePeopleMinHeightM=1.55,ScenePeopleMaxHeightM=1.9,ScenePeopleRadiusM=125;
    FString PreparedPeopleClipPath,PreparedPeopleClipHash,PreparedPeopleKey,PendingPeopleKey,PendingPeopleSceneHash;
    TSharedPtr<FJsonObject> PreparedPeopleJobStatus;
    TSharedPtr<FJsonObject> ScenePeopleUiAuditProof;
    FString ScenePeopleUiAuditPath;
    TSharedPtr<SEditableTextBox> PeopleCountInput,PeopleSeedInput,PeopleMinHeightInput,PeopleMaxHeightInput,PeopleRadiusInput;
    // Crowd navigation layer (TruthCrowd.cpp): opt-in via -TTCrowd=<data/crowds/*_crowd_v1.json>.
    bool LoadCrowd(bool Recording);
    void UpdateCrowd(double TimeS);
    void SampleCrowd(double TimeS);
    bool SaveCrowdProvenance();
    void RecordCrowdRenderSample(int32 OutputFrame,int32 TemporalSample,double TimeS);
    void DestroyCrowd();
    TSharedPtr<FTruthCrowd> Crowd;
    // Wildlife layer (TruthWildlife.cpp): opt-in via -TTWildlife=<data/wildlife/*_wildlife_v1.json> (tools/prepare_wildlife_v1.py).
    bool LoadWildlife(bool Recording);
    void UpdateWildlife(double TimeS);
    void SampleWildlife(double TimeS);
    bool SaveWildlifeProvenance();
    void RecordWildlifeRenderSample(int32 OutputFrame,int32 TemporalSample,double TimeS);
    void DestroyWildlife();
    void WildlifeLabelComponents(TArray<FTruthWildlifeLabel>& Out) const;
    bool WildlifeInstanceLabel(const UPrimitiveComponent* Component,int32 Instance,FString& OutGroup,FBox& OutLocalBox) const;
    TSharedPtr<FTruthWildlife> Wildlife;
    bool LoadHumans(bool Recording);
    void UpdateHumans(double TimeS);
    FTruthHumanPose HumanPoseAt(const FTruthHuman& Human,double TimeS) const;
    bool SaveHumanProvenance();
    void SampleHumans(double TimeS,FString& TrackLines);
    void RecordHumanRenderSample(int32 OutputFrame,int32 TemporalSample,double TimeS);
    bool LoadHumanSkeletalAsset();
    bool BuildHumanSkeletalMesh(FTruthHuman& Human,int32 Index);
    bool UpdateHumanSkeletalMesh(FTruthHuman& Human,const FTruthHumanPose& Pose);
    void RecordHumanSkeletalSample(int32 OutputFrame,int32 TemporalSample,double TimeS);
    TArray<FTruthHuman> Humans;
    TMap<FString,int32> HumanJointIndices;
    TSharedPtr<FJsonObject> HumanGeometry,HumanClipMetadata;
    FString HumanClipPath,HumanClipHash,HumanClipText,HumanGeometryText;
    double HumanClipDurationS=0,HumanSampleHz=0,HumanTimeS=0;
    TUniquePtr<FArchive> HumanPoseFile;
    TUniquePtr<FArchive> HumanRenderSampleFile;
    TSharedPtr<FJsonObject> HumanSkeletalAsset;
    FString HumanSkeletalProofText,HumanSkeletalProofHash;
    void SetStatus(const FString& Message);
    void PrepareLocation();
    void CameraPreset(int32 Mode);
    void SetFlyCamera(bool Enabled);
    void TickFlyCamera(float DeltaSeconds);
    // Demo exploration (TruthExplore.cpp): creative-mode fly camera, fly HUD, random location / rebuild at camera.
    void SetFlySpeed(double Mps);
    bool CameraGeodetic(double& Lat,double& Lon,double& AglM) const;
    TSharedRef<class SWidget> BuildExploreControls();
    void CreateExploreOverlay();
    void ExploreLocation(bool bRandom);
    // "Go to coordinates": typed decimal degrees ("lat, lon" or "lat lon"), the same demo build as "Update scene here".
    void ExploreCoordinates(const FString& Text);
    void StartExploreBuild(bool bRandom,bool bRestoreCamera,double Lat,double Lon);
    double ExploreRadiusM() const;
    TSharedPtr<SEditableTextBox> GotoInput;
    // Google Photorealistic 3D Tiles (TruthGoogleTiles.cpp): demo-only visual comparison, Demo tab button / G. Nothing is
    // spawned, requested or read (API key) before the first press; destroyed on leaving Demo, scene change and any capture.
    TSharedRef<class SWidget> BuildGoogleTilesControls();
    void ToggleGoogleTiles();
    void TickGoogleTiles();
    void ShowGoogleTiles(bool bShow);
    void HideSceneForGoogleTiles();
    void DestroyGoogleTiles(const TCHAR* Reason);
    bool GoogleTilesBlocked() const;
    UPROPERTY() TObjectPtr<AActor> GoogleGeoreference;   // ACesiumGeoreference when built with Cesium for Unreal (TT_WITH_CESIUM)
    UPROPERTY() TObjectPtr<AActor> GoogleTileset;        // ACesium3DTileset when built with Cesium for Unreal (TT_WITH_CESIUM)
    TArray<TWeakObjectPtr<class UPrimitiveComponent>> GoogleHiddenComponents;
    TFuture<double> GoogleGeoidJob;
    TSharedPtr<class SWidget> GoogleTilesOverlay;
    FString GoogleTilesKey,GoogleTilesMessage;
    double GoogleTilesMessageUntilS=0,GoogleTilesRescanS=0,GoogleGeoidM=0;
    bool bGoogleTilesShown=false,bGoogleTilesStarting=false,bGoogleGeoidKnown=false;
    // first press: tileset loads hidden (geoid lookup in parallel), the Google view switches in once enough has loaded
    bool bGoogleTilesWarming=false,bGoogleGeoidPending=false;double GoogleTilesPressS=0;int32 GoogleTilesLoggedPct=0;
    void TickGoogleTilesShots();   // -TTGoogleTilesShots: demo before/after screenshots into Saved/Runs/google_tiles_*, then quit
    int32 GoogleShotStep=0;double GoogleShotS=0;FString GoogleShotDir;
    bool bDemoSkipCityTraffic=true;  // Demo tab: build large cities (> 300 core roads) without the traffic simulation; saved in GameUserSettings
    bool bDemoDeghost=false;  // Demo tab: remove photographed vehicles from the core imagery (slower); saved in GameUserSettings
    // Scene builds from the Demo tab (Go to coordinates / Update scene here / Random location) unload the current scene
    // (memory and GPU free for the build) and show a full-screen loading view driven by the build's progress file.
    void ClearSceneContent();
    void UnloadSceneForBuild();
    bool RestorePreviousScene();
    void TickExploreBuild(float DeltaSeconds);
    void CreateBuildOverlay();
    void PollExploreStatus();
    TSharedPtr<class SWidget> BuildOverlay;
    bool bSceneUnloaded=false,bExploreFailed=false,bExploreLastRandom=false,bExploreLastRestore=false;
    FString ExplorePreviousScene,ExploreFailMessage,ExploreStage;
    double ExploreProgress=0,ExploreRemainingS=-1,ExploreTargetLat=0,ExploreTargetLon=0,ExploreTargetRadiusM=0,ExplorePollElapsed=0;
    int32 ExploreStep=0,ExploreSteps=0;
    FTransform ExplorePreviousCamera;
    void CancelExplore();
    void CompleteExplorePreparation(int32 ExitCode);
    double FlySpeedMps=25,ExploreCameraAbsZCm=0,ExploreStartedS=0;
    float FlyLookDegPerCount=1.8f;   // ~0.13 deg per mouse pixel at the default MouseX scale
    FVector FlyVelocity=FVector::ZeroVector;
    FRotator ExploreCameraRotation=FRotator::ZeroRotator;
    bool bFlyTickOrdered=false,bPreparingExplore=false,bExploreRestoreCamera=false;
    TSharedPtr<class SWidget> ExploreOverlay;
    void TickExploreSelfTest(float DeltaSeconds);
    struct FExploreSelfTest{int32 Next=0,Step=0,MousePx=0;double Time=0,Yaw0=0,PrevDt=0;bool bSampling=false;FVector Start=FVector::ZeroVector,LastPos=FVector::ZeroVector;TArray<double> Speeds;} ExploreTest;
    void TickSceneSwitchTest(float DeltaSeconds);
    TArray<TSharedPtr<FJsonValue>> SceneSwitchCases;
    int32 SceneSwitchIndex=0,SceneSwitchFrames=0;
    double SceneSwitchElapsed=0;
    bool bSceneSwitchTest=false;
    bool bSceneSwitchCaptured=false;
    FString SceneSwitchRunId;
    void ApplyEnvironment(bool bReadDate = true);
    bool ApplyCameraSettings();
    void ApplyPreviewExposure();
    bool bDemoAutoExposure=true;
    double LastSunAltitudeDeg=45;
    void UpdateNightSky(const truthsky::State& Sky);
    UPROPERTY() TObjectPtr<UStaticMeshComponent> NightSkyMesh;
    UPROPERTY() TObjectPtr<class UMaterialInstanceDynamic> NightSkyMaterial;
    double SkyGlowMcd=0;
    bool bManualSkyGlow=false;
    TSharedPtr<SEditableTextBox> SkyGlowInput;
    void SyncLocationFields();
    bool LoadTrafficClip(const FString& ManifestPath);
    void PrepareTraffic(bool bRecord);
    // lanes_v1 prepared lane-level traffic (TruthLaneTraffic.cpp)
    bool LoadLaneTraffic(const TSharedPtr<FJsonObject>& Json);
    bool PrepareLaneTrafficRun(bool bRecord);
    bool PlaceLaneTrafficVehicles();
    void BuildLaneSignals();
    void UpdateLaneSignals(double TimeS);
    void SaveLaneTrafficProvenance(const TSharedRef<FJsonObject>& Manifest) const;
    bool bLaneTraffic=false;
    double LaneTrafficDurationS=0;
    TArray<FString> LaneTrafficModels;
    TSharedPtr<FJsonObject> LaneTrafficKey;
    TArray<FLaneSignalGroup> LaneSignalGroups;
    UPROPERTY() TArray<TObjectPtr<class UMaterialInstanceDynamic>> LaneSignalMaterials;
    int32 LaneSignalHeadCount=0;
    bool LoadFleetClip(const FString& ManifestPath);
    bool FleetMatches() const;
    void PrepareFleet(bool bRecord);
    void ParseAircraftWeatherCommandLine();
    FString AircraftWeatherPrepareArguments() const;
    bool FleetWindMatches() const;
    TSharedRef<SWidget> BuildAircraftWeatherControls();
    bool ApplyAircraftWeatherSettings();
    TSharedPtr<FJsonObject> AircraftWeatherManifest() const;
    bool PreserveAircraftWeather(const FString& Destination) const;
    bool PreserveFleetHistoryReuse(const FString& Destination) const;
    bool bAircraftWind=false;
    bool bAircraftWindRequested=false;
    double AircraftWindU10=0,AircraftWindFromDeg=270,AircraftWindRoughnessM=.0002;
    double AircraftTurbulenceRmsMps=2,AircraftWindWarmupS=20,AircraftMaxCrabDeg=50;
    int32 AircraftWindSeed=42;
    TSharedPtr<SEditableTextBox> AircraftWindSpeedInput,AircraftWindDirectionInput,AircraftWindRoughnessInput;
    TSharedPtr<SEditableTextBox> AircraftWindTurbulenceInput,AircraftWindSeedInput,AircraftWindWarmupInput,AircraftWindCrabInput;
    bool BuildFleet();
    void UpdateFleet(double TimeS);
    void UpdateFleetInspectionCamera();
    void SaveFleetInspectionAudit(const FString& Name=TEXT("fleet_inspection_capture.json")) const;
    int32 FleetInspectionIndex=INDEX_NONE;
    FVector FleetInspectionOffset=FVector::ZeroVector;
    void SampleFleet(double TimeS);
    bool SaveFleetRecording();
    void UpdateVesselWakes(double TimeS);
    bool SaveVesselWakeProvenance();
    void RecordVesselWakeSample(int32 ImageFrame,int32 Sample,double TimeS);
    TArray<TPair<FString,UMaterialInstanceDynamic*>> GetVesselWakeMaterials() const;
    bool bShipWakes=true,bVesselWakeStateValid=true,bLinearShipSeakeeping=false;
    bool bDatasetWakeResetTest=false;
    int32 WakeResetShipCount=0,WakeResetLargeShipCount=0;
    TArray<FString> VesselWakeIds;
    TArray<FLinearColor> VesselWakePoses,VesselWakeShapes;
    TUniquePtr<FArchive> VesselWakeSampleFile;
    // Kelvin ship-wave fields (-TTKelvinDir=<dir>: kelvin_<fleet id>.json + .bin, written by tools/ocean_mesh/wake_field.py):
    // the same height / slope grids the radar sea uses, bound to the spectral water material (height + slope), up to 4 ships.
    void LoadKelvinFields();
    bool bKelvinLoaded=false;
    UPROPERTY(Transient) TMap<FString,TObjectPtr<UTexture2D>> KelvinTextures;
    TMap<FString,FLinearColor> KelvinGrids;     // x0, y0, dx (ship frame metres)
    truthfleet::Clip FleetClip;
    truthmotor::Clip FleetMotorClip;
    TMap<FString,int32> FleetMotorTracks;
    TSharedPtr<FJsonObject> FleetManifest;
    TArray<FTruthFleetTarget> FleetTargets;
    TArray<TSharedPtr<FJsonValue>> FleetVisualAssignments;
    FString FleetVisualCatalogPath,FleetClipDirectory;
    TUniquePtr<FArchive> FleetPoseFile;
    FRandomStream FleetNoise;
    int32 ShipCount=0,LargeShipCount=0,AircraftCount=0;
    FString BoatModelId=TEXT("Workboat"),LargeShipModelId=TEXT("CargoShip"),AircraftModelId=TEXT("Aircraft");
    // Empty uses the homogeneous UI roles; otherwise schema3 preserves this
    // exact request order, including intentional repeated model instances.
    TArray<FString> ShipFleetModelIds;
    TArray<TSharedPtr<FString>> BoatModelOptions,LargeShipModelOptions,AircraftModelOptions;
    TMap<FString,FString> FleetModelLabels;
    FString AircraftPaint=TEXT("Source");
    TArray<TSharedPtr<FString>> AircraftPaintOptions;
    TMap<FString,FString> AircraftPaintLabels;
    TSet<FString> AircraftPaintModels;
    bool bPreparingFleet=false;
    TSharedPtr<SEditableTextBox> ShipInput,LargeShipInput,AircraftInput;
    UStaticMeshComponent* Box(const FVector& Position, const FVector& Size, const FLinearColor& Color);
    void Road(const FTruthRoute& Route);
    bool BuildPedestrianSurfaces();
    bool SavePedestrianSurfaces(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest) const;
    bool BuildRoadSurfaces();
    void Building(const TSharedPtr<FJsonObject>& Object, FRandomStream& Rng);
    bool BuildFacadeWalls(const TSharedPtr<FJsonObject>& Object,const TArray<FVector>& Points,const TArray<double>& Heights,class UProceduralMeshComponent* Mesh);
    void AddFacadeModule(const FString& Kind,const FVector& Position,const FQuat& Rotation,const FVector& Scale);
    void FinishFacadeInstances();
    void SaveBuildingVisualAudit() const;
    UPROPERTY() TMap<FString,TObjectPtr<class UHierarchicalInstancedStaticMeshComponent>> FacadeInstances;
    UPROPERTY() TMap<FString,TObjectPtr<class UProceduralMeshComponent>> FacadeMeshes;
    void BuildTerrain();
    bool BuildLakeWetness();
    void ApplyLakeWetness(class UMaterialInstanceDynamic* Material) const;
    void ApplyNativeLakeWetness(class ALandscapeProxy* Landscape) const;
    bool BuildSurroundings();
    bool BuildDistantHorizon();
    bool BuildContextFeatures();
    bool BuildFarBlocks(); // optional far city ring beyond the collar (TruthFarBlocks.cpp)
    bool bSurroundingsValid=true;
    TArray<class UProceduralMeshComponent*> ContextWaterMeshes;
    UPROPERTY() TObjectPtr<class UMaterialInstanceDynamic> ContextWaterMaterial;
    UPROPERTY() TObjectPtr<class UTexture2D> ContextImageryTexture;
    double ContextWaterBaseM=0;
    void BuildWater();
    void UpdateWater(double TimeS);
    void LoadTides();
    void PrepareTides();
    void CompleteTidePreparation(int32 ExitCode);
    FString TideStatus() const;
    TSharedPtr<FJsonObject> WaterLevelManifest() const;
    double ReadWaterLevelM() const;
    bool TideCoverage(double Duration) const;
    TSharedPtr<FTruthWallAppearance> BuildingWallAppearance;
    TSharedPtr<FTruthRoofSurface> BuildingRoofSurface;
    TSharedPtr<FTruthUrbanTreeSway> UrbanTreeSwayState;
    void BuildVegetation();
    void PrepareSwayTreeGroup(class UHierarchicalInstancedStaticMeshComponent* Group);
    bool BuildShrubs();
    bool BuildUnderstory();
    bool BuildDeadwood();
    void SaveDeadwoodAudit() const;
    TArray<TSharedPtr<FJsonValue>> DeadwoodAudit;
    void UpdateShrubs(double TimeS);
    void SaveShrubAudit() const;
    UPROPERTY() TArray<TObjectPtr<UMaterialInstanceDynamic>> ShrubMaterials;
    UPROPERTY() TArray<TObjectPtr<UMaterialInstanceDynamic>> WetlandTreeMaterials;
    TSharedPtr<FJsonObject> ShrubProvenance;
    TArray<TSharedPtr<FJsonValue>> ShrubAudit;
    TSharedPtr<FJsonObject> UnderstoryProvenance;
    TArray<TSharedPtr<FJsonValue>> UnderstoryAudit;
    struct FUnderstoryCandidate {
        FTransform Transform;
        FString Id,Surface;
        float Phase=0,HeightCm=0,AnchorCm=0,EmbedM=0;
        int32 Group=0;
    };
    TArray<FUnderstoryCandidate> UnderstoryCandidates;
    TArray<int32> UnderstoryActiveIndices;
    UPROPERTY() TArray<TObjectPtr<class UHierarchicalInstancedStaticMeshComponent>> UnderstoryGroups;
    TMap<FIntPoint,TArray<int32>> UnderstoryCells;
    FIntPoint UnderstorySelection=FIntPoint(MAX_int32,MAX_int32);
    void UpdateUnderstory();
    TArray<TSharedPtr<FJsonValue>> UnderstoryRenderAudit() const;
    TSharedPtr<struct FUnderstoryV2State> UnderstoryV2;   // TruthUnderstoryV2.cpp (scene key understory_v2)
    bool BuildUnderstoryV2();
    void UpdateUnderstoryV2();
    double ShrubTimeS=0,ShrubPreviousTimeS=0,ShrubLastSubmittedTimeS=0,FixedShrubTimeS=-1;
    bool bShrubWindEnabled=true;
    bool BuildNativeWindVegetation(const TArray<TSharedPtr<FJsonValue>>& Instances);
    void UpdateNativeWind(double TimeS);
    void BuildRocks();
    void BuildCropScatter();
    void UpdateCropScatterStreaming();   // grass extension v1: register the scatter tile-tiers within cull range of the render camera
    TSharedPtr<FTruthCropStream> CropStream;
    void BuildCanopyTrees(); // TruthCanopyTrees.cpp (scene key canopy_trees_v1)
    TSharedPtr<FJsonObject> CanopyTreesManifest;
    bool BuildOutcrops();
    void SaveShoreOutcropAudit(const FString& Name) const;
    void BuildRenderedTerrainGrid();
    void RecordTreeRoot(const FString& Id,const FVector& Location,double Scale,double MeshMinimumZ,const FString& MeshPath=FString());
    void SaveTreeRootAudit() const;
    TArray<TSharedPtr<FJsonValue>> TreeRootAudit;
    TSharedPtr<FJsonObject> VegetationProvenance;
    TSharedPtr<FJsonObject> ContextVegetationProvenance;
    TArray<TSharedPtr<FJsonValue>> ContextTreeRootAudit;
    void BuildGrass();
    bool BuildForestGrass();
    void UpdateForestGrass(double TimeS);
    void SaveForestGrassAudit(const FString& Name) const;
    void SetGrassRange(double Metres);
    void ApplyGrassRange(double Metres);
    bool BuildGrassAppearance();
    bool BuildGrassForms();
    int GrassFormAt(double East,double North) const;
    UPROPERTY() TObjectPtr<UTexture2D> GrassAppearanceTexture;
    void UpdateGrass(double TimeS);
    void TickGrassSweep();
    void SaveGrassSweepAudit() const;
    int32 GrassSweepFrame=0,GrassSweepStep=-1;
    FVector GrassSweepOrigin=FVector::ZeroVector;
    void SaveGrassAudit(const FString& Name) const;
    void BuildStreetLights();
    void BuildUtilities();
    void UpdateStreetLights(double SunAltitudeDeg);
    double TerrainHeight(double EastCm,double SouthCm) const;
    double RenderedTerrainHeight(double EastCm,double SouthCm) const;
    bool bNativeTerrainActive=false;
    TSharedPtr<FJsonObject> PedestrianSurfaceProof;
    TArray<uint8> PedestrianSurfacePayload,PedestrianSurfaceParent,PedestrianSurfaceSource,PedestrianSurfaceExclusions;
    bool bGroundSurfaceAwareMacro=false;
    bool bForestFloorActive=false;
    FVector PositionAt(const FTruthRoute& Route, double Distance, FVector& Direction) const;
    TArray<FTruthRoute> Routes;
    std::vector<truthtraffic::Path> TrafficPaths;
    std::vector<double> TrafficLaneWidths;
    std::vector<truthtraffic::Vehicle> TrafficVehicles;
    std::vector<truthtraffic::Vehicle> TrafficStepScratch,VisualTrafficScratch,VisualStepScratch;
    truthcontact::RoadSurface ContactRoad;
    std::vector<truthcontact::BodyProfile> BodyProfiles;
    TArray<FTruthTarget> Targets;
    truthclip::Clip TrafficClip;
    TSharedPtr<FJsonObject> TrafficManifest;
    FString TrafficManifestPath, LoadedScenePath;
    bool bConnectedTraffic=false, bPreparingTraffic=false, bPendingRecord=false;
    double ClipDurationS=0;
    TArray<TSharedPtr<FJsonValue>> Buildings;
    TSharedPtr<FJsonObject> TerrainData;
    UPROPERTY() TArray<TObjectPtr<UActorComponent>> SceneComponents;
    UPROPERTY() TObjectPtr<UMaterialInterface> BaseMaterial;
    UPROPERTY() TObjectPtr<UMaterialInterface> FacadeMaterial;
    UPROPERTY() TObjectPtr<class UMaterialInstanceDynamic> StreetLensMaterial;
    TArray<class USpotLightComponent*> StreetLights;
    UPROPERTY() TArray<TObjectPtr<class UMaterialInstanceDynamic>> NightRoomMaterials;
    TArray<double> StreetLightLumens;
    bool bStreetLightsEnabled=true;
    UPROPERTY() TObjectPtr<class UMaterialInstanceDynamic> RuntimeWaterMaterial;
    UPROPERTY() TArray<TObjectPtr<class UMaterialInstanceDynamic>> InlandWaterMaterials;
    UPROPERTY() TArray<TObjectPtr<class UMaterialInstanceDynamic>> WetlandWaterMaterials;
    TSharedPtr<FJsonObject> WetlandWaterProvenance;
    bool BuildWetlandWater();
    void ApplyWetlandWind();
    void BuildInlandWater();
    void ApplyLakeWind();
    void ResetLakeDetail();
    void UpdateLakeDetail(bool Force=false);
    void UploadLakeMesh(int32 Index,const truthlake::Mesh& Data);
    void SaveLakeAudit(const FString& Name) const;
    void TickLakeDetailSweep();
    int32 LakeSweepStep=-1,LakeSweepFrames=0;
    FVector LakeSweepOrigin=FVector::ZeroVector;
    TSharedPtr<FJsonObject> LakeDetailManifest() const;
    UPROPERTY() TArray<TObjectPtr<class UProceduralMeshComponent>> LakeMeshes;
    std::vector<std::shared_ptr<const truthlake::Mesh>> LakeSources;
    std::vector<truthlake::Mesh> LakeBuilt;
    TFuture<std::vector<truthlake::Mesh>> LakeDetailJob;
    std::shared_ptr<std::atomic_bool> LakeDetailCancel;
    FVector LakeDetailCamera=FVector::ZeroVector,LakePendingCamera=FVector::ZeroVector;
    bool bLakeDetailReady=false;
    void ResetCoastalDetail();
    void UpdateCoastalDetail(bool Force=false);
    void UploadCoastalDetail(const truthlake::Mesh& Data);
    TSharedPtr<FJsonObject> CoastalDetailManifest() const;
    bool SaveCoastalGeometry();
    bool StampCoastalSpacing(class UProceduralMeshComponent* Mesh);
    bool EncodeCoastalSpacing(double Actual,double& Encoded) const;
    bool IsCoastalSpacingReady(const FString& MaterialId) const;
    bool BuildCoastalRefineOptions(const FVector& Camera,truthlake::RefineOptions& Options);
    std::shared_ptr<const truthlake::Mesh> CoastalSource;
    truthlake::Mesh CoastalBuilt;
    truthlake::RefineOptions CoastalRefineOptions;
    int32 CoastalExtraTriangleBudget=1500000,CoastalContactSamples=0;
    double CoastalContactScale=1,CoastalBuildSeconds=0;
    double CoastalInterpolationPaddingMax=0;
    FString CoastalFleetBinaryHash;
    bool bCoastalDetailInvalid=false,bCoastalCoreSpacingReady=false;
    TSet<TWeakObjectPtr<class UProceduralMeshComponent>> CoastalSpacingStamped;
    TFuture<truthlake::Mesh> CoastalDetailJob;
    std::shared_ptr<std::atomic_bool> CoastalDetailCancel;
    FVector CoastalDetailCamera=FVector::ZeroVector,CoastalPendingCamera=FVector::ZeroVector;
    bool bCoastalDetailReady=false;
    double LakeWindSpeed=3,LakeWindFromDeg=270;
    double LakeTimeS=0,LakePreviousTimeS=0,LakeLastSubmittedS=0,FixedLakeTimeS=-1;
    int32 DatasetRepeatRemaining=1;
    // dataset sessions v1 (TruthDatasetSession.cpp): several clips of one loaded scene per process (-TTDatasetSession=)
    bool AdvanceDatasetSession(bool bClipSucceeded);
    bool ApplyDatasetSessionClip();
    void AnnotateDatasetSession();
    double DatasetRecordAdvance(double DeltaSeconds) const;
    TSharedPtr<SEditableTextBox> LakeWindInput,LakeWindDirectionInput;
    TArray<TSharedPtr<FJsonValue>> LakeWaveAudit;
    UPROPERTY() TObjectPtr<class UProceduralMeshComponent> RuntimeWaterMesh;
    UPROPERTY() TObjectPtr<class UMaterialInstanceDynamic> RuntimeGroundMaterial;
    TArray<truthurban::Binding> UrbanPavingBindings;
    TSharedPtr<FJsonObject> GroundClassManifest;
    UPROPERTY() TObjectPtr<class UMaterialInstanceDynamic> GroundClassMaterial;
    bool SaveUrbanPavingProvenance();
    TSharedPtr<FTruthGroundAppearance> GroundAlbedoState;
    bool SaveGroundAlbedoProvenance();
    UPROPERTY() TObjectPtr<class UTexture2D> LakeWetnessTexture;
    FLinearColor LakeWetnessOrigin,LakeWetnessSize,LakeWetnessDimensions;
    bool bLakeWetFilm=false;
    UPROPERTY() TObjectPtr<class UMaterialInstanceDynamic> ContextSeabedMaterial;
    UPROPERTY() TObjectPtr<class UTexture2D> GroundImageryTexture;
    UPROPERTY() TObjectPtr<class ALandscapeProxy> NativeGroundLandscape;
    float LastGroundWaterZ=MAX_flt;
    UPROPERTY() TObjectPtr<class UWaterBodyOceanComponent> NativeOcean;
    FVector NativeOceanOriginalLocation;
    float NativeOceanOriginalOffset=0;
    double WaterOriginM=0,WaterBaseM=0,AppliedWaterLevelM=0;
    bool bTidesEnabled=false,bTideCovered=false,bPreparingTides=false;
    truthtide::Curve TideSamples;
    FString TideError;
    TUniquePtr<FArchive> WaterLevelFile;
    double WaterTimeS = 0;
    bool bCoastalMacroSlopesOff=false,bCoastalOpticalAudit=false;
    bool bSpectralOcean=false,bSpectralOceanInvalid=false;
    int32 OceanGrid=128,OceanSeed=42;
    double OceanWindU10=5,OceanFetchM=20000,OceanWindFromDeg=270;
    double OceanFoamStrength=1,OceanFoamThreshold=.22,OceanMicroDetail=1;
    double OceanWaterDarkening=1,OceanBreakerStrength=0;
    // Optical sea look from the 10 m wind when not set explicitly: whitecap/foam, breaker/spray and capillary detail grow with
    // wind (a gale with the calm-sea defaults read as moderate chop: breakers off, foam threshold fixed). TruthOceanControls.cpp.
    static void OceanWindLook(double WindU10,double& Foam,double& Threshold,double& Micro,double& Breakers);
    bool bOceanSpectralRequested=false;
    TSharedPtr<SEditableTextBox> OceanWindInput,OceanDirectionInput,OceanFetchInput,OceanGridInput,OceanSeedInput;
    TSharedPtr<SEditableTextBox> OceanFoamStrengthInput,OceanFoamThresholdInput,OceanMicroDetailInput;
    TSharedPtr<SEditableTextBox> OceanDarkeningInput,OceanBreakersInput;
    bool ApplyOceanSettings();
    bool SelectOceanPreset(int32 Preset);
    bool RunOceanControlsAudit();
    void SyncOceanFields();
    TSharedPtr<FJsonObject> OceanSettingsManifest() const;
    UPROPERTY() TObjectPtr<class UTruthOceanField> SpectralOceanField;
    UPROPERTY() TObjectPtr<class ATruthOceanBreakers> OceanBreakerEffects;
    bool bOceanBreakerInvalid=false;
    bool HasSpectralCoast() const;
    void UpdateSpectralOcean(double TimeS);
    void UpdateOceanBreakers(double TimeS);
    bool SaveOceanBreakerProvenance(const TSharedPtr<FJsonObject>& OceanProof);
    void RecordOceanBreakerSample(int32 ImageFrame,int32 Sample,double TimeS);
    bool SaveSpectralOceanProvenance();
    void RecordSpectralOceanSample(int32 ImageFrame,int32 Sample,double TimeS);
    TArray<TPair<FString,UMaterialInstanceDynamic*>> GetCoastalWaterMaterials() const;
    bool SaveCoastalOpticalProvenance();
    void RecordCoastalOpticalSample(int32 ImageFrame,int32 Sample,double TimeS);
    bool bNativeWindActive=false;
    double TreeWindTimeS=0,TreeWindPreviousTimeS=0,TreeWindLastSubmittedTimeS=0,FixedTreeWindTimeS=-1;
    float TreeWindStrength=15;
    int32 NativeWindTreeCount=0;
    TSharedPtr<FJsonObject> NativeWindProvenance;
    UPROPERTY() TObjectPtr<class UTexture> NativeWindTexture;
    UPROPERTY() TObjectPtr<class UHierarchicalInstancedStaticMeshComponent> PrimaryGrassInstances;
    UPROPERTY() TArray<TObjectPtr<class UHierarchicalInstancedStaticMeshComponent>> GrassBatches;
    TArray<TArray<FIntPoint>> GrassBatchCells;
    TArray<uint8> GrassForms;
    int32 GrassFormsWidth=0,GrassFormsHeight=0;
    TSharedPtr<FJsonObject> GrassFormsProvenance;
    UPROPERTY() TObjectPtr<class UMaterialInstanceDynamic> GrassMaterial;
    UPROPERTY() TObjectPtr<class UTexture2D> GrassHeightTexture;
    UPROPERTY() TObjectPtr<class UTexture2D> GrassMaskTexture;
    TArray<FTruthForestGrassField> ForestGrassFields;
    UPROPERTY() TArray<TObjectPtr<UObject>> ForestGrassResources;
    TSharedPtr<FJsonObject> ForestGrassProvenance;
    double ForestGrassTimeS=0,ForestGrassPreviousTimeS=0,ForestGrassLastSubmittedS=0;
    TArray<float> GrassHeightGrid;
    int32 GrassTerrainWidth=0,GrassTerrainHeight=0;
    double GrassTerrainWest=0,GrassTerrainEast=0,GrassTerrainNorth=0,GrassTerrainSouth=0;
    TArray<uint8> GrassMask;
    TSharedPtr<FJsonObject> GrassCoverageProvenance;
    int32 GrassMaskWidth=0,GrassMaskHeight=0;
    double GrassWest=0,GrassEast=0,GrassNorth=0,GrassSouth=0;
    double GrassTimeS=0,GrassPreviousTimeS=0,FixedGrassTimeS=-1;
    double GrassCullEndM=64,GrassSelectionRadiusM=70;
    bool bGrassRangeInitialized=false;
    FIntPoint GrassSelection=FIntPoint(MAX_int32,MAX_int32);
    bool bGrassEnabled=true,bGrassWindEnabled=true;
    TSharedPtr<class SWidget> Panel;
    TSharedPtr<SEditableTextBox> SceneInput, CountInput, DurationInput, NoiseInput, SeedInput;
    TSharedPtr<SEditableTextBox> LatitudeInput, LongitudeInput, RadiusInput, ContextRadiusInput, HorizonRadiusInput, FeatureRadiusInput, TreeSpacingInput;
    TSharedPtr<SEditableTextBox> DateInput, ExposureInput, ApertureInput, FocalInput, FocusInput, IsoInput;
    bool bDatasetMode = false, bFlyCamera = false, bRecording = false;
    bool bEnvironmentApplied = false;
    bool bEndingPlay=false;
    int32 WeatherMode = 0;
    FDateTime EnvironmentUtc = FDateTime(2026, 6, 21, 19, 0);
    UPROPERTY() TObjectPtr<class ADirectionalLight> MoonLight;
    TSharedPtr<FJsonObject> EnvironmentManifest;
    bool ApplyClouds(double OriginAltM,double PlanetRadiusKm);
    void UpdateClouds(double TimeS);
    bool SaveCloudProvenance();
    void RecordCloudSample(int32 ImageFrame,int32 Sample,double TimeS);
    TSharedPtr<FJsonObject> CloudSettingsManifest() const;
    bool ConfigureAtmosphereDataset(bool Enable);
    bool bAtmosphereDatasetConfigured=false;
    TMap<FString,FString> AtmosphereConsoleSavedValues,AtmosphereConsoleOverrides;
    TMap<FString,uint32> AtmosphereConsoleSavedPriorities,AtmosphereConsoleOwnedPriorities;
    UPROPERTY() TObjectPtr<class UVolumetricCloudComponent> CloudComponent;
    UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> CloudMaterial;
    bool bCloudsInvalid=false;
    int32 CloudPreset=0,CloudQuality=1,CloudSeed=42,CloudModel=1; // CloudModel: 1 accepted V1 density, 2 density V2
    double CloudCoverage=.45,CloudBaseM=1500,CloudThicknessM=2500,CloudExtinctionPerM=.02;
    double CloudWindMps=10,CloudWindFromDeg=270,CloudOriginAltitudeM=0,CloudPlanetRadiusKm=6371,CloudLastTimeS=0;
    double CloudCirrusCoverage=.15,CloudCirrusBaseM=8000,CloudCirrusThicknessM=1200;
    TUniquePtr<FArchive> CloudSampleFile;
    bool ApplyFogSettings(bool Enabled,double OpticalRangeM,double ReferenceAltitudeASLM,double ScaleHeightM,double Albedo,double PhaseG,double ViewDistanceM);
    bool UpdateFogEnvironment();
    bool UpdateFogSolarLighting();
    TMap<TWeakObjectPtr<class UDirectionalLightComponent>,FVector2f> FogSolarSavedFadeControls;
    bool SaveFogProvenance();
    bool RunFogOpticalProbe();
    bool RunFogSolarProbe();
    TSharedPtr<FJsonObject> FogSettingsManifest() const;
    bool bFogEnabled=true,bFogInvalid=false;
    bool bFogOpticalProbePending=false;
    bool bFogSolarProbePending=false;
    int32 FogProbeWarmupFrames=0;
    double FogOpticalRangeM=30000,FogReferenceAltitudeASLM=0,FogScaleHeightM=1000,FogAlbedo=.96,FogPhaseG=.2,FogViewDistanceM=2000;
    void AddAtmosphereControls(TSharedRef<class SVerticalBox> Parent);
    void SyncAtmosphereFields();
    void SyncCloudFields();
    void SyncFogFields();
    void SyncStormFields();
    bool ApplyStormControls();
    void UpdateStormEffects(double TimeS);
    bool SaveStormProvenance();
    void RecordStormSample(int32 ImageFrame,int32 Sample,double TimeS);
    UPROPERTY() TObjectPtr<class ATruthStormEffects> StormEffects;
    bool bStormEnabled=false,bStormLightning=false,bStormPendingEnabled=false,bStormPendingLightning=false,bStormDirty=true,bStormInvalid=false;
    double StormRainAmount=.75,StormWindMps=18,StormWindFromDeg=270,StormLightningRateHz=.2;
    int32 StormSeed=42;
    TSharedPtr<SEditableTextBox> StormRainInput,StormWindInput,StormDirectionInput,StormRateInput,StormSeedInput;
    TUniquePtr<FArchive> StormSampleFile;
    // weather v1 (TruthWeather.cpp): wet/puddle/snow decals, falling snow, vehicle spray, interior-light activity, dust haze
    bool BuildWeather();
    void UpdateWeather(double TimeS);
    TSharedPtr<FJsonObject> WeatherManifest() const;
    UPROPERTY() TObjectPtr<class ATruthWeatherEffects> WeatherEffects;
    TSharedPtr<FJsonObject> WeatherConditions,WeatherMaskInfo;
    bool bWeatherInvalid=false;
    double WeatherInteriorLit=-1,WeatherDust=0;
    int32 WeatherBuriedComponents=0;
    void ResetAtmospherePreviewHistory();
    void SelectCloudPresetUI(int32 Preset);
    bool ApplyCloudControls();
    bool ApplyFogControls();
    int32 CloudPendingPreset=0,CloudPendingQuality=1;
    TSharedPtr<SEditableTextBox> CloudCoverageInput,CloudBaseInput,CloudThicknessInput,CloudExtinctionInput,CloudWindInput,CloudDirectionInput,CloudSeedInput;
    TSharedPtr<SEditableTextBox> CirrusCoverageInput,CirrusBaseInput,CirrusThicknessInput;
    TSharedPtr<SEditableTextBox> FogRangeInput,FogReferenceInput,FogHeightInput,FogAlbedoInput,FogPhaseInput,FogDistanceInput;
    bool bFogPendingEnabled=true;
    double CameraIso = 200;
    double ExposureS = .002, Aperture = 8, FocalMm = 23.4580567, FocusM = 500;
    FProcHandle PreparationProcess;
    FString PreparedScenePath;
    FString PreparationStatusPath, LastPreparationMessage;
    double PreparationPollElapsed = 0;
    bool bPreparing = false;
    bool bPrepareGeneratedLakebeds=true,bPrepareWetBanks=true;
    bool bPreparePedestrianSurfaces=false;
    bool bPrepareGroundAlbedo=false;
    bool bPrepareUrbanCanopy=false;
    bool bPrepareDetailedBuildings=true;
    TSharedPtr<STextBlock> StatusLabel;
    FString SceneName, RunDirectory, TrackBuffer;
    TUniquePtr<FArchive> TrackFile;
    TUniquePtr<FArchive> PoseFile;
    int64 ContactSamples=0, InvalidContactSamples=0;
    double MaxContactGapM=0, MaxWheelTravelM=0;
    TSharedPtr<FJsonObject> RunManifest;
    TSharedPtr<FJsonObject> LoadedScene;
    FString LoadedSceneText;
    double Latitude = 39.7392, Longitude = -104.9903;
    double RadiusM = 500, DurationS = 10, NoiseSigmaM = 1;
    int32 Seed = 42, Frame = 0, TargetCount = 16;
    bool bRunning = false, bAutoTest = false;
    bool bVisualTest = false;
    TArray<double> VisualFrameTimesMs;
    double VisualElapsed = 0;
    int32 VisualStage = 0;
    int32 VisualView = 1;
    UPROPERTY() TObjectPtr<class ACameraActor> OverviewCamera;
    double Accumulator = 0;
    FRandomStream NoiseRandom;
};
