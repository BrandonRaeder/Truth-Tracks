// Radar scatterer layer for the interactive demo: every scatterer the radar prototype's simulator keeps after its
// shadow / visibility pass, drawn in the scene frame and coloured by modelled sigma0 (RCS for discrete reflectors)
// with an on-screen legend. Demo tab button "Radar scatterers (Umbra)" (BuildPanelControls): loads
// <radar>/results/points/<scene>.ttrp, or computes it in the background from the scene's lidar scene pack
// (<radar>/code/make_scene_points.py, Umbra-like X-band VV geometry). -TTRadarPoints=<file>.ttrp loads a file at start.
// Keys while shown: R show/hide, T sigma0 / type colours, Y points only. <radar> = Saved/Runs/radar (-TTRadarRoot=).
// -TTRadarPointsPress presses the button once after the first scene load (tests).
// Nothing is created, read or launched before the button (or the switch) is used.
#pragma once
#include "CoreMinimal.h"
#include "HAL/PlatformProcess.h"
#include "Subsystems/WorldSubsystem.h"
#include "TruthRadarPoints.generated.h"

class UHierarchicalInstancedStaticMeshComponent;
class SWidget;

UCLASS()
class UTruthRadarPointsSubsystem : public UTickableWorldSubsystem {
    GENERATED_BODY()
public:
    virtual void OnWorldBeginPlay(UWorld& InWorld) override;
    virtual void Tick(float DeltaTime) override;
    virtual void Deinitialize() override;
    virtual TStatId GetStatId() const override { RETURN_QUICK_DECLARE_CYCLE_STAT(UTruthRadarPointsSubsystem, STATGROUP_Tickables); }
    // Demo panel controls (button + status line). ScenePath returns the loaded scene JSON path.
    static TSharedRef<SWidget> BuildPanelControls(UWorld* World, TFunction<FString()> ScenePath);
private:
    struct FPoint { FVector3f P; uint8 Kind; uint8 Strength; };
    TArray<FPoint> Points;
    float LoDb = -40.f, HiDb = 30.f;
    int32 ColourMode = 0;
    bool bVisible = true, bPointsOnly = false, bActive = false;
    TArray<TWeakObjectPtr<AActor>> HiddenByUs;
    UPROPERTY() TObjectPtr<AActor> Holder;
    UPROPERTY() TArray<TObjectPtr<UHierarchicalInstancedStaticMeshComponent>> Bins;
    TSharedPtr<SWidget> Legend;
    TFunction<FString()> ScenePathFn;
    FString ActiveScene, Status, PendingPoints, PendingLog;
    FProcHandle Proc;
    TMap<FString, FString> PackCache;   // scene path -> lidar scene pack dir ("" = none)
    bool Load(const FString& Path);
    void Show(const FString& Path);
    void Hide();
    void Toggle();
    void Rebuild();
    void ShowHelp();
    void RemoveLegend();
    void SetPointsOnly(bool bOn);
    FString FindPack(const FString& ScenePath);
    bool Computing() const { return Proc.IsValid(); }
    // Unreal-scene path: ortho top-down captures of the loaded scene -> <radar>/results/ue_packs/<scene>/capture,
    // then make_ue_points.py builds an rfecho pack from it and the scatterers for the current camera geometry.
    bool CaptureScene(const FString& Dir, FString& Err);
    void ComputeFromCamera();
    bool CameraGeometry(double& LookAzDeg, double& GrazeDeg, bool& bClamped, FVector& Aim) const;
    FString GeometryText;   // shown with the legend
};
