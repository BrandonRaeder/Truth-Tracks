// MIT. Aerial / spaceborne cameras: VSM far-shadow culling off while the camera is high above the ground.
//
// UE 5.8 VSM implements the CSM "far shadow" rule (r.Shadow.Virtual.UseFarShadowCulling=1): a primitive whose view depth
// exceeds the directional light's dynamic shadow distance (DynamicShadowDistanceMovableLight, 200 m on the level sun)
// is dropped from the clipmap unless it is flagged bCastFarShadow (ShadowSetup.cpp TestPrimitiveFarCascadeConditions).
// The procedural building walls / shadow proxies, room shells and other non-Nanite casters carry no far flag, so from a
// drone or the ~3 km SkySat proxy camera every receiver is "far" and only the remaining casters (window frames / kit
// meshes around the facade openings) shadow the ground: tall-building shadows render as striped / dotted lattices.
// Eye-level views keep the engine rule (their near field is < 200 m and the rule bounds the far non-Nanite VSM
// marking load); above -TTAerialShadowAglM (default 60 m camera height above the ground below it, 0 = never) the
// rule is switched off by code priority, so explicit console / -ExecCmds overrides still win. Logged as
// TRUTHTRACKS_AERIAL_SHADOWS on every change.
#include "CoreMinimal.h"
#include "Engine/World.h"
#include "Engine/EngineTypes.h"
#include "GameFramework/PlayerController.h"
#include "Camera/PlayerCameraManager.h"
#include "CollisionQueryParams.h"
#include "HAL/IConsoleManager.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

namespace {
double ThresholdCm() {
    static double Value = -1;
    if (Value < 0) { double M = 60; FParse::Value(FCommandLine::Get(), TEXT("TTAerialShadowAglM="), M); Value = FMath::Clamp(M, 0., 100000.) * 100; }
    return Value;
}

struct FAerialShadowState { FVector Last = FVector(1e12); int32 Applied = -1; double AglCm = 0; };

void OnPostActorTick(UWorld* World, ELevelTick, float) {
    if (!World || !World->IsGameWorld() || ThresholdCm() <= 0) return;
    APlayerController* PC = World->GetFirstPlayerController();
    if (!PC || !PC->PlayerCameraManager) return;
    static TMap<TWeakObjectPtr<UWorld>, FAerialShadowState> States;
    FAerialShadowState& S = States.FindOrAdd(World);
    const FVector Camera = PC->PlayerCameraManager->GetCameraLocation();
    if (S.Applied >= 0 && FVector::DistSquared(Camera, S.Last) < 100. * 100.) return;   // re-evaluate after 1 m of motion
    S.Last = Camera;
    // height above the first static surface below (terrain, roof); no hit within 20 km: height above the scene origin
    FHitResult Hit;
    const bool bHit = World->LineTraceSingleByObjectType(Hit, Camera, Camera - FVector(0, 0, 2e6), FCollisionObjectQueryParams(ECC_WorldStatic), FCollisionQueryParams(TEXT("TruthAerialShadows"), true));
    S.AglCm = bHit ? Camera.Z - Hit.ImpactPoint.Z : Camera.Z;
    // hysteresis: on above the threshold, off again below 80 % of it
    const int32 Want = S.Applied == 0 ? (S.AglCm > ThresholdCm() * .8 ? 0 : 1) : (S.AglCm > ThresholdCm() ? 0 : 1);
    if (Want == S.Applied) return;
    IConsoleVariable* Var = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Virtual.UseFarShadowCulling"));
    if (!Var) return;
    const bool bOverridden = (Var->GetFlags() & ECVF_SetByMask) > ECVF_SetByCode;   // console / ExecCmds override wins
    if (!bOverridden && !(S.Applied < 0 && Want == 1)) Var->Set(Want, ECVF_SetByCode);   // first eye-level frame: leave the engine default untouched
    S.Applied = Want;
    UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_AERIAL_SHADOWS camera_agl_m=%.1f agl_source=%s threshold_m=%.0f far_shadow_culling=%d"),
           S.AglCm / 100, bHit ? TEXT("trace") : TEXT("origin"), ThresholdCm() / 100, Var->GetInt());
}

struct FRegister { FRegister() { FWorldDelegates::OnWorldPostActorTick.AddStatic(&OnPostActorTick); } } GRegisterAerialShadows;
}
