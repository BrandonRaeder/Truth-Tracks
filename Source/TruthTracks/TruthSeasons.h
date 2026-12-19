// Original MIT. Seasons v1 (tools/seasons_v1.py, docs/SEASONS_V1.md): render-date phenology relative to the imagery date.
// -TTSeasons=<json> (written per run by tools/run_dataset_export.py) holds 365-day tables for one scene; everything here
// evaluates them at the render date. Without the flag nothing changes (MPC_SeasonsV1 defaults are identity).
#pragma once
#include "CoreMinimal.h"

class UWorld;

namespace truthseasons {
    bool Active();                                       // -TTSeasons file loaded and valid
    void Apply(UWorld* World,const FDateTime& Utc);      // MPC_SeasonsV1: tree foliage + GroundClassV3 vegetation classes
    float Factor(const TCHAR* Table,const FDateTime& Utc,float Default=1.f);   // table value at the date (fern, forb, ...)
    float FernEvergreenShare();
    float BroadleafLeafPresence(const FDateTime& Utc);   // 1 - deciduous broadleaf share x (1 - leaf presence): leafy share of broadleaf plants                          // share of ferns keeping green fronds through winter (1 without seasons)
    struct FScatter {bool bSkip=false;float Height=1.f;bool bTint=false;FLinearColor Tint=FLinearColor::White;};
    FScatter Scatter(const FString& Species,const FDateTime& Utc);   // crop_scatter_v1 group: crop stage / dormant grass
}
