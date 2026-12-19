// Original MIT. Floating building:part volumes (OSM Simple 3D Buildings): a part that starts above the ground with nothing
// beneath it (its outline was replaced by parts that only describe the top, e.g. a skyscraper crown whose tower body is not
// mapped as a part) is extended down to the ground natively instead of floating in the sky. Rule shared with
// tools/audit_floating_parts_v1.py: a volume with base > 0.5 m is supported when the footprint boxes of the volumes that
// reach up to its base (top >= base - 1 m, lower base) cover >= 50 % of its footprint box; eligible unsupported volumes
// are grounded. -TTFloatingParts or env TT_GROUND_PARTS=0 keeps the old behaviour.
#pragma once
#include "CoreMinimal.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/PlatformMisc.h"
#include "Dom/JsonObject.h"

namespace truthparts {
struct FVolume {FString Id;FBox2D Box=FBox2D(ForceInit);double Base=0,Top=0;bool bEligible=true;};

inline bool Enabled(){return !FParse::Param(FCommandLine::Get(),TEXT("TTFloatingParts"))&&FPlatformMisc::GetEnvironmentVariable(TEXT("TT_GROUND_PARTS"))!=TEXT("0");}

inline TSet<FString> Floating(const TArray<FVolume>& V) {
    TSet<FString> Out;if(!Enabled())return Out;
    for(int32 I=0;I<V.Num();++I) {
        const FVolume& A=V[I];if(!A.bEligible||A.Base<=.5||!A.Box.bIsValid)continue;
        const double Area=A.Box.GetArea();if(Area<=0)continue;double Covered=0;
        for(int32 J=0;J<V.Num()&&Covered<Area*.5;++J) {
            const FVolume& S=V[J];if(J==I||!S.Box.bIsValid||S.Base>=A.Base||S.Top<A.Base-1||!A.Box.Intersect(S.Box))continue;
            const FVector2D Lo(FMath::Max(A.Box.Min.X,S.Box.Min.X),FMath::Max(A.Box.Min.Y,S.Box.Min.Y)),Hi(FMath::Min(A.Box.Max.X,S.Box.Max.X),FMath::Min(A.Box.Max.Y,S.Box.Max.Y));
            if(Hi.X>Lo.X&&Hi.Y>Lo.Y)Covered+=(Hi.X-Lo.X)*(Hi.Y-Lo.Y);
        }
        if(Covered<Area*.5)Out.Add(A.Id);
    }
    return Out;
}

// Core massing parts (TruthSimulation.cpp) found floating for the current scene; read by BuildFacadeWalls (pedestal skirt).
inline TSet<FString>& CoreFloating(){static TSet<FString> S;return S;}

// massing_v1 parts of one core building (ENU metre footprints; part height_m is measured from its min_height). Light
// parts (roofs, canopies, bridges, balconies...) and parts starting below 3 m are never grounded.
inline void AddCoreParts(const TSharedPtr<FJsonObject>& Outline,const TSharedPtr<FJsonObject>& Massing,const TArray<TSharedPtr<FJsonValue>>& Parts) {
    if(!Enabled())return;
    auto BoxOf=[](const TSharedPtr<FJsonObject>& R){FBox2D Box(ForceInit);const TArray<TSharedPtr<FJsonValue>>* F=nullptr;
        if(R->TryGetArrayField(TEXT("footprint"),F))for(const auto& P:*F){const TArray<TSharedPtr<FJsonValue>>* X=nullptr;if(P->TryGetArray(X)&&X->Num()>=2)Box+=FVector2D((*X)[0]->AsNumber(),(*X)[1]->AsNumber());}
        return Box;};
    static const TSet<FString> Light={TEXT("roof"),TEXT("canopy"),TEXT("carport"),TEXT("bridge"),TEXT("balcony"),TEXT("gallery"),TEXT("veranda"),TEXT("porch"),TEXT("awning"),TEXT("corridor"),TEXT("passageway")};
    TArray<FVolume> Vols;bool bReplaced=false;Massing->TryGetBoolField(TEXT("replaces_outline"),bReplaced);
    if(!bReplaced){FVolume O;O.Id=TEXT("@outline");O.Box=BoxOf(Outline);Outline->TryGetNumberField(TEXT("height_m"),O.Top);O.bEligible=false;Vols.Add(O);}
    for(const auto& V:Parts){const TSharedPtr<FJsonObject>* P=nullptr;if(!V->TryGetObject(P))continue;FVolume Vol;if(!(*P)->TryGetStringField(TEXT("id"),Vol.Id))continue;
        Vol.Box=BoxOf(*P);const TSharedPtr<FJsonObject>* MP=nullptr;if((*P)->TryGetObjectField(TEXT("massing_part_v1"),MP))(*MP)->TryGetNumberField(TEXT("min_height_m"),Vol.Base);
        double H=0;(*P)->TryGetNumberField(TEXT("height_m"),H);Vol.Top=Vol.Base+H;FString Kind;const TSharedPtr<FJsonObject>* Tags=nullptr;
        if((*P)->TryGetObjectField(TEXT("tags"),Tags))(*Tags)->TryGetStringField(TEXT("building:part"),Kind);
        Vol.bEligible=Vol.Base>=3&&!Light.Contains(Kind.ToLower());Vols.Add(Vol);}
    CoreFloating().Append(Floating(Vols));
}
}
