#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "TideCurve.h"

inline bool ParseTruthTides(const TSharedPtr<FJsonObject>& O,double Lat,double Lon,truthtide::Curve& Out,FString& Error) {
    Out.clear();
    auto Fail=[&](const TCHAR* Why){Error=Why;Out.clear();return false;};
    FString Status,Datum,Units,Zone;double Version=0,QLat=0,QLon=0,Interval=0;
    if(!O || !O->TryGetNumberField(TEXT("schema_version"),Version) || Version!=1 ||
       !O->TryGetStringField(TEXT("status"),Status) || !O->TryGetStringField(TEXT("datum"),Datum) || Datum!=TEXT("NAVD88") ||
       !O->TryGetStringField(TEXT("units"),Units) || Units!=TEXT("m") || !O->TryGetStringField(TEXT("time_zone"),Zone) || Zone!=TEXT("UTC") ||
       !O->TryGetNumberField(TEXT("query_latitude"),QLat) || !FMath::IsFinite(QLat) || FMath::Abs(QLat-Lat)>1.e-7 ||
       !O->TryGetNumberField(TEXT("query_longitude"),QLon) || !FMath::IsFinite(QLon) || FMath::Abs(QLon-Lon)>1.e-7)return Fail(TEXT("Invalid tide datum, units or query coordinates"));
    if(Status==TEXT("unavailable"))return true;
    const TSharedPtr<FJsonObject>* Station=nullptr;
    const TArray<TSharedPtr<FJsonValue>>* Samples=nullptr;FString Name,Id;double Distance=0;
    if(Status!=TEXT("ready") || !O->TryGetObjectField(TEXT("station"),Station) ||
       !(*Station)->TryGetStringField(TEXT("name"),Name) || Name.IsEmpty() || !(*Station)->TryGetStringField(TEXT("id"),Id) || Id.IsEmpty() ||
       !(*Station)->TryGetNumberField(TEXT("distance_m"),Distance) || !FMath::IsFinite(Distance) || Distance<0 || Distance>25000 ||
       !O->TryGetNumberField(TEXT("interval_s"),Interval) || Interval!=360 || !O->TryGetArrayField(TEXT("samples"),Samples) || Samples->Num()>2000)return Fail(TEXT("Invalid tide station or sample header"));
    for(const auto& V:*Samples) {
        const TArray<TSharedPtr<FJsonValue>>* P=nullptr;double T=0,H=0;
        if(!V->TryGetArray(P) || P->Num()!=2 || !(*P)[0]->TryGetNumber(T) || !(*P)[1]->TryGetNumber(H))return Fail(TEXT("Invalid tide sample"));
        Out.emplace_back(T,H);
    }
    if(!truthtide::valid(Out))return Fail(TEXT("Tide samples must be finite, bounded and spaced six minutes apart"));
    return true;
}
