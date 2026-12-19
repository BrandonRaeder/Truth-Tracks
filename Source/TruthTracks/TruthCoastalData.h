#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "Misc/SecureHash.h"

// New coastal domains must never silently reuse an older authored shoreline
// just because the scene name is unchanged. Legacy maps retain their old tag.
inline FName TruthCoastalTag(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* Coastal=nullptr;
    if(!Scene->TryGetObjectField(TEXT("coastal_surface"),Coastal))return NAME_None;
    FSHA1 Hash;
    auto Number=[&](double Value){Hash.Update(reinterpret_cast<const uint8*>(&Value),sizeof(Value));};
    Number(Scene->GetNumberField(TEXT("radius_m")));
    Number(Scene->GetObjectField(TEXT("coast"))->GetNumberField(TEXT("water_surface_local_m")));
    for(const auto& Ring:(*Coastal)->GetArrayField(TEXT("land_polygons"))) {
        Number(Ring->AsArray().Num());
        for(const auto& Point:Ring->AsArray())for(const auto& Value:Point->AsArray())Number(Value->AsNumber());
    }
    Hash.Final();uint8 Bytes[FSHA1::DigestSize];Hash.GetHash(Bytes);
    return FName(*(FString(TEXT("TruthCoast_"))+BytesToHex(Bytes,FSHA1::DigestSize)));
}
