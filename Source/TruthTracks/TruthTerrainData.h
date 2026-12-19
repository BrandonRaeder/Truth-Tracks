#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "Misc/SecureHash.h"

// Work on a derived copy. The loaded source scene and exported source DEM stay
// unchanged. Native authoring and runtime terrain consume the same overrides.
inline TSharedPtr<FJsonObject> TruthRenderTerrain(const TSharedPtr<FJsonObject>& Scene) {
    const auto Source=Scene->GetObjectField(TEXT("terrain"));
    auto Terrain=MakeShared<FJsonObject>(*Source);
    auto Samples=Source->GetArrayField(TEXT("heights_m"));
    for(const TCHAR* LayerName:{TEXT("terrain_bathymetry"),TEXT("inland_bathymetry"),TEXT("terrain_grading")}) {
        const TSharedPtr<FJsonObject>* Layer=nullptr;
        if(!Scene->TryGetObjectField(LayerName,Layer))continue;
        for(const auto& Value:(*Layer)->GetArrayField(TEXT("vertex_overrides"))) {
            const auto& Pair=Value->AsArray();Samples[int32(Pair[0]->AsNumber())]=MakeShared<FJsonValueNumber>(Pair[1]->AsNumber());
        }
    }
    Terrain->SetArrayField(TEXT("heights_m"),Samples);
    return Terrain;
}

inline FName TruthTerrainTag(const TSharedPtr<FJsonObject>& Terrain) {
    FSHA1 Hash;
    for(const TCHAR* Key:{TEXT("width"),TEXT("height"),TEXT("west_m"),TEXT("east_m"),TEXT("south_m"),TEXT("north_m")}){
        const double Value=Terrain->GetNumberField(Key);Hash.Update(reinterpret_cast<const uint8*>(&Value),sizeof(Value));
    }
    for(const auto& Sample:Terrain->GetArrayField(TEXT("heights_m"))){const double Value=Sample->AsNumber();Hash.Update(reinterpret_cast<const uint8*>(&Value),sizeof(Value));}
    Hash.Final();uint8 Bytes[FSHA1::DigestSize];Hash.GetHash(Bytes);
    return FName(*(FString(TEXT("TruthTerrain_"))+BytesToHex(Bytes,FSHA1::DigestSize)));
}
