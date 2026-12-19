#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "Misc/SecureHash.h"

// Input has passed scene validation. Source elevation is never modified.
inline TBitArray<> TruthInlandHoleNodes(const TSharedPtr<FJsonObject>& Scene) {
    const auto Terrain=Scene->GetObjectField(TEXT("terrain"));
    TBitArray<> Nodes(false,Terrain->GetIntegerField(TEXT("width"))*Terrain->GetIntegerField(TEXT("height")));
    const TSharedPtr<FJsonObject>* Inland=nullptr;
    if(Scene->TryGetObjectField(TEXT("inland_water"),Inland))for(const auto& Value:(*Inland)->GetObjectField(TEXT("terrain_node_holes"))->GetArrayField(TEXT("runs"))) {
        const auto& Run=Value->AsArray();const int32 Start=int32(Run[0]->AsNumber()),Count=int32(Run[1]->AsNumber());
        for(int32 I=Start;I<Start+Count;++I)Nodes[I]=true;
    }
    return Nodes;
}

inline FName TruthInlandTerrainTag(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* Inland=nullptr;
    if(!Scene->TryGetObjectField(TEXT("inland_water"),Inland))return NAME_None;
    FSHA1 Hash;const auto Holes=(*Inland)->GetObjectField(TEXT("terrain_node_holes"));
    if(Holes->GetArrayField(TEXT("runs")).IsEmpty())return NAME_None;
    for(const TCHAR* Key:{TEXT("width"),TEXT("height")}){const double Value=Holes->GetNumberField(Key);Hash.Update(reinterpret_cast<const uint8*>(&Value),sizeof(Value));}
    for(const auto& Run:Holes->GetArrayField(TEXT("runs")))for(const auto& Item:Run->AsArray()){const double Value=Item->AsNumber();Hash.Update(reinterpret_cast<const uint8*>(&Value),sizeof(Value));}
    Hash.Final();uint8 Bytes[FSHA1::DigestSize];Hash.GetHash(Bytes);
    return FName(*(FString(TEXT("TruthInlandHoles_"))+BytesToHex(Bytes,FSHA1::DigestSize)));
}
