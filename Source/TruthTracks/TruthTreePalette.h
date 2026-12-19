#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
class UStaticMesh;

// Shared static-tree shape policy. Heights and functional types come from the
// prepared scene; fitting a mesh does not infer a measured species or age.
struct FTruthTreePalette {
    TArray<UStaticMesh*> Meshes;
    TArray<double> GeometryHeightsCm,GeometryMinimumZCm;
    FString GeometryCatalogSha256;
    FString OpenPineCatalogSha256;
    double NativeHeight(int32 Index) const {return GeometryHeightsCm[Index];}
    double NativeMinimumZ(int32 Index) const {return GeometryMinimumZCm[Index];}
    bool bLegacy=false;
    bool bHasWarm=false;
    int32 WetlandStart=INDEX_NONE;
    int32 OpenPineIndex=INDEX_NONE;
    // Biome species meshes assigned per instance by tools/assign_biome_trees_v1.py (field mesh_v1).
    TMap<FString,int32> BiomeMeshIndex;
    int32 BiomeStart=INDEX_NONE;
    bool IsBiomeIndex(int32 Index) const {return BiomeStart!=INDEX_NONE&&Index>=BiomeStart;}
    bool Initialize(const TArray<TSharedPtr<FJsonValue>>& Trees,bool Legacy,bool LegacyWarm,bool Context=false);
    int32 Select(const TSharedPtr<FJsonObject>& Tree) const;
    static bool SupportsWarm(const TSharedPtr<FJsonObject>& Tree);
    static bool SupportsWetland(const TSharedPtr<FJsonObject>& Tree);
    static bool SupportsOpenPine(const TSharedPtr<FJsonObject>& Tree);
    static void AppendCompiledProof(class UStaticMesh* Mesh,const TSharedRef<FJsonObject>& Record);
    bool IsWetlandIndex(int32 Index) const {return WetlandStart!=INDEX_NONE&&Index>=WetlandStart&&Index<WetlandStart+3;}
    bool IsSwayIndex(int32 Index) const {return IsWetlandIndex(Index)||Index==OpenPineIndex;}
};
