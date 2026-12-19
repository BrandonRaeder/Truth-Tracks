#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "TruthAuthoringLibrary.generated.h"

UCLASS()
class TRUTHTRACKSEDITORTOOLS_API UTruthAuthoringLibrary : public UBlueprintFunctionLibrary {
    GENERATED_BODY()
public:
    /** Wait for asset/shader compilation and rendering before diagnostic GPU reads. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static void FinishAuthoringCompilation();
    /** Read one protected property from an installed cloud graph-owned object; JSON only. */
    UFUNCTION(BlueprintPure,Category="TruthTracks|Authoring")
    static FString ReadCloudGraphPropertyJson(UObject* GraphOwner,UObject* Subject,FName PropertyName);
    /** Read the hidden PDO input without modifying or recompiling the material. */
    UFUNCTION(BlueprintPure,Category="TruthTracks|Authoring")
    static bool IsMaterialPixelDepthOffsetClear(class UMaterial* Material);
    /** Read actual mesh source-build settings without requiring an editor UI subsystem. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool SaveStaticMeshBuildAudit(class UStaticMesh* Mesh,const FString& AuditFile);
    /** Configure a diagnostic copy's distance-field generation and rebuild it. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool ConfigureFoliageDistanceField(class UStaticMesh* Mesh,bool TwoSided,const FString& AuditFile);
    /** Solid-angle-weighted linear luminance mean/max of an equirectangular sky. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static FVector MeasureSkyTexture(class UTexture2D* Texture);
    /** Build a native Landscape from a bounded scene's DEM. Editor only. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static AActor* CreateNativeLandscape(const FString& SceneFile);
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static AActor* CreateNativeOcean(const FString& SceneFile);
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool PrepareVegetationMesh(class UStaticMesh* Mesh);
    /** Assemble original opaque foliage parts using UE 5.8 Nanite micro-instancing. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool BuildVegetationAssembly(class UStaticMesh* Mesh,class UStaticMesh* Part,const FString& NodesFile,const FString& AuditFile);
    /** Compile a separate diagnostic mesh with None/Area/Voxel shape mode and audit actual resources. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool ConfigureVegetationShape(class UStaticMesh* Mesh,int32 Mode,const FString& AuditFile);
    /** Read an imported LOD0 corner UV channel as float pairs without modifying the mesh. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool ExportMeshUvAudit(class UStaticMesh* Mesh,const FString& AuditFile,int32 UVChannel=0);
    /** Pad low-coverage RGB from majority-coverage texels, preserving the alpha mask. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool PrepareFoliageColorAtlas(class UTexture2D* Texture,const FString& AuditFile);
    /** Export actual imported LOD0 positions/triangles in UE-local metres. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool ExportRockSupportMesh(class UStaticMesh* Mesh,const FString& AuditFile);
    /** Encode actual imported blade-root offsets in full precision UVs. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool PrepareGrassMesh(class UStaticMesh* Mesh,const FString& AuditFile);
    /** Distance LODs retain complete blades and their exact terrain-root UV attributes. */
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static bool BuildGrassLODs(class UStaticMesh* Mesh,const FString& AuditFile);
    UFUNCTION(BlueprintCallable,Category="TruthTracks|Authoring")
    static class UStaticMesh* CreateFacadeModule(const FString& Kind);
};
