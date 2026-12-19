#include "TruthSimulation.h"
#include "TruthInlandWaterV4.h"
#include "TruthUrbanTreeSway.h"
#include "TruthUrbanCanopyGuard.h"
#include "TruthTreePalette.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/Crc.h"

void ATruthSimulation::BuildVegetation() {
    VegetationProvenance.Reset();
    FString UrbanCanopyError;
    if(!ValidateTruthUrbanCanopy(LoadedScene,UrbanCanopyError,bNativeTerrainActive?1:0)) {
        bSurroundingsValid=false;SetStatus(TEXT("Scene rejected: ")+UrbanCanopyError);
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_CANOPY_REJECTED reason=%s"),*UrbanCanopyError);return;
    }
    const TSharedPtr<FJsonObject>* Vegetation=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("vegetation"),Vegetation)) return;
    const TArray<TSharedPtr<FJsonValue>>* Instances=nullptr;
    if(!(*Vegetation)->TryGetArrayField(TEXT("instances"),Instances)) return;
    const bool bLegacy=FParse::Param(FCommandLine::Get(),TEXT("TTLegacyTreeShapes"));
    TArray<TSharedPtr<FJsonValue>> StaticSway;
    if(FParse::Param(FCommandLine::Get(),TEXT("TTNativeWind"))) {
        TArray<TSharedPtr<FJsonValue>> Native;
        for(const auto& Tree:*Instances)((!bLegacy&&(FTruthTreePalette::SupportsWetland(Tree->AsObject())||FTruthTreePalette::SupportsOpenPine(Tree->AsObject())))?StaticSway:Native).Add(Tree);
        bSurroundingsValid=BuildNativeWindVegetation(Native)&&bSurroundingsValid;
        if(StaticSway.IsEmpty())return;Instances=&StaticSway;
    }
    const bool bLegacyWarm=bLegacy||FParse::Param(FCommandLine::Get(),TEXT("TTLegacyWarmTrees"));
    FTruthTreePalette Palette;
    if(!Palette.Initialize(*Instances,bLegacy,bLegacyWarm)){bSurroundingsValid=false;return;}
    TArray<UHierarchicalInstancedStaticMeshComponent*> Groups;
    const bool UrbanSway=UrbanTreeSwayState&&UrbanTreeSwayState->Enabled();
    auto SwayIndex=[&](int32 Index){return Palette.IsSwayIndex(Index)||(UrbanSway&&!Palette.IsBiomeIndex(Index));};
    for(int32 MeshIndex=0;MeshIndex<Palette.Meshes.Num();++MeshIndex) {
        auto* Mesh=Palette.Meshes[MeshIndex];
        auto* Group=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);
        Group->SetStaticMesh(Mesh);Group->SetMobility(EComponentMobility::Static);
        Group->SetupAttachment(RootComponent);Group->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Group->InstanceStartCullDistance=350000;Group->InstanceEndCullDistance=500000;
        Group->bAutoRebuildTreeOnInstanceChanges=false;
        if(SwayIndex(MeshIndex))Group->NumCustomDataFloats=3;
        if(UrbanSway&&!Palette.IsSwayIndex(MeshIndex)&&!Palette.IsBiomeIndex(MeshIndex)){FString Error;if(!UrbanTreeSwayState->Bind(Group,TEXT("core"),Error)){bSurroundingsValid=false;SetStatus(Error);return;}}
        Group->RegisterComponent();SceneComponents.Add(Group);Groups.Add(Group);
        if(SwayIndex(MeshIndex))PrepareSwayTreeGroup(Group);
    }
    int32 Count=0;
    int32 WetlandCount=0,OpenPineCount=0;
    for(const auto& V:*Instances) {
        const auto O=V->AsObject();const auto& P=O->GetArrayField(TEXT("position"));
        const double Height=O->GetNumberField(TEXT("height_m"))*100;
        const int32 Index=Palette.Select(O);
        auto* Group=Groups[Index];
        const double NativeHeight=Palette.NativeHeight(Index);
        const double Scale=Height/FMath::Max(1.,NativeHeight),Width=O->GetNumberField(TEXT("width_scale"));
        FVector Location(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,0);const double MeshMinimumZ=Palette.NativeMinimumZ(Index);
        Location.Z=RenderedTerrainHeight(Location.X,Location.Y)-5-MeshMinimumZ*Scale;
        if(truthinland4::Submerged(Location.X,Location.Y,Location.Z+5+MeshMinimumZ*Scale))continue; // ground under inland water
        RecordTreeRoot(O->GetStringField(TEXT("id")),Location,Scale,MeshMinimumZ,Group->GetStaticMesh()->GetPathName());
        FTransform Transform(FRotator(0,O->GetNumberField(TEXT("yaw_deg")),0),Location,FVector(Scale*Width,Scale*Width,Scale));
        const int32 Instance=Group->AddInstance(Transform,true);++Count;
        if(SwayIndex(Index)) {
            if(Palette.IsWetlandIndex(Index))++WetlandCount;
            if(Index==Palette.OpenPineIndex)++OpenPineCount;
            Group->SetCustomDataValue(Instance,0,float(FCrc::StrCrc32(*O->GetStringField(TEXT("id"))))/4294967295.f,false);
            Group->SetCustomDataValue(Instance,1,Height,false);
            Group->SetCustomDataValue(Instance,2,Location.Z+MeshMinimumZ*Scale,false);
            if(UrbanSway&&!Palette.IsSwayIndex(Index)&&!Palette.IsBiomeIndex(Index)&&!UrbanTreeSwayState->Expect(Group,Instance,float(FCrc::StrCrc32(*O->GetStringField(TEXT("id"))))/4294967295.f,float(Height),float(Location.Z+MeshMinimumZ*Scale))){bSurroundingsValid=false;SetStatus(TEXT("Urban tree sway instance data are invalid."));return;}
        }
    }
    VegetationProvenance=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Assets;
    for(auto* Group:Groups) {
        Group->bAutoRebuildTreeOnInstanceChanges=true;Group->BuildTreeIfOutdated(false,true);
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("mesh"),Group->GetStaticMesh()->GetPathName());
        FTruthTreePalette::AppendCompiledProof(Group->GetStaticMesh(),Row);
        Row->SetNumberField(TEXT("native_height_m"),Group->GetStaticMesh()->GetBounds().BoxExtent.Z*.02);
        const int32 MeshIndex=Palette.Meshes.Find(Group->GetStaticMesh());
        Row->SetNumberField(TEXT("geometry_height_m"),Palette.NativeHeight(MeshIndex)*.01);Row->SetNumberField(TEXT("geometry_min_z_m"),Palette.NativeMinimumZ(MeshIndex)*.01);
        Row->SetNumberField(TEXT("instances"),Group->GetInstanceCount());Row->SetStringField(TEXT("license"),Group->GetStaticMesh()->GetName().StartsWith(TEXT("SM_Wetland"))?TEXT("Original TruthTracks mesh/foliage; reused Poly Haven CC0 bark; original work has no newly assigned license"):TEXT("CC0-1.0"));Assets.Add(MakeShared<FJsonValueObject>(Row));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TREE_SHAPE mesh=%s instances=%d height_m=%.6f"),*Group->GetStaticMesh()->GetName(),Group->GetInstanceCount(),Group->GetStaticMesh()->GetBounds().BoxExtent.Z*.02);
    }
    VegetationProvenance->SetArrayField(TEXT("assets"),Assets);VegetationProvenance->SetBoolField(TEXT("legacy_shapes"),bLegacy);
    VegetationProvenance->SetBoolField(TEXT("legacy_warm_broadleaf"),bLegacyWarm);
    VegetationProvenance->SetBoolField(TEXT("wetland_form_active"),Palette.WetlandStart!=INDEX_NONE);
    VegetationProvenance->SetNumberField(TEXT("wetland_instances"),WetlandCount);
    VegetationProvenance->SetNumberField(TEXT("open_conifer_instances"),OpenPineCount);
    if(Palette.OpenPineIndex!=INDEX_NONE)VegetationProvenance->SetStringField(TEXT("open_conifer_catalog_sha256"),Palette.OpenPineCatalogSha256);
    VegetationProvenance->SetStringField(TEXT("open_conifer_scope"),TEXT("Mapped evergreen-needleleaf, height and local tree-class fraction select a functional open-crown prior; not measured species. CC0 detailed voxel geometry, source leaf optics and shared explicit-clock artistic sway; not calibrated m/s."));
    VegetationProvenance->SetNumberField(TEXT("wetland_wind_disable_distance_m"),180);
    if(Palette.WetlandStart!=INDEX_NONE)VegetationProvenance->SetStringField(TEXT("wetland_geometry_catalog_sha256"),Palette.GeometryCatalogSha256);
    VegetationProvenance->SetStringField(TEXT("wetland_form_scope"),TEXT("Cypress-like original forms selected only by prepared warm needle-leaved wetland evidence; source years can be ambiguous; not measured species or inundation. Explicit shared shrub clocks drive bounded artistic sway."));
    const TSharedPtr<FJsonObject>* Wetland=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("wetland_evidence"),Wetland))VegetationProvenance->SetObjectField(TEXT("wetland_evidence"),*Wetland);
    VegetationProvenance->SetStringField(TEXT("warm_broadleaf_selection"),TEXT("Only low_latitude_temperate broadleaf: choose small or mature shape by minimum absolute log(height/native height); other climates unchanged"));
    VegetationProvenance->SetStringField(TEXT("selection"),TEXT("Young fir minimum absolute log(height/native height) below geometric mean of mature B and young A height; otherwise existing variants"));
    VegetationProvenance->SetStringField(TEXT("scope"),TEXT("Static core-tree fir/broadleaf proxies including a mature Jacaranda shape for warm-temperate canopy; not measured species or age; mapped positions, target heights and density retained; static context shares this selection; native-wind palette remains separate"));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_VEGETATION instances=%d groups=%d"),Count,Groups.Num());
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WETLAND_TREES instances=%d"),WetlandCount);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_OPEN_CONIFERS instances=%d"),OpenPineCount);
}

void ATruthSimulation::PrepareSwayTreeGroup(UHierarchicalInstancedStaticMeshComponent* Group) {
    // Far subpixel branch motion does not justify evaluating millions of
    // repeated needle vertices and invalidating their virtual-shadow pages.
    Group->SetWorldPositionOffsetDisableDistance(18000);
    for(int32 Slot=0;Slot<Group->GetNumMaterials();++Slot) {
        auto* Material=UMaterialInstanceDynamic::Create(Group->GetMaterial(Slot),this);
        Group->SetMaterial(Slot,Material);WetlandTreeMaterials.Add(Material);
    }
}

void ATruthSimulation::RecordTreeRoot(const FString& Id,const FVector& Location,double Scale,double MeshMinimumZ,const FString& MeshPath) {
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTTreeRootAudit")))return;
    auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("id"),Id);
    if(!MeshPath.IsEmpty())Row->SetStringField(TEXT("mesh"),MeshPath);
    Row->SetNumberField(TEXT("east_m"),Location.X/100);Row->SetNumberField(TEXT("north_m"),-Location.Y/100);
    Row->SetNumberField(TEXT("origin_up_m"),Location.Z/100);Row->SetNumberField(TEXT("scale"),Scale);Row->SetNumberField(TEXT("mesh_minimum_z_m"),MeshMinimumZ/100);
    Row->SetNumberField(TEXT("old_bilinear_ground_m"),TerrainHeight(Location.X,Location.Y)/100);
    TreeRootAudit.Add(MakeShared<FJsonValueObject>(Row));
}

void ATruthSimulation::SaveTreeRootAudit() const {
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTTreeRootAudit"))||RunDirectory.IsEmpty())return;
    auto Root=MakeShared<FJsonObject>();Root->SetBoolField(TEXT("native_terrain"),bNativeTerrainActive);Root->SetBoolField(TEXT("native_wind"),bNativeWindActive);
    Root->SetStringField(TEXT("scope"),TEXT("Core tree base pivot on rendered LOD0 triangles, 5 cm embed; not full trunk-footprint or distant-LOD collision proof"));
    Root->SetArrayField(TEXT("context_instances"),ContextTreeRootAudit);
    Root->SetArrayField(TEXT("instances"),TreeRootAudit);FString Text;FJsonSerializer::Serialize(Root,TJsonWriterFactory<>::Create(&Text));
    FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("tree_roots.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
