#include "TruthTreePalette.h"
#include "Engine/StaticMesh.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "StaticMeshResources.h"
#include "Rendering/NaniteResources.h"
#include "Materials/MaterialInterface.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

bool FTruthTreePalette::SupportsWarm(const TSharedPtr<FJsonObject>& Tree) {
    FString Kind,Profile;
    return Tree&&Tree->TryGetStringField(TEXT("kind"),Kind)&&Kind==TEXT("broadleaf")&&
        Tree->TryGetStringField(TEXT("ecology_profile"),Profile)&&Profile==TEXT("low_latitude_temperate");
}
void FTruthTreePalette::AppendCompiledProof(UStaticMesh* Mesh,const TSharedRef<FJsonObject>& Record) {
    if(!Mesh||!Mesh->HasValidNaniteData()||!Mesh->GetRenderData())return;
    const auto& Resources=*Mesh->GetRenderData()->NaniteResourcesPtr;
    Record->SetBoolField(TEXT("compiled_voxels"),Resources.VoxelMaterialsMask!=0);
    Record->SetStringField(TEXT("compiled_voxel_material_mask"),FString::Printf(TEXT("%llu"),Resources.VoxelMaterialsMask));
    Record->SetNumberField(TEXT("compiled_nanite_clusters"),Resources.NumClusters);
    Record->SetNumberField(TEXT("compiled_source_triangles"),Resources.NumInputTriangles);
    Record->SetNumberField(TEXT("nanite_root_bytes"),Resources.RootData.Num());
    Record->SetNumberField(TEXT("nanite_streamable_bytes"),Resources.StreamablePages.GetBulkDataSize());
    TArray<TSharedPtr<FJsonValue>> Materials;
    for(int32 Slot=0;Slot<Mesh->GetStaticMaterials().Num();++Slot) {
        const auto* Material=Mesh->GetMaterial(Slot);auto Row=MakeShared<FJsonObject>();
        Row->SetNumberField(TEXT("slot"),Slot);
        Row->SetStringField(TEXT("material"),Material?Material->GetPathName():TEXT("missing"));
        Row->SetBoolField(TEXT("voxel_required"),Slot<64&&(Resources.VoxelMaterialsMask&(uint64(1)<<Slot))!=0);
        Row->SetBoolField(TEXT("used_with_voxels"),Material&&Material->GetUsageByFlag(MATUSAGE_Voxels));
        Materials.Add(MakeShared<FJsonValueObject>(Row));
    }
    Record->SetArrayField(TEXT("materials"),Materials);
    Record->SetStringField(TEXT("compiled_resource_scope"),TEXT("Loaded compiled asset resources; not a per-pixel raster statistic"));
}
bool FTruthTreePalette::Initialize(const TArray<TSharedPtr<FJsonValue>>& Trees,bool Legacy,bool LegacyWarm,bool Context) {
    Meshes.Empty();GeometryHeightsCm.Empty();GeometryMinimumZCm.Empty();GeometryCatalogSha256.Empty();OpenPineCatalogSha256.Empty();bLegacy=Legacy;bHasWarm=false;WetlandStart=INDEX_NONE;OpenPineIndex=INDEX_NONE;
    if(!Legacy&&!LegacyWarm)for(const auto& Tree:Trees)if(Tree&&SupportsWarm(Tree->AsObject())){bHasWarm=true;break;}
    TArray<const TCHAR*> Names={TEXT("SM_FirA"),TEXT("SM_FirB"),TEXT("SM_BroadleafA")};
    if(!Legacy)Names.Append({TEXT("SM_FirYoungA"),TEXT("SM_FirYoungB"),TEXT("SM_FirYoungC")});
    // Same crown and shared materials; surrounding instances use ordinary
    // adaptive Nanite error instead of the core's subpixel edge constraint.
    if(bHasWarm)Names.Add(Context?TEXT("SM_WarmBroadleafA_Context"):TEXT("SM_WarmBroadleafA"));
    const bool LegacyWetland=FParse::Param(FCommandLine::Get(),TEXT("TTLegacyWetland"));
    const bool VoxelWetland=!LegacyWetland&&!FParse::Param(FCommandLine::Get(),TEXT("TTWetlandArea"));
    if(!Legacy)for(const auto& Tree:Trees)if(Tree&&SupportsWetland(Tree->AsObject())) {
        WetlandStart=Names.Num();
        if(LegacyWetland)Names.Append({TEXT("SM_WetlandNeedle6"),TEXT("SM_WetlandNeedle12"),TEXT("SM_WetlandNeedle18")});
        else Names.Append({TEXT("SM_WetlandCrown6"),TEXT("SM_WetlandCrown12"),TEXT("SM_WetlandCrown18")});break;
    }
    if(!Legacy)for(const auto& Tree:Trees)if(Tree&&SupportsOpenPine(Tree->AsObject())){OpenPineIndex=Names.Num();Names.Add(TEXT("SM_OpenPineB"));break;}
    TArray<TSharedPtr<FJsonValue>> Catalog;FString CatalogText;TArray<uint8> CatalogBytes;
    auto Invalid=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_VEGETATION_ASSET_INVALID vegetation_geometry_calibration"));return false;};
    TSharedPtr<FJsonObject> PineRecord;
    if(OpenPineIndex!=INDEX_NONE) {
        FString Text;TArray<uint8> Bytes;const FString File=FPaths::ProjectDir()/TEXT("data/assets/open_pine_catalog.json");
        if(IFileManager::Get().FileSize(*File)>65536||!FFileHelper::LoadFileToString(Text,*File)||!FFileHelper::LoadFileToArray(Bytes,*File)||
           !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),PineRecord)||!PineRecord)return Invalid();
        FString License;bool Voxels=false;
        if(!PineRecord->TryGetStringField(TEXT("license"),License)||License!=TEXT("CC0-1.0")||!PineRecord->TryGetBoolField(TEXT("compiled_voxels"),Voxels)||!Voxels)return Invalid();
        uint8 Hash[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),Hash);OpenPineCatalogSha256=BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
    }
    if(WetlandStart!=INDEX_NONE){
        const FString File=FPaths::ProjectDir()/(VoxelWetland?TEXT("data/assets/wetland_tree_catalog_voxel.json"):(LegacyWetland?TEXT("data/assets/wetland_tree_catalog.json"):TEXT("data/assets/wetland_tree_catalog_irregular.json")));
        if(IFileManager::Get().FileSize(*File)>65536||!FFileHelper::LoadFileToString(CatalogText,*File)||!FFileHelper::LoadFileToArray(CatalogBytes,*File)||
           !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(CatalogText),Catalog)||Catalog.Num()!=3)return Invalid();
        uint8 Hash[SHA256_DIGEST_LENGTH];SHA256(CatalogBytes.GetData(),CatalogBytes.Num(),Hash);GeometryCatalogSha256=BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
    }
    for(int32 I=0;I<Names.Num();++I) {
        const TCHAR* Name=Names[I];FString Path=FString::Printf(TEXT("/Game/Vegetation/Meshes/%s.%s"),Name,Name);
        if(I==OpenPineIndex) {
            if(!PineRecord->TryGetStringField(TEXT("mesh"),Path)||Path!=TEXT("/Game/Vegetation/Pines/SM_OpenPineB.SM_OpenPineB"))return Invalid();
        }
        if(VoxelWetland&&IsWetlandIndex(I)){
            const auto Row=Catalog[I-WetlandStart]->AsObject();
            if(!Row||!Row->TryGetStringField(TEXT("mesh"),Path)||!Path.StartsWith(TEXT("/Game/Vegetation/Meshes/SM_WetlandCrown"))||Path.Len()>180)return Invalid();
        }
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Path);
        if(!Mesh||!Mesh->HasValidNaniteData()){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_VEGETATION_ASSET_INVALID %s"),*Path);return false;}
        if((VoxelWetland&&IsWetlandIndex(I))||I==OpenPineIndex) {
            const auto& Resources=*Mesh->GetRenderData()->NaniteResourcesPtr;
            if(Resources.VoxelMaterialsMask==0)return Invalid();
            for(int32 Slot=0;Slot<Mesh->GetStaticMaterials().Num()&&Slot<64;++Slot)if(Resources.VoxelMaterialsMask&(uint64(1)<<Slot)) {
                const auto* Material=Mesh->GetMaterial(Slot);
                if(!Material||!Material->GetUsageByFlag(MATUSAGE_Voxels))return Invalid();
            }
        }
        Meshes.Add(Mesh);
        const auto Bounds=Mesh->GetBounds();GeometryHeightsCm.Add(Bounds.BoxExtent.Z*2);GeometryMinimumZCm.Add(Bounds.Origin.Z-Bounds.BoxExtent.Z);
    }
    BiomeMeshIndex.Empty();BiomeStart=Meshes.Num();
    for(const auto& Value:Trees) {
        const auto Tree=Value.IsValid()?Value->AsObject():nullptr;FString Path;
        if(!Tree||!Tree->TryGetStringField(TEXT("mesh_v1"),Path)||BiomeMeshIndex.Contains(Path)||!(Path.StartsWith(TEXT("/Game/Vegetation/BiomeV1/"))||Path.StartsWith(TEXT("/Game/Vegetation/CanopyV1/"))))continue;
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Path);
        if(!Mesh){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_BIOME_TREE_MISSING %s"),*Path);BiomeMeshIndex.Add(Path,INDEX_NONE);continue;}
        BiomeMeshIndex.Add(Path,Meshes.Num());Meshes.Add(Mesh);
        const auto Bounds=Mesh->GetBounds();GeometryHeightsCm.Add(Bounds.BoxExtent.Z*2);GeometryMinimumZCm.Add(Bounds.Origin.Z-Bounds.BoxExtent.Z);
    }
    if(BiomeStart==Meshes.Num())BiomeStart=INDEX_NONE;
    if(BiomeMeshIndex.Num())UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_BIOME_TREES meshes=%d"),BiomeMeshIndex.Num());
    if(OpenPineIndex!=INDEX_NONE) {
        double Height=0,Minimum=0;
        if(!PineRecord->TryGetNumberField(TEXT("geometry_height_m"),Height)||!PineRecord->TryGetNumberField(TEXT("geometry_min_z_m"),Minimum)||
           !FMath::IsFinite(Height)||!FMath::IsFinite(Minimum)||Height<10||Height>25||FMath::Abs(Minimum)>2)return Invalid();
        const double Low=GeometryMinimumZCm[OpenPineIndex],High=Low+GeometryHeightsCm[OpenPineIndex];
        if(Minimum*100<Low-.1||(Minimum+Height)*100>High+.1||GeometryHeightsCm[OpenPineIndex]-Height*100>200)return Invalid();
        GeometryHeightsCm[OpenPineIndex]=Height*100;GeometryMinimumZCm[OpenPineIndex]=Minimum*100;
    }
    if(WetlandStart!=INDEX_NONE) {
        for(int32 I=WetlandStart;I<WetlandStart+3;++I) {
            int32 Matches=0;
            for(const auto& Value:Catalog) {
                const auto Row=Value->AsObject();FString MeshPath;double Height=0,Minimum=0;
                if(!Row.IsValid()||!Row->TryGetStringField(TEXT("mesh"),MeshPath))return Invalid();
                if(MeshPath!=Meshes[I]->GetPathName())continue;++Matches;
                if(!Row->TryGetNumberField(TEXT("geometry_height_m"),Height)||!Row->TryGetNumberField(TEXT("geometry_min_z_m"),Minimum)||
                   !FMath::IsFinite(Height)||!FMath::IsFinite(Minimum)||Height<1||Height>100||FMath::Abs(Minimum)>2)return Invalid();
                const double Low=GeometryMinimumZCm[I],High=Low+GeometryHeightsCm[I];
                if(Minimum*100<Low-.1||(Minimum+Height)*100>High+.1||GeometryHeightsCm[I]-Height*100>200)return Invalid();
                GeometryHeightsCm[I]=Height*100;GeometryMinimumZCm[I]=Minimum*100;
            }
            if(Matches!=1)return Invalid();
        }
    }
    return true;
}
int32 FTruthTreePalette::Select(const TSharedPtr<FJsonObject>& Tree) const {
    const double Height=Tree->GetNumberField(TEXT("height_m"))*100;
    int32 Index=Tree->GetStringField(TEXT("kind"))==TEXT("conifer")?Tree->GetIntegerField(TEXT("variant")):2;
    if(!bLegacy&&Index<2) {
        const double Boundary=FMath::Sqrt(NativeHeight(1)*NativeHeight(3));
        if(Height<Boundary) {
            double Best=TNumericLimits<double>::Max();
            for(int32 Candidate=3;Candidate<6;++Candidate) {
                const double Error=FMath::Abs(FMath::Loge(Height/NativeHeight(Candidate)));
                if(Error<Best){Best=Error;Index=Candidate;}
            }
        }
    }
    if(bHasWarm&&SupportsWarm(Tree)) {
        const double Small=NativeHeight(2),Mature=NativeHeight(6);
        if(FMath::Abs(FMath::Loge(Height/Mature))<FMath::Abs(FMath::Loge(Height/Small)))Index=6;
    }
    if(WetlandStart!=INDEX_NONE&&SupportsWetland(Tree)) {
        double Best=TNumericLimits<double>::Max();
        for(int32 Candidate=WetlandStart;Candidate<WetlandStart+3;++Candidate) {
            const double Error=FMath::Abs(FMath::Loge(Height/NativeHeight(Candidate)));
            if(Error<Best){Best=Error;Index=Candidate;}
        }
    }
    if(OpenPineIndex!=INDEX_NONE&&SupportsOpenPine(Tree))Index=OpenPineIndex;
    FString BiomeMesh;
    if(Tree->TryGetStringField(TEXT("mesh_v1"),BiomeMesh))if(const int32* Biome=BiomeMeshIndex.Find(BiomeMesh))if(*Biome!=INDEX_NONE)Index=*Biome;
    return Index;
}
bool FTruthTreePalette::SupportsWetland(const TSharedPtr<FJsonObject>& Tree) {
    FString Form;return Tree&&Tree->TryGetStringField(TEXT("visual_form"),Form)&&Form==TEXT("warm_needleleaf_wetland");
}
bool FTruthTreePalette::SupportsOpenPine(const TSharedPtr<FJsonObject>& Tree) {
    FString Form,Kind;double Height=0,Leaf=0,Fraction=0,Valid=0;bool Full=false;const TSharedPtr<FJsonObject>* Evidence=nullptr;
    return Tree&&Tree->TryGetStringField(TEXT("visual_form"),Form)&&Form==TEXT("open_evergreen_needleleaf")&&
        Tree->TryGetStringField(TEXT("kind"),Kind)&&Kind==TEXT("conifer")&&Tree->TryGetNumberField(TEXT("height_m"),Height)&&FMath::IsFinite(Height)&&Height>=10&&Height<=22&&
        Tree->TryGetNumberField(TEXT("forest_type_code"),Leaf)&&Leaf==1&&Tree->TryGetObjectField(TEXT("open_conifer_evidence"),Evidence)&&Evidence&&
        (*Evidence)->TryGetBoolField(TEXT("full_neighborhood"),Full)&&Full&&(*Evidence)->TryGetNumberField(TEXT("tree_fraction"),Fraction)&&FMath::IsFinite(Fraction)&&Fraction>=0&&Fraction<=.65&&
        (*Evidence)->TryGetNumberField(TEXT("valid_fraction"),Valid)&&FMath::IsFinite(Valid)&&Valid>=.95&&Valid<=1;
}
