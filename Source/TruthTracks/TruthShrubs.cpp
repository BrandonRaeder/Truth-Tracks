#include "TruthSimulation.h"
#include "TruthInlandWaterV4.h"
#include "TruthOpaqueVegV3.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
bool TruthTrailsClear(const TSharedPtr<FJsonObject>& Scene,double XCm,double YCm,double MarginCm);  // TruthTrailsBarriers.cpp
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

bool ATruthSimulation::BuildShrubs() {
    ShrubMaterials.Empty();ShrubAudit.Empty();ShrubProvenance.Reset();
    UnderstoryAudit.Empty();UnderstoryProvenance.Reset();
    UnderstoryCandidates.Empty();UnderstoryActiveIndices.Empty();UnderstoryGroups.Empty();UnderstoryCells.Empty();UnderstorySelection=FIntPoint(MAX_int32,MAX_int32);
    ShrubTimeS=ShrubPreviousTimeS=ShrubLastSubmittedTimeS=0;FixedShrubTimeS=-1;
    bShrubWindEnabled=!FParse::Param(FCommandLine::Get(),TEXT("TTShrubWindOff"));
    FParse::Value(FCommandLine::Get(),TEXT("TTShrubClock="),FixedShrubTimeS);
    if(!FMath::IsFinite(FixedShrubTimeS))FixedShrubTimeS=-1;
    const TSharedPtr<FJsonObject>* Layer=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("shrubs"),Layer))return BuildUnderstory();
    auto Invalid=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SHRUBS_INVALID"));return false;};
    const TSharedPtr<FJsonObject>* Cover=nullptr;const TSharedPtr<FJsonObject>* Source=nullptr;const TSharedPtr<FJsonObject>* Expected=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("landcover_raster"),Cover)||!(*Cover)->TryGetObjectField(TEXT("source"),Source)||!(*Layer)->TryGetObjectField(TEXT("landcover_source"),Expected)||
       (*Source)->GetStringField(TEXT("sha256"))!=(*Expected)->GetStringField(TEXT("sha256"))||(*Layer)->GetStringField(TEXT("source_osm_sha256"))!=LoadedScene->GetObjectField(TEXT("source"))->GetStringField(TEXT("raw_sha256")))return Invalid();
    const TSharedPtr<FJsonObject>* GroundLayer=nullptr;const TSharedPtr<FJsonObject>* Natural=nullptr;FString NaturalHash;
    const bool HasNatural=LoadedScene->TryGetObjectField(TEXT("ground_materials"),GroundLayer)&&(*GroundLayer)->TryGetObjectField(TEXT("natural_surfaces"),Natural);
    const bool HasReference=(*Layer)->TryGetStringField(TEXT("source_natural_mask_sha256"),NaturalHash);
    if(HasNatural!=HasReference||(HasNatural&&(*Natural)->GetStringField(TEXT("sha256"))!=NaturalHash))return Invalid();
    TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];FString Text;
    const FString CatalogPath=FPaths::ProjectDir()/TEXT("data/assets/shrub_catalog.json");
    if(!FFileHelper::LoadFileToArray(Bytes,*CatalogPath)||!SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=(*Layer)->GetStringField(TEXT("asset_catalog_sha256")))return Invalid();
    FFileHelper::BufferToString(Text,Bytes.GetData(),Bytes.Num());
    TArray<TSharedPtr<FJsonValue>> Catalog;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Catalog)||Catalog.Num()!=8)return Invalid();
    const auto& Instances=(*Layer)->GetArrayField(TEXT("instances"));
    TArray<UHierarchicalInstancedStaticMeshComponent*> Groups;TArray<TSharedPtr<FJsonValue>> Assets;
    TArray<UStaticMesh*> Legacy; // validation/placement mesh per variant (the rendered one may be its opaque v3 cut copy)
    for(int32 I=0;Instances.Num()>0&&I<8;++I) {
        const FString Path=FString::Printf(TEXT("/Game/Vegetation/Meshes/SM_shrub_%02d_%c.SM_shrub_%02d_%c"),I<4?2:4,TCHAR('a'+I%4),I<4?2:4,TCHAR('a'+I%4));
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Path);
        if(!Mesh||!Mesh->HasValidNaniteData()||FMath::Abs(Mesh->GetBounds().BoxExtent.Z*.02-Catalog[I]->AsObject()->GetNumberField(TEXT("height_m")))>.0001)return Invalid();
        UStaticMesh* Render=TruthOpaqueVegV3::RenderMesh(LoadedScene,Mesh);Legacy.Add(Mesh);
        auto* Material=UMaterialInstanceDynamic::Create(Render->GetMaterial(0),this);if(!Material)return Invalid();
        Material->SetScalarParameterValue(TEXT("ShrubWindStrength"),bShrubWindEnabled?1:0);
        ShrubMaterials.Add(Material);
        auto* Group=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);
        Group->SetStaticMesh(Render);Group->SetMaterial(0,Material);Group->SetMobility(EComponentMobility::Movable);
        Group->SetupAttachment(RootComponent);Group->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Group->NumCustomDataFloats=3;Group->InstanceStartCullDistance=80000;Group->InstanceEndCullDistance=100000;
        Group->bAutoRebuildTreeOnInstanceChanges=false;Group->SetBoundsScale(1.1f);
        Group->RegisterComponent();SceneComponents.Add(Group);Groups.Add(Group);
    }
    for(const auto& Value:Instances) {
        const auto Item=Value->AsObject();const int32 Variant=Item->GetIntegerField(TEXT("variant"));auto* Group=Groups[Variant];
        const double Scale=Item->GetNumberField(TEXT("scale")),Height=Legacy[Variant]->GetBounds().BoxExtent.Z*2*Scale;
        if(FMath::Abs(Height*.01-Item->GetNumberField(TEXT("height_m")))>.0001)return Invalid();
        if(FMath::Abs(Catalog[Variant]->AsObject()->GetNumberField(TEXT("footprint_radius_m"))*Scale+.05-Item->GetNumberField(TEXT("footprint_radius_m")))>.0001)return Invalid();
        const auto& P=Item->GetArrayField(TEXT("position_enu_m"));FVector Location(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,0);
        const auto Bounds=Legacy[Variant]->GetBounds();const double Minimum=Bounds.Origin.Z-Bounds.BoxExtent.Z;
        const double Ground=RenderedTerrainHeight(Location.X,Location.Y),Embed=FMath::Min(3.,Height*.03);
        if(truthinland4::Submerged(Location.X,Location.Y,Ground))continue; // ground under inland water (lowered banks / beds)
        if(TruthTrailsClear(LoadedScene,Location.X,Location.Y,Item->GetNumberField(TEXT("footprint_radius_m"))*50.))continue; // trails & barriers v1: no bush on a trail tread
        Location.Z=Ground-Embed-Minimum*Scale;
        const int32 Index=Group->AddInstance(FTransform(FRotator(0,Item->GetNumberField(TEXT("yaw_deg")),0),Location,FVector(Scale)),true);
        Group->SetCustomDataValue(Index,0,Item->GetNumberField(TEXT("wind_phase")),false);Group->SetCustomDataValue(Index,1,Height,false);
        Group->SetCustomDataValue(Index,2,Ground-Embed,false);
        auto Audit=MakeShared<FJsonObject>();Audit->SetStringField(TEXT("id"),Item->GetStringField(TEXT("id")));
        Audit->SetNumberField(TEXT("east_m"),Location.X*.01);Audit->SetNumberField(TEXT("north_m"),-Location.Y*.01);
        Audit->SetNumberField(TEXT("origin_up_m"),Location.Z*.01);Audit->SetNumberField(TEXT("scale"),Scale);
        Audit->SetNumberField(TEXT("mesh_minimum_z_m"),Minimum*.01);Audit->SetNumberField(TEXT("embed_m"),Embed*.01);
        Audit->SetNumberField(TEXT("height_m"),Height*.01);Audit->SetNumberField(TEXT("wind_phase"),Item->GetNumberField(TEXT("wind_phase")));
        Audit->SetStringField(TEXT("mesh"),Legacy[Variant]->GetPathName());
        if(Group->GetStaticMesh()!=Legacy[Variant])Audit->SetStringField(TEXT("render_mesh"),Group->GetStaticMesh()->GetPathName());ShrubAudit.Add(MakeShared<FJsonValueObject>(Audit));
    }
    for(auto* Group:Groups) {
        Group->bAutoRebuildTreeOnInstanceChanges=true;Group->BuildTreeIfOutdated(false,true);Group->MarkRenderStateDirty();
        auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("mesh"),Group->GetStaticMesh()->GetPathName());Item->SetNumberField(TEXT("instances"),Group->GetInstanceCount());Assets.Add(MakeShared<FJsonValueObject>(Item));
    }
    ShrubProvenance=MakeShared<FJsonObject>();ShrubProvenance->SetArrayField(TEXT("assets"),Assets);
    ShrubProvenance->SetStringField(TEXT("asset_catalog_sha256"),(*Layer)->GetStringField(TEXT("asset_catalog_sha256")));
    ShrubProvenance->SetStringField(TEXT("license"),TEXT("CC0-1.0"));ShrubProvenance->SetBoolField(TEXT("wind_enabled"),bShrubWindEnabled);
    ShrubProvenance->SetNumberField(TEXT("fixed_wind_time_s"),FixedShrubTimeS);
    ShrubProvenance->SetStringField(TEXT("wind_model"),TEXT("World height above submitted stem base / actual height, squared; two-frequency sway; geographic phase; min(5 cm, 3.5% height) tip bound; explicit simulation current/previous clocks; artistic, not m/s calibrated"));
    UpdateShrubs(0);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SHRUBS instances=%d"),ShrubAudit.Num());return BuildUnderstory();
}

void ATruthSimulation::UpdateShrubs(double TimeS) {
    UpdateUnderstory();
    const double Current=FixedShrubTimeS>=0?FixedShrubTimeS:TimeS;
    ShrubPreviousTimeS=FixedShrubTimeS>=0?Current:(bDatasetRendering?ShrubLastSubmittedTimeS:ShrubTimeS);ShrubTimeS=Current;
    for(auto& Material:ShrubMaterials)if(Material) {
        Material->SetScalarParameterValue(TEXT("ShrubTime"),Current);
        Material->SetScalarParameterValue(TEXT("ShrubPreviousTime"),ShrubPreviousTimeS);
        Material->SetScalarParameterValue(TEXT("ShrubWindStrength"),bShrubWindEnabled?1:0);
    }
    for(auto& Material:WetlandTreeMaterials)if(Material) {
        Material->SetScalarParameterValue(TEXT("ShrubTime"),Current);
        Material->SetScalarParameterValue(TEXT("ShrubPreviousTime"),ShrubPreviousTimeS);
        Material->SetScalarParameterValue(TEXT("ShrubWindStrength"),bShrubWindEnabled?1:0);
    }
}

void ATruthSimulation::SaveShrubAudit() const {
    SaveDeadwoodAudit();
    if(UnderstoryProvenance.IsValid()&&!RunDirectory.IsEmpty()) {
        auto Root=MakeShared<FJsonObject>();Root->SetArrayField(TEXT("instances"),UnderstoryRenderAudit());
        Root->SetObjectField(TEXT("provenance"),UnderstoryProvenance);Root->SetBoolField(TEXT("native_terrain"),bNativeTerrainActive);
        FString Text;FJsonSerializer::Serialize(Root,TJsonWriterFactory<>::Create(&Text));
        FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("understory_initial.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
    }
    if(!ShrubProvenance.IsValid()||RunDirectory.IsEmpty())return;
    auto Root=MakeShared<FJsonObject>();Root->SetArrayField(TEXT("instances"),ShrubAudit);Root->SetBoolField(TEXT("native_terrain"),bNativeTerrainActive);
    Root->SetStringField(TEXT("scope"),TEXT("Submitted shrub transforms and nominal stem-base embed; not GPU deformed vertices or entire stem-footprint ground contact"));
    FString Text;FJsonSerializer::Serialize(Root,TJsonWriterFactory<>::Create(&Text));
    FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("shrubs_initial.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
