#include "TruthSimulation.h"
#include "TruthOpaqueVegV3.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Camera/CameraActor.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
bool ReadLayer(const FString& Relative,const FString& Expected,FString& Text) {
    FString Directory=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/surroundings/"));FPaths::MakeStandardFilename(Directory);
    FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Relative);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);
    if(!Directory.EndsWith(TEXT("/")))Directory+=TEXT("/");
    const int64 Size=IFileManager::Get().FileSize(*Path);TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];
    if(!Path.StartsWith(Directory)||Size<2||Size>48ll*1024*1024||Expected.Len()!=64||!FFileHelper::LoadFileToArray(Bytes,*Path)||
       !SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=Expected)return false;
    FFileHelper::BufferToString(Text,Bytes.GetData(),Bytes.Num());return true;
}
bool Number(const TSharedPtr<FJsonObject>& Row,const TCHAR* Key,double& Value,double Min,double Max) {
    return Row->TryGetNumberField(Key,Value)&&FMath::IsFinite(Value)&&Value>=Min&&Value<=Max;
}
}

bool ATruthSimulation::BuildUnderstory() {
    BuildUnderstoryV2();   // camera-streamed understory v2 (independent layer; logs its own errors)
    const TSharedPtr<FJsonObject> *Context=nullptr,*Features=nullptr,*Spec=nullptr,*Ground=nullptr;
    if(FParse::Param(FCommandLine::Get(),TEXT("TTUnderstoryOff"))||!LoadedScene->TryGetObjectField(TEXT("surroundings"),Context)||
       !(*Context)->TryGetObjectField(TEXT("features"),Features)||!(*Features)->TryGetObjectField(TEXT("understory"),Spec))return true;
    auto Invalid=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_UNDERSTORY_INVALID"));return false;};
    FString Path,Hash,Text;TSharedPtr<FJsonObject> Layer;double Version=0,LayerVersion=0,Count=0;
    if(!(*Spec)->TryGetStringField(TEXT("file"),Path)||!(*Spec)->TryGetStringField(TEXT("sha256"),Hash)||
       !ReadLayer(Path,Hash,Text)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Layer)||!Layer||
       !Number(*Spec,TEXT("schema_version"),Version,1,3)||Version!=FMath::FloorToDouble(Version)||
       !Number(Layer,TEXT("schema_version"),LayerVersion,Version,Version)||
       !Number(*Spec,TEXT("instances"),Count,0,Version==3?300000:50000)||Count!=FMath::FloorToDouble(Count)||
       !(*Features)->TryGetObjectField(TEXT("ground_materials"),Ground))return Invalid();
    auto Matches=[&](const TCHAR* Key,const FString& Expected){FString Actual;return Layer->TryGetStringField(Key,Actual)&&Actual==Expected;};
    const TSharedPtr<FJsonObject> *CorePtr=nullptr,*MasksPtr=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("ground_materials"),CorePtr)||!(*Ground)->TryGetObjectField(TEXT("masks"),MasksPtr))return Invalid();
    const auto Core=*CorePtr;const auto Masks=*MasksPtr;
    if(!Matches(TEXT("source_features_sha256"),(*Features)->GetStringField(TEXT("sha256")))||
       !Matches(TEXT("source_land_mesh_sha256"),(*Context)->GetObjectField(TEXT("meshes"))->GetObjectField(TEXT("land"))->GetStringField(TEXT("sha256")))||
       !Matches(TEXT("source_context_base_sha256"),Masks->GetObjectField(TEXT("base"))->GetStringField(TEXT("sha256")))||
       !Matches(TEXT("source_context_natural_sha256"),Masks->GetObjectField(TEXT("natural"))->GetStringField(TEXT("sha256")))||
       !Matches(TEXT("source_core_base_sha256"),Core->GetStringField(TEXT("mask_sha256"))))return Invalid();
    const TSharedPtr<FJsonObject>* Natural=nullptr;
    FString NaturalHash;const bool HasNatural=Core->TryGetObjectField(TEXT("natural_surfaces"),Natural);
    const bool HasReference=Layer->TryGetStringField(TEXT("source_core_natural_sha256"),NaturalHash);
    if(HasNatural!=HasReference||(HasNatural&&NaturalHash!=(*Natural)->GetStringField(TEXT("sha256"))))return Invalid();
    TArray<uint8> CatalogBytes;uint8 CatalogHash[SHA256_DIGEST_LENGTH];FString CatalogText;TArray<TSharedPtr<FJsonValue>> Catalog;
    const FString CatalogPath=Version==1?TEXT("data/assets/shrub_catalog.json"):TEXT("data/assets/understory_catalog.json");
    const int32 CatalogCount=Version==1?8:12;
    if(!FFileHelper::LoadFileToArray(CatalogBytes,*(FPaths::ProjectDir()/CatalogPath))||
       !SHA256(CatalogBytes.GetData(),CatalogBytes.Num(),CatalogHash)||!Matches(TEXT("asset_catalog_sha256"),BytesToHex(CatalogHash,SHA256_DIGEST_LENGTH).ToLower()))return Invalid();
    FFileHelper::BufferToString(CatalogText,CatalogBytes.GetData(),CatalogBytes.Num());
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(CatalogText),Catalog)||Catalog.Num()!=CatalogCount)return Invalid();
    const TArray<TSharedPtr<FJsonValue>>* Instances=nullptr;
    if(!Layer->TryGetArrayField(TEXT("instances"),Instances)||Instances->Num()!=int32(Count))return Invalid();
    if(Version==3) {
        const TArray<TSharedPtr<FJsonValue>>* Columns=nullptr;const TSharedPtr<FJsonObject>* Streaming=nullptr;
        const TCHAR* Expected[]={TEXT("id"),TEXT("east_m"),TEXT("north_m"),TEXT("up_m"),TEXT("variant"),TEXT("scale"),TEXT("yaw_deg"),TEXT("wind_phase"),TEXT("embed_m"),TEXT("surface_0_core_1_context")};
        if(!Layer->TryGetArrayField(TEXT("packed_columns"),Columns)||Columns->Num()!=10||!Layer->TryGetObjectField(TEXT("streaming"),Streaming))return Invalid();
        for(int I=0;I<10;++I){FString Column;if(!(*Columns)[I]->TryGetString(Column)||Column!=Expected[I])return Invalid();}
        double Setting=0;if(!Number(*Streaming,TEXT("radius_m"),Setting,180,180)||!Number(*Streaming,TEXT("selection_step_m"),Setting,16,16)||!Number(*Streaming,TEXT("max_active_instances"),Setting,20000,20000))return Invalid();
    }
    TArray<UHierarchicalInstancedStaticMeshComponent*> Groups;Groups.Init(nullptr,CatalogCount);
    TArray<UStaticMesh*> LegacyMeshes;LegacyMeshes.Init(nullptr,CatalogCount); // placement mesh (render mesh may be its opaque v3 cut copy)
    TSet<FString> Ids;
    for(const auto& Value:*Instances) {
        TSharedPtr<FJsonObject> Item;
        if(Version==3) {
            const TArray<TSharedPtr<FJsonValue>>* Row=nullptr;
            if(!Value->TryGetArray(Row)||Row->Num()!=10)return Invalid();
            FString PackedId;double V[9];if(!(*Row)[0]->TryGetString(PackedId))return Invalid();
            for(int I=0;I<9;++I)if(!(*Row)[I+1]->TryGetNumber(V[I])||!FMath::IsFinite(V[I]))return Invalid();
            if(V[3]<0||V[3]>=CatalogCount||V[3]!=FMath::FloorToDouble(V[3])||(V[8]!=0&&V[8]!=1))return Invalid();
            const auto Asset=Catalog[int32(V[3])]->AsObject();Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("id"),PackedId);
            TArray<TSharedPtr<FJsonValue>> Position;for(int I=0;I<3;++I)Position.Add(MakeShared<FJsonValueNumber>(V[I]));Item->SetArrayField(TEXT("position_enu_m"),Position);
            Item->SetNumberField(TEXT("variant"),V[3]);Item->SetNumberField(TEXT("scale"),V[4]);Item->SetNumberField(TEXT("yaw_deg"),V[5]);
            Item->SetNumberField(TEXT("wind_phase"),V[6]);Item->SetNumberField(TEXT("embed_m"),V[7]);Item->SetStringField(TEXT("surface"),V[8]==0?TEXT("core"):TEXT("context"));
            Item->SetNumberField(TEXT("height_m"),Asset->GetNumberField(TEXT("height_m"))*V[4]);
            Item->SetNumberField(TEXT("footprint_radius_m"),Asset->GetNumberField(TEXT("footprint_radius_m"))*V[4]+.05);
        } else {
            const TSharedPtr<FJsonObject>* Object=nullptr;if(!Value->TryGetObject(Object))return Invalid();Item=*Object;
        }
        double Variant=0,Scale=0,HeightM=0,Yaw=0,Phase=0,Footprint=0;FString Id,Surface;
        const TArray<TSharedPtr<FJsonValue>>* P=nullptr;
        if(!Item||!Number(Item,TEXT("variant"),Variant,0,CatalogCount-1)||Variant!=FMath::FloorToDouble(Variant)||
           !Number(Item,TEXT("scale"),Scale,.1,Version==3?3:2)||!Number(Item,TEXT("height_m"),HeightM,.01,4)||
           !Number(Item,TEXT("yaw_deg"),Yaw,0,360)||!Number(Item,TEXT("wind_phase"),Phase,0,1)||
           !Number(Item,TEXT("footprint_radius_m"),Footprint,.01,4)||!Item->TryGetStringField(TEXT("id"),Id)||Id.IsEmpty()||Ids.Contains(Id)||
           !Item->TryGetStringField(TEXT("surface"),Surface)||(Surface!=TEXT("core")&&Surface!=TEXT("context"))||
           !Item->TryGetArrayField(TEXT("position_enu_m"),P)||P->Num()!=3)return Invalid();
        double XYZ[3];for(int I=0;I<3;++I)if(!(*P)[I]->TryGetNumber(XYZ[I])||!FMath::IsFinite(XYZ[I])||FMath::Abs(XYZ[I])>15000)return Invalid();
        if(FMath::Abs(XYZ[0])>2000||FMath::Abs(XYZ[1])>2000)return Invalid();
        const bool InCore=XYZ[0]>=GrassTerrainWest&&XYZ[0]<=GrassTerrainEast&&XYZ[1]>=GrassTerrainSouth&&XYZ[1]<=GrassTerrainNorth;
        if(InCore!=(Surface==TEXT("core")))return Invalid();
        Ids.Add(Id);const int Index=int32(Variant);const auto Asset=Catalog[Index]->AsObject();auto*& Group=Groups[Index];
        if(!Group) {
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Asset->GetStringField(TEXT("mesh")));
            if(!Mesh||!Mesh->HasValidNaniteData()||FMath::Abs(Mesh->GetBounds().BoxExtent.Z*.02-Asset->GetNumberField(TEXT("height_m")))>.0001)return Invalid();
            UStaticMesh* Render=TruthOpaqueVegV3::RenderMesh(LoadedScene,Mesh);LegacyMeshes[Index]=Mesh;
            auto* Material=UMaterialInstanceDynamic::Create(Render->GetMaterial(0),this);if(!Material)return Invalid();ShrubMaterials.Add(Material);
            Group=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);Group->SetStaticMesh(Render);Group->SetMaterial(0,Material);
            Group->SetMobility(EComponentMobility::Movable);Group->SetupAttachment(RootComponent);Group->SetCollisionEnabled(ECollisionEnabled::NoCollision);
            Group->NumCustomDataFloats=3;Group->SetCullDistances(Index>=4?10000:30000,Index>=4?16000:50000);
            Group->bAutoRebuildTreeOnInstanceChanges=false;Group->SetBoundsScale(1.1f);Group->RegisterComponent();SceneComponents.Add(Group);
        }
        if(FMath::Abs(Asset->GetNumberField(TEXT("height_m"))*Scale-HeightM)>.0001||
           FMath::Abs(Asset->GetNumberField(TEXT("footprint_radius_m"))*Scale+.05-Footprint)>.0001)return Invalid();
        const auto Bounds=LegacyMeshes[Index]->GetBounds();const double Minimum=Bounds.Origin.Z-Bounds.BoxExtent.Z;
        const double GroundZ=InCore?RenderedTerrainHeight(XYZ[0]*100,-XYZ[1]*100):XYZ[2]*100;
        double Embed=FMath::Min(3.,HeightM*3.);
        if(Version>=2) {
            double EmbedM=0;
            if(!Number(Item,TEXT("embed_m"),EmbedM,.001,FMath::Min(.15,HeightM*.20)))return Invalid();
            Embed=EmbedM*100;
        }
        const FVector Location(XYZ[0]*100,-XYZ[1]*100,GroundZ-Embed-Minimum*Scale);
        if(Version==3) {
            FUnderstoryCandidate C;C.Transform=FTransform(FRotator(0,Yaw,0),Location,FVector(Scale));C.Id=Id;C.Surface=Surface;C.Group=Index;
            C.Phase=Phase;C.HeightCm=HeightM*100;C.AnchorCm=GroundZ-Embed;C.EmbedM=Embed*.01;
            const int32 N=UnderstoryCandidates.Add(MoveTemp(C));UnderstoryCells.FindOrAdd(FIntPoint(FMath::FloorToInt(XYZ[0]/64),FMath::FloorToInt(XYZ[1]/64))).Add(N);
            continue;
        }
        const int Instance=Group->AddInstance(FTransform(FRotator(0,Yaw,0),Location,FVector(Scale)),true);
        Group->SetCustomDataValue(Instance,0,Phase,false);Group->SetCustomDataValue(Instance,1,HeightM*100,false);Group->SetCustomDataValue(Instance,2,GroundZ-Embed,false);
        auto Audit=MakeShared<FJsonObject>();Audit->SetStringField(TEXT("id"),Id);Audit->SetStringField(TEXT("surface"),Surface);
        Audit->SetNumberField(TEXT("east_m"),XYZ[0]);Audit->SetNumberField(TEXT("north_m"),XYZ[1]);Audit->SetNumberField(TEXT("origin_up_m"),Location.Z*.01);
        Audit->SetNumberField(TEXT("scale"),Scale);Audit->SetNumberField(TEXT("height_m"),HeightM);Audit->SetNumberField(TEXT("yaw_deg"),Yaw);
        Audit->SetNumberField(TEXT("wind_phase"),Phase);Audit->SetNumberField(TEXT("mesh_minimum_z_m"),Minimum*.01);Audit->SetNumberField(TEXT("embed_m"),Embed*.01);
        Audit->SetStringField(TEXT("mesh"),Group->GetStaticMesh()->GetPathName());UnderstoryAudit.Add(MakeShared<FJsonValueObject>(Audit));
    }
    TArray<TSharedPtr<FJsonValue>> Assets;
    for(auto* Group:Groups)if(Group) {
        Group->bAutoRebuildTreeOnInstanceChanges=true;Group->BuildTreeIfOutdated(false,true);Group->MarkRenderStateDirty();
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("mesh"),Group->GetStaticMesh()->GetPathName());Row->SetNumberField(TEXT("instances"),Group->GetInstanceCount());Assets.Add(MakeShared<FJsonValueObject>(Row));
    }
    UnderstoryProvenance=MakeShared<FJsonObject>();UnderstoryProvenance->SetStringField(TEXT("source_file"),Path);UnderstoryProvenance->SetStringField(TEXT("source_sha256"),Hash);
    UnderstoryProvenance->SetArrayField(TEXT("assets"),Assets);UnderstoryProvenance->SetNumberField(TEXT("instances"),UnderstoryAudit.Num());
    UnderstoryProvenance->SetStringField(TEXT("asset_catalog_sha256"),Layer->GetStringField(TEXT("asset_catalog_sha256")));
    UnderstoryProvenance->SetBoolField(TEXT("wind_enabled"),bShrubWindEnabled);UnderstoryProvenance->SetNumberField(TEXT("fixed_wind_time_s"),FixedShrubTimeS);
    UnderstoryProvenance->SetStringField(TEXT("scope"),TEXT("Inferred CC0 low woody cover; same explicit-clock shrub wind, no collision or tracked targets. Core follows rendered terrain; context follows hashed display mesh."));
    if(Version==3) {
        for(auto* Group:Groups)UnderstoryGroups.Add(Group);
        UnderstoryProvenance->SetNumberField(TEXT("prepared_candidates"),UnderstoryCandidates.Num());
        UnderstoryProvenance->SetNumberField(TEXT("stream_radius_m"),180);UnderstoryProvenance->SetNumberField(TEXT("max_active_instances"),20000);
        UnderstoryProvenance->SetStringField(TEXT("selection_model"),TEXT("16 m camera grid, 180 m radius, nearest 20000 prepared plants. Deterministic source-index tie break; complete rebuild on grid transitions. No observed species or density claim."));
    }
    UpdateShrubs(0);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_UNDERSTORY_READY instances=%d sha256=%s"),Version==3?UnderstoryActiveIndices.Num():UnderstoryAudit.Num(),*Hash);return true;
}

void ATruthSimulation::UpdateUnderstory() {
    UpdateUnderstoryV2();
    if(UnderstoryCandidates.IsEmpty()||!OverviewCamera||!UnderstoryProvenance.IsValid())return;
    const auto Camera=OverviewCamera->GetActorLocation();
    const FIntPoint Selection(FMath::RoundToInt(Camera.X/1600),FMath::RoundToInt(-Camera.Y/1600));
    if(Selection==UnderstorySelection)return;
    const double Started=FPlatformTime::Seconds();
    const double E=Selection.X*16.,N=Selection.Y*16.;TArray<int32> Chosen;
    for(int X=FMath::FloorToInt((E-180)/64);X<=FMath::FloorToInt((E+180)/64);++X)
        for(int Y=FMath::FloorToInt((N-180)/64);Y<=FMath::FloorToInt((N+180)/64);++Y)
            if(const auto* Cell=UnderstoryCells.Find(FIntPoint(X,Y)))for(int I:*Cell) {
                if(UnderstoryV2.IsValid()&&UnderstoryCandidates[I].Surface==TEXT("core"))continue;   // the core is understory v2's
                const auto P=UnderstoryCandidates[I].Transform.GetLocation();
                if(FMath::Square(P.X*.01-E)+FMath::Square(-P.Y*.01-N)<=180*180)Chosen.Add(I);
            }
    auto Distance=[&](int I){const auto P=UnderstoryCandidates[I].Transform.GetLocation();return FMath::Square(P.X*.01-E)+FMath::Square(-P.Y*.01-N);};
    Chosen.Sort([&](int A,int B){const double DA=Distance(A),DB=Distance(B);return DA==DB?A<B:DA<DB;});
    const int Eligible=Chosen.Num();if(Chosen.Num()>20000)Chosen.SetNum(20000,EAllowShrinking::No);
    Chosen.Sort();UnderstoryAudit.Empty();
    for(auto& Group:UnderstoryGroups)if(Group){Group->bAutoRebuildTreeOnInstanceChanges=false;Group->ClearInstances();}
    for(int I:Chosen) {
        const auto& C=UnderstoryCandidates[I];auto* Group=UnderstoryGroups[C.Group].Get();
        const int Instance=Group->AddInstance(C.Transform,true);
        Group->SetCustomDataValue(Instance,0,C.Phase,false);Group->SetCustomDataValue(Instance,1,C.HeightCm,false);Group->SetCustomDataValue(Instance,2,C.AnchorCm,false);
    }
    TArray<TSharedPtr<FJsonValue>> Assets;
    for(auto& Group:UnderstoryGroups)if(Group) {
        Group->bAutoRebuildTreeOnInstanceChanges=true;Group->BuildTreeIfOutdated(false,true);Group->MarkRenderStateDirty();
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("mesh"),Group->GetStaticMesh()->GetPathName());Row->SetNumberField(TEXT("instances"),Group->GetInstanceCount());Assets.Add(MakeShared<FJsonValueObject>(Row));
    }
    UnderstorySelection=Selection;UnderstoryProvenance->SetArrayField(TEXT("assets"),Assets);UnderstoryProvenance->SetNumberField(TEXT("instances"),Chosen.Num());
    UnderstoryProvenance->SetNumberField(TEXT("selection_east_m"),E);UnderstoryProvenance->SetNumberField(TEXT("selection_north_m"),N);
    UnderstoryProvenance->SetNumberField(TEXT("budget_omitted"),Eligible-Chosen.Num());
    FString Canonical;for(int I:Chosen)Canonical+=FString::Printf(TEXT("%d\n"),I);
    FTCHARToUTF8 Utf8(*Canonical);uint8 SelectionHash[SHA256_DIGEST_LENGTH];SHA256(reinterpret_cast<const uint8*>(Utf8.Get()),Utf8.Length(),SelectionHash);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_UNDERSTORY_STREAM candidates=%d active=%d omitted=%d centre=%.0f,%.0f sha256=%s rebuild_ms=%.3f"),UnderstoryCandidates.Num(),Chosen.Num(),Eligible-Chosen.Num(),E,N,*BytesToHex(SelectionHash,SHA256_DIGEST_LENGTH).ToLower(),(FPlatformTime::Seconds()-Started)*1000);
    UnderstoryActiveIndices=MoveTemp(Chosen);
}

TArray<TSharedPtr<FJsonValue>> ATruthSimulation::UnderstoryRenderAudit() const {
    if(UnderstoryCandidates.IsEmpty())return UnderstoryAudit;
    TArray<TSharedPtr<FJsonValue>> Rows;Rows.Reserve(UnderstoryActiveIndices.Num());
    int32 Offsets[12]={};
    for(int I:UnderstoryActiveIndices) {
        const auto& C=UnderstoryCandidates[I];const auto* Group=UnderstoryGroups[C.Group].Get();
        const int32 Instance=Offsets[C.Group]++;FTransform Actual;
        if(!Group->GetInstanceTransform(Instance,Actual,true)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_UNDERSTORY_INVALID audit transform"));return {};}
        const auto P=Actual.GetLocation();const auto B=Group->GetStaticMesh()->GetBounds();
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("id"),C.Id);Row->SetStringField(TEXT("surface"),C.Surface);
        Row->SetNumberField(TEXT("source_index"),I);Row->SetNumberField(TEXT("east_m"),P.X*.01);Row->SetNumberField(TEXT("north_m"),-P.Y*.01);Row->SetNumberField(TEXT("origin_up_m"),P.Z*.01);
        Row->SetNumberField(TEXT("scale"),Actual.GetScale3D().X);Row->SetNumberField(TEXT("height_m"),Group->PerInstanceSMCustomData[Instance*3+1]*.01);
        Row->SetNumberField(TEXT("yaw_deg"),Actual.Rotator().Yaw);Row->SetNumberField(TEXT("wind_phase"),Group->PerInstanceSMCustomData[Instance*3]);Row->SetNumberField(TEXT("embed_m"),C.EmbedM);
        Row->SetNumberField(TEXT("mesh_minimum_z_m"),(B.Origin.Z-B.BoxExtent.Z)*.01);Row->SetStringField(TEXT("mesh"),Group->GetStaticMesh()->GetPathName());
        Rows.Add(MakeShared<FJsonValueObject>(Row));
    }
    return Rows;
}
