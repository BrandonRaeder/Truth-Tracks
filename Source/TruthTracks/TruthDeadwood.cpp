#include "TruthSimulation.h"
#include "TruthInlandWaterV4.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInterface.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString Digest(const TArray<uint8>& Bytes){uint8 H[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),H);return BytesToHex(H,sizeof(H)).ToLower();}
bool Number(const TSharedPtr<FJsonObject>& O,const TCHAR* K,double& V,double Lo,double Hi){return O->TryGetNumberField(K,V)&&FMath::IsFinite(V)&&V>=Lo&&V<=Hi;}
bool Values(const TSharedPtr<FJsonObject>& O,const TCHAR* K,int Count,TArray<double>& Out,double Bound){
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!O->TryGetArrayField(K,A)||A->Num()!=Count)return false;
    for(const auto& Item:*A){double V;if(!Item->TryGetNumber(V)||!FMath::IsFinite(V)||FMath::Abs(V)>Bound)return false;Out.Add(V);}return true;
}
TArray<TSharedPtr<FJsonValue>> Array(std::initializer_list<double> Values){TArray<TSharedPtr<FJsonValue>> Out;for(double V:Values)Out.Add(MakeShared<FJsonValueNumber>(V));return Out;}
}

bool ATruthSimulation::BuildDeadwood() {
    DeadwoodAudit.Empty();const TSharedPtr<FJsonObject>* Spec=nullptr;if(!LoadedScene->TryGetObjectField(TEXT("deadwood"),Spec))return true;
    auto Invalid=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_DEADWOOD_INVALID"));return false;};
    double Version;FString Expected;const TArray<TSharedPtr<FJsonValue>>* Items=nullptr;
    // schema 1: two CC0 logs (deadwood_catalog.json, <= 2000); schema 2 (tools/prepare_deadwood_v2.py): logs, stumps and fallen
    // branches (deadwood_catalog_v2.json, <= 40000; Nanite HISM per variant).
    if(!Number(*Spec,TEXT("schema_version"),Version,1,2)||!(*Spec)->TryGetArrayField(TEXT("instances"),Items)||Items->Num()>(Version==2?40000:2000)||!TerrainData)return Invalid();
    TArray<uint8> TerrainBytes;
    auto AppendDouble=[&](double V){static_assert(PLATFORM_LITTLE_ENDIAN,"Deadwood signature uses little-endian doubles");TerrainBytes.Append(reinterpret_cast<const uint8*>(&V),sizeof(V));};
    for(const TCHAR* K:{TEXT("width"),TEXT("height"),TEXT("west_m"),TEXT("east_m"),TEXT("south_m"),TEXT("north_m")})AppendDouble(TerrainData->GetNumberField(K));
    for(const auto& H:TerrainData->GetArrayField(TEXT("heights_m")))AppendDouble(H->AsNumber());
    if(!(*Spec)->TryGetStringField(TEXT("terrain_sha256"),Expected)||Expected!=Digest(TerrainBytes))return Invalid();
    const TSharedPtr<FJsonObject> *Ground=nullptr,*Natural=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("ground_materials"),Ground)||!(*Spec)->TryGetStringField(TEXT("ground_sha256"),Expected)||Expected!=(*Ground)->GetStringField(TEXT("mask_sha256")))return Invalid();
    const bool HasNatural=(*Ground)->TryGetObjectField(TEXT("natural_surfaces"),Natural),HasHash=(*Spec)->TryGetStringField(TEXT("natural_sha256"),Expected);
    if(HasNatural!=HasHash||(HasNatural&&Expected!=(*Natural)->GetStringField(TEXT("sha256"))))return Invalid();
    TArray<uint8> Bytes;FString Text;TArray<TSharedPtr<FJsonValue>> Catalog;
    if(!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/(Version==2?TEXT("data/assets/deadwood_catalog_v2.json"):TEXT("data/assets/deadwood_catalog.json"))))||Bytes.Num()>1024*1024||
        !(*Spec)->TryGetStringField(TEXT("asset_catalog_sha256"),Expected)||Expected!=Digest(Bytes))return Invalid();
    FFileHelper::BufferToString(Text,Bytes.GetData(),Bytes.Num());
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Catalog)||(Version==1?Catalog.Num()!=2:(Catalog.Num()<2||Catalog.Num()>16)))return Invalid();
    const int32 Variants=Catalog.Num();TArray<UHierarchicalInstancedStaticMeshComponent*> Groups;Groups.Init(nullptr,Variants);TSet<FString> Ids;
    // The layer is fitted to the runtime terrain triangles WITHOUT the inland_water_v3 bank sub-grid (its terrain hash
    // binds heights + overrides only): where banks were shaped later the log floats above a lowered bank or sits in the
    // water (tools/scene_qa_v1.py object_floating / object_in_water). Re-base on the shaped bank; none under water.
    auto Triangle=[this](double X,double Y)->double{
        if(GrassHeightGrid.IsEmpty()||bNativeTerrainActive)return RenderedTerrainHeight(X,Y);
        const int W=GrassTerrainWidth,H=GrassTerrainHeight;
        const double U=FMath::Clamp((X/100-GrassTerrainWest)/(GrassTerrainEast-GrassTerrainWest),0.,1.)*(W-1),V=FMath::Clamp((GrassTerrainNorth+Y/100)/(GrassTerrainNorth-GrassTerrainSouth),0.,1.)*(H-1);
        const int IX=FMath::Min(int(U),W-2),IY=FMath::Min(int(V),H-2);const double F=U-IX,G=V-IY;
        const double A=GrassHeightGrid[IY*W+IX],B=GrassHeightGrid[IY*W+IX+1],C=GrassHeightGrid[(IY+1)*W+IX],D=GrassHeightGrid[(IY+1)*W+IX+1];
        return F+G<=1?A*(1-F-G)+B*F+C*G:B*(1-G)+C*(1-F)+D*(F+G-1);
    };
    int32 BankRebased=0,Submerged=0;
    for(const auto& Value:*Items) {
        const TSharedPtr<FJsonObject>* Object=nullptr;if(!Value->TryGetObject(Object))return Invalid();const auto Item=*Object;
        TArray<double> P,Q;double Variant,Scale,NativeUp;FString Id;
        if(!Values(Item,TEXT("position_enu_m"),3,P,15000)||!Values(Item,TEXT("quaternion_ue"),4,Q,1)||
            !Number(Item,TEXT("native_up_m"),NativeUp,-15000,15000)||!Number(Item,TEXT("variant"),Variant,0,Variants-1)||Variant!=FMath::FloorToDouble(Variant)||
            !Number(Item,TEXT("scale"),Scale,Version==2?.3:.5,2)||!Item->TryGetStringField(TEXT("id"),Id)||Id.IsEmpty()||Ids.Contains(Id))return Invalid();
        if(P[0]<GrassTerrainWest||P[0]>GrassTerrainEast||P[1]<GrassTerrainSouth||P[1]>GrassTerrainNorth)return Invalid();
        FQuat Rotation(Q[0],Q[1],Q[2],Q[3]);if(FMath::Abs(Rotation.SizeSquared()-1)>1e-6)return Invalid();Ids.Add(Id);
        auto*& Group=Groups[int(Variant)];const auto Asset=Catalog[int(Variant)]->AsObject();
        if(!Group){
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Asset->GetStringField(TEXT("mesh")));TArray<double> D;
            if(!Mesh||!Mesh->HasValidNaniteData()||!Values(Asset,TEXT("dimensions_m"),3,D,20)||
                !FVector(D[0],D[1],D[2]).Equals(Mesh->GetBounds().BoxExtent*.02,.001)||Asset->GetStringField(TEXT("mesh_revision_guid"))!=Mesh->GetLightingGuid().ToString(EGuidFormats::DigitsWithHyphens))return Invalid();
            Group=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);Group->SetStaticMesh(Mesh);Group->SetMobility(EComponentMobility::Static);
            // schema 2: decay / moss material (tools/author_deadwood_v2_material.py, M_DeadwoodV2_<mesh>; per-instance custom data
            // 0 moss cover, 1 decay stage 0-3). Missing material: the scan's own material, no custom data effect.
            if(Version==2){Group->NumCustomDataFloats=2;if(auto* M=LoadObject<UMaterialInterface>(nullptr,*FString::Printf(TEXT("/Game/Nature/Deadwood/M_DeadwoodV2_%s.M_DeadwoodV2_%s"),*Mesh->GetName(),*Mesh->GetName())))Group->SetMaterial(0,M);}
            Group->SetupAttachment(RootComponent);Group->SetCollisionEnabled(ECollisionEnabled::NoCollision);Group->bAutoRebuildTreeOnInstanceChanges=false;
            Group->RegisterComponent();SceneComponents.Add(Group);
        }
        FVector Position(P[0]*100,-P[1]*100,(bNativeTerrainActive?NativeUp:P[2])*100);
        if(!bNativeTerrainActive) {
            const double Shaped=RenderedTerrainHeight(Position.X,Position.Y),Delta=Shaped-Triangle(Position.X,Position.Y);
            if(truthinland4::Submerged(Position.X,Position.Y,Shaped)){++Submerged;continue;}
            if(FMath::Abs(Delta)>1){Position.Z+=Delta;++BankRebased;}
        }
        double Moss=0,Decay=0,ScaleZ=1;Item->TryGetNumberField(TEXT("moss"),Moss);Item->TryGetNumberField(TEXT("decay"),Decay);Item->TryGetNumberField(TEXT("scale_z"),ScaleZ);
        ScaleZ=FMath::Clamp(ScaleZ,.5,1.);
        const int Index=Group->AddInstance(FTransform(Rotation,Position,FVector(Scale,Scale,Scale*ScaleZ)),true);FTransform Actual;
        if(Group->NumCustomDataFloats>=2){Group->SetCustomDataValue(Index,0,float(FMath::Clamp(Moss,0.,1.)),false);Group->SetCustomDataValue(Index,1,float(FMath::Clamp(Decay,0.,3.)),false);}
        if(!Group->GetInstanceTransform(Index,Actual,true))return Invalid();const auto A=Actual.GetLocation();const auto R=Actual.GetRotation();
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("id"),Id);Row->SetNumberField(TEXT("variant"),Variant);Row->SetStringField(TEXT("mesh"),Group->GetStaticMesh()->GetPathName());
        Row->SetArrayField(TEXT("position_enu_m"),Array({A.X*.01,-A.Y*.01,A.Z*.01}));Row->SetArrayField(TEXT("quaternion_ue"),Array({R.X,R.Y,R.Z,R.W}));
        Row->SetNumberField(TEXT("scale"),Actual.GetScale3D().X);DeadwoodAudit.Add(MakeShared<FJsonValueObject>(Row));
    }
    for(auto* Group:Groups)if(Group){Group->bAutoRebuildTreeOnInstanceChanges=true;Group->BuildTreeIfOutdated(false,true);Group->MarkRenderStateDirty();}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_DEADWOOD_READY instances=%d native=%d bank_rebased=%d submerged=%d"),DeadwoodAudit.Num(),bNativeTerrainActive,BankRebased,Submerged);return true;
}

void ATruthSimulation::SaveDeadwoodAudit() const {
    if(!LoadedScene->HasField(TEXT("deadwood"))||RunDirectory.IsEmpty())return;
    auto Root=MakeShared<FJsonObject>();Root->SetArrayField(TEXT("instances"),DeadwoodAudit);Root->SetBoolField(TEXT("native_terrain"),bNativeTerrainActive);
    Root->SetObjectField(TEXT("source"),LoadedScene->GetObjectField(TEXT("deadwood")));FString Text;FJsonSerializer::Serialize(Root,TJsonWriterFactory<>::Create(&Text));
    FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("deadwood_initial.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
