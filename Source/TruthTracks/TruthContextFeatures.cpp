#include "TruthSimulation.h"
#include "TruthFloatingParts.h"
#include "TruthBuildingMaterialV2.h"
#include "TruthWallAppearance.h"
#include "TruthRoofSurface.h"
#include "TruthUrbanTreeSway.h"
#include "TruthTreePalette.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "TruthMeshPartition.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/Crc.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
// Context (surrounding-building collar) display bounds: the largest tier of tools/context_budget_v1.py (opt-in `city`:
// 120,000 structures, 8 M vertices, 192 MiB); the default `standard` tier stays at 30,000 / 2 M / 48 MiB by construction.
constexpr int64 TruthContextMaxBytes=192ll*1024*1024;
constexpr int32 TruthContextMaxStructures=120000;
constexpr int64 TruthContextMaxVertices=8000000;
bool Row(const TSharedPtr<FJsonValue>& Value,int32 Count,TArray<double>& Result) {
    const TArray<TSharedPtr<FJsonValue>>* Values=nullptr;
    if(!Value||!Value->TryGetArray(Values)||Values->Num()!=Count)return false;
    Result.Empty();
    for(const auto& X:*Values){double N=0;if(!X||!X->TryGetNumber(N)||!FMath::IsFinite(N)||FMath::Abs(N)>50000)return false;Result.Add(N);}
    return true;
}
}

bool ATruthSimulation::BuildContextFeatures() {
    const auto Context=LoadedScene->GetObjectField(TEXT("surroundings"));const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Context->TryGetObjectField(TEXT("features"),Spec))return true;
    FString Stage=TEXT("metadata");auto Fail=[&Stage](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_CONTEXT_FEATURES_INVALID stage=%s"),*Stage);return false;};
    FString Relative,Expected;double Version=0;
    if(!(*Spec)->TryGetStringField(TEXT("file"),Relative)||!(*Spec)->TryGetStringField(TEXT("sha256"),Expected)||Expected.Len()!=64||!(*Spec)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1)return Fail();
    FString Directory=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/context_features/"));FPaths::MakeStandardFilename(Directory);if(!Directory.EndsWith(TEXT("/")))Directory+=TEXT("/");
    FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Relative);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);
    const int64 Size=IFileManager::Get().FileSize(*Path);TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];FString Text;TSharedPtr<FJsonObject> Data;
    if(!Path.StartsWith(Directory)||Size<2||Size>TruthContextMaxBytes||!FFileHelper::LoadFileToArray(Bytes,*Path)||!SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=Expected)return Fail();
    FFileHelper::BufferToString(Text,Bytes.GetData(),Bytes.Num());
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Data)||!Data)return Fail();
    double Lat=0,Lon=0,Origin=0,Radius=0;bool Display=false;
    if(!Data->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!Data->TryGetBoolField(TEXT("display_only"),Display)||!Display||
       !Data->TryGetNumberField(TEXT("latitude"),Lat)||!Data->TryGetNumberField(TEXT("longitude"),Lon)||!Data->TryGetNumberField(TEXT("origin_altitude_m"),Origin)||
       !FMath::IsNearlyEqual(Lat,Latitude,1e-8)||!FMath::IsNearlyEqual(Lon,Longitude,1e-8)||!FMath::IsNearlyEqual(Origin,WaterOriginM,1e-5)||
       !Data->TryGetNumberField(TEXT("radius_m"),Radius)||!FMath::IsFinite(Radius)||Radius<1000||Radius>5000)return Fail();
    const TArray<TSharedPtr<FJsonValue>>* Structures=nullptr;const TArray<TSharedPtr<FJsonValue>>* Trees=nullptr;
    if(!Data->TryGetArrayField(TEXT("buildings"),Structures)||Structures->Num()>TruthContextMaxStructures||!Data->TryGetArrayField(TEXT("trees"),Trees)||Trees->Num()>120000)return Fail();
    // canopy_trees_v1 (TruthCanopyTrees.cpp) regenerates the context-ring trees from canopy height; skip the lattice trees.
    static const TArray<TSharedPtr<FJsonValue>> NoContextTrees;const TSharedPtr<FJsonObject>* CanopyV1=nullptr;bool ReplaceTrees=false;
    if(LoadedScene->TryGetObjectField(TEXT("canopy_trees_v1"),CanopyV1)&&(*CanopyV1)->TryGetBoolField(TEXT("replace_context_trees"),ReplaceTrees)&&ReplaceTrees&&!FParse::Param(FCommandLine::Get(),TEXT("TTNoCanopyV1")))Trees=&NoContextTrees;
    const TSharedPtr<FJsonObject>* Source=nullptr;FString LandHash;
    if(!Data->TryGetObjectField(TEXT("source"),Source)||!(*Source)->TryGetStringField(TEXT("land_mesh_sha256"),LandHash)||LandHash!=Context->GetObjectField(TEXT("meshes"))->GetObjectField(TEXT("land"))->GetStringField(TEXT("sha256")))return Fail();
    auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_ContextBuilding.M_ContextBuilding"));if(!Template)return Fail();
    const TSharedPtr<FJsonObject> *RoofImagery=nullptr,*RoofContext=nullptr; // roof imagery v1 (opt-in): per-building context variety + imagery roof palette
    if(LoadedScene->TryGetObjectField(TEXT("roof_imagery_v1"),RoofImagery)&&(*RoofImagery)->TryGetObjectField(TEXT("context"),RoofContext)){if(auto* V3=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Buildings/RoofV3/M_ContextBuildingV3.M_ContextBuildingV3")))Template=V3;else RoofContext=nullptr;}
    const bool PreparedWalls=BuildingWallAppearance&&BuildingWallAppearance->Enabled();
    if(BuildingWallAppearance&&!BuildingWallAppearance->MatchesContext(Data))return Fail();
    const bool PreparedRoofs=BuildingRoofSurface&&BuildingRoofSurface->Enabled();
    if(BuildingRoofSurface&&!BuildingRoofSurface->MatchesContext(Data))return Fail();
    TMap<FString,double> HeightDeltas; // buildings v4 (opt-in context_heights_v4): inferred storey heights of unmapped ring buildings
    const TSharedPtr<FJsonObject>* HeightSpec=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("context_heights_v4"),HeightSpec)) {
        Stage=TEXT("context_heights_v4");FString HRel,HSha,HFeat;TArray<uint8> HBytes;uint8 HHash[SHA256_DIGEST_LENGTH];FString HText;TSharedPtr<FJsonObject> HData;const TSharedPtr<FJsonObject>* Deltas=nullptr;
        if(!(*HeightSpec)->TryGetStringField(TEXT("file"),HRel)||!(*HeightSpec)->TryGetStringField(TEXT("sha256"),HSha)||!(*HeightSpec)->TryGetStringField(TEXT("features_sha256"),HFeat)||HFeat.ToLower()!=Expected.ToLower())return Fail();
        FString HPath=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/HRel);FPaths::CollapseRelativeDirectories(HPath);FPaths::MakeStandardFilename(HPath);
        if(!HPath.StartsWith(Directory)||IFileManager::Get().FileSize(*HPath)>16ll*1024*1024||!FFileHelper::LoadFileToArray(HBytes,*HPath)||!SHA256(HBytes.GetData(),HBytes.Num(),HHash)||BytesToHex(HHash,SHA256_DIGEST_LENGTH).ToLower()!=HSha.ToLower())return Fail();
        FFileHelper::BufferToString(HText,HBytes.GetData(),HBytes.Num());
        if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(HText),HData)||!HData||!HData->TryGetObjectField(TEXT("deltas"),Deltas))return Fail();
        for(const auto& Pair:(*Deltas)->Values){double D=0;if(!Pair.Value->TryGetNumber(D)||!FMath::IsFinite(D)||D<-10||D>80)return Fail();HeightDeltas.Add(FString(*Pair.Key),D);}
    }
    TSet<FString> Suppressed; // buildings v5 (opt-in context_suppress_v5): ring entries now built as core buildings (OSM multipolygon relations / their parts)
    const TSharedPtr<FJsonObject>* SuppressSpec=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("context_suppress_v5"),SuppressSpec)) {
        Stage=TEXT("context_suppress_v5");FString SFeat;const TArray<TSharedPtr<FJsonValue>>* Ids=nullptr;
        if(!(*SuppressSpec)->TryGetStringField(TEXT("features_sha256"),SFeat)||SFeat.ToLower()!=Expected.ToLower()||!(*SuppressSpec)->TryGetArrayField(TEXT("ids"),Ids)||Ids->Num()>TruthContextMaxStructures)return Fail();
        for(const auto& Id:*Ids){FString S;if(!Id->TryGetString(S))return Fail();Suppressed.Add(S);}
    }
    struct FWallBuffer {TArray<FVector> V,N;TArray<FVector2D> UV0,UV1;TArray<int32> Tri;TArray<FProcMeshTangent> Tangents;TArray<FLinearColor> Colors;};
    TArray<FWallBuffer> WallBuffers;WallBuffers.SetNum(6);int64 WallVertices=0;
    auto AddWallTriangle=[&](int32 WallRoleIndex,FVector A,FVector B,FVector C,FVector2D UA,FVector2D UB,FVector2D UC,FVector2D GA,FVector2D GB,FVector2D GC,FLinearColor Color) {
        const FVector Normal=FVector::CrossProduct(C-A,B-A).GetSafeNormal();if(Normal.IsNearlyZero())return;
        const FVector2D X=UB-UA,Y=UC-UA;const double Den=X.X*Y.Y-X.Y*Y.X;
        const FVector T=FMath::Abs(Den)<1e-12?(B-A).GetSafeNormal():(((B-A)*Y.Y-(C-A)*X.Y)/Den).GetSafeNormal();
        const FVector Bitangent=FMath::Abs(Den)<1e-12?FVector::CrossProduct(Normal,T):(((C-A)*X.X-(B-A)*Y.X)/Den).GetSafeNormal();
        auto& W=WallBuffers[WallRoleIndex];const int32 Start=W.V.Num();W.V.Append({A,B,C});W.UV0.Append({UA,UB,UC});W.UV1.Append({GA,GB,GC});W.Tri.Append({Start,Start+1,Start+2});
        for(int32 J=0;J<3;++J){W.N.Add(Normal);W.Tangents.Add(FProcMeshTangent(T,FVector::DotProduct(FVector::CrossProduct(Normal,T),Bitangent)<0));W.Colors.Add(Color);}WallVertices+=3;
    };
    TArray<FWallBuffer> RoofBuffers;RoofBuffers.SetNum(6);int64 RoofVertexCount=0;
    TArray<FVector> V,N;TArray<FVector2D> UV;TArray<FProcMeshTangent> Tangents;TArray<int32> Triangles;TArray<FLinearColor> Colors;
    auto AddTriangle=[&](FVector A,FVector B,FVector C,FVector2D UA,FVector2D UB,FVector2D UC,FLinearColor Color) {
        const FVector Normal=FVector::CrossProduct(C-A,B-A).GetSafeNormal();if(Normal.IsNearlyZero())return;
        const int32 Start=V.Num();V.Append({A,B,C});UV.Append({UA,UB,UC});Triangles.Append({Start,Start+1,Start+2});
        const FVector Along=(B-A).GetSafeNormal();for(int32 J=0;J<3;++J){N.Add(Normal);Tangents.Add(FProcMeshTangent(Along,false));Colors.Add(Color);}
    };
    auto AddRoofTriangle=[&](int32 RoofIndex,FVector A,FVector B,FVector C,FLinearColor Color) {
        if(!PreparedRoofs){AddTriangle(A,B,C,FVector2D(A.X,A.Y)/200,FVector2D(B.X,B.Y)/200,FVector2D(C.X,C.Y)/200,Color);return;}
        const FVector Normal=FVector::CrossProduct(C-A,B-A).GetSafeNormal();if(Normal.IsNearlyZero())return;
        FVector Along=FVector::CrossProduct(FVector::UpVector,Normal).GetSafeNormal();if(Along.IsNearlyZero())Along=FVector::ForwardVector;
        const FVector UpSlope=FVector::CrossProduct(Normal,Along);auto& R=RoofBuffers[RoofIndex];const int32 Start=R.V.Num();R.V.Append({A,B,C});R.Tri.Append({Start,Start+1,Start+2});
        for(const FVector& Point:{A,B,C}){R.UV0.Add(FVector2D(FVector::DotProduct(Point,Along)/100,-FVector::DotProduct(Point,UpSlope)/100));R.UV1.Add(FVector2D::ZeroVector);R.N.Add(Normal);R.Tangents.Add(FProcMeshTangent(Along,true));R.Colors.Add(Color);}RoofVertexCount+=3;
    };
    TSet<FString> Grounded; // floating building:parts (TruthFloatingParts.h): their outline was replaced by parts that only map the top
    if(truthparts::Enabled()){TArray<truthparts::FVolume> Vols;
        for(const auto& Value:*Structures){const auto B=Value->AsObject();if(!B)continue;truthparts::FVolume Vol;const TArray<TSharedPtr<FJsonValue>>* Rings=nullptr;FString Parent;
            if(!B->TryGetStringField(TEXT("id"),Vol.Id)||!B->TryGetArrayField(TEXT("wall_rings"),Rings)||Rings->IsEmpty())continue;
            const TArray<TSharedPtr<FJsonValue>>* Ring=nullptr;if((*Rings)[0]->TryGetArray(Ring))for(const auto& P:*Ring){const TArray<TSharedPtr<FJsonValue>>* X=nullptr;if(P->TryGetArray(X)&&X->Num()>=2)Vol.Box+=FVector2D((*X)[0]->AsNumber(),(*X)[1]->AsNumber());}
            B->TryGetNumberField(TEXT("min_height_m"),Vol.Base);B->TryGetNumberField(TEXT("height_m"),Vol.Top);
            Vol.bEligible=B->TryGetStringField(TEXT("parent_id"),Parent)&&!Parent.IsEmpty()&&Vol.Base>=5;Vols.Add(Vol);}
        Grounded=truthparts::Floating(Vols);if(!Grounded.IsEmpty())UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CONTEXT_PARTS_GROUNDED %d"),Grounded.Num());}
    for(const auto& Value:*Structures) {
        const auto B=Value->AsObject();if(!B)return Fail();double Base=0,Floor=0,Bay=0;
        FString Identity;if(!B->TryGetStringField(TEXT("id"),Identity))return Fail();Stage=TEXT("building ")+Identity;
        if(Suppressed.Contains(Identity))continue;
        const double Phase=double(FCrc::StrCrc32(*Identity)%32768);
        const double Delta=HeightDeltas.FindRef(Identity);
        if(!B->TryGetNumberField(TEXT("base_m"),Base)||!FMath::IsFinite(Base)||FMath::Abs(Base)>15000||!B->TryGetNumberField(TEXT("floor_height_m"),Floor)||!FMath::IsFinite(Floor)||Floor<=0||!B->TryGetNumberField(TEXT("bay_width_m"),Bay)||!FMath::IsFinite(Bay)||Bay<=0)return Fail();
        TArray<double> WallRGB,RoofRGB;if(!Row(B->TryGetField(TEXT("wall_colour")),3,WallRGB)||!Row(B->TryGetField(TEXT("roof_colour")),3,RoofRGB))return Fail();
        for(double C:WallRGB)if(C<0||C>1)return Fail();for(double C:RoofRGB)if(C<0||C>1)return Fail();
        FLinearColor Wall(WallRGB[0],WallRGB[1],WallRGB[2],1),Roof(RoofRGB[0],RoofRGB[1],RoofRGB[2],0);FString WallRole,RoofRole;int32 WallIndex=INDEX_NONE,RoofIndex=INDEX_NONE;
        if(RoofContext&&!PreparedWalls)Wall.A=.52f+.47f*float(FCrc::StrCrc32(*(Identity+TEXT("/style")))%4096)/4095.f; // buildings v4: per-building wall style seed (M_ContextBuildingV3: alpha >= .5 = wall)
        if(PreparedRoofs){if(!FTruthRoofSurface::Read(B,RoofRole,Roof))return Fail();RoofIndex=FTruthRoofSurface::Roles().IndexOfByKey(RoofRole);}
        if(PreparedWalls){if(!FTruthWallAppearance::Read(B,WallRole,Wall))return Fail();WallIndex=FTruthWallAppearance::Roles().IndexOfByKey(WallRole);}
        const TArray<TSharedPtr<FJsonValue>>* Rings=nullptr;if(!B->TryGetArrayField(TEXT("wall_rings"),Rings)||Rings->Num()>300)return Fail();
        const bool bGround=Grounded.Contains(Identity);
        for(const auto& RingValue:*Rings) {
            const TArray<TSharedPtr<FJsonValue>>* Ring=nullptr;if(!RingValue->TryGetArray(Ring)||Ring->Num()<3||Ring->Num()>20000)return Fail();
            double Along=Phase,AlongMetres=0;
            for(int32 I=0;I<Ring->Num();++I){TArray<double> A,BP;if(!Row((*Ring)[I],4,A)||!Row((*Ring)[(I+1)%Ring->Num()],4,BP)||A[2]>=A[3]||BP[2]>=BP[3])return Fail();
                A[3]+=Delta;BP[3]+=Delta;if(bGround){A[2]=Base-.3;BP[2]=Base-.3;}
                const double Next=Along+FMath::Sqrt(FMath::Square(BP[0]-A[0])+FMath::Square(BP[1]-A[1]))/Bay;
                const FVector AB(A[0]*100,-A[1]*100,A[2]*100),BB(BP[0]*100,-BP[1]*100,BP[2]*100),AT(A[0]*100,-A[1]*100,A[3]*100),BT(BP[0]*100,-BP[1]*100,BP[3]*100);
                const FVector2D UAB(Along,(A[2]-Base)/Floor),UBB(Next,(BP[2]-Base)/Floor),UAT(Along,(A[3]-Base)/Floor),UBT(Next,(BP[3]-Base)/Floor);
                if(PreparedWalls) {
                    const double NextMetres=AlongMetres+(Next-Along)*Bay;
                    const FVector2D MA(AlongMetres,-(A[2]-Base)),MB(NextMetres,-(BP[2]-Base)),MT(AlongMetres,-(A[3]-Base)),MBT(NextMetres,-(BP[3]-Base));
                    AddWallTriangle(WallIndex,AB,BB,BT,MA,MB,MBT,UAB,UBB,UBT,Wall);AddWallTriangle(WallIndex,AB,BT,AT,MA,MBT,MT,UAB,UBT,UAT,Wall);AlongMetres=NextMetres;
                } else {AddTriangle(AB,BB,BT,UAB,UBB,UBT,Wall);AddTriangle(AB,BT,AT,UAB,UBT,UAT,Wall);}Along=Next;
            }
        }
        const TArray<TSharedPtr<FJsonValue>>* RoofVertices=nullptr;const TArray<TSharedPtr<FJsonValue>>* Indices=nullptr;const TArray<TSharedPtr<FJsonValue>>* Underside=nullptr;
        if(!B->TryGetArrayField(TEXT("roof_vertices"),RoofVertices)||!B->TryGetArrayField(TEXT("roof_triangles"),Indices)||!B->TryGetArrayField(TEXT("underside_vertices"),Underside)||RoofVertices->Num()>50000||Indices->Num()>150000||Indices->Num()%3||Underside->Num()>150000||Underside->Num()%3)return Fail();
        TArray<FVector> RV;for(const auto& P:*RoofVertices){TArray<double> X;if(!Row(P,3,X))return Fail();RV.Add(FVector(X[0],-X[1],X[2]+Delta)*100);}
        auto RoofTriangle=[&](FVector A,FVector BP,FVector C){AddRoofTriangle(RoofIndex,A,BP,C,Roof);};
        for(int32 I=0;I<Indices->Num();I+=3){int32 IX[3];for(int32 J=0;J<3;++J){double X=0;if(!(*Indices)[I+J]->TryGetNumber(X)||!FMath::IsFinite(X)||X<0||X>=RV.Num()||X!=FMath::FloorToDouble(X))return Fail();IX[J]=int32(X);}RoofTriangle(RV[IX[0]],RV[IX[1]],RV[IX[2]]);}
        if(!bGround)for(int32 I=0;I<Underside->Num();I+=3){FVector P[3];for(int32 J=0;J<3;++J){TArray<double> X;if(!Row((*Underside)[I+J],3,X))return Fail();P[J]=FVector(X[0],-X[1],X[2]+Delta)*100;}RoofTriangle(P[0],P[1],P[2]);}
        if(V.Num()+WallVertices+RoofVertexCount>TruthContextMaxVertices)return Fail();
    }
    const bool Legacy=FParse::Param(FCommandLine::Get(),TEXT("TTLegacyContextTreeShapes"))||FParse::Param(FCommandLine::Get(),TEXT("TTLegacyTreeShapes"));
    FTruthTreePalette Palette;
    if(!Palette.Initialize(*Trees,Legacy,Legacy||FParse::Param(FCommandLine::Get(),TEXT("TTLegacyWarmTrees")),true))return Fail();
    TArray<TArray<FTransform>> TreeTransforms;TreeTransforms.SetNum(Palette.Meshes.Num());const auto& TreeAssets=Palette.Meshes;
    TArray<TArray<float>> TreeSeeds;TreeSeeds.SetNum(Palette.Meshes.Num());
    Stage=TEXT("vegetation");
    for(const auto& Value:*Trees) {
        const auto Tree=Value->AsObject();if(!Tree)return Fail();TArray<double> P;double Height=0,Width=0,Yaw=0,Variant=0;FString Kind;
        if(!Row(Tree->TryGetField(TEXT("position")),3,P)||!Tree->TryGetStringField(TEXT("kind"),Kind)||!Tree->TryGetNumberField(TEXT("variant"),Variant)||
           !Tree->TryGetNumberField(TEXT("height_m"),Height)||!Tree->TryGetNumberField(TEXT("width_scale"),Width)||!Tree->TryGetNumberField(TEXT("yaw_deg"),Yaw)||
           !FMath::IsFinite(Height)||!FMath::IsFinite(Width)||!FMath::IsFinite(Yaw)||!FMath::IsFinite(Variant)||Height<1||Height>100||Width<.2||Width>3||(Variant!=0&&Variant!=1)||(Kind!=TEXT("conifer")&&Kind!=TEXT("broadleaf")))return Fail();
        const int32 Index=Palette.Select(Tree);const double Scale=Height*100/FMath::Max(1.,Palette.NativeHeight(Index));
        FVector Position(P[0]*100,-P[1]*100,P[2]*100-5-Palette.NativeMinimumZ(Index)*Scale);
        TreeTransforms[Index].Add(FTransform(FRotator(0,Yaw,0),Position,FVector(Scale*Width,Scale*Width,Scale)));
        TreeSeeds[Index].Add(float(FCrc::StrCrc32(*Tree->GetStringField(TEXT("id"))))/4294967295.f);
        if(FParse::Param(FCommandLine::Get(),TEXT("TTTreeRootAudit"))) {
            auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("id"),Tree->GetStringField(TEXT("id")));Row->SetStringField(TEXT("mesh"),TreeAssets[Index]->GetPathName());
            Row->SetNumberField(TEXT("east_m"),Position.X/100);Row->SetNumberField(TEXT("north_m"),-Position.Y/100);Row->SetNumberField(TEXT("origin_up_m"),Position.Z/100);
            Row->SetNumberField(TEXT("scale"),Scale);Row->SetNumberField(TEXT("width_scale"),Width);Row->SetNumberField(TEXT("yaw_deg"),Yaw);
            Row->SetNumberField(TEXT("mesh_minimum_z_m"),Palette.NativeMinimumZ(Index)/100);ContextTreeRootAudit.Add(MakeShared<FJsonValueObject>(Row));
        }
    }
    auto* Material=UMaterialInstanceDynamic::Create(Template,this);NightRoomMaterials.Add(Material);
    const TArray<TSharedPtr<FJsonValue>>* RoofPalette=nullptr;
    if(RoofContext&&(*RoofContext)->TryGetArrayField(TEXT("roof_palette"),RoofPalette)&&RoofPalette->Num()==4)for(int32 I=0;I<4;++I){const TArray<TSharedPtr<FJsonValue>>* C=nullptr;
        if((*RoofPalette)[I]->TryGetArray(C)&&C->Num()==3)Material->SetVectorParameterValue(FName(*FString::Printf(TEXT("Pal%c"),TCHAR('A'+I))),FLinearColor((*C)[0]->AsNumber(),(*C)[1]->AsNumber(),(*C)[2]->AsNumber(),.25f*(I+1)));}
    const TSharedPtr<FJsonObject> *V4Facades=nullptr,*V4Context=nullptr; // buildings v4: regional context facade conventions (M_ContextBuildingV3)
    if(RoofContext&&LoadedScene->TryGetObjectField(TEXT("buildings_v4_facades"),V4Facades)&&(*V4Facades)->TryGetObjectField(TEXT("context"),V4Context))
        for(const TCHAR* Key:{TEXT("RibbonShare"),TEXT("ShutterShare"),TEXT("IrregularShare")}){double Share=0;if((*V4Context)->TryGetNumberField(Key,Share)&&FMath::IsFinite(Share))Material->SetScalarParameterValue(Key,float(FMath::Clamp(Share,0.,1.)));}
    auto Components=TruthPartitionMesh(this,RootComponent,V,Triangles,N,UV,Tangents,false,25000,&Colors);
    for(auto* Component:Components){Component->SetMaterial(0,Material);Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);SceneComponents.Add(Component);}
    if(PreparedWalls)for(int32 I=0;I<WallBuffers.Num();++I) {
        const auto& W=WallBuffers[I];if(W.V.IsEmpty())continue;const FString WallRoleName=FTruthWallAppearance::Roles()[I];
        auto* WallMaterial=UMaterialInstanceDynamic::Create(BuildingWallAppearance->Material(WallRoleName),this);WallMaterial->SetScalarParameterValue(TEXT("ContextFacade"),1);NightRoomMaterials.Add(WallMaterial);
        auto Parts=TruthPartitionMesh(this,RootComponent,W.V,W.Tri,W.N,W.UV0,W.Tangents,false,25000,&W.Colors,&W.UV1);
        for(auto* Part:Parts){Part->SetMaterial(0,WallMaterial);Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);SceneComponents.Add(Part);if(!BuildingWallAppearance->ContextReadback(WallRoleName,WallMaterial,Part))return Fail();}
        if(auto* Regional=truthbuildingv2::MakeContext(this,LoadedScene,WallRoleName,false))for(auto* Part:Parts)Part->SetMaterial(0,Regional); // after v1 readback
    }
    if(PreparedRoofs)for(int32 I=0;I<RoofBuffers.Num();++I) {
        const auto& R=RoofBuffers[I];if(R.V.IsEmpty())continue;const FString RoofRoleName=FTruthRoofSurface::Roles()[I];
        auto* RoofMaterial=UMaterialInstanceDynamic::Create(BuildingRoofSurface->Material(RoofRoleName),this);RoofMaterial->SetScalarParameterValue(TEXT("RoofVertexColor"),1);
        auto Parts=TruthPartitionMesh(this,RootComponent,R.V,R.Tri,R.N,R.UV0,R.Tangents,false,25000,&R.Colors,&R.UV1);
        for(auto* Part:Parts){Part->SetMaterial(0,RoofMaterial);Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);SceneComponents.Add(Part);if(!BuildingRoofSurface->ContextReadback(RoofRoleName,RoofMaterial,Part))return Fail();}
        if(auto* Regional=truthbuildingv2::MakeContext(this,LoadedScene,RoofRoleName,true))for(auto* Part:Parts)Part->SetMaterial(0,Regional);
    }
    ContextVegetationProvenance=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Assets;
    const bool UrbanSway=UrbanTreeSwayState&&UrbanTreeSwayState->Enabled();
    auto SwayIndex=[&](int32 Index){return Palette.IsSwayIndex(Index)||UrbanSway;};
    for(int32 I=0;I<TreeTransforms.Num();++I) {
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("mesh"),TreeAssets[I]->GetPathName());Row->SetNumberField(TEXT("native_height_m"),TreeAssets[I]->GetBounds().BoxExtent.Z*.02);
        FTruthTreePalette::AppendCompiledProof(TreeAssets[I],Row);
        Row->SetNumberField(TEXT("geometry_height_m"),Palette.NativeHeight(I)*.01);Row->SetNumberField(TEXT("geometry_min_z_m"),Palette.NativeMinimumZ(I)*.01);
        Row->SetNumberField(TEXT("instances"),TreeTransforms[I].Num());Row->SetStringField(TEXT("license"),TreeAssets[I]->GetName().StartsWith(TEXT("SM_Wetland"))?TEXT("Original TruthTracks mesh/foliage; reused Poly Haven CC0 bark; original work has no newly assigned license"):TEXT("CC0-1.0"));Assets.Add(MakeShared<FJsonValueObject>(Row));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CONTEXT_TREE_SHAPE mesh=%s instances=%d height_m=%.6f"),*TreeAssets[I]->GetName(),TreeTransforms[I].Num(),TreeAssets[I]->GetBounds().BoxExtent.Z*.02);
        if(TreeTransforms[I].IsEmpty())continue;
        auto* Group=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);Group->SetStaticMesh(TreeAssets[I]);Group->SetMobility(EComponentMobility::Static);Group->SetupAttachment(RootComponent);Group->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Group->InstancingRandomSeed=4242+I;
        if(SwayIndex(I))Group->NumCustomDataFloats=3;
        if(UrbanSway&&!Palette.IsSwayIndex(I)){FString Error;if(!UrbanTreeSwayState->Bind(Group,TEXT("context"),Error)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_SWAY_REJECTED reason=%s"),*Error);return false;}}
        Group->bAutoRebuildTreeOnInstanceChanges=false;Group->RegisterComponent();SceneComponents.Add(Group);
        if(SwayIndex(I))PrepareSwayTreeGroup(Group);
        Group->AddInstances(TreeTransforms[I],false,true,false);
        if(SwayIndex(I))for(int32 J=0;J<TreeTransforms[I].Num();++J) {
            const auto& Transform=TreeTransforms[I][J];
            Group->SetCustomDataValue(J,0,TreeSeeds[I][J],false);
            Group->SetCustomDataValue(J,1,Palette.NativeHeight(I)*Transform.GetScale3D().Z,false);
            Group->SetCustomDataValue(J,2,Transform.GetLocation().Z+Palette.NativeMinimumZ(I)*Transform.GetScale3D().Z,false);
            if(UrbanSway&&!Palette.IsSwayIndex(I)&&!UrbanTreeSwayState->Expect(Group,J,TreeSeeds[I][J],float(Palette.NativeHeight(I)*Transform.GetScale3D().Z),float(Transform.GetLocation().Z+Palette.NativeMinimumZ(I)*Transform.GetScale3D().Z)))return false;
        }
        Group->bAutoRebuildTreeOnInstanceChanges=true;Group->BuildTreeIfOutdated(false,true);
    }
    ContextVegetationProvenance->SetArrayField(TEXT("assets"),Assets);ContextVegetationProvenance->SetBoolField(TEXT("legacy_shapes"),Legacy);
    ContextVegetationProvenance->SetBoolField(TEXT("wetland_form_active"),Palette.WetlandStart!=INDEX_NONE);
    ContextVegetationProvenance->SetBoolField(TEXT("open_conifer_form_active"),Palette.OpenPineIndex!=INDEX_NONE);
    if(Palette.OpenPineIndex!=INDEX_NONE)ContextVegetationProvenance->SetStringField(TEXT("open_conifer_catalog_sha256"),Palette.OpenPineCatalogSha256);
    ContextVegetationProvenance->SetNumberField(TEXT("wetland_wind_disable_distance_m"),180);
    if(Palette.WetlandStart!=INDEX_NONE)ContextVegetationProvenance->SetStringField(TEXT("wetland_geometry_catalog_sha256"),Palette.GeometryCatalogSha256);
    ContextVegetationProvenance->SetStringField(TEXT("source_features_sha256"),Expected);
    ContextVegetationProvenance->SetStringField(TEXT("selection"),TEXT("Shared static core/context height-fit palette; warm mature broadleaf only for low_latitude_temperate; not measured species or age"));
    ContextVegetationProvenance->SetStringField(TEXT("warm_broadleaf_lod"),TEXT("Same source geometry and materials; context mesh uses ordinary adaptive Nanite detail with max-edge factor zero; core retains its separate close-detail constraint"));
    ContextVegetationProvenance->SetStringField(TEXT("scope"),TEXT("Display-only trees; prepared positions, heights, widths, density and coarse-mesh anchors retained; native-wind core remains separate"));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CONTEXT_FEATURES_READY buildings=%d trees=%d triangles=%d components=%d"),Structures->Num(),Trees->Num(),Triangles.Num()/3,Components.Num());
    return true;
}
