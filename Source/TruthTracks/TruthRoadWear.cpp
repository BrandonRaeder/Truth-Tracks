// MIT. Traffic v2 road-surface wear overlays (scene key road_wear_v2, tools/road_wear_v2.py) and road paint night state.
// Each layer is a thin mesh already conformed to the asphalt faces (z baked) carrying uv = (across, along) and a
// per-vertex strength (vertex colour R); materials come from road_appearance_v2 (/Game/Materials/Traffic2 only).
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Dom/JsonObject.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformMisc.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "TruthMeshPartition.h"
#include "TruthInlandWaterV4.h"
#include "TruthStreetGround.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
TMap<const AActor*,TArray<TWeakObjectPtr<UMaterialInstanceDynamic>>>& PaintRegistry() {
    static TMap<const AActor*,TArray<TWeakObjectPtr<UMaterialInstanceDynamic>>> Registry;return Registry;
}
}

void TruthRegisterRoadPaint(const AActor* Owner,UMaterialInstanceDynamic* Material) {
    if(Owner&&Material)PaintRegistry().FindOrAdd(Owner).Add(Material);
}
void TruthResetRoadPaint(const AActor* Owner) {PaintRegistry().Remove(Owner);}

// Glass-bead retroreflection is only noticeable under headlights: drive the paint's Night parameter from the sun.
void TruthUpdateRoadPaintNight(const AActor* Owner,float Night) {
    if(auto* List=PaintRegistry().Find(Owner))
        for(auto& M:*List)if(M.IsValid())M->SetScalarParameterValue(TEXT("Night"),Night);
}

UMaterialInterface* TruthRoadAppearanceMaterial(const TSharedPtr<FJsonObject>& Scene,const TCHAR* Field,const TCHAR* Sub) {
    const TSharedPtr<FJsonObject>* Appearance=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("road_appearance_v2"),Appearance))return nullptr;
    FString Path;
    if(Sub){const TSharedPtr<FJsonObject>* Wear=nullptr;if(!(*Appearance)->TryGetObjectField(Field,Wear)||!(*Wear)->TryGetStringField(Sub,Path))return nullptr;}
    else if(!(*Appearance)->TryGetStringField(Field,Path))return nullptr;
    if(!Path.StartsWith(TEXT("/Game/Materials/Traffic2/")))return nullptr;
    const FString Name=FPaths::GetBaseFilename(Path);
    return LoadObject<UMaterialInterface>(nullptr,*(Path+TEXT(".")+Name));
}

// Street surfaces v2: mean asphalt albedo anchored to the imagery - the scene's imagery-calibrated GroundClassV3 asphalt class
// (clean-pixel median linear luminance x its calibration gain), so the road mesh carries the same colour as the ground tint
// it covers. No calibration -> the authored prior (0.10).
float TruthRoadAsphaltAlbedo(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject> *Ground=nullptr,*Spec=nullptr,*Cal=nullptr;const TArray<TSharedPtr<FJsonValue>>* Classes=nullptr;
    double Y=0,Gain=0;
    if(Scene&&Scene->TryGetObjectField(TEXT("ground_materials"),Ground)&&(*Ground)->TryGetObjectField(TEXT("surface_classes_v3"),Spec)&&
       (*Spec)->TryGetArrayField(TEXT("classes"),Classes))
        for(const auto& V:*Classes){const auto O=V->AsObject();FString Name;
            if(O&&O->TryGetStringField(TEXT("name"),Name)&&Name==TEXT("asphalt")&&O->TryGetObjectField(TEXT("tint_calibration"),Cal)&&
               (*Cal)->TryGetNumberField(TEXT("observed_median_linear_y"),Y)&&(*Cal)->TryGetNumberField(TEXT("gain"),Gain)&&FMath::IsFinite(Y*Gain)&&Y*Gain>0)
                return float(FMath::Clamp(Y*Gain,.06,.16));}
    return .10f;
}

UMaterialInterface* TruthRoadAsphaltInstance(UObject* Owner,UMaterialInterface* Base,const TSharedPtr<FJsonObject>& Scene) {
    if(!Base)return nullptr;
    auto* M=UMaterialInstanceDynamic::Create(Base,Owner);M->SetScalarParameterValue(TEXT("AsphaltAlbedo"),TruthRoadAsphaltAlbedo(Scene));return M;
}

// Street surfaces v2 sidecar (tools/road_wear_v3.py): lane-centre drip bands, indexed by scene file stem in
// data/road_wear_v3/index.json (scene files stay untouched). Used only when the sha256 and the asphalt vertex / triangle
// counts it was conformed to match the loaded scene; TT_ROAD_WEAR_V3=0 disables it. Returns its layers object or null.
static TSharedPtr<FJsonObject> TruthRoadWearV3(const TSharedPtr<FJsonObject>& Scene,const FString& ScenePath) {
    if(ScenePath.IsEmpty()||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_ROAD_WEAR_V3"))==TEXT("0"))return nullptr;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());FString Text;
    if(!FFileHelper::LoadFileToString(Text,*(Root/TEXT("data/road_wear_v3/index.json"))))return nullptr;
    TSharedPtr<FJsonObject> Index;const TSharedPtr<FJsonObject> *Scenes=nullptr,*Rec=nullptr,*Surfaces=nullptr,*Asphalt=nullptr;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Index)||!Index||!Index->TryGetObjectField(TEXT("scenes"),Scenes)||
       !(*Scenes)->TryGetObjectField(FPaths::GetBaseFilename(ScenePath),Rec))return nullptr;
    auto Skip=[](const TCHAR* Why){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_ROAD_WEAR_V3_SKIPPED %s"),Why);return TSharedPtr<FJsonObject>();};
    FString Rel,Hash;double NV=-1,NT=-1;const TArray<TSharedPtr<FJsonValue>> *AV=nullptr,*AT=nullptr;
    if(!(*Rec)->TryGetStringField(TEXT("file"),Rel)||!(*Rec)->TryGetStringField(TEXT("sha256"),Hash)||!Rel.StartsWith(TEXT("data/road_wear_v3/"))||
       Rel.Contains(TEXT(".."))||Rel.Contains(TEXT("\\"))||Rel.Contains(TEXT(":"))||!(*Rec)->TryGetNumberField(TEXT("asphalt_vertices"),NV)||!(*Rec)->TryGetNumberField(TEXT("asphalt_triangles"),NT))
        return Skip(TEXT("bad index record"));
    if(!Scene->TryGetObjectField(TEXT("road_surfaces"),Surfaces)||!(*Surfaces)->TryGetObjectField(TEXT("asphalt"),Asphalt)||!(*Asphalt)->TryGetArrayField(TEXT("vertices"),AV)||
       !(*Asphalt)->TryGetArrayField(TEXT("triangles"),AT)||AV->Num()!=int32(NV)||AT->Num()!=int32(NT)*3)return Skip(TEXT("asphalt changed since tools/road_wear_v3.py ran"));
    TArray<uint8> Bytes;const FString Path=Root/Rel;const int64 Size=IFileManager::Get().FileSize(*Path);
    if(Size<=0||Size>256ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path))return Skip(TEXT("file missing"));
    uint8 Digest[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),Digest);
    if(BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()!=Hash.ToLower())return Skip(TEXT("sha256 mismatch"));
    FString Json;FFileHelper::BufferToString(Json,Bytes.GetData(),Bytes.Num());TSharedPtr<FJsonObject> Doc;const TSharedPtr<FJsonObject>* L=nullptr;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json),Doc)||!Doc||!Doc->TryGetObjectField(TEXT("layers"),L))return Skip(TEXT("bad json"));
    return *L;
}

TArray<UProceduralMeshComponent*> TruthBuildRoadWear(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,const FTruthStreetGround* Ground,const FString& ScenePath) {
    TArray<UProceduralMeshComponent*> Result;
    const TSharedPtr<FJsonObject>* Wear=nullptr;const TSharedPtr<FJsonObject>* Layers=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("road_wear_v2"),Wear)||!(*Wear)->TryGetObjectField(TEXT("layers"),Layers))return Result;
    const TSharedPtr<FJsonObject> Side=TruthRoadWearV3(Scene,ScenePath);
    // Stacking above the asphalt (+4.0 cm in TruthRoads) and below paint (+4.5 cm): millimetre separations. Street surfaces v2:
    // wheel paths sit above the paint (+4.56 cm) so lane markings wear through where the tyres run.
    const TPair<const TCHAR*,double> Order[]={{TEXT("patches"),4.12},{TEXT("drips"),4.23},{TEXT("wheel_paths"),4.56},{TEXT("stains"),4.26},{TEXT("manholes"),4.34}};
    int32 Triangles=0;
    for(const auto& Item:Order) {
        const TSharedPtr<FJsonObject>* Layer=nullptr;const bool bSide=FCString::Strcmp(Item.Key,TEXT("drips"))==0;
        if(bSide?(!Side||!Side->TryGetObjectField(Item.Key,Layer)):!(*Layers)->TryGetObjectField(Item.Key,Layer))continue;
        UMaterialInterface* Material=TruthRoadAsphaltInstance(Owner,bSide?LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/Traffic2/M_RoadDripV2.M_RoadDripV2")):
                                                              TruthRoadAppearanceMaterial(Scene,TEXT("wear"),Item.Key),Scene);
        if(!Material){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_ROAD_WEAR_MATERIAL_MISSING layer=%s"),Item.Key);continue;}
        const TArray<TSharedPtr<FJsonValue>>* Vs=nullptr;const TArray<TSharedPtr<FJsonValue>>* Ts=nullptr;
        const TArray<TSharedPtr<FJsonValue>>* Uvs=nullptr;const TArray<TSharedPtr<FJsonValue>>* Ss=nullptr;
        if(!(*Layer)->TryGetArrayField(TEXT("vertices"),Vs)||!(*Layer)->TryGetArrayField(TEXT("triangles"),Ts)||
           !(*Layer)->TryGetArrayField(TEXT("uv"),Uvs)||!(*Layer)->TryGetArrayField(TEXT("strength"),Ss)||
           Uvs->Num()!=Vs->Num()||Ss->Num()!=Vs->Num()||Ts->Num()%3||Vs->IsEmpty())continue;
        TArray<FVector> V,N;TArray<FVector2D> UV;TArray<int32> Tri;TArray<FProcMeshTangent> Tangents;TArray<FLinearColor> Colors;
        V.Reserve(Vs->Num());UV.Reserve(Vs->Num());Colors.Reserve(Vs->Num());
        for(int32 I=0;I<Vs->Num();++I) {
            const auto& P=(*Vs)[I]->AsArray();const auto& Q=(*Uvs)[I]->AsArray();
            if(P.Num()<3||Q.Num()<2){V.Reset();break;}
            V.Add(FVector(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,P[2]->AsNumber()*100+Item.Value));
            UV.Add(FVector2D(Q[0]->AsNumber(),Q[1]->AsNumber()));
            const float S=FMath::Clamp(float((*Ss)[I]->AsNumber()),0.f,1.f);Colors.Add(FLinearColor(S,S,S,1));
        }
        if(V.Num()!=Vs->Num())continue;
        bool Valid=true;
        for(const auto& Index:*Ts){const int32 K=int32(Index->AsNumber());if(K<0||K>=V.Num()){Valid=false;break;}Tri.Add(K);}
        if(!Valid)continue;
        TruthStreetGroundFilter(Ground,FString(TEXT("wear:"))+Item.Key,Tri);   // street ground v1: no asphalt wear on setts / concrete / gravel
        truthinland4::DropTrianglesOnWater(V,Tri); // no wear on paved strips dropped from open water (ice roads)
        if(Tri.IsEmpty())continue;
        N.Init(FVector::ZeroVector,V.Num());
        for(int32 I=0;I<Tri.Num();I+=3) {
            const FVector Normal=FVector::CrossProduct(V[Tri[I+2]]-V[Tri[I]],V[Tri[I+1]]-V[Tri[I]]);
            N[Tri[I]]+=Normal;N[Tri[I+1]]+=Normal;N[Tri[I+2]]+=Normal;
        }
        for(int32 I=0;I<V.Num();++I){N[I]=N[I].GetSafeNormal(1e-8,FVector::UpVector);const FVector T=FVector::CrossProduct(FVector::RightVector,N[I]).GetSafeNormal(1e-8,FVector::ForwardVector);Tangents.Add(FProcMeshTangent(T,false));}
        auto Components=TruthPartitionMesh(Owner,Root,V,Tri,N,UV,Tangents,false,6400,&Colors);
        for(auto* C:Components){C->SetMaterial(0,Material);C->SetCastShadow(false);C->ComponentTags.Add(FName(TEXT("tt_label:road")));Result.Add(C);}
        Triangles+=Tri.Num()/3;
        if(bSide)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ROAD_WEAR_V3 layer=%s triangles=%d"),Item.Key,Tri.Num()/3);
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ROAD_WEAR_V2 components=%d triangles=%d"),Result.Num(),Triangles);
    return Result;
}
