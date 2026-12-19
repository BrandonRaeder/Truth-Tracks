#include "TruthSimulation.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/Material.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Crc.h"
#include "Misc/ScopeExit.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString GroundHash(const TArray<uint8>& Bytes) {
    uint8 Digest[SHA256_DIGEST_LENGTH];
    if(!SHA256(Bytes.GetData(),Bytes.Num(),Digest))return FString();
    return BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower();
}
bool GroundVector(const TSharedPtr<FJsonValue>& Value,FVector& Out) {
    const TArray<TSharedPtr<FJsonValue>>* Array=nullptr;
    if(!Value||!Value->TryGetArray(Array)||Array->Num()!=3)return false;
    double Number[3];
    for(int32 I=0;I<3;++I)if(!(*Array)[I]->TryGetNumber(Number[I])||!FMath::IsFinite(Number[I]))return false;
    Out=FVector(Number[0],Number[1],Number[2]);return true;
}
bool GroundBoundFile(const TSharedPtr<FJsonObject>& Row,const TCHAR* FileField,const TCHAR* HashField) {
    FString Relative,Hash;
    if(!Row->TryGetStringField(FileField,Relative)||!Row->TryGetStringField(HashField,Hash)||Hash.Len()!=64)return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    FString Path=FPaths::ConvertRelativePathToFull(Root/Relative);FPaths::NormalizeFilename(Path);
    if(!FPaths::IsUnderDirectory(Path,Root)||IFileManager::Get().FileSize(*Path)>8ll*1024*1024)return false;
    TArray<uint8> Bytes;return FFileHelper::LoadFileToArray(Bytes,*Path)&&GroundHash(Bytes)==Hash;
}
TArray<TSharedPtr<FJsonValue>> GroundColor(const FLinearColor& Color) {
    return {MakeShared<FJsonValueNumber>(Color.R),MakeShared<FJsonValueNumber>(Color.G),MakeShared<FJsonValueNumber>(Color.B)};
}
bool GroundPaintColor(const FString& Request,const FString& Id,int32 Seed,FLinearColor& Color) {
    const TCHAR* Names[]={TEXT("White"),TEXT("Blue"),TEXT("Red"),TEXT("Yellow"),TEXT("Gray"),TEXT("Black"),TEXT("Green")};
    const FLinearColor Colors[]={FLinearColor(.73f,.75f,.77f),FLinearColor(.025f,.075f,.25f),FLinearColor(.35f,.015f,.01f),FLinearColor(.62f,.35f,.015f),FLinearColor(.16f,.175f,.19f),FLinearColor(.012f,.014f,.017f),FLinearColor(.025f,.12f,.05f)};
    if(Request==TEXT("Source"))return false;
    if(Request==TEXT("Varied")){Color=Colors[FCrc::StrCrc32(*(FString::FromInt(Seed)+TEXT("/")+Id))%UE_ARRAY_COUNT(Colors)];return true;}
    for(int32 I=0;I<UE_ARRAY_COUNT(Colors);++I)if(Request==Names[I]){Color=Colors[I];return true;}
    return false;
}
// Traffic v2 rows only (legacy rows keep GroundPaintColor byte-identical). Weighted global new-car colour shares
// (rounded industry popularity survey prior: white 35, black 19, grey 19, silver 8, blue 8, red 7, beige/brown 2,
// green 1, yellow/gold 1 per cent) with documented linear albedo; deterministic from seed + target id.
struct FGroundPaintV2 {const TCHAR* Name;int32 Weight;FLinearColor Color;float Metallic,Roughness;};
const FGroundPaintV2 GroundPaintsV2[]={
    {TEXT("White"),35,FLinearColor(.78f,.79f,.78f),.05f,.32f},{TEXT("Black"),19,FLinearColor(.012f,.013f,.015f),.2f,.28f},
    {TEXT("Gray"),19,FLinearColor(.16f,.17f,.18f),.45f,.32f},{TEXT("Silver"),8,FLinearColor(.50f,.51f,.52f),.75f,.3f},
    {TEXT("Blue"),8,FLinearColor(.025f,.07f,.24f),.4f,.3f},{TEXT("Red"),7,FLinearColor(.38f,.018f,.014f),.25f,.3f},
    {TEXT("Beige"),2,FLinearColor(.42f,.33f,.21f),.35f,.34f},{TEXT("Green"),1,FLinearColor(.03f,.11f,.05f),.35f,.32f},
    {TEXT("Yellow"),1,FLinearColor(.66f,.42f,.02f),.1f,.3f}};
// Taxi livery convention prior by coarse lat/lon box (like tools/lane_model_v1.py marking conventions); not surveyed.
bool GroundTaxiLivery(double Lat,double Lon,FLinearColor& Color,FString& Basis) {
    struct FBox2{double La0,La1,Lo0,Lo1;const TCHAR* Name;FLinearColor C;};
    const FBox2 Boxes[]={
        {22.1,22.6,113.8,114.5,TEXT("hong_kong_red"),FLinearColor(.42f,.02f,.018f)},
        {49.8,61.,-11.,2.,TEXT("uk_black_cab"),FLinearColor(.012f,.013f,.015f)},
        {47.,55.1,5.8,15.1,TEXT("germany_light_ivory_ral1015"),FLinearColor(.79f,.67f,.28f)},
        {6.,36.,68.,97.5,TEXT("india_yellow_black"),FLinearColor(.70f,.45f,.01f)},
        {24.,72.,-170.,-52.,TEXT("north_america_yellow"),FLinearColor(.75f,.45f,.015f)}};
    for(const auto& B:Boxes)if(Lat>=B.La0&&Lat<=B.La1&&Lon>=B.Lo0&&Lon<=B.Lo1){Color=B.C;Basis=B.Name;return true;}
    Color=FLinearColor(.78f,.79f,.78f);Basis=TEXT("default_white");return true;
}
bool GroundPaintV2(const FString& Request,const FString& Id,int32 Seed,bool bTaxi,double Lat,double Lon,FLinearColor& Color,float& Metallic,float& Roughness,FString& Name,FString& Basis) {
    if(Request==TEXT("Source"))return false;
    if(Request==TEXT("Varied")&&bTaxi){GroundTaxiLivery(Lat,Lon,Color,Name);Metallic=.1f;Roughness=.3f;Basis=TEXT("taxi_livery_convention_prior");return true;}
    int32 Index=INDEX_NONE;
    if(Request==TEXT("Varied")) {
        int32 Total=0;for(const auto& P:GroundPaintsV2)Total+=P.Weight;
        int32 Pick=int32(FCrc::StrCrc32(*(FString::FromInt(Seed)+TEXT("/paint_v2/")+Id))%uint32(Total));
        for(Index=0;Index<int32(UE_ARRAY_COUNT(GroundPaintsV2))-1&&Pick>=GroundPaintsV2[Index].Weight;++Index)Pick-=GroundPaintsV2[Index].Weight;
        Basis=TEXT("weighted_global_colour_shares_v1");
    } else {
        for(int32 I=0;I<int32(UE_ARRAY_COUNT(GroundPaintsV2));++I)if(Request==GroundPaintsV2[I].Name)Index=I;
        if(Index==INDEX_NONE)return false;
        Basis=TEXT("requested");
    }
    const auto& P=GroundPaintsV2[Index];
    // +-8 % deterministic shade variation (fleet age, fading, factory shade differences); hue kept.
    const float Shade=.92f+.16f*float(FCrc::StrCrc32(*(FString::FromInt(Seed)+TEXT("/shade_v2/")+Id))%1000u)/999.f;
    Color=FLinearColor(P.Color.R*Shade,P.Color.G*Shade,P.Color.B*Shade);Metallic=P.Metallic;Roughness=P.Roughness;Name=P.Name;return true;
}
// Lamp emissive radiance priors (Unreal emissive units, same scale as the street-lamp lens 28000 at full output).
constexpr float LampBeaconRadiance=8000.f;   // vehicles v4 emergency light bar
constexpr float LampBrakeRadiance=4000.f,LampTailRadiance=300.f,LampHeadRadiance=10000.f,LampIndicatorRadiance=5000.f,LampReverseRadiance=3000.f;
}

TSharedPtr<FJsonObject> TruthLaneAppearance(const AActor* Owner,int32 Index);   // TruthLaneTraffic.cpp
TSharedPtr<FJsonObject> TruthLaneRow(const AActor* Owner,int32 Index);          // TruthLaneTraffic.cpp (traffic v3 rows)

// traffic v2 appearance randomizer (tools/vehicle_appearance_v2.py): paint colour/finish/fade/dirt/two-tone/fleet band on
// paint slots (v2 master parameters; legacy templates take colour/metallic/roughness), window tint on glass slots, rim
// colour on wheel slots. Deterministic: values come from the prepared scene; the applied values are recorded per target.
static void ApplyLaneAppearance(AActor* Owner,FTruthTarget& Target,UStaticMeshComponent* Part,const TSharedPtr<FJsonObject>& Row,int32 Index,const FVector& Dimensions,bool bPaint) {
    const auto Look=TruthLaneAppearance(Owner,Index);
    if(!Look||!Target.GroundAssignment)return;
    auto Rgb=[&Look](const TCHAR* F,FLinearColor& C)->bool{const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!Look->TryGetArrayField(F,A)||A->Num()!=3)return false;C=FLinearColor((*A)[0]->AsNumber(),(*A)[1]->AsNumber(),(*A)[2]->AsNumber());return true;};
    auto Num=[&Look](const TCHAR* F,double Default){double V=Default;Look->TryGetNumberField(F,V);return float(V);};
    FLinearColor Paint(.5f,.5f,.5f),Dirt(.16f,.14f,.11f),Roof,Band,Rim(.5f,.5f,.5f);Rgb(TEXT("paint_rgb"),Paint);Rgb(TEXT("dirt_rgb"),Dirt);Rgb(TEXT("rim_rgb"),Rim);
    const bool bTwoTone=Rgb(TEXT("two_tone_rgb"),Roof),bBand=Rgb(TEXT("band_rgb"),Band);
    FString Finish;Look->TryGetStringField(TEXT("finish"),Finish);
    const float FinishId=Finish==TEXT("metallic")?1.f:Finish==TEXT("pearl")?2.f:Finish==TEXT("matte")?3.f:0.f;
    int32 Applied=0,Glass=0,Rims=0;
    auto Dyn=[Owner](UMeshComponent* C,int32 Slot)->UMaterialInstanceDynamic*{
        auto* M=C->GetMaterial(Slot);if(!M)return nullptr;
        if(auto* D=Cast<UMaterialInstanceDynamic>(M))return D;
        auto* D=UMaterialInstanceDynamic::Create(M,Owner);C->SetMaterial(Slot,D);return D;};
    const TArray<TSharedPtr<FJsonValue>>* Slots=nullptr;
    if(bPaint&&Row->TryGetArrayField(TEXT("paint_slots"),Slots))for(const auto& V:*Slots) {   // -TTGroundPaint=Source keeps source paint
        double N=-1;const auto S=V->AsObject();if(!S||!S->TryGetNumberField(TEXT("slot"),N)||N<0||N>=Part->GetNumMaterials())continue;
        auto* D=Dyn(Part,int32(N));if(!D)continue;
        D->SetVectorParameterValue(TEXT("PaintColor"),Paint);D->SetScalarParameterValue(TEXT("PaintAmount"),1.f);
        D->SetScalarParameterValue(TEXT("Metallic"),Num(TEXT("metallic"),0));D->SetScalarParameterValue(TEXT("Roughness"),Num(TEXT("roughness"),.3));
        D->SetScalarParameterValue(TEXT("Finish"),FinishId);D->SetScalarParameterValue(TEXT("Fade"),Num(TEXT("fade"),0));
        D->SetScalarParameterValue(TEXT("Dirt"),Num(TEXT("dirt"),0));D->SetVectorParameterValue(TEXT("DirtColor"),Dirt);
        D->SetScalarParameterValue(TEXT("TwoTone"),bTwoTone?1.f:0.f);if(bTwoTone)D->SetVectorParameterValue(TEXT("RoofColor"),Roof);
        D->SetScalarParameterValue(TEXT("Band"),bBand?1.f:0.f);if(bBand)D->SetVectorParameterValue(TEXT("BandColor"),Band);
        D->SetScalarParameterValue(TEXT("BodyHeightCm"),float(Dimensions.Z*100));
        ++Applied;
    }
    const float Tint=Num(TEXT("window_tint"),.3);
    for(int32 I=0;I<Part->GetNumMaterials();++I) {
        auto* M=Part->GetMaterial(I);
        if(!M||!M->GetBaseMaterial()||!M->GetBaseMaterial()->GetName().StartsWith(TEXT("M_VehV2_Glass")))continue;
        if(auto* D=Dyn(Part,I)){D->SetScalarParameterValue(TEXT("Opacity"),FMath::Lerp(.35f,.92f,Tint));D->SetVectorParameterValue(TEXT("BaseTint"),FMath::Lerp(FLinearColor::White,FLinearColor(.22f,.24f,.27f),Tint));++Glass;}
    }
    for(const auto& W:Target.GroundWheels) {
        if(!W.Mesh)continue;
        for(int32 I=0;I<W.Mesh->GetNumMaterials();++I) {
            auto* M=W.Mesh->GetMaterial(I);FLinearColor Tint0;
            if(!M||!M->GetBaseMaterial()||!M->GetBaseMaterial()->GetName().StartsWith(TEXT("M_VehV2_Opaque"))||
               !M->GetVectorParameterValue(FMaterialParameterInfo(TEXT("BaseTint")),Tint0)||Tint0.GetLuminance()<.1f)continue;   // dark = tyre
            if(auto* D=Dyn(W.Mesh,I)){D->SetVectorParameterValue(TEXT("BaseTint"),Rim*1.5f);D->SetScalarParameterValue(TEXT("Metallic"),Num(TEXT("rim_metallic"),.9));++Rims;}
        }
    }
    auto Proof=MakeShared<FJsonObject>();Proof->Values=Look->Values;
    Proof->SetNumberField(TEXT("applied_paint_slots"),Applied);Proof->SetNumberField(TEXT("applied_glass_slots"),Glass);Proof->SetNumberField(TEXT("applied_rim_slots"),Rims);
    Target.GroundAssignment->SetObjectField(TEXT("appearance_v2"),Proof);
}

bool ATruthSimulation::LoadGroundVehicleCatalog() {
    GroundVehicleCatalog.Reset();GroundVehicleIds.Empty();GroundVehicleCatalogText.Empty();GroundVehicleCatalogHash.Empty();
    FString Path=FPaths::ProjectDir()/TEXT("data/assets/vehicles/ground_catalog.json");
    bool Explicit=FParse::Value(FCommandLine::Get(),TEXT("TTGroundCatalog="),Path);
    // Prepared lane traffic may bind its own catalog (traffic v2): project-relative path + sha256 in lane_traffic_v1.
    FString LaneCatalog,LaneCatalogHash;
    if(!Explicit&&bLaneTraffic&&LaneTrafficKey&&LaneTrafficKey->TryGetStringField(TEXT("ground_catalog"),LaneCatalog)) {
        const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
        Path=FPaths::ConvertRelativePathToFull(Root/LaneCatalog);FPaths::NormalizeFilename(Path);
        if(!LaneTrafficKey->TryGetStringField(TEXT("ground_catalog_sha256"),LaneCatalogHash)||LaneCatalogHash.Len()!=64||!FPaths::IsUnderDirectory(Path,Root)) {
            SetStatus(TEXT("Lane traffic ground catalog binding is invalid."));return false;
        }
        Explicit=true;
    }
    FParse::Value(FCommandLine::Get(),TEXT("TTGroundPaint="),GroundVehiclePaint);
    FParse::Value(FCommandLine::Get(),TEXT("TTGroundModel="),GroundVehicleModel);
    FLinearColor Unused;
    if(GroundVehiclePaint!=TEXT("Source")&&!GroundPaintColor(GroundVehiclePaint,TEXT("check"),Seed,Unused)){SetStatus(TEXT("Unknown ground body-paint option."));return false;}
    if(!IFileManager::Get().FileExists(*Path)) {
        if(Explicit||GroundVehicleModel!=TEXT("Varied")){SetStatus(TEXT("Requested ground-vehicle catalog is unavailable."));return false;}
        return true; // Existing compact-coupe scenes remain usable before import.
    }
    TArray<uint8> Bytes;TSharedPtr<FJsonObject> Catalog;
    if(IFileManager::Get().FileSize(*Path)>4ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||
       !FFileHelper::LoadFileToString(GroundVehicleCatalogText,*Path)||
       !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(GroundVehicleCatalogText),Catalog)||!Catalog) return false;
    bool Passed=false,Ready=false;double Version=0;const TSharedPtr<FJsonObject>* Models=nullptr;
    if(!Catalog->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!Catalog->TryGetBoolField(TEXT("passed"),Passed)||!Passed||
       !Catalog->TryGetBoolField(TEXT("runtime_ready"),Ready)||!Ready||!Catalog->TryGetObjectField(TEXT("models"),Models)||(*Models)->Values.IsEmpty()||(*Models)->Values.Num()>256) {
        SetStatus(TEXT("Ground assets have not passed their batch import checks."));return false;
    }
    TArray<FString> Keys;for(const auto& Pair:(*Models)->Values)Keys.Add(FString(*Pair.Key));Keys.Sort();
    double MaximumLaneWidth=0;for(double Width:TrafficLaneWidths)MaximumLaneWidth=FMath::Max(MaximumLaneWidth,Width);
    for(const FString& Key:Keys) {
        const auto Row=(*Models)->GetObjectField(Key);
        bool RowReady=false;
        if(!Row||!Row->TryGetBoolField(TEXT("runtime_ready"),RowReady)||!RowReady||
           !GroundBoundFile(Row,TEXT("preparation_manifest"),TEXT("preparation_sha256"))||
           !GroundBoundFile(Row,TEXT("import_report"),TEXT("import_sha256")))return false;
        if(Row->HasField(TEXT("traffic_eligible"))){bool Eligible=false;if(!Row->TryGetBoolField(TEXT("traffic_eligible"),Eligible))return false;if(!Eligible)continue;}
        FString MeshPath,Class;FVector Dimensions;
        if(!Row||!Row->TryGetStringField(TEXT("mesh_path"),MeshPath)||!MeshPath.StartsWith(TEXT("/Game/Vehicles/Shared/"))||
           !Row->TryGetStringField(TEXT("vehicle_class"),Class)||!GroundVector(Row->TryGetField(TEXT("dimensions_m")),Dimensions)||
           Dimensions.X<.5||Dimensions.X>30||Dimensions.Y<.2||Dimensions.Y>5||Dimensions.Z<.2||Dimensions.Z>8)return false;
        // Riders and off-road machinery use their own placement/behaviour path;
        // don't silently treat them as ordinary driverless road cars.
        // traffic v3: rigged two-wheelers with rider anchors ride in prepared lane traffic (seated rider built natively).
        FString RigKind;const bool LaneTwoWheeler=bLaneTraffic&&Class==TEXT("motorcycle")&&Row->TryGetStringField(TEXT("rig"),RigKind)&&RigKind==TEXT("vehicles_v2")&&Row->HasTypedField<EJson::Object>(TEXT("rider"));
        if(!LaneTwoWheeler&&(Class==TEXT("bicycle")||Class==TEXT("motorcycle")||Class==TEXT("construction_vehicle")||Class==TEXT("pedestrian")))continue;
        if(LaneTwoWheeler){if(GroundVehicleModel==TEXT("Varied")||GroundVehicleModel==Key)GroundVehicleIds.Add(Key);continue;}
        if(Class!=TEXT("car")&&Class!=TEXT("van")&&Class!=TEXT("truck")&&Class!=TEXT("bus")&&Class!=TEXT("ground_vehicle"))return false;
        if(Dimensions.Y+.25>MaximumLaneWidth)continue;
        if(GroundVehicleModel==TEXT("Varied")||GroundVehicleModel==Key)GroundVehicleIds.Add(Key);
    }
    if(GroundVehicleIds.IsEmpty()){SetStatus(TEXT("No supported road vehicles match this selection."));return false;}
    if(!LaneCatalogHash.IsEmpty()&&GroundHash(Bytes)!=LaneCatalogHash){SetStatus(TEXT("Lane traffic ground catalog checksum mismatch."));GroundVehicleIds.Empty();return false;}
    GroundVehicleCatalog=Catalog;GroundVehicleCatalogHash=GroundHash(Bytes);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GROUND_CATALOG models=%d sha256=%s"),GroundVehicleIds.Num(),*GroundVehicleCatalogHash);
    return true;
}

bool ATruthSimulation::BuildGroundVehicle(FTruthTarget& Target,int32 Index,int32 Stencil) {
    if(!GroundVehicleCatalog||GroundVehicleIds.IsEmpty())return false;
    const int32 Offset=int32(FCrc::StrCrc32(*FString::FromInt(Seed))%uint32(GroundVehicleIds.Num()));
    Target.ModelId=GroundVehicleIds[(Index+Offset)%GroundVehicleIds.Num()];
    if(bLaneTraffic) {  // lanes_v1 schedules were simulated with these exact models' lengths/widths
        if(!LaneTrafficModels.IsValidIndex(Index)||!GroundVehicleIds.Contains(LaneTrafficModels[Index])){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LANE_TRAFFIC_MODEL_UNAVAILABLE index=%d"),Index);return false;}
        Target.ModelId=LaneTrafficModels[Index];
    }
    const auto Row=GroundVehicleCatalog->GetObjectField(TEXT("models"))->GetObjectField(Target.ModelId);
    FVector Dimensions;GroundVector(Row->TryGetField(TEXT("dimensions_m")),Dimensions);
    Target.GroundDimensions={Dimensions.X,Dimensions.Y,Dimensions.Z,0};
    Row->TryGetNumberField(TEXT("wheelbase_m"),Target.GroundDimensions.wheelbase);
    if(Target.GroundDimensions.wheelbase<0||Target.GroundDimensions.wheelbase>Dimensions.X)return false;
    auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Row->GetStringField(TEXT("mesh_path")));
    if(!Mesh)return false;
    FBox Actual=Mesh->GetBoundingBox();
    // Traffic v2 rig rows: separate wheel meshes (UE local frame metres: X forward, Y right, Z up). Bounds are
    // checked on the assembled body + wheels, which is what lanes_v1 simulated and what the camera sees.
    FString Rig;Row->TryGetStringField(TEXT("rig"),Rig);const bool bV2=Rig==TEXT("vehicles_v2");
    struct FWheelSpec{UStaticMesh* Mesh=nullptr;FVector CentreM=FVector::ZeroVector;double RadiusM=0;bool bSteer=false,bMirror=false;};
    TArray<FWheelSpec> WheelSpecs;
    const TArray<TSharedPtr<FJsonValue>>* WheelRows=nullptr;
    const bool bTwoWheeler=Row->GetStringField(TEXT("vehicle_class"))==TEXT("motorcycle");   // traffic v3 rows only (catalog filter)
    if(bV2&&Row->TryGetArrayField(TEXT("wheels"),WheelRows)) {
        if(WheelRows->Num()<(bTwoWheeler?2:3)||WheelRows->Num()>16)return false;
        for(const auto& Value:*WheelRows) {
            const auto W=Value->AsObject();FWheelSpec Spec;FString WheelPath;
            if(!W||!W->TryGetStringField(TEXT("mesh_path"),WheelPath)||!WheelPath.StartsWith(TEXT("/Game/Vehicles/Shared/"))||!GroundVector(W->TryGetField(TEXT("centre_m")),Spec.CentreM)||
               !W->TryGetNumberField(TEXT("radius_m"),Spec.RadiusM)||Spec.RadiusM<.05||Spec.RadiusM>1.5||!W->TryGetBoolField(TEXT("steer"),Spec.bSteer)||!W->TryGetBoolField(TEXT("mirror"),Spec.bMirror))return false;
            Spec.Mesh=LoadObject<UStaticMesh>(nullptr,*WheelPath);if(!Spec.Mesh)return false;
            FBox WB=Spec.Mesh->GetBoundingBox();
            if(Spec.bMirror)WB=FBox(FVector(WB.Min.X,-WB.Max.Y,WB.Min.Z),FVector(WB.Max.X,-WB.Min.Y,WB.Max.Z));
            Actual+=WB.ShiftBy(Spec.CentreM*100.);WheelSpecs.Add(Spec);
        }
    }
    const FVector ActualDimensions=Actual.GetSize()/100.;
    if(!ActualDimensions.Equals(Dimensions,.025)||FMath::Abs(Actual.Min.Z)>.5||FMath::Abs(Actual.GetCenter().X)>.5||FMath::Abs(Actual.GetCenter().Y)>.5) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_BOUNDS_REJECTED id=%s"),*Target.ModelId);return false;
    }
    auto* Part=NewObject<UStaticMeshComponent>(this);
    Part->SetMobility(EComponentMobility::Movable);Part->SetStaticMesh(Mesh);Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Part->SetRenderCustomDepth(true);Part->SetCustomDepthStencilValue(Stencil);Part->RegisterComponent();
    SceneComponents.Add(Part);Target.Mesh=Part;Target.Parts.Add(Part);Target.bGroundAsset=true;Target.VehicleClass=Row->GetStringField(TEXT("vehicle_class"));
    bool Complete=false;
    ON_SCOPE_EXIT {if(!Complete){DestroyLaneTargetExtras(Target);for(auto* Each:Target.Parts){SceneComponents.Remove(Each);Each->DestroyComponent();}Target.Mesh=nullptr;Target.Parts.Empty();Target.GroundWheels.Empty();Target.GroundLamps.Empty();Target.bGroundAsset=false;Target.GroundAssignment.Reset();}};
    TArray<TSharedPtr<FJsonValue>> WheelProof;
    for(const auto& Spec:WheelSpecs) {
        auto* W=NewObject<UStaticMeshComponent>(this);
        W->SetMobility(EComponentMobility::Movable);W->SetStaticMesh(Spec.Mesh);W->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        W->SetRenderCustomDepth(true);W->SetCustomDepthStencilValue(Stencil);W->SetupAttachment(Part);
        FTruthGroundWheel Wheel;Wheel.Mesh=W;Wheel.RadiusM=Spec.RadiusM;Wheel.bSteer=Spec.bSteer;Wheel.CentreCm=Spec.CentreM*100.;Wheel.ScaleRel=Spec.bMirror?FVector(1,-1,1):FVector::OneVector;
        W->SetRelativeLocation(Wheel.CentreCm);W->SetRelativeScale3D(Wheel.ScaleRel);W->RegisterComponent();
        SceneComponents.Add(W);Target.Parts.Add(W);Target.GroundWheels.Add(Wheel);
        auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("mesh"),Spec.Mesh->GetPathName());Proof->SetArrayField(TEXT("centre_m"),GroundColor(FLinearColor(Spec.CentreM.X,Spec.CentreM.Y,Spec.CentreM.Z)));
        Proof->SetNumberField(TEXT("radius_m"),Spec.RadiusM);Proof->SetBoolField(TEXT("steer"),Spec.bSteer);Proof->SetBoolField(TEXT("mirror"),Spec.bMirror);
        WheelProof.Add(MakeShared<FJsonValueObject>(Proof));
    }
    Target.GroundRigWheelbaseM=Target.GroundDimensions.wheelbase;
    Target.GroundAssignment=MakeShared<FJsonObject>();
    auto Assignment=Target.GroundAssignment;Assignment->SetStringField(TEXT("target_id"),Target.Id);Assignment->SetStringField(TEXT("model_id"),Target.ModelId);
    Assignment->SetObjectField(TEXT("model"),Row);Assignment->SetStringField(TEXT("paint_request"),GroundVehiclePaint);
    FLinearColor Color;TArray<TSharedPtr<FJsonValue>> Materials;
    float PaintMetallic=0,PaintRoughness=.5;FString PaintName,PaintBasis;
    bool ApplyPaint=false;
    if(bV2) {
        FString BodyType;Row->TryGetStringField(TEXT("body_type"),BodyType);
        double Lat=Latitude,Lon=Longitude;const TSharedPtr<FJsonObject>* Origin=nullptr;
        if(LoadedScene&&LoadedScene->TryGetObjectField(TEXT("origin"),Origin)){(*Origin)->TryGetNumberField(TEXT("latitude"),Lat);(*Origin)->TryGetNumberField(TEXT("longitude"),Lon);}
        ApplyPaint=GroundPaintV2(GroundVehiclePaint,Target.Id,Seed,BodyType==TEXT("taxi"),Lat,Lon,Color,PaintMetallic,PaintRoughness,PaintName,PaintBasis);
    } else ApplyPaint=GroundPaintColor(GroundVehiclePaint,Target.Id,Seed,Color);
    if(ApplyPaint) {
        const TArray<TSharedPtr<FJsonValue>>* Slots=nullptr;
        if(!Row->TryGetArrayField(TEXT("paint_slots"),Slots))return false;
        TSet<int32> Seen;
        for(const auto& Value:*Slots) {
            if(bV2) {  // v2: dynamic instance of the slot's own paint instance (keeps its texture, normal and paint mask)
                const auto Slot=Value->AsObject();double Number=0;FString Source,Template;
                if(!Slot||!Slot->TryGetNumberField(TEXT("slot"),Number)||Number!=FMath::FloorToDouble(Number)||Number<0||Number>=Part->GetNumMaterials()||Seen.Contains(int32(Number))||
                   !Slot->TryGetStringField(TEXT("source_material"),Source)||!Slot->TryGetStringField(TEXT("template"),Template)||!Template.StartsWith(TEXT("/Game/Vehicles/V2/")))return false;
                Seen.Add(int32(Number));
                auto* Original=Part->GetMaterial(int32(Number));
                if(!Original||Original->GetPathName()!=Source||!Original->GetBaseMaterial()||Original->GetBaseMaterial()->GetPathName()!=Template)return false;
                auto* Dynamic=UMaterialInstanceDynamic::Create(Original,this);
                Dynamic->SetVectorParameterValue(TEXT("PaintColor"),Color);Dynamic->SetScalarParameterValue(TEXT("PaintAmount"),1.f);
                Dynamic->SetScalarParameterValue(TEXT("Metallic"),PaintMetallic);Dynamic->SetScalarParameterValue(TEXT("Roughness"),PaintRoughness);
                FLinearColor ActualColor;float Amount=0,ActualMetallic=-1;
                if(!Dynamic->GetVectorParameterValue(FMaterialParameterInfo(TEXT("PaintColor")),ActualColor)||!ActualColor.Equals(Color,1e-6f)||
                   !Dynamic->GetScalarParameterValue(FMaterialParameterInfo(TEXT("PaintAmount")),Amount)||Amount!=1.f||
                   !Dynamic->GetScalarParameterValue(FMaterialParameterInfo(TEXT("Metallic")),ActualMetallic)||ActualMetallic!=PaintMetallic)return false;
                Part->SetMaterial(int32(Number),Dynamic);
                auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("slot"),Number);Proof->SetStringField(TEXT("source_material"),Source);
                Proof->SetStringField(TEXT("template"),Template);Proof->SetArrayField(TEXT("linear_rgb"),GroundColor(ActualColor));Proof->SetBoolField(TEXT("readback_passed"),true);
                Proof->SetNumberField(TEXT("metallic"),PaintMetallic);Proof->SetNumberField(TEXT("roughness"),PaintRoughness);
                Materials.Add(MakeShared<FJsonValueObject>(Proof));continue;
            }
            const auto Slot=Value->AsObject();double Number=0;FString Source,Template;
            if(!Slot||!Slot->TryGetNumberField(TEXT("slot"),Number)||Number!=FMath::FloorToDouble(Number)||Number<0||Number>=Part->GetNumMaterials()||Seen.Contains(int32(Number))||
               !Slot->TryGetStringField(TEXT("source_material"),Source)||!Slot->TryGetStringField(TEXT("template"),Template)||!Template.StartsWith(TEXT("/Game/Vehicles/Paint/")))return false;
            Seen.Add(int32(Number));
            auto* Original=Part->GetMaterial(int32(Number));auto* Parent=LoadObject<UMaterialInterface>(nullptr,*Template);
            if(!Original||Original->GetPathName()!=Source||!Parent)return false;
            auto* Dynamic=UMaterialInstanceDynamic::Create(Parent,this);
            Dynamic->SetVectorParameterValue(TEXT("PaintColor"),Color);
            for(const TCHAR* Parameter:{TEXT("Metallic"),TEXT("Roughness"),TEXT("Specular")}) {
                const FString Field=FString(Parameter).ToLower();double Scalar=0;
                if(!Slot->TryGetNumberField(Field,Scalar)||!FMath::IsFinite(Scalar)||Scalar<0||Scalar>1)return false;
                Dynamic->SetScalarParameterValue(Parameter,float(Scalar));
                float ActualScalar=0;
                if(!Dynamic->GetScalarParameterValue(FMaterialParameterInfo(Parameter),ActualScalar)||!FMath::IsNearlyEqual(double(ActualScalar),Scalar,1e-6))return false;
            }
            Part->SetMaterial(int32(Number),Dynamic);
            FLinearColor ActualColor;bool ExpectedTwoSided=false;
            if(!Dynamic->GetVectorParameterValue(FMaterialParameterInfo(TEXT("PaintColor")),ActualColor)||!ActualColor.Equals(Color,1e-6)||
               !Slot->TryGetBoolField(TEXT("two_sided"),ExpectedTwoSided)||Dynamic->IsTwoSided()!=ExpectedTwoSided)return false;
            auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("slot"),Number);Proof->SetStringField(TEXT("source_material"),Source);
            Proof->SetStringField(TEXT("template"),Template);Proof->SetArrayField(TEXT("linear_rgb"),GroundColor(ActualColor));Proof->SetBoolField(TEXT("readback_passed"),true);
            Materials.Add(MakeShared<FJsonValueObject>(Proof));
        }
    }
    Assignment->SetArrayField(TEXT("changed_body_slots"),Materials);Assignment->SetBoolField(TEXT("source_appearance_retained"),Materials.IsEmpty());
    if(bV2) {
        auto RigProof=MakeShared<FJsonObject>();
        if(!Materials.IsEmpty()){RigProof->SetStringField(TEXT("paint_colour"),PaintName);RigProof->SetStringField(TEXT("paint_basis"),PaintBasis);}
        RigProof->SetArrayField(TEXT("wheels"),WheelProof);
        RigProof->SetStringField(TEXT("wheel_model"),TEXT("Spin = travelled path distance / radius (deterministic from the dataset clock); front-wheel steer = atan(wheelbase * path curvature over +-0.75 m), clamped +-35 deg (bicycle model, visual only; no tyre slip or suspension)."));
        // Lamps: brake/tail/head slot indices on the body mesh drive LampRadiance on dynamic instances.
        const TSharedPtr<FJsonObject>* Lights=nullptr;TMap<int32,uint8> LampRoles;
        if(Row->TryGetObjectField(TEXT("lights"),Lights)) {
            struct FLampField{const TCHAR* Key;uint8 Value;};
            const FLampField Fields[]={{TEXT("brake_slots"),1},{TEXT("tail_slots"),2},{TEXT("head_slots"),4},{TEXT("indicator_slots"),8},{TEXT("reverse_slots"),16},{TEXT("beacon_slots"),32}};
            for(const auto& F:Fields) {
                const TArray<TSharedPtr<FJsonValue>>* Indices=nullptr;
                if(!(*Lights)->TryGetArrayField(F.Key,Indices))continue;
                for(const auto& V:*Indices){double N=-1;if(!V->TryGetNumber(N)||N<0||N>=Part->GetNumMaterials()||N!=FMath::FloorToDouble(N))return false;LampRoles.FindOrAdd(int32(N))|=F.Value;}
            }
        }
        TArray<TSharedPtr<FJsonValue>> LampProof;
        for(const auto& Pair:LampRoles) {
            auto* Original=Part->GetMaterial(Pair.Key);
            if(!Original||!Original->GetBaseMaterial()||!Original->GetBaseMaterial()->GetName().StartsWith(TEXT("M_VehV2_Lamp")))return false;
            auto* Dynamic=UMaterialInstanceDynamic::Create(Original,this);Dynamic->SetScalarParameterValue(TEXT("LampRadiance"),0.f);Part->SetMaterial(Pair.Key,Dynamic);
            FTruthGroundLamp Lamp;Lamp.Material=Dynamic;Lamp.Slot=Pair.Key;Lamp.Roles=Pair.Value;Target.GroundLamps.Add(Lamp);
            auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("slot"),Pair.Key);Proof->SetStringField(TEXT("source_material"),Original->GetPathName());
            Proof->SetBoolField(TEXT("brake"),(Pair.Value&1)!=0);Proof->SetBoolField(TEXT("tail"),(Pair.Value&2)!=0);Proof->SetBoolField(TEXT("head"),(Pair.Value&4)!=0);
            Proof->SetBoolField(TEXT("indicator"),(Pair.Value&8)!=0);Proof->SetBoolField(TEXT("reverse"),(Pair.Value&16)!=0);Proof->SetBoolField(TEXT("beacon"),(Pair.Value&32)!=0);
            LampProof.Add(MakeShared<FJsonValueObject>(Proof));
        }
        RigProof->SetArrayField(TEXT("lamps"),LampProof);
        RigProof->SetStringField(TEXT("lamp_model"),FString::Printf(TEXT("Brake %.0f when path-schedule deceleration < -0.6 m/s2 (+-0.25 s central difference) or speed < 0.3 m/s; tail %.0f and head %.0f scaled by the street-light night factor smoothstep(clamp(-sun_altitude/6 deg)). traffic v3: indicator %.0f per side (LampLeft/LampRight) flashing 1.5 Hz 50 %% duty during the prepared lane_traffic_v1 lamps.indicator intervals; reverse %.0f during lamps.reverse intervals. Emissive-unit priors, not measured lamp photometry."),LampBrakeRadiance,LampTailRadiance,LampHeadRadiance,LampIndicatorRadiance,LampReverseRadiance));
        Assignment->SetObjectField(TEXT("vehicle_rig_v2"),RigProof);
    }
    if(bLaneTraffic)ApplyLaneAppearance(this,Target,Part,Row,Index,Dimensions,GroundVehiclePaint!=TEXT("Source"));
    // traffic v3 (prepared rows only): lamp intervals, steering-side mirror, seated rider on two-wheelers, headlamp anchor
    if(bLaneTraffic) {
        const auto LaneRow=TruthLaneRow(this,Index);const TSharedPtr<FJsonObject>* Lamps=nullptr;
        auto Intervals=[](const TSharedPtr<FJsonObject>& L,const TCHAR* Key,TArray<FVector>& Out)->bool{
            const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!L->TryGetArrayField(Key,A))return true;
            for(const auto& V:*A){const TArray<TSharedPtr<FJsonValue>>* E=nullptr;double T0=0,T1=0;FString Side;
                if(!V->TryGetArray(E)||E->Num()!=3||!(*E)[0]->TryGetNumber(T0)||!(*E)[1]->TryGetNumber(T1)||!(*E)[2]->TryGetString(Side)||!(T1>T0)||!FMath::IsFinite(T0)||!FMath::IsFinite(T1))return false;
                Out.Add(FVector(T0,T1,Side==TEXT("left")?-1.:Side==TEXT("right")?1.:0.));}
            return true;};
        if(LaneRow&&LaneRow->TryGetObjectField(TEXT("lamps"),Lamps)&&(!Intervals(*Lamps,TEXT("indicator"),Target.LampIndicator)||!Intervals(*Lamps,TEXT("reverse"),Target.LampReverse)))return false;
        if(LaneRow&&LaneRow->TryGetObjectField(TEXT("lamps"),Lamps)){TArray<FVector> H;   // hazard = both indicators
           if(!Intervals(*Lamps,TEXT("hazard"),H))return false;for(auto& E:H){E.Z=0;Target.LampIndicator.Add(E);}}
        bool Mirror=false;
        if(bV2&&LaneRow&&LaneRow->TryGetBoolField(TEXT("steering_mirror"),Mirror)&&Mirror) {
            // whole rig mirrored across the vehicle centre plane: the modelled steering wheel moves to the other side
            Part->SetRelativeScale3D(FVector(1,-1,1));Target.bSteeringMirror=true;
        }
        const double LengthM=Dimensions.X,HeightM=Dimensions.Z;
        Target.HeadLampCm=FVector((LengthM*.5-.08)*100,0,FMath::Clamp(bTwoWheeler?HeightM*.62:HeightM*.42,.5,1.15)*100);
        auto V3=MakeShared<FJsonObject>();V3->SetBoolField(TEXT("steering_mirrored"),Target.bSteeringMirror);
        V3->SetNumberField(TEXT("indicator_intervals"),Target.LampIndicator.Num());V3->SetNumberField(TEXT("reverse_intervals"),Target.LampReverse.Num());
        V3->SetArrayField(TEXT("headlamp_anchor_flu_m"),GroundColor(FLinearColor(Target.HeadLampCm.X/100,0,Target.HeadLampCm.Z/100)));
        if(Target.bSteeringMirror)V3->SetStringField(TEXT("steering_mirror_scope"),TEXT("Body and wheels rendered with local scale (1,-1,1): the modelled steering wheel/interior is on the other side for the local driving convention; badges/text are mirrored too. Poses and dimensions are unchanged (symmetric bounds)."));
        const TSharedPtr<FJsonObject>* Rider=nullptr;const TSharedPtr<FJsonObject>* Anchors=nullptr;
        if(bTwoWheeler&&LaneRow&&LaneRow->TryGetObjectField(TEXT("rider"),Rider)) {
            if(!Row->TryGetObjectField(TEXT("rider"),Anchors)||!BuildLaneRider(Target,*Rider,*Anchors,Stencil)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LANE_RIDER_FAILED id=%s"),*Target.Id);return false;}
        }
        Assignment->SetObjectField(TEXT("traffic_v3"),V3);
    }
    // number plates v1 (tools/vehicle_plates_v1.py): region-plausible random plates as plane parts of the body (label
    // owner = this vehicle); the cell is hash(seed, target id) inside the prepared scene's vehicle_mix.region pool.
    if(bV2&&!FParse::Param(FCommandLine::Get(),TEXT("TTNoPlates"))) {
        static TSharedPtr<FJsonObject> Plates;static bool bPlatesLoaded=false;
        if(!bPlatesLoaded){bPlatesLoaded=true;FString Text;
            if(FFileHelper::LoadFileToString(Text,*(FPaths::ProjectDir()/TEXT("data/assets/vehicles/vehicle_plates_v1.json"))))FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Plates);}
        const TSharedPtr<FJsonObject>* Models=nullptr;const TSharedPtr<FJsonObject>* Anchor=nullptr;const TSharedPtr<FJsonObject>* Pools=nullptr;
        static UStaticMesh* PlaneMesh=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Plane.Plane"));
        static UMaterialInterface* PlateMaster=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Vehicles/Plates/M_VehPlate_v1.M_VehPlate_v1"));
        if(Plates&&PlaneMesh&&PlateMaster&&Plates->TryGetObjectField(TEXT("models"),Models)&&(*Models)->TryGetObjectField(Target.ModelId,Anchor)&&Plates->TryGetObjectField(TEXT("pools"),Pools)) {
            FString Region=TEXT("default");const TSharedPtr<FJsonObject>* Mix=nullptr;
            if(bLaneTraffic&&LaneTrafficKey&&LaneTrafficKey->TryGetObjectField(TEXT("vehicle_mix"),Mix))(*Mix)->TryGetStringField(TEXT("region"),Region);
            const TSharedPtr<FJsonObject>* Pool=nullptr;if(!(*Pools)->TryGetObjectField(Region,Pool))(*Pools)->TryGetObjectField(TEXT("default"),Pool);
            const TArray<TSharedPtr<FJsonValue>>* Entries=nullptr;const TArray<TSharedPtr<FJsonValue>>& Cells=Plates->GetArrayField(TEXT("cells"));
            if(Pool&&(*Pool)->TryGetArrayField(bTwoWheeler?TEXT("moto"):TEXT("car"),Entries)&&Entries->Num()>0) {
                const auto Entry=(*Entries)[FCrc::StrCrc32(*(FString::FromInt(Seed)+TEXT("/plates_v1/")+Target.Id))%uint32(Entries->Num())]->AsObject();
                double Dirt=0;if(const auto Look=bLaneTraffic?TruthLaneAppearance(this,Index):nullptr)Look->TryGetNumberField(TEXT("dirt"),Dirt);
                auto PlateProof=MakeShared<FJsonObject>();PlateProof->SetStringField(TEXT("region"),Region);
                for(const TCHAR* Side:{TEXT("rear"),TEXT("front")}) {
                    const TSharedPtr<FJsonObject>* At=nullptr;const TArray<TSharedPtr<FJsonValue>>* Loc=nullptr;double CellId=-1;
                    if(!(*Anchor)->TryGetObjectField(Side,At)||!(*At)->TryGetArrayField(TEXT("location_cm"),Loc)||Loc->Num()!=3||!Entry->TryGetNumberField(Side,CellId)||CellId<0||CellId>=Cells.Num())continue;
                    const auto Cell=Cells[int32(CellId)]->AsObject();const auto& C=Cell->GetArrayField(TEXT("cell"));const auto& Size=Cell->GetArrayField(TEXT("size_m"));
                    const bool Rear=FCString::Strcmp(Side,TEXT("rear"))==0;
                    auto* Plate=NewObject<UStaticMeshComponent>(this);Plate->SetMobility(EComponentMobility::Movable);Plate->SetStaticMesh(PlaneMesh);
                    Plate->SetCollisionEnabled(ECollisionEnabled::NoCollision);Plate->SetCastShadow(false);Plate->SetRenderCustomDepth(true);Plate->SetCustomDepthStencilValue(Stencil);
                    Plate->SetupAttachment(Part);Plate->SetRelativeLocation(FVector((*Loc)[0]->AsNumber(),(*Loc)[1]->AsNumber(),(*Loc)[2]->AsNumber()));
                    // plane normal +Z -> -X (rear) / +X (front); plane local X up the plate, local Y to the viewer's right
                    Plate->SetRelativeRotation(Rear?FRotator(90,0,0):FRotator(90,180,0));
                    Plate->SetRelativeScale3D(FVector(Size[1]->AsNumber(),Size[0]->AsNumber()*(Target.bSteeringMirror?-1.:1.),1));
                    auto* Dyn=UMaterialInstanceDynamic::Create(PlateMaster,this);
                    Dyn->SetVectorParameterValue(TEXT("Cell"),FLinearColor(C[0]->AsNumber(),C[1]->AsNumber(),C[2]->AsNumber(),C[3]->AsNumber()));
                    Dyn->SetScalarParameterValue(TEXT("Dirt"),float(FMath::Clamp(.35*Dirt,0.,.6)));Plate->SetMaterial(0,Dyn);
                    Plate->ComponentTags.Add(FName(TEXT("tt_part:number_plate")));Plate->RegisterComponent();SceneComponents.Add(Plate);Target.Parts.Add(Plate);
                    PlateProof->SetNumberField(FString(Side)+TEXT("_cell"),CellId);
                }
                Assignment->SetObjectField(TEXT("plates_v1"),PlateProof);
            }
        }
    }
    Complete=true;return true;
}

truthground::Support ATruthSimulation::GroundVehiclePose(const FTruthTarget& Target,const truthtraffic::Vehicle& Vehicle) const {
    const auto Pose=TrafficPaths[Vehicle.path].at(Vehicle.distance);
    auto Support=truthground::support(ContactRoad,Pose.position,Pose.tangent,Target.GroundDimensions);
    if(Target.VehicleClass==TEXT("motorcycle")&&Vehicle.distance>=0) {
        // traffic v3 two-wheeler lean about the ground contact line: steady-turn balance tan(lean) = v^2 kappa / g
        // (path curvature over +-1.5 m, clamped to 30 deg); part of the recorded pose, not a tyre/balance model.
        const auto& Path=TrafficPaths[Vehicle.path];const double D=Vehicle.distance,A=FMath::Max(0.,D-1.5),B=FMath::Min(Path.length(),D+1.5);
        const auto T0=Path.at(A).tangent,T1=Path.at(B).tangent;
        const double Kappa=B>A?FMath::Atan2(T0.x*T1.y-T0.y*T1.x,T0.x*T1.x+T0.y*T1.y)/(B-A):0.;
        const double Lean=FMath::Clamp(FMath::Atan(Vehicle.speed*Vehicle.speed*Kappa/9.81),-FMath::DegreesToRadians(30.),FMath::DegreesToRadians(30.));
        const double C=FMath::Cos(Lean),S=FMath::Sin(Lean);const auto U=Support.rotation.up,L=Support.rotation.left;
        Support.rotation.up=(U*C+L*S).unit();Support.rotation.left=(L*C-U*S).unit();
    }
    return Support;
}

void ATruthSimulation::UpdateGroundVehicleRig(FTruthTarget& Target,const truthtraffic::Vehicle& Vehicle) {
    if(Target.GroundWheels.IsEmpty()&&Target.GroundLamps.IsEmpty())return;
    const auto& Path=TrafficPaths[Vehicle.path];const double Distance=FMath::Max(0.,Vehicle.distance);
    if(!Target.GroundWheels.IsEmpty()) {
        const double A=FMath::Max(0.,Distance-.75),B=FMath::Min(Path.length(),Distance+.75);
        const auto T0=Path.at(A).tangent,T1=Path.at(B).tangent;
        const double Curvature=B>A?FMath::Atan2(T0.x*T1.y-T0.y*T1.x,T0.x*T1.x+T0.y*T1.y)/(B-A):0.;  // ENU, + = left turn
        const double Steer=FMath::Clamp(FMath::Atan(Target.GroundRigWheelbaseM*Curvature),-FMath::DegreesToRadians(35.),FMath::DegreesToRadians(35.));
        for(auto& W:Target.GroundWheels) {
            const double Roll=FMath::Fmod(Distance/W.RadiusM,2*PI);
            // Unreal yaw is clockwise from above (Y right): an ENU left steer is a negative yaw; forward roll is negative pitch.
            // a steering-mirrored rig (local scale Y -1) reverses yaw about the local Z axis: steer is negated there
            W.Mesh->SetRelativeRotation(FRotator(-FMath::RadiansToDegrees(Roll),W.bSteer?(Target.bSteeringMirror?1.:-1.)*FMath::RadiansToDegrees(Steer):0.,0.));
        }
    }
    if(!Target.GroundLamps.IsEmpty()) {
        FTruthLampState State;
        if(Path.scheduled())State=LaneLampStateAt(Target,Path,Vehicle.time);   // same function writes vehicle_lamp_states.csv
        else {
            State.bActive=true;State.Speed=Vehicle.speed;State.Acceleration=Vehicle.acceleration;
            State.bBrake=Vehicle.speed<.3||Vehicle.acceleration<-.6;
            double Night=FMath::Clamp(-LastSunAltitudeDeg/6.,0.,1.);State.Night=Night*Night*(3-2*Night);
        }
        const bool Parked=State.bParked;const double Night=State.Night;
        // indicator sides in mesh space: a steering-mirrored rig has its local left on the vehicle's right
        const bool LeftLit=State.bFlashOn&&(Target.bSteeringMirror?State.bIndicatorRight:State.bIndicatorLeft);
        const bool RightLit=State.bFlashOn&&(Target.bSteeringMirror?State.bIndicatorLeft:State.bIndicatorRight);
        for(auto& Lamp:Target.GroundLamps) {
            float Radiance=0;
            if((Lamp.Roles&1)&&State.bBrake)Radiance=FMath::Max(Radiance,LampBrakeRadiance);
            if((Lamp.Roles&2)&&!Parked)Radiance=FMath::Max(Radiance,float(LampTailRadiance*Night));
            if((Lamp.Roles&4)&&!Parked)Radiance=FMath::Max(Radiance,float(LampHeadRadiance*Night));
            if((Lamp.Roles&16)&&State.bReverse)Radiance=FMath::Max(Radiance,LampReverseRadiance);
            if(Radiance!=Lamp.Last){Lamp.Material->SetScalarParameterValue(TEXT("LampRadiance"),Radiance);Lamp.Last=Radiance;}
            if(Lamp.Roles&32) {   // vehicles v4 light bar: half of the service vehicles are on call (hash of seed + id), left / right halves alternate at 2 Hz
                const bool OnCall=FCrc::StrCrc32(*(FString::FromInt(Seed)+TEXT("/beacon_v4/")+Target.Id))%2u==0u;
                const bool Phase=FMath::Fmod(Vehicle.time*4.,2.)<1.;
                const float L=OnCall&&Phase?LampBeaconRadiance:0.f,R=OnCall&&!Phase?LampBeaconRadiance:0.f;
                if(L!=Lamp.LastLeft){Lamp.Material->SetScalarParameterValue(TEXT("LampLeft"),L);Lamp.LastLeft=L;}
                if(R!=Lamp.LastRight){Lamp.Material->SetScalarParameterValue(TEXT("LampRight"),R);Lamp.LastRight=R;}
            }
            if(Lamp.Roles&8) {
                const float L=LeftLit?LampIndicatorRadiance:0.f,R=RightLit?LampIndicatorRadiance:0.f;
                if(L!=Lamp.LastLeft){Lamp.Material->SetScalarParameterValue(TEXT("LampLeft"),L);Lamp.LastLeft=L;}
                if(R!=Lamp.LastRight){Lamp.Material->SetScalarParameterValue(TEXT("LampRight"),R);Lamp.LastRight=R;}
            }
        }
    }
}

void ATruthSimulation::ConfigureGroundVehicleMotion(FTruthTarget& Target,truthtraffic::Vehicle& Vehicle) const {
    Vehicle.length=Target.GroundDimensions.length;
    // Conservative scene class priors, explicitly not model-specific measured
    // acceleration, braking, payload, grip or maximum-performance calibration.
    Vehicle.maximumSpeed=55.;
    if(Target.VehicleClass==TEXT("van")){Vehicle.maximumSpeed=36.;Vehicle.maximumAcceleration=1.3;Vehicle.timeHeadway=1.8;}
    else if(Target.VehicleClass==TEXT("truck")||Target.VehicleClass==TEXT("bus")) {
        Vehicle.maximumSpeed=Target.VehicleClass==TEXT("truck")?25.:22.;Vehicle.maximumAcceleration=.85;
        Vehicle.comfortableBraking=1.8;Vehicle.timeHeadway=2.;Vehicle.maximumJerk=1.5;
    }else if(Target.VehicleClass==TEXT("ground_vehicle")) {
        Vehicle.maximumSpeed=12.5;Vehicle.maximumAcceleration=.8;Vehicle.comfortableBraking=1.5;Vehicle.timeHeadway=2.;Vehicle.maximumJerk=1.5;
    }
    auto Prior=MakeShared<FJsonObject>();Prior->SetStringField(TEXT("scope"),TEXT("Conservative simulation class priors; not measured or manufacturer performance calibration. Road/curve/end-stop limits take precedence."));
    Prior->SetNumberField(TEXT("length_m"),Vehicle.length);Prior->SetNumberField(TEXT("maximum_speed_mps"),Vehicle.maximumSpeed);
    Prior->SetNumberField(TEXT("maximum_acceleration_mps2"),Vehicle.maximumAcceleration);Prior->SetNumberField(TEXT("comfortable_braking_mps2"),Vehicle.comfortableBraking);
    Prior->SetNumberField(TEXT("time_headway_s"),Vehicle.timeHeadway);Prior->SetNumberField(TEXT("maximum_jerk_mps3"),Vehicle.maximumJerk);
    Target.GroundAssignment->SetObjectField(TEXT("motion_class_priors"),Prior);
}

bool ATruthSimulation::SaveGroundVehicleProvenance() {
    if(!GroundVehicleCatalog)return true;
    if(!FFileHelper::SaveStringToFile(GroundVehicleCatalogText,*(RunDirectory/TEXT("ground_catalog.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
    auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("catalog_file"),TEXT("ground_catalog.json"));Proof->SetStringField(TEXT("catalog_sha256"),GroundVehicleCatalogHash);
    Proof->SetStringField(TEXT("pose_reference"),TEXT("Per-model ground-centred mesh origin, ENU metres. ground_vehicle_poses.csv stores the same origin and FLU-to-ENU quaternion."));
    Proof->SetStringField(TEXT("support_model"),TEXT("Deterministic sampled inset road-footprint plane; model wheelbase if documented, otherwise 0.64*length. No calibrated wheel anchors, tyre-force model, animated wheels or suspension dynamics for these combined meshes."));
    Proof->SetStringField(TEXT("traffic_model"),TEXT("Model length controls spawn clearance, IDM following and route-end stopping; road speed and curvature/braking envelope control speed with conservative class-specific acceleration, speed and headway priors. Manufacturer performance, junction connectivity, signals, lane changes and full swept-body clearance remain pending in native mode."));
    TArray<TSharedPtr<FJsonValue>> Assignments;
    for(const auto& Target:Targets)if(Target.GroundAssignment)Assignments.Add(MakeShared<FJsonValueObject>(Target.GroundAssignment));
    Proof->SetArrayField(TEXT("assignments"),Assignments);RunManifest->SetObjectField(TEXT("ground_vehicle_assets"),Proof);
    if(bLaneTraffic&&!SaveLaneLampStates())return false;   // traffic v3 vehicle_lamp_states.csv (TruthLaneTrafficV3.cpp)
    GroundPoseFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("ground_vehicle_poses.csv"))));
    if(!GroundPoseFile)return false;
    const FString Header=TEXT("frame,time_s,target_id,model_id,east_m,north_m,up_m,qx,qy,qz,qw,road_support_valid,sampled_plane_residual_m\n");
    FTCHARToUTF8 Bytes(*Header);GroundPoseFile->Serialize((void*)Bytes.Get(),Bytes.Length());return !GroundPoseFile->IsError();
}

void ATruthSimulation::SetGroundVehiclePaint(const FString& Value) {
    if(bRunning||bDatasetRendering||bPreparing){SetStatus(TEXT("Stop the current run before changing vehicle paint."));return;}
    GroundVehiclePaint=Value;SetStatus(TEXT("Ground body paint: ")+Value+TEXT(". Applies to the next run."));
}
