#include "TruthSimulation.h"
#include "TruthInlandWaterV4.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/SpotLightComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
// Night v1: street-lamp lenses are grouped by lamp colour (CCT bucket) so HPS / LED / metal-halide heads glow in their own
// colour. Kept outside the class (no header change): one entry per simulation, rebuilt with the lamps.
struct FLensBucket {double Kelvin=3000;TWeakObjectPtr<UMaterialInstanceDynamic> Material;};
TMap<const ATruthSimulation*,TArray<FLensBucket>>& LensBuckets(){static TMap<const ATruthSimulation*,TArray<FLensBucket>> M;return M;}
int32 KelvinBucket(double K){return K<2300?0:K<3400?1:K<4500?2:3;}
FString LampSha(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];SHA256(B.GetData(),B.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
// -TTNightLampPriors=<json> (+ -TTNightLampPriorsSha): per-fixture lamp type priors from tools/night_v1.py, by fixture index
TMap<int32,TPair<double,double>> LampPriors(FString& Status){
    TMap<int32,TPair<double,double>> Out;FString Path;
    if(!FParse::Value(FCommandLine::Get(),TEXT("TTNightLampPriors="),Path)){Status=TEXT("none");return Out;}
    TArray<uint8> Bytes;FString Expected,Text;TSharedPtr<FJsonObject> Obj;
    if(!FFileHelper::LoadFileToArray(Bytes,*Path)||Bytes.Num()>64*1024*1024){Status=TEXT("unreadable");return Out;}
    if(FParse::Value(FCommandLine::Get(),TEXT("TTNightLampPriorsSha="),Expected)&&Expected.ToLower()!=LampSha(Bytes)){Status=TEXT("sha256_mismatch");return Out;}
    FFileHelper::BufferToString(Text,Bytes.GetData(),Bytes.Num());
    const TArray<TSharedPtr<FJsonValue>>* Rows=nullptr;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Obj)||!Obj||!Obj->TryGetArrayField(TEXT("fixtures"),Rows)){Status=TEXT("json");return Out;}
    for(const auto& V:*Rows){const TSharedPtr<FJsonObject>* R=nullptr;if(!V->TryGetObject(R))continue;
        double I=-1,K=0,L=0;(*R)->TryGetNumberField(TEXT("index"),I);(*R)->TryGetNumberField(TEXT("temperature_k"),K);(*R)->TryGetNumberField(TEXT("lumens"),L);
        if(I>=0&&K>=1500&&K<=8000&&L>=100&&L<=60000)Out.Add(int32(I),TPair<double,double>(K,L));}
    Status=FPaths::GetCleanFilename(Path);return Out;
}
}

void ATruthSimulation::BuildStreetLights() {
    const TSharedPtr<FJsonObject>* Lighting=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("street_lighting"),Lighting)) return;
    const auto& Fixtures=(*Lighting)->GetArrayField(TEXT("fixtures"));
    if(Fixtures.IsEmpty()) return;
    auto* Cylinder=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
    auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
    auto* LensBase=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_StreetLampLens.M_StreetLampLens"));
    if(!Cylinder || !Cube || !BaseMaterial || !LensBase) {UE_LOG(LogTemp,Error,TEXT("Street-lamp meshes/materials unavailable"));return;}
    auto* Metal=UMaterialInstanceDynamic::Create(BaseMaterial,this);Metal->SetVectorParameterValue(TEXT("BaseColor"),FLinearColor(.12f,.13f,.14f));
    StreetLensMaterial=UMaterialInstanceDynamic::Create(LensBase,this);
    auto& Buckets=LensBuckets().FindOrAdd(this);Buckets.Reset();
    for(double K:{2050.,3000.,4000.,5000.}){FLensBucket B;B.Kelvin=K;B.Material=K==3000.?StreetLensMaterial.Get():UMaterialInstanceDynamic::Create(LensBase,this);Buckets.Add(B);}
    FString PriorStatus;const TMap<int32,TPair<double,double>> Priors=LampPriors(PriorStatus);int32 PriorsApplied=0;
    auto Group=[this](UStaticMesh* Mesh,UMaterialInterface* Material,bool Shadows) {
        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);C->SetupAttachment(RootComponent);
        C->SetMobility(EComponentMobility::Static);C->SetStaticMesh(Mesh);C->SetMaterial(0,Material);
        C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCastShadow(Shadows);
        C->bAutoRebuildTreeOnInstanceChanges=false;C->RegisterComponent();SceneComponents.Add(C);return C;
    };
    auto* Poles=Group(Cylinder,Metal,true);auto* Arms=Group(Cylinder,Metal,true);
    auto* Housings=Group(Cube,Metal,true);
    UHierarchicalInstancedStaticMeshComponent* LensGroups[4];for(int32 B=0;B<4;++B)LensGroups[B]=Group(Cube,Buckets[B].Material.Get(),false);
    for(auto* C:{Poles,Arms,Housings,LensGroups[0],LensGroups[1],LensGroups[2],LensGroups[3]})C->ComponentTags.Add(TEXT("tt_label:street_light"));   // dataset labels v1
    const FVector CylinderSize=Cylinder->GetBounds().BoxExtent*2;
    for(int32 FixtureIndex=0;FixtureIndex<Fixtures.Num();++FixtureIndex) {
        const auto O=Fixtures[FixtureIndex]->AsObject();
        double Kelvin=O->GetNumberField(TEXT("temperature_k")),Lumens=O->GetNumberField(TEXT("lumens"));
        if(const auto* Prior=Priors.Find(FixtureIndex)){Kelvin=Prior->Key;Lumens=Prior->Value;++PriorsApplied;}
        const auto& P=O->GetArrayField(TEXT("position"));const auto& D=O->GetArrayField(TEXT("arm_direction_enu"));
        // rendered ground (triangle split + inland_water_v3 banks), not the bilinear DEM; no pole standing in water
        FVector Base(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,0);Base.Z=RenderedTerrainHeight(Base.X,Base.Y);
        if(truthinland4::Submerged(Base.X,Base.Y,Base.Z))continue;
        const double Height=O->GetNumberField(TEXT("height_m"))*100;
        FVector Direction(D[0]->AsNumber(),-D[1]->AsNumber(),0);Direction=Direction.GetSafeNormal();
        const double ArmLength=Direction.IsNearlyZero()?0:130;
        const FVector Top=Base+FVector(0,0,Height),Head=Top+Direction*ArmLength;
        Poles->AddInstance(FTransform(FQuat::Identity,Base+FVector(0,0,Height*.5),FVector(12/CylinderSize.X,12/CylinderSize.Y,Height/CylinderSize.Z)),true);
        if(ArmLength>0) Arms->AddInstance(FTransform(FQuat::FindBetweenNormals(FVector::UpVector,Direction),Top+Direction*ArmLength*.5,FVector(7/CylinderSize.X,7/CylinderSize.Y,ArmLength/CylinderSize.Z)),true);
        const FQuat Rotation=Direction.IsNearlyZero()?FQuat::Identity:Direction.Rotation().Quaternion();
        Housings->AddInstance(FTransform(Rotation,Head,FVector(.65,.25,.15)),true);
        LensGroups[KelvinBucket(Kelvin)]->AddInstance(FTransform(Rotation,Head-FVector(0,0,8),FVector(.5,.18,.008)),true);
        auto* Light=NewObject<USpotLightComponent>(this);Light->SetupAttachment(RootComponent);Light->SetMobility(EComponentMobility::Movable);
        Light->SetIntensityUnits(ELightUnits::Lumens);Light->SetUseInverseSquaredFalloff(true);
        Light->SetIntensity(0);Light->SetAttenuationRadius(4000);Light->SetInnerConeAngle(45);Light->SetOuterConeAngle(70);
        Light->SetSourceRadius(8);Light->SetUseTemperature(true);Light->SetTemperature(static_cast<float>(Kelvin));Light->SetCastShadows(true);
        Light->SetRelativeLocation(Head-FVector(0,0,12));Light->SetRelativeRotation(FRotator(-90,0,0));
        Light->RegisterComponent();SceneComponents.Add(Light);StreetLights.Add(Light);StreetLightLumens.Add(Lumens);
    }
    for(auto* C:{Poles,Arms,Housings,LensGroups[0],LensGroups[1],LensGroups[2],LensGroups[3]}) {C->bAutoRebuildTreeOnInstanceChanges=true;C->BuildTreeIfOutdated(false,true);}
    double Inferred=0;(*Lighting)->TryGetNumberField(TEXT("inferred_fixtures"),Inferred);
    if(PriorStatus!=TEXT("none")&&Priors.IsEmpty())UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_NIGHT_LAMP_PRIORS_INVALID %s"),*PriorStatus);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_STREETLIGHTS fixtures=%d inferred=%d generic_photometry=1 lamp_priors=%s applied=%d"),StreetLights.Num(),int32(Inferred),*PriorStatus,PriorsApplied);
}

void ATruthSimulation::UpdateStreetLights(double SunAltitudeDeg) {
    double Factor=bStreetLightsEnabled?FMath::Clamp((-SunAltitudeDeg)/6.,0.,1.):0;
    Factor=Factor*Factor*(3-2*Factor);
    double RoomFactor=FMath::Clamp((-SunAltitudeDeg)/6.,0.,1.);RoomFactor=RoomFactor*RoomFactor*(3-2*RoomFactor);
    for(const auto& Material:NightRoomMaterials)Material->SetScalarParameterValue(TEXT("NightFactor"),RoomFactor);
    for(int32 I=0;I<StreetLights.Num();++I) {
        StreetLights[I]->SetIntensity(static_cast<float>(StreetLightLumens[I]*Factor));
        StreetLights[I]->SetVisibility(Factor>0);
    }
    // Shared generic 3000 K lens, distinct from the actual inverse-square spot
    // illumination. Lens radiance is a display prior, not measured photometry.
    // Lens colour per lamp-colour bucket (HPS ~2050 K, warm LED 3000 K, neutral 4000 K, cool 5000 K+); generic display radiance.
    if(const auto* Buckets=LensBuckets().Find(this)){for(const auto& B:*Buckets)if(B.Material.IsValid())B.Material->SetVectorParameterValue(TEXT("Radiance"),FLinearColor::MakeFromColorTemperature(float(B.Kelvin))*static_cast<float>(28000*Factor));}
    else if(StreetLensMaterial) StreetLensMaterial->SetVectorParameterValue(TEXT("Radiance"),FLinearColor::MakeFromColorTemperature(3000)*static_cast<float>(28000*Factor));
    if(EnvironmentManifest) {
        EnvironmentManifest->SetNumberField(TEXT("streetlight_count"),StreetLights.Num());
        EnvironmentManifest->SetNumberField(TEXT("streetlight_output_fraction"),Factor);
        EnvironmentManifest->SetBoolField(TEXT("streetlights_enabled"),bStreetLightsEnabled);
        EnvironmentManifest->SetStringField(TEXT("streetlight_model"),TEXT("Mapped OSM and labelled inferred positions from scene; generic instanced pole/head, per-fixture lumens/temperature, 40 m inverse-square spotlight radius with dynamic shadows. No municipal fixture or measured IES. Twilight ramp from sun 0 to -6 degrees. Night v1: per-fixture lamp type / CCT priors with -TTNightLampPriors; lens colour by CCT bucket."));
        EnvironmentManifest->SetStringField(TEXT("building_light_model"),TEXT("Inferred occupied rooms: deterministic approximately 35% of room instances, warm wall/floor/ceiling emission, twilight ramp. Artistic appearance prior; not measured occupancy, luminaire photometry or calibrated indirect light."));
    }
}
