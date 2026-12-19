// Original TruthTracks weather v1/v2 surface + precipitation + night layer, MIT. See TruthWeather.h.
#include "TruthWeather.h"
#include "TruthSimulation.h"
#include "TruthStormMath.h"
#include "Camera/CameraActor.h"
#include "Components/DecalComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/RectLightComponent.h"
#include "Components/SpotLightComponent.h"
#include "Camera/CameraComponent.h"
#include "StaticMeshResources.h"
#include "TruthMeshPartition.h"
#include "TruthGroundShadows.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/SkinnedMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/ExponentialHeightFog.h"
#include "Engine/Texture2D.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "HAL/FileManager.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "Materials/MaterialParameterCollection.h"
#include "Materials/MaterialParameterCollectionInstance.h"
#include "Misc/CommandLine.h"
#include "Misc/Compression.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "ProceduralMeshComponent.h"
#include "Serialization/JsonSerializer.h"
#include "Dom/JsonObject.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
constexpr const TCHAR* DecalPaths[4]={TEXT("/Game/Materials/WeatherV1/M_WeatherWetV1.M_WeatherWetV1"),TEXT("/Game/Materials/WeatherV1/M_WeatherGlossV1.M_WeatherGlossV1"),
    TEXT("/Game/Materials/WeatherV1/M_WeatherPuddleV1.M_WeatherPuddleV1"),TEXT("/Game/Materials/WeatherV1/M_WeatherSnowV1.M_WeatherSnowV1")};
constexpr const TCHAR* DecalNames[4]={TEXT("wet_darkening"),TEXT("wet_gloss"),TEXT("puddles"),TEXT("snow_slush")};
constexpr const TCHAR* FlakePath=TEXT("/Game/Materials/WeatherV1/M_WeatherFlakeV1.M_WeatherFlakeV1");
constexpr const TCHAR* WeatherMpcPath=TEXT("/Game/Materials/WeatherV1/MPC_WeatherV1.MPC_WeatherV1");
// Falling snow: world lattice of 1.5 m cells around the camera (same shift/phase scheme as the storm rain).
constexpr double FlakeCellM=1.5,FlakeFallMps=1.1;
constexpr int32 FlakeCellsXY=12,FlakeCellsZ=7,MaxFlakes=16000;
// Spray: puffs emitted on a fixed absolute time grid (no sliding with the shutter), carried back in the vehicle frame.
constexpr double SprayDtS=.07;constexpr int32 SprayPuffsPerStream=12,MaxSprayVehicles=40;
constexpr double SprayRangeM=90;

FString Sha(const TArray<uint8>& B){uint8 H[SHA256_DIGEST_LENGTH];if(!SHA256(B.GetData(),B.Num(),H))return {};return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
bool Finite(double V,double Lo,double Hi){return FMath::IsFinite(V)&&V>=Lo&&V<=Hi;}

struct FWxGeometry {
    TArray<FVector> V,N;TArray<int32> I;TArray<FVector2D> UV;TArray<FLinearColor> C;TArray<FProcMeshTangent> T;
    void Quad(const FVector& P00,const FVector& P10,const FVector& P01,const FVector& P11,const FVector& Normal,const FVector& Tangent,const FLinearColor& Color){
        const int32 B=V.Num();V.Append({P00,P10,P01,P11});I.Append({B,B+1,B+2,B+2,B+1,B+3});
        UV.Append({FVector2D(0,0),FVector2D(1,0),FVector2D(0,1),FVector2D(1,1)});
        for(int K=0;K<4;++K){N.Add(Normal);C.Add(Color);T.Add(FProcMeshTangent(Tangent,false));}
    }
    void Upload(UProceduralMeshComponent* Mesh){if(V.IsEmpty())Mesh->ClearAllMeshSections();else Mesh->CreateMeshSection_LinearColor(0,V,I,N,UV,C,T,false,false);}
};
FVector FacingRight(const FVector& Segment,const FVector& CameraRight){
    const FVector Axis=Segment.GetSafeNormal();FVector Right=CameraRight-Axis*FVector::DotProduct(CameraRight,Axis);
    if(!Right.Normalize())Right=FVector::CrossProduct(Axis,FVector::ForwardVector).GetSafeNormal();return Right;
}
}

ATruthWeatherEffects::ATruthWeatherEffects(){
    PrimaryActorTick.bCanEverTick=false;
    RootComponent=CreateDefaultSubobject<USceneComponent>(TEXT("WeatherRoot"));
    FlakeMesh=CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("Snowflakes"));FlakeMesh->SetupAttachment(RootComponent);
    SprayMesh=CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("VehicleSpray"));SprayMesh->SetupAttachment(RootComponent);
    for(auto* Mesh:{FlakeMesh.Get(),SprayMesh.Get()}){Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);Mesh->SetCastShadow(false);Mesh->bReceivesDecals=false;Mesh->SetVisibility(false);}
}

bool ATruthWeatherEffects::Configure(const FTruthWeatherSettings& Settings,UTexture2D* Mask,UTexture2D* Aux,const FLinearColor& MaskGeo){
    bReady=false;Config=Settings;MaskTexture=Mask;AuxTexture=Aux;Geo=MaskGeo;
    for(UDecalComponent* D:Decals)if(D)D->DestroyComponent();Decals.Reset();DecalMaterials.Reset();
    const bool Want[4]={Config.Wet>0,Config.Wet>0,Config.Puddles>0,Config.Snow>0||Config.Slush>0};
    for(int32 L=0;L<4;++L){
        if(!Want[L])continue;
        auto* Base=LoadObject<UMaterialInterface>(nullptr,DecalPaths[L]);
        if(!Base||!Base->GetMaterial()||Base->GetMaterial()->MaterialDomain!=MD_DeferredDecal){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WEATHER_ASSET_MISSING %s"),DecalPaths[L]);return false;}
        auto* M=UMaterialInstanceDynamic::Create(Base,this);
        M->SetScalarParameterValue(TEXT("Wet"),float(Config.Wet));M->SetScalarParameterValue(TEXT("Puddle"),float(Config.Puddles));M->SetScalarParameterValue(TEXT("Rain"),float(Config.Rain));
        M->SetScalarParameterValue(TEXT("Snow"),float(Config.Snow));M->SetScalarParameterValue(TEXT("Slush"),float(Config.Slush));M->SetScalarParameterValue(TEXT("Seed"),float(Config.Seed%997));
        M->SetScalarParameterValue(TEXT("MaskOn"),Mask&&Aux?1.f:0.f);M->SetVectorParameterValue(TEXT("MaskGeo"),Geo);
        if(Mask&&Aux){M->SetTextureParameterValue(TEXT("MaskTex"),Mask);M->SetTextureParameterValue(TEXT("AuxTex"),Aux);}
        auto* D=NewObject<UDecalComponent>(this);D->SetupAttachment(RootComponent);
        // Projection along local X (pitched down). The decal fades over the outer quarter of its depth, so the box is
        // much deeper than any terrain / building range; it is fixed in the world (not camera-following).
        D->DecalSize=FVector(600000,1200000,1200000);D->SetDecalMaterial(M);D->SetSortOrder(L);D->SetFadeScreenSize(0.f);
        D->SetRelativeRotation(FRotator(-90,0,0));D->RegisterComponent();
        Decals.Add(D);DecalMaterials.Add(M);
    }
    FlakeMesh->SetVisibility(false);SprayMesh->SetVisibility(false);
    if(Config.Snowfall>0||Config.Spray>0){
        auto* Base=LoadObject<UMaterialInterface>(nullptr,FlakePath);
        if(!Base){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WEATHER_ASSET_MISSING %s"),FlakePath);return false;}
        FlakeMaterial=UMaterialInstanceDynamic::Create(Base,this);FlakeMaterial->SetScalarParameterValue(TEXT("Albedo"),.85f);FlakeMesh->SetMaterial(0,FlakeMaterial);
        SprayMaterial=UMaterialInstanceDynamic::Create(Base,this);SprayMaterial->SetScalarParameterValue(TEXT("Albedo"),.55f);SprayMesh->SetMaterial(0,SprayMaterial);
    }
    if(Config.SnowDepthM>0){   // v2 snow layer (raised ground / roof / vehicle caps)
        auto* Base=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/WeatherV2/M_WxSnowLayerV2.M_WxSnowLayerV2"));
        if(!Base){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WEATHER_ASSET_MISSING M_WxSnowLayerV2"));return false;}
        SnowLayerMaterial=UMaterialInstanceDynamic::Create(Base,this);SnowLayerMaterial->SetScalarParameterValue(TEXT("Seed"),float(Config.Seed%997));
    }
    bReady=true;return true;
}

void ATruthWeatherEffects::SetSpriteRadiance(double FlakeCdM2,double SprayCdM2){
    if(FlakeMaterial)FlakeMaterial->SetScalarParameterValue(TEXT("Glow"),float(FMath::Clamp(FlakeCdM2,0.,1e6)));
    if(SprayMaterial)SprayMaterial->SetScalarParameterValue(TEXT("Glow"),float(FMath::Clamp(SprayCdM2,0.,1e6)));
    FlakeRadiance=FlakeCdM2;
}

bool ATruthWeatherEffects::Update(double TimeS,double SampleBinS,const FVector& CameraCm,const FVector& CameraRight,const FVector& CameraUp,const TArray<FTruthSprayEmitter>& Spray){
    if(!bReady||!Finite(TimeS,0,1e9)||!Finite(SampleBinS,0,.25)||CameraCm.ContainsNaN())return false;
    LastTimeS=TimeS;LastBinS=SampleBinS;
    const float T=float(FMath::Fmod(TimeS,3600.));   // ripple phase clock (dataset seconds), float-safe range
    for(UMaterialInstanceDynamic* M:DecalMaterials)M->SetScalarParameterValue(TEXT("WeatherTime"),T);
    return UpdateFlakes(TimeS,SampleBinS,CameraCm,CameraRight)&&UpdateSpray(TimeS,CameraCm,CameraRight,CameraUp,Spray);
}

bool ATruthWeatherEffects::UpdateFlakes(double TimeS,double SampleBinS,const FVector& CameraCm,const FVector& CameraRight){
    Flakes=0;
    if(Config.Snowfall<=0){FlakeMesh->SetVisibility(false);return true;}
    const double A=Config.WindFromDeg*UE_DOUBLE_PI/180.,Wind=FMath::Min(Config.WindMps,12.)*.8;
    const FVector VelU(-Wind*FMath::Sin(A),Wind*FMath::Cos(A),-FlakeFallMps);   // Unreal axes (x east, y south), m/s, as the storm rain
    const FVector Cam=CameraCm*.01;FVector Phase;int64 Shift[3],Center[3];
    for(int Axis=0;Axis<3;++Axis){const auto S=truthstorm::axis(Cam[Axis],VelU[Axis],TimeS,FlakeCellM);Shift[Axis]=S.shift;Phase[Axis]=S.phase;Center[Axis]=S.center;}
    const int32 PerCell=FMath::Clamp(int32(FMath::CeilToDouble(Config.Snowfall*4.)),1,4);
    FWxGeometry G;
    for(int Z=-FlakeCellsZ;Z<=FlakeCellsZ&&Flakes<MaxFlakes;++Z)for(int Y=-FlakeCellsXY;Y<=FlakeCellsXY&&Flakes<MaxFlakes;++Y)for(int X=-FlakeCellsXY;X<=FlakeCellsXY&&Flakes<MaxFlakes;++X){
        const int64 IX=Center[0]+X,IY=Center[1]+Y,IZ=Center[2]+Z;
        const uint64 Cell=truthstorm::cell_key(IX-Shift[0],IY-Shift[1],IZ-Shift[2],uint32(Config.Seed)^0x5a17u);
        for(int K=0;K<PerCell;++K){
            const uint64 Key=truthstorm::hash(Cell^uint64(K+1));
            if(truthstorm::unit(Key^1)>Config.Snowfall*4./PerCell*.9)continue;
            FVector Mid((double(IX)+truthstorm::unit(Key^2))*FlakeCellM+Phase.X,(double(IY)+truthstorm::unit(Key^3))*FlakeCellM+Phase.Y,(double(IZ)+truthstorm::unit(Key^4))*FlakeCellM+Phase.Z);
            const double Dist=FVector::Dist(Mid,Cam);if(Dist>FlakeCellM*FlakeCellsXY||Dist<.25)continue;
            // flutter: two seeded horizontal sinusoids (0.4-0.9 Hz, 6-18 cm), smooth in time
            const double F1=.4+.5*truthstorm::unit(Key^5),Ph=2*UE_DOUBLE_PI*truthstorm::unit(Key^6),Amp=.06+.12*truthstorm::unit(Key^7);
            const double W=2*UE_DOUBLE_PI*F1;
            Mid+=FVector(Amp*FMath::Sin(W*TimeS+Ph),Amp*FMath::Cos(W*.83*TimeS+Ph*1.7),0);
            const FVector V=VelU+FVector(Amp*W*FMath::Cos(W*TimeS+Ph),-Amp*W*.83*FMath::Sin(W*.83*TimeS+Ph*1.7),0);
            const double D=.012+.016*truthstorm::unit(Key^8);   // aggregate flakes 1.2-2.8 cm
            FVector P0=Mid-V*SampleBinS*.5,P1=Mid+V*SampleBinS*.5;const double Len=FVector::Dist(P0,P1);
            if(Len<D){const FVector Dir=(Len>1e-6?(P1-P0)/Len:FVector::UpVector);P0=Mid-Dir*D*.5;P1=Mid+Dir*D*.5;}
            const double Alpha=FMath::Clamp(.95*D/FMath::Max(Len,D),0.,1.)*FMath::Clamp(1.4-Dist/(FlakeCellM*FlakeCellsXY),0.,1.);
            const FVector R=FacingRight(P1-P0,CameraRight)*D*50.;   // half width, cm
            const FVector A0=P0*100,A1=P1*100;const FVector Nrm=FVector::CrossProduct(P1-P0,R).GetSafeNormal();
            G.Quad(A0-R,A0+R,A1-R,A1+R,Nrm,R.GetSafeNormal(),FLinearColor(1,1,1,float(Alpha)));
            if(++Flakes>=MaxFlakes)break;
        }
    }
    G.Upload(FlakeMesh);FlakeMesh->SetVisibility(Flakes>0);return true;
}

bool ATruthWeatherEffects::UpdateSpray(double TimeS,const FVector& CameraCm,const FVector& CameraRight,const FVector& CameraUp,const TArray<FTruthSprayEmitter>& Spray){
    SprayPuffs=SprayVehicles=0;
    if(Config.Spray<=0||Spray.IsEmpty()){SprayMesh->SetVisibility(false);if(SprayMesh->GetNumSections())SprayMesh->ClearAllMeshSections();return true;}
    FWxGeometry G;const FVector Normal=FVector::CrossProduct(CameraUp,CameraRight).GetSafeNormal();
    const int64 Now=int64(FMath::FloorToDouble(TimeS/SprayDtS));
    for(const auto& E:Spray){
        if(SprayVehicles>=MaxSprayVehicles)break;
        const double SpeedFactor=FMath::Clamp((E.SpeedMps-6.)/16.,0.,1.);if(SpeedFactor<=0)continue;
        if(FVector::Dist(E.RearCm,CameraCm)>SprayRangeM*100)continue;
        ++SprayVehicles;
        for(int Stream=0;Stream<3;++Stream){
            const double Lateral=(Stream-1)*E.HalfTrackM;
            for(int K=0;K<SprayPuffsPerStream;++K){
                const int64 Emit=Now-K;const double Age=TimeS-double(Emit)*SprayDtS;const double Life=SprayDtS*SprayPuffsPerStream;
                if(Age<0||Age>=Life)continue;
                const uint64 Key=truthstorm::hash(uint64(E.Key)*0x9e3779b97f4a7c15ull^uint64(Emit)*31ull^uint64(Stream));
                const double Tau=.25,Carried=.35*E.SpeedMps*Tau*(1-FMath::Exp(-Age/Tau));
                const double Back=E.SpeedMps*Age-Carried+.3;
                const double Spread=(.15+.9*Age)*(truthstorm::unit(Key^1)-.5)*(Stream==1?1.4:1.);
                const double Up=.22+.75*Age+.15*truthstorm::unit(Key^2);
                const double Size=(.35+1.7*Age)*(.8+.4*truthstorm::unit(Key^3));
                const double Fade=1-Age/Life;
                const double Alpha=Config.Spray*SpeedFactor*.30*Fade*FMath::Sqrt(Fade)*(Stream==1?.6:1.)*(.7+.6*truthstorm::unit(Key^4));
                if(Alpha<.004)continue;
                const FVector C=E.RearCm-E.Forward*Back*100+E.Right*(Lateral+Spread)*100+FVector(0,0,Up*100);
                const FVector R=CameraRight*Size*50,U=CameraUp*Size*50;
                G.Quad(C-R-U,C+R-U,C-R+U,C+R+U,Normal,CameraRight,FLinearColor(1,1,1,float(Alpha)));++SprayPuffs;
            }
        }
    }
    G.Upload(SprayMesh);SprayMesh->SetVisibility(SprayPuffs>0);return true;
}

TSharedPtr<FJsonObject> ATruthWeatherEffects::Manifest() const {
    auto Out=MakeShared<FJsonObject>();Out->SetNumberField(TEXT("version"),1);Out->SetBoolField(TEXT("ready"),bReady);
    Out->SetNumberField(TEXT("wetness"),Config.Wet);Out->SetNumberField(TEXT("puddles"),Config.Puddles);Out->SetNumberField(TEXT("rain_ripples"),Config.Rain);
    Out->SetNumberField(TEXT("snow_cover"),Config.Snow);Out->SetNumberField(TEXT("slush"),Config.Slush);Out->SetNumberField(TEXT("snowfall"),Config.Snowfall);
    Out->SetNumberField(TEXT("vehicle_spray"),Config.Spray);Out->SetNumberField(TEXT("wind_mps"),Config.WindMps);Out->SetNumberField(TEXT("wind_from_deg"),Config.WindFromDeg);Out->SetNumberField(TEXT("seed"),Config.Seed);
    TArray<TSharedPtr<FJsonValue>> LayerList;
    for(int32 I=0;I<DecalMaterials.Num();++I){auto L=MakeShared<FJsonObject>();const auto* Base=DecalMaterials[I]->GetMaterial();
        L->SetStringField(TEXT("material"),Base?Base->GetPathName():FString());L->SetNumberField(TEXT("sort_order"),Decals[I]->SortOrder);LayerList.Add(MakeShared<FJsonValueObject>(L));}
    Out->SetArrayField(TEXT("decal_layers"),LayerList);Out->SetBoolField(TEXT("surface_mask_bound"),MaskTexture!=nullptr);
    Out->SetNumberField(TEXT("last_time_s"),LastTimeS);Out->SetNumberField(TEXT("last_sample_bin_s"),LastBinS);
    Out->SetNumberField(TEXT("snowflake_sprites"),Flakes);Out->SetNumberField(TEXT("sprite_radiance_cd_m2"),FlakeRadiance);Out->SetNumberField(TEXT("spray_puffs"),SprayPuffs);Out->SetNumberField(TEXT("spray_vehicles"),SprayVehicles);
    {   // v2
        auto W=MakeShared<FJsonObject>();W->SetNumberField(TEXT("version"),2);W->SetBoolField(TEXT("conditions_v2"),bV2);
        W->SetNumberField(TEXT("snow_depth_m"),Config.SnowDepthM);W->SetNumberField(TEXT("snow_ground_triangles"),SnowGroundTriangles);W->SetNumberField(TEXT("snow_fine_step_m"),SnowFineStepM);W->SetNumberField(TEXT("snow_coarse_step_m"),SnowCoarseStepM);
        W->SetNumberField(TEXT("snow_roof_buildings"),SnowRoofBuildings);W->SetNumberField(TEXT("snow_roof_triangles"),SnowRoofTriangles);W->SetNumberField(TEXT("vehicle_snow_caps"),VehicleCaps);W->SetNumberField(TEXT("vehicle_models_without_cpu_mesh"),VehicleCapsNoCpuMesh);
        W->SetNumberField(TEXT("lamp_demand"),Config.LampDemand);W->SetNumberField(TEXT("white_balance_k"),WhiteBalanceK);W->SetNumberField(TEXT("white_tint"),WhiteTint);W->SetNumberField(TEXT("sky_glow_mcd_m2"),SkyGlowMcd);
        W->SetNumberField(TEXT("street_lamps_added"),LampsAdded);W->SetNumberField(TEXT("street_lamps_wall_mounted"),LampsWall);W->SetStringField(TEXT("street_lamp_sidecar"),LampSidecar);
        W->SetNumberField(TEXT("rooms"),RoomsTotal);W->SetNumberField(TEXT("rooms_lit"),RoomsLit);W->SetNumberField(TEXT("storefronts_lit"),StorefrontsLit);W->SetNumberField(TEXT("storefront_lights"),StoreLights.Num());
        auto Classes=MakeShared<FJsonObject>();for(const auto& Pair:RoomClassCounts){auto C=MakeShared<FJsonObject>();C->SetNumberField(TEXT("rooms"),Pair.Value);C->SetNumberField(TEXT("lit"),RoomClassLit.FindRef(Pair.Key));Classes->SetObjectField(Pair.Key,C);}
        W->SetObjectField(TEXT("room_classes"),Classes);
        W->SetStringField(TEXT("scope"),TEXT("v2 priors: raised snow layer over open ground from the surface mask (roads cleared, sidewalks partly, drift noise; 0.5 m patch around the camera, coarse elsewhere), heightfield snow caps on core roofs and on vehicles from their own top surfaces (slides off pitches > ~45 deg), low vegetation under the layer hidden; per-room lit flags from class x local-clock shares (core rooms; context facades scaled by the context share), storefront spill rect lights (camera-nearest, unshadowed, 150 cd/m2 window prior), road-class lamp supplement, camera AWB prior, settlement sky glow, dipped headlights by lamp demand. Not a snowpack, occupancy or photometric model."));
        Out->SetObjectField(TEXT("v2"),W);
    }
    Out->SetStringField(TEXT("scope"),TEXT("Appearance scenario: DBuffer decals darken and gloss wet surfaces (single-opacity blends, metallic is blended toward 0 under gloss), puddles on flat ground by depression/gutter potential + noise with seeded ripple rings on the dataset clock, snow cover on up-facing surfaces by the depth-reconstructed normal (patchy when thin), slush with wheel tracks on carriageways. Not a hydrological, infiltration or snowpack model; no snow volume/displacement, no splashes, spray is a seeded sprite prior behind moving vehicles. Falling snow: seeded world-lattice sprites within ~18 m, lit translucency, one shutter-bin streak each."));
    return Out;
}

// ---------------------------------------------------------------------------------------------------------------------
// weather v2 helpers
namespace {
constexpr const TCHAR* RoomV2Path=TEXT("/Game/Materials/WeatherV2/M_WxRoomV2.M_WxRoomV2");
constexpr const TCHAR* SnowLayerPath=TEXT("/Game/Materials/WeatherV2/M_WxSnowLayerV2.M_WxSnowLayerV2");
constexpr int32 StoreLightBudget=40;constexpr double StoreLightRangeCm=9000,StoreLuminanceCdM2=150;
constexpr double LampShadowRangeCm=15000;

uint32 Hash3(int64 X,int64 Y,int64 Z,uint32 Seed){uint64 H=uint64(X)*0x9E3779B97F4A7C15ull^uint64(Y)*0xC2B2AE3D27D4EB4Full^uint64(Z)*0x165667B19E3779F9ull^uint64(Seed)*0x27D4EB2F165667C5ull;
    H^=H>>31;H*=0x7fb5d329728ea185ull;H^=H>>27;H*=0x81dadef4bc2dd44dull;H^=H>>33;return uint32(H);}
double Unit(uint32 H){return double(H&0xffffff)/16777216.;}
double ValueNoise(double X,double Y,uint32 Seed){
    const double FX=FMath::Floor(X),FY=FMath::Floor(Y);double U=X-FX,V=Y-FY;U=U*U*(3-2*U);V=V*V*(3-2*V);const int64 IX=int64(FX),IY=int64(FY);
    const double A=Unit(Hash3(IX,IY,0,Seed)),B=Unit(Hash3(IX+1,IY,0,Seed)),C=Unit(Hash3(IX,IY+1,0,Seed)),D=Unit(Hash3(IX+1,IY+1,0,Seed));
    return FMath::Lerp(FMath::Lerp(A,B,U),FMath::Lerp(C,D,U),V);
}
double Smooth01(double X){X=FMath::Clamp(X,0.,1.);return X*X*(3-2*X);}

// Building class for lit-window shares (from OSM tags / facade use / typology; no location constants).
FString BuildingClass(const TSharedPtr<FJsonObject>& B,bool& bShop){
    bShop=false;FString Kind,Use,Typ,Tourism,Amenity;const TSharedPtr<FJsonObject>* Tags=nullptr;const TSharedPtr<FJsonObject>* F=nullptr;
    if(B->TryGetObjectField(TEXT("tags"),Tags)){(*Tags)->TryGetStringField(TEXT("building"),Kind);(*Tags)->TryGetStringField(TEXT("tourism"),Tourism);(*Tags)->TryGetStringField(TEXT("amenity"),Amenity);
        FString Shop;bShop=(*Tags)->TryGetStringField(TEXT("shop"),Shop)&&!Shop.IsEmpty()&&Shop!=TEXT("no");}
    if(B->TryGetObjectField(TEXT("facade_detail"),F)){(*F)->TryGetStringField(TEXT("use"),Use);const TSharedPtr<FJsonObject>* T=nullptr;
        if((*F)->TryGetObjectField(TEXT("typology_v1"),T)){(*T)->TryGetStringField(TEXT("typology"),Typ);const TSharedPtr<FJsonObject>* E=nullptr;bool S=false;
            if((*T)->TryGetObjectField(TEXT("evidence"),E)&&(*E)->TryGetBoolField(TEXT("shop_tags"),S)&&S)bShop=true;}}
    auto In=[](const FString& V,std::initializer_list<const TCHAR*> L){for(const TCHAR* X:L)if(V==X)return true;return false;};
    if(Tourism==TEXT("hotel")||In(Kind,{TEXT("hotel"),TEXT("motel"),TEXT("hostel")}))return TEXT("hotel");
    if(In(Kind,{TEXT("retail"),TEXT("supermarket"),TEXT("kiosk"),TEXT("mall"),TEXT("shop"),TEXT("store")})||Typ==TEXT("retail"))return TEXT("retail");
    if(In(Kind,{TEXT("industrial"),TEXT("warehouse"),TEXT("factory"),TEXT("garage"),TEXT("garages"),TEXT("shed"),TEXT("parking"),TEXT("hangar"),TEXT("storage_tank"),TEXT("barn"),TEXT("farm_auxiliary")})||In(Use,{TEXT("garage"),TEXT("parking"),TEXT("industrial")}))return TEXT("industrial");
    if(In(Kind,{TEXT("school"),TEXT("university"),TEXT("college"),TEXT("public"),TEXT("civic"),TEXT("church"),TEXT("cathedral"),TEXT("chapel"),TEXT("mosque"),TEXT("temple"),TEXT("government"),TEXT("hospital"),TEXT("kindergarten"),TEXT("fire_station"),TEXT("train_station"),TEXT("transportation"),TEXT("grandstand"),TEXT("stadium")})||In(Typ,{TEXT("civic"),TEXT("landmark")}))return TEXT("civic");
    if(In(Kind,{TEXT("office"),TEXT("commercial")})||Use==TEXT("commercial"))return TEXT("office");
    return TEXT("residential");
}

struct FFootprints {
    struct FB{TArray<FVector2D> P;FString Class;bool bShop=false;};
    TArray<FB> List;TMap<FIntPoint,TArray<int32>> Grid;static constexpr double Cell=2500;
    void Add(const TSharedPtr<FJsonObject>& B){
        const TArray<TSharedPtr<FJsonValue>>* Ring=nullptr;if(!B->TryGetArrayField(TEXT("footprint"),Ring)||Ring->Num()<3)return;
        FB Item;for(const auto& V:*Ring){const TArray<TSharedPtr<FJsonValue>>* P=nullptr;if(V->TryGetArray(P)&&P->Num()>=2)Item.P.Add(FVector2D((*P)[0]->AsNumber()*100,-(*P)[1]->AsNumber()*100));}
        if(Item.P.Num()<3)return;Item.Class=BuildingClass(B,Item.bShop);
        FBox2D Box(Item.P);const int32 I=List.Add(MoveTemp(Item));
        for(int32 X=FMath::FloorToInt(Box.Min.X/Cell);X<=FMath::FloorToInt(Box.Max.X/Cell);++X)for(int32 Y=FMath::FloorToInt(Box.Min.Y/Cell);Y<=FMath::FloorToInt(Box.Max.Y/Cell);++Y)Grid.FindOrAdd(FIntPoint(X,Y)).Add(I);
    }
    int32 Find(const FVector& P) const {
        const auto* Cands=Grid.Find(FIntPoint(FMath::FloorToInt(P.X/Cell),FMath::FloorToInt(P.Y/Cell)));if(!Cands)return INDEX_NONE;
        for(int32 I:*Cands){const auto& R=List[I].P;bool In=false;
            for(int32 A=0,B=R.Num()-1;A<R.Num();B=A++)if(((R[A].Y>P.Y)!=(R[B].Y>P.Y))&&(P.X<(R[B].X-R[A].X)*(P.Y-R[A].Y)/(R[B].Y-R[A].Y)+R[A].X))In=!In;
            if(In)return I;}
        return INDEX_NONE;
    }
};

// Top-surface heightfield cap ("virtual heightfield"): rasterise a triangle soup top-down on a grid (max height per cell,
// with the slope of that top surface), keep cells whose top faces up, raise them by a slope-dependent depth (snow slides
// off steep pitches), thin the rim, and emit a triangulated cap. Positions in cm, any frame with Z up.
struct FCap {TArray<FVector> V,N;TArray<int32> I;};
bool BuildCap(const TArray<FVector>& Tri,double CellCm,double DepthCm,double MinNz,double MaxStepCm,FCap& Out,double MinTopZ=-1e30){
    if(Tri.Num()<3||DepthCm<.3)return false;
    FBox B(ForceInit);for(const FVector& P:Tri)B+=P;
    const int32 NX=FMath::FloorToInt((B.Max.X-B.Min.X)/CellCm)+1,NY=FMath::FloorToInt((B.Max.Y-B.Min.Y)/CellCm)+1;
    if(NX<2||NY<2||int64(NX)*NY>600000)return false;
    TArray<float> Z,Nz;Z.Init(-1e30f,NX*NY);Nz.Init(0.f,NX*NY);
    for(int32 T=0;T+2<Tri.Num();T+=3){
        const FVector& A=Tri[T];const FVector& C1=Tri[T+1];const FVector& C2=Tri[T+2];
        FVector Nrm=FVector::CrossProduct(C1-A,C2-A);if(!Nrm.Normalize())continue;const float AbsNz=float(FMath::Abs(Nrm.Z));
        const double MinX=FMath::Min3(A.X,C1.X,C2.X),MaxX=FMath::Max3(A.X,C1.X,C2.X),MinY=FMath::Min3(A.Y,C1.Y,C2.Y),MaxY=FMath::Max3(A.Y,C1.Y,C2.Y);
        const double Den=(C1.Y-C2.Y)*(A.X-C2.X)+(C2.X-C1.X)*(A.Y-C2.Y);if(FMath::Abs(Den)<1e-6)continue;
        for(int32 X=FMath::Max(0,FMath::CeilToInt((MinX-B.Min.X)/CellCm-.5));X<NX&&B.Min.X+(X+.5)*CellCm<=MaxX;++X)
        for(int32 Y=FMath::Max(0,FMath::CeilToInt((MinY-B.Min.Y)/CellCm-.5));Y<NY&&B.Min.Y+(Y+.5)*CellCm<=MaxY;++Y){
            const double PX=B.Min.X+(X+.5)*CellCm,PY=B.Min.Y+(Y+.5)*CellCm;
            const double L1=((C1.Y-C2.Y)*(PX-C2.X)+(C2.X-C1.X)*(PY-C2.Y))/Den,L2=((C2.Y-A.Y)*(PX-C2.X)+(A.X-C2.X)*(PY-C2.Y))/Den,L3=1-L1-L2;
            if(L1<-1e-4||L2<-1e-4||L3<-1e-4)continue;
            const float PZ=float(L1*A.Z+L2*C1.Z+L3*C2.Z);const int32 K=Y*NX+X;
            if(PZ>Z[K]){Z[K]=PZ;Nz[K]=AbsNz;}
        }
    }
    auto Valid=[&](int32 X,int32 Y){if(X<0||Y<0||X>=NX||Y>=NY)return false;const int32 K=Y*NX+X;return Z[K]>-1e29f&&Z[K]>=MinTopZ&&Nz[K]>=MinNz;};
    TArray<int32> Index;Index.Init(-1,NX*NY);TArray<float> H;H.Init(0,NX*NY);
    for(int32 Y=0;Y<NY;++Y)for(int32 X=0;X<NX;++X){
        if(!Valid(X,Y))continue;const int32 K=Y*NX+X;
        const double Slope=Smooth01((Nz[K]-MinNz)/FMath::Max(.94-MinNz,.01));   // flat -> full depth, at MinNz -> none
        bool Rim=false;for(const FIntPoint D:{FIntPoint(1,0),FIntPoint(-1,0),FIntPoint(0,1),FIntPoint(0,-1)})if(!Valid(X+D.X,Y+D.Y)||FMath::Abs(Z[(Y+D.Y)*NX+X+D.X]-Z[K])>MaxStepCm)Rim=true;
        const double Depth=DepthCm*(.35+.65*Slope)*(Rim?.45:1.);if(Depth<.3)continue;
        H[K]=float(Z[K]+Depth);Index[K]=Out.V.Add(FVector(B.Min.X+(X+.5)*CellCm,B.Min.Y+(Y+.5)*CellCm,H[K]));
    }
    for(int32 Y=0;Y+1<NY;++Y)for(int32 X=0;X+1<NX;++X){
        const int32 K00=Y*NX+X,K10=K00+1,K01=K00+NX,K11=K01+1;
        if(Index[K00]<0||Index[K10]<0||Index[K01]<0||Index[K11]<0)continue;
        const float Lo=FMath::Min(FMath::Min(H[K00],H[K10]),FMath::Min(H[K01],H[K11])),Hi=FMath::Max(FMath::Max(H[K00],H[K10]),FMath::Max(H[K01],H[K11]));
        if(Hi-Lo>MaxStepCm)continue;
        Out.I.Append({Index[K00],Index[K01],Index[K10],Index[K10],Index[K01],Index[K11]});
    }
    Out.N.Init(FVector::UpVector,Out.V.Num());
    for(int32 Y=0;Y<NY;++Y)for(int32 X=0;X<NX;++X){const int32 K=Y*NX+X;if(Index[K]<0)continue;
        auto At=[&](int32 XX,int32 YY){XX=FMath::Clamp(XX,0,NX-1);YY=FMath::Clamp(YY,0,NY-1);const int32 J=YY*NX+XX;return Index[J]>=0?double(H[J]):double(H[K]);};
        Out.N[Index[K]]=FVector(-(At(X+1,Y)-At(X-1,Y))/(2*CellCm),-(At(X,Y+1)-At(X,Y-1))/(2*CellCm),1).GetSafeNormal();}
    return Out.I.Num()>0;
}

TArray<UProceduralMeshComponent*> UploadPartitioned(AActor* Owner,const TArray<FVector>& V,const TArray<int32>& I,const TArray<FVector>& N,UMaterialInterface* Material,double CellCm){
    if(I.IsEmpty())return {};
    TArray<FVector2D> UV;UV.Reserve(V.Num());for(const FVector& P:V)UV.Add(FVector2D(P.X/100,P.Y/100));
    TArray<FProcMeshTangent> T;T.Init(FProcMeshTangent(FVector::ForwardVector,false),V.Num());
    auto Parts=TruthPartitionMesh(Owner,Owner->GetRootComponent(),V,I,N,UV,T,false,CellCm);
    for(auto* P:Parts){P->SetMaterial(0,Material);P->SetCollisionEnabled(ECollisionEnabled::NoCollision);P->SetCastShadow(false);TruthRegisterGroundLayer(P);}   // VSM budget: near-camera shadows via TruthGroundShadows
    return Parts;
}

// Static-mesh triangles (LOD 0, CPU copy; Nanite meshes: the fallback LOD). Empty when the render data has no CPU copy.
bool MeshTriangles(const UStaticMesh* Mesh,TArray<FVector>& Out){
    const FStaticMeshRenderData* RD=Mesh?Mesh->GetRenderData():nullptr;if(!RD||RD->LODResources.IsEmpty())return false;
    const FStaticMeshLODResources& LOD=RD->LODResources[0];const FPositionVertexBuffer& PB=LOD.VertexBuffers.PositionVertexBuffer;
    if(!PB.GetAllowCPUAccess()&&PB.GetVertexData()==nullptr)return false;
    if(PB.GetVertexData()==nullptr||PB.GetNumVertices()==0||LOD.IndexBuffer.GetIndexDataSize()==0)return false;
    const FIndexArrayView Ix=LOD.IndexBuffer.GetArrayView();if(Ix.Num()<3)return false;
    Out.Reserve(Ix.Num());for(int32 K=0;K<Ix.Num();++K){const uint32 J=Ix[K];if(J>=PB.GetNumVertices())return false;Out.Add(FVector(PB.VertexPosition(J)));}
    return true;
}
}

// ---------------------------------------------------------------------------------------------------------------------
double ATruthWeatherEffects::MaskSample(int32 Plane,int32 Channel,double EastM,double NorthM) const {
    if(MaskRaw.IsEmpty()||MaskW<2||MaskH<2)return 0;
    const double U=FMath::Clamp((EastM-MaskExtent[0])/(MaskExtent[1]-MaskExtent[0])*MaskW-.5,0.,MaskW-1.001),V=FMath::Clamp((MaskExtent[3]-NorthM)/(MaskExtent[3]-MaskExtent[2])*MaskH-.5,0.,MaskH-1.001);
    const int32 X=int32(U),Y=int32(V);const double FX=U-X,FY=V-Y;const int64 Base=int64(Plane)*MaskW*MaskH*4;
    auto At=[&](int32 XX,int32 YY){return double(MaskRaw[Base+(int64(YY)*MaskW+XX)*4+Channel])/255.;};
    return FMath::Lerp(FMath::Lerp(At(X,Y),At(X+1,Y),FX),FMath::Lerp(At(X,Y+1),At(X+1,Y+1),FX),FY);
}

void ATruthWeatherEffects::BindSurfaceLabel(UMaterialInstanceDynamic* M) const {
    if(!M)return;
    M->SetScalarParameterValue(TEXT("Wet"),float(Config.Wet));M->SetScalarParameterValue(TEXT("Puddle"),float(Config.Puddles));M->SetScalarParameterValue(TEXT("Rain"),float(Config.Rain));
    M->SetScalarParameterValue(TEXT("Snow"),float(Config.Snow));M->SetScalarParameterValue(TEXT("Slush"),float(Config.Slush));M->SetScalarParameterValue(TEXT("Seed"),float(Config.Seed%997));
    M->SetScalarParameterValue(TEXT("WeatherTime"),float(FMath::Fmod(LastTimeS,3600.)));
    M->SetScalarParameterValue(TEXT("MaskOn"),MaskTexture&&AuxTexture?1.f:0.f);M->SetVectorParameterValue(TEXT("MaskGeo"),Geo);
    if(MaskTexture&&AuxTexture){M->SetTextureParameterValue(TEXT("MaskTex"),MaskTexture);M->SetTextureParameterValue(TEXT("AuxTex"),AuxTexture);}
}

namespace {   // night v1: supplement / site lamp lenses grouped by lamp colour (CCT bucket), one set per weather actor
struct FWxLensBucket {double Kelvin=3000;TWeakObjectPtr<UMaterialInstanceDynamic> Material;};
TMap<const ATruthWeatherEffects*,TArray<FWxLensBucket>>& WxLensBuckets(){static TMap<const ATruthWeatherEffects*,TArray<FWxLensBucket>> M;return M;}
int32 WxKelvinBucket(double K){return K<2300?0:K<3400?1:K<4500?2:3;}
}

namespace {   // dataset sessions: a rebuilt weather first un-buries what the previous weather hid (TruthDatasetSession.cpp)
TMap<const ATruthSimulation*,TArray<TWeakObjectPtr<UInstancedStaticMeshComponent>>>& WeatherBuried(){static TMap<const ATruthSimulation*,TArray<TWeakObjectPtr<UInstancedStaticMeshComponent>>> M;return M;}
}
bool ATruthSimulation::BuildWeather(){
    if(WeatherEffects){WeatherEffects->Destroy();WeatherEffects=nullptr;}
    if(auto* Hidden=WeatherBuried().Find(this)){for(const auto& C:*Hidden)if(C.IsValid())C->SetVisibility(true);WeatherBuried().Remove(this);}
    bWeatherInvalid=false;WeatherConditions.Reset();WeatherMaskInfo.Reset();WeatherInteriorLit=-1;WeatherDust=0;
    const TCHAR* Cmd=FCommandLine::Get();
    FTruthWeatherSettings S;
    FParse::Value(Cmd,TEXT("TTWxWet="),S.Wet);FParse::Value(Cmd,TEXT("TTWxPuddles="),S.Puddles);FParse::Value(Cmd,TEXT("TTWxRain="),S.Rain);
    FParse::Value(Cmd,TEXT("TTWxSnow="),S.Snow);FParse::Value(Cmd,TEXT("TTWxSlush="),S.Slush);FParse::Value(Cmd,TEXT("TTWxSnowfall="),S.Snowfall);
    FParse::Value(Cmd,TEXT("TTWxSpray="),S.Spray);FParse::Value(Cmd,TEXT("TTWxWind="),S.WindMps);FParse::Value(Cmd,TEXT("TTWxWindFrom="),S.WindFromDeg);FParse::Value(Cmd,TEXT("TTWxSeed="),S.Seed);
    FParse::Value(Cmd,TEXT("TTWxInteriorLit="),WeatherInteriorLit);FParse::Value(Cmd,TEXT("TTWxDust="),WeatherDust);
    auto Fail=[this](const TCHAR* Why){bWeatherInvalid=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WEATHER_INVALID %s"),Why);return false;};
    for(double V:{S.Wet,S.Puddles,S.Rain,S.Snow,S.Slush,S.Snowfall,S.Spray,WeatherDust})if(!Finite(V,0,1))return Fail(TEXT("amounts must be 0..1"));
    if(!Finite(S.WindMps,0,60)||!Finite(S.WindFromDeg,0,360)||!(WeatherInteriorLit==-1||Finite(WeatherInteriorLit,0,2)))return Fail(TEXT("wind/interior range"));
    FString CondPath;TSharedPtr<FJsonObject> V2;
    if(FParse::Value(Cmd,TEXT("TTWxConditions="),CondPath)){
        FString Text;TSharedPtr<FJsonObject> Obj;
        if(IFileManager::Get().FileSize(*CondPath)>1024*1024||!FFileHelper::LoadFileToString(Text,*CondPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Obj)||!Obj)return Fail(TEXT("conditions json"));
        WeatherConditions=Obj;const TSharedPtr<FJsonObject>* Block=nullptr;
        if(Obj->TryGetObjectField(TEXT("v2"),Block)){V2=*Block;
            V2->TryGetNumberField(TEXT("snow_depth_m"),S.SnowDepthM);V2->TryGetNumberField(TEXT("lamp_demand"),S.LampDemand);
            if(!Finite(S.SnowDepthM,0,2)||!Finite(S.LampDemand,0,1))return Fail(TEXT("v2 snow depth / lamp demand range"));
            if(S.Snow<=0)S.SnowDepthM=0;}
    }
    FParse::Value(Cmd,TEXT("TTWxSnowDepth="),S.SnowDepthM);
    if(!S.Any()&&!V2)return true;
    UTexture2D *Mask=nullptr,*Aux=nullptr;FLinearColor Geo=FLinearColor::Transparent;FString MaskPath;TArray<uint8> Raw;uint32 MW=0,MH=0;double ME[4]={0,0,0,0};
    if(FParse::Value(Cmd,TEXT("TTWxMask="),MaskPath)){
        TArray<uint8> Bytes;
        if(IFileManager::Get().FileSize(*MaskPath)>96ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*MaskPath)||Bytes.Num()<48||FMemory::Memcmp(Bytes.GetData(),"TTWX0001",8))return Fail(TEXT("mask file"));
        const FString Digest=Sha(Bytes);FString Expected;
        if(FParse::Value(Cmd,TEXT("TTWxMaskSha="),Expected)&&Expected!=Digest)return Fail(TEXT("mask sha256 mismatch"));
        FMemory::Memcpy(&MW,Bytes.GetData()+8,4);FMemory::Memcpy(&MH,Bytes.GetData()+12,4);FMemory::Memcpy(ME,Bytes.GetData()+16,32);
        if(MW<2||MH<2||MW>4096||MH>4096||!FMath::IsFinite(ME[0]+ME[1]+ME[2]+ME[3])||ME[1]<=ME[0]||ME[3]<=ME[2])return Fail(TEXT("mask header"));
        Raw.SetNumUninitialized(int64(MW)*MH*8);
        if(!FCompression::UncompressMemory(NAME_Zlib,Raw.GetData(),Raw.Num(),Bytes.GetData()+48,Bytes.Num()-48))return Fail(TEXT("mask payload"));
        const int64 Plane=int64(MW)*MH*4;
        Mask=UTexture2D::CreateTransient(MW,MH,PF_B8G8R8A8,NAME_None,TConstArrayView64<uint8>(Raw.GetData(),Plane));
        Aux=UTexture2D::CreateTransient(MW,MH,PF_B8G8R8A8,NAME_None,TConstArrayView64<uint8>(Raw.GetData()+Plane,Plane));
        if(!Mask||!Aux)return Fail(TEXT("mask texture"));
        for(auto* Tex:{Mask,Aux}){Tex->SRGB=false;Tex->Filter=TF_Bilinear;Tex->AddressX=TA_Clamp;Tex->AddressY=TA_Clamp;Tex->UpdateResource();}
        Geo=FLinearColor(float(ME[0]),float(ME[3]),float(1./(ME[1]-ME[0])),float(1./(ME[3]-ME[2])));
        WeatherMaskInfo=MakeShared<FJsonObject>();WeatherMaskInfo->SetStringField(TEXT("file"),FPaths::GetCleanFilename(MaskPath));WeatherMaskInfo->SetStringField(TEXT("sha256"),Digest);
        WeatherMaskInfo->SetNumberField(TEXT("width"),MW);WeatherMaskInfo->SetNumberField(TEXT("height"),MH);
        WeatherMaskInfo->SetArrayField(TEXT("extent_west_east_south_north_m"),{MakeShared<FJsonValueNumber>(ME[0]),MakeShared<FJsonValueNumber>(ME[1]),MakeShared<FJsonValueNumber>(ME[2]),MakeShared<FJsonValueNumber>(ME[3])});
    }
    WeatherEffects=GetWorld()->SpawnActor<ATruthWeatherEffects>();
    if(!WeatherEffects||!WeatherEffects->Configure(S,Mask,Aux,Geo))return Fail(TEXT("configure"));
    auto* Wx=WeatherEffects.Get();
    if(!Raw.IsEmpty()){Wx->MaskRaw=MoveTemp(Raw);Wx->MaskW=int32(MW);Wx->MaskH=int32(MH);for(int K=0;K<4;++K)Wx->MaskExtent[K]=ME[K];}
    Wx->V2=V2;Wx->bV2=V2.IsValid();
    // A snowpack buries low vegetation. v2: instanced vegetation lower than the snow layer (+15 %) is hidden, taller plants
    // stand in the raised layer (partly buried by its geometry). v1 (no depth given): hidden under a deep cover (>= 0.75).
    WeatherBuriedComponents=0;
    const double BuryCm=S.SnowDepthM>0?S.SnowDepthM*115.:(S.Snow>=.75?90.:0.);
    if(BuryCm>0)for(UActorComponent* C:SceneComponents)if(auto* Ism=Cast<UInstancedStaticMeshComponent>(C))if(const UStaticMesh* Mesh=Ism->GetStaticMesh()){
        if(!Mesh->GetPathName().Contains(TEXT("/Vegetation/"))||Mesh->GetBounds().BoxExtent.Z*2*Ism->GetComponentScale().Z>BuryCm)continue;
        Ism->SetVisibility(false);++WeatherBuriedComponents;WeatherBuried().FindOrAdd(this).Add(Ism);
    }
    if(V2) {
        // camera white balance (AWB prior) and settlement sky glow (explicit -TTSkyGlowMcd wins)
        double Wb=0,Tint=0;V2->TryGetNumberField(TEXT("white_balance_k"),Wb);FParse::Value(Cmd,TEXT("TTWxWhiteBalance="),Wb);FParse::Value(Cmd,TEXT("TTWxWhiteTint="),Tint);
        if(Finite(Wb,1500,15000)&&Finite(Tint,-1,1)&&OverviewCamera){   // conditions AWB prior, or a metered camera AWB (explicit flags)
            auto& PP=OverviewCamera->GetCameraComponent()->PostProcessSettings;PP.bOverride_WhiteTemp=true;PP.WhiteTemp=float(Wb);Wx->WhiteBalanceK=Wb;
            if(Tint!=0){PP.bOverride_WhiteTint=true;PP.WhiteTint=float(Tint);}Wx->WhiteTint=Tint;}
        double Glow=-1;if(V2->TryGetNumberField(TEXT("sky_glow_mcd_m2"),Glow)&&Finite(Glow,0,100)&&!FParse::Param(Cmd,TEXT("TTWxKeepSkyGlow"))){
            double Explicit=0;if(!FParse::Value(Cmd,TEXT("TTSkyGlowMcd="),Explicit)){SkyGlowMcd=Glow;bManualSkyGlow=true;Wx->SkyGlowMcd=Glow;}}
        // road-class street-lamp supplement (sidecar, sha256 checked)
        FString LampPath;
        if(FParse::Value(Cmd,TEXT("TTWxStreetLightsV2="),LampPath)){
            TArray<uint8> Bytes;FString Text,Expected;TSharedPtr<FJsonObject> Obj;
            if(IFileManager::Get().FileSize(*LampPath)>64ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*LampPath))return Fail(TEXT("street lighting v2 file"));
            if(!FParse::Value(Cmd,TEXT("TTWxStreetLightsV2Sha="),Expected)||Expected!=Sha(Bytes))return Fail(TEXT("street lighting v2 sha256 mismatch"));
            FFileHelper::BufferToString(Text,Bytes.GetData(),Bytes.Num());
            if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Obj)||!Obj)return Fail(TEXT("street lighting v2 json"));
            auto* Cylinder=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
            auto* LensBase=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_StreetLampLens.M_StreetLampLens"));
            if(!Cylinder||!Cube||!LensBase||!BaseMaterial)return Fail(TEXT("street lighting v2 assets"));
            auto* Metal=UMaterialInstanceDynamic::Create(BaseMaterial,Wx);Metal->SetVectorParameterValue(TEXT("BaseColor"),FLinearColor(.12f,.13f,.14f));
            Wx->LampLens=UMaterialInstanceDynamic::Create(LensBase,Wx);
            auto Group=[Wx](UStaticMesh* Mesh,UMaterialInterface* Material,bool Shadows){
                auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Wx);C->SetupAttachment(Wx->GetRootComponent());C->SetMobility(EComponentMobility::Movable);C->SetStaticMesh(Mesh);C->SetMaterial(0,Material);
                C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCastShadow(Shadows);C->bAutoRebuildTreeOnInstanceChanges=false;C->RegisterComponent();Wx->LampMeshes.Add(C);return C;};
            auto* Poles=Group(Cylinder,Metal,true);auto* Arms=Group(Cylinder,Metal,true);auto* Housings=Group(Cube,Metal,true);
            auto& LensSet=WxLensBuckets().FindOrAdd(Wx);LensSet.Reset();UHierarchicalInstancedStaticMeshComponent* LensGroups[4];
            for(int32 B=0;B<4;++B){FWxLensBucket LB;LB.Kelvin=B==0?2050.:B==1?3000.:B==2?4000.:5000.;
                UMaterialInstanceDynamic* M=B==1?Wx->LampLens.Get():UMaterialInstanceDynamic::Create(LensBase,Wx);LB.Material=M;LensSet.Add(LB);LensGroups[B]=Group(Cube,M,false);}
            const FVector CylinderSize=Cylinder->GetBounds().BoxExtent*2;
            const TArray<TSharedPtr<FJsonValue>>* Fixtures=nullptr;
            if(Obj->TryGetArrayField(TEXT("fixtures"),Fixtures))for(const auto& Value:*Fixtures){
                const TSharedPtr<FJsonObject>* O=nullptr;if(!Value->TryGetObject(O))continue;const TArray<TSharedPtr<FJsonValue>>* P=nullptr;const TArray<TSharedPtr<FJsonValue>>* D=nullptr;
                double HeightM=6,Lumens=4000,Kelvin=3000;FString Mount;
                if(!(*O)->TryGetArrayField(TEXT("position"),P)||P->Num()<2||!(*O)->TryGetArrayField(TEXT("arm_direction_enu"),D)||D->Num()<2)continue;
                (*O)->TryGetNumberField(TEXT("height_m"),HeightM);(*O)->TryGetNumberField(TEXT("lumens"),Lumens);(*O)->TryGetNumberField(TEXT("temperature_k"),Kelvin);(*O)->TryGetStringField(TEXT("mount"),Mount);
                if(!Finite(HeightM,2,25)||!Finite(Lumens,100,60000)||!Finite(Kelvin,1800,7000))continue;
                FVector Base((*P)[0]->AsNumber()*100,-(*P)[1]->AsNumber()*100,0);Base.Z=RenderedTerrainHeight(Base.X,Base.Y);
                FVector Dir((*D)[0]->AsNumber(),-(*D)[1]->AsNumber(),0);Dir=Dir.GetSafeNormal();
                const bool Wall=Mount==TEXT("wall");const double Height=HeightM*100,Arm=Dir.IsNearlyZero()?0:(Wall?60:130);
                const FVector Top=Base+FVector(0,0,Height),Head=Top+Dir*Arm;
                if(!Wall)Poles->AddInstance(FTransform(FQuat::Identity,Base+FVector(0,0,Height*.5),FVector(12/CylinderSize.X,12/CylinderSize.Y,Height/CylinderSize.Z)),true);
                if(Arm>0)Arms->AddInstance(FTransform(FQuat::FindBetweenNormals(FVector::UpVector,Dir),Top+Dir*Arm*.5,FVector(6/CylinderSize.X,6/CylinderSize.Y,Arm/CylinderSize.Z)),true);
                const FQuat Rot=Dir.IsNearlyZero()?FQuat::Identity:Dir.Rotation().Quaternion();
                Housings->AddInstance(FTransform(Rot,Head,Wall?FVector(.35,.3,.4):FVector(.55,.25,.14)),true);
                LensGroups[WxKelvinBucket(Kelvin)]->AddInstance(FTransform(Rot,Head-FVector(0,0,Wall?21:8),FVector(Wall?.3:.42,Wall?.26:.18,.008)),true);
                auto* Light=NewObject<USpotLightComponent>(Wx);Light->SetupAttachment(Wx->GetRootComponent());Light->SetMobility(EComponentMobility::Movable);
                Light->SetIntensityUnits(ELightUnits::Lumens);Light->SetUseInverseSquaredFalloff(true);Light->SetIntensity(0);Light->SetAttenuationRadius(FMath::Clamp(Height*5.,1500.,4000.));
                Light->SetInnerConeAngle(45);Light->SetOuterConeAngle(Wall?75:70);Light->SetSourceRadius(Wall?6:8);Light->SetUseTemperature(true);Light->SetTemperature(float(Kelvin));Light->SetCastShadows(false);
                Light->SetRelativeLocation(Head-FVector(0,0,Wall?24:12));Light->SetRelativeRotation(FRotator(-90,0,0));Light->RegisterComponent();
                Wx->LampLights.Add(Light);Wx->LampLumens.Add(Lumens);Wx->LampPositions.Add(Head);++Wx->LampsAdded;Wx->LampsWall+=Wall?1:0;
            }
            for(auto* C:{Poles,Arms,Housings,LensGroups[0],LensGroups[1],LensGroups[2],LensGroups[3]}){C->bAutoRebuildTreeOnInstanceChanges=true;C->BuildTreeIfOutdated(false,true);}
            Wx->LampSidecar=FPaths::GetCleanFilename(LampPath);
        }
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WEATHER_READY wet=%.3f puddles=%.3f rain=%.3f snow=%.3f slush=%.3f snowfall=%.3f spray=%.3f mask=%d v2=%d snow_depth_m=%.3f lamps_v2=%d"),
        S.Wet,S.Puddles,S.Rain,S.Snow,S.Slush,S.Snowfall,S.Spray,Mask!=nullptr,V2.IsValid(),S.SnowDepthM,Wx->LampsAdded);
    return true;
}

void ATruthSimulation::UpdateWeather(double TimeS){
    auto* Wx=WeatherEffects.Get();
    const TSharedPtr<FJsonObject>* Interior=nullptr;
    const bool bInteriorV2=Wx&&Wx->V2&&Wx->V2->TryGetObjectField(TEXT("interior"),Interior);
    // Interior lights: scale the existing twilight room/window emission by the scenario's occupancy-activity factor,
    // and drive the glazing night term through MPC_WeatherV1 (both untouched when no weather/time scenario is given).
    // v2: rooms of the core buildings carry per-instance lit flags (class x local clock shares), context facades and glazing
    // follow the context share.
    double RoomNight=FMath::Clamp(-LastSunAltitudeDeg/6.,0.,1.);RoomNight=RoomNight*RoomNight*(3-2*RoomNight);
    if(WeatherInteriorLit>=0||bInteriorV2){
        double Context=-1;if(bInteriorV2)(*Interior)->TryGetNumberField(TEXT("context"),Context);
        const double Scale=Context>=0?FMath::Clamp(Context/.22,0.,2.5):WeatherInteriorLit;
        const double Fraction=Context>=0?FMath::Clamp(Context,0.,1.):FMath::Clamp(WeatherInteriorLit*.5,0.,1.);
        for(const auto& Material:NightRoomMaterials)if(Material)Material->SetScalarParameterValue(TEXT("NightFactor"),float(RoomNight*Scale));
        static TWeakObjectPtr<UMaterialParameterCollection> Cached;static bool bTried=false;
        if(!bTried){bTried=true;Cached=LoadObject<UMaterialParameterCollection>(nullptr,WeatherMpcPath);}
        if(auto* Collection=Cached.Get())if(auto* Instance=GetWorld()->GetParameterCollectionInstance(Collection)){
            Instance->SetScalarParameterValue(TEXT("InteriorNight"),float(RoomNight));Instance->SetScalarParameterValue(TEXT("InteriorLitFraction"),float(Fraction));
            // night v1: curtain-wall towers (M_GlazingV1) follow the office share of the local clock, not the residential mix
            double Office=-1;const TSharedPtr<FJsonObject>* Upper=nullptr;
            if(bInteriorV2&&(*Interior)->TryGetObjectField(TEXT("upper"),Upper))(*Upper)->TryGetNumberField(TEXT("office"),Office);
            Instance->SetScalarParameterValue(TEXT("InteriorOfficeFraction"),float(Office>=0?FMath::Clamp(Office,0.01,1.):0.));}
    }
    // Dust haze: the fog layer is driven through the validated fog flags (lower albedo, forward phase). Its colour is not
    // tinted here: the fog provenance check reads the component state back and a tinted albedo would invalidate it.
    // VSM budget of ground overlay layers (roads, street ground, footways, snow layer / roof caps): near-camera proxies only
    if(OverviewCamera)TruthUpdateGroundShadows(this,OverviewCamera->GetActorLocation());
    if(!Wx||bWeatherInvalid)return;
    const FTruthWeatherSettings& Cfg=Wx->Settings();
    if(Cfg.Snow>0||Cfg.Snowfall>0)
        for(TObjectIterator<USkinnedMeshComponent> It;It;++It)if(It->GetWorld()==GetWorld()&&It->bReceivesDecals)It->SetReceivesDecals(false);   // no snow caps on people
    FVector Camera=FVector::ZeroVector,Right=FVector::RightVector,Up=FVector::UpVector;
    if(OverviewCamera){Camera=OverviewCamera->GetActorLocation();Right=OverviewCamera->GetActorRightVector();Up=OverviewCamera->GetActorUpVector();}

    // ---- v2 night: lit rooms by building class and local clock (once), storefront spill lights near the camera, lamps
    if(bInteriorV2&&!Wx->bNightRooms&&LastSunAltitudeDeg<10){
        Wx->bNightRooms=true;
        auto* Rooms=FacadeInstances.FindRef(TEXT("RoomShell")).Get();auto* Base=LoadObject<UMaterialInterface>(nullptr,RoomV2Path);
        if(!Base)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WEATHER_ASSET_MISSING %s"),RoomV2Path);
        if(Rooms&&Base&&Rooms->GetNumMaterials()==3){
            auto Read=[&](const TCHAR* Key,TMap<FString,double>& Out){const TSharedPtr<FJsonObject>* O=nullptr;if((*Interior)->TryGetObjectField(Key,O))for(const auto& Pair:(*O)->Values)Out.Add(FString(Pair.Key),Pair.Value->AsNumber());};
            TMap<FString,double> Upper,Ground,Cool;Read(TEXT("upper"),Upper);Read(TEXT("ground"),Ground);Read(TEXT("cool"),Cool);
            FFootprints Fp;for(const auto& V:Buildings)if(V->Type==EJson::Object)Fp.Add(V->AsObject());
            Rooms->SetNumCustomDataFloats(2);const uint32 RoomSeed=uint32(Cfg.Seed)*2654435761u;
            for(int32 I=0;I<Rooms->GetInstanceCount();++I){
                FTransform T;if(!Rooms->GetInstanceTransform(I,T,true))continue;
                const FVector Loc=T.GetLocation(),Along=T.GetUnitAxis(EAxis::X),Out=T.GetUnitAxis(EAxis::Y),Sc=T.GetScale3D();
                const FVector C=Loc+Along*(Sc.X*50);int32 B=Fp.Find(C-Out*80);FVector Outward=Out;
                if(B==INDEX_NONE){B=Fp.Find(C+Out*80);Outward=-Out;}
                const FString Cls=B==INDEX_NONE?FString(TEXT("residential")):Fp.List[B].Class;const bool Shop=B!=INDEX_NONE&&Fp.List[B].bShop;
                const bool GroundFloor=Loc.Z-RenderedTerrainHeight(C.X,C.Y)<250;
                const FString Key=(GroundFloor&&Shop&&Cls!=TEXT("industrial"))?FString(TEXT("retail")):Cls;
                const double Share=FMath::Clamp((GroundFloor?Ground:Upper).FindRef(Key),0.,1.);
                const uint32 H=Hash3(FMath::RoundToInt64(Loc.X/10),FMath::RoundToInt64(Loc.Y/10),FMath::RoundToInt64(Loc.Z/10),RoomSeed);
                const bool Lit=Unit(H)<Share;const bool Store=GroundFloor&&Lit&&(Key==TEXT("retail")||Key==TEXT("office")||Key==TEXT("hotel"));
                const float Data[2]={Lit?(Store?2.5f:1.f):0.f,float(FMath::Clamp(Cool.FindRef(Key)+.3*(Unit(H>>8)-.5),0.,1.))};
                Rooms->SetCustomData(I,MakeArrayView(Data,2),false);
                ++Wx->RoomsTotal;Wx->RoomsLit+=Lit?1:0;Wx->RoomClassCounts.FindOrAdd(Key)++;if(Lit)Wx->RoomClassLit.FindOrAdd(Key)++;
                if(Store){FTruthStorefront F;const double HZ=FMath::Min(Sc.Z,3.)*100;F.CentreCm=C+Out*18+Outward*10+FVector(0,0,HZ*.5);   // just outside the glass
                    F.Outward=Outward;F.WidthCm=FMath::Max(80.,Sc.X*100*.85);F.HeightCm=FMath::Max(80.,HZ*.75);F.Cool=Data[1];Wx->Storefronts.Add(F);++Wx->StorefrontsLit;}
            }
            Rooms->MarkRenderStateDirty();
            const FLinearColor Colors[3]={FLinearColor(.62f,.59f,.52f),FLinearColor(.18f,.13f,.09f),FLinearColor(.75f,.74f,.7f)};const float Rough[3]={.83f,.6f,.9f},Glow[3]={1.5f,.6f,4.f};
            for(int32 Slot=0;Slot<3;++Slot){auto* M=UMaterialInstanceDynamic::Create(Base,Wx);M->SetVectorParameterValue(TEXT("RoleColor"),Colors[Slot]);
                M->SetScalarParameterValue(TEXT("Rough"),Rough[Slot]);M->SetScalarParameterValue(TEXT("Glow"),Glow[Slot]);Rooms->SetMaterial(Slot,M);Wx->RoomMaterials.Add(M);}
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WEATHER_ROOMS rooms=%d lit=%d storefronts=%d"),Wx->RoomsTotal,Wx->RoomsLit,Wx->StorefrontsLit);
        }
    }
    if(!Wx->RoomMaterials.IsEmpty()){const double On=Smooth01((10.-LastSunAltitudeDeg)/12.);for(const auto& M:Wx->RoomMaterials)if(M)M->SetScalarParameterValue(TEXT("NightFactor"),float(On));}
    if(!Wx->Storefronts.IsEmpty()&&FVector::Dist(Camera,Wx->StoreCentreCm)>2500){
        Wx->StoreCentreCm=Camera;for(const auto& L:Wx->StoreLights)if(L)L->DestroyComponent();Wx->StoreLights.Reset();
        TArray<TPair<double,int32>> Order;for(int32 I=0;I<Wx->Storefronts.Num();++I){const double D=FVector::Dist(Wx->Storefronts[I].CentreCm,Camera);if(D<StoreLightRangeCm)Order.Add({D,I});}
        Order.Sort([](const TPair<double,int32>& A,const TPair<double,int32>& B){return A.Key<B.Key||(A.Key==B.Key&&A.Value<B.Value);});
        for(int32 R=0;R<Order.Num()&&R<StoreLightBudget;++R){const auto& F=Wx->Storefronts[Order[R].Value];
            auto* L=NewObject<URectLightComponent>(Wx);L->SetupAttachment(Wx->GetRootComponent());L->SetMobility(EComponentMobility::Movable);
            L->SetWorldLocationAndRotation(F.CentreCm,F.Outward.Rotation());L->SetSourceWidth(float(F.WidthCm));L->SetSourceHeight(float(F.HeightCm));
            L->SetBarnDoorAngle(70.f);L->SetBarnDoorLength(25.f);L->SetIntensityUnits(ELightUnits::Candelas);L->SetAttenuationRadius(1500.f);L->SetCastShadows(false);
            L->SetUseTemperature(true);L->SetTemperature(float(FMath::Lerp(2900.,4300.,F.Cool)));L->SetIntensity(0);L->RegisterComponent();Wx->StoreLights.Add(L);}
    }
    if(!Wx->StoreLights.IsEmpty()){const double On=Smooth01((10.-LastSunAltitudeDeg)/12.);
        for(int32 I=0;I<Wx->StoreLights.Num();++I)if(auto* L=Wx->StoreLights[I].Get())L->SetIntensity(float(On*StoreLuminanceCdM2*L->SourceWidth*L->SourceHeight*1e-4));}
    if(!Wx->LampLights.IsEmpty()){
        double F=bStreetLightsEnabled?FMath::Clamp(-LastSunAltitudeDeg/6.,0.,1.):0;F=F*F*(3-2*F);
        for(int32 I=0;I<Wx->LampLights.Num();++I)if(auto* L=Wx->LampLights[I].Get()){L->SetIntensity(float(Wx->LampLumens[I]*F));L->SetVisibility(F>0);
            L->SetCastShadows(FVector::Dist(Wx->LampPositions[I],Camera)<LampShadowRangeCm);}
        if(const auto* LensSet=WxLensBuckets().Find(Wx)){for(const auto& LB:*LensSet)if(LB.Material.IsValid())LB.Material->SetVectorParameterValue(TEXT("Radiance"),FLinearColor::MakeFromColorTemperature(float(LB.Kelvin))*float(28000*F));}
        else if(Wx->LampLens)Wx->LampLens->SetVectorParameterValue(TEXT("Radiance"),FLinearColor::MakeFromColorTemperature(3000)*float(28000*F));
    }

    // ---- v2 snow volume: raised layer over open ground (fine patch around the camera, coarse elsewhere), roof caps (once)
    if(Cfg.SnowDepthM>0&&Wx->SnowLayerMaterial&&!Wx->MaskRaw.IsEmpty()&&FVector::Dist2D(Camera,Wx->SnowCentreCm)>8000){
        for(const auto& M:Wx->SnowMeshes)if(M)M->DestroyComponent();Wx->SnowMeshes.Reset();Wx->SnowGroundTriangles=0;Wx->SnowCentreCm=Camera;
        const double* E=Wx->MaskExtent;const double Area=(E[1]-E[0])*(E[3]-E[2]);const double Fine=.5,FineHalf=8000,Coarse=FMath::Max(1.5,FMath::Sqrt(Area/250000.));
        Wx->SnowFineStepM=Fine;Wx->SnowCoarseStepM=Coarse;const uint32 SnowSeed=uint32(Cfg.Seed)^0x5a0e1u;
        auto Depth=[&](double XCm,double YCm){
            const double EM=XCm/100,NM=-YCm/100;
            const double Road=Wx->MaskSample(0,1,EM,NM),Imperv=Wx->MaskSample(0,2,EM,NM),Roof=Wx->MaskSample(1,0,EM,NM),Canopy=Wx->MaskSample(1,1,EM,NM),Water=Wx->MaskSample(1,2,EM,NM);
            const double Side=Smooth01((Imperv*(1-Road)*(1-Roof)-.35)/.4);   // sidewalks / plazas: partly cleared
            const double Drift=.75+.5*(.65*ValueNoise(EM/7.,NM/7.,SnowSeed)+.35*ValueNoise(EM/1.7,NM/1.7,SnowSeed+7));
            return Cfg.SnowDepthM*100*FMath::Pow(1-Road,3.)*(1-Water)*FMath::Lerp(1.,.3,Side)*(1-.4*Canopy)*Drift;};
        TArray<FVector> V,N;TArray<int32> I;
        auto Patch=[&](double X0,double Y0,double X1,double Y1,double Step,const FBox2D* Hole){
            const int32 NX=FMath::Max(2,FMath::FloorToInt((X1-X0)/Step)+1),NY=FMath::Max(2,FMath::FloorToInt((Y1-Y0)/Step)+1);
            TArray<int32> Idx;Idx.Init(-1,NX*NY);TArray<float> Dp;Dp.Init(0,NX*NY);TArray<float> Hz;Hz.Init(0,NX*NY);
            for(int32 Y=0;Y<NY;++Y)for(int32 X=0;X<NX;++X){const double PX=X0+X*Step,PY=Y0+Y*Step;const int32 K=Y*NX+X;
                Dp[K]=float(Depth(PX,PY));Hz[K]=float(RenderedTerrainHeight(PX,PY)+(Dp[K]<.5f?-4.:Dp[K]));}
            for(int32 Y=0;Y+1<NY;++Y)for(int32 X=0;X+1<NX;++X){
                const int32 K[4]={Y*NX+X,Y*NX+X+1,(Y+1)*NX+X,(Y+1)*NX+X+1};
                if(FMath::Max(FMath::Max(Dp[K[0]],Dp[K[1]]),FMath::Max(Dp[K[2]],Dp[K[3]]))<.5f)continue;
                if(Hole&&Hole->IsInside(FVector2D(X0+(X+.5)*Step,Y0+(Y+.5)*Step)))continue;
                for(int32 J:K)if(Idx[J]<0){const int32 XX=J%NX,YY=J/NX;Idx[J]=V.Add(FVector(X0+XX*Step,Y0+YY*Step,Hz[J]));
                    auto H=[&](int32 A,int32 B){A=FMath::Clamp(A,0,NX-1);B=FMath::Clamp(B,0,NY-1);return double(Hz[B*NX+A]);};
                    N.Add(FVector(-(H(XX+1,YY)-H(XX-1,YY))/(2*Step),-(H(XX,YY+1)-H(XX,YY-1))/(2*Step),1).GetSafeNormal());}
                I.Append({Idx[K[0]],Idx[K[2]],Idx[K[1]],Idx[K[1]],Idx[K[2]],Idx[K[3]]});
            }
        };
        const double W=E[0]*100,Ea=E[1]*100,Sy=-E[3]*100,Ny=-E[2]*100;   // UE: x east, y south
        const double FX0=FMath::Max(W,FMath::GridSnap(Camera.X-FineHalf,Fine*100)),FY0=FMath::Max(Sy,FMath::GridSnap(Camera.Y-FineHalf,Fine*100));
        const double FX1=FMath::Min(Ea,FX0+2*FineHalf),FY1=FMath::Min(Ny,FY0+2*FineHalf);
        Patch(FX0,FY0,FX1,FY1,Fine*100,nullptr);
        const FBox2D Hole(FVector2D(FX0,FY0),FVector2D(FX1,FY1));
        Patch(W,Sy,Ea,Ny,Coarse*100,&Hole);
        Wx->SnowGroundTriangles=I.Num()/3;
        for(auto* P:UploadPartitioned(Wx,V,I,N,Wx->SnowLayerMaterial,6400))Wx->SnowMeshes.Add(P);
        if(!Wx->bSnowStatic){
            Wx->bSnowStatic=true;TArray<FVector> RV,RN;TArray<int32> RI;
            TArray<TPair<double,UProceduralMeshComponent*>> Roofs;   // camera-nearest first; cell 35 cm near, coarser far, bounded total
            for(const auto& Pair:FacadeMeshes)if(auto* Mesh=Pair.Value.Get())Roofs.Add({FVector::Dist2D(Mesh->Bounds.Origin,Camera),Mesh});
            Roofs.Sort([](const TPair<double,UProceduralMeshComponent*>& A,const TPair<double,UProceduralMeshComponent*>& B){return A.Key<B.Key;});
            for(const auto& Pair:Roofs){auto* Mesh=Pair.Value;const FProcMeshSection* Sec=Mesh->GetProcMeshSection(1);if(!Sec||Sec->ProcIndexBuffer.Num()<3)continue;
                if(RI.Num()/3>2500000)break;const double RoofCell=Pair.Key<8000?35:Pair.Key<25000?80:200;
                const FTransform T=Mesh->GetComponentTransform();TArray<FVector> Tri;Tri.Reserve(Sec->ProcIndexBuffer.Num());
                for(uint32 J:Sec->ProcIndexBuffer)Tri.Add(T.TransformPosition(FVector(Sec->ProcVertexBuffer[J].Position)));
                FCap Cap;if(!BuildCap(Tri,RoofCell,Cfg.SnowDepthM*85,.7,30,Cap))continue;
                const int32 Offset=RV.Num();RV.Append(Cap.V);RN.Append(Cap.N);for(int32 J:Cap.I)RI.Add(J+Offset);++Wx->SnowRoofBuildings;}
            Wx->SnowRoofTriangles=RI.Num()/3;
            for(auto* P:UploadPartitioned(Wx,RV,RI,RN,Wx->SnowLayerMaterial,6400))Wx->CapMeshes.Add(P);
        }
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WEATHER_SNOW_LAYER depth_m=%.3f ground_triangles=%d roof_buildings=%d roof_triangles=%d"),Cfg.SnowDepthM,Wx->SnowGroundTriangles,Wx->SnowRoofBuildings,Wx->SnowRoofTriangles);
    }
    // ---- v2 snow on vehicles: heightfield caps from each vehicle model's own top surfaces, attached (move with the car)
    if(Cfg.SnowDepthM>0&&Wx->SnowLayerMaterial&&Targets.Num()>0&&Wx->VehicleCapTargets!=Targets.Num()){
        Wx->VehicleCapTargets=Targets.Num();
        TArray<TPair<double,int32>> Order;for(int32 I=0;I<Targets.Num();++I)if(Targets[I].Mesh&&Targets[I].Mesh->GetStaticMesh())Order.Add({FVector::Dist(Targets[I].Mesh->GetComponentLocation(),Camera),I});
        Order.Sort([](const TPair<double,int32>& A,const TPair<double,int32>& B){return A.Key<B.Key||(A.Key==B.Key&&A.Value<B.Value);});
        for(int32 R=0;R<Order.Num()&&R<250&&Order[R].Key<25000;++R){
            auto& T=Targets[Order[R].Value];const UStaticMesh* SM=T.Mesh->GetStaticMesh();
            TSharedPtr<TArray<FVector>>& Cached=Wx->CapCache.FindOrAdd(SM);
            if(!Cached){Cached=MakeShared<TArray<FVector>>();TArray<FVector> Tri;
                if(MeshTriangles(SM,Tri)){const FBox B=SM->GetBoundingBox();FCap Cap;
                    if(BuildCap(Tri,6,FMath::Min(Cfg.SnowDepthM*100,12.),.5,8,Cap,B.Min.Z+(B.Max.Z-B.Min.Z)*.4))for(int32 J:Cap.I)Cached->Add(Cap.V[J]);}
                else ++Wx->VehicleCapsNoCpuMesh;}
            if(Cached->IsEmpty())continue;
            auto* P=NewObject<UProceduralMeshComponent>(Wx);P->SetupAttachment(T.Mesh);P->SetCollisionEnabled(ECollisionEnabled::NoCollision);P->bReceivesDecals=false;
            P->SetCastShadow(false);   // the body below casts the same silhouette (cap <= 12 cm); keeps moving non-Nanite casters out of VSM
            TArray<int32> Ix;Ix.Reserve(Cached->Num());for(int32 J=0;J<Cached->Num();++J)Ix.Add(J);
            TArray<FVector> Nn;Nn.Reserve(Cached->Num());for(int32 J=0;J+2<Cached->Num();J+=3){const FVector Nf=FVector::CrossProduct((*Cached)[J+2]-(*Cached)[J],(*Cached)[J+1]-(*Cached)[J]).GetSafeNormal();Nn.Append({Nf,Nf,Nf});}
            TArray<FVector2D> UV;UV.Init(FVector2D::ZeroVector,Cached->Num());TArray<FLinearColor> Col;TArray<FProcMeshTangent> Tg;
            P->CreateMeshSection_LinearColor(0,*Cached,Ix,Nn,UV,Col,Tg,false);P->SetMaterial(0,Wx->SnowLayerMaterial);P->RegisterComponent();
            P->SetVisibility(T.Mesh->IsVisible());Wx->CapMeshes.Add(P);++Wx->VehicleCaps;
        }
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WEATHER_VEHICLE_SNOW caps=%d no_cpu_mesh_models=%d"),Wx->VehicleCaps,Wx->VehicleCapsNoCpuMesh);
    }

    TruthUpdateGroundShadows(this,Camera);   // snow pieces registered above cast near the camera from this frame on
    TArray<FTruthSprayEmitter> Spray;
    if(Cfg.Spray>0&&bLaneTraffic)for(int32 I=0;I<Targets.Num()&&I<int32(TrafficVehicles.size());++I){
        const auto& T=Targets[I];const auto& V=TrafficVehicles[I];
        if(!T.Mesh||V.distance<0||V.speed<6)continue;
        FTruthSprayEmitter E;E.Forward=T.Mesh->GetForwardVector();E.Right=T.Mesh->GetRightVector();
        E.RearCm=T.Mesh->GetComponentLocation()-E.Forward*(FMath::Max(1.5,V.length*.5-.8)*100);E.SpeedMps=V.speed;
        E.HalfTrackM=T.VehicleClass==TEXT("motorcycle")?0.:.78;E.Key=GetTypeHash(T.Id);Spray.Add(E);
    }
    Spray.Sort([&Camera](const FTruthSprayEmitter& A,const FTruthSprayEmitter& B){return FVector::DistSquared(A.RearCm,Camera)<FVector::DistSquared(B.RearCm,Camera);});
    {   // illuminance proxy (lux) on a sprite: sun x cloud transmission + diffuse sky + twilight + night floor (moon/sky glow/street)
        const double Alt=LastSunAltitudeDeg,SinA=FMath::Max(0.,FMath::Sin(FMath::DegreesToRadians(Alt)));
        const double Trans=(CloudPreset==3||CloudPreset==7||CloudPreset==2)?.22:CloudPreset==6?.6:1.;
        double E=120000.*FMath::Pow(SinA,1.1)*(.5*Trans+.12)+400.*FMath::Exp(FMath::Clamp(Alt,-12.,0.)*.9)*(Alt<0?1.:0.);
        E=FMath::Max(E,((StreetLights.Num()>0||Wx->LampsAdded>0)&&bStreetLightsEnabled?6.:.05));
        Wx->SetSpriteRadiance(.85*E*.5/PI,.55*E*.5/PI);
    }
    const double Bin=bDatasetRendering?ExposureS/FMath::Max(1,ImageTemporalSamples):0.;
    if(!Wx->Update(TimeS,Bin,Camera,Right,Up,Spray)){bWeatherInvalid=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WEATHER_UPDATE_INVALID"));}
}

TSharedPtr<FJsonObject> ATruthSimulation::WeatherManifest() const {
    auto Out=WeatherEffects?WeatherEffects->Manifest():MakeShared<FJsonObject>();
    Out->SetBoolField(TEXT("enabled"),WeatherEffects!=nullptr);Out->SetBoolField(TEXT("invalid"),bWeatherInvalid);
    if(WeatherMaskInfo)Out->SetObjectField(TEXT("surface_mask"),WeatherMaskInfo);
    if(WeatherConditions)Out->SetObjectField(TEXT("conditions"),WeatherConditions);
    Out->SetNumberField(TEXT("interior_lit_activity"),WeatherInteriorLit);Out->SetNumberField(TEXT("buried_low_vegetation_components"),WeatherBuriedComponents);Out->SetNumberField(TEXT("dust_haze"),WeatherDust);
    return Out;
}
