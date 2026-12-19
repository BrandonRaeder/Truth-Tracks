// Original TruthTracks deterministic storm appearance, MIT.
#include "TruthStormEffects.h"
#include "TruthStormMath.h"
#include "ProceduralMeshComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Dom/JsonObject.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
constexpr double CellM=8,RadiusM=36,HalfHeightM=18,FallMps=9;
constexpr int32 DropsPerCell=6,MaxStreaks=4096;
constexpr double FlashCandela=3.e8,FlashRadiusM=2500;
constexpr const TCHAR* RainPath=TEXT("/Game/Materials/M_TruthRain.M_TruthRain");
constexpr const TCHAR* BoltPath=TEXT("/Game/Materials/M_TruthLightning.M_TruthLightning");
struct FStormGeometry {
    TArray<FVector> V,N;TArray<int32> I;TArray<FVector2D> UV;TArray<FLinearColor> C;TArray<FProcMeshTangent> T;
    void Ribbon(const FVector& A,const FVector& B,const FVector& Right,double Width,const FLinearColor& Color){
        const int32 Base=V.Num();const FVector Half=Right*Width*.5,Normal=FVector::CrossProduct(B-A,Right).GetSafeNormal();
        V.Append({A-Half,A+Half,B-Half,B+Half});I.Append({Base,Base+1,Base+2,Base+2,Base+1,Base+3});
        UV.Append({FVector2D(0,0),FVector2D(1,0),FVector2D(0,1),FVector2D(1,1)});
        for(int K=0;K<4;++K){N.Add(Normal);C.Add(Color);T.Add(FProcMeshTangent(Right,false));}
    }
    void Upload(UProceduralMeshComponent* Mesh){if(V.IsEmpty())Mesh->ClearAllMeshSections();else Mesh->CreateMeshSection_LinearColor(0,V,I,N,UV,C,T,false,false);}
};
bool Finite(double V,double Low,double High){return FMath::IsFinite(V)&&V>=Low&&V<=High;}
FString Digest(const TArray<uint8>& Data){uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Data.GetData(),Data.Num(),Hash))return {};return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();}
bool AddHash(const FString& Relative,const TSharedPtr<FJsonObject>& Out){TArray<uint8> Data;if(!FFileHelper::LoadFileToArray(Data,*(FPaths::ProjectDir()/Relative))||Data.IsEmpty()||Data.Num()>4*1024*1024)return false;Out->SetStringField(Relative,Digest(Data));return true;}
TSharedPtr<FJsonObject> GeometryProof(UProceduralMeshComponent* Mesh){
    auto Out=MakeShared<FJsonObject>();TArray<uint8> Bytes;int32 Vertices=0,Triangles=0;
    if(auto* Section=Mesh->GetProcMeshSection(0)){
        Vertices=Section->ProcVertexBuffer.Num();Triangles=Section->ProcIndexBuffer.Num()/3;
        auto Append=[&Bytes](const auto& Value){Bytes.Append(reinterpret_cast<const uint8*>(&Value),sizeof(Value));};
        for(const auto& V:Section->ProcVertexBuffer){Append(V.Position.X);Append(V.Position.Y);Append(V.Position.Z);Append(V.UV0.X);Append(V.UV0.Y);Append(V.Color.R);Append(V.Color.G);Append(V.Color.B);Append(V.Color.A);}
        for(uint32 Index:Section->ProcIndexBuffer)Append(Index);
    }
    Out->SetNumberField(TEXT("vertices"),Vertices);Out->SetNumberField(TEXT("triangles"),Triangles);Out->SetStringField(TEXT("sha256"),Digest(Bytes));Out->SetBoolField(TEXT("visible"),Mesh->IsVisible());
    Out->SetStringField(TEXT("scope"),TEXT("Actual game-thread procedural section position/UV0/quantized vertex-color/index bytes, not an independent GPU readback."));return Out;
}
FVector FacingRight(const FVector& Segment,const FVector& CameraRight){
    const FVector Axis=Segment.GetSafeNormal();FVector Right=CameraRight-Axis*FVector::DotProduct(CameraRight,Axis);
    if(!Right.Normalize())Right=FVector::CrossProduct(Axis,FVector::ForwardVector).GetSafeNormal();return Right;
}
bool ClipHeight(FVector& A,FVector& B,double Bottom,double Top){
    if(Top<=Bottom)return false;const FVector Delta=B-A;double Lo=0,Hi=1;
    if(FMath::Abs(Delta.Z)<1e-10)return A.Z>=Bottom&&A.Z<=Top;
    double T0=(Bottom-A.Z)/Delta.Z,T1=(Top-A.Z)/Delta.Z;if(T0>T1)Swap(T0,T1);
    Lo=FMath::Max(Lo,T0);Hi=FMath::Min(Hi,T1);if(Hi<=Lo)return false;
    const FVector Start=A;A=Start+Lo*Delta;B=Start+Hi*Delta;return true;
}
}

ATruthStormEffects::ATruthStormEffects(){
    PrimaryActorTick.bCanEverTick=false;
    auto* Scene=CreateDefaultSubobject<USceneComponent>(TEXT("StormRoot"));RootComponent=Scene;
    RainMesh=CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("RainRibbons"));RainMesh->SetupAttachment(Scene);
    BoltMesh=CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("LightningChannel"));BoltMesh->SetupAttachment(Scene);
    for(auto* Mesh:{RainMesh.Get(),BoltMesh.Get()}){Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);Mesh->SetCastShadow(false);Mesh->bReceivesDecals=false;Mesh->SetVisibility(false);}
    FlashLight=CreateDefaultSubobject<UPointLightComponent>(TEXT("LightningFlash"));FlashLight->SetupAttachment(Scene);FlashLight->SetMobility(EComponentMobility::Movable);
    FlashLight->SetIntensityUnits(ELightUnits::Candelas);FlashLight->SetIntensity(0);FlashLight->SetAttenuationRadius(float(FlashRadiusM*100));
    FlashLight->SetLightColor(FLinearColor(.72f,.84f,1));FlashLight->SetCastShadows(true);FlashLight->SetVolumetricScatteringIntensity(1);FlashLight->bUseInverseSquaredFalloff=true;FlashLight->SetVisibility(false);
}

bool ATruthStormEffects::Configure(const FTruthStormSettings& Settings){
    bReady=false;Config=Settings;RainMesh->SetVisibility(false);BoltMesh->SetVisibility(false);FlashLight->SetVisibility(false);
    if(!Finite(Config.RainAmount,0,1)||!Finite(Config.WindMps,0,100)||!Finite(Config.WindFromDeg,0,360)||!Finite(Config.LightningRateHz,0,1)||
       !Finite(Config.OriginAltitudeM,-1500,12000)||!Finite(Config.CloudBaseASLM,0,20000))return false;
    if(!Config.bEnabled){RainMesh->ClearAllMeshSections();BoltMesh->ClearAllMeshSections();FlashLight->SetIntensity(0);FlashLight->SetWorldLocation(FVector::ZeroVector);RainStreaks=RainCandidates=RainFloorClipped=0;LastFlashMean=LastRainRadiance=LastBoltRadiance=0;LastBoltEvent=-1;
        if(RainMaterial)RainMaterial->SetScalarParameterValue(TEXT("StormRainRadiance"),0);if(BoltMaterial)BoltMaterial->SetScalarParameterValue(TEXT("StormBoltRadiance"),0);LightningPosition=LightningEmission=FLinearColor::Transparent;bReady=true;return true;}
    auto* Rain=LoadObject<UMaterialInterface>(nullptr,RainPath);auto* Bolt=LoadObject<UMaterialInterface>(nullptr,BoltPath);
    if(!Rain||!Bolt||!Rain->GetMaterial()||!Bolt->GetMaterial())return false;
    const auto* RM=Rain->GetMaterial();const auto* BM=Bolt->GetMaterial();
    if(RM->GetPathName()!=RainPath||BM->GetPathName()!=BoltPath||RM->MaterialDomain!=MD_Surface||BM->MaterialDomain!=MD_Surface||
       RM->BlendMode!=BLEND_Translucent||BM->BlendMode!=BLEND_Opaque||!RM->TwoSided||!BM->TwoSided||RM->bDisableDepthTest||BM->bDisableDepthTest||
       !RM->GetShadingModels().HasShadingModel(MSM_Unlit)||!BM->GetShadingModels().HasShadingModel(MSM_Unlit))return false;
    TArray<UTexture*> Used;Rain->GetUsedTextures(Used);if(!Used.IsEmpty())return false;Bolt->GetUsedTextures(Used);if(!Used.IsEmpty())return false;
    RainMaterial=UMaterialInstanceDynamic::Create(Rain,this);BoltMaterial=UMaterialInstanceDynamic::Create(Bolt,this);
    RainMaterial->SetScalarParameterValue(TEXT("StormRainRadiance"),0);BoltMaterial->SetScalarParameterValue(TEXT("StormBoltRadiance"),0);
    float Value=0;if(!RainMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("StormRainRadiance")),Value)||Value!=0||
        !BoltMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("StormBoltRadiance")),Value)||Value!=0)return false;
    RainMesh->SetMaterial(0,RainMaterial);BoltMesh->SetMaterial(0,BoltMaterial);
    AssetsProof=MakeShared<FJsonObject>();AssetsProof->SetStringField(TEXT("rain_material"),RainPath);AssetsProof->SetStringField(TEXT("bolt_material"),BoltPath);AssetsProof->SetBoolField(TEXT("depth_test_enabled"),true);
    auto Hashes=MakeShared<FJsonObject>();
    for(const TCHAR* Path:{TEXT("Source/TruthTracks/TruthStormEffects.h"),TEXT("Source/TruthTracks/TruthStormEffects.cpp"),TEXT("Source/TruthTracks/TruthStormMath.h"),TEXT("Content/Materials/M_TruthRain.uasset"),TEXT("Content/Materials/M_TruthLightning.uasset")})if(!AddHash(Path,Hashes))return false;
    AssetsProof->SetObjectField(TEXT("sha256"),Hashes);LastBoltEvent=-1;bReady=true;return true;
}

bool ATruthStormEffects::Update(double TimeS,double SampleBinS,const FVector& CameraWorldCm,const FVector& CameraRightWorld,const TFunction<double(double,double)>& FloorLocalM){
    if(!bReady||!Finite(TimeS,0,1e9)||!Finite(SampleBinS,0,.25)||CameraWorldCm.ContainsNaN()||CameraRightWorld.ContainsNaN())return false;
    LastTimeS=TimeS;LastBinS=SampleBinS;
    if(!Config.bEnabled){LightningPosition=LightningEmission=FLinearColor::Transparent;return true;}
    if(RainMesh->GetMaterial(0)!=RainMaterial||BoltMesh->GetMaterial(0)!=BoltMaterial)return false;
    // Lightning sets the same analytically integrated pulse used for bolt,
    // point-light and cloud appearance before computing the rain light proxy.
    return UpdateLightning(TimeS,SampleBinS,CameraWorldCm,CameraRightWorld)&&UpdateRain(TimeS,SampleBinS,CameraWorldCm,CameraRightWorld,FloorLocalM);
}

bool ATruthStormEffects::UpdateRain(double TimeS,double SampleBinS,const FVector& CameraWorldCm,const FVector& CameraRightWorld,const TFunction<double(double,double)>& FloorLocalM){
    RainStreaks=RainCandidates=RainFloorClipped=0;
    if(Config.RainAmount==0){RainMesh->SetVisibility(false);RainMesh->ClearAllMeshSections();LastRainRadiance=0;RainMaterial->SetScalarParameterValue(TEXT("StormRainRadiance"),0);return true;}
    const double Angle=Config.WindFromDeg*UE_DOUBLE_PI/180.;const FVector VelocityM(-Config.WindMps*FMath::Sin(Angle),Config.WindMps*FMath::Cos(Angle),-FallMps);
    const FVector CameraM=CameraWorldCm*.01;FVector Phase;int64 Shift[3],Center[3];
    for(int Axis=0;Axis<3;++Axis){const auto State=truthstorm::axis(CameraM[Axis],VelocityM[Axis],TimeS,CellM);Shift[Axis]=State.shift;Phase[Axis]=State.phase;Center[Axis]=State.center;}
    double SunLux=0,MoonLux=0;
    for(TActorIterator<ADirectionalLight> It(GetWorld());It;++It){const auto* Light=Cast<UDirectionalLightComponent>(It->GetLightComponent());if(!Light||!Light->bAtmosphereSunLight)continue;if(Light->AtmosphereSunLightIndex==0)SunLux+=Light->Intensity;else if(Light->AtmosphereSunLightIndex==1)MoonLux+=Light->Intensity;}
    const double FlashDistance2=FMath::Max(10000.,FVector::DistSquared(CameraWorldCm,FlashLight->GetComponentLocation())*.0001);
    LastRainRadiance=FMath::Clamp(.0004*SunLux+.04*MoonLux+.002*FlashCandela*LastFlashMean/FlashDistance2+.0001,0.,64.);
    RainMaterial->SetScalarParameterValue(TEXT("StormRainRadiance"),float(LastRainRadiance));
    FStormGeometry Geometry;
    for(int Z=-4;Z<=4&&RainStreaks<MaxStreaks;++Z)for(int Y=-6;Y<=6&&RainStreaks<MaxStreaks;++Y)for(int X=-6;X<=6&&RainStreaks<MaxStreaks;++X){
        const int64 IX=Center[0]+X,IY=Center[1]+Y,IZ=Center[2]+Z;const uint64 Cell=truthstorm::cell_key(IX-Shift[0],IY-Shift[1],IZ-Shift[2],uint32(Config.Seed));
        for(int Drop=0;Drop<DropsPerCell;++Drop){
            const uint64 Key=truthstorm::hash(Cell^uint64(Drop));if(truthstorm::unit(Key^1)>Config.RainAmount)continue;++RainCandidates;
            const FVector MidM((double(IX)+truthstorm::unit(Key^2))*CellM+Phase.X,(double(IY)+truthstorm::unit(Key^3))*CellM+Phase.Y,(double(IZ)+truthstorm::unit(Key^4))*CellM+Phase.Z);
            if(FVector2D(MidM.X-CameraM.X,MidM.Y-CameraM.Y).SizeSquared()>RadiusM*RadiusM||FMath::Abs(MidM.Z-CameraM.Z)>HalfHeightM)continue;
            const double DiameterM=.004+.004*truthstorm::unit(Key^5),Duration=FMath::Max(SampleBinS,DiameterM/VelocityM.Length());
            FVector A=MidM-VelocityM*Duration*.5,B=MidM+VelocityM*Duration*.5;
            const double Floor=FloorLocalM?FloorLocalM(MidM.X,-MidM.Y):-Config.OriginAltitudeM;
            if(!FMath::IsFinite(Floor))return false;
            const double OriginalLength=FVector::Distance(A,B);
            if(!ClipHeight(A,B,Floor,Config.CloudBaseASLM-Config.OriginAltitudeM)){++RainFloorClipped;continue;}
            const double Alpha=FMath::Clamp(3.*DiameterM/FMath::Max(OriginalLength,DiameterM),0.,1.);
            const FVector Right=FacingRight(B-A,CameraRightWorld);
            Geometry.Ribbon(A*100,B*100,Right,DiameterM*100,FLinearColor(.78f,.87f,1.f,float(Alpha)));
            if(++RainStreaks>=MaxStreaks)break;
        }
        if(RainStreaks>=MaxStreaks)break;
    }
    Geometry.Upload(RainMesh);RainMesh->SetVisibility(RainStreaks>0);return true;
}

bool ATruthStormEffects::UpdateLightning(double TimeS,double SampleBinS,const FVector& CameraWorldCm,const FVector& CameraRightWorld){
    LastFlashMean=LastBoltRadiance=0;LastBoltEvent=-1;LightningPosition=LightningEmission=FLinearColor::Transparent;
    if(Config.bLightning&&Config.LightningRateHz>0){
        const int64 Center=int64(FMath::FloorToDouble(TimeS*Config.LightningRateHz));
        for(int Offset=-2;Offset<=1;++Offset){const int64 Event=Center+Offset;if(Event<0)continue;const double Start=truthstorm::event_time(Event,Config.LightningRateHz,uint32(Config.Seed));const double Mean=truthstorm::flash_mean(TimeS,SampleBinS,Start);if(Mean>LastFlashMean){LastFlashMean=Mean;LastBoltEvent=Event;}}
    }
    if(LastFlashMean<=0){BoltMesh->SetVisibility(false);if(BoltMesh->GetNumSections()>0)BoltMesh->ClearAllMeshSections();BoltMaterial->SetScalarParameterValue(TEXT("StormBoltRadiance"),0);FlashLight->SetIntensity(0);FlashLight->SetWorldLocation(FVector::ZeroVector);FlashLight->SetVisibility(false);return true;}
    const uint64 EventKey=truthstorm::hash(uint64(LastBoltEvent)^truthstorm::hash(uint32(Config.Seed)));
    const double Bearing=truthstorm::unit(EventKey^11)*2*UE_DOUBLE_PI,Distance=450+900*truthstorm::unit(EventKey^12);
    const FVector Bottom(Distance*FMath::Cos(Bearing),Distance*FMath::Sin(Bearing),-Config.OriginAltitudeM);
    const FVector Top=Bottom+FVector(80*(truthstorm::unit(EventKey^13)-.5),80*(truthstorm::unit(EventKey^14)-.5),FMath::Max(800.,Config.CloudBaseASLM+600.));
    TArray<FVector> Path;Path.Add(Top);Path.Add(Bottom);
    for(int Level=0;Level<5;++Level){TArray<FVector> Refined;for(int I=0;I<Path.Num()-1;++I){const auto A=Path[I],B=Path[I+1];const uint64 Key=truthstorm::hash(EventKey^uint64(Level*128+I));const double Amplitude=FVector::Distance(A,B)*.14;
            Refined.Add(A);Refined.Add((A+B)*.5+FVector((truthstorm::unit(Key^20)-.5)*Amplitude,(truthstorm::unit(Key^21)-.5)*Amplitude,(truthstorm::unit(Key^22)-.5)*Amplitude*.2));}Refined.Add(Path.Last());Path=MoveTemp(Refined);}
    FStormGeometry Geometry;
    for(int I=0;I<Path.Num()-1;++I){const auto A=Path[I]*100,B=Path[I+1]*100;const FVector TowardCamera=(CameraWorldCm-(A+B)*.5).GetSafeNormal();FVector Right=FVector::CrossProduct(B-A,TowardCamera).GetSafeNormal();if(Right.IsNearlyZero())Right=FacingRight(B-A,CameraRightWorld);Geometry.Ribbon(A,B,Right,65.,FLinearColor(.72f,.84f,1.f,1.f));}
    for(int Branch=0;Branch<3;++Branch){const int Index=7+Branch*7;FVector A=Path[Index];const uint64 Key=truthstorm::hash(EventKey^uint64(70+Branch));const FVector Direction((truthstorm::unit(Key^31)-.5)*240,(truthstorm::unit(Key^32)-.5)*240,-100-120*truthstorm::unit(Key^33));
        for(int Segment=0;Segment<6;++Segment){const FVector B=A+Direction/6.+FVector(16*(truthstorm::unit(Key^uint64(Segment+100))-.5),16*(truthstorm::unit(Key^uint64(Segment+200))-.5),0);Geometry.Ribbon(A*100,B*100,FacingRight(B-A,CameraRightWorld),30.,FLinearColor(.50f,.61f,.8f,1));A=B;}}
    Geometry.Upload(BoltMesh);BoltMesh->SetVisibility(true);LastBoltRadiance=50000*LastFlashMean;BoltMaterial->SetScalarParameterValue(TEXT("StormBoltRadiance"),float(LastBoltRadiance));
    const FVector FlashM=FMath::Lerp(Bottom,Top,.65);FlashLight->SetWorldLocation(FlashM*100);FlashLight->SetIntensity(float(FlashCandela*LastFlashMean));FlashLight->SetVisibility(true);
    LightningPosition=FLinearColor(float(FlashM.X),float(-FlashM.Y),float(FlashM.Z),float(FlashRadiusM));
    LightningEmission=FLinearColor(float(1400*LastFlashMean),float(1600*LastFlashMean),float(2000*LastFlashMean),0);return true;
}

TSharedPtr<FJsonObject> ATruthStormEffects::Manifest() const {
    auto Out=MakeShared<FJsonObject>();Out->SetNumberField(TEXT("version"),1);Out->SetStringField(TEXT("model"),TEXT("truthtracks_world_lattice_rain_seeded_lightning_v1"));Out->SetBoolField(TEXT("enabled"),Config.bEnabled);Out->SetBoolField(TEXT("ready"),bReady);
    Out->SetNumberField(TEXT("rain_amount"),Config.RainAmount);Out->SetNumberField(TEXT("wind_mps"),Config.WindMps);Out->SetNumberField(TEXT("wind_from_deg_true"),Config.WindFromDeg);Out->SetNumberField(TEXT("seed"),Config.Seed);Out->SetBoolField(TEXT("lightning_enabled"),Config.bLightning);Out->SetNumberField(TEXT("lightning_rate_hz"),Config.LightningRateHz);
    Out->SetNumberField(TEXT("origin_altitude_asl_m"),Config.OriginAltitudeM);Out->SetNumberField(TEXT("cloud_base_asl_m"),Config.CloudBaseASLM);Out->SetNumberField(TEXT("time_s"),LastTimeS);Out->SetNumberField(TEXT("sample_bin_s"),LastBinS);
    Out->SetNumberField(TEXT("maximum_sample_bin_s"),.25);
    Out->SetNumberField(TEXT("rain_streaks"),RainStreaks);Out->SetNumberField(TEXT("rain_candidates"),RainCandidates);Out->SetNumberField(TEXT("rain_floor_clipped"),RainFloorClipped);Out->SetNumberField(TEXT("maximum_streaks"),MaxStreaks);
    Out->SetNumberField(TEXT("patch_radius_m"),RadiusM);Out->SetNumberField(TEXT("patch_half_height_m"),HalfHeightM);Out->SetNumberField(TEXT("prescribed_fall_speed_mps"),FallMps);Out->SetNumberField(TEXT("rain_radiance_proxy"),LastRainRadiance);Out->SetNumberField(TEXT("bolt_radiance"),LastBoltRadiance);
    Out->SetNumberField(TEXT("flash_mean"),LastFlashMean);Out->SetNumberField(TEXT("bolt_event"),double(LastBoltEvent));Out->SetNumberField(TEXT("point_light_candela"),FlashLight?FlashLight->Intensity:0);
    auto Materials=MakeShared<FJsonObject>();Materials->SetStringField(TEXT("rain"),RainMaterial?RainMaterial->GetMaterial()->GetPathName():FString());Materials->SetStringField(TEXT("lightning"),BoltMaterial?BoltMaterial->GetMaterial()->GetPathName():FString());Out->SetObjectField(TEXT("materials"),Materials);
    auto Geometry=MakeShared<FJsonObject>();Geometry->SetObjectField(TEXT("rain"),GeometryProof(RainMesh));Geometry->SetObjectField(TEXT("lightning"),GeometryProof(BoltMesh));Out->SetObjectField(TEXT("geometry"),Geometry);
    auto Light=MakeShared<FJsonObject>();Light->SetBoolField(TEXT("visible"),FlashLight->IsVisible());Light->SetNumberField(TEXT("intensity"),FlashLight->Intensity);Light->SetStringField(TEXT("intensity_units"),FlashLight->IntensityUnits==ELightUnits::Candelas?TEXT("candelas"):TEXT("unexpected"));
    Light->SetNumberField(TEXT("attenuation_radius_m"),FlashLight->AttenuationRadius*.01);Light->SetBoolField(TEXT("casts_shadows"),FlashLight->CastShadows);Light->SetBoolField(TEXT("inverse_squared_falloff"),FlashLight->bUseInverseSquaredFalloff);Light->SetNumberField(TEXT("volumetric_scattering_intensity"),FlashLight->VolumetricScatteringIntensity);
    const FLinearColor LightColor=FlashLight->GetLightColor();Light->SetArrayField(TEXT("linear_color"),{MakeShared<FJsonValueNumber>(LightColor.R),MakeShared<FJsonValueNumber>(LightColor.G),MakeShared<FJsonValueNumber>(LightColor.B)});
    const FVector P=FlashLight->GetComponentLocation()*.01;Light->SetArrayField(TEXT("position_enu_m"),{MakeShared<FJsonValueNumber>(P.X),MakeShared<FJsonValueNumber>(-P.Y),MakeShared<FJsonValueNumber>(P.Z)});Out->SetObjectField(TEXT("point_light"),Light);
    float RainReadback=0,BoltReadback=0;const bool MaterialReadback=!Config.bEnabled||(RainMaterial&&BoltMaterial&&RainMesh->GetMaterial(0)==RainMaterial&&BoltMesh->GetMaterial(0)==BoltMaterial&&RainMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("StormRainRadiance")),RainReadback)&&BoltMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("StormBoltRadiance")),BoltReadback)&&RainReadback==float(LastRainRadiance)&&BoltReadback==float(LastBoltRadiance));
    Out->SetBoolField(TEXT("material_radiance_readback_valid"),MaterialReadback);Out->SetNumberField(TEXT("rain_radiance_readback"),RainReadback);Out->SetNumberField(TEXT("bolt_radiance_readback"),BoltReadback);
    auto Vector=[](const FLinearColor& V){return TArray<TSharedPtr<FJsonValue>>{MakeShared<FJsonValueNumber>(V.R),MakeShared<FJsonValueNumber>(V.G),MakeShared<FJsonValueNumber>(V.B),MakeShared<FJsonValueNumber>(V.A)};};
    Out->SetArrayField(TEXT("cloud_lightning_position_enu_radius_m"),Vector(LightningPosition));Out->SetArrayField(TEXT("cloud_lightning_emission_per_m"),Vector(LightningEmission));if(AssetsProof)Out->SetObjectField(TEXT("assets"),AssetsProof);
    Out->SetStringField(TEXT("scope"),TEXT("Bounded seeded world-lattice precipitation appearance; normalized optical count control, not calibrated mm/hour, particle microphysics, spray or collision/splash dynamics. Each streak integrates only its submitted shutter bin with area-weighted opacity; no second whole-shutter blur. Depth-tested translucent rain occludes behind opaque geometry and clips against the supplied terrain/water floor. Roof/interior/vessel shelter is not inferred from collision-disabled scene meshes. Rain uses an approximate directional-light proxy, not solved drop scattering. Seeded lightning geometry, analytic sub-bin flash means, point-light prior and density-weighted cloud emission are prescribed visual effects, not a solved discharge or calibrated lightning radiometry."));
    return Out;
}
