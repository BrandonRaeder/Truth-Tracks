// Original TruthTracks deterministic crest spray appearance, MIT.
#include "TruthOceanBreakers.h"
#include "TruthBreakerMath.h"
#include "ProceduralMeshComponent.h"
#include "Materials/Material.h"
#include "Dom/JsonObject.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
constexpr const TCHAR* SprayPath=TEXT("/Game/Materials/M_TruthSeaSpray.M_TruthSeaSpray");
bool Finite(double X,double Low,double High){return FMath::IsFinite(X)&&X>=Low&&X<=High;}
bool Same(const truthocean::Parameters& A,const truthocean::Parameters& B){return A.grid==B.grid&&A.seed==B.seed&&A.wind_u10_mps==B.wind_u10_mps&&A.fetch_m==B.fetch_m&&A.wind_from_deg==B.wind_from_deg&&A.lengths_m==B.lengths_m;}
FVector World(const FVector& P){return FVector(P.X,-P.Y,P.Z)*100;}
FString Digest(const TArray<uint8>& Data){uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Data.GetData(),Data.Num(),Hash))return {};return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();}
bool AddHash(const FString& Relative,const TSharedPtr<FJsonObject>& Out){TArray<uint8> Data;if(!FFileHelper::LoadFileToArray(Data,*(FPaths::ProjectDir()/Relative))||Data.IsEmpty()||Data.Num()>4*1024*1024)return false;Out->SetStringField(Relative,Digest(Data));return true;}
bool MaterialValid(UMaterialInterface* Material){if(!Material||!Material->GetMaterial())return false;const auto* M=Material->GetMaterial();return M->GetPathName()==SprayPath&&M->MaterialDomain==MD_Surface&&M->BlendMode==BLEND_Translucent&&M->TwoSided&&!M->bDisableDepthTest&&M->GetShadingModels().HasShadingModel(MSM_DefaultLit);}
struct FSeaSprayGeometry {
    TArray<FVector> V,N;TArray<int32> I;TArray<FVector2D> UV;TArray<FLinearColor> C;TArray<FProcMeshTangent> T;
    void Curtain(const FVector& A,const FVector& B,const FVector& C0,const FVector& D,const FLinearColor& Color){
        const int32 Base=V.Num();const FVector Normal=FVector::CrossProduct(B-A,C0-A).GetSafeNormal(),Tangent=(B-A).GetSafeNormal();
        V.Append({A,B,C0,D});I.Append({Base,Base+1,Base+2,Base+2,Base+1,Base+3});
        UV.Append({FVector2D(0,0),FVector2D(1,0),FVector2D(0,1),FVector2D(1,1)});
        for(int K=0;K<4;++K){N.Add(Normal);C.Add(Color);T.Add(FProcMeshTangent(Tangent,false));}
    }
    void Upload(UProceduralMeshComponent* Mesh){if(V.IsEmpty())Mesh->ClearAllMeshSections();else Mesh->CreateMeshSection_LinearColor(0,V,I,N,UV,C,T,false,false);}
};
TSharedPtr<FJsonObject> GeometryProof(UProceduralMeshComponent* Mesh){auto Out=MakeShared<FJsonObject>();TArray<uint8> Bytes;int32 Vertices=0,Triangles=0;
    if(const auto* Section=Mesh->GetProcMeshSection(0)){Vertices=Section->ProcVertexBuffer.Num();Triangles=Section->ProcIndexBuffer.Num()/3;auto Append=[&](const auto& X){Bytes.Append(reinterpret_cast<const uint8*>(&X),sizeof(X));};
        for(const auto& V:Section->ProcVertexBuffer){Append(V.Position.X);Append(V.Position.Y);Append(V.Position.Z);Append(V.UV0.X);Append(V.UV0.Y);Append(V.Color.R);Append(V.Color.G);Append(V.Color.B);Append(V.Color.A);}for(uint32 Index:Section->ProcIndexBuffer)Append(Index);}
    Out->SetNumberField(TEXT("vertices"),Vertices);Out->SetNumberField(TEXT("triangles"),Triangles);Out->SetStringField(TEXT("sha256"),Digest(Bytes));Out->SetBoolField(TEXT("visible"),Mesh->IsVisible());
    Out->SetStringField(TEXT("scope"),TEXT("Actual game-thread procedural position/UV0/quantized vertex-color/index bytes, not independent GPU readback."));return Out;}
struct FCrest {FVector Position;double Age=0,Weight=0,Priority=0;uint64 Key=0;};
}

ATruthOceanBreakers::ATruthOceanBreakers(){
    PrimaryActorTick.bCanEverTick=false;auto* Scene=CreateDefaultSubobject<USceneComponent>(TEXT("OceanBreakerRoot"));RootComponent=Scene;
    SprayMesh=CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("CrestSprayCurtains"));SprayMesh->SetupAttachment(Scene);SprayMesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);SprayMesh->SetCastShadow(false);SprayMesh->bReceivesDecals=false;SprayMesh->SetVisibility(false);
}

bool ATruthOceanBreakers::Configure(const truthocean::Parameters& Parameters,double WaterLocalM,bool Enabled,double Strength){
    bReady=false;
    if(Parameters.grid<64||Parameters.grid>512||(Parameters.grid&(Parameters.grid-1))||!Finite(Parameters.wind_u10_mps,0,35)||!Finite(Parameters.fetch_m,100,1e6)||!Finite(Parameters.wind_from_deg,0,359.999999999999)||!Finite(WaterLocalM,-20000,20000)||!Finite(Strength,0,2))return false;
    for(int C=0;C<truthocean::CascadeCount;++C)if(!Finite(Parameters.lengths_m[C],.01,1e6)||(C&&Parameters.lengths_m[C]<=Parameters.lengths_m[C-1]))return false;
    const bool Changed=!bHaveSpectrum||!Same(Spectrum.parameters,Parameters);Config=Parameters;WaterM=WaterLocalM;Amount=Strength;bEnabled=Enabled;bReady=false;
    if(!bEnabled||Amount==0){SprayMesh->ClearAllMeshSections();SprayMesh->SetVisibility(false);Candidates=CrestBirths=Submerged=Ribbons=0;bReady=true;return true;}
    if(!SprayMaterial){SprayMaterial=LoadObject<UMaterialInterface>(nullptr,SprayPath);if(!MaterialValid(SprayMaterial))return false;TArray<UTexture*> Used;SprayMaterial->GetUsedTextures(Used);if(!Used.IsEmpty())return false;SprayMesh->SetMaterial(0,SprayMaterial);}
    if(!AssetsProof){
        auto NewProof=MakeShared<FJsonObject>();auto Hashes=MakeShared<FJsonObject>();for(const TCHAR* Path:{TEXT("Source/TruthTracks/TruthOceanBreakers.h"),TEXT("Source/TruthTracks/TruthOceanBreakers.cpp"),TEXT("Source/TruthTracks/TruthBreakerMath.h"),TEXT("Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h"),TEXT("Content/Materials/M_TruthSeaSpray.uasset")})if(!AddHash(Path,Hashes))return false;NewProof->SetObjectField(TEXT("sha256"),Hashes);NewProof->SetStringField(TEXT("material"),SprayPath);AssetsProof=NewProof;}
    if(!MaterialValid(SprayMaterial)||SprayMesh->GetMaterial(0)!=SprayMaterial)return false;
    if(Changed){Spectrum=truthocean::generate(Config);bHaveSpectrum=true;BirthFrames.clear();bHaveCurrent=false;}
    bReady=true;return true;
}

bool ATruthOceanBreakers::Update(double TimeS,const FVector& CameraWorldCm,const FVector& CameraRight,const FVector& CameraUp,double ShutterBinS,const TFunction<bool(double,double)>& WaterMask){
    if(!bReady||!Finite(TimeS,0,86400)||!Finite(ShutterBinS,0,.25)||CameraWorldCm.ContainsNaN()||CameraRight.ContainsNaN()||CameraUp.ContainsNaN())return false;
    LastTimeS=TimeS;LastBinS=ShutterBinS;LastCameraM=FVector(CameraWorldCm.X,-CameraWorldCm.Y,CameraWorldCm.Z)*.01;Candidates=CrestBirths=Submerged=Ribbons=FrameBuilds=WaterRejected=0;bLastWaterMask=bool(WaterMask);
    if(!bEnabled||Amount==0)return true;if(!MaterialValid(SprayMaterial)||SprayMesh->GetMaterial(0)!=SprayMaterial)return false;
    if(FMath::Max(FMath::Abs(LastCameraM.X),FMath::Abs(LastCameraM.Y))+truthbreaker::RadiusM+80>50000)return false;
    if(Spectrum.realized_variance<1e-8){SprayMesh->ClearAllMeshSections();SprayMesh->SetVisibility(false);return true;}
    if(!bHaveCurrent||CurrentFrame.time!=TimeS){CurrentFrame=truthocean::surface_frame(Spectrum,TimeS);bHaveCurrent=true;++FrameBuilds;}
    const int64 Center=truthbreaker::bucket(TimeS);for(auto It=BirthFrames.begin();It!=BirthFrames.end();)if(It->first<Center-truthbreaker::AgeBuckets+1||It->first>Center)It=BirthFrames.erase(It);else ++It;
    const double Angle=(270-Config.wind_from_deg)*UE_DOUBLE_PI/180;const FVector Wind(FMath::Cos(Angle),FMath::Sin(Angle),0),Across(-Wind.Y,Wind.X,0);
    const double RMS=FMath::Sqrt(Spectrum.realized_variance),SlopeRMS=FMath::Sqrt(Spectrum.expected_slope_variance),Hs=4*RMS,Step=FMath::Clamp(Hs*.18,1.,3.);
    const int64 CX=int64(FMath::FloorToDouble(LastCameraM.X/truthbreaker::CellM)),CY=int64(FMath::FloorToDouble(LastCameraM.Y/truthbreaker::CellM));
    constexpr int Extent=19;TArray<FCrest> Crests;
    for(int K=0;K<truthbreaker::AgeBuckets;++K){const int64 Birth=Center-K;auto Found=BirthFrames.find(Birth);if(Found==BirthFrames.end()){Found=BirthFrames.emplace(Birth,truthocean::surface_frame(Spectrum,double(Birth)*truthbreaker::BucketS)).first;++FrameBuilds;}
        const auto& Frame=Found->second;const double Age=TimeS-double(Birth)*truthbreaker::BucketS;if(Age<0||Age>=truthbreaker::LifetimeS)continue;
        for(int Y=-Extent;Y<=Extent;++Y)for(int X=-Extent;X<=Extent;++X){const uint64 Key=truthbreaker::key(CX+X,CY+Y,Birth,Config.seed);double East=truthbreaker::site(CX+X,Key^1),North=truthbreaker::site(CY+Y,Key^2);
            if(FMath::Square(East-LastCameraM.X)+FMath::Square(North-LastCameraM.Y)>FMath::Square(truthbreaker::RadiusM))continue;++Candidates;
            if(WaterMask&&!WaterMask(East,North)){++WaterRejected;continue;}
            auto Value=truthocean::sample_surface(Frame,East,North);auto Before=truthocean::sample_surface(Frame,East-Wind.X*Step,North-Wind.Y*Step),After=truthocean::sample_surface(Frame,East+Wind.X*Step,North+Wind.Y*Step);
            const double Offset=truthbreaker::snap_offset(Value[1]*Wind.X+Value[2]*Wind.Y,Value[0],Before[0],After[0],Step);East+=Wind.X*Offset;North+=Wind.Y*Offset;
            if(WaterMask&&!WaterMask(East,North)){++WaterRejected;continue;}
            Value=truthocean::sample_surface(Frame,East,North);Before=truthocean::sample_surface(Frame,East-Wind.X*Step,North-Wind.Y*Step);After=truthocean::sample_surface(Frame,East+Wind.X*Step,North+Wind.Y*Step);
            const double Weight=truthbreaker::crest_weight(Value[0],RMS,Before[0],After[0],Step,SlopeRMS);
            if(Weight<=.04||truthbreaker::unit(Key^3)>FMath::Min(1.,Weight*Amount*1.5))continue;
            FCrest Item;Item.Position=FVector(East,North,Value[0]+WaterM);Item.Age=Age;Item.Weight=Weight;Item.Key=Key;Item.Priority=FMath::Square(East-LastCameraM.X)+FMath::Square(North-LastCameraM.Y)+truthbreaker::unit(Key^4)*225;Crests.Add(Item);}
    }
    CrestBirths=Crests.Num();Crests.Sort([](const FCrest& A,const FCrest& B){return A.Priority==B.Priority?A.Key<B.Key:A.Priority<B.Priority;});FSeaSprayGeometry Geometry;
    for(const auto& Crest:Crests){if(Ribbons>=truthbreaker::MaxRibbons)break;
        const double Launch=FMath::Clamp(1.1+Hs*.26,1.2,6.)*(.8+.4*truthbreaker::unit(Crest.Key^5));const auto Flight=truthbreaker::flight(Crest.Age,Config.wind_u10_mps,Launch);
        const FVector CenterM=Crest.Position+Wind*Flight.drift+FVector(0,0,Flight.up);const double Height=FMath::Clamp(.30+Hs*.16,.35,3.)*(.45+.55*truthbreaker::envelope(Crest.Age));
        const double Width=FMath::Clamp(3.+Hs*.8,4.,15.)*(.7+.6*truthbreaker::unit(Crest.Key^6));
        for(int Fragment=0;Fragment<2&&Ribbons<truthbreaker::MaxRibbons;++Fragment){const uint64 Key=truthbreaker::hash(Crest.Key^uint64(Fragment+30));const double Offset=(Fragment==0?-.27:.27)*Width,Half=Width*(.20+.045*truthbreaker::unit(Key^1));
            FVector A=CenterM+Across*(Offset-Half),B=CenterM+Across*(Offset+Half);FVector C=A+FVector(0,0,Height*(.55+.6*truthbreaker::unit(Key^2)))+Wind*(Height*.35),D=B+FVector(0,0,Height*(.55+.6*truthbreaker::unit(Key^3)))+Wind*(Height*.35);
            if(WaterMask&&(!WaterMask(A.X,A.Y)||!WaterMask(B.X,B.Y)||!WaterMask(C.X,C.Y)||!WaterMask(D.X,D.Y)||!WaterMask(CenterM.X,CenterM.Y))){++WaterRejected;continue;}
            auto Floor=[&](const FVector& P){return WaterM+truthocean::sample_surface(CurrentFrame,P.X,P.Y)[0]+.04;};
            const double FA=Floor(A),FB=Floor(B),FC=Floor(C),FD=Floor(D);
            if(C.Z<=FC||D.Z<=FD){++Submerged;continue;}A.Z=FMath::Max(A.Z,FA);B.Z=FMath::Max(B.Z,FB);C.Z=FMath::Max(C.Z,FC);D.Z=FMath::Max(D.Z,FD);
            if(A.Z>=C.Z||B.Z>=D.Z){++Submerged;continue;}
            const double Distance=FVector2D(CenterM.X-LastCameraM.X,CenterM.Y-LastCameraM.Y).Size();const double Fade=FMath::Clamp((truthbreaker::RadiusM-Distance)/35.,0.,1.);
            const double Alpha=FMath::Clamp(Amount*Crest.Weight*truthbreaker::envelope(Crest.Age)*Fade*.9,0.,.95);if(Alpha<=.015)continue;
            Geometry.Curtain(World(A),World(B),World(C),World(D),FLinearColor(.86f,.89f,.91f,float(Alpha)));++Ribbons;
        }
    }
    Geometry.Upload(SprayMesh);SprayMesh->SetVisibility(Ribbons>0);return true;
}

TSharedPtr<FJsonObject> ATruthOceanBreakers::Describe() const {
    auto Out=MakeShared<FJsonObject>();Out->SetNumberField(TEXT("version"),1);Out->SetStringField(TEXT("model"),TEXT("truthtracks_birth_field_crest_curtains_v1"));Out->SetBoolField(TEXT("enabled"),bEnabled);Out->SetBoolField(TEXT("ready"),bReady);Out->SetNumberField(TEXT("strength"),Amount);
    Out->SetNumberField(TEXT("time_s"),LastTimeS);Out->SetNumberField(TEXT("sample_bin_s"),LastBinS);Out->SetNumberField(TEXT("water_local_m"),WaterM);Out->SetNumberField(TEXT("grid"),Config.grid);Out->SetNumberField(TEXT("seed"),Config.seed);Out->SetNumberField(TEXT("wind_u10_mps"),Config.wind_u10_mps);Out->SetNumberField(TEXT("wind_from_deg"),Config.wind_from_deg);Out->SetNumberField(TEXT("fetch_m"),Config.fetch_m);
    TArray<TSharedPtr<FJsonValue>> Lengths;for(double L:Config.lengths_m)Lengths.Add(MakeShared<FJsonValueNumber>(L));Out->SetArrayField(TEXT("lengths_m"),Lengths);
    Out->SetNumberField(TEXT("realized_mode_energy_hs_m"),bHaveSpectrum?4*FMath::Sqrt(Spectrum.realized_variance):0);Out->SetNumberField(TEXT("radius_m"),truthbreaker::RadiusM);Out->SetNumberField(TEXT("lattice_cell_m"),truthbreaker::CellM);Out->SetNumberField(TEXT("birth_bucket_s"),truthbreaker::BucketS);Out->SetNumberField(TEXT("lifetime_s"),truthbreaker::LifetimeS);Out->SetNumberField(TEXT("maximum_ribbons"),truthbreaker::MaxRibbons);
    Out->SetNumberField(TEXT("candidates"),Candidates);Out->SetNumberField(TEXT("crest_births"),CrestBirths);Out->SetNumberField(TEXT("submerged_fragments_rejected"),Submerged);Out->SetNumberField(TEXT("ribbons"),Ribbons);Out->SetNumberField(TEXT("cached_birth_frames"),double(BirthFrames.size()));Out->SetNumberField(TEXT("cpu_frames_built_last_update"),FrameBuilds);
    Out->SetBoolField(TEXT("water_mask_applied"),bLastWaterMask);Out->SetNumberField(TEXT("water_mask_rejections"),WaterRejected);
    Out->SetArrayField(TEXT("camera_enu_m"),{MakeShared<FJsonValueNumber>(LastCameraM.X),MakeShared<FJsonValueNumber>(LastCameraM.Y),MakeShared<FJsonValueNumber>(LastCameraM.Z)});
    Out->SetBoolField(TEXT("material_readback_valid"),!bEnabled||Amount==0||(MaterialValid(SprayMaterial)&&SprayMesh->GetMaterial(0)==SprayMaterial));Out->SetStringField(TEXT("material"),SprayMaterial?SprayMaterial->GetPathName():FString());Out->SetObjectField(TEXT("geometry"),GeometryProof(SprayMesh));if(AssetsProof)Out->SetObjectField(TEXT("assets"),AssetsProof);
    Out->SetStringField(TEXT("clock"),TEXT("Absolute shutter sample centre. Fixed .25s birth buckets including pre-start steady-state history; no Tick/accumulated phase. Geometry is not elongated over the whole video frame or sample bin."));
    Out->SetStringField(TEXT("scope"),TEXT("Original bounded optical whitecrest/spray curtains from elevated concave steep patches of the exact generated CPU spectral birth field; advected ballistic launch and current-field vertex clipping. Default-lit depth-tested sheets, not fluid volume. No field displacement modification, overturning crest solver, breaking/slamming forces, calibrated whitecap coverage or independent GPU field/geometry readback. Source field remains linear deep-water JONSWAP."));return Out;
}
