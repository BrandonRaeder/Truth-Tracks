// MIT. Inland water v4 (see TruthInlandWaterV4.h).
#include "TruthInlandWaterV4.h"
#include "TruthInlandWaterV3.h"
#include "ProceduralMeshComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "GameFramework/Actor.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformMisc.h"
#include "Math/Float16Color.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
const TCHAR* V4Prefix=TEXT("data/rasters/inland_water_v4/");
const TCHAR* V4MaterialPath=TEXT("/Game/Materials/InlandWaterV4/M_InlandWaterV4.M_InlandWaterV4");

struct FGrid {
    bool bValid=false;double West=0,North=0,Cell=1;int32 W=0,H=0;
    TArray<float> Level;   // water surface (m, ENU up), NaN = no water
    TArray<float> FetchM;  // upwind open-water distance (m) for the current wind
    TBitArray<> Standing;  // lake / pond / context lake (not a flowing river surface)
    TWeakObjectPtr<UTexture2D> Texture;
    bool Inside(double E,double N) const {return bValid&&E>=West&&E<West+W*Cell&&N<=North&&N>North-H*Cell;}
    int32 Index(double E,double N) const {
        const int32 I=FMath::Clamp(int32((E-West)/Cell),0,W-1),J=FMath::Clamp(int32((North-N)/Cell),0,H-1);return J*W+I;
    }
};
struct FSurface {TArray<FVector> V;TArray<int32> T;bool bContext=false,bStanding=true;};
struct FMaterialEntry {TWeakObjectPtr<UMaterialInstanceDynamic> Material;bool bContext=false;};
struct FState {
    TSharedPtr<FJsonObject> Layer;TMap<FString,TSharedPtr<FJsonObject>> SurfaceSpecs,Optics;
    TArray<FSurface> Pending;FGrid Core,Context;TArray<FMaterialEntry> Materials;
    double Wind=3,From=270;
    bool bCoreRect=false;double West=0,East=0,South=0,North=0;
};
FState State;

bool Enabled() {
    if(FParse::Param(FCommandLine::Get(),TEXT("TTInlandWaterV3Look")))return false;
    // Default on; TT_INLAND_WATER_V4=0 (or -TTInlandWaterV3Look) keeps M_InlandWater with the v2/v3 optics for comparisons.
    return FPlatformMisc::GetEnvironmentVariable(TEXT("TT_INLAND_WATER_V4"))!=TEXT("0");
}

bool V4Load(const TSharedPtr<FJsonObject>& Spec,int64 MaxBytes,TArray<uint8>& Bytes) {
    FString File,Hash;
    if(!Spec||!Spec->TryGetStringField(TEXT("file"),File)||!Spec->TryGetStringField(TEXT("sha256"),Hash)||Hash.Len()!=64)return false;
    if(!File.StartsWith(V4Prefix)||File.Contains(TEXT(".."))||File.Contains(TEXT("\\")))return false;
    const FString Path=FPaths::ProjectDir()/File;const int64 Size=IFileManager::Get().FileSize(*Path);
    if(Size<8||Size>MaxBytes||!FFileHelper::LoadFileToArray(Bytes,*Path))return false;
    uint8 Digest[SHA256_DIGEST_LENGTH];
    return SHA256(Bytes.GetData(),Bytes.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash;
}

void Rasterize(FGrid& G,const FSurface& S) {
    for(int32 K=0;K+2<S.T.Num();K+=3) {
        const FVector& A=S.V[S.T[K]];const FVector& B=S.V[S.T[K+1]];const FVector& C=S.V[S.T[K+2]];
        const double Den=(B.Y-C.Y)*(A.X-C.X)+(C.X-B.X)*(A.Y-C.Y);
        const int32 I0=FMath::Max(0,int32((FMath::Min3(A.X,B.X,C.X)-G.West)/G.Cell)),I1=FMath::Min(G.W-1,int32((FMath::Max3(A.X,B.X,C.X)-G.West)/G.Cell));
        const int32 J0=FMath::Max(0,int32((G.North-FMath::Max3(A.Y,B.Y,C.Y))/G.Cell)),J1=FMath::Min(G.H-1,int32((G.North-FMath::Min3(A.Y,B.Y,C.Y))/G.Cell));
        auto Put=[&](int32 Idx,float Z){float& L=G.Level[Idx];L=FMath::IsNaN(L)?Z:FMath::Max(L,Z);if(S.bStanding)G.Standing[Idx]=true;};
        if(FMath::Abs(Den)>1e-12)for(int32 J=J0;J<=J1;++J)for(int32 I=I0;I<=I1;++I) {
            const double X=G.West+(I+.5)*G.Cell,Y=G.North-(J+.5)*G.Cell;
            const double L1=((B.Y-C.Y)*(X-C.X)+(C.X-B.X)*(Y-C.Y))/Den,L2=((C.Y-A.Y)*(X-C.X)+(A.X-C.X)*(Y-C.Y))/Den,L3=1-L1-L2;
            if(L1>=-1e-6&&L2>=-1e-6&&L3>=-1e-6)Put(J*G.W+I,float(L1*A.Z+L2*B.Z+L3*C.Z));
        }
        // Thin channels narrower than a cell keep their vertices.
        for(const FVector* P:{&A,&B,&C})if(G.Inside(P->X,P->Y))Put(G.Index(P->X,P->Y),float(P->Z));
    }
}

bool BuildGrid(FGrid& G,bool bContext,double MinCell,double MaxCells) {
    G=FGrid();FBox2D Box(ForceInit);
    for(const auto& S:State.Pending)if(S.bContext==bContext)for(const FVector& P:S.V)Box+=FVector2D(P.X,P.Y);
    if(!Box.bIsValid)return false;
    const double Pad=4*MinCell,Area=(Box.GetSize().X+2*Pad)*(Box.GetSize().Y+2*Pad);
    G.Cell=FMath::Max(MinCell,FMath::Sqrt(Area/MaxCells));
    G.West=Box.Min.X-Pad;G.North=Box.Max.Y+Pad;
    G.W=FMath::Max(2,int32(FMath::CeilToDouble((Box.GetSize().X+2*Pad)/G.Cell)));G.H=FMath::Max(2,int32(FMath::CeilToDouble((Box.GetSize().Y+2*Pad)/G.Cell)));
    G.Level.Init(NAN,G.W*G.H);G.FetchM.Init(0.f,G.W*G.H);G.Standing.Init(false,G.W*G.H);
    for(const auto& S:State.Pending)if(S.bContext==bContext)Rasterize(G,S);
    G.bValid=true;return true;
}

float LevelAt(const FGrid& G,double E,double N){return G.Inside(E,N)?G.Level[G.Index(E,N)]:NAN;}
float FetchAt(const FGrid& G,double E,double N){return G.Inside(E,N)?G.FetchM[G.Index(E,N)]:0.f;}

// Upwind open-water distance by one ordered sweep along the wind (O(cells)): every cell takes the linearly
// interpolated fetch one column (or row) upwind plus the step length; land resets it to zero. Water continuing outside the
// grid takes Outside(e, n) (the context-ring field for the core grid, a large open fetch for the context grid).
template<typename FOutside>
void Sweep(FGrid& G,double TravelE,double TravelN,FOutside Outside) {
    const bool bColumns=FMath::Abs(TravelE)>=FMath::Abs(TravelN);
    const int32 Major=bColumns?G.W:G.H,Minor=bColumns?G.H:G.W;
    const double Along=bColumns?TravelE:-TravelN; // + = increasing column (east) / row (south) index downwind
    const double Step=G.Cell/FMath::Max(FMath::Abs(Along),1e-6);
    // Upwind point: one major index back, minor offset in index units.
    // Columns: rows grow southward, so one column upwind is TravelN/|TravelE| rows further south; rows: -TravelE/|TravelN| columns.
    const double Shift=bColumns?(TravelN/FMath::Abs(Along)):(-TravelE/FMath::Abs(Along));
    auto Cell=[&](int32 Ma,int32 Mi){return bColumns?Mi*G.W+Ma:Ma*G.W+Mi;};
    auto Center=[&](int32 Ma,int32 Mi,double& E,double& N){const int32 I=bColumns?Ma:Mi,J=bColumns?Mi:Ma;E=G.West+(I+.5)*G.Cell;N=G.North-(J+.5)*G.Cell;};
    for(int32 K=0;K<Major;++K) {
        const int32 Ma=Along>=0?K:Major-1-K,Prev=Along>=0?Ma-1:Ma+1;
        for(int32 Mi=0;Mi<Minor;++Mi) {
            const int32 Idx=Cell(Ma,Mi);double E,N;Center(Ma,Mi,E,N);
            if(FMath::IsNaN(G.Level[Idx])){G.FetchM[Idx]=Outside(E,N,true);continue;}
            const double Up=Mi+Shift;double Value;
            if(Prev<0||Prev>=Major||Up<0||Up>Minor-1)Value=Outside(E-TravelE*Step,N-TravelN*Step,false);
            else {const int32 Lo=FMath::FloorToInt32(Up),Hi=FMath::Min(Lo+1,Minor-1);const double F=Up-Lo;Value=G.FetchM[Cell(Prev,Lo)]*(1-F)+G.FetchM[Cell(Prev,Hi)]*F;}
            G.FetchM[Idx]=float(Value+Step);
        }
    }
}

UTexture2D* MakeTexture(const FGrid& G) {
    UTexture2D* T=UTexture2D::CreateTransient(G.W,G.H,PF_FloatRGBA);if(!T)return nullptr;
    T->SRGB=false;T->CompressionSettings=TC_HDR;T->Filter=TF_Bilinear;T->AddressX=TA_Clamp;T->AddressY=TA_Clamp;
    TArray<FFloat16Color> Pixels;Pixels.SetNumUninitialized(G.W*G.H);
    for(int32 I=0;I<Pixels.Num();++I){FFloat16Color C;C.R=FFloat16(FMath::Min(G.FetchM[I],60000.f));C.G=FFloat16(FMath::IsNaN(G.Level[I])?0.f:1.f);C.B=FFloat16(0.f);C.A=FFloat16(1.f);Pixels[I]=C;}
    FTexture2DMipMap& Mip=T->GetPlatformData()->Mips[0];void* Data=Mip.BulkData.Lock(LOCK_READ_WRITE);
    FMemory::Memcpy(Data,Pixels.GetData(),Pixels.Num()*sizeof(FFloat16Color));Mip.BulkData.Unlock();T->UpdateResource();return T;
}

void SetOptics(UMaterialInstanceDynamic* Material,const TSharedPtr<FJsonObject>& O) {
    const TArray<TSharedPtr<FJsonValue>>*S=nullptr,*A=nullptr;double G=0;
    if(!O||!O->TryGetArrayField(TEXT("scattering_per_m"),S)||!O->TryGetArrayField(TEXT("absorption_per_m"),A)||S->Num()!=3||A->Num()!=3)return;
    O->TryGetNumberField(TEXT("phase_g"),G);
    Material->SetVectorParameterValue(TEXT("ScatteringPerCm"),FLinearColor((*S)[0]->AsNumber()/100,(*S)[1]->AsNumber()/100,(*S)[2]->AsNumber()/100));
    Material->SetVectorParameterValue(TEXT("AbsorptionPerCm"),FLinearColor((*A)[0]->AsNumber()/100,(*A)[1]->AsNumber()/100,(*A)[2]->AsNumber()/100));
    Material->SetScalarParameterValue(TEXT("PhaseG"),float(FMath::Clamp(G,-.9,.9)));
    const TArray<TSharedPtr<FJsonValue>>* Foam=nullptr;
    if(O->TryGetArrayField(TEXT("foam_rgb"),Foam)&&Foam->Num()==3)Material->SetVectorParameterValue(TEXT("FoamTint"),FLinearColor((*Foam)[0]->AsNumber(),(*Foam)[1]->AsNumber(),(*Foam)[2]->AsNumber()));
}

// Wet sediment on the shaped v3 bed under shallow water: the bank sub-grid carries the land surface classes (grass,
// forest floor) below the waterline, which reads as lawn through clear water. An opaque overlay 2 cm above the bed where
// the water is 3 cm..2.5 m deep (deeper beds are hidden by the water column) gives a neutral wet-sediment albedo.
void BuildBedSediment(AActor* Owner,USceneComponent* Parent,TArray<TObjectPtr<UActorComponent>>& Components) {
    const FGrid& G=State.Core;if(!G.bValid)return;
    auto* Base=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_TruthSurface.M_TruthSurface"));if(!Base)return;
    const double Step=1.;const int32 W=FMath::CeilToInt32(G.W*G.Cell/Step)+1,H=FMath::CeilToInt32(G.H*G.Cell/Step)+1;
    TArray<float> Z;Z.Init(NAN,W*H);TArray<float> Lv;Lv.Init(NAN,W*H);
    for(int32 J=0;J<H;++J)for(int32 I=0;I<W;++I) {
        const double E=G.West+I*Step,N=G.North-J*Step;const float L=LevelAt(G,E,N);if(FMath::IsNaN(L))continue;
        const double Bed=truthinland3::Height(E*100,-N*100,NAN);if(!FMath::IsFinite(Bed))continue;
        Z[J*W+I]=float(Bed/100);Lv[J*W+I]=L;
    }
    TArray<FVector> V,Nn;TArray<int32> T,Index;Index.Init(-1,W*H);TArray<FVector2D> UV;TArray<FColor> C;TArray<FProcMeshTangent> Tan;
    auto Vertex=[&](int32 K){if(Index[K]<0){Index[K]=V.Num();const int32 I=K%W,J=K/W;V.Add(FVector((G.West+I*Step)*100,-(G.North-J*Step)*100,Z[K]*100+2));
        Nn.Add(FVector::UpVector);UV.Add(FVector2D((G.West+I*Step)/4,-(G.North-J*Step)/4));C.Add(FColor::White);Tan.Add(FProcMeshTangent(1,0,0));}return Index[K];};
    for(int32 J=0;J+1<H;++J)for(int32 I=0;I+1<W;++I) {
        const int32 K[4]={J*W+I,J*W+I+1,(J+1)*W+I,(J+1)*W+I+1};bool Ok=true;
        for(int32 Q:K){const double D=double(Lv[Q])-double(Z[Q]);Ok&=FMath::IsFinite(D)&&D>.05&&D<2.5;}
        if(!Ok)continue;
        const int32 A=Vertex(K[0]),B=Vertex(K[1]),Cc=Vertex(K[2]),D=Vertex(K[3]);T.Append({A,Cc,B,B,Cc,D});
    }
    if(T.IsEmpty())return;
    auto* Mesh=NewObject<UProceduralMeshComponent>(Owner);Mesh->SetupAttachment(Parent);Mesh->RegisterComponent();
    Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);Mesh->SetCastShadow(false);
    Mesh->CreateMeshSection(0,V,T,Nn,UV,C,Tan,false);
    auto* Material=UMaterialInstanceDynamic::Create(Base,Owner);Material->SetVectorParameterValue(TEXT("BaseColor"),FLinearColor(.075f,.068f,.052f));
    Mesh->SetMaterial(0,Material);Components.Add(Mesh);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER_V4_BED_SEDIMENT vertices=%d triangles=%d"),V.Num(),T.Num()/3);
}

void BuildReeds(AActor* Owner,USceneComponent* Parent,TArray<TObjectPtr<UActorComponent>>& Components) {
    const TSharedPtr<FJsonObject>* Reeds=nullptr;int64 Total=0;
    if(!State.Layer||!State.Layer->TryGetObjectField(TEXT("reeds"),Reeds))return;
    for(const auto& Value:(*Reeds)->GetArrayField(TEXT("groups"))) {
        const auto Group=Value->AsObject();TArray<uint8> Bytes;FString MeshPath;
        if(!Group||!Group->TryGetStringField(TEXT("mesh"),MeshPath)||!V4Load(Group,64ll*1024*1024,Bytes)||Bytes.Num()%32){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V4_INVALID reeds"));continue;}
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*MeshPath);if(!Mesh){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INLAND_WATER_V4_REED_MESH_MISSING %s"),*MeshPath);continue;}
        const float* F=reinterpret_cast<const float*>(Bytes.GetData());const int32 Count=Bytes.Num()/32;double Cull=260;Group->TryGetNumberField(TEXT("cull_m"),Cull);
        auto* Component=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);Component->SetStaticMesh(Mesh);Component->SetMobility(EComponentMobility::Static);
        Component->SetupAttachment(Parent);Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);Component->SetCastShadow(true);
        Component->InstanceStartCullDistance=int32(Cull*80);Component->InstanceEndCullDistance=int32(Cull*100);
        Component->bAutoRebuildTreeOnInstanceChanges=false;Component->RegisterComponent();Components.Add(Component);
        TArray<FTransform> Transforms;TArray<float> Custom;Transforms.Reserve(Count);Custom.Reserve(Count*3);
        for(int32 I=0;I<Count;++I){const float* R=F+8*I;bool Ok=true;for(int32 K=0;K<8;++K)Ok&=FMath::IsFinite(R[K]);if(!Ok)continue;
            Transforms.Emplace(FRotator(0,R[3],0),FVector(R[0]*100.,-R[1]*100.,R[2]*100.-4),FVector(FMath::Clamp(R[4],.2f,3.f)));Custom.Append({R[5],R[6],R[7]});}
        Component->SetNumCustomDataFloats(3);Component->AddInstances(Transforms,false,false,false);
        if(Transforms.Num())static_cast<UInstancedStaticMeshComponent*>(Component)->SetCustomData(0,Transforms.Num()-1,Custom,false);
        Component->bAutoRebuildTreeOnInstanceChanges=true;Component->BuildTreeIfOutdated(false,true);Total+=Transforms.Num();
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER_V4_REEDS instances=%lld"),Total);
}
}

namespace truthinland4 {
UMaterialInterface* Template() {
    if(!Enabled())return nullptr;
    auto* Material=LoadObject<UMaterialInterface>(nullptr,V4MaterialPath);
    if(!Material)UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INLAND_WATER_V4_MATERIAL_MISSING"));
    return Material;
}

void Begin(const TSharedPtr<FJsonObject>& Scene) {
    State=FState();const TSharedPtr<FJsonObject>* Layer=nullptr;double Version=0;
    const TSharedPtr<FJsonObject>* Terrain=nullptr;
    if(Scene&&Scene->TryGetObjectField(TEXT("terrain"),Terrain)&&(*Terrain)->TryGetNumberField(TEXT("west_m"),State.West)&&(*Terrain)->TryGetNumberField(TEXT("east_m"),State.East)&&
       (*Terrain)->TryGetNumberField(TEXT("south_m"),State.South)&&(*Terrain)->TryGetNumberField(TEXT("north_m"),State.North))State.bCoreRect=State.East>State.West&&State.North>State.South;
    if(!Scene||!Scene->TryGetObjectField(TEXT("inland_water_v4"),Layer))return;
    if(!(*Layer)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V4_INVALID schema"));return;}
    State.Layer=*Layer;
    const TArray<TSharedPtr<FJsonValue>>* Items=nullptr;
    if(State.Layer->TryGetArrayField(TEXT("surfaces"),Items))for(const auto& Value:*Items){const auto O=Value->AsObject();FString Id;if(O&&O->TryGetStringField(TEXT("id"),Id))State.SurfaceSpecs.Add(Id,O);}
    const TSharedPtr<FJsonObject>* Optics=nullptr;
    if(State.Layer->TryGetObjectField(TEXT("optics"),Optics))for(const auto& Pair:(*Optics)->Values)if(Pair.Value->Type==EJson::Object)State.Optics.Add(FString(Pair.Key),TSharedPtr<FJsonObject>(Pair.Value->AsObject()));
}

float SeamFade(double East,double North,float Fade) {
    if(!State.bCoreRect)return Fade;
    const double D=FMath::Min(FMath::Min(FMath::Abs(East-State.West),FMath::Abs(East-State.East)),FMath::Min(FMath::Abs(North-State.South),FMath::Abs(North-State.North)));
    return FMath::Max(Fade,float(FMath::Clamp(1.-D/4.,0.,1.)));
}

void AddSurface(const TArray<FVector>& EnuVertices,const TArray<int32>& Triangles,bool bContext,bool bStanding) {
    if(EnuVertices.IsEmpty()||Triangles.Num()<3)return;
    FSurface S;S.V=EnuVertices;S.T=Triangles;S.bContext=bContext;S.bStanding=bStanding;State.Pending.Add(MoveTemp(S));
}

bool SurfaceFlow(const FString& SurfaceId,const FString& MeshSha256,int32 VertexCount,TArray<FVector2D>& UV1,TArray<FVector2D>& UV2) {
    UV1.Init(FVector2D::ZeroVector,VertexCount);UV2.Init(FVector2D::ZeroVector,VertexCount);
    const TSharedPtr<FJsonObject>* Spec=State.SurfaceSpecs.Find(SurfaceId);const TSharedPtr<FJsonObject>* Flow=nullptr;FString Bound;
    if(!Spec||!(*Spec)->TryGetObjectField(TEXT("flow"),Flow))return false;
    if(!(*Spec)->TryGetStringField(TEXT("v3_mesh_sha256"),Bound)||Bound!=MeshSha256){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V4_INVALID stale flow %s"),*SurfaceId);return false;}
    TArray<uint8> Bytes;
    if(!V4Load(*Flow,64ll*1024*1024,Bytes)||Bytes.Num()!=VertexCount*16){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V4_INVALID flow %s"),*SurfaceId);return false;}
    const float* F=reinterpret_cast<const float*>(Bytes.GetData());
    for(int32 I=0;I<VertexCount;++I) {
        const float* R=F+4*I;if(!FMath::IsFinite(R[0])||!FMath::IsFinite(R[1])||!FMath::IsFinite(R[2])||!FMath::IsFinite(R[3]))continue;
        // UE frame: X east, Y south.
        UV1[I]=FVector2D(FMath::Clamp(R[0],-6.f,6.f),-FMath::Clamp(R[1],-6.f,6.f));UV2[I]=FVector2D(FMath::Clamp(R[2],0.f,1.f),FMath::Clamp(R[3],0.f,30.f));
    }
    return true;
}

void Register(UMaterialInstanceDynamic* Material,const FString& Id,bool bContext) {
    if(!Material)return;
    if(Enabled())if(const auto* O=State.Optics.Find(Id))SetOptics(Material,*O); // v4 optics belong to the v4 look
    if(Enabled()&&bContext) {
        // Context-ring lakes float 0.3 m over the land lattice (its photo of the lake): no bathymetry, so the column is
        // made optically deep (same single-scatter albedo, x12 extinction) instead of showing the photo as a shallow bed.
        FLinearColor S,A;
        if(Material->GetVectorParameterValue(FMaterialParameterInfo(TEXT("ScatteringPerCm")),S)&&Material->GetVectorParameterValue(FMaterialParameterInfo(TEXT("AbsorptionPerCm")),A)) {
            Material->SetVectorParameterValue(TEXT("ScatteringPerCm"),S*12.f);Material->SetVectorParameterValue(TEXT("AbsorptionPerCm"),A*12.f);
        }
    }
    State.Materials.Add({Material,bContext});
}

void Finish(AActor* Owner,USceneComponent* Parent,TArray<TObjectPtr<UActorComponent>>& Components,double WindMps,double WindFromDeg,bool bBedSediment) {
    const double Start=FPlatformTime::Seconds();
    BuildGrid(State.Context,true,15.,1.5e6);BuildGrid(State.Core,false,2.,2.5e6);
    State.Pending.Empty();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER_V4_GRIDS core=%dx%d@%.2fm context=%dx%d@%.2fm ms=%.1f"),State.Core.W,State.Core.H,State.Core.Cell,
           State.Context.W,State.Context.H,State.Context.Cell,(FPlatformTime::Seconds()-Start)*1000);
    BuildReeds(Owner,Parent,Components);
    // Its quads are kept only where all four corners are 5 cm..2.5 m deep: a 1 m staircase edge with the dry bank showing pale
    // between it and the waterline. GroundClassV3 gives the bed a wet-sediment colour along the smooth mapped shoreline instead.
    if(bBedSediment)BuildBedSediment(Owner,Parent,Components);
    State.Wind=WindMps;State.From=WindFromDeg; // the caller applies the wind (ApplyLakeWind -> ApplyWind)
}

void ApplyWind(double WindMps,double WindFromDeg) {
    State.Wind=WindMps;State.From=WindFromDeg;
    const double A=FMath::DegreesToRadians(WindFromDeg);const double TE=-FMath::Sin(A),TN=-FMath::Cos(A); // travel direction
    constexpr double OpenFetchM=1500.;
    if(State.Context.bValid)Sweep(State.Context,TE,TN,[&](double,double,bool bLand){return bLand?0.:OpenFetchM;});
    if(State.Core.bValid)Sweep(State.Core,TE,TN,[&](double E,double N,bool bLand)->double{
        // Land in the core grid that is context-ring water (a lake continuing past the core edge) keeps its fetch.
        if(State.Context.Inside(E,N)&&!FMath::IsNaN(LevelAt(State.Context,E,N)))return FetchAt(State.Context,E,N);
        return bLand?0.:OpenFetchM*.2;
    });
    const bool bMaterial=Enabled();UTexture2D* CoreTexture=nullptr;UTexture2D* ContextTexture=nullptr;
    if(bMaterial&&State.Core.bValid){CoreTexture=MakeTexture(State.Core);State.Core.Texture=CoreTexture;}
    if(bMaterial&&State.Context.bValid){ContextTexture=MakeTexture(State.Context);State.Context.Texture=ContextTexture;}
    const FLinearColor Wind(float(TE),float(-TN),float(WindMps),0);
    for(const auto& Entry:State.Materials)if(auto* M=Entry.Material.Get()) {
        M->SetVectorParameterValue(TEXT("WindVector"),Wind);
        const FGrid& G=Entry.bContext?State.Context:State.Core;UTexture2D* T=Entry.bContext?ContextTexture:CoreTexture;
        if(T&&G.bValid) {
            M->SetTextureParameterValue(TEXT("FetchTexture"),T);
            M->SetVectorParameterValue(TEXT("FetchRect"),FLinearColor(float(G.West),float(-G.North),float(1./(G.W*G.Cell)),float(1./(G.H*G.Cell))));
        }
    }
    double Max=0;for(float F:State.Core.FetchM)Max=FMath::Max(Max,double(F));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER_V4_WIND wind=%.2f from=%.1f materials=%d core_max_fetch_m=%.1f material_v4=%d"),WindMps,WindFromDeg,State.Materials.Num(),Max,bMaterial?1:0);
}

bool Submerged(double XCm,double YCm,double GroundCm) {
    const double E=XCm/100,N=-YCm/100,Z=GroundCm/100;
    for(const FGrid* G:{&State.Core,&State.Context}) {
        const float L=LevelAt(*G,E,N);
        if(!FMath::IsNaN(L))return Z<double(L)-.05;
    }
    return false;
}

int32 DropTrianglesOnWater(const TArray<FVector>& V,TArray<int32>& Triangles,double ClearanceM) {
    if(!State.Core.bValid&&!State.Context.bValid)return 0;
    TArray<int32> Kept;Kept.Reserve(Triangles.Num());int32 Dropped=0;
    for(int32 I=0;I+2<Triangles.Num();I+=3) {
        const FVector C=(V[Triangles[I]]+V[Triangles[I+1]]+V[Triangles[I+2]])/3;const double E=C.X/100,N=-C.Y/100;
        // Standing water only: a road crossing a stream / river surface (culvert, ford, low bridge) stays intact.
        float L=NAN;
        for(const FGrid* G:{&State.Core,&State.Context})if(FMath::IsNaN(L)&&G->Inside(E,N)){const int32 Idx=G->Index(E,N);if(G->Standing[Idx])L=G->Level[Idx];}
        if(!FMath::IsNaN(L)&&C.Z/100<double(L)+ClearanceM){++Dropped;continue;}
        Kept.Append({Triangles[I],Triangles[I+1],Triangles[I+2]});
    }
    if(Dropped)Triangles=MoveTemp(Kept);
    return Dropped;
}
}
