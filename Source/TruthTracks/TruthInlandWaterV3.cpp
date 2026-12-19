// MIT. Inland water v3: shaped banks, sloped rivers, context lakes, shore sedge (see TruthInlandWaterV3.h).
#include "TruthInlandWaterV3.h"
#include "TruthInlandWaterV4.h"
#include "AdaptiveLakeMesh.h"
#include "LakeWaves.h"
#include "TruthLakeMeshComponent.h"
#include "ContextMesh.h"
#include "TruthTerrainData.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "GameFramework/Actor.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
const FName V3WaterTag(TEXT("TTInlandWaterV3"));
const TCHAR* V3Prefix=TEXT("data/rasters/inland_water_v3/");

struct FBankState {
    bool bValid=false;int32 Width=0,Height=0,N=0;double West=0,East=0,North=0,South=0;
    TMap<int32,TArray<float>> Patches; // quad -> (N+1)^2 heights (m), row 0 north
};
FBankState Banks;

bool V3Load(const TSharedPtr<FJsonObject>& Spec,int64 MaxBytes,TArray<uint8>& Bytes) {
    FString File,Hash;
    if(!Spec||!Spec->TryGetStringField(TEXT("file"),File)||!Spec->TryGetStringField(TEXT("sha256"),Hash)||Hash.Len()!=64)return false;
    if(!File.StartsWith(V3Prefix)||File.Contains(TEXT(".."))||File.Contains(TEXT("\\")))return false;
    const FString Path=FPaths::ProjectDir()/File;const int64 Size=IFileManager::Get().FileSize(*Path);
    if(Size<16||Size>MaxBytes||!FFileHelper::LoadFileToArray(Bytes,*Path))return false;
    uint8 Digest[SHA256_DIGEST_LENGTH];
    return SHA256(Bytes.GetData(),Bytes.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash;
}

bool V3Layer(const TSharedPtr<FJsonObject>& Scene,TSharedPtr<FJsonObject>& Out) {
    const TSharedPtr<FJsonObject>* Layer=nullptr;double Version=0;
    if(!Scene||!Scene->TryGetObjectField(TEXT("inland_water_v3"),Layer))return false;
    if(!(*Layer)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V3_INVALID schema"));return false;}
    // The layer is bound to the rendered terrain heights (overrides applied): stale after any terrain change.
    FString Expected;
    if(!Scene->HasTypedField<EJson::Object>(TEXT("terrain"))||!(*Layer)->TryGetStringField(TEXT("source_terrain_sha256"),Expected))return false;
    const auto Rendered=TruthRenderTerrain(Scene);
    const auto& Z=Rendered->GetArrayField(TEXT("heights_m"));TArray<double> Values;Values.Reserve(Z.Num());
    for(const auto& Value:Z)Values.Add(Value->AsNumber());
    uint8 Digest[SHA256_DIGEST_LENGTH];
    if(!SHA256(reinterpret_cast<const uint8*>(Values.GetData()),Values.Num()*sizeof(double),Digest)||BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()!=Expected) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V3_INVALID stale: terrain heights changed since prepare_inland_water_v3"));return false;
    }
    Out=*Layer;return true;
}

bool LoadTtc1(const TSharedPtr<FJsonObject>& Spec,truthcontext::Mesh& Mesh) {
    TArray<uint8> Bytes;std::string Error;
    return V3Load(Spec,64ll*1024*1024,Bytes)&&Mesh.load(Bytes.GetData(),Bytes.Num(),Error);
}

double Fetch(const truthlake::Mesh& Mesh,double FromDeg) {
    // Mean upwind distance to the mesh boundary over 128 area-weighted samples (ATruthSimulation::ApplyLakeWind rule).
    TMap<uint64,int32> Counts;TArray<double> Areas;double Total=0;
    auto Cross=[](FVector2D A,FVector2D B){return A.X*B.Y-A.Y*B.X;};
    auto P2=[&](uint32 I){return FVector2D(Mesh.vertices[I].x,Mesh.vertices[I].y);};
    for(const auto& F:Mesh.faces) {
        Total+=FMath::Abs(Cross(P2(F.b)-P2(F.a),P2(F.c)-P2(F.a)))*.5;Areas.Add(Total);
        const uint32 Ids[3]={F.a,F.b,F.c};
        for(int J=0;J<3;++J){const uint32 A=FMath::Min(Ids[J],Ids[(J+1)%3]),B=FMath::Max(Ids[J],Ids[(J+1)%3]);++Counts.FindOrAdd((uint64(A)<<32)|B);}
    }
    if(Total<=0)return .01;
    TArray<uint64> Boundary;for(const auto& Pair:Counts)if(Pair.Value==1)Boundary.Add(Pair.Key);
    const double Angle=FMath::DegreesToRadians(FromDeg);const FVector2D Up(std::sin(Angle),std::cos(Angle));
    double Sum=0;int32 Hits=0,Tri=0;
    for(int32 S=0;S<128;++S) {
        const double A=Total*(S+.5)/128.;while(Tri+1<Areas.Num()&&Areas[Tri]<A)++Tri;
        const auto& F=Mesh.faces[Tri];const FVector2D P=(P2(F.a)+P2(F.b)+P2(F.c))/3.;double Closest=DBL_MAX;
        for(uint64 Edge:Boundary) {
            const FVector2D EA=P2(uint32(Edge>>32)),EB=P2(uint32(Edge)),D=EB-EA;const double Den=Cross(Up,D);if(FMath::Abs(Den)<1e-10)continue;
            const double T=Cross(EA-P,D)/Den,U=Cross(EA-P,Up)/Den;if(T>=0&&U>=-1e-9&&U<=1+1e-9)Closest=FMath::Min(Closest,T);
        }
        if(Closest<DBL_MAX){Sum+=Closest;++Hits;}
    }
    return Hits?FMath::Max(.01,Sum/Hits):.01;
}

struct FWaterBody {TWeakObjectPtr<UMaterialInstanceDynamic> Material;truthlake::Mesh Mesh;bool bRiver=false;};
TArray<FWaterBody> Bodies;

// Rivers / streams carry no wind swell: the lake spectrum (fetch measured along a whole stream network, up to ~700 m) laid
// regular swell crests across 2-12 m channels as bright bands. Flow ripples, riffle roughness and whitewater stay (material).
void SetWaves(UMaterialInstanceDynamic* Material,const truthlake::Mesh& Mesh,double Wind,double From,bool bRiver=false) {
    const double BodyFetch=Fetch(Mesh,From);Material->SetScalarParameterValue(TEXT("BodyFetchM"),BodyFetch);
    const auto Spectrum=truthlake::spectrum(Wind,BodyFetch,From);
    for(int I=0;I<truthlake::Count;++I) {
        const auto& M=Spectrum.modes[I];
        Material->SetVectorParameterValue(*FString::Printf(TEXT("Wave%d"),I),FLinearColor(M.kx,-M.ky,M.omega,M.phase));
        Material->SetVectorParameterValue(*FString::Printf(TEXT("WaveAmplitude%d"),I),bRiver?FLinearColor(0,0,0,0):FLinearColor(M.amplitude,M.geometry,0,0));
    }
    double Bound=0;if(!bRiver)for(const auto& M:Spectrum.modes)Bound+=M.amplitude;
    Material->SetScalarParameterValue(TEXT("ShorePower"),Bound>.025?FMath::Max(1.,std::log(.025/Bound)/std::log(.5)):1.);
}
}

namespace truthinland3 {
void Reset(){Banks=FBankState();}

bool Load(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Terrain) {
    Reset();TSharedPtr<FJsonObject> Layer;const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!V3Layer(Scene,Layer)||!Layer->TryGetObjectField(TEXT("banks"),Spec))return false;
    auto Invalid=[](const TCHAR* Why){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V3_BANKS_INVALID %s"),Why);Banks=FBankState();return false;};
    TArray<uint8> Bytes;if(!V3Load(*Spec,256ll*1024*1024,Bytes))return Invalid(TEXT("file"));
    const int32 W=Terrain->GetIntegerField(TEXT("width")),H=Terrain->GetIntegerField(TEXT("height"));
    uint32 Head[4];FMemory::Memcpy(Head,Bytes.GetData(),16);
    if(FMemory::Memcmp(Bytes.GetData(),"TTB1",4)||Head[1]!=1||Head[3]<1||Head[3]>64)return Invalid(TEXT("header"));
    const int32 Count=int32(Head[2]),N=int32(Head[3]),Per=(N+1)*(N+1);const int64 Record=12+int64(Per)*4;
    if(int64(Bytes.Num())!=16+Record*Count)return Invalid(TEXT("size"));
    for(int32 I=0;I<Count;++I) {
        const uint8* R=Bytes.GetData()+16+Record*I;uint32 Q[3];FMemory::Memcpy(Q,R,12);
        if(Q[0]>=uint32((W-1)*(H-1))||int32(Q[1])!=N||Q[2]>15||Banks.Patches.Contains(int32(Q[0])))return Invalid(TEXT("record"));
        TArray<float> Z;Z.SetNumUninitialized(Per);FMemory::Memcpy(Z.GetData(),R+12,Per*4);
        for(float V:Z)if(!FMath::IsFinite(V)||FMath::Abs(V)>12000)return Invalid(TEXT("height"));
        Banks.Patches.Add(int32(Q[0]),MoveTemp(Z));
    }
    Banks.Width=W;Banks.Height=H;Banks.N=N;Banks.West=Terrain->GetNumberField(TEXT("west_m"));Banks.East=Terrain->GetNumberField(TEXT("east_m"));
    Banks.North=Terrain->GetNumberField(TEXT("north_m"));Banks.South=Terrain->GetNumberField(TEXT("south_m"));Banks.bValid=true;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER_V3_BANKS quads=%d subdivisions=%d"),Count,N);
    return true;
}

bool IsPatched(int32 Quad){return Banks.bValid&&Banks.Patches.Contains(Quad);}

void Append(const TSharedPtr<FJsonObject>& Terrain,TArray<FVector>& V,TArray<FVector>& N,TArray<FVector2D>& UV,
            TArray<FProcMeshTangent>& Tangents,TArray<int32>& Tri,TBitArray<>& Holes) {
    if(!Banks.bValid)return;
    const TSharedPtr<FJsonObject>* ImageExtent=nullptr;const bool bImage=Terrain->TryGetObjectField(TEXT("imagery_extent_m"),ImageExtent);
    const int32 W=Banks.Width,H=Banks.Height,S=Banks.N;
    const double DX=(Banks.East-Banks.West)/(W-1),DY=(Banks.North-Banks.South)/(H-1);
    TArray<int32> Quads;Banks.Patches.GetKeys(Quads);Quads.Sort();int32 Added=0;
    // Normals from central differences on the shared sub-grid (neighbouring patches, else the terrain node heights already in
    // V): per-patch one-sided normals flat-shaded every quad on its own, a bright stepped stair along every shaped shore.
    const int64 GW=int64(W-1)*S+1;TMap<int64,float> Shared;Shared.Reserve(Quads.Num()*(S+1)*(S+1));
    for(int32 Quad:Quads){const auto& Z=Banks.Patches[Quad];const int64 R0=int64(Quad/(W-1))*S,C0=int64(Quad%(W-1))*S;
        for(int32 I=0;I<=S;++I)for(int32 J=0;J<=S;++J)Shared.Add((R0+I)*GW+C0+J,Z[I*(S+1)+J]);}
    auto GridZ=[&](int64 GI,int64 GJ,double& Out)->bool{
        if(GI<0||GJ<0||GI>int64(H-1)*S||GJ>int64(W-1)*S)return false;
        if(const float* F=Shared.Find(GI*GW+GJ)){Out=*F;return true;}
        if(GI%S==0&&GJ%S==0){const int64 TI=(GI/S)*W+GJ/S;if(TI<V.Num()){Out=V[TI].Z/100;return true;}}
        return false;};
    for(int32 Quad:Quads) {
        const auto& Z=Banks.Patches[Quad];const int32 Row=Quad/(W-1),Col=Quad%(W-1),Offset=V.Num();
        auto Pos=[&](int32 I,int32 J){return FVector((Banks.West+(Col+double(J)/S)*DX)*100,-(Banks.North-(Row+double(I)/S)*DY)*100,double(Z[I*(S+1)+J])*100);};
        auto At=[&](int32 I,int32 J,int32 DI,int32 DJ){  // neighbour across patch edges when known, else clamped inside the patch
            double G;const int64 GI=int64(Row)*S+I+DI,GJ=int64(Col)*S+J+DJ;
            if(GridZ(GI,GJ,G))return FVector((Banks.West+double(GJ)/S*DX)*100,-(Banks.North-double(GI)/S*DY)*100,G*100);
            return Pos(FMath::Clamp(I+DI,0,S),FMath::Clamp(J+DJ,0,S));};
        for(int32 I=0;I<=S;++I)for(int32 J=0;J<=S;++J) {
            const FVector P=Pos(I,J);V.Add(P);
            const FVector DXV=At(I,J,0,1)-At(I,J,0,-1),DYV=At(I,J,1,0)-At(I,J,-1,0);
            N.Add(FVector::CrossProduct(DXV,DYV).GetSafeNormal(1e-8,FVector::UpVector));Tangents.Add(FProcMeshTangent(DXV.GetSafeNormal(),false));
            if(bImage){const auto E=*ImageExtent;UV.Add(FVector2D((P.X/100-E->GetNumberField(TEXT("west_m")))/(E->GetNumberField(TEXT("east_m"))-E->GetNumberField(TEXT("west_m"))),(P.Y/100+E->GetNumberField(TEXT("north_m")))/(E->GetNumberField(TEXT("north_m"))-E->GetNumberField(TEXT("south_m")))));}
            else UV.Add(FVector2D((Col+double(J)/S)/(W-1),(Row+double(I)/S)/(H-1)));
            Holes.Add(false);++Added;
        }
        // Same split as the terrain quads: (A, A+row, A+1), (A+1, A+row, A+row+1).
        for(int32 I=0;I<S;++I)for(int32 J=0;J<S;++J){const int32 A=Offset+I*(S+1)+J;Tri.Append({A,A+S+1,A+1,A+1,A+S+1,A+S+2});}
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER_V3_BANKS_APPLIED quads=%d vertices=%d"),Quads.Num(),Added);
}

double Height(double EastCm,double SouthCm,double Fallback) {
    if(!Banks.bValid)return Fallback;
    // Outside the core grid there is no bank: clamping put every context-ring tree beyond a patched border quad onto
    // that quad's height (bands of trees floating up to ~190 m or buried, in straight strips outward from the core).
    if(EastCm/100<Banks.West||EastCm/100>Banks.East||-SouthCm/100<Banks.South||-SouthCm/100>Banks.North)return Fallback;
    const int32 W=Banks.Width,H=Banks.Height,S=Banks.N;
    const double U=FMath::Clamp((EastCm/100-Banks.West)/(Banks.East-Banks.West),0.,1.)*(W-1),Vv=FMath::Clamp((Banks.North+SouthCm/100)/(Banks.North-Banks.South),0.,1.)*(H-1);
    const int32 X=FMath::Min(int32(U),W-2),Y=FMath::Min(int32(Vv),H-2);
    const TArray<float>* Z=Banks.Patches.Find(Y*(W-1)+X);if(!Z)return Fallback;
    const double SX=(U-X)*S,SY=(Vv-Y)*S;const int32 J=FMath::Min(int32(SX),S-1),I=FMath::Min(int32(SY),S-1);const double F=SX-J,G=SY-I;
    const double A=(*Z)[I*(S+1)+J],B=(*Z)[I*(S+1)+J+1],C=(*Z)[(I+1)*(S+1)+J],D=(*Z)[(I+1)*(S+1)+J+1];
    return 100*(F+G<=1?A*(1-F-G)+B*F+C*G:B*(1-G)+C*(1-F)+D*(F+G-1));
}

TSet<FString> Build(AActor* Owner,USceneComponent* Parent,const TSharedPtr<FJsonObject>& Scene,TArray<TObjectPtr<UActorComponent>>& Components,double WindMps,double WindFromDeg) {
    Bodies.Empty();TSet<FString> Replaced;TSharedPtr<FJsonObject> Layer;
    if(!V3Layer(Scene,Layer))return Replaced;
    UMaterialInterface* Template=truthinland4::Template(); // v4 water look when authored and enabled
    if(!Template)Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_InlandWater.M_InlandWater"));
    if(!Template){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V3_INVALID material"));return Replaced;}
    const TSharedPtr<FJsonObject>* Optics=nullptr;const bool bOptics=Layer->TryGetObjectField(TEXT("optics"),Optics)&&(*Optics)->GetStringField(TEXT("status"))==TEXT("inferred");
    bool bRivers=true;int32 Surfaces=0,Vertices=0;
    for(const auto& Value:Layer->GetArrayField(TEXT("surfaces"))) {
        const auto Item=Value->AsObject();const TSharedPtr<FJsonObject>* MeshSpec=nullptr;truthcontext::Mesh Source;
        const FString Id=Item->GetStringField(TEXT("id")),Kind=Item->GetStringField(TEXT("kind"));
        if(!Item->TryGetObjectField(TEXT("mesh"),MeshSpec)||!LoadTtc1(*MeshSpec,Source)||Source.vertices.empty()) {
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V3_INVALID surface %s"),*Id);if(Kind==TEXT("river"))bRivers=false;continue;
        }
        FWaterBody Body;
        for(const auto& P:Source.vertices){if(!FMath::IsFinite(P.up)||FMath::Abs(P.up)>12000){bRivers=bRivers&&Kind!=TEXT("river");continue;}Body.Mesh.vertices.push_back({P.east,P.north,P.up,truthinland4::SeamFade(P.east,P.north,P.waveFade),2});}
        if(Body.Mesh.vertices.size()!=Source.vertices.size())continue;
        for(size_t I=0;I+2<Source.indices.size();I+=3)Body.Mesh.faces.push_back({Source.indices[I],Source.indices[I+1],Source.indices[I+2],uint32(I/3)});
        truthlake::measure_spacing(Body.Mesh);
        TArray<FVector> V,N;TArray<FVector2D> UV;TArray<int32> T;TArray<FColor> C;TArray<FProcMeshTangent> Tangents;
        for(const auto& P:Body.Mesh.vertices){V.Add(FVector(P.x,-P.y,P.z)*100);N.Add(FVector::UpVector);UV.Add(FVector2D(P.x,-P.y));
            C.Add(FColor(uint8(FMath::RoundToInt(FMath::Clamp(P.fade,0.f,1.f)*255)),truthlake::spacing_byte(P.spacing),0,255));Tangents.Add(FProcMeshTangent(1,0,0));}
        for(const auto& F:Body.Mesh.faces){T.Add(F.a);T.Add(F.b);T.Add(F.c);}
        auto* Mesh=NewObject<UTruthLakeMeshComponent>(Owner);Mesh->SetupAttachment(Parent);Mesh->RegisterComponent();
        Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);Mesh->SetCastShadow(false);Mesh->ComponentTags.Add(V3WaterTag);
        // v4: river flow (UV1, m/s) and turbulence/depth (UV2) per vertex; zeros for lakes / without the v4 layer.
        TArray<FVector2D> Flow,Turb,Unused;truthinland4::SurfaceFlow(Id,(*MeshSpec)->GetStringField(TEXT("sha256")),V.Num(),Flow,Turb);
        Mesh->CreateMeshSection(0,V,T,N,UV,Flow,Turb,Unused,C,Tangents,false);
        {TArray<FVector> Enu;for(const auto& P:Body.Mesh.vertices)Enu.Add(FVector(P.x,P.y,P.z));truthinland4::AddSurface(Enu,T,Kind==TEXT("context_lake"),Kind!=TEXT("river"));}
        auto* Material=UMaterialInstanceDynamic::Create(Template,Owner);Mesh->SetMaterial(0,Material);
        // The ground under a river surface is dry land colour (no lake-bed treatment): darken it as wet bed seen through the water.
        if(Kind==TEXT("river"))Material->SetScalarParameterValue(TEXT("BehindWaterScale"),.45f);
        if(bOptics) {
            const auto& S=(*Optics)->GetArrayField(TEXT("scattering_per_m"));const auto& A=(*Optics)->GetArrayField(TEXT("absorption_per_m"));
            Material->SetVectorParameterValue(TEXT("ScatteringPerCm"),FLinearColor(S[0]->AsNumber()/100,S[1]->AsNumber()/100,S[2]->AsNumber()/100));
            Material->SetVectorParameterValue(TEXT("AbsorptionPerCm"),FLinearColor(A[0]->AsNumber()/100,A[1]->AsNumber()/100,A[2]->AsNumber()/100));
            Material->SetScalarParameterValue(TEXT("PhaseG"),(*Optics)->GetNumberField(TEXT("phase_g")));
        }
        truthinland4::Register(Material,Id,Kind==TEXT("context_lake")); // v4 optics override the layer-wide v3 prior
        Body.bRiver=Kind==TEXT("river");SetWaves(Material,Body.Mesh,WindMps,WindFromDeg,Body.bRiver);Body.Material=Material;
        Components.Add(Mesh);Vertices+=V.Num();++Surfaces;Bodies.Add(MoveTemp(Body));
    }
    if(bRivers)for(const auto& Value:Layer->GetArrayField(TEXT("replaces_bodies")))Replaced.Add(Value->AsString());
    // Wet shore band: modulate overlay on the shaped bank, vertex colour R = wetness (M_WetBankV1).
    const TSharedPtr<FJsonObject>* WetSpec=nullptr;truthcontext::Mesh Wet;
    if(Layer->TryGetObjectField(TEXT("wet_band"),WetSpec)) {
        auto* WetTemplate=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/WetBankV1/M_WetBankV1.M_WetBankV1"));
        if(!WetTemplate){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INLAND_WATER_V3_WET_MATERIAL_MISSING"));}
        else if(!LoadTtc1(*WetSpec,Wet)||Wet.vertices.empty()){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V3_INVALID wet band"));}
        else {
            TArray<FVector> V,N;TArray<FVector2D> UV,Empty;TArray<int32> T;TArray<FLinearColor> C;TArray<FProcMeshTangent> Tangents;
            for(const auto& P:Wet.vertices){V.Add(FVector(P.east,-P.north,P.up)*100);N.Add(FVector::UpVector);UV.Add(FVector2D(P.east,-P.north));C.Add(FLinearColor(P.waveFade,0,0,1));Tangents.Add(FProcMeshTangent(1,0,0));}
            for(uint32 Index:Wet.indices)T.Add(int32(Index));
            auto* Mesh=NewObject<UProceduralMeshComponent>(Owner);Mesh->SetupAttachment(Parent);Mesh->RegisterComponent();
            Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);Mesh->SetCastShadow(false);Mesh->bReceivesDecals=false;Mesh->SetBoundsScale(1.05f);
            Mesh->CreateMeshSection_LinearColor(0,V,T,N,UV,Empty,Empty,Empty,C,Tangents,false);
            Mesh->SetMaterial(0,UMaterialInstanceDynamic::Create(WetTemplate,Owner));Components.Add(Mesh);
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER_V3_WET_BAND vertices=%d"),V.Num());
        }
    }
    // Shore sedge (opaque v2 grass meshes, M_VegBladeV2 colour in PerInstanceCustomData[0..2]).
    const TSharedPtr<FJsonObject>* Shore=nullptr;int64 Sedge=0;
    if(Layer->TryGetObjectField(TEXT("shore_vegetation"),Shore))for(const auto& Value:(*Shore)->GetArrayField(TEXT("groups"))) {
        const auto Group=Value->AsObject();TArray<uint8> Bytes;FString MeshPath;
        if(!Group->TryGetStringField(TEXT("mesh"),MeshPath)||!V3Load(Group,64ll*1024*1024,Bytes)||Bytes.Num()%32){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_V3_INVALID sedge"));continue;}
        auto* StaticMesh=LoadObject<UStaticMesh>(nullptr,*MeshPath);if(!StaticMesh){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INLAND_WATER_V3_SEDGE_MESH_MISSING %s"),*MeshPath);continue;}
        const float* F=reinterpret_cast<const float*>(Bytes.GetData());const int32 Count=Bytes.Num()/32;double Cull=220;Group->TryGetNumberField(TEXT("cull_m"),Cull);
        auto* Component=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);Component->SetStaticMesh(StaticMesh);Component->SetMobility(EComponentMobility::Static);
        Component->SetupAttachment(Parent);Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);Component->SetCastShadow(true);
        Component->InstanceStartCullDistance=int32(Cull*80);Component->InstanceEndCullDistance=int32(Cull*100);
        Component->bAutoRebuildTreeOnInstanceChanges=false;Component->RegisterComponent();Components.Add(Component);
        TArray<FTransform> Transforms;TArray<float> Custom;Transforms.Reserve(Count);Custom.Reserve(Count*3);
        for(int32 I=0;I<Count;++I){const float* R=F+8*I;bool Ok=true;for(int32 K=0;K<8;++K)Ok&=FMath::IsFinite(R[K]);if(!Ok)continue;
            Transforms.Emplace(FRotator(0,R[3],0),FVector(R[0]*100.,-R[1]*100.,R[2]*100.-2),FVector(FMath::Clamp(R[4],.2f,3.f)));Custom.Append({R[5],R[6],R[7]});}
        Component->SetNumCustomDataFloats(3);Component->AddInstances(Transforms,false,false,false);
        static_cast<UInstancedStaticMeshComponent*>(Component)->SetCustomData(0,Transforms.Num()-1,Custom,false);
        Component->bAutoRebuildTreeOnInstanceChanges=true;Component->BuildTreeIfOutdated(false,true);Sedge+=Transforms.Num();
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER_V3 surfaces=%d vertices=%d replaced=%d sedge=%lld"),Surfaces,Vertices,Replaced.Num(),Sedge);
    return Replaced;
}

void ApplyWind(AActor*,double WindMps,double WindFromDeg) {
    for(auto& Body:Bodies)if(auto* Material=Body.Material.Get())SetWaves(Material,Body.Mesh,WindMps,WindFromDeg,Body.bRiver);
}

void Update(AActor*,double TimeS,double PreviousTimeS) {
    for(auto& Body:Bodies)if(auto* Material=Body.Material.Get()){Material->SetScalarParameterValue(TEXT("SimulationTime"),float(TimeS));Material->SetScalarParameterValue(TEXT("PreviousSimulationTime"),float(PreviousTimeS));}
}
}
