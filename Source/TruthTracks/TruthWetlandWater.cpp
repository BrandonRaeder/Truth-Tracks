#include "TruthSimulation.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Compression.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString WetlandDigest(const TArray<uint8>& Data){uint8 Hash[SHA256_DIGEST_LENGTH];SHA256(Data.GetData(),Data.Num(),Hash);return BytesToHex(Hash,sizeof(Hash)).ToLower();}
}

bool ATruthSimulation::BuildWetlandWater() {
    WetlandWaterMaterials.Empty();WetlandWaterProvenance.Reset();
    const TSharedPtr<FJsonObject>* Spec=nullptr;if(!LoadedScene->TryGetObjectField(TEXT("wetland_water"),Spec))return true;
    auto Fail=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WETLAND_WATER_INVALID"));return false;};
    const TSharedPtr<FJsonObject>* Stage=nullptr;const TSharedPtr<FJsonObject>* Meshes=nullptr;
    FString StageHash,Day,SourceDay,GroundHash;double Version=0,Altitude=0;
    const auto Origin=LoadedScene->GetObjectField(TEXT("origin"));double SourceAltitude=0;FString OriginDatum,StageDatum,TerrainDatum;
    if(!Origin->TryGetNumberField(TEXT("altitude_m"),SourceAltitude)||!Origin->TryGetStringField(TEXT("vertical_datum"),OriginDatum)||
       !LoadedScene->TryGetObjectField(TEXT("wetland_hydrology"),Stage)||!(*Stage)->TryGetStringField(TEXT("vertical_datum"),StageDatum)||
       !TerrainData->TryGetStringField(TEXT("vertical_datum"),TerrainDatum)||StageDatum!=OriginDatum||StageDatum!=TerrainDatum||
       !StageDatum.ToUpper().Replace(TEXT(" "),TEXT("")).Contains(TEXT("NAVD88")))return Fail();
    if(!(*Spec)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!LoadedScene->TryGetObjectField(TEXT("wetland_hydrology"),Stage)||
       !(*Spec)->TryGetStringField(TEXT("stage_sha256"),StageHash)||!(*Stage)->TryGetStringField(TEXT("sha256"),SourceDay)||StageHash!=SourceDay||
       !(*Spec)->TryGetStringField(TEXT("surface_day"),Day)||!(*Stage)->TryGetStringField(TEXT("surface_day"),SourceDay)||Day!=SourceDay||
       !(*Spec)->TryGetNumberField(TEXT("origin_altitude_m"),Altitude)||!FMath::IsFinite(Altitude)||FMath::Abs(Altitude-SourceAltitude)>.000001||
       !(*Spec)->TryGetObjectField(TEXT("meshes"),Meshes)||!(*Spec)->TryGetStringField(TEXT("source_rendered_dem_sha256"),GroundHash))return Fail();
    TArray<uint8> Heights;
    for(const auto& Value:TerrainData->GetArrayField(TEXT("heights_m"))){const double V=Value->AsNumber();Heights.Append(reinterpret_cast<const uint8*>(&V),sizeof(V));}
    if(WetlandDigest(Heights)!=GroundHash)return Fail();
    const TSharedPtr<FJsonObject>* Context=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("surroundings"),Context)){
        const TSharedPtr<FJsonObject>* ContextMeshes=nullptr;const TSharedPtr<FJsonObject>* Land=nullptr;FString ContextHash;
        if(!(*Context)->TryGetObjectField(TEXT("meshes"),ContextMeshes)||!(*ContextMeshes)->TryGetObjectField(TEXT("land"),Land)||
           !(*Spec)->TryGetStringField(TEXT("source_context_sha256"),ContextHash)||ContextHash!=(*Land)->GetStringField(TEXT("sha256")))return Fail();
    }
    const TSharedPtr<FJsonObject>* MeshSpec=nullptr;
    if(!(*Meshes)->TryGetObjectField(bNativeTerrainActive?TEXT("native"):TEXT("runtime"),MeshSpec))return Fail();
    FString Status;if(!(*MeshSpec)->TryGetStringField(TEXT("status"),Status))return Fail();
    if(Status==TEXT("no_positive_supported_stage"))return true;if(Status!=TEXT("ready"))return Fail();
    FString File,Expected;double VertexCount=0,FaceCount=0;
    if(!(*MeshSpec)->TryGetStringField(TEXT("file"),File)||!File.StartsWith(TEXT("data/hydrology/"))||File.Contains(TEXT(".."))||
       !(*MeshSpec)->TryGetStringField(TEXT("sha256"),Expected)||!(*MeshSpec)->TryGetNumberField(TEXT("vertices"),VertexCount)||
       !(*MeshSpec)->TryGetNumberField(TEXT("triangles"),FaceCount)||VertexCount<3||VertexCount>1000000||FaceCount<1||FaceCount>2000000||
       VertexCount!=FMath::FloorToDouble(VertexCount)||FaceCount!=FMath::FloorToDouble(FaceCount))return Fail();
    TArray<uint8> Bytes;const FString Path=FPaths::ProjectDir()/File;
    if(IFileManager::Get().FileSize(*Path)>32ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||Bytes.Num()<16||
       WetlandDigest(Bytes)!=Expected||FMemory::Memcmp(Bytes.GetData(),"TTFLOOD1",8))return Fail();
    uint32 Count,Faces;FMemory::Memcpy(&Count,Bytes.GetData()+8,4);FMemory::Memcpy(&Faces,Bytes.GetData()+12,4);
    if(Count!=VertexCount||Faces!=FaceCount)return Fail();
    TArray<uint8> Raw;Raw.SetNumUninitialized(int64(Count)*16+int64(Faces)*12);
    if(!FCompression::UncompressMemory(NAME_Zlib,Raw.GetData(),Raw.Num(),Bytes.GetData()+16,Bytes.Num()-16))return Fail();
    TArray<FVector> Vertices,Normals;TArray<FVector2D> UV;TArray<FLinearColor> Colors;TArray<FProcMeshTangent> Tangents;TArray<int32> Indices;
    Vertices.Reserve(Count);Normals.Reserve(Count);UV.Reserve(Count);Colors.Reserve(Count);Tangents.Reserve(Count);Indices.Reserve(Faces*3);
    for(uint32 I=0;I<Count;++I){float P[4];FMemory::Memcpy(P,Raw.GetData()+I*16,16);
        for(float V:P)if(!FMath::IsFinite(V))return Fail();
        if(FMath::Abs(P[0])>6000||FMath::Abs(P[1])>6000||FMath::Abs(P[2])>100||P[3]<0||P[3]>1)return Fail();
        Vertices.Add(FVector(P[0]*100,-P[1]*100,P[2]*100));Normals.Add(FVector::UpVector);UV.Add(FVector2D(P[0],-P[1]));
        Colors.Add(FLinearColor(P[3],0,0,1));Tangents.Add(FProcMeshTangent(1,0,0));
    }
    for(uint32 I=0;I<Faces*3;++I){uint32 Index;FMemory::Memcpy(&Index,Raw.GetData()+Count*16+I*4,4);if(Index>=Count)return Fail();Indices.Add(Index);}
    auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_InlandWater.M_InlandWater"));if(!Template)return Fail();
    auto* Mesh=NewObject<UProceduralMeshComponent>(this);Mesh->SetMobility(EComponentMobility::Static);Mesh->SetupAttachment(RootComponent);
    Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);Mesh->SetCastShadow(false);Mesh->RegisterComponent();SceneComponents.Add(Mesh);
    Mesh->CreateMeshSection_LinearColor(0,Vertices,Indices,Normals,UV,Colors,Tangents,false);
    auto* Material=UMaterialInstanceDynamic::Create(Template,this);Mesh->SetMaterial(0,Material);WetlandWaterMaterials.Add(Material);
    // Explicit appearance prior: dissolved organic colour, not measured optics.
    Material->SetVectorParameterValue(TEXT("ScatteringPerCm"),FLinearColor(.0004f,.00025f,.0001f));
    Material->SetVectorParameterValue(TEXT("AbsorptionPerCm"),FLinearColor(.004f,.012f,.03f));Material->SetScalarParameterValue(TEXT("PhaseG"),.35f);
    WetlandWaterProvenance=MakeShared<FJsonObject>();WetlandWaterProvenance->SetObjectField(TEXT("prepared"),*Spec);
    WetlandWaterProvenance->SetObjectField(TEXT("stage"),*Stage);WetlandWaterProvenance->SetStringField(TEXT("mesh_sha256"),Expected);
    WetlandWaterProvenance->SetStringField(TEXT("terrain_mode"),bNativeTerrainActive?TEXT("native"):TEXT("runtime"));
    WetlandWaterProvenance->SetNumberField(TEXT("triangles"),Faces);WetlandWaterProvenance->SetNumberField(TEXT("vertices"),Count);
    WetlandWaterProvenance->SetStringField(TEXT("scope"),TEXT("Fixed dated model head above display triangles; potential inundation, not observed extent/routing. Optical priors and normal-only ripples are unmeasured."));
    ApplyWetlandWind();UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WETLAND_WATER_READY vertices=%u triangles=%u day=%s"),Count,Faces,*Day);return true;
}

void ATruthSimulation::ApplyWetlandWind() {
    const double Angle=FMath::DegreesToRadians(LakeWindFromDeg);
    for(auto& Material:WetlandWaterMaterials)if(Material){
        Material->SetScalarParameterValue(TEXT("ShorePower"),1);
        for(int I=0;I<32;++I){
            const double Length=.027*FMath::Pow(1.17,FMath::Min(I,11)),K=2*PI/Length;
            const double A=I<12?.00007*FMath::Pow(Length/.027,.65)/FMath::Sqrt(12.)*FMath::Clamp(LakeWindSpeed/4.,0.,2.):0;
            const double Direction=Angle+1.2*FMath::Sin(I*2.399963229728653),Omega=FMath::Sqrt((9.80665*K+.000072*K*K*K)*FMath::Tanh(K*.05));
            // All wavelengths are below the existing shader's minimum
            // geometry band, so stage vertices stay fixed; normals animate.
            Material->SetVectorParameterValue(*FString::Printf(TEXT("Wave%d"),I),FLinearColor(K*FMath::Sin(Direction),K*FMath::Cos(Direction),Omega,FMath::Fmod(I*2.399963229728653,2*PI)));
            Material->SetVectorParameterValue(*FString::Printf(TEXT("WaveAmplitude%d"),I),FLinearColor(A,0,0,0));
        }
    }
    if(WetlandWaterProvenance.IsValid()){WetlandWaterProvenance->SetNumberField(TEXT("scenario_wind_m_s"),LakeWindSpeed);
        WetlandWaterProvenance->SetStringField(TEXT("ripple_model"),TEXT("Twelve unmeasured optical amplitudes, 2.7--15.2 cm wavelengths, deterministic directional spread/phases, gravity/capillary dispersion at assumed 5 cm depth; no geometric water motion or force coupling"));}
}
