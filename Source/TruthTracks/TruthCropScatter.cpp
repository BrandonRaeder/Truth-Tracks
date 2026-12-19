// Original MIT. Crop/field scatter (corn, wheat, rice, vines, bales) from scene key crop_scatter_v1.
// Instances are precomputed offline in row-aligned layouts inside crop classes; this only places them
// on the rendered terrain. Appearance scatter, not mapped plant counts.
#include "TruthSimulation.h"
#include "TruthSeasons.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Materials/MaterialParameterCollection.h"
#include "Materials/MaterialParameterCollectionInstance.h"
#include "DynamicRHI.h"
#include "Misc/CoreDelegates.h"
#include "Camera/CameraActor.h"
#include "GameFramework/PlayerController.h"
#include "Camera/PlayerCameraManager.h"
bool TruthTrailsClear(const TSharedPtr<FJsonObject>& Scene,double XCm,double YCm,double MarginCm);  // TruthTrailsBarriers.cpp
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

struct FTruthCropStream {
    struct FGroup {
        FString MeshPath;TWeakObjectPtr<UStaticMesh> Mesh;bool bTint=false;FLinearColor TintMul=FLinearColor::White;float HeightMul=1.f;
        TArray<TWeakObjectPtr<UMaterialInstanceDynamic>> Materials;
        TArray<uint8> Bytes;int32 Stride=4;double CullM=400;
        TMap<FIntPoint,TArray<int32>> Tiles;
        TMap<FIntPoint,TWeakObjectPtr<UHierarchicalInstancedStaticMeshComponent>> Live;
    };
    TArray<FGroup> Groups;TMap<FIntPoint,FVector2D> TileZ;
    double TileCm=6400,MarginInCm=800,MarginOutCm=2400;int64 Budget=1600000,TotalInstances=0,LiveInstances=0,PeakInstances=0;
    bool bStatic=false;FVector LastCamera=FVector(1e30);
    double Distance(const FIntPoint& Key,const FVector& C) const {
        const double X0=Key.X*TileCm,Y0=Key.Y*TileCm;const FVector2D* Z=TileZ.Find(Key);
        const double DX=FMath::Max3(0.,X0-C.X,C.X-X0-TileCm),DY=FMath::Max3(0.,Y0-C.Y,C.Y-Y0-TileCm);
        const double DZ=Z?FMath::Max3(0.,Z->X-C.Z,C.Z-Z->Y):0.;
        return FMath::Sqrt(DX*DX+DY*DY+DZ*DZ);
    }
};

void ATruthSimulation::UpdateCropScatterStreaming() {
    if(!CropStream||CropStream->Groups.IsEmpty())return;
    FTruthCropStream& S=*CropStream;
    FVector Camera;
    const APlayerController* PC=GetWorld()?GetWorld()->GetFirstPlayerController():nullptr;
    if(OverviewCamera)Camera=OverviewCamera->GetActorLocation();
    else if(PC&&PC->PlayerCameraManager)Camera=PC->PlayerCameraManager->GetCameraLocation();
    else return;
    if(S.bStatic&&S.LastCamera.X<1e29)return;
    if(!S.bStatic&&FVector::DistSquared(Camera,S.LastCamera)<100.*100.)return;   // < 1 m: well inside the 8 m margin
    S.LastCamera=Camera;const double Started=FPlatformTime::Seconds();
    struct FWant {int32 Group;FIntPoint Key;double Slack;int32 Count;};
    TArray<FWant> Want;int64 Wanted=0;
    for(int32 GI=0;GI<S.Groups.Num();++GI) {
        const auto& G=S.Groups[GI];const double Cull=G.CullM*100;
        for(const auto& Tile:G.Tiles) {
            const double D=S.bStatic?0.:S.Distance(Tile.Key,Camera);
            if(D<Cull+(G.Live.Contains(Tile.Key)?S.MarginOutCm:S.MarginInCm)){Want.Add({GI,Tile.Key,D-Cull,Tile.Value.Num()});Wanted+=Tile.Value.Num();}
        }
    }
    int32 Dropped=0;
    if(!S.bStatic&&Wanted>S.Budget) { // keep the tile-tiers deepest inside their range (deterministic for a camera position)
        Want.Sort([](const FWant& A,const FWant& B){return A.Slack!=B.Slack?A.Slack<B.Slack:A.Group!=B.Group?A.Group<B.Group:A.Key.X!=B.Key.X?A.Key.X<B.Key.X:A.Key.Y<B.Key.Y;});
        int64 Sum=0;int32 Kept=0;while(Kept<Want.Num()&&Sum+Want[Kept].Count<=S.Budget)Sum+=Want[Kept++].Count;
        Dropped=Want.Num()-Kept;Want.SetNum(Kept);
        UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_CROP_SCATTER_STREAM_BUDGET wanted=%lld budget=%lld dropped_tiles=%d"),Wanted,S.Budget,Dropped);
    }
    TArray<TSet<FIntPoint>> Keep;Keep.SetNum(S.Groups.Num());for(const auto& W:Want)Keep[W.Group].Add(W.Key);
    int32 Added=0,Removed=0;int64 AddedInstances=0;
    for(int32 GI=0;GI<S.Groups.Num();++GI) {
        auto& G=S.Groups[GI];
        for(auto It=G.Live.CreateIterator();It;++It) {
            if(Keep[GI].Contains(It.Key())&&It.Value().IsValid())continue;
            if(auto* C=It.Value().Get()){S.LiveInstances-=C->GetInstanceCount();SceneComponents.Remove(C);C->DestroyComponent();}
            It.RemoveCurrent();++Removed;
        }
        if(Keep[GI].Num()==G.Live.Num())continue;
        UStaticMesh* Mesh=G.Mesh.Get();
        if(!Mesh){Mesh=LoadObject<UStaticMesh>(nullptr,*G.MeshPath);G.Mesh=Mesh;}
        if(!Mesh)continue;
        if(G.bTint) {
            G.Materials.SetNum(Mesh->GetStaticMaterials().Num());
            for(int32 Slot=0;Slot<G.Materials.Num();++Slot)if(!G.Materials[Slot].IsValid())if(UMaterialInterface* Base=Mesh->GetMaterial(Slot)) {
                auto* Dynamic=UMaterialInstanceDynamic::Create(Base,this);Dynamic->SetVectorParameterValue(TEXT("Tint"),G.TintMul);G.Materials[Slot]=Dynamic;
            }
        }
        const float* F=reinterpret_cast<const float*>(G.Bytes.GetData());const int32 NumCustom=G.Stride-4;
        for(const FIntPoint& Key:Keep[GI]) {
            if(G.Live.Contains(Key))continue;
            const TArray<int32>& Ids=G.Tiles[Key];
            auto* Component=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);Component->SetStaticMesh(Mesh);Component->SetMobility(EComponentMobility::Static);
            Component->SetupAttachment(RootComponent);Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);Component->SetCastShadow(true);
            Component->InstanceStartCullDistance=int32(G.CullM*80);Component->InstanceEndCullDistance=int32(G.CullM*100);
            Component->LDMaxDrawDistance=float(G.CullM*100+0.75*S.TileCm);Component->CachedMaxDrawDistance=Component->LDMaxDrawDistance; // conservative: tile half-diagonal ~0.71 tile
            for(int32 Slot=0;Slot<G.Materials.Num();++Slot)if(UMaterialInstanceDynamic* M=G.Materials[Slot].Get())Component->SetMaterial(Slot,M);
            Component->bAutoRebuildTreeOnInstanceChanges=false;Component->RegisterComponent();SceneComponents.Add(Component);
            TArray<FTransform> Transforms;Transforms.Reserve(Ids.Num());
            for(const int32 I:Ids) {
                const float* R=F+G.Stride*I;const double X=R[0]*100.,Y=-R[1]*100.;
                Transforms.Emplace(FRotator(0,R[2],0),FVector(X,Y,RenderedTerrainHeight(X,Y)-2),FVector(R[3],R[3],R[3]*G.HeightMul));
            }
            if(NumCustom>0)Component->SetNumCustomDataFloats(NumCustom);
            Component->AddInstances(Transforms,false,false,false);
            if(NumCustom>0) { // per-instance imagery-matched colour (M_VegGrass PerInstanceCustomData 0..2) + fade distance
                TArray<float> Custom;Custom.SetNumUninitialized(Ids.Num()*NumCustom);
                for(int32 J=0;J<Ids.Num();++J)for(int32 K=0;K<NumCustom;++K)Custom[J*NumCustom+K]=F[G.Stride*Ids[J]+4+K];
                static_cast<UInstancedStaticMeshComponent*>(Component)->SetCustomData(0,Ids.Num()-1,Custom,false);
            }
            Component->bAutoRebuildTreeOnInstanceChanges=true;Component->BuildTreeIfOutdated(false,true);
            G.Live.Add(Key,Component);++Added;AddedInstances+=Ids.Num();S.LiveInstances+=Ids.Num();
        }
    }
    S.PeakInstances=FMath::Max(S.PeakInstances,S.LiveInstances);
    if(Added||Removed) {
        int32 LiveComponents=0;for(const auto& G:S.Groups)LiveComponents+=G.Live.Num();
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROP_SCATTER_STREAM camera_m=(%.1f,%.1f,%.1f) live_components=%d live_instances=%lld peak_instances=%lld added=%d added_instances=%lld removed=%d ms=%.1f"),
            Camera.X/100,-Camera.Y/100,Camera.Z/100,LiveComponents,S.LiveInstances,S.PeakInstances,Added,AddedInstances,Removed,(FPlatformTime::Seconds()-Started)*1000);
    }
}

void ATruthSimulation::BuildCropScatter() {
    CropStream.Reset();   // BuildScene destroyed the previous scene's tile components (SceneComponents)
    const TSharedPtr<FJsonObject>* Spec=nullptr;if(!LoadedScene->TryGetObjectField(TEXT("crop_scatter_v1"),Spec))return;
    const TArray<TSharedPtr<FJsonValue>>* Groups=nullptr;if(!(*Spec)->TryGetArrayField(TEXT("groups"),Groups))return;
    int64 Total=0;
    // veg_canopy_v1: the ground shader paints culled clumps as impostors on the same lattice (tools/veg_canopy_v1.py).
    const TSharedPtr<FJsonObject>* Grass=nullptr;double Spacing=0,ClumpR=0,D0=0,ScatterR=0,FeatherM=40;
    if(LoadedScene->TryGetObjectField(TEXT("grass_scatter_v2"),Grass)&&(*Grass)->TryGetNumberField(TEXT("spacing_m"),Spacing)&&(*Grass)->TryGetNumberField(TEXT("clump_radius_m"),ClumpR)
       &&(*Grass)->TryGetNumberField(TEXT("fade_d0_m"),D0)&&(*Grass)->TryGetNumberField(TEXT("radius_m"),ScatterR)) {
        (*Grass)->TryGetNumberField(TEXT("feather_m"),FeatherM);
        if(auto* Collection=LoadObject<UMaterialParameterCollection>(nullptr,TEXT("/Game/Materials/GroundClassV3/MPC_VegCanopy.MPC_VegCanopy")))
            if(auto* Instance=GetWorld()?GetWorld()->GetParameterCollectionInstance(Collection):nullptr) {
                Instance->SetVectorParameterValue(TEXT("VegA"),FLinearColor(Spacing,ClumpR,D0,1));// grass extension v1: rectangle core footprint (half-extents east-west / north-south) when declared, else circle
                const TArray<TSharedPtr<FJsonValue>>* Half=nullptr;
                const bool bRect=(*Grass)->TryGetArrayField(TEXT("half_extent_m"),Half)&&Half->Num()==2;
                Instance->SetVectorParameterValue(TEXT("VegB"),bRect?FLinearColor((*Half)[0]->AsNumber(),FeatherM,(*Half)[1]->AsNumber(),1):FLinearColor(ScatterR,FeatherM,0,0));
                UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_VEG_CANOPY spacing=%.2f radius=%.2f d0=%.0f scatter=%.0f"),Spacing,ClumpR,D0,ScatterR);
            }
    }
    // Grass extension v1: every group is split into tiles; a (group, tile) HISM exists only while the render camera is
    // within the group's cull distance (+ margin) of the tile (3D: tile rectangle x terrain height range), so the registered
    // set follows the camera's visible set instead of the scene size (the old static registration capped grass at 320 m:
    // 2M registered clumps overflowed the Nanite node buffer at 1.5 km nadir). The instances, their order, transforms and
    // the per-instance Nanite end-cull are those of the static path, so what a camera sees does not depend on where it was.
    CropStream=MakeShared<FTruthCropStream>();FTruthCropStream& S=*CropStream;
    S.bStatic=FParse::Param(FCommandLine::Get(),TEXT("TTCropScatterStatic"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_CROP_SCATTER_STATIC"))==TEXT("1");  // A/B: register every tile at load (pre-v1)
    double TileM=64;FParse::Value(FCommandLine::Get(),TEXT("TTCropScatterTileM="),TileM);S.TileCm=FMath::Clamp(TileM,16.,512.)*100;
    double BudgetM=1.6;FParse::Value(FCommandLine::Get(),TEXT("TTCropScatterBudgetM="),BudgetM);S.Budget=int64(FMath::Clamp(BudgetM,.05,8.)*1e6);
    for(const auto& Value:*Groups) {
        const auto Group=Value->AsObject();FString MeshPath,File,Hash;
        if(!Group||!Group->TryGetStringField(TEXT("mesh"),MeshPath)||!Group->TryGetStringField(TEXT("file"),File)||!Group->TryGetStringField(TEXT("sha256"),Hash)||!FPaths::IsRelative(File))continue;
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*MeshPath);
        if(!Mesh){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_CROP_SCATTER_MESH_MISSING %s"),*MeshPath);continue;}
        const FString Path=FPaths::ProjectDir()/File;FTruthCropStream::FGroup G;
        double StrideD=4;Group->TryGetNumberField(TEXT("stride"),StrideD);G.Stride=FMath::Clamp(int32(StrideD),4,8); // x,y,yaw,scale[,r,g,b custom data]
        if(IFileManager::Get().FileSize(*Path)>256ll*1024*1024||!FFileHelper::LoadFileToArray(G.Bytes,*Path)||G.Bytes.Num()%(4*G.Stride))continue;
        uint8 Digest[SHA256_DIGEST_LENGTH];
        if(!SHA256(G.Bytes.GetData(),G.Bytes.Num(),Digest)||BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()!=Hash.ToLower()){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_CROP_SCATTER_HASH_MISMATCH %s"),*File);continue;}
        G.CullM=400;Group->TryGetNumberField(TEXT("cull_m"),G.CullM);G.MeshPath=MeshPath;G.Mesh=Mesh;
        { // -TTCropCullScale=<x> (B-roll / aerial views): field crops (corn, wheat, rice, vines) stay as geometry x times further.
          // Their range has no ground impostor hand-off (unlike grass clumps, whose fade tiers are left untouched), so at 350 m
          // a high camera saw a hard ring where the plants end. Raise -TTCropScatterBudgetM with it.
            double CullScale=1;FParse::Value(FCommandLine::Get(),TEXT("TTCropCullScale="),CullScale);FString Species;Group->TryGetStringField(TEXT("species"),Species);
            if(CullScale>1&&(Species==TEXT("corn")||Species==TEXT("wheat")||Species==TEXT("rice")||Species==TEXT("vines")||Species==TEXT("vine")))G.CullM*=FMath::Min(CullScale,8.);
        }
        const TArray<TSharedPtr<FJsonValue>>* Tint=nullptr; // optional imagery-matched colour/season multiplier per group
        if(Group->TryGetArrayField(TEXT("tint"),Tint)&&Tint->Num()==3){G.bTint=true;G.TintMul=FLinearColor((*Tint)[0]->AsNumber(),(*Tint)[1]->AsNumber(),(*Tint)[2]->AsNumber(),1);}
        if(truthseasons::Active()) { // seasons v1: crop stage (bare / emerging / harvested fields drop their plants; height; ripening tint), dormant grass
            FString Species;Group->TryGetStringField(TEXT("species"),Species);const truthseasons::FScatter Sn=truthseasons::Scatter(Species,EnvironmentUtc);
            if(Sn.bSkip){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SEASONS_V1_SCATTER_OFF species=%s mesh=%s"),*Species,*MeshPath);continue;}
            G.HeightMul=Sn.Height;if(Sn.bTint){G.TintMul*=Sn.Tint;G.TintMul.A=1;G.bTint=true;}
        }
        const float* F=reinterpret_cast<const float*>(G.Bytes.GetData());const int32 Count=G.Bytes.Num()/(4*G.Stride);
        int32 OnTrail=0;
        for(int32 I=0;I<Count;++I) {
            if(TruthTrailsClear(LoadedScene,F[G.Stride*I]*100.,-F[G.Stride*I+1]*100.,0.)){++OnTrail;continue;}   // trails & barriers v1: no clumps / crops on a tread
            const FIntPoint Key(FMath::FloorToInt(F[G.Stride*I]*100./S.TileCm),FMath::FloorToInt(-F[G.Stride*I+1]*100./S.TileCm));
            G.Tiles.FindOrAdd(Key).Add(I);S.TileZ.Add(Key,FVector2D(0,0));
        }
        if(OnTrail)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROP_SCATTER_TRAIL_CLEARED mesh=%s instances=%d"),*MeshPath,OnTrail);
        Total+=Count;S.TotalInstances+=Count-OnTrail;
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROP_SCATTER mesh=%s instances=%d tiles=%d cull_m=%.0f"),*MeshPath,Count,G.Tiles.Num(),G.CullM);
        S.Groups.Add(MoveTemp(G));
    }
    for(auto& Tile:S.TileZ) { // terrain height range of each tile (5 x 5 samples, +-3 m) for the 3D range test
        double Lo=1e30,Hi=-1e30;
        for(int32 I=0;I<=4;++I)for(int32 J=0;J<=4;++J){const double Z=RenderedTerrainHeight((Tile.Key.X+I/4.)*S.TileCm,(Tile.Key.Y+J/4.)*S.TileCm);Lo=FMath::Min(Lo,Z);Hi=FMath::Max(Hi,Z);}
        Tile.Value=FVector2D(Lo-300,Hi+300);
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROP_SCATTER_STREAM_SETUP groups=%d tiles=%d instances=%lld tile_m=%.0f budget=%lld static=%d"),S.Groups.Num(),S.TileZ.Num(),S.TotalInstances,S.TileCm/100,S.Budget,S.bStatic?1:0);
    UpdateCropScatterStreaming();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CROP_SCATTER_TOTAL %lld"),Total);
    // -TTGpuTiming (or env TT_GPU_TIMING=1): GPU time per rendered engine frame (one MRQ temporal sample), logged as running percentiles.
    static FDelegateHandle GpuTimingHandle;
    if((FParse::Param(FCommandLine::Get(),TEXT("TTGpuTiming"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_GPU_TIMING"))==TEXT("1"))&&!GpuTimingHandle.IsValid())
        GpuTimingHandle=FCoreDelegates::OnEndFrame.AddLambda([]() {
            static TArray<float> Ms;const uint32 Cycles=RHIGetGPUFrameCycles(0);if(!Cycles)return;
            Ms.Add(float(FPlatformTime::ToMilliseconds(Cycles)));
            if(Ms.Num()%16==0){TArray<float> S=Ms;S.Sort();UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GPU_MS n=%d p50=%.2f p90=%.2f max=%.2f last16_mean=%.2f"),S.Num(),S[S.Num()/2],S[FMath::Min(S.Num()-1,S.Num()*9/10)],S.Last(),
                [&]{float T=0;for(int32 I=Ms.Num()-16;I<Ms.Num();++I)T+=Ms[I];return T/16;}());}
        });
}
