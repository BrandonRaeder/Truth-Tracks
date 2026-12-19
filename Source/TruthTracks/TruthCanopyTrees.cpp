// Original MIT. Canopy-cover-driven trees (scene key canopy_trees_v1, prepared by tools/canopy_trees_v1.py).
// Core infill between the prepared lattice trees and a regenerated context ring (the lattice context trees are skipped
// in TruthContextFeatures.cpp). Instances are precomputed offline from the CHMv2 canopy height model; this places them
// on the rendered core terrain (or the prepared context ground height), fits each proxy to the target height and crown
// diameter and applies the canopy shading (leaf Tint + per-tree shade in PerInstanceCustomData[3] of the CanopyV1
// materials). Nanite Foliage (voxelized) assets give the far representation; far-band groups do not cast VSM shadows.
// v2 records (stride 11) add a per-crown leaf colour multiplier (PerInstanceCustomData[4..6]); [7] flags groups without
// dynamic shadows; the scene leaf-area index rides in Tint.A (in-crown light extinction, tools/author_canopy_trees_v2.py).
// Appearance infill, not surveyed trees.
#include "TruthSimulation.h"
#include "TruthInlandWaterV3.h"
#include "TruthInlandWaterV4.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshResources.h"
#include "Rendering/NaniteResources.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
// Leaf tint on every material slot that exposes "Tint" (CanopyV1 and BiomeV1 materials); others keep their look.
void ApplyCanopyTint(UObject* Outer,UInstancedStaticMeshComponent* Component,const FLinearColor& Tint) {
    UStaticMesh* Mesh=Component->GetStaticMesh();if(!Mesh)return;
    for(int32 Slot=0;Slot<Mesh->GetStaticMaterials().Num();++Slot) {
        UMaterialInterface* Base=Component->GetMaterial(Slot);if(!Base)continue;
        FMaterialParameterInfo Info(TEXT("Tint"));FLinearColor Current;
        if(!Base->GetVectorParameterValue(Info,Current))continue;
        // Trunk/bark slots stay neutral: only tint slots whose material name suggests foliage.
        const FString Name=Base->GetName().ToLower();
        if(Name.Contains(TEXT("bark"))||Name.Contains(TEXT("trunk")))continue;
        auto* Dynamic=Cast<UMaterialInstanceDynamic>(Base);
        if(!Dynamic){Dynamic=UMaterialInstanceDynamic::Create(Base,Outer);Component->SetMaterial(Slot,Dynamic);}
        // Alpha: canopy leaf-area index for the in-crown light extinction term of the CanopyV1 foliage materials.
        Dynamic->SetVectorParameterValue(TEXT("Tint"),FLinearColor(Current.R*Tint.R,Current.G*Tint.G,Current.B*Tint.B,Tint.A));
    }
}
}

void ATruthSimulation::BuildCanopyTrees() {
    CanopyTreesManifest.Reset();
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("canopy_trees_v1"),Spec)||FParse::Param(FCommandLine::Get(),TEXT("TTNoCanopyV1")))return;
    const TArray<TSharedPtr<FJsonValue>>* Groups=nullptr;if(!(*Spec)->TryGetArrayField(TEXT("groups"),Groups))return;
    FLinearColor Tint(1,1,1,1);const TArray<TSharedPtr<FJsonValue>>* TintArray=nullptr;
    if((*Spec)->TryGetArrayField(TEXT("leaf_tint"),TintArray)&&TintArray->Num()==3)Tint=FLinearColor((*TintArray)[0]->AsNumber(),(*TintArray)[1]->AsNumber(),(*TintArray)[2]->AsNumber(),1);
    double LeafAreaIndex=1;(*Spec)->TryGetNumberField(TEXT("leaf_area_index"),LeafAreaIndex);Tint.A=FMath::Clamp(LeafAreaIndex,0.,8.);
    const bool FarShadows=FParse::Param(FCommandLine::Get(),TEXT("TTCanopyFarShadows"));
    // Core lattice trees that use CanopyV1/BiomeV1 meshes get the same leaf tint (built just before in BuildVegetation).
    int32 CoreTinted=0;
    for(UActorComponent* Existing:SceneComponents)if(auto* Hism=Cast<UHierarchicalInstancedStaticMeshComponent>(Existing))
        if(Hism->GetStaticMesh()&&Hism->GetStaticMesh()->GetPathName().StartsWith(TEXT("/Game/Vegetation/CanopyV1/"))){ApplyCanopyTint(this,Hism,Tint);++CoreTinted;}
    int64 Total=0,Shadowed=0,Submerged=0;TArray<TSharedPtr<FJsonValue>> Rows;TMap<FString,int64> Bands;
    for(const auto& Value:*Groups) {
        const auto Group=Value->AsObject();FString MeshPath,File,Hash,Band;double StrideD=0;
        if(!Group||!Group->TryGetStringField(TEXT("mesh"),MeshPath)||!Group->TryGetStringField(TEXT("file"),File)||!Group->TryGetStringField(TEXT("sha256"),Hash)||
           !Group->TryGetStringField(TEXT("band"),Band)||!Group->TryGetNumberField(TEXT("stride"),StrideD)||(int32(StrideD)!=8&&int32(StrideD)!=11)||!FPaths::IsRelative(File)||File.Contains(TEXT("..")))continue;
        const int32 Stride=int32(StrideD);
        auto* Mesh=LoadObject<UStaticMesh>(nullptr,*MeshPath);
        if(!Mesh){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_CANOPY_TREES_MESH_MISSING %s"),*MeshPath);continue;}
        const FString Path=FPaths::ProjectDir()/File;TArray<uint8> Bytes;
        if(IFileManager::Get().FileSize(*Path)>128ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||Bytes.Num()%(4*Stride))continue;
        uint8 Digest[SHA256_DIGEST_LENGTH];
        if(!SHA256(Bytes.GetData(),Bytes.Num(),Digest)||BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()!=Hash.ToLower()){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_CANOPY_TREES_HASH_MISMATCH %s"),*File);continue;}
        const FBoxSphereBounds MeshBounds=Mesh->GetBounds();
        const double NativeH=FMath::Max(1.,MeshBounds.BoxExtent.Z*2),NativeD=FMath::Max(1.,2*FMath::Max(MeshBounds.BoxExtent.X,MeshBounds.BoxExtent.Y));
        const double MinZ=MeshBounds.Origin.Z-MeshBounds.BoxExtent.Z;
        bool CastShadow=true;Group->TryGetBoolField(TEXT("cast_shadow"),CastShadow);CastShadow=CastShadow||FarShadows;
        auto* Component=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);Component->SetStaticMesh(Mesh);Component->SetMobility(EComponentMobility::Static);
        Component->SetupAttachment(RootComponent);Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);Component->SetCastShadow(CastShadow);
        Component->InstanceStartCullDistance=0;Component->InstanceEndCullDistance=0;
        // Sway/WPO is sub-pixel beyond a few hundred metres and invalidates VSM pages; it is also the main source of
        // frame-to-frame foliage shimmer under TSR. Static past 120 m (core) / always static in the context ring.
        Component->SetWorldPositionOffsetDisableDistance(Band==TEXT("core")?12000:1);
        Component->InstancingRandomSeed=7100+Rows.Num();
        Component->bAutoRebuildTreeOnInstanceChanges=false;Component->SetNumCustomDataFloats(8);
        Component->RegisterComponent();SceneComponents.Add(Component);
        const float* F=reinterpret_cast<const float*>(Bytes.GetData());const int32 Count=Bytes.Num()/(4*Stride);
        TArray<FTransform> Transforms;Transforms.Reserve(Count);TArray<float> Custom;Custom.Reserve(Count*8);
        for(int32 I=0;I<Count;++I) {
            const float* R=F+Stride*I;const double X=R[0]*100.,Y=-R[1]*100.,HeightCm=FMath::Clamp(double(R[4]),1.,80.)*100.;
            const double Scale=HeightCm/NativeH,Width=FMath::Clamp(double(R[5])*100./(NativeD*Scale),.45,2.2);
            // Baked ground heights predate the inland_water_v3 banks: re-sample them on the shaped bank where it applies.
            const double Ground=FMath::IsFinite(R[2])?truthinland3::Height(X,Y,R[2]*100.):RenderedTerrainHeight(X,Y);
            // Never stand a crown in water (lowered banks / beds, inferred streams, context-ring lakes).
            if(truthinland4::Submerged(X,Y,Ground)){++Submerged;continue;}
            const FVector Location(X,Y,Ground-5-MinZ*Scale);
            Transforms.Emplace(FRotator(0,R[3],0),Location,FVector(Scale*Width,Scale*Width,Scale));
            // [0] seed [1] height cm [2] base z cm [3] shade [4..6] per-crown leaf colour multiplier (v2 records; 1 for v1)
            // [7] 1 when the group casts no dynamic shadow (the material then also darkens direct light by in-crown occlusion).
            const float Cr=Stride>=11?FMath::Clamp(R[8],.02f,8.f):1.f,Cg=Stride>=11?FMath::Clamp(R[9],.02f,8.f):1.f,Cb=Stride>=11?FMath::Clamp(R[10],.02f,8.f):1.f;
            Custom.Append({R[6],float(HeightCm),float(Location.Z+MinZ*Scale),FMath::Clamp(R[7],.4f,1.2f),Cr,Cg,Cb,CastShadow?0.f:1.f});
        }
        Component->AddInstances(Transforms,false,false,false);
        const int32 Placed=Transforms.Num();
        if(Placed>0)static_cast<UInstancedStaticMeshComponent*>(Component)->SetCustomData(0,Placed-1,Custom,false);
        ApplyCanopyTint(this,Component,Tint);
        Component->bAutoRebuildTreeOnInstanceChanges=true;Component->BuildTreeIfOutdated(false,true);
        Total+=Placed;if(CastShadow)Shadowed+=Placed;Bands.FindOrAdd(Band)+=Placed;
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("mesh"),MeshPath);Row->SetStringField(TEXT("band"),Band);Row->SetNumberField(TEXT("instances"),Placed);
        Row->SetBoolField(TEXT("cast_shadow"),CastShadow);Row->SetNumberField(TEXT("stride"),Stride);Row->SetBoolField(TEXT("nanite_voxels"),Mesh->GetRenderData()&&Mesh->GetRenderData()->NaniteResourcesPtr.IsValid()&&Mesh->GetRenderData()->NaniteResourcesPtr->VoxelMaterialsMask!=0);
        Rows.Add(MakeShared<FJsonValueObject>(Row));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CANOPY_TREES mesh=%s band=%s instances=%d shadow=%d"),*Mesh->GetName(),*Band,Placed,CastShadow?1:0);
    }
    CanopyTreesManifest=MakeShared<FJsonObject>();CanopyTreesManifest->SetArrayField(TEXT("groups"),Rows);
    CanopyTreesManifest->SetNumberField(TEXT("instances"),Total);CanopyTreesManifest->SetNumberField(TEXT("shadow_casting_instances"),Shadowed);
    CanopyTreesManifest->SetNumberField(TEXT("core_groups_tinted"),CoreTinted);
    CanopyTreesManifest->SetNumberField(TEXT("leaf_area_index"),Tint.A);
    CanopyTreesManifest->SetNumberField(TEXT("skipped_submerged"),Submerged);
    auto BandObject=MakeShared<FJsonObject>();for(const auto& Pair:Bands)BandObject->SetNumberField(Pair.Key,Pair.Value);CanopyTreesManifest->SetObjectField(TEXT("bands"),BandObject);
    CanopyTreesManifest->SetStringField(TEXT("scope"),TEXT("CHMv2 canopy-cover-driven appearance infill and regenerated context-ring trees; functional species proxies, not surveyed trees"));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CANOPY_TREES_TOTAL %lld shadowed=%lld core_tinted=%d submerged_skipped=%lld"),Total,Shadowed,CoreTinted,Submerged);
}
