// Original MIT. Optional static pedestrian appearance, never ContactRoad/traffic.
#include "TruthSimulation.h"
#include "TruthMeshPartition.h"
#include "TruthGroundShadows.h"
#include "TruthFootwayLandscapeLease.h"
#include "TruthGroundRoleCoverage.h"
#include "Landscape.h"
#include "LandscapeComponent.h"
#include "Engine/Texture2D.h"
#include "Engine/World.h"
#include "Misc/ScopeExit.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInterface.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString FootHash(const uint8* P,int64 N){uint8 H[SHA256_DIGEST_LENGTH];SHA256(P,N,H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
bool FootSha(const FString& H){if(H.Len()!=64)return false;for(TCHAR C:H)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;return true;}
bool FootBytes(const TSharedPtr<FJsonObject>& O,int64 Limit,TArray<uint8>& B,FString& H,const FString& Prefix=TEXT("")) {
    FString Relative;if(!O||!O->TryGetStringField(TEXT("file"),Relative)||!O->TryGetStringField(TEXT("sha256"),H)||!FootSha(H)||
       Relative.IsEmpty()||!FPaths::IsRelative(Relative)||Relative.Contains(TEXT(".."))||Relative.Contains(TEXT("\\"))||Relative.Contains(TEXT(":"))||(!Prefix.IsEmpty()&&!Relative.StartsWith(Prefix)))return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),P=FPaths::ConvertRelativePathToFull(Root/Relative);const int64 N=IFileManager::Get().FileSize(*P);
    return FPaths::IsUnderDirectory(P,Root)&&N>0&&N<=Limit&&FFileHelper::LoadFileToArray(B,*P)&&FootHash(B.GetData(),B.Num())==H;
}
bool FootJson(const TArray<uint8>& B,TSharedPtr<FJsonObject>& O){FString S;FFileHelper::BufferToString(S,B.GetData(),B.Num());return FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S),O)&&O.IsValid();}
bool FootNumber(const TSharedPtr<FJsonObject>& O,const TCHAR* K,double& V,double Min,double Max){return O&&O->TryGetNumberField(K,V)&&FMath::IsFinite(V)&&V>=Min&&V<=Max;}

bool FootVector(const TSharedPtr<FJsonObject>& O,const TCHAR* Key,FVector& V){const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!O||!O->TryGetArrayField(Key,A)||A->Num()!=3)return false;double C[3];for(int I=0;I<3;++I)if(!(*A)[I]->TryGetNumber(C[I])||!FMath::IsFinite(C[I]))return false;V=FVector(C[0],C[1],C[2]);return true;}
bool FootNativeSupport(const TSharedPtr<FJsonObject>& Support,ALandscape* Landscape,const TArray<float>& Grid,TSharedPtr<FJsonObject>& Result) {
    const TSharedPtr<FJsonObject> *Binding=nullptr,*ProofRef=nullptr;TArray<uint8> Bytes;FString Hash;double Version=0,W=0,H=0;FString Model;bool Actual=false;
    if(!Landscape||!TruthFootwayNonNanite(Landscape)||!Support->TryGetObjectField(TEXT("native_landscape"),Binding)||!(*Binding)->TryGetObjectField(TEXT("proof"),ProofRef)||!FootBytes(*ProofRef,2*1024*1024,Bytes,Hash))return false;
    TSharedPtr<FJsonObject> Proof;bool NonNanite=false;if(!FootJson(Bytes,Proof)||!FootNumber(Proof,TEXT("schema_version"),Version,1,1)||!Proof->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("native_landscape_mip0_footway_support_v1")||!Proof->TryGetBoolField(TEXT("actual_mip0_readback"),Actual)||!Actual||!Proof->TryGetBoolField(TEXT("non_nanite"),NonNanite)||!NonNanite||
       !FootNumber(Proof,TEXT("width"),W,64,2017)||!FootNumber(Proof,TEXT("height"),H,64,2017)||W!=H||W!=FMath::FloorToDouble(W)||int32(W-1)%63||Grid.Num()!=W*H)return false;
    FVector Origin,Scale;if(!FootVector(Proof,TEXT("origin_cm"),Origin)||!FootVector(Proof,TEXT("scale"),Scale)||!Origin.Equals(Landscape->GetActorLocation(),1e-8)||!Scale.Equals(Landscape->GetActorScale3D(),1e-8)||!Landscape->GetActorRotation().IsNearlyZero(1e-8)||Origin.Z!=0||Scale.X<=0||Scale.Y<=0||Scale.Z<=0)return false;
    TArray<TSharedPtr<FJsonValue>> Files;TArray<uint8> Encoded;
    for(const FString Key:{FString(TEXT("height_u16")),FString(TEXT("grid_f32_cm")),FString(TEXT("visibility_u8"))}){const TSharedPtr<FJsonObject>* Ref=nullptr;TArray<uint8> Data;FString Digest;const int32 Unit=Key==TEXT("height_u16")?2:Key==TEXT("grid_f32_cm")?4:1;
        if(!Proof->TryGetObjectField(Key,Ref)||!FootBytes(*Ref,17*1024*1024,Data,Digest)||Data.Num()!=W*H*Unit)return false;
        if(Key==TEXT("grid_f32_cm")&&(Data.Num()!=Grid.Num()*sizeof(float)||FMemory::Memcmp(Data.GetData(),Grid.GetData(),Data.Num())))return false;
        if(Key==TEXT("height_u16"))Encoded=MoveTemp(Data);auto F=MakeShared<FJsonObject>(**Ref);F->SetStringField(TEXT("saved_file"),TEXT("pedestrian_surfaces/native_support/")+Key+TEXT(".bin"));Files.Add(MakeShared<FJsonValueObject>(F));}
    for(int32 I=0;I<Grid.Num();++I){const int32 U=int32(Encoded[2*I])|(int32(Encoded[2*I+1])<<8);if(float((U-32768)*Scale.Z/128.)!=Grid[I])return false;}
    const TArray<TSharedPtr<FJsonValue>> *Packages=nullptr,*Components=nullptr;if(!Proof->TryGetArrayField(TEXT("packages"),Packages)||Packages->IsEmpty()||Packages->Num()>2049||!Proof->TryGetArrayField(TEXT("components"),Components)||Components->Num()!=Landscape->LandscapeComponents.Num()||Components->Num()!=FMath::Square(int32(W-1)/63))return false;
    TSet<FString> PackageNames;int64 PackageBytes=0;for(const auto& Value:*Packages){const auto P=Value->AsObject();FString Name,File,Digest;TArray<uint8> Data;if(!P||!P->TryGetStringField(TEXT("package"),Name)||!Name.StartsWith(TEXT("/Game/"))||Name.Contains(TEXT(".."))||PackageNames.Contains(Name)||!P->TryGetStringField(TEXT("file"),File))return false;
        const FString Stem=TEXT("Content/")+Name.Mid(6);if((File!=Stem+TEXT(".umap")&&File!=Stem+TEXT(".uasset"))||!FootBytes(P,512ll*1024*1024,Data,Digest,TEXT("Content/")))return false;PackageBytes+=Data.Num();if(PackageBytes>1024ll*1024*1024)return false;PackageNames.Add(Name);}
    if(!PackageNames.Contains(UWorld::RemovePIEPrefix(Landscape->GetOutermost()->GetName())))return false;
    TSet<FIntPoint> Seen;for(const auto& Value:*Components){const auto R=Value->AsObject();double X=0,Y=0,Q=0;FVector Location,ComponentScale;FString Heightmap;const TArray<TSharedPtr<FJsonValue>>* Weightmaps=nullptr;
        if(!FootNumber(R,TEXT("section_x"),X,0,W-64)||!FootNumber(R,TEXT("section_y"),Y,0,H-64)||X!=FMath::FloorToDouble(X)||Y!=FMath::FloorToDouble(Y)||int32(X)%63||int32(Y)%63||!FootNumber(R,TEXT("quads"),Q,63,63)||!FootVector(R,TEXT("world_location_cm"),Location)||!FootVector(R,TEXT("world_scale"),ComponentScale)||!R->TryGetStringField(TEXT("heightmap"),Heightmap)||!R->TryGetArrayField(TEXT("weightmaps"),Weightmaps))return false;
        const FIntPoint Key{int32(X),int32(Y)};if(Seen.Contains(Key))return false;Seen.Add(Key);ULandscapeComponent* Found=nullptr;for(ULandscapeComponent* C:Landscape->LandscapeComponents)if(C&&C->GetSectionBase()==Key)Found=C;
        if(!Found||Found->ComponentSizeQuads!=63||Found->SubsectionSizeQuads!=63||Found->NumSubsections!=1||!Found->GetHeightmap()||!PackageNames.Contains(UWorld::RemovePIEPrefix(Found->GetHeightmap()->GetOutermost()->GetName()))||UWorld::RemovePIEPrefix(Found->GetHeightmap()->GetPathName())!=Heightmap||!Found->GetComponentLocation().Equals(Location,1e-5)||!Found->GetComponentScale().Equals(ComponentScale,1e-8))return false;
        const auto& ActualWeightmaps=Found->GetWeightmapTextures(false);if(Weightmaps->Num()!=ActualWeightmaps.Num())return false;for(int32 I=0;I<Weightmaps->Num();++I)if(!ActualWeightmaps[I]||!PackageNames.Contains(UWorld::RemovePIEPrefix(ActualWeightmaps[I]->GetOutermost()->GetName()))||(*Weightmaps)[I]->AsString()!=UWorld::RemovePIEPrefix(ActualWeightmaps[I]->GetPathName()))return false;}
    Result=MakeShared<FJsonObject>();Result->SetObjectField(TEXT("source_proof"),*ProofRef);Result->SetStringField(TEXT("saved_proof_file"),TEXT("pedestrian_surfaces/native_support/proof.json"));Result->SetArrayField(TEXT("files"),Files);Result->SetArrayField(TEXT("actual_packages_verified"),*Packages);Result->SetBoolField(TEXT("actual_component_transforms_and_texture_identity_verified"),true);Result->SetStringField(TEXT("scope"),TEXT("Actual editor mip0 source readback, exact uncooked package bytes, component transform/texture identities and current CPU grid. No cooked/Pak or per-pixel GPU depth guarantee."));return true;
}
}

bool ATruthSimulation::BuildPedestrianSurfaces() {
    PedestrianSurfaceProof.Reset();PedestrianSurfacePayload.Empty();PedestrianSurfaceParent.Empty();PedestrianSurfaceSource.Empty();PedestrianSurfaceExclusions.Empty();
    if(!LoadedScene->HasField(TEXT("pedestrian_surfaces")))return true;
    TArray<UTruthFootwayLandscapeLease*> PendingLeases;
    for(const auto& Component:SceneComponents)if(auto* Held=Cast<UTruthFootwayLandscapeLease>(Component.Get()))PendingLeases.Add(Held);
    UTruthFootwayLandscapeLease* Lease=PendingLeases.Num()==1?PendingLeases[0]:nullptr;bool LeaseCommitted=false;
    ON_SCOPE_EXIT {if(!LeaseCommitted)for(auto* Pending:PendingLeases){SceneComponents.Remove(Pending);Pending->DestroyComponent();}};
    auto Fail=[&](){SetStatus(TEXT("Prepared pedestrian surfaces are invalid or use a different terrain mode. Reprepare this optional layer last for its actual runtime/native terrain mode and saved native support when required."));UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_PEDESTRIAN_SURFACES_REJECTED"));return false;};
    if(GrassHeightGrid.IsEmpty())return Fail();
    const TSharedPtr<FJsonObject>* Spec=nullptr;double Version=0;FString Mode,Model,PayloadHash;
    if(!LoadedScene->TryGetObjectField(TEXT("pedestrian_surfaces"),Spec)||!FootNumber(*Spec,TEXT("schema_version"),Version,1,1)||
       !(*Spec)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("mapped_linear_footways_v1")||!(*Spec)->TryGetStringField(TEXT("terrain_mode"),Mode)||(Mode!=TEXT("runtime")&&Mode!=TEXT("native"))||Mode!=(bNativeTerrainActive?TEXT("native"):TEXT("runtime"))||
       !FootBytes(*Spec,48*1024*1024,PedestrianSurfacePayload,PayloadHash,TEXT("data/pedestrian_surfaces/")))return Fail();
    const FString ActualMode=Mode;
    TSharedPtr<FJsonObject> NativeSupportReadback;
    TSharedPtr<FJsonObject> Payload,Parent;const TSharedPtr<FJsonObject> *ParentRef=nullptr,*SourceRef=nullptr,*Support=nullptr,*Meshes=nullptr,*Materials=nullptr;FString ParentHash,SourceHash;
    if(!FootJson(PedestrianSurfacePayload,Payload)||!FootNumber(Payload,TEXT("schema_version"),Version,1,1)||!Payload->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("mapped_linear_footways_v1")||
       !Payload->TryGetObjectField(TEXT("parent_scene"),ParentRef)||!FootBytes(*ParentRef,128ll*1024*1024,PedestrianSurfaceParent,ParentHash)||!FootJson(PedestrianSurfaceParent,Parent)||
       !Payload->TryGetObjectField(TEXT("source"),SourceRef)||!FootBytes(*SourceRef,32*1024*1024,PedestrianSurfaceSource,SourceHash)||
       !Payload->TryGetObjectField(TEXT("support"),Support)||!Payload->TryGetObjectField(TEXT("meshes"),Meshes)||!Payload->TryGetObjectField(TEXT("materials"),Materials))return Fail();
    if((*Meshes)->Values.Num()!=2||(*Materials)->Values.Num()!=2)return Fail();
    // Explicit additive scene contract; no source-currentness waiver/rebind.
    if(Parent->HasField(TEXT("pedestrian_surfaces"))||LoadedScene->Values.Num()!=Parent->Values.Num()+1)return Fail();
    for(const auto& Pair:Parent->Values){const auto Other=LoadedScene->TryGetField(FString(*Pair.Key));if(!Other||!FJsonValue::CompareEqual(*Pair.Value,*Other))return Fail();}
    // Geometry proposals are deliberately not admissible: the physical masks
    // and dependent inferred cover must have been regenerated before binding.
    const TSharedPtr<FJsonObject> *Regeneration=nullptr,*MaskRef=nullptr,*ParentMask=nullptr;bool TreesPreserved=false,InputsCompared=false;FString ExclusionHash;
    if(!Payload->TryGetObjectField(TEXT("vegetation_regeneration"),Regeneration)||
       !(*Regeneration)->TryGetBoolField(TEXT("mapped_and_unknown_tree_rows_preserved"),TreesPreserved)||!TreesPreserved||
       !(*Regeneration)->TryGetBoolField(TEXT("physical_support_and_obstacle_inputs_compared_unchanged"),InputsCompared)||!InputsCompared||
       !(*Regeneration)->TryGetObjectField(TEXT("mask_exclusions"),MaskRef)||!Parent->TryGetObjectField(TEXT("pedestrian_ground_exclusions"),ParentMask)||
       !FJsonValue::CompareEqual(FJsonValueObject(*MaskRef),FJsonValueObject(*ParentMask))||
       !FootNumber(*MaskRef,TEXT("schema_version"),Version,1,1)||!(*MaskRef)->TryGetStringField(TEXT("terrain_mode"),Mode)||Mode!=ActualMode||
       !FootBytes(*MaskRef,4*1024*1024,PedestrianSurfaceExclusions,ExclusionHash,TEXT("data/pedestrian_surfaces/exclusions/")))return Fail();
    TSharedPtr<FJsonObject> Exclusion;double Margin=0;
    if(!FootJson(PedestrianSurfaceExclusions,Exclusion)||!FootNumber(Exclusion,TEXT("schema_version"),Version,1,1)||
       !FootNumber(Exclusion,TEXT("vegetation_margin_m"),Margin,.55,4)||!Parent->HasField(TEXT("origin"))||!Exclusion->HasField(TEXT("origin"))||
       !FJsonValue::CompareEqual(*Parent->TryGetField(TEXT("origin")),*Exclusion->TryGetField(TEXT("origin"))))return Fail();
    FString GridHash,Encoding;double W=0,H=0,Offset=0;const TSharedPtr<FJsonObject>* Extent=nullptr;
    if(!(*Support)->TryGetStringField(TEXT("terrain_mode"),Mode)||Mode!=ActualMode||!(*Support)->TryGetStringField(TEXT("grid_encoding"),Encoding)||Encoding!=TEXT("little_endian_float32_centimetres")||
       !(*Support)->TryGetStringField(TEXT("grid_sha256"),GridHash)||GridHash!=FootHash(reinterpret_cast<const uint8*>(GrassHeightGrid.GetData()),GrassHeightGrid.Num()*sizeof(float))||
       !FootNumber(*Support,TEXT("grid_width"),W,2,2048)||W!=GrassTerrainWidth||!FootNumber(*Support,TEXT("grid_height"),H,2,2048)||H!=GrassTerrainHeight||
       !FootNumber(*Support,TEXT("visual_offset_m"),Offset,.005,.03))return Fail();
    if(!(*Support)->TryGetObjectField(TEXT("extent_m"),Extent))return Fail();
    for(const auto& Bound:TArray<TPair<FString,double>>{{TEXT("west_m"),GrassTerrainWest},{TEXT("east_m"),GrassTerrainEast},{TEXT("south_m"),GrassTerrainSouth},{TEXT("north_m"),GrassTerrainNorth}}) {
        double Actual=0;if(!FootNumber(*Extent,*Bound.Key,Actual,-50000,50000)||FMath::Abs(Actual-Bound.Value)>1e-8)return Fail();
    }
    if(bNativeTerrainActive){
        if(!FootNativeSupport(*Support,Cast<ALandscape>(NativeGroundLandscape.Get()),GrassHeightGrid,NativeSupportReadback))return Fail();
        // BuildTerrain acquired this exact lease before binding its MIDs.
        // A late SetForcedLOD would recreate them and invalidate strict proofs.
        if(!Lease||!Lease->IsHeldFor(Cast<ALandscape>(NativeGroundLandscape.Get())))return Fail();
    }else if(!PendingLeases.IsEmpty()||(*Support)->HasField(TEXT("native_landscape")))return Fail();
    // The raw SHA must name an actual retained receipt of this unchanged parent.
    const TSharedPtr<FJsonObject> *GroundEvidence=nullptr,*Mapped=nullptr;bool SourceMatches=false;FString Expected;
    if(Parent->TryGetObjectField(TEXT("ground_surface_evidence"),GroundEvidence)&&(*GroundEvidence)->TryGetObjectField(TEXT("source"),Mapped)&&(*Mapped)->TryGetStringField(TEXT("sha256"),Expected))SourceMatches=Expected==SourceHash;
    if(!SourceMatches&&Parent->TryGetObjectField(TEXT("source"),Mapped)&&(*Mapped)->TryGetStringField(TEXT("raw_sha256"),Expected))SourceMatches=Expected==SourceHash;
    if(!SourceMatches)return Fail();
    const TArray<TSharedPtr<FJsonValue>>* Ways=nullptr;if(!Payload->TryGetArrayField(TEXT("admitted_ways"),Ways)||Ways->Num()>512)return Fail();
    int64 TotalTriangles=0;double MaxError=0;TArray<TSharedPtr<FJsonValue>> Bindings;
    for(const FString FootRole:{FString(TEXT("concrete")),FString(TEXT("asphalt"))}) {
        const TSharedPtr<FJsonObject> *Mesh=nullptr,*MaterialRef=nullptr;const TArray<TSharedPtr<FJsonValue>> *Positions=nullptr,*Indices=nullptr;
        if(!(*Meshes)->TryGetObjectField(FootRole,Mesh)||!(*Materials)->TryGetObjectField(FootRole,MaterialRef)||!(*Mesh)->TryGetArrayField(TEXT("vertices"),Positions)||!(*Mesh)->TryGetArrayField(TEXT("triangles"),Indices)||Positions->Num()>450000||Indices->Num()%3)return Fail();
        TotalTriangles+=Indices->Num()/3;if(TotalTriangles>150000||Positions->Num()!=Indices->Num())return Fail();
        FString MaterialPath,MaterialFile,MaterialHash;TArray<uint8> MaterialBytes;
        if(!(*MaterialRef)->TryGetStringField(TEXT("path"),MaterialPath)||MaterialPath!=TEXT("/Game/Materials/M_Surface_")+FootRole+TEXT(".M_Surface_")+FootRole||
           !(*MaterialRef)->TryGetStringField(TEXT("file"),MaterialFile)||MaterialFile!=TEXT("Content/Materials/M_Surface_")+FootRole+TEXT(".uasset")||
           !FootBytes(*MaterialRef,8*1024*1024,MaterialBytes,MaterialHash,TEXT("Content/Materials/")))return Fail();
        auto* Surface=LoadObject<UMaterialInterface>(nullptr,*MaterialPath);if(!Surface||Surface->GetBlendMode()!=BLEND_Opaque)return Fail();
        TArray<FVector> V,N;TArray<FVector2D> UV;TArray<FProcMeshTangent> Tangents;TArray<int32> Tri;
        for(const auto& Value:*Positions){const TArray<TSharedPtr<FJsonValue>>* P=nullptr;if(!Value->TryGetArray(P)||P->Num()!=3)return Fail();double C[3];for(int I=0;I<3;++I)if(!(*P)[I]->TryGetNumber(C[I])||!FMath::IsFinite(C[I])||FMath::Abs(C[I])>50000)return Fail();
            if(C[0]<GrassTerrainWest-1e-6||C[0]>GrassTerrainEast+1e-6||C[1]<GrassTerrainSouth-1e-6||C[1]>GrassTerrainNorth+1e-6)return Fail();
            const double Error=FMath::Abs((C[2]-Offset)*100-RenderedTerrainHeight(C[0]*100,-C[1]*100))/100;MaxError=FMath::Max(MaxError,Error);if(Error>.002)return Fail();
            V.Add(FVector(C[0]*100,-C[1]*100,C[2]*100));UV.Add(FVector2D(C[0]/4,-C[1]/4));}
        for(int32 I=0;I<Indices->Num();++I){double Index=0;if(!(*Indices)[I]->TryGetNumber(Index)||Index!=I||Index<0||Index>=V.Num())return Fail();Tri.Add(I);}
        for(int32 I=0;I<Tri.Num();I+=3){const FVector Normal=FVector::CrossProduct(V[I+2]-V[I],V[I+1]-V[I]).GetSafeNormal();if(Normal.Z<=0)return Fail();
            const FVector Center=(V[I]+V[I+1]+V[I+2])/3;const double Error=FMath::Abs(Center.Z-Offset*100-RenderedTerrainHeight(Center.X,Center.Y))/100;MaxError=FMath::Max(MaxError,Error);if(Error>.002)return Fail();
            const FVector T=(FVector::ForwardVector-Normal*Normal.X).GetSafeNormal();for(int J=0;J<3;++J){N.Add(Normal);Tangents.Add(FProcMeshTangent(T,false));}}
        if(V.IsEmpty())continue;
        auto Parts=TruthPartitionMesh(this,RootComponent,V,Tri,N,UV,Tangents,false);int64 ActualTriangles=0;
        for(auto* Part:Parts){Part->SetMaterial(0,Surface);Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);SceneComponents.Add(Part);TruthRegisterGroundLayer(Part);const auto* Section=Part->GetProcMeshSection(0);if(!Section||Part->GetMaterial(0)!=Surface)return Fail();ActualTriangles+=Section->ProcIndexBuffer.Num()/3;}
        if(ActualTriangles!=Tri.Num()/3)return Fail();
        auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("material"),MaterialPath);R->SetStringField(TEXT("role"),FootRole);R->SetNumberField(TEXT("actual_triangles"),ActualTriangles);R->SetNumberField(TEXT("components"),Parts.Num());R->SetStringField(TEXT("material_package_sha256"),MaterialHash);Bindings.Add(MakeShared<FJsonValueObject>(R));
    }
    double DeclaredTriangles=0,DeclaredWays=0;if(!FootNumber(*Spec,TEXT("triangles"),DeclaredTriangles,0,150000)||DeclaredTriangles!=TotalTriangles||!FootNumber(*Spec,TEXT("ways"),DeclaredWays,0,512)||DeclaredWays!=Ways->Num())return Fail();
    PedestrianSurfaceProof=MakeShared<FJsonObject>();PedestrianSurfaceProof->SetNumberField(TEXT("schema_version"),1);PedestrianSurfaceProof->SetStringField(TEXT("model"),TEXT("mapped_linear_footways_v1"));
    PedestrianSurfaceProof->SetStringField(TEXT("payload_file"),TEXT("pedestrian_surfaces/payload.json"));PedestrianSurfaceProof->SetStringField(TEXT("payload_sha256"),PayloadHash);
    PedestrianSurfaceProof->SetStringField(TEXT("parent_scene_file"),TEXT("pedestrian_surfaces/parent_scene.json"));PedestrianSurfaceProof->SetStringField(TEXT("parent_scene_sha256"),ParentHash);
    PedestrianSurfaceProof->SetStringField(TEXT("source_file"),TEXT("pedestrian_surfaces/source.bin"));PedestrianSurfaceProof->SetStringField(TEXT("source_sha256"),SourceHash);
    PedestrianSurfaceProof->SetStringField(TEXT("exclusion_file"),TEXT("pedestrian_surfaces/exclusions.json"));PedestrianSurfaceProof->SetStringField(TEXT("exclusion_sha256"),ExclusionHash);PedestrianSurfaceProof->SetBoolField(TEXT("regenerated_physical_mask_contract_present"),true);
    PedestrianSurfaceProof->SetStringField(TEXT("actual_terrain_mode"),ActualMode);PedestrianSurfaceProof->SetStringField(TEXT("actual_grid_sha256"),GridHash);PedestrianSurfaceProof->SetNumberField(TEXT("max_support_readback_error_m"),MaxError);
    PedestrianSurfaceProof->SetNumberField(TEXT("ways"),Ways->Num());PedestrianSurfaceProof->SetNumberField(TEXT("triangles"),TotalTriangles);PedestrianSurfaceProof->SetArrayField(TEXT("bindings"),Bindings);
    if(bNativeTerrainActive){PedestrianSurfaceProof->SetObjectField(TEXT("native_landscape_readback"),NativeSupportReadback);PedestrianSurfaceProof->SetObjectField(TEXT("native_lod_lease"),Lease->Describe());}
    auto NativeSources=MakeShared<FJsonObject>();
    TArray<FString> SourceFiles{TEXT("Source/TruthTracks/TruthPedestrianSurfaces.cpp"),TEXT("Source/TruthTracks/TruthSimulation.cpp"),TEXT("Source/TruthTracks/TruthSimulation.h")};
    if(bNativeTerrainActive)SourceFiles.Append({TEXT("Source/TruthTracks/TruthFootwayLandscapeLease.h"),TEXT("Source/TruthTracks/TruthFootwayLandscapeLease.cpp"),TEXT("Source/TruthTracks/TruthGrass.cpp")});
    for(const FString File:SourceFiles) {
        TArray<uint8> Bytes;const FString Full=FPaths::ProjectDir()/File;const int64 Size=IFileManager::Get().FileSize(*Full);
        if(Size<=0||Size>2*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Full))return Fail();NativeSources->SetStringField(File,FootHash(Bytes.GetData(),Bytes.Num()));
    }
    PedestrianSurfaceProof->SetObjectField(TEXT("native_source_sha256"),NativeSources);
    PedestrianSurfaceProof->SetStringField(TEXT("scope"),TEXT("Static CPU material/count/selected-terrain-height readbacks and unchanged parent scene; source reconstruction/obstacle clipping are offline producer checks. No traffic contact, crowd routing, surveyed curb or GPU depth guarantee."));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PEDESTRIAN_SURFACES_READY ways=%d triangles=%lld error_m=%.9g"),Ways->Num(),TotalTriangles,MaxError);LeaseCommitted=true;return true;
}

bool ATruthSimulation::SavePedestrianSurfaces(const FString& Directory,const TSharedPtr<FJsonObject>& Manifest) const {
    if(!LoadedScene->HasField(TEXT("pedestrian_surfaces")))return true;if(!PedestrianSurfaceProof)return false;
    const FString Folder=Directory/TEXT("pedestrian_surfaces");if(!IFileManager::Get().MakeDirectory(*Folder,true))return false;
    if(!FFileHelper::SaveArrayToFile(PedestrianSurfacePayload,*(Folder/TEXT("payload.json")))||!FFileHelper::SaveArrayToFile(PedestrianSurfaceParent,*(Folder/TEXT("parent_scene.json")))||!FFileHelper::SaveArrayToFile(PedestrianSurfaceSource,*(Folder/TEXT("source.bin")))||!FFileHelper::SaveArrayToFile(PedestrianSurfaceExclusions,*(Folder/TEXT("exclusions.json"))))return false;
    if(bNativeTerrainActive){
        UTruthFootwayLandscapeLease* Lease=nullptr;for(auto C:SceneComponents)if(auto* Candidate=Cast<UTruthFootwayLandscapeLease>(C))Lease=Candidate;
        if(!Lease||!Lease->IsHeld())return false;TSharedPtr<FJsonObject> Payload,Readback;const TSharedPtr<FJsonObject>* Support=nullptr;
        if(!FootJson(PedestrianSurfacePayload,Payload)||!Payload->TryGetObjectField(TEXT("support"),Support)||!FootNativeSupport(*Support,Cast<ALandscape>(NativeGroundLandscape.Get()),GrassHeightGrid,Readback))return false;
        const auto Ref=Readback->GetObjectField(TEXT("source_proof"));TArray<uint8> Bytes;FString Hash;if(!FootBytes(Ref,2*1024*1024,Bytes,Hash))return false;
        const FString NativeFolder=Folder/TEXT("native_support");if(!IFileManager::Get().MakeDirectory(*NativeFolder,true)||!FFileHelper::SaveArrayToFile(Bytes,*(NativeFolder/TEXT("proof.json"))))return false;
        for(const auto& V:Readback->GetArrayField(TEXT("files"))){const auto R=V->AsObject();if(!FootBytes(R,17*1024*1024,Bytes,Hash)||!FFileHelper::SaveArrayToFile(Bytes,*(Directory/R->GetStringField(TEXT("saved_file")))))return false;}
        PedestrianSurfaceProof->SetObjectField(TEXT("native_landscape_readback"),Readback);PedestrianSurfaceProof->SetObjectField(TEXT("native_lod_lease"),Lease->Describe());
    }
    auto* Appearance=FindComponentByClass<UTruthGroundRoleCoverage>();const auto Ground=LoadedScene->GetObjectField(TEXT("ground_materials"));
    if(Ground->HasField(TEXT("appearance_coverage"))&&(!Appearance||!Appearance->Save(Directory,Manifest)))return false;
    Manifest->SetObjectField(TEXT("pedestrian_surface_runtime"),PedestrianSurfaceProof);return true;
}
