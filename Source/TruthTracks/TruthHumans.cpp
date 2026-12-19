#include "TruthSimulation.h"
#include "ProceduralMeshComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/ScopeExit.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END
namespace {
const TCHAR* HumanRoles[]={TEXT("shirt"),TEXT("trousers"),TEXT("skin"),TEXT("hair"),TEXT("shoe")};
FString HumanHash(const TArray<uint8>& Bytes){uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();}
bool HumanJson(const FString& Path,int64 Limit,TSharedPtr<FJsonObject>& Object,FString& Text,FString& Hash) {
    TArray<uint8> Bytes;
    if(IFileManager::Get().FileSize(*Path)>Limit||!FFileHelper::LoadFileToArray(Bytes,*Path)||!FFileHelper::LoadFileToString(Text,*Path)||
       !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Object)||!Object)return false;
    Hash=HumanHash(Bytes);return true;
}
bool HumanVector(const TSharedPtr<FJsonValue>& Value,FVector& Out) {
    const TArray<TSharedPtr<FJsonValue>>* Array=nullptr;double V[3];
    if(!Value||!Value->TryGetArray(Array)||Array->Num()!=3)return false;
    for(int32 I=0;I<3;++I)if(!(*Array)[I]->TryGetNumber(V[I])||!FMath::IsFinite(V[I])||FMath::Abs(V[I])>1e6)return false;
    Out=FVector(V[0],V[1],V[2]);return true;
}
FVector HumanNative(FVector V){return FVector(V.X*100,-V.Y*100,V.Z*100);}
bool ValidHumanGeometry(const TSharedPtr<FJsonObject>& Asset,const TMap<FString,int32>& JointIndices) {
    const TSharedPtr<FJsonObject> *Lods=nullptr,*Middle=nullptr;
    const TArray<TSharedPtr<FJsonValue>>* Parts=nullptr;
    if(!Asset->TryGetObjectField(TEXT("lods"),Lods)||!(*Lods)->TryGetObjectField(TEXT("middle"),Middle)||
       !Asset->TryGetArrayField(TEXT("parts"),Parts)||Parts->IsEmpty()||Parts->Num()>32)return false;
    for(const TCHAR* Kind:{TEXT("capsule"),TEXT("ellipsoid"),TEXT("foot")}) {
        const TSharedPtr<FJsonObject>* Geometry=nullptr;const TArray<TSharedPtr<FJsonValue>> *Vertices=nullptr,*Triangles=nullptr;
        if(!(*Middle)->TryGetObjectField(Kind,Geometry)||!(*Geometry)->TryGetArrayField(TEXT("vertices"),Vertices)||Vertices->Num()<4||Vertices->Num()>512||
           !(*Geometry)->TryGetArrayField(TEXT("triangles"),Triangles)||Triangles->IsEmpty()||Triangles->Num()>1024)return false;
        for(const auto& Value:*Vertices){FVector V;if(!HumanVector(Value,V)||V.GetAbsMax()>2)return false;}
        for(const auto& Value:*Triangles){const TArray<TSharedPtr<FJsonValue>>* Indices=nullptr;if(!Value->TryGetArray(Indices)||Indices->Num()!=3)return false;for(const auto& Index:*Indices){double N=0;if(!Index->TryGetNumber(N)||!FMath::IsFinite(N)||N!=FMath::FloorToDouble(N)||N<0||N>=Vertices->Num())return false;}}
    }
    for(const auto& Value:*Parts) {
        const auto Part=Value->AsObject();FString Kind,SurfaceRole;
        if(!Part||!Part->TryGetStringField(TEXT("kind"),Kind)||!Part->TryGetStringField(TEXT("role"),SurfaceRole))return false;
        bool KnownRole=false;for(const TCHAR* Name:HumanRoles)KnownRole|=SurfaceRole==Name;if(!KnownRole)return false;
        if(Kind==TEXT("segment")) {
            FString From,To;double Extension=0;const TArray<TSharedPtr<FJsonValue>>* Radii=nullptr;
            if(!Part->TryGetStringField(TEXT("from"),From)||!Part->TryGetStringField(TEXT("to"),To)||From==To||!JointIndices.Contains(From)||!JointIndices.Contains(To)||
               !Part->TryGetNumberField(TEXT("extension_m"),Extension)||!FMath::IsFinite(Extension)||Extension<0||Extension>.1||!Part->TryGetArrayField(TEXT("radius_xy_m"),Radii)||Radii->Num()!=2)return false;
            for(const auto& Radius:*Radii){double R=0;if(!Radius->TryGetNumber(R)||!FMath::IsFinite(R)||R<=0||R>.5)return false;}
        }else if(Kind==TEXT("ellipsoid")) {
            FString Joint;FVector Radii,Offset;
            if(!Part->TryGetStringField(TEXT("joint"),Joint)||!JointIndices.Contains(Joint)||!HumanVector(Part->TryGetField(TEXT("radius_xyz_m")),Radii)||Radii.GetMin()<=0||Radii.GetMax()>.5||
               !HumanVector(Part->TryGetField(TEXT("offset_m")),Offset)||Offset.GetAbsMax()>.5)return false;
        }else if(Kind==TEXT("foot")) {FString Side;if(!Part->TryGetStringField(TEXT("side"),Side)||(Side!=TEXT("left")&&Side!=TEXT("right")))return false;}
        else return false;
    }
    return true;
}
}

bool ATruthSimulation::LoadHumans(bool Recording) {
    if(!LoadCrowd(Recording))return false;
    if(!LoadWildlife(Recording))return false;   // wildlife v1 (needs the crowd for leashed dogs / people threats)
    ResetRiderAttachments();
    HumanPoseFile.Reset();HumanRenderSampleFile.Reset();
    for(auto& Human:Humans)if(Human.Mesh){SceneComponents.Remove(Human.Mesh);Human.Mesh->DestroyComponent();}
    for(auto& Human:Humans)if(Human.SkeletalMesh){SceneComponents.Remove(Human.SkeletalMesh);Human.SkeletalMesh->DestroyComponent();}
    Humans.Empty();HumanGeometry.Reset();HumanClipMetadata.Reset();HumanJointIndices.Empty();HumanTimeS=0;
    bool RiderLoadCommitted=false;
    ON_SCOPE_EXIT {if(!RiderLoadCommitted)ResetRiderAttachments();};
    FString Requested;
    if(bUiPeopleOverride) {
        if(ScenePeopleCount==0)return true;
        Requested=PreparedPeopleClipPath;
        if(Requested.IsEmpty())return false;
    }else if(!FParse::Value(FCommandLine::Get(),TEXT("TTHumanClip="),Requested))return true;
    HumanClipPath=FPaths::ConvertRelativePathToFull(Requested);
    TSharedPtr<FJsonObject> Clip;
    if(!HumanJson(HumanClipPath,64ll*1024*1024,Clip,HumanClipText,HumanClipHash))return false;
    FString Format,SceneHash,AssetRelative,AssetHash;double Version=0;
    if(!Clip->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!Clip->TryGetStringField(TEXT("format"),Format)||Format!=TEXT("truthtracks_human_clip_v1")||
       !Clip->TryGetStringField(TEXT("scene_sha256"),SceneHash)||!Clip->TryGetNumberField(TEXT("duration_s"),HumanClipDurationS)||
       !Clip->TryGetNumberField(TEXT("sample_hz"),HumanSampleHz)||!FMath::IsFinite(HumanClipDurationS)||HumanClipDurationS<.1||HumanClipDurationS>120||
       !FMath::IsFinite(HumanSampleHz)||HumanSampleHz<30||HumanSampleHz>120||HumanSampleHz!=FMath::FloorToDouble(HumanSampleHz)||
       !Clip->TryGetStringField(TEXT("asset_file"),AssetRelative)||!Clip->TryGetStringField(TEXT("asset_sha256"),AssetHash))return false;
    FTCHARToUTF8 SceneBytes(*LoadedSceneText);TArray<uint8> Bytes;Bytes.Append(reinterpret_cast<const uint8*>(SceneBytes.Get()),SceneBytes.Length());
    if(SceneHash!=HumanHash(Bytes)||(Recording&&HumanClipDurationS+1e-8<DurationS)){SetStatus(TEXT("Human motion does not match this scene or recording duration. Prepare its routes again."));return false;}
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    const FString AssetPath=FPaths::ConvertRelativePathToFull(Root/AssetRelative);FString ActualHash;
    if(!FPaths::IsUnderDirectory(AssetPath,Root/TEXT("data/assets/humans"))||!HumanJson(AssetPath,2ll*1024*1024,HumanGeometry,HumanGeometryText,ActualHash)||ActualHash!=AssetHash)return false;
    FString License;
    if(!HumanGeometry->TryGetStringField(TEXT("license"),License)||License!=TEXT("CC0-1.0"))return false;
    const TArray<TSharedPtr<FJsonValue>> *Names=nullptr,*Actors=nullptr,*Frames=nullptr;
    if(!Clip->TryGetArrayField(TEXT("joint_names"),Names)||Names->Num()!=15||!Clip->TryGetArrayField(TEXT("actors"),Actors)||Actors->IsEmpty()||Actors->Num()>64||
       !Clip->TryGetArrayField(TEXT("frames"),Frames)||Frames->Num()!=FMath::RoundToInt(HumanClipDurationS*HumanSampleHz)+1)return false;
    for(int32 I=0;I<Names->Num();++I){FString Name;if(!(*Names)[I]->TryGetString(Name)||Name.IsEmpty()||HumanJointIndices.Contains(Name))return false;HumanJointIndices.Add(Name,I);}
    for(const FString& Name:TArray<FString>{TEXT("pelvis"),TEXT("neck"),TEXT("head"),TEXT("hip_left"),TEXT("hip_right"),TEXT("knee_left"),TEXT("knee_right"),TEXT("ankle_left"),TEXT("ankle_right"),TEXT("shoulder_left"),TEXT("shoulder_right"),TEXT("elbow_left"),TEXT("elbow_right"),TEXT("hand_left"),TEXT("hand_right")})if(!HumanJointIndices.Contains(Name))return false;
    if(!ValidHumanGeometry(HumanGeometry,HumanJointIndices)||!BaseMaterial)return false;
    TSet<FString> Ids;
    for(const auto& Value:*Actors) {
        const auto Actor=Value->AsObject();FTruthHuman Human;double Stature=0;const TSharedPtr<FJsonObject>* Palette=nullptr;
        if(!Actor||!Actor->TryGetStringField(TEXT("id"),Human.Id)||Human.Id.IsEmpty()||Human.Id.Len()>64||Human.Id.Contains(TEXT(","))||Human.Id.Contains(TEXT("\n"))||Ids.Contains(Human.Id)||
           !Actor->TryGetNumberField(TEXT("stature_m"),Stature)||!FMath::IsFinite(Stature)||Stature<1.4||Stature>2.05||!Actor->TryGetObjectField(TEXT("palette"),Palette))return false;
        Ids.Add(Human.Id);Human.Scale=Stature/1.75;
        for(const TCHAR* SurfaceRole:HumanRoles){FVector Color;if(!HumanVector((*Palette)->TryGetField(SurfaceRole),Color)||Color.GetMin()<0||Color.GetMax()>1)return false;Human.Palette.Add(SurfaceRole,FLinearColor(Color.X,Color.Y,Color.Z));}
        if(!LoadRiderAttachment(Human,Humans.Num(),Actor,Clip))return false;
        Humans.Add(MoveTemp(Human));
    }
    for(int32 ClipFrame=0;ClipFrame<Frames->Num();++ClipFrame) {
        const auto Entry=(*Frames)[ClipFrame]->AsObject();double Time=0;const TArray<TSharedPtr<FJsonValue>>* Poses=nullptr;
        if(!Entry||!Entry->TryGetNumberField(TEXT("time_s"),Time)||!FMath::IsFinite(Time)||FMath::Abs(Time-ClipFrame/HumanSampleHz)>1e-7||!Entry->TryGetArrayField(TEXT("actors"),Poses)||Poses->Num()!=Humans.Num())return false;
        for(int32 I=0;I<Humans.Num();++I) {
            const auto Source=(*Poses)[I]->AsObject();FTruthHumanPose Pose;const TArray<TSharedPtr<FJsonValue>> *Joints=nullptr,*Feet=nullptr;
            if(!Source||!Source->TryGetArrayField(TEXT("joints"),Joints)||Joints->Num()!=15||!Source->TryGetNumberField(TEXT("yaw_rad"),Pose.Yaw)||!FMath::IsFinite(Pose.Yaw)||
               !Source->TryGetArrayField(TEXT("feet"),Feet)||Feet->Num()!=2||!Source->TryGetStringField(TEXT("state"),Pose.State)||(Pose.State!=TEXT("walk")&&Pose.State!=TEXT("idle")&&!(Humans[I].RiderIndex!=INDEX_NONE&&(Pose.State==TEXT("motorcycle_seated")||(RiderAttachments[Humans[I].RiderIndex].Bicycle&&Pose.State==TEXT("bicycle_pedaling"))))))return false;
            for(const auto& Joint:*Joints){FVector P;if(!HumanVector(Joint,P))return false;Pose.JointsM.Add(P);}
            for(int32 Side=0;Side<2;++Side){const auto Foot=(*Feet)[Side]->AsObject();if(!Foot||!HumanVector(Foot->TryGetField(TEXT("sole_enu_m")),Pose.FeetM[Side])||!Foot->TryGetNumberField(TEXT("yaw_rad"),Pose.FootYaw[Side])||!FMath::IsFinite(Pose.FootYaw[Side])||!Foot->TryGetBoolField(TEXT("stance"),Pose.Stance[Side]))return false;}
            if(!LoadRiderRoot(Humans[I],Source))return false;
            Humans[I].Frames.Add(MoveTemp(Pose));
        }
    }
    // Retain the small source metadata, without duplicating the large sample
    // array in every run manifest. The exact immutable clip is preserved once.
    HumanClipMetadata=MakeShared<FJsonObject>();
    for(const auto& Pair:Clip->Values)if(FString(*Pair.Key)!=TEXT("frames"))HumanClipMetadata->SetField(FString(*Pair.Key),Pair.Value);
    if(!LoadHumanSkeletalAsset()||!BuildRiderVisuals())return false;
    for(auto& Human:Humans) {
        if(HumanSkeletalAsset){if(!BuildHumanSkeletalMesh(Human,int32(&Human-Humans.GetData())))return false;continue;}
        Human.Mesh=NewObject<UProceduralMeshComponent>(this);Human.Mesh->SetMobility(EComponentMobility::Movable);Human.Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Human.Mesh->bUseAsyncCooking=false;Human.Mesh->SetRenderCustomDepth(true);Human.Mesh->SetCustomDepthStencilValue(200+(&Human-Humans.GetData())%54);
        Human.Mesh->RegisterComponent();SceneComponents.Add(Human.Mesh);
        for(int32 SurfaceRole=0;SurfaceRole<UE_ARRAY_COUNT(HumanRoles);++SurfaceRole){auto* Material=UMaterialInstanceDynamic::Create(BaseMaterial,this);Material->SetVectorParameterValue(TEXT("BaseColor"),Human.Palette[HumanRoles[SurfaceRole]]);Human.Mesh->SetMaterial(SurfaceRole,Material);}
    }
    UpdateHumans(0);RiderLoadCommitted=true;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_HUMAN_CLIP_LOADED actors=%d hz=%.0f duration=%.3f sha256=%s"),Humans.Num(),HumanSampleHz,HumanClipDurationS,*HumanClipHash);
    return true;
}

FTruthHumanPose ATruthSimulation::HumanPoseAt(const FTruthHuman& Human,double TimeS) const {
    const double Sample=FMath::Clamp(TimeS,0.,HumanClipDurationS)*HumanSampleHz;
    const int32 A=FMath::Min(FMath::FloorToInt(Sample),Human.Frames.Num()-2);const double U=Sample-A;
    const auto& First=Human.Frames[A];const auto& Last=Human.Frames[A+1];FTruthHumanPose Result=First;
    Result.Yaw=First.Yaw+FMath::FindDeltaAngleRadians(First.Yaw,Last.Yaw)*U;
    for(int32 I=0;I<15;++I)Result.JointsM[I]=FMath::Lerp(First.JointsM[I],Last.JointsM[I],U);
    for(int32 Side=0;Side<2;++Side){Result.FeetM[Side]=FMath::Lerp(First.FeetM[Side],Last.FeetM[Side],U);Result.FootYaw[Side]=First.FootYaw[Side]+FMath::FindDeltaAngleRadians(First.FootYaw[Side],Last.FootYaw[Side])*U;Result.Stance[Side]=First.Stance[Side]&&Last.Stance[Side];}
    return AttachRiderPose(Human,MoveTemp(Result),TimeS);
}

void ATruthSimulation::UpdateHumans(double TimeS) {
    UpdateCrowd(TimeS);
    UpdateWildlife(TimeS);
    HumanTimeS=FMath::Clamp(TimeS,0.,HumanClipDurationS);
    if(!UpdateRiderVisuals(TimeS))return;
    if(Humans.IsEmpty()||!HumanGeometry)return;
    const auto Lods=HumanGeometry->GetObjectField(TEXT("lods"))->GetObjectField(TEXT("middle"));
    for(auto& Human:Humans) {
        if(Human.SkeletalMesh){if(!UpdateHumanSkeletalMesh(Human,HumanPoseAt(Human,HumanTimeS)))bDatasetWriteError=true;continue;}
        if(!Human.Mesh)continue;
        const auto Pose=HumanPoseAt(Human,HumanTimeS);const FVector Forward(FMath::Cos(Pose.Yaw),FMath::Sin(Pose.Yaw),0);
        struct FSection{TArray<FVector> Vertices,Normals;TArray<int32> Triangles;TArray<FVector2D> Uvs;TArray<FLinearColor> Colors;TArray<FProcMeshTangent> Tangents;};
        FSection Sections[5];
        for(const auto& Value:HumanGeometry->GetArrayField(TEXT("parts"))) {
            const auto Part=Value->AsObject();const FString Kind=Part->GetStringField(TEXT("kind")),SurfaceRole=Part->GetStringField(TEXT("role"));
            int32 Section=0;for(;Section<5&&SurfaceRole!=HumanRoles[Section];++Section){}if(Section==5)continue;
            auto& Output=Sections[Section];const int32 Start=Output.Vertices.Num();
            FVector Origin,X=FVector::ForwardVector,Y=FVector::RightVector,Z=FVector::UpVector,Scale=FVector::OneVector;FString MeshKind;
            if(Kind==TEXT("segment")) {
                const FVector A=Pose.JointsM[HumanJointIndices[Part->GetStringField(TEXT("from"))]],B=Pose.JointsM[HumanJointIndices[Part->GetStringField(TEXT("to"))]];
                Z=(B-A).GetSafeNormal();X=Forward-Z*FVector::DotProduct(Forward,Z);if(X.IsNearlyZero())X=FVector::UpVector-Z*Z.Z;X.Normalize();Y=FVector::CrossProduct(Z,X).GetSafeNormal();
                const auto Radii=Part->GetArrayField(TEXT("radius_xy_m"));const double Extension=Part->GetNumberField(TEXT("extension_m"))*Human.Scale;
                Origin=A-Z*Extension;Scale=FVector(Radii[0]->AsNumber()*Human.Scale,Radii[1]->AsNumber()*Human.Scale,(B-A).Length()+2*Extension);MeshKind=TEXT("capsule");
            }else if(Kind==TEXT("ellipsoid")) {
                FVector Offset;HumanVector(Part->TryGetField(TEXT("offset_m")),Offset);HumanVector(Part->TryGetField(TEXT("radius_xyz_m")),Scale);Scale*=Human.Scale;
                Origin=Pose.JointsM[HumanJointIndices[Part->GetStringField(TEXT("joint"))]]+Offset*Human.Scale;MeshKind=TEXT("ellipsoid");
            }else {
                const int32 Side=Part->GetStringField(TEXT("side"))==TEXT("left")?0:1;Origin=Pose.FeetM[Side];X=FVector(FMath::Cos(Pose.FootYaw[Side]),FMath::Sin(Pose.FootYaw[Side]),0);Y=FVector(-X.Y,X.X,0);Scale=FVector(Human.Scale);MeshKind=TEXT("foot");
            }
            const auto Geometry=Lods->GetObjectField(MeshKind);
            for(const auto& Vertex:Geometry->GetArrayField(TEXT("vertices"))){FVector V;HumanVector(Vertex,V);Output.Vertices.Add(HumanNative(Origin+X*(V.X*Scale.X)+Y*(V.Y*Scale.Y)+Z*(V.Z*Scale.Z)));Output.Uvs.Add(FVector2D::ZeroVector);}
            for(const auto& Triangle:Geometry->GetArrayField(TEXT("triangles"))){const auto Indices=Triangle->AsArray();Output.Triangles.Append({Start+int32(Indices[0]->AsNumber()),Start+int32(Indices[2]->AsNumber()),Start+int32(Indices[1]->AsNumber())});}
        }
        for(int32 I=0;I<5;++I) {
            auto& Data=Sections[I];Data.Normals.Init(FVector::ZeroVector,Data.Vertices.Num());
            for(int32 T=0;T<Data.Triangles.Num();T+=3){const int32 A=Data.Triangles[T],B=Data.Triangles[T+1],C=Data.Triangles[T+2];const FVector N=FVector::CrossProduct(Data.Vertices[B]-Data.Vertices[A],Data.Vertices[C]-Data.Vertices[A]).GetSafeNormal();for(int32 Index:{A,B,C})Data.Normals[Index]+=N;}
            for(auto& Normal:Data.Normals)Normal.Normalize();
            if(!Human.Mesh->GetProcMeshSection(I))Human.Mesh->CreateMeshSection_LinearColor(I,Data.Vertices,Data.Triangles,Data.Normals,Data.Uvs,Data.Colors,Data.Tangents,false);
            else Human.Mesh->UpdateMeshSection_LinearColor(I,Data.Vertices,Data.Normals,Data.Uvs,Data.Colors,Data.Tangents);
        }
    }
}

bool ATruthSimulation::SaveHumanProvenance() {
    if(!SaveCrowdProvenance())return false;
    if(!SaveWildlifeProvenance())return false;
    if(Humans.IsEmpty())return true;
    if(!SaveRiderProvenance())return false;
    if(!FFileHelper::SaveStringToFile(HumanClipText,*(RunDirectory/TEXT("human_motion.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)||
       !FFileHelper::SaveStringToFile(HumanGeometryText,*(RunDirectory/TEXT("human_geometry.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
    auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("clip_file"),TEXT("human_motion.json"));Proof->SetStringField(TEXT("clip_sha256"),HumanClipHash);Proof->SetObjectField(TEXT("prepared_metadata"),HumanClipMetadata);
    if(bUiPeopleOverride&&PreparedPeopleJobStatus)Proof->SetObjectField(TEXT("scene_people_ui_preparation"),PreparedPeopleJobStatus);
    Proof->SetStringField(TEXT("native_interpolation"),TEXT("Linear 30-120Hz joint/sole position and shortest-arc yaw interpolation at actual explicit shutter time; approximate landmark playback, not exact continuous biomechanics. Frozen middle LOD: 648 triangles per person."));
    Proof->SetStringField(TEXT("behaviour_scope"),TEXT("Supplied scene-bound routes and prepared walk/idle schedules only. Native avoidance, free navigation and terrain replanning are not enabled. Explicit fixed-peg motorcycle attachments, when supplied, are reported separately under rider_attachments."));
    Proof->SetStringField(TEXT("render_sample_audit"),HumanSkeletalAsset?TEXT("Actual component bone-head readbacks at every shutter recorded in engine log; no GPU skinning/mesh-shoe clearance proof. Image inspection remains required."):TEXT("human_render_samples.csv reads actual component shoe-section vertices at each recorded shutter time, not just requested pose data. This verifies CPU component submission; image inspection remains required."));
    if(HumanSkeletalAsset) {
        Proof->SetStringField(TEXT("skeletal_import_proof_sha256"),HumanSkeletalProofHash);Proof->SetObjectField(TEXT("skeletal_asset"),HumanSkeletalAsset);
        Proof->SetBoolField(TEXT("skeletal_source_package_hashes_verified"),true);
        Proof->SetStringField(TEXT("native_interpolation"),TEXT("120/60/30Hz landmark interpolation drives original19-bone poseable normal-human rig. Actual imported reference skeleton controls rest axes. Uniform actor size matches prepared stature. No facial, finger or cloth simulation."));
        if(!FFileHelper::SaveStringToFile(HumanSkeletalProofText,*(RunDirectory/TEXT("human_skeletal_import.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
    }
    RunManifest->SetObjectField(TEXT("human_motion"),Proof);
    HumanPoseFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("human_poses.jsonl"))));
    if(bExportRgb&&!HumanSkeletalAsset) {
        HumanRenderSampleFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("human_render_samples.csv"))));
        if(!HumanRenderSampleFile)return false;
        const FString Header=TEXT("frame,sample,time_s,actual_human_time_s,target_id,mesh_visible,triangles,finite_vertices,left_sole_mean_e_m,left_sole_mean_n_m,left_sole_mean_u_m,right_sole_mean_e_m,right_sole_mean_n_m,right_sole_mean_u_m,max_sole_mean_error_m,readback_passed\n");
        FTCHARToUTF8 Bytes(*Header);HumanRenderSampleFile->Serialize((void*)Bytes.Get(),Bytes.Length());
    }
    return bool(HumanPoseFile);
}

void ATruthSimulation::SampleHumans(double TimeS,FString& TrackLines) {
    SampleCrowd(TimeS);
    SampleWildlife(TimeS);
    if(Humans.IsEmpty())return;
    // Track poses use the same explicit supported root; finite differences
    // evaluate neighbouring roots without moving submitted components.
    UpdateRiderVisuals(TimeS);SampleRiderTracks(TimeS,TrackLines);
    for(const auto& Human:Humans) {
        const auto Pose=HumanPoseAt(Human,TimeS);const FVector P=Pose.JointsM[HumanJointIndices[TEXT("pelvis")]];
        const double A=FMath::Max(0.,TimeS-.001),B=FMath::Min(HumanClipDurationS,TimeS+.001);
        const FVector V=B>A?(HumanPoseAt(Human,B).JointsM[HumanJointIndices[TEXT("pelvis")]]-HumanPoseAt(Human,A).JointsM[HumanJointIndices[TEXT("pelvis")]])/(B-A):FVector::ZeroVector;
        auto Normal=[this](){const double U=FMath::Max(double(NoiseRandom.FRand()),1e-8);return FMath::Sqrt(-2*FMath::Loge(U))*FMath::Cos(2*PI*NoiseRandom.FRand())*NoiseSigmaM;};
        TrackLines+=FString::Printf(TEXT("%d,%.9f,%s,human,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n"),Frame,TimeS,*Human.Id,P.X,P.Y,P.Z,V.X,V.Y,V.Z,P.X+Normal(),P.Y+Normal(),P.Z+Normal());
        if(HumanPoseFile) {
            auto Record=MakeShared<FJsonObject>();Record->SetNumberField(TEXT("frame"),Frame);Record->SetNumberField(TEXT("time_s"),TimeS);Record->SetStringField(TEXT("target_id"),Human.Id);Record->SetStringField(TEXT("state"),Pose.State);
            TArray<TSharedPtr<FJsonValue>> Joints;for(const FVector& Joint:Pose.JointsM)Joints.Add(MakeShared<FJsonValueArray>(TArray<TSharedPtr<FJsonValue>>{MakeShared<FJsonValueNumber>(Joint.X),MakeShared<FJsonValueNumber>(Joint.Y),MakeShared<FJsonValueNumber>(Joint.Z)}));Record->SetArrayField(TEXT("joints_enu_m"),Joints);
            FString Json;FJsonSerializer::Serialize(Record,TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&Json));Json+=TEXT("\n");FTCHARToUTF8 Bytes(*Json);HumanPoseFile->Serialize((void*)Bytes.Get(),Bytes.Length());
        }
    }
}

void ATruthSimulation::RecordHumanRenderSample(int32 OutputFrame,int32 TemporalSample,double TimeS) {
    RecordCrowdRenderSample(OutputFrame,TemporalSample,TimeS);
    RecordWildlifeRenderSample(OutputFrame,TemporalSample,TimeS);
    RecordRiderRenderSample(OutputFrame,TemporalSample,TimeS);
    if(HumanSkeletalAsset){RecordHumanSkeletalSample(OutputFrame,TemporalSample,TimeS);return;}
    if(!HumanRenderSampleFile)return;
    for(const auto& Human:Humans) {
        const auto Pose=HumanPoseAt(Human,TimeS);FVector SoleMean[2]={FVector::ZeroVector,FVector::ZeroVector};bool Valid=Human.Mesh&&Human.Mesh->IsVisible()&&FMath::Abs(HumanTimeS-TimeS)<1e-8;
        int32 Triangles=0;bool Finite=true;double Error=0;
        if(Human.Mesh) {
            for(int32 Section=0;Section<5;++Section) {
                const auto* Mesh=Human.Mesh->GetProcMeshSection(Section);if(!Mesh){Valid=false;continue;}
                Triangles+=Mesh->ProcIndexBuffer.Num()/3;
                for(const auto& Vertex:Mesh->ProcVertexBuffer)Finite&=!Vertex.Position.ContainsNaN()&&!Vertex.Normal.ContainsNaN();
            }
            const auto* Shoes=Human.Mesh->GetProcMeshSection(4);
            if(!Shoes||Shoes->ProcVertexBuffer.Num()!=16)Valid=false;
            else for(int32 Side=0;Side<2;++Side) {
                FVector Actual=FVector::ZeroVector;
                for(int32 Corner=0;Corner<4;++Corner)Actual+=FVector(Shoes->ProcVertexBuffer[Side*8+Corner].Position);
                Actual=Human.Mesh->GetComponentTransform().TransformPosition(Actual*.25)/100.;
                SoleMean[Side]=FVector(Actual.X,-Actual.Y,Actual.Z);
                const FVector Forward(FMath::Cos(Pose.FootYaw[Side]),FMath::Sin(Pose.FootYaw[Side]),0);
                const FVector Expected=Pose.FeetM[Side]+Forward*(.0525*Human.Scale);
                Error=FMath::Max(Error,(SoleMean[Side]-Expected).Length());
            }
        }
        Valid&=Finite&&Triangles==648&&Error<1e-5;
        const FString Line=FString::Printf(TEXT("%d,%d,%.9f,%.9f,%s,%d,%d,%d,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%d\n"),OutputFrame,TemporalSample,TimeS,HumanTimeS,*Human.Id,Human.Mesh&&Human.Mesh->IsVisible()?1:0,Triangles,Finite?1:0,SoleMean[0].X,SoleMean[0].Y,SoleMean[0].Z,SoleMean[1].X,SoleMean[1].Y,SoleMean[1].Z,Error,Valid?1:0);
        FTCHARToUTF8 Bytes(*Line);HumanRenderSampleFile->Serialize((void*)Bytes.Get(),Bytes.Length());
        bDatasetWriteError|=!Valid||HumanRenderSampleFile->IsError();
    }
}
