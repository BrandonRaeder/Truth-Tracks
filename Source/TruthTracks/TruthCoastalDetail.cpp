#include "TruthSimulation.h"
#include "ProceduralMeshComponent.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "CineCameraComponent.h"
#include "Async/Async.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
#include "Math/Float16.h"
#include "Materials/MaterialInterface.h"
#include "TruthOceanField.h"
#include "PrimitiveSceneProxy.h"
#include "RenderingThread.h"
#include "Engine/World.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
bool CoastalIncidentSpacing(const FProcMeshSection& Section,TArray<double>& Spacing) {
    Spacing.Init(0.,Section.ProcVertexBuffer.Num());
    if(Section.ProcIndexBuffer.Num()%3)return false;
    for(int32 I=0;I<Section.ProcIndexBuffer.Num();I+=3)for(int32 E=0;E<3;++E) {
        const uint32 A=Section.ProcIndexBuffer[I+E],B=Section.ProcIndexBuffer[I+(E+1)%3];
        if(A>=uint32(Spacing.Num())||B>=uint32(Spacing.Num()))return false;
        const FVector PA(FVector3f(Section.ProcVertexBuffer[A].Position)),PB(FVector3f(Section.ProcVertexBuffer[B].Position));
        const double Edge=(PA-PB).Length()/100.;if(!FMath::IsFinite(Edge))return false;
        Spacing[A]=FMath::Max(Spacing[A],Edge);Spacing[B]=FMath::Max(Spacing[B],Edge);
    }
    return true;
}
}

bool ATruthSimulation::BuildCoastalRefineOptions(const FVector& Camera,truthlake::RefineOptions& Options) {
    Options=truthlake::RefineOptions();CoastalContactSamples=0;CoastalInterpolationPaddingMax=0;
    FParse::Value(FCommandLine::Get(),TEXT("TTCoastalDetailRadiusM="),Options.radius_m);
    FParse::Value(FCommandLine::Get(),TEXT("TTCoastalEdgePixels="),Options.edge_pixels);
    FParse::Value(FCommandLine::Get(),TEXT("TTCoastalTriangleBudget="),CoastalExtraTriangleBudget);
    FParse::Value(FCommandLine::Get(),TEXT("TTCoastalContactScale="),CoastalContactScale);
    if(!FMath::IsFinite(Options.radius_m)||Options.radius_m<128||Options.radius_m>4096||
       !FMath::IsFinite(Options.edge_pixels)||Options.edge_pixels<2||Options.edge_pixels>32||
       CoastalExtraTriangleBudget<64000||CoastalExtraTriangleBudget>4000000||
       !FMath::IsFinite(CoastalContactScale)||CoastalContactScale<.5||CoastalContactScale>2)return false;
    const double Width=ImageWidth>=64&&ImageWidth<=4096?double(ImageWidth):1280.;
    const auto* Component=OverviewCamera->GetCameraComponent();
    if(const auto* Cine=Cast<UCineCameraComponent>(Component)) {
        if(!FMath::IsFinite(FocalMm)||FocalMm<=0)return false;
        Options.world_per_pixel=double(Cine->Filmback.SensorWidth)/FocalMm/Width;
    } else Options.world_per_pixel=2*FMath::Tan(FMath::DegreesToRadians(double(Component->FieldOfView))*.5)/Width;
    auto AddCamera=[&](const FVector& P){Options.cameras.push_back({P.X/100.,-P.Y/100.,P.Z/100.});};
    if(bActiveCameraPath) {
        // Linear camera translation is exactly covered by the continuous
        // segment distance in the pure refiner, including shutter endpoints.
        AddCamera(ActiveCameraStart.GetLocation());AddCamera(ActiveCameraEnd.GetLocation());
    } else Options.cameras.push_back({Camera.X,Camera.Y,Camera.Z});
    CoastalFleetBinaryHash.Empty();if(FleetManifest)FleetManifest->TryGetStringField(TEXT("binary_sha256"),CoastalFleetBinaryHash);
    if(FleetTargets.IsEmpty())return true;
    if(!FleetManifest||FleetClip.count!=uint32(FleetTargets.Num())||FleetVisualAssignments.Num()!=FleetTargets.Num()||FleetClip.ticks<2)return false;
    const auto& Actors=FleetManifest->GetArrayField(TEXT("actors"));if(Actors.Num()!=FleetTargets.Num())return false;
    for(int32 ActorIndex=0;ActorIndex<FleetTargets.Num();++ActorIndex) {
        if(FleetTargets[ActorIndex].Class!=TEXT("ship"))continue;
        std::vector<FVector> Corners;double Radius=0;
        const auto Assignment=FleetVisualAssignments[ActorIndex]->AsObject();
        for(const auto& PartValue:Assignment->GetArrayField(TEXT("parts"))) {
            const auto Part=PartValue->AsObject();const auto& O=Part->GetArrayField(TEXT("bounds_origin_cm"));
            const auto& E=Part->GetArrayField(TEXT("bounds_extent_cm"));const auto& P=Part->GetArrayField(TEXT("position_flu_m"));
            if(O.Num()!=3||E.Num()!=3||P.Num()!=3)return false;
            const FVector Origin(O[0]->AsNumber()*.01,-O[1]->AsNumber()*.01,O[2]->AsNumber()*.01);
            const FVector Extent(E[0]->AsNumber()*.01,E[1]->AsNumber()*.01,E[2]->AsNumber()*.01);
            const FVector Position(P[0]->AsNumber(),P[1]->AsNumber(),P[2]->AsNumber());
            for(int X:{-1,1})for(int Y:{-1,1})for(int Z:{-1,1}) {
                const FVector Local=Origin+Extent*FVector(X,Y,Z)+Position;Corners.push_back(Local);Radius=FMath::Max(Radius,Local.Length());
            }
        }
        if(Corners.empty())return false;
        truthlake::ContactRect Rect;Rect.west=Rect.south=std::numeric_limits<double>::infinity();Rect.east=Rect.north=-Rect.west;
        double Padding=0;
        for(uint32 Tick=0;Tick<FleetClip.ticks;++Tick) {
            const auto& Sample=FleetClip.samples[size_t(Tick)*FleetClip.count+ActorIndex];
            const FVector Position(Sample.position.x,Sample.position.y,Sample.position.z);
            const FQuat Rotation(Sample.rotation.x,Sample.rotation.y,Sample.rotation.z,Sample.rotation.w);
            for(const auto& Local:Corners) {
                const FVector P=Rotation.RotateVector(Local)+Position;
                Rect.west=FMath::Min(Rect.west,P.X);Rect.east=FMath::Max(Rect.east,P.X);
                Rect.south=FMath::Min(Rect.south,P.Y);Rect.north=FMath::Max(Rect.north,P.Y);
            }
            if(Tick) {
                const auto& Previous=FleetClip.samples[size_t(Tick-1)*FleetClip.count+ActorIndex];
                const double Angle=2*std::acos(std::clamp(std::abs(truthfleet::dot(Previous.rotation,Sample.rotation)),0.,1.));
                const double Hermite=FleetClip.step*.25*(Previous.velocity.norm()+Sample.velocity.norm());
                Padding=FMath::Max(Padding,Hermite+Radius*(1-std::cos(Angle*.5)));
            }
            ++CoastalContactSamples;
        }
        // Bound Hermite translation overshoot and rotation arc/chord error
        // between every120Hz sample, plus1m for bounds/roundoff margin.
        Padding+=1.;CoastalInterpolationPaddingMax=FMath::Max(CoastalInterpolationPaddingMax,Padding);
        Rect.west-=Padding;Rect.east+=Padding;Rect.south-=Padding;Rect.north+=Padding;
        const double Length=Actors[ActorIndex]->AsObject()->GetNumberField(TEXT("length_m"));
        Rect.spacing=(Length<=30?.25:Length<=100?.5:1.)*CoastalContactScale;Options.contacts.push_back(Rect);
    }
    return true;
}

void ATruthSimulation::ResetCoastalDetail() {
    if(CoastalDetailCancel)CoastalDetailCancel->store(true);
    CoastalDetailJob=TFuture<truthlake::Mesh>();CoastalDetailCancel.reset();
    CoastalSource.reset();CoastalBuilt=truthlake::Mesh();bCoastalDetailReady=false;
    CoastalSpacingStamped.Empty();bCoastalCoreSpacingReady=false;bCoastalDetailInvalid=false;
    CoastalFleetBinaryHash.Empty();CoastalContactSamples=0;CoastalBuildSeconds=0;CoastalInterpolationPaddingMax=0;
}

void ATruthSimulation::UploadCoastalDetail(const truthlake::Mesh& Data) {
    if(!RuntimeWaterMesh)return;
    if(!RuntimeWaterMesh->GetComponentScale().Equals(FVector::OneVector,1e-9)){bCoastalDetailInvalid=true;return;}
    TArray<FVector> V,N;TArray<FVector2D> UV,UV1,Empty;TArray<int32> T;TArray<FLinearColor> C;TArray<FProcMeshTangent> Tangents;
    const int32 Count=int32(Data.vertices.size());V.Reserve(Count);N.Reserve(Count);UV.Reserve(Count);C.Reserve(Count);Tangents.Reserve(Count);
    for(const auto& P:Data.vertices) {
        V.Add(FVector(P.x,-P.y,P.z)*100);N.Add(FVector::UpVector);UV.Add(FVector2D(P.x,-P.y));
        C.Add(FLinearColor(P.fade,0,0,1));Tangents.Add(FProcMeshTangent(1,0,0));
    }
    T.Reserve(int32(Data.faces.size()*3));for(const auto& F:Data.faces){T.Add(F.a);T.Add(F.b);T.Add(F.c);}
    TArray<double> Spacing;Spacing.Init(0.,Count);
    for(int32 I=0;I<T.Num();I+=3)for(int32 E=0;E<3;++E) {
        const int32 A=T[I+E],B=T[I+(E+1)%3];
        if(!V.IsValidIndex(A)||!V.IsValidIndex(B)){bCoastalDetailInvalid=true;return;}
        const double Edge=(FVector(FVector3f(V[A]))-FVector(FVector3f(V[B]))).Length()/100.;
        Spacing[A]=FMath::Max(Spacing[A],Edge);Spacing[B]=FMath::Max(Spacing[B],Edge);
    }
    for(double Actual:Spacing){double Encoded=0;if(!EncodeCoastalSpacing(Actual,Encoded)){bCoastalDetailInvalid=true;return;}UV1.Add(FVector2D(Encoded,1));}
    bCoastalCoreSpacingReady=false;const TWeakObjectPtr<UProceduralMeshComponent> Key(RuntimeWaterMesh.Get());CoastalSpacingStamped.Remove(Key);
    RuntimeWaterMesh->CreateMeshSection_LinearColor(0,V,T,N,UV,UV1,Empty,Empty,C,Tangents,false,false);
    const auto* Section=RuntimeWaterMesh->GetProcMeshSection(0);bool Valid=Section&&size_t(Section->ProcVertexBuffer.Num())==Data.vertices.size();
    if(Valid)for(int32 I=0;I<Count;++I)Valid&=Section->ProcVertexBuffer[I].UV1==UV1[I]&&Section->ProcVertexBuffer[I].UV1.X>=Spacing[I];
    if(Valid){bCoastalCoreSpacingReady=true;CoastalSpacingStamped.Add(Key);}else bCoastalDetailInvalid=true;
}

void ATruthSimulation::UpdateCoastalDetail(bool Force) {
    if(!CoastalSource||!RuntimeWaterMesh||!OverviewCamera)return;
    if(!Force&&(bDatasetRendering||bDatasetRenderPending||(bRunning&&bRecording)))return;
    const FVector P=OverviewCamera->GetActorLocation()/100.,Camera(P.X,-P.Y,P.Z);
    if(FParse::Param(FCommandLine::Get(),TEXT("TTCoastalDetailOff"))){CoastalDetailCamera=Camera;bCoastalDetailReady=true;return;}
    if(Force&&CoastalDetailJob.IsValid()) {
        if(CoastalDetailCancel)CoastalDetailCancel->store(true);
        CoastalDetailJob=TFuture<truthlake::Mesh>();
    }
    if(!Force&&CoastalDetailJob.IsValid()) {
        if(!CoastalDetailJob.IsReady())return;
        auto Result=CoastalDetailJob.Get();CoastalDetailJob=TFuture<truthlake::Mesh>();
        if(!Result.cancelled&&FVector::DistSquared(Camera,CoastalPendingCamera)<256) {
            bCoastalDetailInvalid=Result.contact_misses>0||Result.contact_uncovered_regions>0;
            CoastalBuilt=std::move(Result);UploadCoastalDetail(CoastalBuilt);
            CoastalDetailCamera=CoastalPendingCamera;bCoastalDetailReady=true;
        }
    }
    FString CurrentFleet;if(FleetManifest)FleetManifest->TryGetStringField(TEXT("binary_sha256"),CurrentFleet);
    if(!Force&&bCoastalDetailReady&&CurrentFleet==CoastalFleetBinaryHash&&FVector::DistSquared(Camera,CoastalDetailCamera)<16.)return;
    truthlake::RefineOptions Options;
    if(!BuildCoastalRefineOptions(Camera,Options)){bCoastalDetailInvalid=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_COASTAL_DETAIL_INVALID_OPTIONS"));return;}
    CoastalRefineOptions=Options;
    auto Cancel=std::make_shared<std::atomic_bool>(false);CoastalDetailCancel=Cancel;CoastalPendingCamera=Camera;
    auto Work=[Source=CoastalSource,Camera,Cancel,Options,Budget=CoastalExtraTriangleBudget]() {return truthlake::refine(*Source,{Camera.X,Camera.Y,Camera.Z},size_t(Budget),Cancel.get(),&Options);};
    if(Force) {
        const double Started=FPlatformTime::Seconds();CoastalBuilt=Work();CoastalBuildSeconds=FPlatformTime::Seconds()-Started;
        bCoastalDetailInvalid=CoastalBuilt.cancelled||CoastalBuilt.contact_misses>0||CoastalBuilt.contact_uncovered_regions>0;
        UploadCoastalDetail(CoastalBuilt);CoastalDetailCamera=Camera;bCoastalDetailReady=!CoastalBuilt.cancelled;
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_COASTAL_DETAIL_FROZEN vertices=%d triangles=%d limited=%d contacts=%d misses=%llu seconds=%.3f"),int32(CoastalBuilt.vertices.size()),int32(CoastalBuilt.faces.size()),CoastalBuilt.limited,int32(Options.contacts.size()),static_cast<unsigned long long>(CoastalBuilt.contact_misses),CoastalBuildSeconds);
        if(bCoastalDetailInvalid)SetStatus(TEXT("Water geometry cannot meet the requested ship-contact resolution within its triangle budget. Increase the coastal budget or reduce contact quality/actor extent."));
    } else CoastalDetailJob=Async(EAsyncExecution::ThreadPool,MoveTemp(Work));
}

TSharedPtr<FJsonObject> ATruthSimulation::CoastalDetailManifest() const {
    auto Object=MakeShared<FJsonObject>();Object->SetNumberField(TEXT("version"),2);
    Object->SetBoolField(TEXT("applicable"),bool(CoastalSource));
    Object->SetBoolField(TEXT("enabled"),CoastalSource&&!FParse::Param(FCommandLine::Get(),TEXT("TTCoastalDetailOff")));
    Object->SetBoolField(TEXT("ready"),bCoastalDetailReady);
    Object->SetBoolField(TEXT("invalid"),bCoastalDetailInvalid);
    Object->SetBoolField(TEXT("core_spacing_ready"),IsCoastalSpacingReady(TEXT("core_runtime")));
    Object->SetBoolField(TEXT("context_spacing_ready"),IsCoastalSpacingReady(TEXT("context_runtime")));
    Object->SetStringField(TEXT("spacing_channel"),TEXT("UV1=(ceil_FP16(actual_max_incident_edge_m),1); exact-half CPU values survive the ProceduralMesh half-UV buffer. UV0/shorefade unchanged. Native Water unknown factory retains explicit unfiltered fallback."));
    if(!CoastalSource)return Object;
    Object->SetNumberField(TEXT("extra_triangle_budget"),CoastalExtraTriangleBudget);
    Object->SetNumberField(TEXT("refinement_radius_m"),CoastalRefineOptions.radius_m);
    Object->SetNumberField(TEXT("projected_edge_pixels"),CoastalRefineOptions.edge_pixels);
    Object->SetNumberField(TEXT("world_per_pixel_at_unit_distance"),CoastalRefineOptions.world_per_pixel);
    Object->SetNumberField(TEXT("minimum_view_edge_m"),CoastalRefineOptions.minimum_edge_m);
    Object->SetNumberField(TEXT("outer_transition_start_fraction"),CoastalRefineOptions.outer_fraction);
    Object->SetNumberField(TEXT("build_seconds"),CoastalBuildSeconds);
    Object->SetNumberField(TEXT("contact_scale"),CoastalContactScale);
    Object->SetNumberField(TEXT("contact_sweep_samples"),CoastalContactSamples);
    Object->SetNumberField(TEXT("maximum_interpolation_padding_m"),CoastalInterpolationPaddingMax);
    Object->SetStringField(TEXT("contact_fleet_binary_sha256"),CoastalFleetBinaryHash);
    Object->SetNumberField(TEXT("contact_missed_faces"),double(CoastalBuilt.contact_misses));
    Object->SetNumberField(TEXT("contact_uncovered_regions"),double(CoastalBuilt.contact_uncovered_regions));
    Object->SetNumberField(TEXT("maximum_contact_spacing_ratio"),CoastalBuilt.maximum_contact_ratio);
    Object->SetNumberField(TEXT("maximum_view_spacing_ratio"),CoastalBuilt.maximum_view_ratio);
    TArray<TSharedPtr<FJsonValue>> Contacts,Cameras;
    for(const auto& R:CoastalRefineOptions.contacts) {
        auto Item=MakeShared<FJsonObject>();Item->SetArrayField(TEXT("swept_visual_box_bounds_enu_m"),{MakeShared<FJsonValueNumber>(R.west),MakeShared<FJsonValueNumber>(R.east),MakeShared<FJsonValueNumber>(R.south),MakeShared<FJsonValueNumber>(R.north)});
        Item->SetNumberField(TEXT("maximum_edge_m"),R.spacing);Contacts.Add(MakeShared<FJsonValueObject>(Item));
    }
    for(const auto& P:CoastalRefineOptions.cameras)Cameras.Add(MakeShared<FJsonValueArray>(TArray<TSharedPtr<FJsonValue>>{MakeShared<FJsonValueNumber>(P[0]),MakeShared<FJsonValueNumber>(P[1]),MakeShared<FJsonValueNumber>(P[2])}));
    Object->SetArrayField(TEXT("contact_regions"),Contacts);Object->SetArrayField(TEXT("swept_camera_enu_m"),Cameras);
    Object->SetStringField(TEXT("contact_scope"),TEXT("Full native visual-box union over every120Hz clip sample; Hermite velocity/rotation arc overshoot bound plus1m padding. Contact-first conforming passes; <=30m:.25m,<=100m:.5m,larger:1m edges times contact scale. Failed contact quality blocks RGB provenance. Tiers are rendering priors, not an accepted physical surface error bound."));
    Object->SetNumberField(TEXT("source_triangles"),double(CoastalSource->faces.size()));
    Object->SetNumberField(TEXT("triangles"),double(CoastalBuilt.faces.size()));
    Object->SetNumberField(TEXT("vertices"),double(CoastalBuilt.vertices.size()));
    Object->SetBoolField(TEXT("budget_limited"),CoastalBuilt.limited);
    Object->SetArrayField(TEXT("selection_camera_enu_m"),{MakeShared<FJsonValueNumber>(CoastalDetailCamera.X),MakeShared<FJsonValueNumber>(CoastalDetailCamera.Y),MakeShared<FJsonValueNumber>(CoastalDetailCamera.Z)});
    Object->SetStringField(TEXT("scope"),TEXT("Coastal projected-edge refinement over the continuous camera path, smoothly coarsened in the outer radius; mandatory swept ship visual-contact regions receive budget priority. Source shoreline/holes and fade retained. Actual incident edges drive conservative FP16 UV1 geometry LOD. Four-metre demo update threshold; frozen for recording. Physical FFT/pressure forcing unchanged; filtered unresolved geometry remains an explicit rendering approximation."));
    const auto* Section=RuntimeWaterMesh?RuntimeWaterMesh->GetProcMeshSection(0):nullptr;
    bool Valid=Section&&size_t(Section->ProcVertexBuffer.Num())==CoastalBuilt.vertices.size()&&size_t(Section->ProcIndexBuffer.Num())==CoastalBuilt.faces.size()*3;
    double PositionError=0,FadeError=0,MinimumSpacing=std::numeric_limits<double>::max(),MaximumSpacing=0,MaximumEncodedSpacing=0,MaximumRelativeExcess=0;
    TArray<double> ActualSpacing;if(Valid)Valid=CoastalIncidentSpacing(*Section,ActualSpacing);
    if(Valid) {
        for(size_t I=0;I<CoastalBuilt.vertices.size();++I) {
            const auto& Expected=CoastalBuilt.vertices[I];const auto& Actual=Section->ProcVertexBuffer[int32(I)];
            PositionError=FMath::Max(PositionError,(FVector(Actual.Position)/100.-FVector(Expected.x,-Expected.y,Expected.z)).Length());
            FadeError=FMath::Max(FadeError,FMath::Abs(Actual.Color.R/255.-double(Expected.fade)));
            const double Edge=ActualSpacing[int32(I)];double Encoded=0;Valid&=EncodeCoastalSpacing(Edge,Encoded)&&Actual.UV1.Y==1&&Actual.UV1.X==Encoded&&Actual.UV1.X>=Edge;
            if(Edge>0){MinimumSpacing=FMath::Min(MinimumSpacing,Edge);MaximumRelativeExcess=FMath::Max(MaximumRelativeExcess,(Actual.UV1.X-Edge)/Edge);}
            MaximumSpacing=FMath::Max(MaximumSpacing,Edge);MaximumEncodedSpacing=FMath::Max(MaximumEncodedSpacing,Actual.UV1.X);
        }
        for(size_t I=0;I<CoastalBuilt.faces.size();++I) {
            const auto& F=CoastalBuilt.faces[I];Valid&=Section->ProcIndexBuffer[int32(I*3)]==F.a&&Section->ProcIndexBuffer[int32(I*3+1)]==F.b&&Section->ProcIndexBuffer[int32(I*3+2)]==F.c;
        }
    }
    Object->SetBoolField(TEXT("uploaded_readback_valid"),Valid&&IsCoastalSpacingReady(TEXT("core_runtime"))&&PositionError<.001&&FadeError<=1./255.);
    Object->SetNumberField(TEXT("maximum_upload_position_error_m"),PositionError);Object->SetNumberField(TEXT("maximum_upload_fade_error"),FadeError);
    Object->SetNumberField(TEXT("minimum_actual_incident_edge_m"),MinimumSpacing==std::numeric_limits<double>::max()?0:MinimumSpacing);
    Object->SetNumberField(TEXT("maximum_actual_incident_edge_m"),MaximumSpacing);
    Object->SetNumberField(TEXT("maximum_encoded_incident_edge_m"),MaximumEncodedSpacing);
    Object->SetNumberField(TEXT("maximum_spacing_relative_ceiling_excess"),MaximumRelativeExcess);
    Object->SetStringField(TEXT("spacing_quantization"),TEXT("Positive IEEE754 binary16 ceiling: <=1/1024 relative for normal half values, <=2^-24 absolute for subnormal edges. Actual edges>65504m reject explicitly."));
    return Object;
}

bool ATruthSimulation::SaveCoastalGeometry() {
    // This is the actual submitted runtime geometry, not the ideal refiner
    // positions. The GPU position buffer rounds FVector to float32 and UVs to
    // half. UV1 values have already been rounded upward to exact-half values.
    if(!RunManifest||RunDirectory.IsEmpty()||bCoastalDetailInvalid||!SpectralOceanField)return false;
    // Mesh replacement marks the component dirty for end-of-frame recreation.
    // Settle that public world update path before inspecting the actual proxy.
    if(!GetWorld())return false;GetWorld()->SendAllEndOfFrameUpdates();FlushRenderingCommands();
    const uint32 Endian=1;if(*reinterpret_cast<const uint8*>(&Endian)!=1)return false;
    constexpr int64 Limit=100ll*1024*1024;
    TArray<uint8> Bytes;Bytes.Append(reinterpret_cast<const uint8*>("TTCGEO1\0"),8);
    auto Append=[&](const auto& Value){Bytes.Append(reinterpret_cast<const uint8*>(&Value),int32(sizeof(Value)));};
    Append(uint32(1));Append(uint32(0));
    TArray<TSharedPtr<FJsonValue>> Sections;uint32 SectionCount=0;
    auto AddMesh=[&](UProceduralMeshComponent* Mesh,uint32 Kind,uint32 ComponentIndex)->bool {
        if(!Mesh)return true;
        if(!Mesh->GetComponentScale().Equals(FVector::OneVector,1e-9)||
           !CoastalSpacingStamped.Contains(TWeakObjectPtr<UProceduralMeshComponent>(Mesh)))return false;
        const auto* Proxy=Mesh->GetSceneProxy();if(!Proxy)return false;
        const double PrimitiveWpo=Proxy->GetMaxWorldPositionOffsetExtent();const FVector BoundsExtent=Mesh->GetBounds().BoxExtent;
        if(!FMath::IsFinite(PrimitiveWpo)||PrimitiveWpo<0||BoundsExtent.ContainsNaN()||BoundsExtent.GetMin()<0)return false;
        const FMatrix Matrix=Mesh->GetComponentTransform().ToMatrixWithScale();
        for(int32 Row=0;Row<4;++Row)for(int32 Col=0;Col<4;++Col)if(!FMath::IsFinite(Matrix.M[Row][Col]))return false;
        for(int32 SectionIndex=0;SectionIndex<Mesh->GetNumSections();++SectionIndex) {
            const auto* Section=Mesh->GetProcMeshSection(SectionIndex);if(!Section||Section->ProcVertexBuffer.IsEmpty())continue;
            TArray<double> Spacing;if(!CoastalIncidentSpacing(*Section,Spacing))return false;
            const uint32 VertexCount=uint32(Section->ProcVertexBuffer.Num()),IndexCount=uint32(Section->ProcIndexBuffer.Num());
            const int64 Required=20+128+int64(VertexCount)*24+int64(IndexCount)*4;
            if(int64(Bytes.Num())+Required>Limit){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_COASTAL_GEOMETRY_EXCEEDS_LIMIT bytes=%lld limit=%lld"),int64(Bytes.Num())+Required,Limit);return false;}
            auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("kind"),Kind==0?TEXT("core_runtime"):TEXT("context_runtime"));
            Item->SetNumberField(TEXT("component_index"),ComponentIndex);Item->SetStringField(TEXT("component"),Mesh->GetPathName());
            Item->SetNumberField(TEXT("section_index"),SectionIndex);Item->SetNumberField(TEXT("header_offset"),Bytes.Num());
            Item->SetNumberField(TEXT("vertices"),VertexCount);Item->SetNumberField(TEXT("indices"),IndexCount);
            if(auto* Material=Mesh->GetMaterial(SectionIndex)) {
                const double MaterialWpo=Material->GetMaxWorldPositionOffsetDisplacement();if(!FMath::IsFinite(MaterialWpo)||MaterialWpo<0)return false;
                Item->SetStringField(TEXT("material"),Material->GetPathName());Item->SetNumberField(TEXT("material_max_wpo_displacement_cm"),MaterialWpo);
            } else return false;
            Item->SetNumberField(TEXT("primitive_max_wpo_extent_cm"),PrimitiveWpo);
            Item->SetArrayField(TEXT("bounds_extent_cm"),{MakeShared<FJsonValueNumber>(BoundsExtent.X),MakeShared<FJsonValueNumber>(BoundsExtent.Y),MakeShared<FJsonValueNumber>(BoundsExtent.Z)});
            Append(Kind);Append(ComponentIndex);Append(uint32(SectionIndex));Append(VertexCount);Append(IndexCount);
            TArray<TSharedPtr<FJsonValue>> Transform;
            for(int32 Row=0;Row<4;++Row)for(int32 Col=0;Col<4;++Col){const double Value=Matrix.M[Row][Col];Append(Value);Transform.Add(MakeShared<FJsonValueNumber>(Value));}
            Item->SetArrayField(TEXT("component_to_world_cm_row_major"),Transform);Item->SetNumberField(TEXT("vertex_offset"),Bytes.Num());
            double MaximumEdge=0,MaximumEncoded=0,MaximumExcess=0;
            for(int32 I=0;I<Section->ProcVertexBuffer.Num();++I) {
                const auto& V=Section->ProcVertexBuffer[I];double Encoded=0;
                if(!EncodeCoastalSpacing(Spacing[I],Encoded)||V.UV1.X!=Encoded||V.UV1.Y!=1||
                   double(FFloat16(float(V.UV1.X)).GetFloat())!=V.UV1.X)return false;
                for(double Position:{V.Position.X,V.Position.Y,V.Position.Z}){const float Value=float(Position);if(!FMath::IsFinite(Value))return false;Append(Value);}
                Append(float(V.UV1.X));Append(float(V.UV1.Y));Append(V.Color.R);Append(V.Color.G);Append(V.Color.B);Append(V.Color.A);
                MaximumEdge=FMath::Max(MaximumEdge,Spacing[I]);MaximumEncoded=FMath::Max(MaximumEncoded,Encoded);
                if(Spacing[I]>0)MaximumExcess=FMath::Max(MaximumExcess,(Encoded-Spacing[I])/Spacing[I]);
            }
            Item->SetNumberField(TEXT("index_offset"),Bytes.Num());for(uint32 Index:Section->ProcIndexBuffer)Append(Index);
            Item->SetNumberField(TEXT("maximum_actual_gpu_incident_edge_m"),MaximumEdge);Item->SetNumberField(TEXT("maximum_encoded_edge_m"),MaximumEncoded);
            Item->SetNumberField(TEXT("maximum_spacing_relative_ceiling_excess"),MaximumExcess);Item->SetBoolField(TEXT("spacing_readback_valid"),true);
            Sections.Add(MakeShared<FJsonValueObject>(Item));++SectionCount;
        }
        return true;
    };
    if(!AddMesh(RuntimeWaterMesh,0,0))return false;
    for(int32 I=0;I<ContextWaterMeshes.Num();++I)if(!AddMesh(ContextWaterMeshes[I],1,uint32(I)))return false;
    FMemory::Memcpy(Bytes.GetData()+12,&SectionCount,sizeof(SectionCount));
    uint8 Digest[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Digest))return false;
    const FString Hash=BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower(),Path=RunDirectory/TEXT("coastal_geometry.bin");
    if(IFileManager::Get().FileExists(*Path)) {
        TArray<uint8> Existing;if(IFileManager::Get().FileSize(*Path)>Limit||!FFileHelper::LoadFileToArray(Existing,*Path)||Existing!=Bytes)return false;
    } else if(!FFileHelper::SaveArrayToFile(Bytes,*Path))return false;
    auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetStringField(TEXT("file"),TEXT("coastal_geometry.bin"));
    Proof->SetStringField(TEXT("sha256"),Hash);Proof->SetNumberField(TEXT("bytes"),Bytes.Num());Proof->SetNumberField(TEXT("byte_limit"),double(Limit));
    Proof->SetNumberField(TEXT("water_time_s"),SpectralOceanField->GetLastRequestedTime());Proof->SetNumberField(TEXT("mean_water_level_asl_m"),ReadWaterLevelM());Proof->SetNumberField(TEXT("water_origin_asl_m"),WaterOriginM);
    Proof->SetStringField(TEXT("byte_order"),TEXT("little"));Proof->SetNumberField(TEXT("header_bytes"),16);Proof->SetNumberField(TEXT("section_header_bytes"),148);
    Proof->SetStringField(TEXT("header_layout"),TEXT("magic[8]='TTCGEO1\\0',uint32 version=1,uint32 section_count"));
    Proof->SetStringField(TEXT("section_layout"),TEXT("uint32 kind(0 core,1 context),component_index,section_index,vertex_count,index_count; float64 component_to_world[16] row-major; vertices; uint32 indices[index_count]"));
    Proof->SetNumberField(TEXT("vertex_stride_bytes"),24);Proof->SetStringField(TEXT("vertex_layout"),TEXT("float32 local_x_cm,local_y_cm,local_z_cm,UV1_x_edge_m,UV1_y_valid; uint8 R,G,B,A"));
    Proof->SetStringField(TEXT("coordinates"),TEXT("GPU float32 local position in Unreal centimetres; row vector [x,y,z,1] times component_to_world matrix; ENU metres=(world_x,-world_y,world_z)/100. Matrix captures water/tide translation at provenance time; later rigid water-level shifts follow recorded water samples."));
    Proof->SetStringField(TEXT("spacing"),TEXT("Maximum incident 3D edge of float32 GPU local positions /100; unit world component scale strictly required; positive FP16 ceiling exact-half UV1, valid=1. CPU ProcMesh readback verified. No native Water tile geometry is exported or inferred."));
    Proof->SetStringField(TEXT("primitive_readback"),TEXT("World deferred render-state updates and one rendering-command flush completed before actual SceneProxy presence/WPO extent, component bounds and material WPO getter readbacks. Primitive and material WPO values are distinct and may differ; zero is not replaced by the authored material value."));
    Proof->SetArrayField(TEXT("sections"),Sections);Proof->SetObjectField(TEXT("refinement"),CoastalDetailManifest());
    Proof->SetBoolField(TEXT("native_core_unavailable"),NativeOcean!=nullptr);
    FString Text;if(!FJsonSerializer::Serialize(Proof,TJsonWriterFactory<>::Create(&Text))||!FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("coastal_geometry.json"))))return false;
    RunManifest->SetObjectField(TEXT("coastal_geometry"),Proof);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_COASTAL_GEOMETRY_SAVED sections=%u bytes=%d sha256=%s"),SectionCount,Bytes.Num(),*Hash);return true;
}
