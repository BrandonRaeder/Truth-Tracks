#include "TruthSimulation.h"
#include "ProceduralMeshComponent.h"
#include "Camera/CameraActor.h"
#include "Async/Async.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "HAL/FileManager.h"
#include <numeric>

void ATruthSimulation::ResetLakeDetail() {
    if(LakeDetailCancel)LakeDetailCancel->store(true);
    LakeDetailJob=TFuture<std::vector<truthlake::Mesh>>();LakeDetailCancel.reset();
    LakeSources.clear();LakeBuilt.clear();LakeMeshes.Empty();bLakeDetailReady=false;
}

void ATruthSimulation::UploadLakeMesh(int32 Index,const truthlake::Mesh& Data) {
    TArray<FVector> V,N;TArray<FVector2D> UV;TArray<int32> T;TArray<FColor> C;TArray<FProcMeshTangent> Tangents;
    const int32 Count=int32(Data.vertices.size());V.Reserve(Count);N.Reserve(Count);UV.Reserve(Count);C.Reserve(Count);Tangents.Reserve(Count);
    for(const auto& P:Data.vertices) {
        V.Add(FVector(P.x,-P.y,P.z)*100);N.Add(FVector::UpVector);UV.Add(FVector2D(P.x,-P.y));
        C.Add(FColor(uint8(FMath::RoundToInt(FMath::Clamp(P.fade,0.f,1.f)*255)),truthlake::spacing_byte(P.spacing),0,255));Tangents.Add(FProcMeshTangent(1,0,0));
    }
    T.Reserve(int32(Data.faces.size()*3));for(const auto& F:Data.faces){T.Add(F.a);T.Add(F.b);T.Add(F.c);}
    LakeMeshes[Index]->CreateMeshSection(0,V,T,N,UV,C,Tangents,false);
}

void ATruthSimulation::UpdateLakeDetail(bool Force) {
    if(LakeSources.empty()||!OverviewCamera)return;
    if(!Force&&(bDatasetRendering||bDatasetRenderPending||(bRunning&&bRecording)))return;
    const FVector P=OverviewCamera->GetActorLocation()/100.,Camera(P.X,-P.Y,P.Z);
    const bool Disabled=FParse::Param(FCommandLine::Get(),TEXT("TTLakeDetailOff"));
    if(Disabled){LakeDetailCamera=Camera;bLakeDetailReady=true;return;}
    if(Force&&LakeDetailJob.IsValid()) {
        if(LakeDetailCancel)LakeDetailCancel->store(true);
        LakeDetailJob=TFuture<std::vector<truthlake::Mesh>>();
    }
    if(!Force&&LakeDetailJob.IsValid()) {
        if(!LakeDetailJob.IsReady())return;
        auto Result=LakeDetailJob.Get();LakeDetailJob=TFuture<std::vector<truthlake::Mesh>>();
        // A fast fly-through can outrun the worker. Do not upload stale detail.
        if(Result.size()==LakeSources.size()&&FVector::DistSquared(Camera,LakePendingCamera)<256) {
            const double Start=FPlatformTime::Seconds();
            LakeBuilt=std::move(Result);for(int I=0;I<LakeMeshes.Num();++I)UploadLakeMesh(I,LakeBuilt[I]);
            LakeDetailCamera=LakePendingCamera;bLakeDetailReady=true;
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LAKE_DETAIL_UPLOAD mode=async ms=%.3f camera=%.6f,%.6f,%.6f"),(FPlatformTime::Seconds()-Start)*1000,Camera.X,Camera.Y,Camera.Z);
        }
    }
    if(bLakeDetailReady&&FVector::DistSquared(Camera,LakeDetailCamera)<(Force?1e-12:16.))return;
    auto Cancel=std::make_shared<std::atomic_bool>(false);LakeDetailCancel=Cancel;LakePendingCamera=Camera;
    // The worker owns only immutable plain C++ input and cancellation state.
    // A scene switch can release components immediately without a UObject race.
    auto Work=[Sources=LakeSources,Camera,Cancel]() {
        std::vector<truthlake::Mesh> Result(Sources.size());std::vector<size_t> Order(Sources.size());std::iota(Order.begin(),Order.end(),0);
        auto Distance=[&](size_t I){double D=DBL_MAX;for(const auto& V:Sources[I]->vertices)D=std::min(D,std::pow(V.x-Camera.X,2)+std::pow(V.y-Camera.Y,2)+std::pow(V.z-Camera.Z,2));return D;};
        std::vector<double> Distances;for(size_t I:Order)Distances.push_back(Distance(I));
        std::stable_sort(Order.begin(),Order.end(),[&](size_t A,size_t B){return Distances[A]<Distances[B];});
        size_t Remaining=600000;
        for(size_t I:Order) {
            if(Cancel->load())return std::vector<truthlake::Mesh>();
            Result[I]=truthlake::refine(*Sources[I],{Camera.X,Camera.Y,Camera.Z},Remaining,Cancel.get());
            if(Result[I].cancelled)return std::vector<truthlake::Mesh>();
            Remaining-=Result[I].faces.size()-Sources[I]->faces.size();
        }
        return Result;
    };
    if(Force) {
        const double Start=FPlatformTime::Seconds();LakeBuilt=Work();
        for(int I=0;I<LakeMeshes.Num();++I)UploadLakeMesh(I,LakeBuilt[I]);
        LakeDetailCamera=Camera;bLakeDetailReady=true;
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LAKE_DETAIL_UPLOAD mode=frozen ms=%.3f camera=%.6f,%.6f,%.6f"),(FPlatformTime::Seconds()-Start)*1000,Camera.X,Camera.Y,Camera.Z);
    } else LakeDetailJob=Async(EAsyncExecution::ThreadPool,MoveTemp(Work));
}

TSharedPtr<FJsonObject> ATruthSimulation::LakeDetailManifest() const {
    auto Object=MakeShared<FJsonObject>();Object->SetNumberField(TEXT("version"),1);
    Object->SetBoolField(TEXT("enabled"),!FParse::Param(FCommandLine::Get(),TEXT("TTLakeDetailOff")));
    Object->SetBoolField(TEXT("ready"),bLakeDetailReady);Object->SetNumberField(TEXT("extra_triangle_budget"),600000);
    Object->SetArrayField(TEXT("selection_camera_enu_m"),{MakeShared<FJsonValueNumber>(LakeDetailCamera.X),MakeShared<FJsonValueNumber>(LakeDetailCamera.Y),MakeShared<FJsonValueNumber>(LakeDetailCamera.Z)});
    Object->SetStringField(TEXT("model"),TEXT("Conforming shared-edge subdivision of source lake triangles within 128 m horizontal camera distance; desired edge max(0.0625,0.0075*d+0.0003*d*d) m for 3D camera distance d. 4 m camera rebuild threshold in demo, settled and frozen for each recording. Per-vertex maximum of requested and incident edge encoded conservatively to 8-bit logarithmic spacing. Wave displacement transitions from 6 to 10 edges per wavelength; optical spectrum remains pixel filtered. Source shoreline and islands retained. No new bathymetry."));
    TArray<TSharedPtr<FJsonValue>> Bodies;
    for(size_t I=0;I<LakeBuilt.size();++I) {
        auto B=MakeShared<FJsonObject>();B->SetNumberField(TEXT("source_triangles"),double(LakeSources[I]->faces.size()));B->SetNumberField(TEXT("triangles"),double(LakeBuilt[I].faces.size()));B->SetNumberField(TEXT("vertices"),double(LakeBuilt[I].vertices.size()));
        B->SetNumberField(TEXT("passes"),LakeBuilt[I].passes);B->SetBoolField(TEXT("budget_limited"),LakeBuilt[I].limited);
        const auto Bounds=LakeMeshes[int32(I)]->CalcBounds(LakeMeshes[int32(I)]->GetComponentTransform()).GetBox();
        B->SetNumberField(TEXT("bounds_min_z_m"),Bounds.Min.Z/100.);B->SetNumberField(TEXT("bounds_max_z_m"),Bounds.Max.Z/100.);
        Bodies.Add(MakeShared<FJsonValueObject>(B));
    }
    Object->SetArrayField(TEXT("bodies"),Bodies);return Object;
}

void ATruthSimulation::TickLakeDetailSweep() {
    if(!bVisualTest||VisualStage<2||bRunning||bPreparing||!FParse::Param(FCommandLine::Get(),TEXT("TTLakeDetailSweep"))||LakeSweepStep>=5||!OverviewCamera)return;
    const double Offsets[]={0,8,16,240,0};
    if(LakeSweepStep<0){LakeSweepOrigin=OverviewCamera->GetActorLocation();LakeSweepStep=0;}
    const FVector Target=LakeSweepOrigin+FVector(Offsets[LakeSweepStep]*100,0,0);OverviewCamera->SetActorLocation(Target);
    const FVector Expected(Target.X/100,-Target.Y/100,Target.Z/100);
    if(!bLakeDetailReady||LakeDetailJob.IsValid()||FVector::DistSquared(Expected,LakeDetailCamera)>1e-10){LakeSweepFrames=0;return;}
    if(++LakeSweepFrames<5)return;
    SaveLakeAudit(FString::Printf(TEXT("lake_sweep_%d.json"),LakeSweepStep));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LAKE_DETAIL_SWEEP step=%d camera=%.6f,%.6f,%.6f"),LakeSweepStep,Expected.X,Expected.Y,Expected.Z);
    ++LakeSweepStep;LakeSweepFrames=0;
}

void ATruthSimulation::SaveLakeAudit(const FString& Name) const {
    if(RunDirectory.IsEmpty()||LakeMeshes.IsEmpty())return;
    auto Object=LakeDetailManifest();TArray<TSharedPtr<FJsonValue>> Files;
    bool Valid=true;
    for(int32 I=0;I<LakeMeshes.Num();++I) {
        // Read the actual uploaded procedural section, including quantized
        // vertex attributes. Parent IDs are retained solely for verification.
        const auto* Section=LakeMeshes[I]->GetProcMeshSection(0);
        if(!Section||size_t(Section->ProcIndexBuffer.Num())!=LakeBuilt[I].faces.size()*3||size_t(Section->ProcVertexBuffer.Num())!=LakeBuilt[I].vertices.size()){Valid=false;break;}
        const FString File=FPaths::GetBaseFilename(Name)+FString::Printf(TEXT("_%d.bin"),I);
        TUniquePtr<FArchive> Writer(IFileManager::Get().CreateFileWriter(*(RunDirectory/File)));if(!Writer){Valid=false;break;}
        ANSICHAR Magic[8]={'T','T','L','A','K','E','0','1'};Writer->Serialize(Magic,8);
        uint32 Nv=Section->ProcVertexBuffer.Num(),Nf=Section->ProcIndexBuffer.Num()/3;*Writer<<Nv;*Writer<<Nf;
        for(const auto& V:Section->ProcVertexBuffer) {
            double E=V.Position.X/100.,N=-V.Position.Y/100.,Z=V.Position.Z/100.;float Fade=V.Color.R/255.f,Spacing=float(truthlake::decode_spacing(V.Color.G));
            *Writer<<E;*Writer<<N;*Writer<<Z;*Writer<<Fade;*Writer<<Spacing;
        }
        for(uint32 F=0;F<Nf;++F){uint32 A=Section->ProcIndexBuffer[F*3],B=Section->ProcIndexBuffer[F*3+1],C=Section->ProcIndexBuffer[F*3+2],Parent=LakeBuilt[I].faces[F].parent;*Writer<<A;*Writer<<B;*Writer<<C;*Writer<<Parent;}
        Writer->Close();Valid&=!Writer->IsError();Files.Add(MakeShared<FJsonValueString>(File));
    }
    Object->SetArrayField(TEXT("mesh_files"),Files);Object->SetBoolField(TEXT("readback_valid"),Valid);Object->SetNumberField(TEXT("time_s"),LakeTimeS);
    FString Json;FJsonSerializer::Serialize(Object.ToSharedRef(),TJsonWriterFactory<>::Create(&Json));Valid&=FFileHelper::SaveStringToFile(Json,*(RunDirectory/Name));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LAKE_DETAIL_AUDIT valid=%d files=%d"),Valid,Files.Num());
}
