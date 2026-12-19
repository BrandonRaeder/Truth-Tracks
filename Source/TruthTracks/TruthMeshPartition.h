#pragma once
#include "ProceduralMeshComponent.h"

// Keep shadow-caster bounds local. A kilometre-wide procedural primitive makes
// every local light process the whole road/terrain buffer in non-Nanite VSM.
// Source vertices, UVs, normals, winding and collision triangles are unchanged.
inline TArray<UProceduralMeshComponent*> TruthPartitionMesh(
    AActor* Owner,USceneComponent* Root,const TArray<FVector>& V,
    const TArray<int32>& Tri,const TArray<FVector>& N,const TArray<FVector2D>& UV,
    const TArray<FProcMeshTangent>& Tangents,bool Collision,double CellSizeCm=6400,
    const TArray<FLinearColor>* SourceColors=nullptr,const TArray<FVector2D>* SourceUV1=nullptr) {
    TMap<FIntPoint,TArray<int32>> Groups;
    for(int32 I=0;I<Tri.Num();I+=3) {
        const FVector P=(V[Tri[I]]+V[Tri[I+1]]+V[Tri[I+2]])/3;
        Groups.FindOrAdd(FIntPoint(FMath::FloorToInt(P.X/CellSizeCm),FMath::FloorToInt(P.Y/CellSizeCm))).Add(I);
    }
    TArray<FIntPoint> Keys;Groups.GetKeys(Keys);
    Keys.Sort([](const FIntPoint& A,const FIntPoint& B){return A.X==B.X?A.Y<B.Y:A.X<B.X;});
    TArray<UProceduralMeshComponent*> Result;int64 Total=0;int32 MaxTriangles=0;
    for(const FIntPoint Key:Keys) {
        TMap<int32,int32> Remap;TArray<FVector> PV,PN;TArray<FVector2D> PU,PU1;
        TArray<int32> PT;TArray<FProcMeshTangent> PB;TArray<FLinearColor> Colors;
        for(int32 Start:Groups[Key])for(int32 J=0;J<3;++J) {
            const int32 Old=Tri[Start+J];int32* Found=Remap.Find(Old);
            if(Found)PT.Add(*Found);
            else {const int32 New=PV.Num();Remap.Add(Old,New);PT.Add(New);PV.Add(V[Old]);PN.Add(N[Old]);PU.Add(UV[Old]);if(SourceUV1)PU1.Add((*SourceUV1)[Old]);PB.Add(Tangents[Old]);if(SourceColors)Colors.Add((*SourceColors)[Old]);}
        }
        auto* C=NewObject<UProceduralMeshComponent>(Owner);C->SetupAttachment(Root);
        C->SetMobility(EComponentMobility::Static);C->bUseAsyncCooking=true;
        C->RegisterComponent();
        if(SourceUV1){const TArray<FVector2D> Empty;C->CreateMeshSection_LinearColor(0,PV,PT,PN,PU,PU1,Empty,Empty,Colors,PB,Collision,false);}
        else C->CreateMeshSection_LinearColor(0,PV,PT,PN,PU,Colors,PB,Collision);
        Result.Add(C);Total+=PT.Num();MaxTriangles=FMath::Max(MaxTriangles,PT.Num()/3);
    }
    check(Total==Tri.Num());
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_MESH_PARTITION source_triangles=%d output_triangles=%lld components=%d max_triangles=%d cell_m=%.1f"),Tri.Num()/3,Total/3,Result.Num(),MaxTriangles,CellSizeCm/100);
    return Result;
}
