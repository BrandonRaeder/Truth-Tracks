#include "TruthSimulation.h"
#include "TruthMeshPartition.h"
#include "TruthGroundShadows.h"
#include "TruthInlandWaterV4.h"
#include "ProceduralMeshComponent.h"
#include "KismetProceduralMeshLibrary.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "TruthStreetGround.h"
#include "TruthInfrastructure.h"

// traffic v2 road appearance (TruthRoadWear.cpp)
UMaterialInterface* TruthRoadAppearanceMaterial(const TSharedPtr<FJsonObject>& Scene,const TCHAR* Field,const TCHAR* Sub);
UMaterialInterface* TruthRoadAsphaltInstance(UObject* Owner,UMaterialInterface* Base,const TSharedPtr<FJsonObject>& Scene);   // imagery-anchored albedo
TArray<UProceduralMeshComponent*> TruthBuildRoadWear(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,const FTruthStreetGround* Ground,const FString& ScenePath);
void TruthRegisterRoadPaint(const AActor* Owner,UMaterialInstanceDynamic* Material);
void TruthResetRoadPaint(const AActor* Owner);

bool ATruthSimulation::BuildRoadSurfaces() {
    const TSharedPtr<FJsonObject>* Surfaces=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("road_surfaces"),Surfaces)) return false;
    // markings = legacy/yellow paint; markings_white = lanes_v1 white paint (lane/edge/stop lines, crosswalks, arrows).
    const TArray<FString> Names={TEXT("asphalt"),TEXT("sidewalk"),TEXT("markings"),TEXT("curbs"),TEXT("markings_white")};
    const bool LanePaint=(*Surfaces)->HasTypedField<EJson::Object>(TEXT("markings_v1"));
    const TArray<double> Offsets={4,18,LanePaint?4.5:4.15,0,4.5};
    // Legacy centre-line paint: yellow unless road_paint_v1 (tools/prepare_road_paint_v1.py, country from Natural
    // Earth admin-0 via lane_model_v1.conventions) says otherwise; lanes_v1 markings_v1 already carries its own colours.
    FLinearColor LegacyPaint=LanePaint?FLinearColor(.56,.37,.04):FLinearColor(.65,.48,.06);
    const TSharedPtr<FJsonObject>* RoadPaint=nullptr;
    if(!LanePaint&&LoadedScene->TryGetObjectField(TEXT("road_paint_v1"),RoadPaint)) {
        FString Centre;(*RoadPaint)->TryGetStringField(TEXT("centre_colour"),Centre);
        const TArray<TSharedPtr<FJsonValue>>* Rgb=nullptr;double C[3]={0,0,0};bool Sane=(*RoadPaint)->TryGetArrayField(TEXT("centre_linear_rgb"),Rgb)&&Rgb->Num()==3;
        for(int32 I=0;Sane&&I<3;++I) {Sane=(*Rgb)[I]->TryGetNumber(C[I])&&C[I]>=0&&C[I]<=1;}
        if(Sane) LegacyPaint=FLinearColor(C[0],C[1],C[2]);
        else if(Centre==TEXT("white")) LegacyPaint=FLinearColor(.6,.6,.58);
    }
    // road_appearance_v2 (tools/prepare_traffic_v2.py): asphalt v2 and worn retroreflective paint; absent -> unchanged
    UMaterialInterface* AsphaltV2=TruthRoadAsphaltInstance(this,TruthRoadAppearanceMaterial(LoadedScene,TEXT("asphalt"),nullptr),LoadedScene);
    UMaterialInterface* PaintV2=TruthRoadAppearanceMaterial(LoadedScene,TEXT("paint"),nullptr);
    TruthResetRoadPaint(this);
    // street ground v1: draws the sidewalk top + kerbs itself and resurfaces / hides asphalt, paint and wear triangles
    const TSharedPtr<FTruthStreetGround> Ground=TruthLoadStreetGround(LoadedScene);
    const TArray<FLinearColor> Colors={FLinearColor(.045,.048,.05),FLinearColor(.28,.27,.25),LegacyPaint,FLinearColor(.28,.27,.25),FLinearColor(.6,.6,.58)};
    for(int32 Section=0;Section<Names.Num();++Section) {
        if(!(*Surfaces)->HasTypedField<EJson::Object>(Names[Section])) continue;
        if(Ground&&Ground->bReplaceSidewalk&&(Section==1||Section==3)) continue;
        const auto Data=(*Surfaces)->GetObjectField(Names[Section]);
        bool BakedHeight=false;Data->TryGetBoolField(TEXT("baked_terrain_height"),BakedHeight);
        const auto& Positions=Data->GetArrayField(TEXT("vertices"));
        if(Positions.IsEmpty()) continue;
        TArray<FVector> V,N;TArray<FVector2D> UV;TArray<int32> Tri;TArray<FProcMeshTangent> Tangents;TArray<FLinearColor> VertexColors;
        int32 VertexIndex=0;
        for(const auto& Value:Positions) {
            const auto& P=Value->AsArray();const double X=P[0]->AsNumber()*100,Y=-P[1]->AsNumber()*100;
            V.Add(FVector(X,Y,(BakedHeight?P[2]->AsNumber()*100:TerrainHeight(X,Y))+Offsets[Section]));
            if(Section==3) {const auto& Q=Data->GetArrayField(TEXT("uv_m"))[VertexIndex]->AsArray();UV.Add(FVector2D(Q[0]->AsNumber(),Q[1]->AsNumber()));}
            else UV.Add(FVector2D(X/400,Y/400));
            ++VertexIndex;
        }
        // ENU CCW becomes clockwise after north->south reflection, matching
        // Unreal's front-face winding for an upward-facing surface.
        const auto& Indices=Data->GetArrayField(TEXT("triangles"));
        for(const auto& Index:Indices) Tri.Add(Index->AsNumber());
        TArray<int32> SourceTriangle;   // scene triangle index of each kept triangle once the deck filter removed some
        TruthInfraFilterRoad(LoadedScene,Names[Section],Tri.Num()/3,Tri,&SourceTriangle);   // infrastructure v1: carriageways drawn on bridge decks
        if(Section==0) {
            auto ENU=[](FVector P){return truthtraffic::Vec{P.X/100,-P.Y/100,P.Z/100};};
            for(int32 I=0;I<Tri.Num();I+=3) ContactRoad.add(ENU(V[Tri[I]]),ENU(V[Tri[I+1]]),ENU(V[Tri[I+2]]));
        }
        // after ContactRoad: resurfaced carriageway stays the vehicle contact surface, only its drawing moves to the layer
        if(Ground&&Section!=1&&Section!=3) TruthStreetGroundFilter(Ground.Get(),Section==0?FString(TEXT("asphalt")):FString(Names[Section]),Tri,SourceTriangle.IsEmpty()?nullptr:&SourceTriangle);
        // Inland water v4: no paved strips on open water (OSM winter ice roads / fords); bridges stay.
        if(const int32 Wet=truthinland4::DropTrianglesOnWater(V,Tri))UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ROAD_ON_WATER_DROPPED section=%s triangles=%d"),*Names[Section],Wet);
        if(Tri.IsEmpty())continue;
        N.Init(FVector::ZeroVector,V.Num());
        for(int32 I=0;I<Tri.Num();I+=3) {
            const int32 A=Tri[I],B=Tri[I+1],C=Tri[I+2];
            const FVector Normal=FVector::CrossProduct(V[C]-V[A],V[B]-V[A]);
            N[A]+=Normal;N[B]+=Normal;N[C]+=Normal;
        }
        Tangents.Reserve(V.Num());
        if(Section==3) {
            // Curb UVs follow the boundary and point down. Derive the basis
            // from those UVs; world-XY projection would stretch vertical faces.
            // Each exposed edge owns four vertices: sharp corners must not be
            // welded. This linear pass avoids the generic overlap search.
            for(int32 I=0;I<V.Num();++I) {
                N[I].Normalize();const int32 Start=(I/4)*4;
                FVector T=V[Start+3]-V[Start];T.Z=0;T.Normalize();
                Tangents.Add(FProcMeshTangent(T,FVector::DotProduct(FVector::CrossProduct(N[I],T),-FVector::UpVector)<0));
            }
        } else for(int32 I=0;I<V.Num();++I) {
            N[I].Normalize();
            const auto P=V[I];const FVector T(50,0,TerrainHeight(P.X+25,P.Y)-TerrainHeight(P.X-25,P.Y));
            Tangents.Add(FProcMeshTangent((T-N[I]*FVector::DotProduct(T,N[I])).GetSafeNormal(),false));
        }
        const auto Components=TruthPartitionMesh(this,RootComponent,V,Tri,N,UV,Tangents,Section!=2&&Section!=4);
        for(auto* Component:Components){SceneComponents.Add(Component);TruthRegisterGroundLayer(Component);}   // VSM: near-camera shadows only (TruthGroundShadows.h)
        UMaterialInterface* Surface=nullptr;
        if(Section==0&&AsphaltV2) Surface=AsphaltV2;
        else if((Section==2||Section==4)&&PaintV2) {
            auto* Paint=UMaterialInstanceDynamic::Create(PaintV2,this);Paint->SetVectorParameterValue(TEXT("PaintColor"),Colors[Section]);
            TruthRegisterRoadPaint(this,Paint);Surface=Paint;
        }
        else if(Section<2) Surface=LoadObject<UMaterialInterface>(nullptr,Section==0?TEXT("/Game/Materials/M_Surface_asphalt.M_Surface_asphalt"):TEXT("/Game/Materials/M_Surface_concrete.M_Surface_concrete"));
        if(Section==3) Surface=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_Surface_curb.M_Surface_curb"));
        if(!Surface) {auto* Material=UMaterialInstanceDynamic::Create(BaseMaterial,this);Material->SetVectorParameterValue(TEXT("BaseColor"),Colors[Section]);Surface=Material;}
        for(auto* Component:Components)Component->SetMaterial(0,Surface);
        if(Section==3) UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CURB_FACES vertices=%d triangles=%d"),V.Num(),Tri.Num()/3);
    }
    for(auto* Wear:TruthBuildRoadWear(this,RootComponent,LoadedScene,Ground.Get(),LoadedScenePath))SceneComponents.Add(Wear);
    if(Ground) for(auto* C:TruthBuildStreetGround(this,RootComponent,*Ground))SceneComponents.Add(C);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_JOINED_ROAD_SURFACES"));
    BuildLaneSignals();
    return true;
}
