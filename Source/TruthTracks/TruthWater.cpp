#include "TruthSimulation.h"
#include "TruthCoastalData.h"
#include "LakeWaves.h"
#include "TruthLakeMeshComponent.h"
#include "TruthSatelliteSeabed.h"
#include "TruthWaterV2.h"
#include "TruthInlandWaterV3.h"
#include "TruthInlandWaterV4.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/Material.h"
#include "EngineUtils.h"
#include "WaterBodyOceanActor.h"
#include "WaterBodyOceanComponent.h"
#include "WaterZoneActor.h"
#include "WaterMeshComponent.h"
#include "WaterSubsystem.h"
#include "WaterBodyManager.h"
#include "WaterRuntimeSettings.h"
#include "Components/StaticMeshComponent.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "LandscapeProxy.h"
#include "TruthOceanField.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Math/Float16.h"

bool ATruthSimulation::EncodeCoastalSpacing(double Actual,double& Encoded) const {
    if(!FMath::IsFinite(Actual)||Actual<0||Actual>double(FFloat16::MaxF16Float))return false;
    FFloat16 Half{float(Actual)};
    if(double(Half.GetFloat())<Actual)++Half.Encoded;
    Encoded=double(Half.GetFloat());
    return FMath::IsFinite(Encoded)&&Encoded>=Actual&&Encoded<=double(FFloat16::MaxF16Float);
}

bool ATruthSimulation::StampCoastalSpacing(UProceduralMeshComponent* Mesh) {
    if(!Mesh)return false;
    // The submitted position buffer is float32 even with UE's double FVector.
    // Unit world scale makes its local incident lengths world-metre lengths.
    if(!Mesh->GetComponentScale().Equals(FVector::OneVector,1e-9))return false;
    const TWeakObjectPtr<UProceduralMeshComponent> Key(Mesh);
    if(CoastalSpacingStamped.Contains(Key))return true;
    bool Any=false;
    for(int32 SectionIndex=0;SectionIndex<Mesh->GetNumSections();++SectionIndex) {
        const auto* Section=Mesh->GetProcMeshSection(SectionIndex);if(!Section||Section->ProcVertexBuffer.IsEmpty())continue;
        const auto Original=Section->ProcVertexBuffer;const auto Indices=Section->ProcIndexBuffer;
        TArray<double> Spacing;Spacing.Init(0.,Original.Num());
        if(Indices.Num()%3)return false;
        for(int32 I=0;I<Indices.Num();I+=3)for(int32 E=0;E<3;++E) {
            const uint32 A=Indices[I+E],B=Indices[I+(E+1)%3];
            if(A>=uint32(Original.Num())||B>=uint32(Original.Num()))return false;
            const FVector PA(FVector3f(Original[A].Position)),PB(FVector3f(Original[B].Position));
            const double Edge=(PA-PB).Length()/100.;
            Spacing[A]=FMath::Max(Spacing[A],Edge);Spacing[B]=FMath::Max(Spacing[B],Edge);
        }
        TArray<FVector> V,N;TArray<FVector2D> UV0,UV1,UV2,UV3;TArray<FColor> Colors;TArray<FProcMeshTangent> Tangents;
        for(int32 I=0;I<Original.Num();++I) {
            double Encoded=0;if(!EncodeCoastalSpacing(Spacing[I],Encoded)) {
                bCoastalDetailInvalid=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_COASTAL_SPACING_OUT_OF_FP16_RANGE edge_m=%.9g"),Spacing[I]);return false;
            }
            const auto& P=Original[I];V.Add(P.Position);N.Add(P.Normal);UV0.Add(P.UV0);UV1.Add(FVector2D(Encoded,1));
            UV2.Add(P.UV2);UV3.Add(P.UV3);Colors.Add(P.Color);Tangents.Add(P.Tangent);
        }
        Mesh->UpdateMeshSection(SectionIndex,V,N,UV0,UV1,UV2,UV3,Colors,Tangents);
        const auto* Updated=Mesh->GetProcMeshSection(SectionIndex);
        if(!Updated||Updated->ProcVertexBuffer.Num()!=Original.Num()||Updated->ProcIndexBuffer!=Indices)return false;
        for(int32 I=0;I<Original.Num();++I) {
            const auto& P=Updated->ProcVertexBuffer[I];const auto& Before=Original[I];
            if(P.Position!=Before.Position||P.Normal!=Before.Normal||P.UV0!=Before.UV0||P.UV2!=Before.UV2||P.UV3!=Before.UV3||
               P.Color!=Before.Color||P.Tangent.TangentX!=Before.Tangent.TangentX||P.Tangent.bFlipTangentY!=Before.Tangent.bFlipTangentY||
               P.UV1!=UV1[I]||P.UV1.X<Spacing[I]||double(FFloat16(float(P.UV1.X)).GetFloat())!=P.UV1.X)return false;
        }
        Any=true;
    }
    if(Any){CoastalSpacingStamped.Add(Key);if(Mesh==RuntimeWaterMesh)bCoastalCoreSpacingReady=true;}
    return Any;
}

bool ATruthSimulation::IsCoastalSpacingReady(const FString& MaterialId) const {
    if(MaterialId==TEXT("core_runtime"))return RuntimeWaterMesh&&RuntimeWaterMesh->GetComponentScale().Equals(FVector::OneVector,1e-9)&&bCoastalCoreSpacingReady&&CoastalSpacingStamped.Contains(TWeakObjectPtr<UProceduralMeshComponent>(RuntimeWaterMesh.Get()));
    if(MaterialId==TEXT("context_runtime")) {
        if(ContextWaterMeshes.IsEmpty())return false;
        for(auto* Mesh:ContextWaterMeshes)if(!Mesh||!Mesh->GetComponentScale().Equals(FVector::OneVector,1e-9)||!CoastalSpacingStamped.Contains(TWeakObjectPtr<UProceduralMeshComponent>(Mesh)))return false;
        return true;
    }
    return false; // Native Water vertex factories have no verified spacing channel.
}

namespace {
double NativeDisplacementEdge(const TSharedPtr<FJsonObject>& Scene,double Radius) {
    const TSharedPtr<FJsonObject>* Context=nullptr;const TSharedPtr<FJsonObject>* Overlap=nullptr;double Width=0;
    if(!Scene||!Scene->TryGetObjectField(TEXT("surroundings"),Context))return 0;
    if((*Context)->TryGetObjectField(TEXT("native_water_overlap"),Overlap))(*Overlap)->TryGetNumberField(TEXT("width_m"),Width);
    if(!FMath::IsFinite(Width))Width=0;
    return Radius*1.25-FMath::Clamp(Width,0.,20.);
}
}

void ATruthSimulation::BuildWater() {
    const bool InspectSeabed=bVisualTest&&FParse::Param(FCommandLine::Get(),TEXT("TTInspectSeabed"));
    // Restore an authored actor before switching/reloading a scene; offsets are transient.
    if(NativeOcean) {
        NativeOcean->GetOwner()->SetActorLocation(NativeOceanOriginalLocation);NativeOcean->SetHeightOffset(NativeOceanOriginalOffset);
        FOnWaterBodyChangedParams Params;Params.bShapeOrPositionChanged=true;NativeOcean->OnWaterBodyChanged(Params);
        NativeOcean->UpdateMaterialInstances();
        NativeOcean->MarkOwningWaterZoneForRebuild(EWaterZoneRebuildFlags::All,false);
        if(auto* Manager=UWaterSubsystem::GetWaterBodyManager(GetWorld()))Manager->RequestGPUDataRebuild();
    }
    NativeOcean=nullptr;RuntimeWaterMaterial=nullptr;RuntimeWaterMesh=nullptr;WaterTimeS=0;
    WaterOriginM=0;LoadedScene->GetObjectField(TEXT("origin"))->TryGetNumberField(TEXT("altitude_m"),WaterOriginM);
    WaterBaseM=0;
    const TSharedPtr<FJsonObject>* Coast=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("coast"),Coast)) {double Local=0;if((*Coast)->TryGetNumberField(TEXT("water_surface_local_m"),Local))WaterBaseM=Local+WaterOriginM;}
    AppliedWaterLevelM=WaterBaseM;LoadTides();
    const FName CoastTag=TruthCoastalTag(LoadedScene);
    for(TActorIterator<AWaterBodyOcean> It(GetWorld());It;++It) {
        if(!It->ActorHasTag(TEXT("TruthTracksNativeWater")) || !It->ActorHasTag(FName(*SceneName)))continue;
        if(!CoastTag.IsNone() && !It->ActorHasTag(CoastTag))continue;
        NativeOcean=Cast<UWaterBodyOceanComponent>(It->GetWaterBodyComponent());
        if(!NativeOcean)continue;
        NativeOceanOriginalLocation=It->GetActorLocation();NativeOceanOriginalOffset=NativeOcean->GetHeightOffset();
        const TCHAR* MaterialPath=HasSpectralCoast()?TEXT("/Game/Materials/M_NativeWater_Spectral.M_NativeWater_Spectral"):FParse::Param(FCommandLine::Get(),TEXT("TTStockNativeWater"))?TEXT("/Water/Materials/WaterSurface/Water_Material_Ocean.Water_Material_Ocean"):FParse::Param(FCommandLine::Get(),TEXT("TTLegacyVesselWater"))?TEXT("/Game/Materials/M_NativeWater.M_NativeWater"):TEXT("/Game/Materials/M_NativeWater_VesselWakes.M_NativeWater_VesselWakes");
        auto* WaterMaterial=LoadObject<UMaterialInterface>(nullptr,MaterialPath);
        if(!WaterMaterial)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_NATIVE_WATER_MATERIAL_MISSING"));
        NativeOcean->SetWaterMaterial(WaterMaterial);
        if(auto* Material=NativeOcean->GetWaterMaterialInstance())Material->SetScalarParameterValue(TEXT("ContextEdgeHalfSizeM"),NativeDisplacementEdge(LoadedScene,RadiusM));
        if(!NativeOcean->GetWaterInfoMaterialInstance())NativeOcean->SetWaterInfoMaterial(GetDefault<UWaterRuntimeSettings>()->GetDefaultWaterInfoMaterial());
        // WaterInfo meshes bake their material slot during editor authoring.
        // Repair old maps without requiring an editor-only mesh regeneration.
        TInlineComponentArray<UStaticMeshComponent*> InfoMeshes(*It);
        for(auto* Info:InfoMeshes)if(Info->GetClass()->GetFName()==TEXT("WaterBodyInfoMeshComponent")) {
            Info->SetMobility(EComponentMobility::Movable);
            Info->SetMaterial(0,NativeOcean->GetWaterInfoMaterialInstance());
        }
        WaterBaseM=NativeOcean->GetConstantSurfaceZ()/100.+WaterOriginM;
        // Keep the component plane and query plane equal. UE's Water mesh
        // builder takes SurfaceBaseHeight directly from component location;
        // a separate positive HeightOffset can make its base plane disagree
        // with the query plane even when numerical tide readback is correct.
        It->GetRootComponent()->SetMobility(EComponentMobility::Movable);
        NativeOcean->SetHeightOffset(0);
        UpdateWater(0);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_NATIVE_WATER coast_tag=%s"),*CoastTag.ToString());
        if(auto* Zone=NativeOcean->GetWaterZone()) {
            auto* WaterMesh=Zone->GetWaterMeshComponent();WaterMesh->SetVisibility(!InspectSeabed);WaterMesh->Update();int32 Bodies=0;
            Zone->ForEachWaterBodyComponent([&](UWaterBodyComponent*){++Bodies;return true;});
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_NATIVE_WATER_RENDER body_render=%d affects_mesh=%d zone_hidden=%d mesh_visible=%d mesh_hidden=%d bodies=%d materials=%d component_z=%.4f"),NativeOcean->ShouldRender(),NativeOcean->AffectsWaterMesh(),Zone->IsHidden(),WaterMesh->IsVisible(),WaterMesh->bHiddenInGame,Bodies,WaterMesh->GetUsedMaterialsSet().Num(),NativeOcean->GetComponentLocation().Z);
        }
        return;
    }
    const TSharedPtr<FJsonObject>* Surface=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("water_surfaces"),Surface)) return;
    const auto& Vertices=(*Surface)->GetArrayField(TEXT("vertices"));
    if(Vertices.IsEmpty()) return;
    auto* Template=LoadObject<UMaterialInterface>(nullptr,HasSpectralCoast()?TEXT("/Game/Materials/M_RuntimeWater_Spectral.M_RuntimeWater_Spectral"):FParse::Param(FCommandLine::Get(),TEXT("TTLegacyVesselWater"))?TEXT("/Game/Materials/M_RuntimeWater.M_RuntimeWater"):TEXT("/Game/Materials/M_RuntimeWater_VesselWakes.M_RuntimeWater_VesselWakes"));
    if(!Template) {UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_RUNTIME_WATER_MATERIAL_MISSING"));return;}
    TArray<FVector> V,N;TArray<FVector2D> UV;TArray<int32> T;
    TArray<FLinearColor> C;TArray<FProcMeshTangent> Tangents;
    const auto& Fade=(*Surface)->GetArrayField(TEXT("shore_fade"));
    for(int32 I=0;I<Vertices.Num();++I) {
        const auto& P=Vertices[I]->AsArray();
        V.Add(FVector(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,P[2]->AsNumber()*100));
        N.Add(FVector::UpVector);UV.Add(FVector2D(P[0]->AsNumber(),-P[1]->AsNumber()));
        C.Add(FLinearColor(Fade[I]->AsNumber(),0,0,1));Tangents.Add(FProcMeshTangent(1,0,0));
    }
    // ENU CCW becomes Unreal's clockwise front face after north -> south.
    for(const auto& I:(*Surface)->GetArrayField(TEXT("triangles"))) T.Add(int32(I->AsNumber()));
    if(HasSpectralCoast()&&T.Num()>=3) {
        // Coastal shelter (spectral coast only): the deep-water spectrum is one open-sea realization, so a harbour behind a
        // breakwater or a lee shore got open-coast storm waves. Per vertex, rays march upwind (wind-from bearing, +-15 deg)
        // over a 4 m water mask of this mesh; land within the march limits the local fetch F and the wave fade is scaled by
        // the fetch-limited height ratio sqrt(F / scenario fetch) (Hs ~ sqrt(F)), floored at .15 for swell diffracting in.
        // Rays leaving the mesh bounds count as open water. Prepared ships stay in full-fade water (check_spectral_hull_wave_fade).
        FBox2D Bounds(ForceInit);for(const auto& P:V)Bounds+=FVector2D(P.X/100,-P.Y/100);
        const double Cell=4;const int32 GW=FMath::Clamp(FMath::CeilToInt32(Bounds.GetSize().X/Cell)+1,1,4096),GH=FMath::Clamp(FMath::CeilToInt32(Bounds.GetSize().Y/Cell)+1,1,4096);
        TBitArray<> WaterCell(false,GW*GH);
        for(int32 K=0;K+2<T.Num();K+=3) {
            const FVector2D A(V[T[K]].X/100,-V[T[K]].Y/100),B(V[T[K+1]].X/100,-V[T[K+1]].Y/100),Cc(V[T[K+2]].X/100,-V[T[K+2]].Y/100);
            const int32 X0=FMath::Max(0,FMath::FloorToInt32((FMath::Min3(A.X,B.X,Cc.X)-Bounds.Min.X)/Cell)),X1=FMath::Min(GW-1,FMath::CeilToInt32((FMath::Max3(A.X,B.X,Cc.X)-Bounds.Min.X)/Cell));
            const int32 Y0=FMath::Max(0,FMath::FloorToInt32((FMath::Min3(A.Y,B.Y,Cc.Y)-Bounds.Min.Y)/Cell)),Y1=FMath::Min(GH-1,FMath::CeilToInt32((FMath::Max3(A.Y,B.Y,Cc.Y)-Bounds.Min.Y)/Cell));
            const double Den=(B.Y-Cc.Y)*(A.X-Cc.X)+(Cc.X-B.X)*(A.Y-Cc.Y);if(FMath::Abs(Den)<1e-9)continue;
            for(int32 Y=Y0;Y<=Y1;++Y)for(int32 X=X0;X<=X1;++X) {
                const double Px=Bounds.Min.X+(X+.5)*Cell,Py=Bounds.Min.Y+(Y+.5)*Cell;
                const double L1=((B.Y-Cc.Y)*(Px-Cc.X)+(Cc.X-B.X)*(Py-Cc.Y))/Den,L2=((Cc.Y-A.Y)*(Px-Cc.X)+(A.X-Cc.X)*(Py-Cc.Y))/Den;
                if(L1>=-.02&&L2>=-.02&&L1+L2<=1.02)WaterCell[Y*GW+X]=true;
            }
        }
        const double Fetch=FMath::Max(100.,OceanFetchM),MaxMarch=3000;int32 Sheltered=0;double MinShelter=1;
        for(int32 I=0;I<V.Num();++I) {
            const FVector2D P(V[I].X/100,-V[I].Y/100);double Sum=0;
            for(const double Spread:{-15.,0.,15.}) {
                const double Bearing=FMath::DegreesToRadians(OceanWindFromDeg+Spread);const FVector2D D(FMath::Sin(Bearing),FMath::Cos(Bearing));
                double F=-1;
                for(double S=8;S<=MaxMarch;S+=Cell) {
                    const FVector2D Q=P+D*S;const int32 X=FMath::FloorToInt32((Q.X-Bounds.Min.X)/Cell),Y=FMath::FloorToInt32((Q.Y-Bounds.Min.Y)/Cell);
                    if(X<0||Y<0||X>=GW||Y>=GH)break;          // left the mapped water: open sea upwind
                    if(!WaterCell[Y*GW+X]){F=S;break;}
                }
                Sum+=F<0?1.:FMath::Clamp(FMath::Sqrt(F/Fetch),.15,1.);
            }
            const double Shelter=Sum/3;MinShelter=FMath::Min(MinShelter,Shelter);if(Shelter<.95)++Sheltered;
            C[I].R*=float(Shelter);
        }
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_COASTAL_SHELTER vertices=%d sheltered=%d min=%.3f wind_from=%.1f fetch_m=%.0f"),V.Num(),Sheltered,MinShelter,OceanWindFromDeg,Fetch);
    }
    auto* Mesh=NewObject<UTruthLakeMeshComponent>(this);
    Mesh->DisplacementEnvelopeCm=HasSpectralCoast()?2000.:30.;
    RuntimeWaterMesh=Mesh;Mesh->SetMobility(EComponentMobility::Movable);
    Mesh->SetupAttachment(RootComponent);Mesh->RegisterComponent();SceneComponents.Add(Mesh);
    Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Mesh->SetVisibility(!InspectSeabed);
    Mesh->SetCastShadow(false);Mesh->SetBoundsScale(1.01f);
    Mesh->CreateMeshSection_LinearColor(0,V,T,N,UV,C,Tangents,false);
    if(HasSpectralCoast()) {
        auto Source=std::make_shared<truthlake::Mesh>();
        Source->vertices.reserve(V.Num());Source->faces.reserve(T.Num()/3);
        for(int32 I=0;I<V.Num();++I)Source->vertices.push_back({V[I].X/100.,-V[I].Y/100.,V[I].Z/100.,float(C[I].R),2});
        for(int32 I=0;I<T.Num();I+=3)Source->faces.push_back({uint32(T[I]),uint32(T[I+1]),uint32(T[I+2]),uint32(I/3)});
        truthlake::measure_spacing_exact(*Source);CoastalSource=Source;CoastalBuilt=*Source;
    }
    RuntimeWaterMaterial=UMaterialInstanceDynamic::Create(Template,this);
    Mesh->SetMaterial(0,RuntimeWaterMaterial);WaterTimeS=0;
    if(HasSpectralCoast()&&!StampCoastalSpacing(Mesh))bCoastalDetailInvalid=true;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_RUNTIME_WATER vertices=%d triangles=%d"),V.Num(),T.Num()/3);
    if(auto* Seabed=TruthBuildSatelliteSeabed(this,RootComponent,LoadedScene))SceneComponents.Add(Seabed);
    if(!HasSpectralCoast())truthwater2::BuildSurf(this,RootComponent,LoadedScene,TEXT("core"),SceneComponents);
}

void ATruthSimulation::BuildInlandWater() {
    ResetLakeDetail();
    InlandWaterMaterials.Empty();LakeWaveAudit.Empty();LakeTimeS=LakePreviousTimeS=LakeLastSubmittedS=0;const TSharedPtr<FJsonObject>* Inland=nullptr;
    // Inland water v4: water level / fetch grids from every rendered inland surface, v4 material and data (when present).
    truthinland4::Begin(LoadedScene);
    // Inland water v3: sloped rivers, context-ring lakes, shore sedge (replaced v2 terrace bodies are hidden below).
    const TSet<FString> ReplacedV2=truthinland3::Build(this,RootComponent,LoadedScene,SceneComponents,LakeWindSpeed,LakeWindFromDeg);
    auto BuildBodies=[&]() {
    if(!LoadedScene->TryGetObjectField(TEXT("inland_water"),Inland))return;
    const auto& Bodies=(*Inland)->GetArrayField(TEXT("bodies"));if(Bodies.IsEmpty())return;
    UMaterialInterface* Template=truthinland4::Template();
    if(!Template)Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_InlandWater.M_InlandWater"));
    if(!Template){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INLAND_WATER_MATERIAL_MISSING"));return;}
    for(const auto& Value:Bodies) {
        const auto Body=Value->AsObject();const auto& Points=Body->GetArrayField(TEXT("vertices"));const auto& Fade=Body->GetArrayField(TEXT("shore_fade"));
        auto Data=std::make_shared<truthlake::Mesh>();
        for(int32 I=0;I<Points.Num();++I){const auto& P=Points[I]->AsArray();Data->vertices.push_back({P[0]->AsNumber(),P[1]->AsNumber(),P[2]->AsNumber(),truthinland4::SeamFade(P[0]->AsNumber(),P[1]->AsNumber(),float(Fade[I]->AsNumber())),0});}
        const auto& Indices=Body->GetArrayField(TEXT("triangles"));
        for(int32 I=0;I<Indices.Num();I+=3)Data->faces.push_back({uint32(Indices[I]->AsNumber()),uint32(Indices[I+1]->AsNumber()),uint32(Indices[I+2]->AsNumber()),uint32(I/3)});
        truthlake::measure_spacing(*Data);LakeSources.push_back(Data);LakeBuilt.push_back(*Data);
        auto* Mesh=NewObject<UTruthLakeMeshComponent>(this);Mesh->SetupAttachment(RootComponent);Mesh->RegisterComponent();SceneComponents.Add(Mesh);LakeMeshes.Add(Mesh);
        Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);Mesh->SetCastShadow(false);
        Mesh->SetVisibility(!(bVisualTest&&FParse::Param(FCommandLine::Get(),TEXT("TTInspectSeabed"))));
        UploadLakeMesh(LakeMeshes.Num()-1,*Data);
        auto* Material=UMaterialInstanceDynamic::Create(Template,this);Mesh->SetMaterial(0,Material);InlandWaterMaterials.Add(Material);
        const TSharedPtr<FJsonObject>* Optics=nullptr;
        if(Body->TryGetObjectField(TEXT("optics"),Optics)&&(*Optics)->GetStringField(TEXT("status"))==TEXT("inferred")) {
            const auto& S=(*Optics)->GetArrayField(TEXT("scattering_per_m"));const auto& A=(*Optics)->GetArrayField(TEXT("absorption_per_m"));
            Material->SetVectorParameterValue(TEXT("ScatteringPerCm"),FLinearColor(S[0]->AsNumber()/100,S[1]->AsNumber()/100,S[2]->AsNumber()/100));
            Material->SetVectorParameterValue(TEXT("AbsorptionPerCm"),FLinearColor(A[0]->AsNumber()/100,A[1]->AsNumber()/100,A[2]->AsNumber()/100));
            Material->SetScalarParameterValue(TEXT("PhaseG"),(*Optics)->GetNumberField(TEXT("phase_g")));
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_OPTICS id=%s model=aerial_rgb_prior"),*Body->GetStringField(TEXT("id")));
        }
        if(ReplacedV2.Contains(Body->GetStringField(TEXT("id")))){Mesh->SetVisibility(false);Mesh->SetHiddenInGame(true);}
        else {
            truthinland4::Register(Material,Body->GetStringField(TEXT("id")),false);
            TArray<FVector> Enu;TArray<int32> Tri;for(const auto& P:Data->vertices)Enu.Add(FVector(P.x,P.y,P.z));
            for(const auto& F:Data->faces)Tri.Append({int32(F.a),int32(F.b),int32(F.c)});FString Kind;Body->TryGetStringField(TEXT("water_kind"),Kind);truthinland4::AddSurface(Enu,Tri,false,Kind!=TEXT("river"));
        }
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_WATER id=%s level_local_m=%.6f vertices=%d triangles=%d"),*Body->GetStringField(TEXT("id")),Body->GetNumberField(TEXT("water_level_local_m")),Points.Num(),Indices.Num()/3);
    }
    };
    BuildBodies();
    truthinland4::Finish(this,RootComponent,SceneComponents,LakeWindSpeed,LakeWindFromDeg,GroundClassMaterial==nullptr);
    ApplyLakeWind();
}

void ATruthSimulation::ApplyLakeWind() {
    ApplyWetlandWind();
    truthinland3::ApplyWind(this,LakeWindSpeed,LakeWindFromDeg);
    truthinland4::ApplyWind(LakeWindSpeed,LakeWindFromDeg);
    LakeWaveAudit.Empty();if(InlandWaterMaterials.IsEmpty())return;
    const auto& Bodies=LoadedScene->GetObjectField(TEXT("inland_water"))->GetArrayField(TEXT("bodies"));
    for(int BodyIndex=0;BodyIndex<Bodies.Num();++BodyIndex) {
        const auto Body=Bodies[BodyIndex]->AsObject();const auto& Points=Body->GetArrayField(TEXT("vertices"));const auto& Indices=Body->GetArrayField(TEXT("triangles"));
        if(Indices.IsEmpty()){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WIND_INVALID empty mesh"));return;}
        TArray<FVector2D> XY;for(const auto& Value:Points){const auto& P=Value->AsArray();XY.Add(FVector2D(P[0]->AsNumber(),P[1]->AsNumber()));}
        TMap<uint64,int> Counts;TArray<double> Areas;double TotalArea=0;
        auto Cross=[](FVector2D A,FVector2D B){return A.X*B.Y-A.Y*B.X;};
        for(int I=0;I<Indices.Num();I+=3) {
            int V[3];for(int J=0;J<3;++J)V[J]=int(Indices[I+J]->AsNumber());
            TotalArea+=FMath::Abs(Cross(XY[V[1]]-XY[V[0]],XY[V[2]]-XY[V[0]]))*.5;Areas.Add(TotalArea);
            for(int J=0;J<3;++J){const uint32 A=FMath::Min(V[J],V[(J+1)%3]),B=FMath::Max(V[J],V[(J+1)%3]);++Counts.FindOrAdd((uint64(A)<<32)|B);}
        }
        TArray<uint64> Boundary;for(const auto& Pair:Counts)if(Pair.Value==1)Boundary.Add(Pair.Key);Boundary.Sort();
        if(TotalArea<=0){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WIND_INVALID zero area"));return;}
        const double Angle=FMath::DegreesToRadians(LakeWindFromDeg);const FVector2D Upwind(std::sin(Angle),std::cos(Angle));
        double FetchSum=0;int Hits=0,Triangle=0;
        for(int Sample=0;Sample<128;++Sample) {
            const double Area=TotalArea*(Sample+.5)/128.;while(Triangle+1<Areas.Num()&&Areas[Triangle]<Area)++Triangle;
            FVector2D P(0,0);for(int J=0;J<3;++J)P+=XY[int(Indices[Triangle*3+J]->AsNumber())]/3.;
            double Closest=DBL_MAX;
            for(uint64 Edge:Boundary) {
                const FVector2D A=XY[uint32(Edge>>32)],B=XY[uint32(Edge)],D=B-A;const double Den=Cross(Upwind,D);if(FMath::Abs(Den)<1e-10)continue;
                const double T=Cross(A-P,D)/Den,U=Cross(A-P,Upwind)/Den;
                if(T>=0&&U>=-1e-9&&U<=1+1e-9)Closest=FMath::Min(Closest,T);
            }
            if(Closest<DBL_MAX){FetchSum+=Closest;++Hits;}
        }
        const double Fetch=Hits?FMath::Max(.01,FetchSum/Hits):.01;
        const auto Spectrum=truthlake::spectrum(LakeWindSpeed,Fetch,LakeWindFromDeg);
        double Bound=0;for(const auto& M:Spectrum.modes)Bound+=M.amplitude;
        const double ShorePower=Bound>.025?std::max(1.,std::log(.025/Bound)/std::log(.5)):1.;
        if(Hits!=128||Bound>3){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WIND_INVALID unsupported fetch or displacement"));return;}
        auto* Material=InlandWaterMaterials[BodyIndex].Get();TArray<TSharedPtr<FJsonValue>> Modes;
        for(int I=0;I<truthlake::Count;++I) {
            const auto& M=Spectrum.modes[I];Material->SetVectorParameterValue(*FString::Printf(TEXT("Wave%d"),I),FLinearColor(M.kx,-M.ky,M.omega,M.phase));
            Material->SetVectorParameterValue(*FString::Printf(TEXT("WaveAmplitude%d"),I),FLinearColor(M.amplitude,M.geometry,0,0));
            auto Mode=MakeShared<FJsonObject>();Mode->SetNumberField(TEXT("kx_rad_m"),M.kx);Mode->SetNumberField(TEXT("ky_rad_m"),M.ky);Mode->SetNumberField(TEXT("omega_rad_s"),M.omega);
            Mode->SetNumberField(TEXT("phase_rad"),M.phase);Mode->SetNumberField(TEXT("amplitude_m"),M.amplitude);Modes.Add(MakeShared<FJsonValueObject>(Mode));
        }
        Material->SetScalarParameterValue(TEXT("ShorePower"),ShorePower);Material->SetScalarParameterValue(TEXT("BodyFetchM"),Fetch);
        auto Audit=MakeShared<FJsonObject>();Audit->SetStringField(TEXT("id"),Body->GetStringField(TEXT("id")));Audit->SetNumberField(TEXT("wind_10m_m_s"),LakeWindSpeed);Audit->SetNumberField(TEXT("wind_from_degrees_true"),LakeWindFromDeg);
        Audit->SetNumberField(TEXT("mean_loaded_polygon_fetch_m"),Fetch);Audit->SetNumberField(TEXT("fetch_samples"),Hits);Audit->SetNumberField(TEXT("peak_omega_rad_s"),Spectrum.peak_omega);
        Audit->SetNumberField(TEXT("spectral_alpha"),Spectrum.alpha);Audit->SetNumberField(TEXT("peak_enhancement_gamma"),Spectrum.gamma);
        Audit->SetNumberField(TEXT("represented_significant_height_m"),4*std::sqrt(Spectrum.variance));Audit->SetNumberField(TEXT("displacement_bound_m"),Bound);Audit->SetNumberField(TEXT("shore_power"),ShorePower);Audit->SetArrayField(TEXT("modes"),Modes);
        Audit->SetStringField(TEXT("model"),TEXT("Steady deep-water JONSWAP, 32 gravity bands, cos-squared directional spreading; 5 cm shortest wavelength; geometry uses a per-vertex 6-to-10-edge wavelength filter on the adaptive lake mesh. Absorbing 4 m shore band. Scenario wind, not measured weather; loaded/clipped polygon fetch, not regional wind exposure. No shallow-water transformation, capillary tail, currents, breaking or vessel coupling."));
        LakeWaveAudit.Add(MakeShared<FJsonValueObject>(Audit));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LAKE_WAVES id=%s wind=%.3f from=%.3f fetch=%.6f samples=%d hs=%.6f displacement_bound=%.6f"),*Body->GetStringField(TEXT("id")),LakeWindSpeed,LakeWindFromDeg,Fetch,Hits,4*std::sqrt(Spectrum.variance),Bound);
    }
}

void ATruthSimulation::UpdateWater(double TimeS) {
    UpdateVesselWakes(TimeS);
    UpdateLakeDetail();
    UpdateCoastalDetail();
    LakePreviousTimeS=bDatasetRendering?LakeLastSubmittedS:LakeTimeS;LakeTimeS=FixedLakeTimeS>=0?FixedLakeTimeS:TimeS;
    for(const auto& Material:InlandWaterMaterials)if(Material){Material->SetScalarParameterValue(TEXT("SimulationTime"),float(LakeTimeS));Material->SetScalarParameterValue(TEXT("PreviousSimulationTime"),float(LakePreviousTimeS));}
    truthinland3::Update(this,LakeTimeS,LakePreviousTimeS);
    for(const auto& Material:WetlandWaterMaterials)if(Material){Material->SetScalarParameterValue(TEXT("SimulationTime"),float(LakeTimeS));Material->SetScalarParameterValue(TEXT("PreviousSimulationTime"),float(LakePreviousTimeS));}
    if(NativeOcean)if(auto* Material=NativeOcean->GetWaterMaterialInstance()) {
        Material->SetScalarParameterValue(TEXT("SimulationTime"),float(TimeS));
        Material->SetScalarParameterValue(TEXT("ContextEdgeHalfSizeM"),NativeDisplacementEdge(LoadedScene,RadiusM));
    }
    if(RuntimeWaterMaterial) RuntimeWaterMaterial->SetScalarParameterValue(TEXT("SimulationTime"),float(TimeS));
    if(ContextWaterMaterial)ContextWaterMaterial->SetScalarParameterValue(TEXT("SimulationTime"),float(TimeS));
    double Height=WaterBaseM;
    bTideCovered=truthtide::at(TideSamples,EnvironmentUtc.ToUnixTimestamp()+EnvironmentUtc.GetMillisecond()/1000.+TimeS,Height);
    if(!bTidesEnabled || !bTideCovered)Height=WaterBaseM;
    // One millimetre quantization avoids rebuilding native WaterInfo for tiny
    // per-frame tidal changes. Recorded values include the actual API readback.
    AppliedWaterLevelM=FMath::RoundToDouble(Height*1000)/1000;
    if(NativeOcean) {
        const double DeltaZ=(AppliedWaterLevelM-WaterOriginM)*100-NativeOcean->GetComponentLocation().Z;
        if(FMath::Abs(DeltaZ)>.0001) {
            NativeOcean->GetOwner()->AddActorWorldOffset(FVector(0,0,DeltaZ));
            FOnWaterBodyChangedParams Params;Params.bShapeOrPositionChanged=true;NativeOcean->OnWaterBodyChanged(Params);
            // Baked Ocean bodies are not IsBodyDynamic(), so UpdateAll skips
            // zone invalidation in gameplay. Explicitly refresh mesh and info.
            NativeOcean->UpdateMaterialInstances();
            NativeOcean->MarkOwningWaterZoneForRebuild(EWaterZoneRebuildFlags::All,false);
            // WaterDataFunctions also reads FixedZHeight from a separate GPU
            // buffer; zone/WaterInfo rebuilds alone leave that height stale.
            if(auto* Manager=UWaterSubsystem::GetWaterBodyManager(GetWorld()))Manager->RequestGPUDataRebuild();
        }
    }
    if(RuntimeWaterMesh)RuntimeWaterMesh->SetRelativeLocation(FVector(0,0,(AppliedWaterLevelM-WaterBaseM)*100));
    // boats placed on tidal water (removed_objects_3d_v1 tide_follow) ride the same tide offset as the water mesh
    for(UActorComponent* C:SceneComponents)if(auto* S=Cast<USceneComponent>(C))if(S->ComponentHasTag(TEXT("TruthTracksFloating")))
        S->SetRelativeLocation(FVector(0,0,(AppliedWaterLevelM-WaterBaseM)*100));
    for(auto* Mesh:ContextWaterMeshes) {
        Mesh->SetRelativeLocation(FVector(0,0,(AppliedWaterLevelM-ContextWaterBaseM)*100));
        if(HasSpectralCoast()&&!StampCoastalSpacing(Mesh))bCoastalDetailInvalid=true;
    }
    // Native tide updates can refresh material instances. Apply diagnostic
    // controls and the explicit clock to the actual instances afterwards.
    for(const auto& Entry:GetCoastalWaterMaterials()) {
        Entry.Value->SetScalarParameterValue(TEXT("CoastalMacroSlopes"),bCoastalMacroSlopesOff?0.f:1.f);
        Entry.Value->SetScalarParameterValue(TEXT("SimulationTime"),float(TimeS));
        // Coastal optics V2 (TruthCoastalWavesV2.ush): the scenario sea wind drives the optical wave spectrum.
        Entry.Value->SetScalarParameterValue(TEXT("CoastalWindU10"),float(OceanWindU10));
        Entry.Value->SetScalarParameterValue(TEXT("CoastalWindFromDeg"),float(OceanWindFromDeg));
    }
    UpdateSpectralOcean(TimeS);
    truthwater2::UpdateSurf(this,TimeS,RuntimeWaterMesh?RuntimeWaterMesh->GetRelativeLocation().Z:0.,!ContextWaterMeshes.IsEmpty()&&ContextWaterMeshes[0]?ContextWaterMeshes[0]->GetRelativeLocation().Z:0.);
    const float WaterZ=float((ReadWaterLevelM()-WaterOriginM)*100);
    if(ContextSeabedMaterial)ContextSeabedMaterial->SetScalarParameterValue(TEXT("WaterLevelCm"),WaterZ);
    if(WaterZ!=LastGroundWaterZ) {
        if(RuntimeGroundMaterial)RuntimeGroundMaterial->SetScalarParameterValue(TEXT("WaterLevelCm"),WaterZ);
        if(NativeGroundLandscape)NativeGroundLandscape->SetLandscapeMaterialScalarParameterValue(TEXT("WaterLevelCm"),WaterZ);
        LastGroundWaterZ=WaterZ;
    }
}

double ATruthSimulation::ReadWaterLevelM() const {
    if(NativeOcean)return NativeOcean->GetConstantSurfaceZ()/100.+WaterOriginM;
    if(RuntimeWaterMesh)return WaterBaseM+RuntimeWaterMesh->GetRelativeLocation().Z/100.;
    return WaterBaseM;
}

TArray<TPair<FString,UMaterialInstanceDynamic*>> ATruthSimulation::GetCoastalWaterMaterials() const {
    TArray<TPair<FString,UMaterialInstanceDynamic*>> Result;
    if(RuntimeWaterMaterial)Result.Emplace(TEXT("core_runtime"),RuntimeWaterMaterial);
    if(ContextWaterMaterial)Result.Emplace(TEXT("context_runtime"),ContextWaterMaterial);
    if(NativeOcean)if(auto* Material=NativeOcean->GetWaterMaterialInstance())Result.Emplace(TEXT("core_native"),Material);
    return Result;
}

bool ATruthSimulation::SaveCoastalOpticalProvenance() {
    const auto Materials=GetCoastalWaterMaterials();auto Proof=MakeShared<FJsonObject>();
    Proof->SetNumberField(TEXT("version"),1);Proof->SetBoolField(TEXT("diagnostic_normal_control"),bCoastalMacroSlopesOff&&!Materials.IsEmpty());
    Proof->SetBoolField(TEXT("sample_readback_audit"),bCoastalOpticalAudit);
    Proof->SetNumberField(TEXT("macro_slope_scale"),bCoastalMacroSlopesOff?0:1);
    Proof->SetStringField(TEXT("scope"),TEXT("Optional diagnostic omits resolved 24 m/9 m wave-normal slopes only. Displacement, roughness variance, fine ripples and vessel wakes remain unchanged. Disabled macro normals are deliberately inconsistent with displacement and are not a physically valid replacement ocean."));
    TArray<TSharedPtr<FJsonValue>> Bound;
    if(HasSpectralCoast()) {
        Proof->SetStringField(TEXT("surface_model"),TEXT("spectral_ocean_v2"));Proof->SetBoolField(TEXT("legacy_control_applies"),false);
        Proof->SetArrayField(TEXT("materials"),Bound);RunManifest->SetObjectField(TEXT("coastal_optical_control"),Proof);return true;
    }
    for(const auto& Entry:Materials) {
        float Scale=0;if(!Entry.Value->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CoastalMacroSlopes")),Scale)||Scale!=(bCoastalMacroSlopesOff?0.f:1.f))return false;
        auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("id"),Entry.Key);
        Item->SetStringField(TEXT("path"),Entry.Value->GetMaterial()->GetPathName());Item->SetNumberField(TEXT("macro_slope_scale_readback"),Scale);
        Bound.Add(MakeShared<FJsonValueObject>(Item));
    }
    Proof->SetArrayField(TEXT("materials"),Bound);RunManifest->SetObjectField(TEXT("coastal_optical_control"),Proof);return true;
}

void ATruthSimulation::RecordCoastalOpticalSample(int32 ImageFrame,int32 Sample,double TimeS) {
    if(!bCoastalOpticalAudit)return;
    for(const auto& Entry:GetCoastalWaterMaterials()) {
        float Scale=0,Clock=0;
        if(!Entry.Value->GetScalarParameterValue(FMaterialParameterInfo(TEXT("CoastalMacroSlopes")),Scale)||
           !Entry.Value->GetScalarParameterValue(FMaterialParameterInfo(TEXT("SimulationTime")),Clock)||
           Scale!=(bCoastalMacroSlopesOff?0.f:1.f)||Clock!=float(TimeS)){bDatasetWriteError=true;return;}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_COASTAL_OPTICAL_SAMPLE frame=%d sample=%d time=%.12f material=%s macro_scale=%.0f clock=%.12f"),ImageFrame,Sample,TimeS,*Entry.Key,Scale,Clock);
    }
}
