#include "TruthAuthoringLibrary.h"
#include "TruthTerrainData.h"
#include "TruthInlandWaterData.h"
#include "TruthCoastalData.h"
#include "TruthSceneValidation.h"
#include "Landscape.h"
#include "LandscapeInfo.h"
#include "LandscapeLayerInfoObject.h"
#include "Editor.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Materials/MaterialInterface.h"
#include "Materials/Material.h"
#include "WaterBodyOceanActor.h"
#include "WaterBodyOceanComponent.h"
#include "WaterZoneActor.h"
#include "WaterSplineComponent.h"
#include "WaterRuntimeSettings.h"
#include "Engine/StaticMesh.h"
#include "ImageUtils.h"
#include "ImageCore.h"

bool UTruthAuthoringLibrary::IsMaterialPixelDepthOffsetClear(UMaterial* Material) {
    if(!Material)return false;
    const auto* Data=Material->GetEditorOnlyData();if(!Data)return false;
    const auto& Input=Data->PixelDepthOffset;
    return Input.Expression==nullptr&&(!Input.UseConstant||Input.Constant==0.f);
}

FVector UTruthAuthoringLibrary::MeasureSkyTexture(UTexture2D* Texture) {
    FImage Source,Linear;if(!FImageUtils::GetTexture2DSourceImage(Texture,Source))return FVector::ZeroVector;
    Source.CopyTo(Linear,ERawImageFormat::RGBA32F,EGammaSpace::Linear);
    const auto Pixels=Linear.AsRGBA32F();double Sum=0,Weight=0,Maximum=0;
    for(int32 Y=0;Y<Linear.SizeY;++Y) {
        const double W=FMath::Sin(PI*(Y+.5)/Linear.SizeY);
        for(int32 X=0;X<Linear.SizeX;++X) {
            const auto P=Pixels[Y*Linear.SizeX+X];const double L=.2126*P.R+.7152*P.G+.0722*P.B;
            if(!FMath::IsFinite(L)||L<0)return FVector::ZeroVector;
            Sum+=L*W;Weight+=W;Maximum=FMath::Max(Maximum,L);
        }
    }
    return FVector(Sum/Weight,Maximum,Linear.SizeX*Linear.SizeY);
}

AActor* UTruthAuthoringLibrary::CreateNativeLandscape(const FString& SceneFile) {
    FString Text; TSharedPtr<FJsonObject> Scene;
    if(!GEditor || !FFileHelper::LoadFileToString(Text,*SceneFile) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Scene)) return nullptr;
    const TSharedPtr<FJsonObject>* Ptr=nullptr;
    if(!Scene->TryGetObjectField(TEXT("terrain"),Ptr)) return nullptr;
    FString ValidationError;if(!ValidateTruthScene(Scene,ValidationError)){UE_LOG(LogTemp,Error,TEXT("Landscape scene rejected: %s"),*ValidationError);return nullptr;}
    const auto T=TruthRenderTerrain(Scene);
    const int32 W=T->GetIntegerField(TEXT("width")),H=T->GetIntegerField(TEXT("height"));
    const auto& Samples=T->GetArrayField(TEXT("heights_m"));
    if(W<2 || H<2 || Samples.Num()!=W*H) return nullptr;
    const double West=T->GetNumberField(TEXT("west_m")),East=T->GetNumberField(TEXT("east_m"));
    const double North=T->GetNumberField(TEXT("north_m")),South=T->GetNumberField(TEXT("south_m"));
    constexpr int32 Quads=63;
    const int32 Components=FMath::Clamp(FMath::CeilToInt(double(FMath::Max(W,H)-1)/Quads),1,32);
    const int32 Vertices=Quads*Components+1;
    // UE landscape's uint16 height represents signed height / 128, multiplied by Z scale.
    double MaxAbsHeight=0;
    for(const auto& Sample:Samples) MaxAbsHeight=FMath::Max(MaxAbsHeight,FMath::Abs(Sample->AsNumber()));
    double ZScale=100;
    // Preserve the geospatial zero; expand only the encoding range for high relief.
    // Keep in sync with tools/landscape_height_encoding.py and clearance audits.
    while(MaxAbsHeight>=255*ZScale/100) ZScale*=2;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LANDSCAPE_HEIGHT_ENCODING scale=%.0f quantum_m=%.8f max_abs_m=%.3f"),ZScale,ZScale/12800,MaxAbsHeight);
    TArray<uint16> Heights; Heights.Reserve(Vertices*Vertices);
    for(int32 Y=0;Y<Vertices;++Y) for(int32 X=0;X<Vertices;++X) {
        const double U=double(X)*(W-1)/(Vertices-1),V=double(Y)*(H-1)/(Vertices-1);
        const int32 IX=FMath::Min(FMath::FloorToInt(U),W-2),IY=FMath::Min(FMath::FloorToInt(V),H-2);
        double A=FMath::Lerp(Samples[IY*W+IX]->AsNumber(),Samples[IY*W+IX+1]->AsNumber(),U-IX);
        double B=FMath::Lerp(Samples[(IY+1)*W+IX]->AsNumber(),Samples[(IY+1)*W+IX+1]->AsNumber(),U-IX);
        const double Z=FMath::Lerp(A,B,V-IY);
        const int32 Encoded=FMath::RoundToInt(32768+Z*100*128/ZScale);
        if(Encoded<0 || Encoded>65535) { UE_LOG(LogTemp,Error,TEXT("Landscape height encoding overflow")); return nullptr; }
        Heights.Add(uint16(Encoded));
    }
    UWorld* World=GEditor->GetEditorWorldContext().World(); if(!World) return nullptr;
    auto* Landscape=World->SpawnActor<ALandscape>();
    Landscape->SetActorLabel(TEXT("TruthTracks native terrain - ")+Scene->GetStringField(TEXT("name")));
    Landscape->SetActorLocation(FVector(West*100,-North*100,0));
    Landscape->SetActorScale3D(FVector((East-West)*100/(Vertices-1),(North-South)*100/(Vertices-1),ZScale));
    // The grade-clearance proof covers the source-resolution LOD0 triangles.
    // Coarser Landscape LODs need their own road-aware clearance construction.
    if(Scene->HasField(TEXT("terrain_grading"))||Scene->HasField(TEXT("inland_bathymetry"))) Landscape->MaxLODLevel=0;
    FString GroundMaterialPath=T->GetStringField(TEXT("material"));
    const TSharedPtr<FJsonObject> *Ground=nullptr,*Urban=nullptr;
    if(Scene->TryGetObjectField(TEXT("ground_materials"),Ground)&&(*Ground)->HasField(TEXT("urban_paving"))){
        double Version=0;bool Enabled=false;if(!(*Ground)->TryGetObjectField(TEXT("urban_paving"),Urban)||!(*Urban)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!(*Urban)->TryGetBoolField(TEXT("enabled"),Enabled)||!Enabled){Landscape->Destroy();return nullptr;}
        const TSharedPtr<FJsonObject>* Wet=nullptr;bool WetEnabled=false;if(Scene->TryGetObjectField(TEXT("lake_wetness"),Wet))(*Wet)->TryGetBoolField(TEXT("enable_material"),WetEnabled);
        GroundMaterialPath=WetEnabled?TEXT("/Game/Materials/M_WetGroundUrbanV1.M_WetGroundUrbanV1"):TEXT("/Game/Materials/M_GroundSurfaceUrbanV1.M_GroundSurfaceUrbanV1");
    }
    const TSharedPtr<FJsonObject>* Appearance=nullptr;
    if(Scene->TryGetObjectField(TEXT("ground_albedo"),Appearance)) {
        double Version=0;FString Model,Mode;if(!(*Appearance)->TryGetNumberField(TEXT("schema_version"),Version)){Landscape->Destroy();return nullptr;}
        if(Version==2){
            if(!(*Appearance)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("scan_anchored_urban_appearance_v2")||!(*Appearance)->TryGetStringField(TEXT("terrain_mode"),Mode)||Mode!=TEXT("native")){Landscape->Destroy();return nullptr;}
            const TSharedPtr<FJsonObject>* Wet=nullptr;bool WetEnabled=false;if(Scene->TryGetObjectField(TEXT("lake_wetness"),Wet))(*Wet)->TryGetBoolField(TEXT("enable_material"),WetEnabled);
            const bool UrbanEnabled=Ground&&(*Ground)->HasField(TEXT("urban_paving"));const FString Name=WetEnabled?(UrbanEnabled?TEXT("M_WetGroundUrbanAppearanceV2"):TEXT("M_WetGroundAppearanceV2")):(UrbanEnabled?TEXT("M_GroundSurfaceUrbanAppearanceV2"):TEXT("M_GroundSurfaceAppearanceV2"));GroundMaterialPath=TEXT("/Game/Materials/GroundAppearanceV2/")+Name+TEXT(".")+Name;
        }
    }
    Landscape->LandscapeMaterial=LoadObject<UMaterialInterface>(nullptr,*GroundMaterialPath);
    if(!Landscape->LandscapeMaterial){Landscape->Destroy();return nullptr;}
    TMap<FGuid,TArray<uint16>> HeightData; HeightData.Add(FGuid(),MoveTemp(Heights));
    TMap<FGuid,TArray<FLandscapeImportLayerInfo>> Layers; Layers.Add(FGuid(),{});
    if(!TruthInlandTerrainTag(Scene).IsNone()) {
        if(!ALandscapeProxy::VisibilityLayer)return nullptr;
        const auto Holes=TruthInlandHoleNodes(Scene);
        FLandscapeImportLayerInfo Visibility(ALandscapeProxy::VisibilityLayer->LayerName);Visibility.LayerInfo=ALandscapeProxy::VisibilityLayer;
        Visibility.LayerData.Reserve(Vertices*Vertices);int32 Hidden=0;
        for(int32 Y=0;Y<Vertices;++Y)for(int32 X=0;X<Vertices;++X){
            const int32 SX=FMath::Clamp(FMath::RoundToInt(double(X)*(W-1)/(Vertices-1)),0,W-1),SY=FMath::Clamp(FMath::RoundToInt(double(Y)*(H-1)/(Vertices-1)),0,H-1);
            const bool Hole=Holes[SY*W+SX];Visibility.LayerData.Add(Hole?255:0);Hidden+=Hole?1:0;
        }
        Layers[FGuid()].Add(MoveTemp(Visibility));Landscape->LandscapeHoleMaterial=Landscape->LandscapeMaterial;
        Landscape->Tags.Add(TruthInlandTerrainTag(Scene));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_TERRAIN authored hidden_nodes=%d"),Hidden);
    }
    Landscape->Import(FGuid::NewGuid(),0,0,Vertices-1,Vertices-1,1,Quads,HeightData,nullptr,Layers,ELandscapeImportAlphamapType::Additive,TArrayView<const FLandscapeLayer>());
    Landscape->Tags.Add(TEXT("TruthTracksNativeTerrain"));
    Landscape->Tags.Add(FName(*Scene->GetStringField(TEXT("name"))));
    Landscape->Tags.Add(TruthTerrainTag(T));
    Landscape->CreateLandscapeInfo(); Landscape->PostEditChange(); Landscape->MarkPackageDirty();
    return Landscape;
}

AActor* UTruthAuthoringLibrary::CreateNativeOcean(const FString& SceneFile) {
    FString Text; TSharedPtr<FJsonObject> Scene;
    if(!GEditor || !FFileHelper::LoadFileToString(Text,*SceneFile) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Scene)) return nullptr;
    const TSharedPtr<FJsonObject>* CoastPtr=nullptr;
    if(!Scene->TryGetObjectField(TEXT("coast"),CoastPtr)) return nullptr;
    const auto Coast=*CoastPtr;
    if(Coast->GetStringField(TEXT("status"))!=TEXT("resolved")) return nullptr;
    const TSharedPtr<FJsonObject>* CoastalSurface=nullptr;
    const auto& Land=Scene->TryGetObjectField(TEXT("coastal_surface"),CoastalSurface)?(*CoastalSurface)->GetArrayField(TEXT("land_polygons")):Coast->GetArrayField(TEXT("land_polygons"));
    // Ocean spline describes one island/land exclusion. Multiple land islands
    // require additional exclusion actors and are deliberately not approximated.
    if(Land.Num()!=1) {UE_LOG(LogTemp,Warning,TEXT("Native ocean needs a single land polygon in this adapter"));return nullptr;}
    const double Z=Coast->GetNumberField(TEXT("water_surface_local_m"))*100;
    const double Radius=Scene->GetNumberField(TEXT("radius_m"))*125;
    UWorld* World=GEditor->GetEditorWorldContext().World(); if(!World) return nullptr;
    auto* Zone=World->SpawnActor<AWaterZone>(FVector(0,0,Z),FRotator::ZeroRotator);
    Zone->SetActorLabel(TEXT("TruthTracks water zone")); Zone->SetZoneExtent(FVector2D(Radius*2,Radius*2));
    auto* Ocean=World->SpawnActor<AWaterBodyOcean>(FVector(0,0,Z),FRotator::ZeroRotator);
    Ocean->SetActorLabel(TEXT("TruthTracks mapped coastline"));
    auto* Component=CastChecked<UWaterBodyOceanComponent>(Ocean->GetWaterBodyComponent());
    Component->bAffectsLandscape=false;
    Component->SetWaterZoneOverride(TSoftObjectPtr<AWaterZone>(Zone));
    Component->SetOceanExtent(FVector2D(Radius*2,Radius*2));
    Component->SetCollisionExtents(FVector(Radius,Radius,1000));
    Component->SetWaterMaterial(LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_NativeWater.M_NativeWater")));
    Component->SetWaterInfoMaterial(GetDefault<UWaterRuntimeSettings>()->GetDefaultWaterInfoMaterial());
    auto* Spline=Ocean->GetWaterSpline(); Spline->ClearSplinePoints(false);
    for(const auto& V:Land[0]->AsArray()) {
        const auto& P=V->AsArray();
        Spline->AddSplinePoint(FVector(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,Z),ESplineCoordinateSpace::World,false);
        Spline->SetSplinePointType(Spline->GetNumberOfSplinePoints()-1,ESplinePointType::Linear,false);
    }
    Spline->SetClosedLoop(true,true); Spline->K2_SynchronizeAndBroadcastDataChange();
    Component->UpdateWaterBodyRenderData();
    Ocean->Tags.Add(TEXT("TruthTracksNativeWater")); Ocean->Tags.Add(FName(*Scene->GetStringField(TEXT("name"))));
    const FName CoastTag=TruthCoastalTag(Scene);if(!CoastTag.IsNone())Ocean->Tags.Add(CoastTag);
    Zone->Tags=Ocean->Tags;
    Ocean->PostEditChange(); Zone->PostEditChange(); Ocean->MarkPackageDirty(); Zone->MarkPackageDirty();
    return Ocean;
}

bool UTruthAuthoringLibrary::PrepareVegetationMesh(UStaticMesh* Mesh) {
    if(!Mesh) return false;
    FMeshNaniteSettings Settings=Mesh->GetNaniteSettings();
    Settings.bEnabled=true;
    Settings.ShapePreservation=ENaniteShapePreservation::PreserveArea;
    Mesh->SetNaniteSettings(Settings);
    TArray<FText> Errors; Mesh->Build(false,&Errors);
    Mesh->PostEditChange();Mesh->MarkPackageDirty();
    for(const auto& Error:Errors) UE_LOG(LogTemp,Warning,TEXT("Vegetation mesh: %s"),*Error.ToString());
    // Build's OutErrors also includes non-fatal tangent warnings. Preserve them
    // in the log, but judge success from the produced render data.
    return Mesh->HasValidRenderData(true);
}
