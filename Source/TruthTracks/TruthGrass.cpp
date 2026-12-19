#include "TruthSimulation.h"
#include "TruthInlandWaterV3.h"
#include "GrassCore.h"
#include "LandscapeProxy.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Camera/CameraActor.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "HAL/PlatformTime.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
int32 TruthTrailsClearMask(const TSharedPtr<FJsonObject>& Scene,TArray<uint8>& Mask,int32 W,int32 H,double West,double East,double South,double North);  // TruthTrailsBarriers.cpp
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

double ATruthSimulation::RenderedTerrainHeight(double EastCm,double SouthCm) const {
    if(GrassHeightGrid.IsEmpty())return bNativeTerrainActive?TerrainHeight(EastCm,SouthCm):truthinland3::Height(EastCm,SouthCm,TerrainHeight(EastCm,SouthCm));
    const int W=GrassTerrainWidth,H=GrassTerrainHeight;
    const double U=FMath::Clamp((EastCm/100-GrassTerrainWest)/(GrassTerrainEast-GrassTerrainWest),0.,1.)*(W-1),V=FMath::Clamp((GrassTerrainNorth+SouthCm/100)/(GrassTerrainNorth-GrassTerrainSouth),0.,1.)*(H-1);
    const int X=FMath::Min(int(U),W-2),Y=FMath::Min(int(V),H-2);const double F=U-X,G=V-Y;
    const double A=GrassHeightGrid[Y*W+X],B=GrassHeightGrid[Y*W+X+1],C=GrassHeightGrid[(Y+1)*W+X],D=GrassHeightGrid[(Y+1)*W+X+1];
    if(bNativeTerrainActive)return G<=F?A*(1-F)+B*(F-G)+D*G:A*(1-G)+C*(G-F)+D*F;
    return truthinland3::Height(EastCm,SouthCm,F+G<=1?A*(1-F-G)+B*F+C*G:B*(1-G)+C*(1-F)+D*(F+G-1)); // shaped banks (runtime terrain only)
}

void ATruthSimulation::BuildRenderedTerrainGrid() {
    GrassHeightGrid.Empty();TreeRootAudit.Empty();
    if(!TerrainData)return;
    const int SW=TerrainData->GetIntegerField(TEXT("width")),SH=TerrainData->GetIntegerField(TEXT("height"));
    GrassTerrainWidth=SW;GrassTerrainHeight=SH;
    if(bNativeTerrainActive)GrassTerrainWidth=GrassTerrainHeight=63*FMath::Clamp(FMath::CeilToInt((FMath::Max(SW,SH)-1)/63.),1,32)+1;
    GrassTerrainWest=TerrainData->GetNumberField(TEXT("west_m"));GrassTerrainEast=TerrainData->GetNumberField(TEXT("east_m"));
    GrassTerrainNorth=TerrainData->GetNumberField(TEXT("north_m"));GrassTerrainSouth=TerrainData->GetNumberField(TEXT("south_m"));
    const auto& Source=TerrainData->GetArrayField(TEXT("heights_m"));
    const double HeightQuantumM=bNativeTerrainActive&&NativeGroundLandscape?NativeGroundLandscape->GetActorScale3D().Z/12800.:1./128;
    GrassHeightGrid.Reserve(GrassTerrainWidth*GrassTerrainHeight);
    for(int Y=0;Y<GrassTerrainHeight;++Y)for(int X=0;X<GrassTerrainWidth;++X) {
        double Z;
        if(!bNativeTerrainActive)Z=Source[Y*SW+X]->AsNumber();
        else {
            const double U=double(X)*(SW-1)/(GrassTerrainWidth-1),V=double(Y)*(SH-1)/(GrassTerrainHeight-1);
            const int IX=FMath::Min(int(U),SW-2),IY=FMath::Min(int(V),SH-2);
            Z=FMath::Lerp(FMath::Lerp(Source[IY*SW+IX]->AsNumber(),Source[IY*SW+IX+1]->AsNumber(),U-IX),FMath::Lerp(Source[(IY+1)*SW+IX]->AsNumber(),Source[(IY+1)*SW+IX+1]->AsNumber(),U-IX),V-IY);
            Z=(FMath::FloorToDouble(32768+Z/HeightQuantumM+.5)-32768)*HeightQuantumM;
        }
        GrassHeightGrid.Add(float(Z*100));
    }
}

void ATruthSimulation::SetGrassRange(double Metres) {
    if((bRunning&&bRecording)||bDatasetRendering||!FMath::IsFinite(Metres))return;
    ApplyGrassRange(Metres);
}

void ATruthSimulation::ApplyGrassRange(double Metres) {
    GrassCullEndM=FMath::Clamp(Metres,18.,96.);GrassSelectionRadiusM=GrassCullEndM+6;
    bGrassRangeInitialized=true;GrassSelection=FIntPoint(MAX_int32,MAX_int32);
    for(auto GrassBatch:GrassBatches)GrassBatch->SetCullDistances(GrassCullEndM*200./3,GrassCullEndM*100);
    if(GrassMaterial) {
        GrassMaterial->SetScalarParameterValue(TEXT("GrassFadeEndCm"),GrassCullEndM*100);
        GrassMaterial->SetScalarParameterValue(TEXT("GrassFadeStartCm"),GrassCullEndM*200./3);
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_RANGE end_m=%.0f selection_m=%.0f"),GrassCullEndM,GrassSelectionRadiusM);
}

void ATruthSimulation::BuildGrass() {
    GrassCoverageProvenance.Reset();
    PrimaryGrassInstances=nullptr;GrassMaterial=nullptr;GrassHeightTexture=nullptr;GrassMaskTexture=nullptr;GrassAppearanceTexture=nullptr;GrassMask.Empty();GrassBatches.Empty();GrassBatchCells.Empty();GrassForms.Empty();GrassFormsProvenance.Reset();GrassSelection=FIntPoint(MAX_int32,MAX_int32);
    GrassTimeS=GrassPreviousTimeS=0;FixedGrassTimeS=-1;
    bGrassEnabled=!FParse::Param(FCommandLine::Get(),TEXT("TTGrassOff"));
    bGrassWindEnabled=!FParse::Param(FCommandLine::Get(),TEXT("TTGrassWindOff"));
    if(!bGrassRangeInitialized) {
        FParse::Value(FCommandLine::Get(),TEXT("TTGrassRange="),GrassCullEndM);
        GrassCullEndM=FMath::IsFinite(GrassCullEndM)?FMath::Clamp(GrassCullEndM,18.,96.):64.;
        bGrassRangeInitialized=true;
    }
    GrassSelectionRadiusM=GrassCullEndM+6;
    FParse::Value(FCommandLine::Get(),TEXT("TTGrassClock="),FixedGrassTimeS);
    if(!FMath::IsFinite(FixedGrassTimeS))FixedGrassTimeS=-1;
    if(LoadedScene->HasField(TEXT("grass_scatter_v2"))){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_LEGACY_SKIPPED biome_scatter_v2"));return;} // biome grass clumps come from crop_scatter_v1 groups
    const TSharedPtr<FJsonObject>* Ground=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("ground_materials"),Ground))return;
    const FString Path=FPaths::ProjectDir()/(*Ground)->GetStringField(TEXT("mask_file"));
    TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];
    if(IFileManager::Get().FileSize(*Path)>32ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||!SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=(*Ground)->GetStringField(TEXT("mask_sha256")))return;
    FImage Image,BGRA;if(!FImageUtils::LoadImage(*Path,Image))return;
    Image.CopyTo(BGRA,ERawImageFormat::BGRA8,Image.GammaSpace);
    GrassMaskWidth=BGRA.SizeX;GrassMaskHeight=BGRA.SizeY;
    if(GrassMaskWidth!=(*Ground)->GetIntegerField(TEXT("mask_width"))||GrassMaskHeight!=(*Ground)->GetIntegerField(TEXT("mask_height")))return;
    GrassMask.Reserve(GrassMaskWidth*GrassMaskHeight);for(const FColor& P:BGRA.AsBGRA8())GrassMask.Add(P.R);
    GrassCoverageProvenance=MakeShared<FJsonObject>();
    GrassCoverageProvenance->SetStringField(TEXT("source_ground_mask_sha256"),(*Ground)->GetStringField(TEXT("mask_sha256")));
    const bool bIgnoreNatural=FParse::Param(FCommandLine::Get(),TEXT("TTGrassIgnoreNaturalCoverage"));
    GrassCoverageProvenance->SetBoolField(TEXT("diagnostic_ignore_natural"),bIgnoreNatural);
    const TSharedPtr<FJsonObject>* Natural=nullptr;int32 Reduced=0,Removed=0;
    if(!bIgnoreNatural&&(*Ground)->TryGetObjectField(TEXT("natural_surfaces"),Natural)) {
        auto Invalid=[this](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GRASS_COVERAGE_INVALID"));bSurroundingsValid=false;GrassMask.Empty();};
        const FString NaturalPath=FPaths::ProjectDir()/(*Natural)->GetStringField(TEXT("mask_file"));
        TArray<uint8> NaturalBytes;uint8 NaturalHash[SHA256_DIGEST_LENGTH];FImage NaturalImage,NaturalBGRA;
        if(IFileManager::Get().FileSize(*NaturalPath)>32ll*1024*1024||!FFileHelper::LoadFileToArray(NaturalBytes,*NaturalPath)||
           !SHA256(NaturalBytes.GetData(),NaturalBytes.Num(),NaturalHash)||BytesToHex(NaturalHash,SHA256_DIGEST_LENGTH).ToLower()!=(*Natural)->GetStringField(TEXT("sha256"))||
           !FImageUtils::DecompressImage(NaturalBytes.GetData(),NaturalBytes.Num(),NaturalImage)) {Invalid();return;}
        NaturalImage.CopyTo(NaturalBGRA,ERawImageFormat::BGRA8,NaturalImage.GammaSpace);
        if(NaturalBGRA.SizeX!=GrassMaskWidth||NaturalBGRA.SizeY!=GrassMaskHeight||NaturalBGRA.SizeX!=(*Natural)->GetIntegerField(TEXT("width"))||NaturalBGRA.SizeY!=(*Natural)->GetIntegerField(TEXT("height"))) {Invalid();return;}
        const auto Pixels=NaturalBGRA.AsBGRA8();
        for(int32 I=0;I<GrassMask.Num();++I) {
            const int32 Original=GrassMask[I],Remaining=255-FMath::Min(255,int32(Pixels[I].R)+int32(Pixels[I].G));
            // Same rock + snow coverage priority as the ground material. The
            // composed field drives both clump selection and blade clipping.
            GrassMask[I]=static_cast<uint8>((Original*Remaining+127)/255);
            Reduced+=GrassMask[I]<Original;Removed+=Original>0&&GrassMask[I]==0;
        }
        GrassCoverageProvenance->SetStringField(TEXT("source_natural_mask_sha256"),(*Natural)->GetStringField(TEXT("sha256")));
    }
    // GroundClassV3: grass scatter follows the imagery/OSM class map (grass + dry grass + pasture), so no tufts on sand/paving/crops.
    {
        const TSharedPtr<FJsonObject>* Classes=nullptr;
        if((*Ground)->TryGetObjectField(TEXT("surface_classes_v3"),Classes)) {
            const auto& W=(*Classes)->GetArrayField(TEXT("weights"));
            auto Load=[](const TSharedPtr<FJsonObject>& Spec,FImage& Out)->bool{
                TArray<uint8> B;uint8 H[SHA256_DIGEST_LENGTH];const FString P=FPaths::ProjectDir()/Spec->GetStringField(TEXT("file"));
                if(IFileManager::Get().FileSize(*P)>64ll*1024*1024||!FFileHelper::LoadFileToArray(B,*P)||!SHA256(B.GetData(),B.Num(),H)||BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower()!=Spec->GetStringField(TEXT("sha256")).ToLower())return false;
                FImage I;if(!FImageUtils::DecompressImage(B.GetData(),B.Num(),I))return false;I.CopyTo(Out,ERawImageFormat::BGRA8,EGammaSpace::Linear);return true;};
            FImage W0,W3;
            if(W.Num()==4&&Load(W[0]->AsObject(),W0)&&Load(W[3]->AsObject(),W3)&&W0.SizeX==W3.SizeX&&W0.SizeY==W3.SizeY) {
                const auto P0=W0.AsBGRA8();const auto P3=W3.AsBGRA8();
                for(int32 Y=0;Y<GrassMaskHeight;++Y)for(int32 X=0;X<GrassMaskWidth;++X) {
                    const int32 SX=FMath::Min(W0.SizeX-1,int32((X+.5)*W0.SizeX/GrassMaskWidth)),SY=FMath::Min(W0.SizeY-1,int32((Y+.5)*W0.SizeY/GrassMaskHeight));
                    const FColor A=P0[SY*W0.SizeX+SX],B=P3[SY*W0.SizeX+SX];
                    GrassMask[Y*GrassMaskWidth+X]=uint8(FMath::Min(255,int32(A.R)+int32(A.G)+int32(B.B)));
                }
                GrassCoverageProvenance->SetStringField(TEXT("model_v3"),TEXT("GroundClassV3 grass+dry_grass+pasture weights resampled (nearest) to the grass grid"));
                UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_COVERAGE_V3"));
            } else UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_GRASS_COVERAGE_V3_UNAVAILABLE"));
        }
    }
    {   // trails & barriers v1: no grass tufts on drawn trail treads (a track's centre strip keeps its grass)
        const auto TE=(*Ground)->GetObjectField(TEXT("extent_m"));
        TruthTrailsClearMask(LoadedScene,GrassMask,GrassMaskWidth,GrassMaskHeight,TE->GetNumberField(TEXT("west_m")),TE->GetNumberField(TEXT("east_m")),TE->GetNumberField(TEXT("south_m")),TE->GetNumberField(TEXT("north_m")));
    }
    uint8 CoverageHash[SHA256_DIGEST_LENGTH];SHA256(GrassMask.GetData(),GrassMask.Num(),CoverageHash);
    GrassCoverageProvenance->SetStringField(TEXT("placement_mask_sha256"),BytesToHex(CoverageHash,SHA256_DIGEST_LENGTH).ToLower());
    GrassCoverageProvenance->SetNumberField(TEXT("width"),GrassMaskWidth);GrassCoverageProvenance->SetNumberField(TEXT("height"),GrassMaskHeight);
    GrassCoverageProvenance->SetNumberField(TEXT("reduced_pixels"),Reduced);GrassCoverageProvenance->SetNumberField(TEXT("removed_pixels"),Removed);
    GrassCoverageProvenance->SetStringField(TEXT("model"),TEXT("Grass R * (1 - saturate(natural rock R + snow G)), quantized once to 8-bit at shared mask texel centres; bilinear placement/shader sampling"));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_COVERAGE reduced=%d removed=%d"),Reduced,Removed);
    const auto E=(*Ground)->GetObjectField(TEXT("extent_m"));GrassWest=E->GetNumberField(TEXT("west_m"));GrassEast=E->GetNumberField(TEXT("east_m"));GrassNorth=E->GetNumberField(TEXT("north_m"));GrassSouth=E->GetNumberField(TEXT("south_m"));
    const bool bTufts=!FParse::Param(FCommandLine::Get(),TEXT("TTGrassLegacy"));
    const bool bNaniteArea=FParse::Param(FCommandLine::Get(),TEXT("TTGrassNaniteArea"));
    const bool bNanite=bNaniteArea||FParse::Param(FCommandLine::Get(),TEXT("TTGrassNanite"));
    if(bTufts&&!bNanite&&!BuildGrassForms()){bSurroundingsValid=false;return;}
    auto* Mesh=LoadObject<UStaticMesh>(nullptr,bNaniteArea?TEXT("/Game/Vegetation/Grass/SM_GrassTuftsNaniteArea.SM_GrassTuftsNaniteArea"):(bNanite?TEXT("/Game/Vegetation/Grass/SM_GrassTuftsNanite.SM_GrassTuftsNanite"):(bTufts?TEXT("/Game/Vegetation/Grass/SM_GrassTufts.SM_GrassTufts"):TEXT("/Game/Vegetation/Grass/SM_GrassClump.SM_GrassClump"))));
    auto* Material=LoadObject<UMaterialInterface>(nullptr,bNanite?TEXT("/Game/Vegetation/Grass/M_GrassNanite.M_GrassNanite"):TEXT("/Game/Vegetation/Grass/M_Grass.M_Grass"));
    if(!Mesh||!Material){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_GRASS_ASSET_MISSING"));return;}
    if(GrassHeightGrid.IsEmpty())return;
    GrassHeightTexture=UTexture2D::CreateTransient(GrassTerrainWidth,GrassTerrainHeight,PF_R32_FLOAT,NAME_None,TConstArrayView64<uint8>(reinterpret_cast<const uint8*>(GrassHeightGrid.GetData()),GrassHeightGrid.Num()*sizeof(float)));
    if(!GrassHeightTexture)return;
    GrassHeightTexture->SRGB=false;GrassHeightTexture->Filter=TF_Nearest;GrassHeightTexture->AddressX=TA_Clamp;GrassHeightTexture->AddressY=TA_Clamp;GrassHeightTexture->UpdateResource();
    GrassMaterial=UMaterialInstanceDynamic::Create(Material,this);
    GrassMaterial->SetScalarParameterValue(TEXT("GrassFadeEndCm"),GrassCullEndM*100);
    GrassMaterial->SetScalarParameterValue(TEXT("GrassFadeStartCm"),GrassCullEndM*200./3);
    GrassMaterial->SetTextureParameterValue(TEXT("TerrainHeights"),GrassHeightTexture);
    GrassMaterial->SetVectorParameterValue(TEXT("TerrainOrigin"),FLinearColor(GrassTerrainWest*100,-GrassTerrainNorth*100,0,0));
    GrassMaterial->SetVectorParameterValue(TEXT("TerrainSize"),FLinearColor((GrassTerrainEast-GrassTerrainWest)*100,(GrassTerrainNorth-GrassTerrainSouth)*100,GrassTerrainWidth,GrassTerrainHeight));
    GrassMaterial->SetScalarParameterValue(TEXT("NativeDiagonal"),bNativeTerrainActive?1:0);
    GrassMaskTexture=UTexture2D::CreateTransient(GrassMaskWidth,GrassMaskHeight,PF_G8,NAME_None,TConstArrayView64<uint8>(GrassMask.GetData(),GrassMask.Num()));
    if(!GrassMaskTexture)return;
    GrassMaskTexture->SRGB=false;GrassMaskTexture->Filter=TF_Bilinear;GrassMaskTexture->AddressX=TA_Clamp;GrassMaskTexture->AddressY=TA_Clamp;GrassMaskTexture->UpdateResource();
    GrassMaterial->SetTextureParameterValue(TEXT("GroundMask"),GrassMaskTexture);
    GrassMaterial->SetVectorParameterValue(TEXT("MaskOrigin"),FLinearColor(GrassWest*100,-GrassNorth*100,0,0));
    GrassMaterial->SetVectorParameterValue(TEXT("MaskSize"),FLinearColor((GrassEast-GrassWest)*100,(GrassNorth-GrassSouth)*100,GrassMaskWidth,GrassMaskHeight));
    if(!BuildGrassAppearance()){bSurroundingsValid=false;return;}
    const TCHAR* Forms[]={TEXT(""),TEXT("/Game/Vegetation/Grass/SM_Grass_fine.SM_Grass_fine"),TEXT("/Game/Vegetation/Grass/SM_Grass_low.SM_Grass_low"),TEXT("/Game/Vegetation/Grass/SM_Grass_meadow.SM_Grass_meadow"),TEXT("/Game/Vegetation/Grass/SM_Grass_wetland.SM_Grass_wetland")};
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTGrassLegacyLow")))Forms[2]=TEXT("/Game/Vegetation/Grass/SM_Grass_low_dense.SM_Grass_low_dense");
    for(int Group=0;Group<(GrassForms.IsEmpty()?1:GrassForms.Contains(4)?5:4);++Group) {
        auto* BatchMesh=Group?LoadObject<UStaticMesh>(nullptr,Forms[Group]):Mesh;
        if(!BatchMesh){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GRASS_FORMS_INVALID missing_mesh=%d"),Group);bSurroundingsValid=false;return;}
    auto* GrassInstances=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);
    GrassInstances->SetStaticMesh(BatchMesh);GrassInstances->SetMaterial(0,GrassMaterial);GrassInstances->SetMobility(EComponentMobility::Movable);
    GrassInstances->SetupAttachment(RootComponent);GrassInstances->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    GrassInstances->NumCustomDataFloats=1;GrassInstances->InstanceStartCullDistance=GrassCullEndM*200./3;GrassInstances->InstanceEndCullDistance=GrassCullEndM*100;
    GrassInstances->bAffectDistanceFieldLighting=!FParse::Param(FCommandLine::Get(),TEXT("TTGrassDistanceFieldOff"));
    GrassInstances->SetCastShadow(!FParse::Param(FCommandLine::Get(),TEXT("TTGrassShadowsOff")));
    GrassInstances->SetBoundsScale(1.05f);GrassInstances->RegisterComponent();SceneComponents.Add(GrassInstances);
        GrassBatches.Add(GrassInstances);GrassBatchCells.AddDefaulted();
    }
    PrimaryGrassInstances=GrassBatches[0];
}

void ATruthSimulation::UpdateGrass(double TimeS) {
    UpdateCropScatterStreaming();   // TruthCropScatter.cpp: camera-streamed biome grass / crop tiles
    UpdateForestGrass(TimeS);
    if(!PrimaryGrassInstances||!OverviewCamera)return;
    for(auto Batch:GrassBatches)Batch->SetVisibility(bGrassEnabled);
    GrassPreviousTimeS=GrassTimeS;GrassTimeS=FixedGrassTimeS>=0?FixedGrassTimeS:TimeS;
    GrassMaterial->SetScalarParameterValue(TEXT("GrassTime"),GrassTimeS);
    GrassMaterial->SetScalarParameterValue(TEXT("GrassPreviousTime"),GrassPreviousTimeS);
    GrassMaterial->SetScalarParameterValue(TEXT("WindCm"),bGrassWindEnabled?2.f:0.f);
    if(!bGrassEnabled)return;
    const auto Camera=OverviewCamera->GetActorLocation();
    const FIntPoint Selection(FMath::RoundToInt(Camera.X/400),FMath::RoundToInt(-Camera.Y/400));
    if(Selection==GrassSelection)return;
    const double Started=FPlatformTime::Seconds();
    const FIntPoint PreviousSelection=GrassSelection;
    const bool bReuse=PreviousSelection.X!=MAX_int32&&!FParse::Param(FCommandLine::Get(),TEXT("TTGrassFullRebuild"));
    GrassSelection=Selection;
    int TotalRetained=0,TotalAdded=0,TotalRemoved=0,TotalEvaluated=0,TotalInstances=0,CheckedCells=0;
    for(int Group=0;Group<GrassBatches.Num();++Group) {
    auto* GrassInstances=GrassBatches[Group].Get();auto& GrassCells=GrassBatchCells[Group];
    GrassInstances->bAutoRebuildTreeOnInstanceChanges=false;
    if(!bReuse){GrassInstances->ClearInstances();GrassCells.Empty();}
    auto Mask=[&](double E,double N) {
        const double X=(E-GrassWest)/(GrassEast-GrassWest)*GrassMaskWidth-.5,Y=(GrassNorth-N)/(GrassNorth-GrassSouth)*GrassMaskHeight-.5;
        if(X<0||Y<0||X>=GrassMaskWidth-1||Y>=GrassMaskHeight-1)return 0.;
        const int IX=int(X),IY=int(Y);const double FX=X-IX,FY=Y-IY;
        return FMath::Lerp(FMath::Lerp(double(GrassMask[IY*GrassMaskWidth+IX]),double(GrassMask[IY*GrassMaskWidth+IX+1]),FX),FMath::Lerp(double(GrassMask[(IY+1)*GrassMaskWidth+IX]),double(GrassMask[(IY+1)*GrassMaskWidth+IX+1]),FX),FY)/255.;
    };
    const double CE=Selection.X*4.,CN=Selection.Y*4.,R=GrassSelectionRadiusM,S=truthgrass::Spacing;
    TArray<int32> Removed;
    for(int I=GrassCells.Num()-1;I>=0;--I) {
        const auto C=truthgrass::candidate(GrassCells[I].X,GrassCells[I].Y);
        if(FMath::Square(C.east-CE)+FMath::Square(C.north-CN)>R*R)Removed.Add(I);
    }
    // HISM removes in descending index order with RemoveAtSwap; mirror that
    // exact order so our geographic identities stay paired with GPU custom data.
    if(!Removed.IsEmpty()) {
        if(!GrassInstances->RemoveInstances(Removed,true)) {
            GrassSelection=PreviousSelection;GrassInstances->bAutoRebuildTreeOnInstanceChanges=true;
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GRASS_REMOVE_FAILED"));return;
        }
        for(int I:Removed)GrassCells.RemoveAtSwap(I,1,EAllowShrinking::No);
    }
    const int Retained=GrassCells.Num();int Checked=0,Evaluated=0,Added=0;
    for(int X=FMath::FloorToInt((CE-R)/S);X<=FMath::CeilToInt((CE+R)/S);++X)for(int Y=FMath::FloorToInt((CN-R)/S);Y<=FMath::CeilToInt((CN+R)/S);++Y) {
        ++Checked;const auto C=truthgrass::candidate(X,Y);
        if(FMath::Square(C.east-CE)+FMath::Square(C.north-CN)>R*R)continue;
        // Both accepted and rejected candidates in the old circle have already
        // been evaluated against this immutable scene. Range/scene changes
        // invalidate PreviousSelection and deliberately take the full path.
        if(bReuse&&FMath::Square(C.east-PreviousSelection.X*4.)+FMath::Square(C.north-PreviousSelection.Y*4.)<=R*R)continue;
        if(GrassFormAt(C.east,C.north)!=Group)continue;
        ++Evaluated;if(Mask(C.east,C.north)<.03)continue;
        bool Allowed=true;
        for(int I=0;I<8;++I) {const double A=I*PI/4;if(Mask(C.east+truthgrass::FootprintRadius*std::cos(A),C.north+truthgrass::FootprintRadius*std::sin(A))<.03){Allowed=false;break;}}
        if(!Allowed)continue;
        const double East=C.east*100,South=-C.north*100;
        const double Z=RenderedTerrainHeight(East,South);
        const double DX=(RenderedTerrainHeight(East+25,South)-RenderedTerrainHeight(East-25,South))/50;
        const double DY=(RenderedTerrainHeight(East,South+25)-RenderedTerrainHeight(East,South-25))/50;
        if(DX*DX+DY*DY>.25)continue;
        // Conform each blade in the material; only reject displacement that
        // exceeds the mesh's conservative vertical bounds, not local curvature.
        for(int I=-4;I<=4;++I)for(int J=-4;J<=4;++J)if(FMath::Abs(RenderedTerrainHeight(East+I*14.,South+J*14.)-Z)>40)Allowed=false;
        if(!Allowed)continue;
        const FQuat Rotation(FVector::UpVector,FMath::DegreesToRadians(C.yaw));
        const int Index=GrassInstances->AddInstance(FTransform(Rotation,FVector(East,South,Z),FVector(C.scale)),true);
        GrassInstances->SetCustomDataValue(Index,0,C.random,false);GrassCells.Add(FIntPoint(X,Y));++Added;
    }
    check(Checked<=FMath::Square(FMath::CeilToInt(2*R/S)+3));
    GrassInstances->bAutoRebuildTreeOnInstanceChanges=true;
    if(!bReuse||Added||Removed.Num()){GrassInstances->BuildTreeIfOutdated(false,true);GrassInstances->MarkRenderStateDirty();}
    TotalRetained+=Retained;TotalAdded+=Added;TotalRemoved+=Removed.Num();TotalEvaluated+=Evaluated;TotalInstances+=GrassCells.Num();CheckedCells=Checked;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_FORM_INSTANCES form=%d instances=%d"),Group,GrassCells.Num());
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS instances=%d candidates=%d cell=%d,%d rebuild_ms=%.3f"),TotalInstances,CheckedCells,Selection.X,Selection.Y,(FPlatformTime::Seconds()-Started)*1000);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_REUSE retained=%d added=%d removed=%d evaluated=%d"),TotalRetained,TotalAdded,TotalRemoved,TotalEvaluated);
    if(GrassSweepStep>=0&&GrassSweepStep<40)SaveGrassSweepAudit();
}

void ATruthSimulation::TickGrassSweep() {
    if(!bVisualTest||VisualStage<2||!FParse::Param(FCommandLine::Get(),TEXT("TTGrassSweep"))||GrassSweepStep>=40)return;
    if(GrassSweepFrame++%4)return;
    if(GrassSweepStep<0)GrassSweepOrigin=OverviewCamera->GetActorLocation();
    ++GrassSweepStep;if(GrassSweepStep>=40)return;
    const int Group=GrassSweepStep/10,Point=GrassSweepStep%10;
    const double Ranges[]={18,32,64,96};
    // Explicit visual-test diagnostic; production UI still refuses changes
    // during recording. The sweep log records each range separately.
    if(Point==0)ApplyGrassRange(Ranges[Group]);
    const double Offset=Point<8?(Point<4?Point*4.:(8-Point)*4.):(Point==8?240.:0.);
    FVector P=GrassSweepOrigin+FVector(Offset*100,Group%2?Offset*50:0,0);
    P.Z=RenderedTerrainHeight(P.X,P.Y)+170;OverviewCamera->SetActorLocation(P);
    if(P.X/100<GrassTerrainWest||P.X/100>GrassTerrainEast||-P.Y/100<GrassTerrainSouth||-P.Y/100>GrassTerrainNorth) {
        for(const auto& F:ForestGrassFields)if(F.Name==TEXT("context")&&P.X/100>=F.West&&P.X/100<=F.East&&-P.Y/100>=F.South&&-P.Y/100<=F.North) {
            P.Z=F.SampleHeight(P.X/100,-P.Y/100)+170;OverviewCamera->SetActorLocation(P);break;
        }
    }
}

void ATruthSimulation::SaveGrassSweepAudit() const {
    FString Canonical;double TransformError=0,CustomError=0;int Total=0;
    for(int Group=0;Group<GrassBatches.Num();++Group) {
    auto* GrassInstances=GrassBatches[Group].Get();const auto& GrassCells=GrassBatchCells[Group];Total+=GrassCells.Num();
    Canonical+=FString::Printf(TEXT("form=%d\n"),Group);
    TArray<int> Order;for(int I=0;I<GrassCells.Num();++I)Order.Add(I);
    Order.Sort([&](int A,int B){return GrassCells[A].X==GrassCells[B].X?GrassCells[A].Y<GrassCells[B].Y:GrassCells[A].X<GrassCells[B].X;});
    for(int I:Order) {
        FTransform T;if(!GrassInstances->GetInstanceTransform(I,T,true))return;const auto P=T.GetLocation();const auto Q=T.GetRotation();
        const auto C=truthgrass::candidate(GrassCells[I].X,GrassCells[I].Y);const float Custom=GrassInstances->PerInstanceSMCustomData[I];
        TransformError=FMath::Max(TransformError,FVector::Distance(P,FVector(C.east*100,-C.north*100,RenderedTerrainHeight(C.east*100,-C.north*100))));
        CustomError=FMath::Max(CustomError,FMath::Abs(double(Custom)-C.random));
        Canonical+=FString::Printf(TEXT("%d,%d|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g,%.17g|%.17g|%.9g\n"),C.x,C.y,P.X,P.Y,P.Z,Q.X,Q.Y,Q.Z,Q.W,T.GetScale3D().X,Custom);
    }
    }
    FTCHARToUTF8 Utf8(*Canonical);uint8 Hash[SHA256_DIGEST_LENGTH];SHA256(reinterpret_cast<const uint8*>(Utf8.Get()),Utf8.Length(),Hash);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRASS_SWEEP step=%d range=%.0f count=%d cell=%d,%d sha256=%s transform_error_cm=%.9g custom_error=%.9g"),GrassSweepStep,GrassCullEndM,Total,GrassSelection.X,GrassSelection.Y,*BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower(),TransformError,CustomError);
}

void ATruthSimulation::SaveGrassAudit(const FString& Name) const {
    SaveShoreOutcropAudit(Name.Replace(TEXT("grass_"),TEXT("shore_outcrop_")));
    SaveLakeAudit(Name.Replace(TEXT("grass_"),TEXT("lake_")));
    SaveForestGrassAudit(Name.Replace(TEXT("grass_"),TEXT("forest_grass_")));
    if(RunDirectory.IsEmpty()||!PrimaryGrassInstances)return;
    TArray<TSharedPtr<FJsonValue>> Batches;
    for(int Group=0;Group<GrassBatches.Num();++Group) {
    auto* GrassInstances=GrassBatches[Group].Get();const auto& GrassCells=GrassBatchCells[Group];
    auto Audit=MakeShared<FJsonObject>();Audit->SetNumberField(TEXT("time_s"),GrassTimeS);Audit->SetNumberField(TEXT("previous_time_s"),GrassPreviousTimeS);
    Audit->SetBoolField(TEXT("enabled"),bGrassEnabled);Audit->SetNumberField(TEXT("wind_amplitude_cm"),bGrassWindEnabled?2:0);
    Audit->SetNumberField(TEXT("selection_radius_m"),GrassSelectionRadiusM);Audit->SetNumberField(TEXT("cull_end_m"),GrassCullEndM);
    Audit->SetNumberField(TEXT("candidate_budget"),FMath::Square(FMath::CeilToInt(2*GrassSelectionRadiusM/truthgrass::Spacing)+3));
    Audit->SetBoolField(TEXT("native_terrain"),bNativeTerrainActive);
    if(GrassCoverageProvenance.IsValid())Audit->SetObjectField(TEXT("coverage"),GrassCoverageProvenance);
    Audit->SetStringField(TEXT("mesh"),GrassInstances->GetStaticMesh()->GetPathName());
    Audit->SetBoolField(TEXT("compiled_nanite_data"),GrassInstances->GetStaticMesh()->HasValidNaniteData());
    Audit->SetBoolField(TEXT("casts_shadow"),GrassInstances->CastShadow);Audit->SetBoolField(TEXT("affects_distance_field_lighting"),GrassInstances->bAffectDistanceFieldLighting);
    Audit->SetStringField(TEXT("root_model"),TEXT("per-blade exact triangle height texture; upright; 2 mm embed"));
    Audit->SetNumberField(TEXT("terrain_width"),GrassTerrainWidth);Audit->SetNumberField(TEXT("terrain_height"),GrassTerrainHeight);
    uint8 HeightHash[SHA256_DIGEST_LENGTH];SHA256(reinterpret_cast<const uint8*>(GrassHeightGrid.GetData()),GrassHeightGrid.Num()*sizeof(float),HeightHash);Audit->SetStringField(TEXT("height_grid_sha256"),BytesToHex(HeightHash,SHA256_DIGEST_LENGTH).ToLower());
    Audit->SetNumberField(TEXT("height_texture_bytes"),GrassHeightGrid.Num()*sizeof(float));
    Audit->SetNumberField(TEXT("selection_east_m"),GrassSelection.X*4.);Audit->SetNumberField(TEXT("selection_north_m"),GrassSelection.Y*4.);
    TArray<TSharedPtr<FJsonValue>> Instances;
    for(int I=0;I<GrassCells.Num();++I) {
        FTransform T;GrassInstances->GetInstanceTransform(I,T,true);const auto P=T.GetLocation();const auto C=truthgrass::candidate(GrassCells[I].X,GrassCells[I].Y);
        auto Item=MakeShared<FJsonObject>();Item->SetNumberField(TEXT("cell_x"),C.x);Item->SetNumberField(TEXT("cell_y"),C.y);Item->SetNumberField(TEXT("east_m"),P.X/100);Item->SetNumberField(TEXT("north_m"),-P.Y/100);Item->SetNumberField(TEXT("up_m"),P.Z/100);Item->SetNumberField(TEXT("scale"),T.GetScale3D().Z);Item->SetNumberField(TEXT("random"),C.random);
        const auto Q=T.GetRotation();TArray<TSharedPtr<FJsonValue>> Rotation;for(double Value:{Q.X,Q.Y,Q.Z,Q.W})Rotation.Add(MakeShared<FJsonValueNumber>(Value));Item->SetArrayField(TEXT("quaternion_unreal_xyzw"),Rotation);Instances.Add(MakeShared<FJsonValueObject>(Item));
    }
    Audit->SetArrayField(TEXT("instances"),Instances);Audit->SetNumberField(TEXT("form"),Group);Batches.Add(MakeShared<FJsonValueObject>(Audit));
    }
    auto Combined=GrassBatches.Num()==1?Batches[0]->AsObject():MakeShared<FJsonObject>();
    if(GrassBatches.Num()>1)Combined->SetArrayField(TEXT("batches"),Batches);
    if(GrassFormsProvenance.IsValid())Combined->SetObjectField(TEXT("forms"),GrassFormsProvenance);
    FString Text;FJsonSerializer::Serialize(Combined,TJsonWriterFactory<>::Create(&Text));FFileHelper::SaveStringToFile(Text,*(RunDirectory/Name),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
