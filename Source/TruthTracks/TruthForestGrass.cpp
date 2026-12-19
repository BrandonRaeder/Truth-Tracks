#include "TruthSimulation.h"
#include "GrassCore.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "Camera/CameraActor.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
bool TruthTrailsClear(const TSharedPtr<FJsonObject>& Scene,double XCm,double YCm,double MarginCm);  // TruthTrailsBarriers.cpp
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
bool ReadField(const TSharedPtr<FJsonObject>& Spec,TArray<uint8>& Bytes) {
    FString Relative,Expected;if(!Spec||!Spec->TryGetStringField(TEXT("file"),Relative)||!Spec->TryGetStringField(TEXT("sha256"),Expected))return false;
    FString Directory=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/surroundings/"));FPaths::MakeStandardFilename(Directory);
    if(!Directory.EndsWith(TEXT("/")))Directory+=TEXT("/");
    FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Relative);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);
    const int64 Size=IFileManager::Get().FileSize(*Path);uint8 Hash[SHA256_DIGEST_LENGTH];
    return Path.StartsWith(Directory)&&Size>0&&Size<=32ll*1024*1024&&FFileHelper::LoadFileToArray(Bytes,*Path)&&
        SHA256(Bytes.GetData(),Bytes.Num(),Hash)&&BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()==Expected;
}
bool Extent(const TSharedPtr<FJsonObject>& E,double& W,double& S,double& R,double& N) {
    return E&&E->TryGetNumberField(TEXT("west_m"),W)&&E->TryGetNumberField(TEXT("south_m"),S)&&E->TryGetNumberField(TEXT("east_m"),R)&&E->TryGetNumberField(TEXT("north_m"),N)&&
        FMath::IsFinite(W)&&FMath::IsFinite(S)&&FMath::IsFinite(R)&&FMath::IsFinite(N)&&W<R&&S<N&&W>=-1500&&S>=-1500&&R<=1500&&N<=1500;
}
truthgrass::Candidate Candidate(int X,int Y) {
    auto C=truthgrass::candidate(X,Y);
    C.east=X+.5+(truthgrass::unit(truthgrass::hash(X+1709,Y-607))-.5)*.95;
    C.north=Y+.5+(truthgrass::unit(truthgrass::hash(X-409,Y+941))-.5)*.95;
    return C; // 1 m cells with independent, broad jitter; stable across reuse.
}
FString ImageHash(const FString& Relative) {
    const FString Path=FPaths::ProjectDir()/Relative;TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];
    if(IFileManager::Get().FileSize(*Path)>512ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}
}

double FTruthForestGrassField::SampleHeight(double E,double N) const {
    const double U=FMath::Clamp((E-West)/(East-West),0.,1.)*(Width-1),V=FMath::Clamp((North-N)/(North-South),0.,1.)*(Height-1);
    const int X=FMath::Min(int(U),Width-2),Y=FMath::Min(int(V),Height-2);const double F=U-X,G=V-Y;
    const double A=Heights[Y*Width+X],B=Heights[Y*Width+X+1],C=Heights[(Y+1)*Width+X],D=Heights[(Y+1)*Width+X+1];
    if(Native)return G<=F?A*(1-F)+B*(F-G)+D*G:A*(1-G)+C*(G-F)+D*F;
    return F+G<=1?A*(1-F-G)+B*F+C*G:B*(1-G)+C*(1-F)+D*(F+G-1);
}

double FTruthForestGrassField::Coverage(double E,double N) const {
    const double X=(E-MaskWest)/(MaskEast-MaskWest)*MaskWidth-.5,Y=(MaskNorth-N)/(MaskNorth-MaskSouth)*MaskHeight-.5;
    if(X<0||Y<0||X>=MaskWidth-1||Y>=MaskHeight-1)return 0;
    const int I=int(X),J=int(Y);const double U=X-I,V=Y-J;
    return FMath::Lerp(FMath::Lerp(double(Mask[J*MaskWidth+I]),double(Mask[J*MaskWidth+I+1]),U),
        FMath::Lerp(double(Mask[(J+1)*MaskWidth+I]),double(Mask[(J+1)*MaskWidth+I+1]),U),V)/255.;
}

bool ATruthSimulation::BuildForestGrass() {
    ForestGrassFields.Empty();ForestGrassResources.Empty();ForestGrassProvenance.Reset();ForestGrassTimeS=ForestGrassPreviousTimeS=ForestGrassLastSubmittedS=0;
    const TSharedPtr<FJsonObject> *Context=nullptr,*Features=nullptr,*Spec=nullptr;
    if(FParse::Param(FCommandLine::Get(),TEXT("TTForestGrassOff"))||!LoadedScene->TryGetObjectField(TEXT("surroundings"),Context)||
        !(*Context)->TryGetObjectField(TEXT("features"),Features)||!(*Features)->TryGetObjectField(TEXT("forest_grass"),Spec))return true;
    auto Invalid=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOREST_GRASS_INVALID"));return false;};
    double Version=0;if(!(*Spec)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||GrassHeightGrid.IsEmpty())return Invalid();
    const auto Core=LoadedScene->GetObjectField(TEXT("ground_materials"));const auto Ground=(*Features)->GetObjectField(TEXT("ground_materials"));
    auto Match=[&](const TCHAR* Key,const FString& Expected){FString Actual;return (*Spec)->TryGetStringField(Key,Actual)&&Actual==Expected;};
    if(!Match(TEXT("source_features_sha256"),(*Features)->GetStringField(TEXT("sha256")))||
        !Match(TEXT("source_land_mesh_sha256"),(*Context)->GetObjectField(TEXT("meshes"))->GetObjectField(TEXT("land"))->GetStringField(TEXT("sha256")))||
        !Match(TEXT("source_core_mask_sha256"),Core->GetStringField(TEXT("mask_sha256")))||
        !Match(TEXT("source_core_forest_sha256"),Core->GetObjectField(TEXT("forest_floor"))->GetStringField(TEXT("sha256"))))return Invalid();
    const TSharedPtr<FJsonObject>* Natural=nullptr;FString NaturalHash;
    const bool HasNatural=Core->TryGetObjectField(TEXT("natural_surfaces"),Natural),HasHash=(*Spec)->TryGetStringField(TEXT("source_core_natural_sha256"),NaturalHash);
    if(HasNatural!=HasHash||(HasHash&&NaturalHash!=(*Natural)->GetStringField(TEXT("sha256"))))return Invalid();
    const auto Masks=Ground->GetObjectField(TEXT("masks")),References=(*Spec)->GetObjectField(TEXT("source_context_masks"));
    for(const TCHAR* FieldRole:{TEXT("base"),TEXT("natural"),TEXT("forest")})if(References->GetStringField(FieldRole)!=Masks->GetObjectField(FieldRole)->GetStringField(TEXT("sha256")))return Invalid();
    auto* Mesh=LoadObject<UStaticMesh>(nullptr,TEXT("/Game/Vegetation/Grass/SM_Grass_forest.SM_Grass_forest"));
    auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Vegetation/Grass/M_ForestGrass.M_ForestGrass"));if(!Mesh||!Template)return Invalid();
    const auto Fields=(*Spec)->GetObjectField(TEXT("fields"));
    for(const TCHAR* FieldRole:{TEXT("core"),TEXT("context")}) {
        const auto Field=Fields->GetObjectField(FieldRole);FTruthForestGrassField F;F.Name=FieldRole;
        const FString Imagery=F.Name==TEXT("core")?TerrainData->GetStringField(TEXT("imagery_file")):(*Features)->GetStringField(TEXT("collar_imagery_file"));
        if(ImageHash(Imagery)!=Field->GetStringField(TEXT("source_imagery_sha256")))return Invalid();
        if(!Extent(Field->GetObjectField(TEXT("extent_m")),F.MaskWest,F.MaskSouth,F.MaskEast,F.MaskNorth))return Invalid();
        const auto Mask=Field->GetObjectField(TEXT("mask"));TArray<uint8> Bytes;FImage Image,BGRA;
        if(!ReadField(Mask,Bytes)||!FImageUtils::DecompressImage(Bytes.GetData(),Bytes.Num(),Image))return Invalid();
        Image.CopyTo(BGRA,ERawImageFormat::BGRA8,Image.GammaSpace);F.MaskWidth=BGRA.SizeX;F.MaskHeight=BGRA.SizeY;
        if(F.MaskWidth<2||F.MaskHeight<2||F.MaskWidth>2048||F.MaskHeight>2048||F.MaskWidth!=Mask->GetIntegerField(TEXT("width"))||F.MaskHeight!=Mask->GetIntegerField(TEXT("height")))return Invalid();
        F.Mask.Reserve(F.MaskWidth*F.MaskHeight);for(const FColor& P:BGRA.AsBGRA8())F.Mask.Add(P.R);
        if(F.Name==TEXT("core")) {
            F.Heights=GrassHeightGrid;F.Width=GrassTerrainWidth;F.Height=GrassTerrainHeight;F.Native=bNativeTerrainActive;
            F.West=GrassTerrainWest;F.East=GrassTerrainEast;F.South=GrassTerrainSouth;F.North=GrassTerrainNorth;
            const auto E=Core->GetObjectField(TEXT("extent_m"));
            if(F.MaskWest!=E->GetNumberField(TEXT("west_m"))||F.MaskEast!=E->GetNumberField(TEXT("east_m"))||F.MaskSouth!=E->GetNumberField(TEXT("south_m"))||F.MaskNorth!=E->GetNumberField(TEXT("north_m")))return Invalid();
        } else {
            const auto H=Field->GetObjectField(TEXT("heights"));F.Width=H->GetIntegerField(TEXT("width"));F.Height=H->GetIntegerField(TEXT("height"));
            if(F.Width<2||F.Height<2||F.Width>2049||F.Height>2049||!ReadField(H,Bytes)||Bytes.Num()!=int64(F.Width)*F.Height*4||H->GetStringField(TEXT("units"))!=TEXT("centimetres"))return Invalid();
            F.West=F.MaskWest;F.East=F.MaskEast;F.South=F.MaskSouth;F.North=F.MaskNorth;
            if(F.East-F.West!=F.Width-1||F.North-F.South!=F.Height-1||F.MaskWidth!=F.Width-1||F.MaskHeight!=F.Height-1)return Invalid();
            F.Heights.SetNumUninitialized(F.Width*F.Height);FMemory::Memcpy(F.Heights.GetData(),Bytes.GetData(),Bytes.Num());
            for(float Z:F.Heights)if(!FMath::IsFinite(Z)||FMath::Abs(Z)>1500000)return Invalid();
        }
        F.Material=UMaterialInstanceDynamic::Create(Template,this);ForestGrassResources.Add(F.Material);
        auto* Heights=UTexture2D::CreateTransient(F.Width,F.Height,PF_R32_FLOAT,NAME_None,TConstArrayView64<uint8>(reinterpret_cast<const uint8*>(F.Heights.GetData()),F.Heights.Num()*4));
        auto* Coverage=UTexture2D::CreateTransient(F.MaskWidth,F.MaskHeight,PF_G8,NAME_None,TConstArrayView64<uint8>(F.Mask.GetData(),F.Mask.Num()));
        if(!Heights||!Coverage)return Invalid();
        for(auto* Texture:{Heights,Coverage}){Texture->SRGB=false;Texture->AddressX=TA_Clamp;Texture->AddressY=TA_Clamp;ForestGrassResources.Add(Texture);}
        Heights->Filter=TF_Nearest;Coverage->Filter=TF_Bilinear;Heights->UpdateResource();Coverage->UpdateResource();
        F.Material->SetTextureParameterValue(TEXT("TerrainHeights"),Heights);F.Material->SetTextureParameterValue(TEXT("GroundMask"),Coverage);
        F.Material->SetVectorParameterValue(TEXT("TerrainOrigin"),FLinearColor(F.West*100,-F.North*100,0,0));
        F.Material->SetVectorParameterValue(TEXT("TerrainSize"),FLinearColor((F.East-F.West)*100,(F.North-F.South)*100,F.Width,F.Height));
        F.Material->SetScalarParameterValue(TEXT("NativeDiagonal"),F.Native?1:0);
        F.Material->SetVectorParameterValue(TEXT("MaskOrigin"),FLinearColor(F.MaskWest*100,-F.MaskNorth*100,0,0));
        F.Material->SetVectorParameterValue(TEXT("MaskSize"),FLinearColor((F.MaskEast-F.MaskWest)*100,(F.MaskNorth-F.MaskSouth)*100,F.MaskWidth,F.MaskHeight));
        const auto Appearance=Field->GetObjectField(TEXT("appearance"));if(!ReadField(Appearance,Bytes))return Invalid();
        auto* Style=FImageUtils::ImportBufferAsTexture2D(Bytes);if(!Style||Style->GetSizeX()!=F.MaskWidth||Style->GetSizeY()!=F.MaskHeight)return Invalid();
        Style->SRGB=false;Style->Filter=TF_Bilinear;Style->AddressX=TA_Clamp;Style->AddressY=TA_Clamp;Style->UpdateResource();ForestGrassResources.Add(Style);
        F.Material->SetTextureParameterValue(TEXT("GrassAppearance"),Style);F.Material->SetScalarParameterValue(TEXT("GrassAppearanceEnabled"),1);
        F.Instances=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);F.Instances->SetStaticMesh(Mesh);F.Instances->SetMaterial(0,F.Material);
        F.Instances->SetMobility(EComponentMobility::Movable);F.Instances->SetupAttachment(RootComponent);F.Instances->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        F.Instances->NumCustomDataFloats=1;F.Instances->SetBoundsScale(1.05);F.Instances->RegisterComponent();SceneComponents.Add(F.Instances);
        ForestGrassFields.Add(MoveTemp(F));
    }
    ForestGrassProvenance=*Spec;UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOREST_GRASS_READY fields=%d"),ForestGrassFields.Num());return true;
}

void ATruthSimulation::UpdateForestGrass(double TimeS) {
    if(ForestGrassFields.IsEmpty()||!OverviewCamera)return;
    ForestGrassPreviousTimeS=bDatasetRendering?ForestGrassLastSubmittedS:ForestGrassTimeS;ForestGrassTimeS=FixedGrassTimeS>=0?FixedGrassTimeS:TimeS;
    const auto P=OverviewCamera->GetActorLocation();const FIntPoint Selection(FMath::RoundToInt(P.X/400),FMath::RoundToInt(-P.Y/400));
    const double CE=Selection.X*4.,CN=Selection.Y*4.,R=GrassCullEndM+6;
    for(auto& F:ForestGrassFields) {
        F.Instances->SetVisibility(bGrassEnabled);F.Material->SetScalarParameterValue(TEXT("GrassTime"),ForestGrassTimeS);F.Material->SetScalarParameterValue(TEXT("GrassPreviousTime"),ForestGrassPreviousTimeS);
        F.Material->SetScalarParameterValue(TEXT("WindCm"),bGrassWindEnabled?2:0);
        if(!bGrassEnabled||(F.Selection==Selection&&F.Range==GrassCullEndM))continue;
        const auto Previous=F.Selection;const bool Reuse=Previous.X!=MAX_int32&&F.Range==GrassCullEndM&&!FParse::Param(FCommandLine::Get(),TEXT("TTGrassFullRebuild"));
        F.Instances->bAutoRebuildTreeOnInstanceChanges=false;
        if(!Reuse){F.Instances->ClearInstances();F.Cells.Empty();}
        F.Range=GrassCullEndM;F.Instances->SetCullDistances(F.Range*200./3,F.Range*100);
        F.Material->SetScalarParameterValue(TEXT("GrassFadeEndCm"),F.Range*100);F.Material->SetScalarParameterValue(TEXT("GrassFadeStartCm"),F.Range*200./3);
        TArray<int32> Removed;
        for(int I=F.Cells.Num()-1;I>=0;--I){const auto C=Candidate(F.Cells[I].X,F.Cells[I].Y);if(FMath::Square(C.east-CE)+FMath::Square(C.north-CN)>R*R)Removed.Add(I);}
        if(!Removed.IsEmpty()) {
            if(!F.Instances->RemoveInstances(Removed,true)){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOREST_GRASS_INVALID removal"));return;}
            for(int I:Removed)F.Cells.RemoveAtSwap(I,1,EAllowShrinking::No);
        }
        int Added=0;
        for(int X=FMath::FloorToInt(CE-R);X<=FMath::CeilToInt(CE+R);++X)for(int Y=FMath::FloorToInt(CN-R);Y<=FMath::CeilToInt(CN+R);++Y) {
            const auto C=Candidate(X,Y);if(FMath::Square(C.east-CE)+FMath::Square(C.north-CN)>R*R)continue;
            if(Reuse&&FMath::Square(C.east-Previous.X*4.)+FMath::Square(C.north-Previous.Y*4.)<=R*R)continue;
            if(F.Coverage(C.east,C.north)<.03)continue;
            if(TruthTrailsClear(LoadedScene,C.east*100,-C.north*100,40))continue;   // trails & barriers v1: no clumps on a tread
            bool Allowed=true;
            for(int I=0;I<8;++I){const double A=I*PI/4;if(F.Coverage(C.east+.55*std::cos(A),C.north+.55*std::sin(A))<.03){Allowed=false;break;}}
            if(!Allowed)continue;const double Z=F.SampleHeight(C.east,C.north);
            for(int I=-4;I<=4;++I)for(int J=-4;J<=4;++J)if(FMath::Abs(F.SampleHeight(C.east+I*.14,C.north+J*.14)-Z)>40)Allowed=false;
            if(!Allowed)continue;
            const int Index=F.Instances->AddInstance(FTransform(FQuat(FVector::UpVector,FMath::DegreesToRadians(C.yaw)),FVector(C.east*100,-C.north*100,Z),FVector(C.scale)),true);
            F.Instances->SetCustomDataValue(Index,0,C.random,false);F.Cells.Add(FIntPoint(X,Y));++Added;
        }
        F.Selection=Selection;F.Instances->bAutoRebuildTreeOnInstanceChanges=true;
        if(!Reuse||Added||Removed.Num()){F.Instances->BuildTreeIfOutdated(false,true);F.Instances->MarkRenderStateDirty();}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOREST_GRASS_INSTANCES field=%s count=%d added=%d removed=%d range=%.0f"),*F.Name,F.Cells.Num(),Added,Removed.Num(),F.Range);
        if(GrassSweepStep>=0&&GrassSweepStep<40) {
            TArray<int> Order;for(int I=0;I<F.Cells.Num();++I)Order.Add(I);
            Order.Sort([&](int A,int B){return F.Cells[A].X==F.Cells[B].X?F.Cells[A].Y<F.Cells[B].Y:F.Cells[A].X<F.Cells[B].X;});
            FString Canonical;double Error=0,PhaseError=0;
            for(int I:Order) {
                FTransform T;F.Instances->GetInstanceTransform(I,T,true);const auto C=Candidate(F.Cells[I].X,F.Cells[I].Y);const auto Position=T.GetLocation();const auto Q=T.GetRotation();const float Phase=F.Instances->PerInstanceSMCustomData[I];
                Error=FMath::Max(Error,FVector::Distance(Position,FVector(C.east*100,-C.north*100,F.SampleHeight(C.east,C.north))));
                PhaseError=FMath::Max(PhaseError,FMath::Abs(double(Phase)-C.random));
                Canonical+=FString::Printf(TEXT("%d,%d|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g,%.17g|%.17g|%.9g\n"),C.x,C.y,Position.X,Position.Y,Position.Z,Q.X,Q.Y,Q.Z,Q.W,T.GetScale3D().X,Phase);
            }
            FTCHARToUTF8 Utf8(*Canonical);uint8 Hash[SHA256_DIGEST_LENGTH];SHA256(reinterpret_cast<const uint8*>(Utf8.Get()),Utf8.Length(),Hash);
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOREST_GRASS_SWEEP field=%s step=%d range=%.0f count=%d sha256=%s transform_error_cm=%.9g phase_error=%.9g"),*F.Name,GrassSweepStep,F.Range,F.Cells.Num(),*BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower(),Error,PhaseError);
        }
    }
}

void ATruthSimulation::SaveForestGrassAudit(const FString& Name) const {
    if(RunDirectory.IsEmpty()||ForestGrassFields.IsEmpty())return;
    auto Audit=MakeShared<FJsonObject>();Audit->SetNumberField(TEXT("time_s"),ForestGrassTimeS);Audit->SetNumberField(TEXT("previous_time_s"),ForestGrassPreviousTimeS);
    Audit->SetNumberField(TEXT("range_m"),GrassCullEndM);Audit->SetBoolField(TEXT("enabled"),bGrassEnabled);Audit->SetObjectField(TEXT("source"),ForestGrassProvenance);
    Audit->SetStringField(TEXT("mesh"),TEXT("/Game/Vegetation/Grass/SM_Grass_forest.SM_Grass_forest"));TArray<TSharedPtr<FJsonValue>> Fields;
    for(const auto& F:ForestGrassFields) {
        auto Field=MakeShared<FJsonObject>();Field->SetStringField(TEXT("name"),F.Name);Field->SetBoolField(TEXT("native_terrain"),F.Native);
        Field->SetNumberField(TEXT("selection_east_m"),F.Selection.X*4.);Field->SetNumberField(TEXT("selection_north_m"),F.Selection.Y*4.);
        Field->SetNumberField(TEXT("height_bytes"),F.Heights.Num()*4);TArray<TSharedPtr<FJsonValue>> Instances;
        for(int I=0;I<F.Cells.Num();++I) {
            FTransform T;F.Instances->GetInstanceTransform(I,T,true);const auto P=T.GetLocation();const auto C=Candidate(F.Cells[I].X,F.Cells[I].Y);
            auto Row=MakeShared<FJsonObject>();Row->SetNumberField(TEXT("cell_x"),C.x);Row->SetNumberField(TEXT("cell_y"),C.y);
            Row->SetNumberField(TEXT("east_m"),P.X*.01);Row->SetNumberField(TEXT("north_m"),-P.Y*.01);Row->SetNumberField(TEXT("up_m"),P.Z*.01);
            Row->SetNumberField(TEXT("scale"),T.GetScale3D().X);Row->SetNumberField(TEXT("yaw_deg"),C.yaw);Row->SetNumberField(TEXT("random"),F.Instances->PerInstanceSMCustomData[I]);Instances.Add(MakeShared<FJsonValueObject>(Row));
        }
        Field->SetArrayField(TEXT("instances"),Instances);Fields.Add(MakeShared<FJsonValueObject>(Field));
    }
    Audit->SetArrayField(TEXT("fields"),Fields);FString Text;FJsonSerializer::Serialize(Audit,TJsonWriterFactory<>::Create(&Text));
    FFileHelper::SaveStringToFile(Text,*(RunDirectory/Name),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
