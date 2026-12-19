#include "TruthSimulation.h"
#include "TruthInlandWaterV3.h"
#include "TruthGroundClass.h"
#include "TruthGroundAppearance.h"
#include "TruthGroundRoleCoverage.h"
#include "TruthFootwayLandscapeLease.h"
#include "TruthImageryTexture.h"
#include "TruthTerrainData.h"
#include "TruthInlandWaterData.h"
#include "TruthCoastalData.h"
#include "TruthMeshPartition.h"
#include "UObject/UnrealType.h"
#include "ProceduralMeshComponent.h"
#include "KismetProceduralMeshLibrary.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "EngineUtils.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Engine/Texture2D.h"
#include "LandscapeProxy.h"
#include "Landscape.h"
#include "LandscapeComponent.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
UTexture2D* ReadForestFloor(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Ground,const TSharedPtr<FJsonObject>& Spec) {
    double Version=0;if(!Spec->TryGetNumberField(TEXT("schema_version"),Version)||(Version!=1&&Version!=2))return nullptr;
    auto Matches=[](const TSharedPtr<FJsonObject>& A,const TCHAR* AK,const TSharedPtr<FJsonObject>& B,const TCHAR* BK){
        FString X,Y;return A&&B&&A->TryGetStringField(AK,X)&&B->TryGetStringField(BK,Y)&&X==Y;
    };
    const TSharedPtr<FJsonObject> *Cover=nullptr,*Source=nullptr,*CoverSource=nullptr;
    if(!Scene->TryGetObjectField(TEXT("landcover_raster"),Cover)||!Scene->TryGetObjectField(TEXT("source"),Source)||!(*Cover)->TryGetObjectField(TEXT("source"),CoverSource)||
       !Matches(Spec,TEXT("source_mask_sha256"),Ground,TEXT("mask_sha256"))||!Matches(Spec,TEXT("source_osm_sha256"),*Source,TEXT("raw_sha256"))||!Matches(Spec,TEXT("source_landcover_sha256"),*CoverSource,TEXT("sha256")))return nullptr;
    for(const auto& Pair:{TPair<FString,FString>(TEXT("source_natural_mask_sha256"),TEXT("natural_surfaces")),TPair<FString,FString>(TEXT("source_climate_sha256"),TEXT("ecology"))}) {
        const auto Owner=Pair.Value==TEXT("ecology")?Scene:Ground;const TSharedPtr<FJsonObject>* Dependency=nullptr;
        FString Expected,Actual;const bool HasDependency=Owner->TryGetObjectField(Pair.Value,Dependency),HasExpected=Spec->TryGetStringField(Pair.Key,Expected);
        if(HasDependency!=HasExpected||(HasDependency&&(!(*Dependency)->TryGetStringField(TEXT("sha256"),Actual)||Actual!=Expected)))return nullptr;
    }
    if(Version==2){
        const TSharedPtr<FJsonObject>* Rain=nullptr;FString RainHash;
        const bool HasRain=Scene->TryGetObjectField(TEXT("precipitation"),Rain),HasRainHash=Spec->TryGetStringField(TEXT("source_precipitation_sha256"),RainHash);
        if(HasRain!=HasRainHash||(HasRain&&!Matches(Spec,TEXT("source_precipitation_sha256"),*Rain,TEXT("sha256"))))return nullptr;
        const TSharedPtr<FJsonObject>* Leaves=nullptr;FString LeafHash;
        const bool HasLeaves=Scene->TryGetObjectField(TEXT("forest_type"),Leaves),HasHash=Spec->TryGetStringField(TEXT("source_forest_type_sha256"),LeafHash);
        if(HasLeaves!=HasHash||(HasLeaves&&!Matches(Spec,TEXT("source_forest_type_sha256"),*Leaves,TEXT("sha256"))))return nullptr;
        const TSharedPtr<FJsonObject>* Canopy=nullptr;const TArray<TSharedPtr<FJsonValue>> *Hashes=nullptr,*Tiles=nullptr;
        const bool HasCanopy=Scene->TryGetObjectField(TEXT("canopy_evidence"),Canopy),HasTiles=Spec->TryGetArrayField(TEXT("source_canopy_tiles"),Hashes);
        if(HasCanopy!=HasTiles)return nullptr;
        if(HasCanopy){
            if(!(*Canopy)->TryGetArrayField(TEXT("tiles"),Tiles)||Tiles->Num()!=Hashes->Num())return nullptr;
            for(int32 I=0;I<Tiles->Num();++I){FString Hash;const TSharedPtr<FJsonObject>* Tile=nullptr;
                if(!(*Hashes)[I]->TryGetString(Hash)||!(*Tiles)[I]->TryGetObject(Tile)||Hash!=(*Tile)->GetStringField(TEXT("sha256")))return nullptr;}
        }
    }
    const FString Path=FPaths::ProjectDir()/Spec->GetStringField(TEXT("file"));TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];FImage Image,BGRA;
    if(IFileManager::Get().FileSize(*Path)>2ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||!SHA256(Bytes.GetData(),Bytes.Num(),Hash)||
       BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=Spec->GetStringField(TEXT("sha256"))||!FImageUtils::DecompressImage(Bytes.GetData(),Bytes.Num(),Image))return nullptr;
    Image.CopyTo(BGRA,ERawImageFormat::BGRA8,Image.GammaSpace);
    if(BGRA.SizeX!=Spec->GetIntegerField(TEXT("width"))||BGRA.SizeY!=Spec->GetIntegerField(TEXT("height")))return nullptr;
    for(const FColor& P:BGRA.AsBGRA8())if(P.B>(Version==2?4:3)||(Version==1&&P.A!=255))return nullptr;
    auto* Texture=FImageUtils::ImportBufferAsTexture2D(Bytes);
    if(Texture){Texture->SRGB=false;Texture->Filter=TF_Bilinear;Texture->AddressX=TA_Clamp;Texture->AddressY=TA_Clamp;Texture->UpdateResource();}
    return Texture;
}
struct FGroundTextures {
    UTexture2D* Image=nullptr;
    UTexture2D* Mask=nullptr;
    UTexture2D* WetMask=nullptr;
    UTexture2D* NaturalMask=nullptr;
    UTexture2D* SeabedMask=nullptr;
    UTexture2D* ForestMask=nullptr;
    truthurban::Layer Urban;
    TSharedPtr<FJsonObject> ImageExtent,MaskExtent,SeabedExtent;
    FString MaskPath;
    bool bGravelMask=false;
    bool bForestValid=true;
    bool bForestHabitat=false;
    bool bImageryValid=true;
};
FGroundTextures ReadGroundTextures(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Terrain) {
    FGroundTextures Result;
    if(!Terrain) return Result;
    const TSharedPtr<FJsonObject>* Extent=nullptr;
    Result.ImageExtent=Terrain->TryGetObjectField(TEXT("imagery_extent_m"),Extent)?*Extent:Terrain;
    FString ImagePath;
    if(Terrain->TryGetStringField(TEXT("imagery_file"),ImagePath) && !ImagePath.IsEmpty()) {
        TArray<uint8> Bytes;const FString FullPath=FPaths::ProjectDir()/ImagePath;
        // imagery_deghost_v1 (tools/imagery_deghost_v1.py): same-size copy of the core imagery with photographed vehicles, aircraft and
        // vessels removed. Displayed only while bound to this exact source file and its own sha256 matches; TT_IMAGERY_DEGHOST=0 disables.
        const TSharedPtr<FJsonObject> *Deghost=nullptr,*DgSource=nullptr,*DgCore=nullptr;FString DgFile,DgHash,DgFrom;
        if(FPlatformMisc::GetEnvironmentVariable(TEXT("TT_IMAGERY_DEGHOST"))!=TEXT("0")&&Scene->TryGetObjectField(TEXT("imagery_deghost_v1"),Deghost)&&
           (*Deghost)->TryGetObjectField(TEXT("source"),DgSource)&&(*Deghost)->TryGetObjectField(TEXT("core"),DgCore)&&(*DgSource)->TryGetStringField(TEXT("file"),DgFrom)&&DgFrom==ImagePath&&
           (*DgCore)->TryGetStringField(TEXT("file"),DgFile)&&(*DgCore)->TryGetStringField(TEXT("sha256"),DgHash)) {
            const FString DgPath=FPaths::ProjectDir()/DgFile;uint8 DgDigest[SHA256_DIGEST_LENGTH];
            if(IFileManager::Get().FileSize(*DgPath)<=256ll*1024*1024&&FFileHelper::LoadFileToArray(Bytes,*DgPath)&&SHA256(Bytes.GetData(),Bytes.Num(),DgDigest)&&
               BytesToHex(DgDigest,SHA256_DIGEST_LENGTH).ToLower()==DgHash){UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_IMAGERY_DEGHOST core=%s"),*DgFile);}
            else {Bytes.Reset();UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_IMAGERY_DEGHOST_INVALID %s (showing the original imagery)"),*DgFile);}
        }
        if(!Bytes.IsEmpty()||(IFileManager::Get().FileSize(*FullPath)<=256ll*1024*1024&&FFileHelper::LoadFileToArray(Bytes,*FullPath)))Result.Image=TruthImportImagery(TArrayView64<const uint8>(Bytes.GetData(),Bytes.Num()),TEXT("core"));
        Result.bImageryValid=Result.Image!=nullptr;
    }
    const TSharedPtr<FJsonObject>* Ground=nullptr;
    if(Scene->TryGetObjectField(TEXT("ground_materials"),Ground)) {
        double Version=1;(*Ground)->TryGetNumberField(TEXT("schema_version"),Version);Result.bGravelMask=Version==2;
        Result.MaskPath=(*Ground)->GetStringField(TEXT("mask_file"));
        const FString Path=FPaths::ProjectDir()/Result.MaskPath;
        TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];
        if(IFileManager::Get().FileSize(*Path)<=32ll*1024*1024 && FFileHelper::LoadFileToArray(Bytes,*Path) && SHA256(Bytes.GetData(),Bytes.Num(),Hash) && BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()==(*Ground)->GetStringField(TEXT("mask_sha256"))) {
            Result.Mask=FImageUtils::ImportBufferAsTexture2D(Bytes);
            if(Result.Mask && (Result.Mask->GetSizeX()!=(*Ground)->GetIntegerField(TEXT("mask_width")) || Result.Mask->GetSizeY()!=(*Ground)->GetIntegerField(TEXT("mask_height")))) Result.Mask=nullptr;
        }
        if(Result.Mask) {
            Result.Mask->SRGB=false;Result.Mask->AddressX=TA_Clamp;Result.Mask->AddressY=TA_Clamp;Result.Mask->UpdateResource();
            Result.MaskExtent=(*Ground)->GetObjectField(TEXT("extent_m"));
        } else UE_LOG(LogTemp,Warning,TEXT("Ground material mask unavailable; retaining imagery."));
        Result.Urban=truthurban::Read(*Ground,(*Ground)->GetObjectField(TEXT("extent_m")),(*Ground)->GetIntegerField(TEXT("mask_width")),(*Ground)->GetIntegerField(TEXT("mask_height")));
        if(Result.Urban.Declared&&(!Result.Urban.Valid||!Result.Mask)){Result.Urban.Valid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_PAVING_INVALID core mask/hash/extent/semantics"));}
        const TSharedPtr<FJsonObject>* Natural=nullptr;
        if((*Ground)->TryGetObjectField(TEXT("natural_surfaces"),Natural)) {
            const FString NaturalPath=FPaths::ProjectDir()/(*Natural)->GetStringField(TEXT("mask_file"));TArray<uint8> NaturalBytes;uint8 NaturalHash[SHA256_DIGEST_LENGTH];
            if(IFileManager::Get().FileSize(*NaturalPath)<=32ll*1024*1024 && FFileHelper::LoadFileToArray(NaturalBytes,*NaturalPath) && SHA256(NaturalBytes.GetData(),NaturalBytes.Num(),NaturalHash) && BytesToHex(NaturalHash,SHA256_DIGEST_LENGTH).ToLower()==(*Natural)->GetStringField(TEXT("sha256"))) {
                Result.NaturalMask=FImageUtils::ImportBufferAsTexture2D(NaturalBytes);
                if(Result.NaturalMask && (Result.NaturalMask->GetSizeX()!=(*Natural)->GetIntegerField(TEXT("width")) || Result.NaturalMask->GetSizeY()!=(*Natural)->GetIntegerField(TEXT("height")) || Result.NaturalMask->GetSizeX()!=(*Ground)->GetIntegerField(TEXT("mask_width")) || Result.NaturalMask->GetSizeY()!=(*Ground)->GetIntegerField(TEXT("mask_height"))))Result.NaturalMask=nullptr;
                if(Result.NaturalMask){Result.NaturalMask->SRGB=false;Result.NaturalMask->AddressX=TA_Clamp;Result.NaturalMask->AddressY=TA_Clamp;Result.NaturalMask->UpdateResource();}
            }
            if(!Result.NaturalMask){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_NATURAL_SURFACE_MASK_MISSING"));}
            else {UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_NATURAL_SURFACE_MASK loaded=1"));}
        }
        const TSharedPtr<FJsonObject>* Forest=nullptr;
        if((*Ground)->TryGetObjectField(TEXT("forest_floor"),Forest)&&!FParse::Param(FCommandLine::Get(),TEXT("TTLegacyForestFloor"))) {
            Result.ForestMask=ReadForestFloor(Scene,*Ground,*Forest);
            Result.bForestHabitat=Result.ForestMask&&(*Forest)->GetIntegerField(TEXT("schema_version"))==2;
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOREST_HABITAT enabled=%d"),Result.bForestHabitat);
            Result.bForestValid=Result.ForestMask&&Result.Mask&&(!(*Ground)->HasField(TEXT("natural_surfaces"))||Result.NaturalMask);
            if(!Result.bForestValid)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOREST_FLOOR_INVALID"));
        }
        const TSharedPtr<FJsonObject>* Wet=nullptr;
        if((*Ground)->TryGetObjectField(TEXT("coastal_wetness"),Wet)) {
            const FString WetPath=FPaths::ProjectDir()/(*Wet)->GetStringField(TEXT("mask_file"));TArray<uint8> WetBytes;uint8 WetHash[SHA256_DIGEST_LENGTH];
            if(IFileManager::Get().FileSize(*WetPath)<=32ll*1024*1024 && FFileHelper::LoadFileToArray(WetBytes,*WetPath) && SHA256(WetBytes.GetData(),WetBytes.Num(),WetHash) && BytesToHex(WetHash,SHA256_DIGEST_LENGTH).ToLower()==(*Wet)->GetStringField(TEXT("sha256"))) {
                Result.WetMask=FImageUtils::ImportBufferAsTexture2D(WetBytes);
                if(Result.WetMask && (Result.WetMask->GetSizeX()!=(*Wet)->GetIntegerField(TEXT("width")) || Result.WetMask->GetSizeY()!=(*Wet)->GetIntegerField(TEXT("height"))))Result.WetMask=nullptr;
                if(Result.WetMask){Result.WetMask->SRGB=false;Result.WetMask->AddressX=TA_Clamp;Result.WetMask->AddressY=TA_Clamp;Result.WetMask->UpdateResource();}
            }
            if(!Result.WetMask)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_COASTAL_WETNESS_MASK_MISSING"));
        }
    }
    const TSharedPtr<FJsonObject>* Bathymetry=nullptr;
    if(Result.Mask && Scene->TryGetObjectField(TEXT("terrain_bathymetry"),Bathymetry)) {
        // The already validated layer only contains mapped coastal water with
        // supported source elevations, excluding protected roads/buildings.
        const int32 W=Terrain->GetIntegerField(TEXT("width")),H=Terrain->GetIntegerField(TEXT("height"));
        TArray<uint8> Coverage;Coverage.Init(0,W*H);
        const auto& Overrides=(*Bathymetry)->GetArrayField(TEXT("vertex_overrides"));
        for(const auto& Pair:Overrides)Coverage[int32(Pair->AsArray()[0]->AsNumber())]=255;
        if(!Overrides.IsEmpty()) {
            Result.SeabedMask=UTexture2D::CreateTransient(W,H,PF_G8,NAME_None,TConstArrayView64<uint8>(Coverage.GetData(),Coverage.Num()));
            if(Result.SeabedMask) {
                Result.SeabedMask->SRGB=false;Result.SeabedMask->Filter=TF_Bilinear;Result.SeabedMask->AddressX=TA_Clamp;Result.SeabedMask->AddressY=TA_Clamp;Result.SeabedMask->UpdateResource();
                // Source values are at terrain vertices, so extend texture
                // bounds by half a grid step to align pixel centres exactly.
                Result.SeabedExtent=MakeShared<FJsonObject>();
                const double DX=(Terrain->GetNumberField(TEXT("east_m"))-Terrain->GetNumberField(TEXT("west_m")))/(W-1);
                const double DY=(Terrain->GetNumberField(TEXT("north_m"))-Terrain->GetNumberField(TEXT("south_m")))/(H-1);
                Result.SeabedExtent->SetNumberField(TEXT("west_m"),Terrain->GetNumberField(TEXT("west_m"))-DX/2);
                Result.SeabedExtent->SetNumberField(TEXT("east_m"),Terrain->GetNumberField(TEXT("east_m"))+DX/2);
                Result.SeabedExtent->SetNumberField(TEXT("south_m"),Terrain->GetNumberField(TEXT("south_m"))-DY/2);
                Result.SeabedExtent->SetNumberField(TEXT("north_m"),Terrain->GetNumberField(TEXT("north_m"))+DY/2);
                UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SEABED_MATERIAL supported_vertices=%d mask_bytes=%d inferred=1"),Overrides.Num(),Coverage.Num());
            } else UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SEABED_MASK_FAILED"));
        }
    }
    return Result;
}
template<class TextureSetter,class VectorSetter>
void SetGroundParameters(const FGroundTextures& Ground,TextureSetter SetTexture,VectorSetter SetVector) {
    SetTexture(TEXT("TerrainTexture"),Ground.Image);
    auto SetExtent=[&](const TCHAR* Prefix,const TSharedPtr<FJsonObject>& E) {
        SetVector(FName(FString(Prefix)+TEXT("Origin")),FLinearColor(E->GetNumberField(TEXT("west_m"))*100,-E->GetNumberField(TEXT("north_m"))*100,0,0));
        SetVector(FName(FString(Prefix)+TEXT("Size")),FLinearColor((E->GetNumberField(TEXT("east_m"))-E->GetNumberField(TEXT("west_m")))*100,(E->GetNumberField(TEXT("north_m"))-E->GetNumberField(TEXT("south_m")))*100,1,1));
    };
    SetExtent(TEXT("Image"),Ground.ImageExtent);
    if(Ground.Mask) {SetTexture(TEXT("SurfaceMask"),Ground.Mask);SetExtent(TEXT("Mask"),Ground.MaskExtent);}
    if(Ground.WetMask)SetTexture(TEXT("CoastalWetMask"),Ground.WetMask);
    if(Ground.NaturalMask)SetTexture(TEXT("NaturalSurfaceMask"),Ground.NaturalMask);
    if(Ground.ForestMask)SetTexture(TEXT("ForestFloorMask"),Ground.ForestMask);
    if(Ground.SeabedMask){SetTexture(TEXT("SeabedMask"),Ground.SeabedMask);SetExtent(TEXT("Seabed"),Ground.SeabedExtent);}
}
}

double ATruthSimulation::TerrainHeight(double EastCm,double SouthCm) const {
    if(!TerrainData) return 0;
    const int32 Width=TerrainData->GetIntegerField(TEXT("width")),Height=TerrainData->GetIntegerField(TEXT("height"));
    const double West=TerrainData->GetNumberField(TEXT("west_m")),East=TerrainData->GetNumberField(TEXT("east_m"));
    const double North=TerrainData->GetNumberField(TEXT("north_m")),South=TerrainData->GetNumberField(TEXT("south_m"));
    const double U=FMath::Clamp((EastCm/100-West)/(East-West),0.,1.)*(Width-1);
    const double V=FMath::Clamp((North+SouthCm/100)/(North-South),0.,1.)*(Height-1);
    const int32 X=FMath::Min(FMath::FloorToInt(U),Width-2),Y=FMath::Min(FMath::FloorToInt(V),Height-2);
    const auto& Z=TerrainData->GetArrayField(TEXT("heights_m"));
    const double A=FMath::Lerp(Z[Y*Width+X]->AsNumber(),Z[Y*Width+X+1]->AsNumber(),U-X);
    const double B=FMath::Lerp(Z[(Y+1)*Width+X]->AsNumber(),Z[(Y+1)*Width+X+1]->AsNumber(),U-X);
    return FMath::Lerp(A,B,V-Y)*100;
}

void ATruthSimulation::BuildTerrain() {
    RuntimeGroundMaterial=nullptr;GroundClassManifest.Reset();NativeGroundLandscape=nullptr;LastGroundWaterZ=MAX_flt;UrbanPavingBindings.Empty();
    bGroundSurfaceAwareMacro=false;
    bForestFloorActive=false;
    bNativeTerrainActive=false;
    truthinland3::Reset();
    bool AppearanceValid=true;auto* Appearance=UTruthGroundRoleCoverage::Create(this,LoadedScene,AppearanceValid);
    if(!AppearanceValid){bSurroundingsValid=false;SetStatus(TEXT("Prepared ground appearance does not match its retained masks, physical parent or path. Reprepare this optional layer."));UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_ROLES_INVALID"));return;}
    if(Appearance)SceneComponents.Add(Appearance);
    const auto Ground=ReadGroundTextures(LoadedScene,TerrainData);
    bSurroundingsValid=BuildLakeWetness()&&bSurroundingsValid;
    if(LoadedScene->HasField(TEXT("lake_wetness"))&&(!Ground.Image||!Ground.Mask||
        (LoadedScene->GetObjectField(TEXT("ground_materials"))->HasField(TEXT("natural_surfaces"))&&!Ground.NaturalMask))){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WETNESS_INVALID ground evidence"));}
    bSurroundingsValid=Ground.bForestValid&&Ground.bImageryValid&&Ground.Urban.Valid&&bSurroundingsValid;
    const TSharedPtr<FJsonObject>* ShoreLayer=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("shore_outcrops"),ShoreLayer)&&!(*ShoreLayer)->GetArrayField(TEXT("instances")).IsEmpty()&&(!Ground.Image||!Ground.Mask||!Ground.NaturalMask)) {
        bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SHORE_EVIDENCE_INVALID"));
    }
    GroundImageryTexture=Ground.Image;
    bool bHasNativeTerrain=false;
    TMap<int32,TSharedPtr<FJsonObject>> ShoreCuts;
    const TSharedPtr<FJsonObject> *Marine=nullptr,*Cuts=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("water_surfaces"),Marine)&&(*Marine)->TryGetObjectField(TEXT("terrain_shore_cuts"),Cuts))
        for(const auto& Row:(*Cuts)->GetArrayField(TEXT("cuts"))){const auto Cut=Row->AsObject();ShoreCuts.Add(Cut->GetIntegerField(TEXT("quad")),Cut);}
    const FName CoastTag=TruthCoastalTag(LoadedScene);
    for(TActorIterator<AActor> It(GetWorld());It;++It) if(It->ActorHasTag(TEXT("TruthTracksNativeWater"))) {const bool Match=It->ActorHasTag(FName(*SceneName)) && (CoastTag.IsNone() || It->ActorHasTag(CoastTag)); It->SetActorHiddenInGame(!Match);It->SetActorEnableCollision(Match);}
    const FName HeightTag=TerrainData?TruthTerrainTag(TerrainData):NAME_None;
    for(TActorIterator<AActor> It(GetWorld());It;++It) if(It->ActorHasTag(TEXT("TruthTracksNativeTerrain"))) {
        const auto* LOD=CastField<FIntProperty>(It->GetClass()->FindPropertyByName(TEXT("MaxLODLevel")));
        const bool GradedMatch=It->ActorHasTag(HeightTag) && LOD && LOD->GetPropertyValue_InContainer(*It)==0;
        const FName InlandTag=TruthInlandTerrainTag(LoadedScene);
        const bool InlandMatch=InlandTag.IsNone()? !It->Tags.ContainsByPredicate([](FName Tag){return Tag.ToString().StartsWith(TEXT("TruthInlandHoles_"));}):It->ActorHasTag(InlandTag);
        bool WetCompatible=!bLakeWetFilm;
        if(bLakeWetFilm)if(auto* Landscape=Cast<ALandscapeProxy>(*It)){float Version=0;auto* Material=Landscape->GetLandscapeMaterial();WetCompatible=Material&&Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("WetFilmVersion")),Version)&&Version==1;}
        bool UrbanCompatible=!Ground.Urban.Declared;
        if(Ground.Urban.Declared)if(auto* Landscape=Cast<ALandscapeProxy>(*It)){
            auto* Expected=GroundAlbedoState&&GroundAlbedoState->V2?GroundAlbedoState->Material(bLakeWetFilm?TEXT("wet"):TEXT("core"),true):truthurban::Material(bLakeWetFilm?TEXT("wet"):TEXT("core"));auto* Actual=Landscape->GetLandscapeMaterial();float Version=0;
            UrbanCompatible=Ground.Urban.Valid&&Expected&&Actual&&Actual->GetMaterial()==Expected->GetMaterial()&&Actual->GetScalarParameterValue(FMaterialParameterInfo(TEXT("UrbanPavingVersion")),Version)&&Version==1;
        }
        if(It->ActorHasTag(FName(*SceneName))&&!UrbanCompatible)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_URBAN_NATIVE_RUNTIME_FALLBACK legacy_or_invalid_parent"));
        bool AppearanceCompatible=true;
        if(GroundAlbedoState&&GroundAlbedoState->V2) {
            auto* Landscape=Cast<ALandscapeProxy>(*It);auto* Expected=GroundAlbedoState->Material(bLakeWetFilm?TEXT("wet"):TEXT("core"),Ground.Urban.Declared);auto* Actual=Landscape?Landscape->GetLandscapeMaterial():nullptr;
            AppearanceCompatible=GroundAlbedoState->WantsNative()&&Expected&&Actual&&Actual->GetMaterial()==Expected->GetMaterial();
        }
        const bool Match=AppearanceCompatible&&UrbanCompatible&&ShoreCuts.IsEmpty() && It->ActorHasTag(FName(*SceneName)) && (!LoadedScene->HasField(TEXT("terrain_grading")) || GradedMatch) && InlandMatch && WetCompatible &&
            (!LoadedScene->HasField(TEXT("inland_bathymetry")) || It->ActorHasTag(HeightTag));
        if(It->ActorHasTag(FName(*SceneName))&&!WetCompatible)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WET_TERRAIN_RUNTIME_FALLBACK"));
        It->SetActorHiddenInGame(!Match);It->SetActorEnableCollision(Match);bHasNativeTerrain|=Match;
        if(Match)NativeGroundLandscape=Cast<ALandscapeProxy>(*It);
        if(Match && Ground.Image) if(auto* Landscape=Cast<ALandscapeProxy>(*It)) {
            NativeGroundLandscape=Landscape;
            const TSharedPtr<FJsonObject>* Outcrops=nullptr;const TSharedPtr<FJsonObject>* Deadwood=nullptr;
            const bool PinOutcrops=(LoadedScene->TryGetObjectField(TEXT("outcrops"),Outcrops)&&!(*Outcrops)->GetArrayField(TEXT("instances")).IsEmpty())||
                (LoadedScene->TryGetObjectField(TEXT("shore_outcrops"),Outcrops)&&!(*Outcrops)->GetArrayField(TEXT("instances")).IsEmpty());
            const bool PinDeadwood=LoadedScene->TryGetObjectField(TEXT("deadwood"),Deadwood)&&!(*Deadwood)->GetArrayField(TEXT("instances")).IsEmpty();
            for(ULandscapeComponent* Component:Landscape->LandscapeComponents)Component->SetForcedLOD((PinOutcrops||PinDeadwood||LoadedScene->HasField(TEXT("inland_bathymetry")))?0:-1);
            if(PinDeadwood)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_DEADWOOD_TERRAIN native_lod=0"));
            if(PinOutcrops)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_OUTCROP_TERRAIN native_lod=0"));
            // Keep authored Landscape geometry while binding the currently
            // loaded GPS pack's imagery/mask, not stale editor-time defaults.
            if(!Landscape->bUseDynamicMaterialInstance) {
                Landscape->bUseDynamicMaterialInstance=true;
                for(ULandscapeComponent* Component:Landscape->LandscapeComponents) Component->ReregisterComponent();
            }
            // SetForcedLOD invalidates lighting and reregisters components,
            // replacing dynamic MIDs. Finish the reversible native footway
            // lease before binding ground, paving and appearance parameters.
            const TSharedPtr<FJsonObject>* Footways=nullptr;FString FootwayMode;
            if(LoadedScene->TryGetObjectField(TEXT("pedestrian_surfaces"),Footways)&&(*Footways)->TryGetStringField(TEXT("terrain_mode"),FootwayMode)&&FootwayMode==TEXT("native")) {
                auto* FootwayLease=NewObject<UTruthFootwayLandscapeLease>(this);FootwayLease->RegisterComponent();SceneComponents.Add(FootwayLease);
                if(!FootwayLease->Acquire(Cast<ALandscape>(Landscape))) {
                    SceneComponents.Remove(FootwayLease);FootwayLease->DestroyComponent();bSurroundingsValid=false;
                    SetStatus(TEXT("Cannot hold the actual native terrain at the prepared pedestrian support LOD. Reprepare this optional layer for the selected terrain."));
                    UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOOTWAY_LOD_ACQUIRE_FAILED phase=before_material_binding"));return;
                }
                UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOOTWAY_LOD_ACQUIRE phase=before_material_binding components=%d"),Landscape->LandscapeComponents.Num());
            }
            SetGroundParameters(Ground,
                [Landscape](FName Name,UTexture* Texture){Landscape->SetLandscapeMaterialTextureParameterValue(Name,Texture);},
                [Landscape](FName Name,FLinearColor Value){Landscape->SetLandscapeMaterialVectorParameterValue(Name,Value);});
            Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("DetailFarCm"),Ground.Mask?15000.f:0.f);
            float MacroParameter=0;auto* LandscapeMaterial=Landscape->GetLandscapeMaterial();
            bGroundSurfaceAwareMacro=LandscapeMaterial&&LandscapeMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("SurfaceAwareMacroEnabled")),MacroParameter)&&!FParse::Param(FCommandLine::Get(),TEXT("TTLegacyGroundMacro"));
            Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("SurfaceAwareMacroEnabled"),bGroundSurfaceAwareMacro?1.f:0.f);
            bForestFloorActive=Ground.ForestMask&&LandscapeMaterial&&LandscapeMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ForestFloorEnabled")),MacroParameter);
            Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("ForestFloorEnabled"),bForestFloorActive?1.f:0.f);
            Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("ForestHabitatEnabled"),Ground.bForestHabitat?1.f:0.f);
            if(Ground.bForestHabitat&&!LandscapeMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ForestHabitatEnabled")),MacroParameter)){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOREST_FLOOR_INVALID habitat material unavailable"));}
            Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("GravelMaskEnabled"),Ground.bGravelMask?1.f:0.f);
            Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("NaturalSurfacesEnabled"),Ground.NaturalMask?1.f:0.f);
            Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("CoastalWetnessEnabled"),Ground.WetMask?1.f:0.f);
            Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("SeabedEnabled"),Ground.SeabedMask?1.f:0.f);
            ApplyNativeLakeWetness(Landscape);
            if(Ground.Urban.Declared){
                int32 Bindings=0;
                for(int32 I=0;I<Landscape->LandscapeComponents.Num();++I){ULandscapeComponent* C=Landscape->LandscapeComponents[I];
                    for(int32 J=0;J<C->MaterialInstancesDynamic.Num();++J){truthurban::Binding Binding;
                        if(!truthurban::Bind(C->MaterialInstancesDynamic[J],Ground.Urban,FString::Printf(TEXT("core_native_component_%d_material_%d"),I,J),Binding)){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_PAVING_INVALID native binding"));}
                        else{UrbanPavingBindings.Add(MoveTemp(Binding));++Bindings;}
                    }
                }
                if(!Bindings)bSurroundingsValid=false;
            }else{float UrbanVersion=0;if(LandscapeMaterial&&LandscapeMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("UrbanPavingVersion")),UrbanVersion))Landscape->SetLandscapeMaterialScalarParameterValue(TEXT("UrbanPavingEnabled"),0);}

            if(Appearance){int32 Count=0;for(int32 I=0;I<Landscape->LandscapeComponents.Num();++I){auto* C=Landscape->LandscapeComponents[I].Get();for(int32 J=0;J<C->MaterialInstancesDynamic.Num();++J){if(!Appearance->Bind(C->MaterialInstancesDynamic[J],false,FString::Printf(TEXT("core_native_%d_%d"),I,J)))bSurroundingsValid=false;else ++Count;}}if(!Count)bSurroundingsValid=false;}
            if(GroundAlbedoState&&GroundAlbedoState->V2&&!GroundAlbedoState->BindNative(Landscape)){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_APPEARANCE_NATIVE_BIND_FAILED"));}
            if(bLakeWetFilm){float Version=0;if(!LandscapeMaterial||!LandscapeMaterial->GetScalarParameterValue(FMaterialParameterInfo(TEXT("WetFilmVersion")),Version)||Version!=1){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WETNESS_INVALID native material"));}}
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PBR_GROUND native mask=%s"),*Ground.MaskPath);
        }
    }
    if(LoadedScene->HasField(TEXT("terrain_grading"))) UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GRADED_TERRAIN native=%d tag=%s"),bHasNativeTerrain,*HeightTag.ToString());
    bNativeTerrainActive=bHasNativeTerrain;
    if(GroundAlbedoState&&!GroundAlbedoState->ModeMatches(bHasNativeTerrain)){bSurroundingsValid=false;SetStatus(GroundAlbedoState->V2?TEXT("Prepared ground appearance uses a different terrain mode or native material parent. Reprepare this optional appearance for the selected terrain/map."):TEXT("Natural ground shading currently requires runtime terrain."));UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_APPEARANCE_TERRAIN_MISMATCH native=%d version2=%d"),bHasNativeTerrain,GroundAlbedoState->V2);return;}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_TERRAIN_MODE mode=%s"),bNativeTerrainActive?TEXT("native"):TEXT("runtime"));
    if(bHasNativeTerrain) {
        if(Ground.ForestMask&&!bForestFloorActive){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOREST_FLOOR_INVALID material unavailable"));}
        return;
    }
    if(!TerrainData) { Box(FVector(0,0,-150),FVector(RadiusM*240,RadiusM*240,300),FLinearColor(.16,.22,.09)); return; }
    const int32 Width=TerrainData->GetIntegerField(TEXT("width")),Height=TerrainData->GetIntegerField(TEXT("height"));
    const double West=TerrainData->GetNumberField(TEXT("west_m")),East=TerrainData->GetNumberField(TEXT("east_m"));
    const double North=TerrainData->GetNumberField(TEXT("north_m")),South=TerrainData->GetNumberField(TEXT("south_m"));
    const auto& Z=TerrainData->GetArrayField(TEXT("heights_m"));
    TArray<FVector> V,N; TArray<FVector2D> UV; TArray<int32> Tri; TArray<FLinearColor> Colors; TArray<FProcMeshTangent> Tangents;
    TBitArray<> WaterQuads(false,(Width-1)*(Height-1));
    const TSharedPtr<FJsonObject> *Water=nullptr,*Exclusions=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("water_surfaces"),Water) && (*Water)->TryGetObjectField(TEXT("terrain_quad_exclusions"),Exclusions)) {
        for(const auto& Run:(*Exclusions)->GetArrayField(TEXT("runs"))) {
            const auto& Pair=Run->AsArray();const int32 Start=int32(Pair[0]->AsNumber()),Count=int32(Pair[1]->AsNumber());
            for(int32 I=Start;I<Start+Count;++I) WaterQuads[I]=true;
        }
    }
    const TSharedPtr<FJsonObject>* Bathymetry=nullptr;
    if(LoadedScene->TryGetObjectField(TEXT("terrain_bathymetry"),Bathymetry)) {
        TBitArray<> Covered(false,Width*Height);
        for(const auto& Pair:(*Bathymetry)->GetArrayField(TEXT("vertex_overrides")))Covered[int32(Pair->AsArray()[0]->AsNumber())]=true;
        for(int32 Y=0;Y<Height-1;++Y)for(int32 X=0;X<Width-1;++X){const int32 I=Y*Width+X;if(Covered[I]&&Covered[I+1]&&Covered[I+Width]&&Covered[I+Width+1]){WaterQuads[Y*(Width-1)+X]=false;ShoreCuts.Remove(Y*(Width-1)+X);}}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_BATHYMETRY runtime vertices=%d"),(*Bathymetry)->GetArrayField(TEXT("vertex_overrides")).Num());
    }
    TBitArray<> Holes(false,Width*Height);
    if(LoadedScene->HasField(TEXT("inland_water"))) {
        Holes=TruthInlandHoleNodes(LoadedScene);int32 Count=0;
        for(int32 Y=0;Y<Height-1;++Y)for(int32 X=0;X<Width-1;++X){const int32 I=Y*Width+X;if(Holes[I]&&Holes[I+1]&&Holes[I+Width]&&Holes[I+Width+1]){WaterQuads[Y*(Width-1)+X]=true;++Count;}}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_TERRAIN runtime excluded_quads=%d"),Count);
    }
    const TSharedPtr<FJsonObject>* ImageExtent=nullptr;
    const bool bImageExtent=TerrainData->TryGetObjectField(TEXT("imagery_extent_m"),ImageExtent);
    // Inland water v3: quads at mapped shores are replaced by shaped bank sub-grids (tools/prepare_inland_water_v3.py).
    if(LoadedScene->HasField(TEXT("inland_water_v3")))truthinland3::Load(LoadedScene,TerrainData);
    for(int32 Y=0;Y<Height;++Y) for(int32 X=0;X<Width;++X) {
        const double U=double(X)/(Width-1),T=double(Y)/(Height-1);
        V.Add(FVector(FMath::Lerp(West,East,U)*100,-FMath::Lerp(North,South,T)*100,Z[Y*Width+X]->AsNumber()*100));
        if(bImageExtent) {const auto E=*ImageExtent;UV.Add(FVector2D((V.Last().X/100-E->GetNumberField(TEXT("west_m")))/(E->GetNumberField(TEXT("east_m"))-E->GetNumberField(TEXT("west_m"))),(V.Last().Y/100+E->GetNumberField(TEXT("north_m")))/(E->GetNumberField(TEXT("north_m"))-E->GetNumberField(TEXT("south_m")))));}
        else UV.Add(FVector2D(U,T));
        if(X<Width-1 && Y<Height-1 && !WaterQuads[Y*(Width-1)+X] && !ShoreCuts.Contains(Y*(Width-1)+X) && !truthinland3::IsPatched(Y*(Width-1)+X)) { int32 A=Y*Width+X; Tri.Append({A,A+Width,A+1,A+1,A+Width,A+Width+1}); }
    }
    // This is a regular height field. Derive its basis directly in O(vertices);
    // the generic overlapping-vertex tangent search becomes prohibitively slow
    // for source-resolution million-vertex DEMs loaded through the location UI.
    N.Reserve(V.Num());Tangents.Reserve(V.Num());
    for(int32 Y=0;Y<Height;++Y) for(int32 X=0;X<Width;++X) {
        const FVector DX=V[Y*Width+FMath::Min(X+1,Width-1)]-V[Y*Width+FMath::Max(X-1,0)];
        const FVector DY=V[FMath::Min(Y+1,Height-1)*Width+X]-V[FMath::Max(Y-1,0)*Width+X];
        N.Add(FVector::CrossProduct(DX,DY).GetSafeNormal());
        Tangents.Add(FProcMeshTangent(DX.GetSafeNormal(),false));
    }
    // Sparse coast vertices interpolate the existing triangle, never a different
    // bilinear surface or fabricated shoreline height. Complete measured
    // bathymetry cells above retain their ordinary underwater terrain.
    TArray<int32> CutQuads;ShoreCuts.GetKeys(CutQuads);CutQuads.Sort();int32 CutVertices=0;
    for(int32 Quad:CutQuads){
        const auto Cut=ShoreCuts[Quad];const int32 A=(Quad/(Width-1))*Width+Quad%(Width-1),Offset=V.Num();
        for(const auto& Point:Cut->GetArrayField(TEXT("uv"))){
            const auto& XY=Point->AsArray();const double U=XY[0]->AsNumber(),T=XY[1]->AsNumber();
            const int32 I=U+T<=1?A:A+1,J=U+T<=1?A+1:A+Width,K=U+T<=1?A+Width:A+Width+1;
            const double WI=U+T<=1?1-U-T:1-T,WJ=U+T<=1?U:1-U,WK=U+T<=1?T:U+T-1;
            const FVector Position=V[I]*WI+V[J]*WJ+V[K]*WK,Normal=(N[I]*WI+N[J]*WJ+N[K]*WK).GetSafeNormal();
            const FVector Tangent=(Tangents[I].TangentX*WI+Tangents[J].TangentX*WJ+Tangents[K].TangentX*WK).GetSafeNormal();
            const FVector2D TexCoord=UV[I]*WI+UV[J]*WJ+UV[K]*WK;
            const bool Hole=(double(Holes[I])*WI+double(Holes[J])*WJ+double(Holes[K])*WK)>=.5;
            V.Add(Position);N.Add(Normal);UV.Add(TexCoord);Tangents.Add(FProcMeshTangent(Tangent,false));Holes.Add(Hole);++CutVertices;
        }
        for(const auto& Index:Cut->GetArrayField(TEXT("triangles")))Tri.Add(Offset+int32(Index->AsNumber()));
    }
    if(!CutQuads.IsEmpty())UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_COASTAL_EXACT_CUTS quads=%d vertices=%d"),CutQuads.Num(),CutVertices);
    truthinland3::Append(TerrainData,V,N,UV,Tangents,Tri,Holes);
    // Native Landscape interpolates its visibility mask across boundary cells.
    // Trim runtime faces at the same halfway crossing instead of exposing full
    // square cells at the shoreline. Heights/UVs/normals remain interpolations
    // of the existing terrain, and no lakebed is invented.
    if(LoadedScene->HasField(TEXT("inland_water"))) {
        TMap<uint64,int32> Crossings;TArray<int32> Clipped;Clipped.Reserve(Tri.Num());
        auto Crossing=[&](int32 A,int32 B){
            const uint64 Key=(uint64(FMath::Min(A,B))<<32)|uint32(FMath::Max(A,B));
            if(const int32* Existing=Crossings.Find(Key))return *Existing;
            const int32 Index=V.Num();const FVector Position=(V[A]+V[B])*.5,Normal=(N[A]+N[B]).GetSafeNormal();
            const FVector Tangent=(Tangents[A].TangentX+Tangents[B].TangentX).GetSafeNormal();const FVector2D TexCoord=(UV[A]+UV[B])*.5;
            V.Add(Position);N.Add(Normal);UV.Add(TexCoord);Tangents.Add(FProcMeshTangent(Tangent,false));Crossings.Add(Key,Index);return Index;
        };
        for(int32 Face=0;Face<Tri.Num();Face+=3){
            const int32 A=Tri[Face],B=Tri[Face+1],C=Tri[Face+2];
            if(!Holes[A]&&!Holes[B]&&!Holes[C]){Clipped.Append({A,B,C});continue;}
            if(Holes[A]&&Holes[B]&&Holes[C])continue;
            int32 Polygon[4],Count=0;
            for(int32 Corner=0;Corner<3;++Corner){const int32 Start=Tri[Face+Corner],End=Tri[Face+(Corner+1)%3];
                if(!Holes[Start])Polygon[Count++]=Start;
                if(Holes[Start]!=Holes[End])Polygon[Count++]=Crossing(Start,End);
            }
            for(int32 I=1;I+1<Count;++I)Clipped.Append({Polygon[0],Polygon[I],Polygon[I+1]});
        }
        Tri=MoveTemp(Clipped);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INLAND_SHORE runtime crossing_vertices=%d"),Crossings.Num());
    }
    // Smaller caster bounds avoid non-Nanite VSM marking-queue overflow in
    // ground views. Partitioning preserves the original triangles and UVs.
    double TerrainCellM=32;
    if(bVisualTest)FParse::Value(FCommandLine::Get(),TEXT("TTTerrainCellM="),TerrainCellM);
    const auto Meshes=TruthPartitionMesh(this,RootComponent,V,Tri,N,UV,Tangents,true,FMath::Clamp(TerrainCellM,8.,64.)*100);
    for(auto* Mesh:Meshes)SceneComponents.Add(Mesh);
    if(LoadedScene->HasField(TEXT("coastal_surface")))UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_COASTAL_TERRAIN vertices=%d triangles=%d excluded_quads=%d"),V.Num(),Tri.Num()/3,(Width-1)*(Height-1)-Tri.Num()/6);
    UMaterialInterface* Material=nullptr;
    // GroundClassV3 is opt-in per scene. It renders the terrain meshes; the legacy MID below is still
    // built so dependent systems (outcrop/shore materials, water level, wetness) keep their parameters.
    UMaterialInstanceDynamic* ClassRender=nullptr;
    const truthgroundclass::State Classes=truthgroundclass::Read(LoadedScene);
    if(Classes.Declared&&!Classes.Valid)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_INVALID scene declaration/rasters/textures"));
    if(Classes.Valid&&Ground.Image) {
        if(UMaterialInterface* Template=truthgroundclass::Material()) {
            auto* Dynamic=UMaterialInstanceDynamic::Create(Template,this);
            SetGroundParameters(Ground,
                [Dynamic](FName Name,UTexture* Texture){Dynamic->SetTextureParameterValue(Name,Texture);},
                [Dynamic](FName Name,FLinearColor Value){Dynamic->SetVectorParameterValue(Name,Value);});
            if(truthgroundclass::Bind(Dynamic,Classes)){ClassRender=Dynamic;GroundClassMaterial=Dynamic;GroundClassManifest=truthgroundclass::Manifest(Classes);
                Dynamic->SetScalarParameterValue(TEXT("FFDayOfYear"),float(EnvironmentUtc.GetDayOfYear()));} // forest floor v1 litter season
            else UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_BIND_FAILED"));
        } else UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_MATERIAL_MISSING"));
    }
    if(Ground.Image) {
        auto* Template=GroundAlbedoState&&GroundAlbedoState->Declared?GroundAlbedoState->Material(bLakeWetFilm?TEXT("wet"):TEXT("core"),Ground.Urban.Declared):Ground.Urban.Declared?truthurban::Material(bLakeWetFilm?TEXT("wet"):TEXT("core")):LoadObject<UMaterialInterface>(nullptr,bLakeWetFilm?TEXT("/Game/Materials/M_WetGround.M_WetGround"):Ground.Mask?TEXT("/Game/Materials/M_GroundSurface.M_GroundSurface"):TEXT("/Game/Materials/M_RuntimeTerrain.M_RuntimeTerrain"));
        if(Template) {
            auto* Dynamic=UMaterialInstanceDynamic::Create(Template,this);Material=Dynamic;RuntimeGroundMaterial=Dynamic;
            float MacroParameter=0;bGroundSurfaceAwareMacro=Template->GetScalarParameterValue(FMaterialParameterInfo(TEXT("SurfaceAwareMacroEnabled")),MacroParameter)&&!FParse::Param(FCommandLine::Get(),TEXT("TTLegacyGroundMacro"));
            Dynamic->SetScalarParameterValue(TEXT("SurfaceAwareMacroEnabled"),bGroundSurfaceAwareMacro?1.f:0.f);
            bForestFloorActive=Ground.ForestMask&&Template->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ForestFloorEnabled")),MacroParameter);
            Dynamic->SetScalarParameterValue(TEXT("ForestFloorEnabled"),bForestFloorActive?1.f:0.f);
            Dynamic->SetScalarParameterValue(TEXT("ForestHabitatEnabled"),Ground.bForestHabitat?1.f:0.f);
            if(Ground.bForestHabitat&&!Template->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ForestHabitatEnabled")),MacroParameter)){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOREST_FLOOR_INVALID habitat material unavailable"));}
            SetGroundParameters(Ground,
                [Dynamic](FName Name,UTexture* Texture){Dynamic->SetTextureParameterValue(Name,Texture);},
                [Dynamic](FName Name,FLinearColor Value){Dynamic->SetVectorParameterValue(Name,Value);});
            Dynamic->SetScalarParameterValue(TEXT("GravelMaskEnabled"),Ground.bGravelMask?1.f:0.f);
            Dynamic->SetScalarParameterValue(TEXT("NaturalSurfacesEnabled"),Ground.NaturalMask?1.f:0.f);
            Dynamic->SetScalarParameterValue(TEXT("CoastalWetnessEnabled"),Ground.WetMask?1.f:0.f);
            Dynamic->SetScalarParameterValue(TEXT("SeabedEnabled"),Ground.SeabedMask?1.f:0.f);
            ApplyLakeWetness(Dynamic);
            if(GroundAlbedoState&&!GroundAlbedoState->Bind(Dynamic,TEXT("core_runtime"))){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_ALBEDO_BIND_FAILED core"));}
            if(Ground.Urban.Declared){truthurban::Binding Binding;if(!truthurban::Bind(Dynamic,Ground.Urban,TEXT("core_runtime"),Binding)){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_PAVING_INVALID runtime binding"));}else UrbanPavingBindings.Add(MoveTemp(Binding));}
            if(Appearance&&!Appearance->Bind(Dynamic,false,TEXT("core_runtime"))){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_ROLES_BIND_FAILED core"));}
            if(Ground.Mask) UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_PBR_GROUND runtime mask=%s"),*Ground.MaskPath);
        }
    }
    if(GroundAlbedoState&&GroundAlbedoState->Declared&&!RuntimeGroundMaterial){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_ALBEDO_PARENT_MISSING"));}
    if(Ground.Urban.Declared&&!Material){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_URBAN_PAVING_INVALID material unavailable"));}
    if(!Material) {if(bLakeWetFilm){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LAKE_WETNESS_INVALID runtime material"));}auto* Fallback=UMaterialInstanceDynamic::Create(BaseMaterial,this); Fallback->SetVectorParameterValue(TEXT("BaseColor"),FLinearColor(.18,.23,.10)); Material=Fallback; }
    for(auto* Mesh:Meshes)Mesh->SetMaterial(0,ClassRender?ClassRender:Material);
    if(Ground.ForestMask&&!bForestFloorActive){bSurroundingsValid=false;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOREST_FLOOR_INVALID material unavailable"));}
}
