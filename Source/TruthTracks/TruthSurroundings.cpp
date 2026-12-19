#include "TruthSimulation.h"
#include "TruthGroundAppearance.h"
#include "TruthGroundRoleCoverage.h"
#include "TruthGroundClass.h"
#include "TruthImageryTexture.h"
#include "ContextMesh.h"
#include "TruthMeshPartition.h"
#include "TruthWaterV2.h"
#include "ImageUtils.h"
#include "Engine/Texture2D.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
bool ReadContextFile(const FString& Relative,const FString& Hash,TArray<uint8>& Bytes) {
    FString Directory=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/surroundings/"));FPaths::MakeStandardFilename(Directory);
    FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Relative);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);
    if(!Directory.EndsWith(TEXT("/")))Directory+=TEXT("/");
    const int64 Size=IFileManager::Get().FileSize(*Path);
    if(!Path.StartsWith(Directory)||Size<0||Size>48ll*1024*1024||Hash.Len()!=64||!FFileHelper::LoadFileToArray(Bytes,*Path))return false;
    uint8 Digest[SHA256_DIGEST_LENGTH];
    return SHA256(Bytes.GetData(),Bytes.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash;
}
// imagery_deghost_v1.rings (tools/imagery_deghost_v1.py --rings): cleaned copy of a surroundings image, used only while bound to the
// exact source file + sha256 just read; sha256-checked under data/rasters/imagery_deghost_v1/. TT_IMAGERY_DEGHOST=0 disables.
void DeghostRing(const TSharedPtr<FJsonObject>& Scene,const FString& SourcePath,const FString& SourceHash,TArray<uint8>& Bytes) {
    const TSharedPtr<FJsonObject> *Key=nullptr,*Rings=nullptr;
    if(FPlatformMisc::GetEnvironmentVariable(TEXT("TT_IMAGERY_DEGHOST"))==TEXT("0")||!Scene||!Scene->TryGetObjectField(TEXT("imagery_deghost_v1"),Key)||!(*Key)->TryGetObjectField(TEXT("rings"),Rings))return;
    for(const auto& Pair:(*Rings)->Values) {
        const TSharedPtr<FJsonObject>* Ring=nullptr;const TSharedPtr<FJsonObject>* Source=nullptr;FString From,FromHash,File,Hash;
        if(!Pair.Value->TryGetObject(Ring)||!(*Ring)->TryGetObjectField(TEXT("source"),Source)||!(*Source)->TryGetStringField(TEXT("file"),From)||!(*Source)->TryGetStringField(TEXT("sha256"),FromHash)||
           From!=SourcePath||FromHash!=SourceHash||!(*Ring)->TryGetStringField(TEXT("file"),File)||!(*Ring)->TryGetStringField(TEXT("sha256"),Hash))continue;
        FString Directory=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/rasters/imagery_deghost_v1/"));FPaths::MakeStandardFilename(Directory);
        FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/File);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);
        if(!Directory.EndsWith(TEXT("/")))Directory+=TEXT("/");
        TArray<uint8> Clean;uint8 Digest[SHA256_DIGEST_LENGTH];const int64 Size=IFileManager::Get().FileSize(*Path);
        if(Path.StartsWith(Directory)&&Size>0&&Size<=64ll*1024*1024&&FFileHelper::LoadFileToArray(Clean,*Path)&&SHA256(Clean.GetData(),Clean.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash)
            {Bytes=MoveTemp(Clean);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_IMAGERY_DEGHOST ring=%s"),*File);}
        else {UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_IMAGERY_DEGHOST_INVALID %s (showing the original ring imagery)"),*File);}
        return;
    }
}

bool SetContextGround(UMaterialInstanceDynamic* Material,const TSharedPtr<FJsonObject>& Ground,
                      const TSharedPtr<FJsonObject>& Features,const TSharedPtr<FJsonObject>& Context,const TSharedPtr<FJsonObject>& Scene) {
    double Version=0;FString FeatureHash,LandHash;
    const TSharedPtr<FJsonObject> *Extent=nullptr,*Masks=nullptr;
    if(!Ground->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||
       !Ground->TryGetStringField(TEXT("source_features_sha256"),FeatureHash)||FeatureHash!=Features->GetStringField(TEXT("sha256"))||
       !Ground->TryGetStringField(TEXT("source_land_mesh_sha256"),LandHash)||LandHash!=Context->GetObjectField(TEXT("meshes"))->GetObjectField(TEXT("land"))->GetStringField(TEXT("sha256"))||
       !Ground->TryGetObjectField(TEXT("extent_m"),Extent)||!Ground->TryGetObjectField(TEXT("masks"),Masks))return false;
    double W=0,E=0,S=0,N=0;
    if(!(*Extent)->TryGetNumberField(TEXT("west_m"),W)||!(*Extent)->TryGetNumberField(TEXT("east_m"),E)||
       !(*Extent)->TryGetNumberField(TEXT("south_m"),S)||!(*Extent)->TryGetNumberField(TEXT("north_m"),N))return false;
    for(double V:{W,E,S,N})if(!FMath::IsFinite(V)||FMath::Abs(V)>5000)return false;
    if(E<=W||N<=S)return false;
    const TSharedPtr<FJsonObject>* ForestModel=nullptr;double ForestVersion=0;
    if(!Ground->TryGetObjectField(TEXT("forest_model"),ForestModel)||!(*ForestModel)->TryGetNumberField(TEXT("schema_version"),ForestVersion)||(ForestVersion!=1&&ForestVersion!=2))return false;
    if(ForestVersion==2){
        for(const auto& Pair:{TPair<FString,FString>(TEXT("ecology"),TEXT("source_climate_sha256")),TPair<FString,FString>(TEXT("forest_type"),TEXT("source_forest_type_sha256")),TPair<FString,FString>(TEXT("precipitation"),TEXT("source_precipitation_sha256"))}){
            const TSharedPtr<FJsonObject>* Source=nullptr;FString Hash;
            const bool HasSource=Scene->TryGetObjectField(Pair.Key,Source),HasHash=(*ForestModel)->TryGetStringField(Pair.Value,Hash);
            if(HasSource!=HasHash||(HasSource&&Hash!=(*Source)->GetStringField(TEXT("sha256"))))return false;
        }
        const TSharedPtr<FJsonObject>* Canopy=nullptr;const TArray<TSharedPtr<FJsonValue>> *Hashes=nullptr,*Tiles=nullptr;
        const bool HasCanopy=Scene->TryGetObjectField(TEXT("canopy_evidence"),Canopy),HasTiles=(*ForestModel)->TryGetArrayField(TEXT("source_canopy_tiles"),Hashes);
        if(HasCanopy!=HasTiles)return false;
        if(HasCanopy){
            if(!(*Canopy)->TryGetArrayField(TEXT("tiles"),Tiles)||Tiles->Num()!=Hashes->Num())return false;
            for(int32 I=0;I<Tiles->Num();++I){FString Hash;const TSharedPtr<FJsonObject>* Tile=nullptr;
                if(!(*Hashes)[I]->TryGetString(Hash)||!(*Tiles)[I]->TryGetObject(Tile)||Hash!=(*Tile)->GetStringField(TEXT("sha256")))return false;}
        }
    }
    int32 BaseW=0,BaseH=0;
    for(const auto& Pair:{TPair<FString,FName>(TEXT("base"),TEXT("SurfaceMask")),
                         TPair<FString,FName>(TEXT("natural"),TEXT("NaturalSurfaceMask")),
                         TPair<FString,FName>(TEXT("forest"),TEXT("ForestFloorMask"))}) {
        const TSharedPtr<FJsonObject>* Spec=nullptr;FString Path,Hash;double Width=0,Height=0;TArray<uint8> Bytes;
        if(!(*Masks)->TryGetObjectField(Pair.Key,Spec)||!(*Spec)->TryGetStringField(TEXT("file"),Path)||
           !(*Spec)->TryGetStringField(TEXT("sha256"),Hash)||!(*Spec)->TryGetNumberField(TEXT("width"),Width)||
           !(*Spec)->TryGetNumberField(TEXT("height"),Height)||!FMath::IsFinite(Width)||!FMath::IsFinite(Height)||
           Width<1||Height<1||Width>1536||Height>1536||Width!=FMath::FloorToDouble(Width)||Height!=FMath::FloorToDouble(Height)||
           !ReadContextFile(Path,Hash,Bytes)||Bytes.Num()>16*1024*1024)return false;
        FImage Decoded;
        if(!FImageUtils::DecompressImage(Bytes.GetData(),Bytes.Num(),Decoded)||Decoded.SizeX!=int32(Width)||Decoded.SizeY!=int32(Height))return false;
        if(Pair.Key==TEXT("base")){BaseW=int32(Width);BaseH=int32(Height);}
        if(Pair.Key==TEXT("natural")&&(BaseW!=int32(Width)||BaseH!=int32(Height)))return false;
        if(Pair.Key==TEXT("forest")){
            if(Hash!=(*ForestModel)->GetStringField(TEXT("sha256")))return false;
            FImage BGRA;Decoded.CopyTo(BGRA,ERawImageFormat::BGRA8,Decoded.GammaSpace);
            for(const FColor& P:BGRA.AsBGRA8())if(P.B>(ForestVersion==2?4:3)||(ForestVersion==1&&P.A!=255))return false;
        }
        auto* Texture=FImageUtils::ImportBufferAsTexture2D(Bytes);if(!Texture)return false;
        Texture->SRGB=false;Texture->Filter=TF_Bilinear;Texture->AddressX=TA_Clamp;Texture->AddressY=TA_Clamp;Texture->UpdateResource();
        Material->SetTextureParameterValue(Pair.Value,Texture);
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CONTEXT_GROUND_MASK role=%s size=%dx%d sha256=%s"),*Pair.Key,int32(Width),int32(Height),*Hash);
    }
    Material->SetVectorParameterValue(TEXT("MaskOrigin"),FLinearColor(W*100,-N*100,0,0));
    Material->SetVectorParameterValue(TEXT("MaskSize"),FLinearColor((E-W)*100,(N-S)*100,1,1));
    Material->SetScalarParameterValue(TEXT("GravelMaskEnabled"),1);
    Material->SetScalarParameterValue(TEXT("NaturalSurfacesEnabled"),1);
    Material->SetScalarParameterValue(TEXT("ForestFloorEnabled"),1);
    float Habitat=0;if(ForestVersion==2&&!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("ForestHabitatEnabled")),Habitat))return false;
    Material->SetScalarParameterValue(TEXT("ForestHabitatEnabled"),ForestVersion==2?1:0);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CONTEXT_FOREST_HABITAT enabled=%d"),ForestVersion==2);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CONTEXT_GROUND_READY physical_layers=6 forest_floor=1"));
    return true;
}
}

bool ATruthSimulation::BuildSurroundings() {
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!LoadedScene->TryGetObjectField(TEXT("surroundings"),Spec))return true;
    auto Fail=[](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_CONTEXT_INVALID"));return false;};
    if(!TerrainData)return Fail();
    const auto S=*Spec;double Lat=0,Lon=0,Origin=0,Version=0;bool Display=false;
    if(!S->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!S->TryGetBoolField(TEXT("display_only"),Display)||!Display||
       !S->TryGetNumberField(TEXT("latitude"),Lat)||!S->TryGetNumberField(TEXT("longitude"),Lon)||!S->TryGetNumberField(TEXT("origin_altitude_m"),Origin)||
       !FMath::IsNearlyEqual(Lat,Latitude,1e-8)||!FMath::IsNearlyEqual(Lon,Longitude,1e-8)||!FMath::IsNearlyEqual(Origin,WaterOriginM,1e-5)||
       !S->TryGetNumberField(TEXT("water_base_absolute_m"),ContextWaterBaseM)||!FMath::IsFinite(ContextWaterBaseM)||FMath::Abs(ContextWaterBaseM)>12000)return Fail();
    const TSharedPtr<FJsonObject>* MeshObjects=nullptr;const TSharedPtr<FJsonObject>* Extent=nullptr;
    if(!S->TryGetObjectField(TEXT("meshes"),MeshObjects)||!S->TryGetObjectField(TEXT("imagery_extent_m"),Extent))return Fail();
    double West=0,East=0,North=0,South=0;
    if(!(*Extent)->TryGetNumberField(TEXT("west_m"),West)||!(*Extent)->TryGetNumberField(TEXT("east_m"),East)||!(*Extent)->TryGetNumberField(TEXT("south_m"),South)||!(*Extent)->TryGetNumberField(TEXT("north_m"),North))return Fail();
    for(double X:{West,East,South,North})if(!FMath::IsFinite(X)||FMath::Abs(X)>40000)return Fail();
    if(East<=West||North<=South)return Fail();
    TArray<truthcontext::Mesh> Geometry;
    // Water v2 (tools/prepare_water_v2.py): repaired marine partition + context satellite seabed (runtime water only).
    truthwater2::FContextOverride WaterV2;const bool UseWaterV2=!NativeOcean&&truthwater2::ReadContext(LoadedScene,S,WaterV2);
    for(const FString& Key:TArray<FString>{TEXT("land"),NativeOcean?TEXT("water_native"):TEXT("water"),TEXT("seabed")}) {
        if(UseWaterV2&&WaterV2.Meshes.Contains(Key)){Geometry.Add(MoveTemp(WaterV2.Meshes[Key]));continue;}
        const TSharedPtr<FJsonObject>* Item=nullptr;FString Path,Hash;TArray<uint8> Bytes;std::string Error;truthcontext::Mesh Mesh;
        if(!(*MeshObjects)->TryGetObjectField(Key,Item)||!(*Item)->TryGetStringField(TEXT("file"),Path)||!(*Item)->TryGetStringField(TEXT("sha256"),Hash)||
           !ReadContextFile(Path,Hash,Bytes)||!Mesh.load(Bytes.GetData(),Bytes.Num(),Error))return Fail();
        Geometry.Add(MoveTemp(Mesh));
    }
    FString ImagePath,ImageHash;TArray<uint8> ImageBytes;
    if(!S->TryGetStringField(TEXT("imagery_file"),ImagePath)||!S->TryGetStringField(TEXT("imagery_sha256"),ImageHash)||!ReadContextFile(ImagePath,ImageHash,ImageBytes))return Fail();DeghostRing(LoadedScene,ImagePath,ImageHash,ImageBytes);
    auto* Image=TruthImportImagery(TArrayView64<const uint8>(ImageBytes.GetData(),ImageBytes.Num()),TEXT("outer"));if(!Image||Image->GetSizeX()>4096||Image->GetSizeY()>4096)return Fail();
    ContextImageryTexture=Image;
    Image->AddressX=TA_Clamp;Image->AddressY=TA_Clamp;Image->UpdateResource();
    const TSharedPtr<FJsonObject> *Features=nullptr,*GroundSpec=nullptr;
    const auto CollarSpec=S->TryGetObjectField(TEXT("features"),Features)?*Features:S;
    const bool PhysicalGround=Features&&(*Features)->TryGetObjectField(TEXT("ground_materials"),GroundSpec)&&!FParse::Param(FCommandLine::Get(),TEXT("TTLegacyContextGround"));
    const bool UrbanDeclared=GroundSpec&&(*GroundSpec)->HasField(TEXT("urban_paving"));
    if(UrbanDeclared&&!PhysicalGround)return Fail();
    truthurban::Layer Urban;
    if(UrbanDeclared){const auto G=*GroundSpec;const auto B=G->GetObjectField(TEXT("masks"))->GetObjectField(TEXT("base"));Urban=truthurban::Read(G,G->GetObjectField(TEXT("extent_m")),B->GetIntegerField(TEXT("width")),B->GetIntegerField(TEXT("height")));if(!Urban.Valid)return Fail();}
    auto* LandTemplate=GroundAlbedoState&&GroundAlbedoState->Declared&&PhysicalGround?GroundAlbedoState->Material(TEXT("context"),UrbanDeclared):UrbanDeclared?truthurban::Material(TEXT("context")):LoadObject<UMaterialInterface>(nullptr,PhysicalGround?TEXT("/Game/Materials/M_ContextSurface.M_ContextSurface"):TEXT("/Game/Materials/M_ContextTerrain.M_ContextTerrain"));
    auto* WaterTemplate=LoadObject<UMaterialInterface>(nullptr,HasSpectralCoast()?TEXT("/Game/Materials/M_RuntimeWater_Spectral.M_RuntimeWater_Spectral"):FParse::Param(FCommandLine::Get(),TEXT("TTLegacyVesselWater"))?TEXT("/Game/Materials/M_RuntimeWater.M_RuntimeWater"):TEXT("/Game/Materials/M_RuntimeWater_VesselWakes.M_RuntimeWater_VesselWakes"));
    if(!LandTemplate||!WaterTemplate)return Fail();
    auto* LandMaterial=UMaterialInstanceDynamic::Create(LandTemplate,this);LandMaterial->SetTextureParameterValue(TEXT("TerrainTexture"),Image);
    if(PhysicalGround&&!SetContextGround(LandMaterial,*GroundSpec,*Features,S,LoadedScene))return Fail();
    if(PhysicalGround&&GroundAlbedoState&&!GroundAlbedoState->Bind(LandMaterial,TEXT("context_runtime")))return Fail();
    if(UrbanDeclared){truthurban::Binding Binding;if(!truthurban::Bind(LandMaterial,Urban,TEXT("context_runtime"),Binding))return Fail();UrbanPavingBindings.Add(MoveTemp(Binding));}
    auto* Appearance=FindComponentByClass<UTruthGroundRoleCoverage>();if(Appearance&&Appearance->HasContextCoverage()&&!Appearance->Bind(LandMaterial,true,TEXT("context_runtime")))return Fail();
    LandMaterial->SetVectorParameterValue(TEXT("OuterImageOrigin"),FLinearColor(West*100,-North*100,0,0));
    LandMaterial->SetVectorParameterValue(TEXT("OuterImageSize"),FLinearColor((East-West)*100,(North-South)*100,1,1));
    FString CollarPath,CollarHash;TArray<uint8> CollarBytes;const TSharedPtr<FJsonObject>* CollarExtent=nullptr;
    if(!CollarSpec->TryGetStringField(TEXT("collar_imagery_file"),CollarPath)||!CollarSpec->TryGetStringField(TEXT("collar_imagery_sha256"),CollarHash)||!ReadContextFile(CollarPath,CollarHash,CollarBytes)||!CollarSpec->TryGetObjectField(TEXT("collar_imagery_extent_m"),CollarExtent))return Fail();DeghostRing(LoadedScene,CollarPath,CollarHash,CollarBytes);
    auto* Collar=TruthImportImagery(TArrayView64<const uint8>(CollarBytes.GetData(),CollarBytes.Num()),TEXT("collar"));if(!Collar||Collar->GetSizeX()>4096||Collar->GetSizeY()>4096)return Fail();
    Collar->AddressX=TA_Clamp;Collar->AddressY=TA_Clamp;Collar->UpdateResource();LandMaterial->SetTextureParameterValue(TEXT("CollarTexture"),Collar);
    const double CW=(*CollarExtent)->GetNumberField(TEXT("west_m")),CE=(*CollarExtent)->GetNumberField(TEXT("east_m")),CS=(*CollarExtent)->GetNumberField(TEXT("south_m")),CN=(*CollarExtent)->GetNumberField(TEXT("north_m"));
    if(!FMath::IsFinite(CW)||!FMath::IsFinite(CE)||!FMath::IsFinite(CS)||!FMath::IsFinite(CN)||CE<=CW||CN<=CS)return Fail();
    LandMaterial->SetVectorParameterValue(TEXT("CollarImageOrigin"),FLinearColor(CW*100,-CN*100,0,0));
    LandMaterial->SetVectorParameterValue(TEXT("CollarImageSize"),FLinearColor((CE-CW)*100,(CN-CS)*100,1,1));
    LandMaterial->SetTextureParameterValue(TEXT("InnerTexture"),GroundImageryTexture?GroundImageryTexture.Get():Image);
    const TSharedPtr<FJsonObject>* CoreExtent=nullptr;
    const auto Inner=TerrainData->TryGetObjectField(TEXT("imagery_extent_m"),CoreExtent)?*CoreExtent:TerrainData;
    const double IW=Inner->GetNumberField(TEXT("west_m")),IE=Inner->GetNumberField(TEXT("east_m")),IS=Inner->GetNumberField(TEXT("south_m")),InnerNorth=Inner->GetNumberField(TEXT("north_m"));
    LandMaterial->SetVectorParameterValue(TEXT("InnerImageOrigin"),FLinearColor(IW*100,-InnerNorth*100,0,0));
    LandMaterial->SetVectorParameterValue(TEXT("InnerImageSize"),FLinearColor((IE-IW)*100,(InnerNorth-IS)*100,1,1));
    LandMaterial->SetVectorParameterValue(TEXT("InnerBoundsMin"),FLinearColor(TerrainData->GetNumberField(TEXT("west_m"))*100,-TerrainData->GetNumberField(TEXT("north_m"))*100,0,0));
    LandMaterial->SetVectorParameterValue(TEXT("InnerBoundsMax"),FLinearColor(TerrainData->GetNumberField(TEXT("east_m"))*100,-TerrainData->GetNumberField(TEXT("south_m"))*100,0,0));
    const double CollarMargin=FMath::Min(FMath::Min(TerrainData->GetNumberField(TEXT("west_m"))-CW,CE-TerrainData->GetNumberField(TEXT("east_m"))),FMath::Min(TerrainData->GetNumberField(TEXT("south_m"))-CS,CN-TerrainData->GetNumberField(TEXT("north_m"))));
    if(CollarMargin<=20)return Fail();
    LandMaterial->SetScalarParameterValue(TEXT("CollarFadeEndCm"),(CollarMargin-10)*100);
    LandMaterial->SetScalarParameterValue(TEXT("CollarFadeStartCm"),FMath::Max(5.,CollarMargin-210)*100);
    // GroundClassV3 context ring: same class/PBR material as the core when a context class map is declared.
    UMaterialInterface* LandRender=LandMaterial;
    {
        const truthgroundclass::State ContextClasses=truthgroundclass::ReadContext(LoadedScene);
        if(ContextClasses.Declared&&!ContextClasses.Valid)UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_CONTEXT_INVALID"));
        if(ContextClasses.Valid)if(UMaterialInterface* ClassTemplate=truthgroundclass::Material()) {
            auto* ClassMaterial=UMaterialInstanceDynamic::Create(ClassTemplate,this);
            // Sharp-detail / photographed-water terms read the context ring's own (outer) imagery.
            ClassMaterial->SetTextureParameterValue(TEXT("TerrainTexture"),Image);
            ClassMaterial->SetVectorParameterValue(TEXT("ImageOrigin"),FLinearColor(West*100,-North*100,0,0));
            ClassMaterial->SetVectorParameterValue(TEXT("ImageSize"),FLinearColor((East-West)*100,(North-South)*100,1,1));
            if(truthgroundclass::Bind(ClassMaterial,ContextClasses)){LandRender=ClassMaterial;UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_CONTEXT biome=%s"),*ContextClasses.Biome);}
        }
    }
    ContextSeabedMaterial=UMaterialInstanceDynamic::Create(LandTemplate,this);
    ContextSeabedMaterial->CopyMaterialUniformParameters(LandMaterial);
    ContextSeabedMaterial->SetScalarParameterValue(TEXT("SeabedEnabled"),1);
    if(PhysicalGround&&GroundAlbedoState&&!GroundAlbedoState->Bind(ContextSeabedMaterial,TEXT("context_seabed_runtime")))return Fail();
    if(UrbanDeclared){truthurban::Binding Binding;if(!truthurban::Bind(ContextSeabedMaterial,Urban,TEXT("context_seabed_runtime"),Binding))return Fail();UrbanPavingBindings.Add(MoveTemp(Binding));}
    if(Appearance&&Appearance->HasContextCoverage()&&!Appearance->Bind(ContextSeabedMaterial,true,TEXT("context_seabed_runtime")))return Fail();
    ContextSeabedMaterial->SetScalarParameterValue(TEXT("WaterLevelCm"),(ReadWaterLevelM()-WaterOriginM)*100);
    ContextWaterMaterial=UMaterialInstanceDynamic::Create(WaterTemplate,this);
    int32 Components=0,Triangles=0;
    for(int32 Kind=0;Kind<Geometry.Num();++Kind) {
        const bool Water=Kind==1;
        const auto& Mesh=Geometry[Kind];if(Mesh.vertices.empty())continue;
        TArray<FVector> V,N;TArray<FVector2D> UV;TArray<FProcMeshTangent> Tangents;TArray<int32> Indices;TArray<FLinearColor> Colors;
        for(const auto& P:Mesh.vertices){V.Add(FVector(P.east,-P.north,P.up)*100);UV.Add(Water?FVector2D(P.east,-P.north):FVector2D((P.east-West)/(East-West),(North-P.north)/(North-South)));Colors.Add(FLinearColor(P.waveFade,0,0,1));}
        N.Init(FVector::ZeroVector,V.Num());
        for(size_t I=0;I<Mesh.indices.size();I+=3){const int32 A=Mesh.indices[I],B=Mesh.indices[I+1],C=Mesh.indices[I+2];const FVector Normal=FVector::CrossProduct(V[C]-V[A],V[B]-V[A]);N[A]+=Normal;N[B]+=Normal;N[C]+=Normal;Indices.Append({A,B,C});}
        for(auto& Normal:N){Normal=Normal.GetSafeNormal(1e-8,FVector::UpVector);Tangents.Add(FProcMeshTangent(FVector::ForwardVector,false));}
        const auto Partitioned=TruthPartitionMesh(this,RootComponent,V,Indices,N,UV,Tangents,false,100000,&Colors);
        for(auto* Component:Partitioned){SceneComponents.Add(Component);Component->SetCastShadow(false);Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);Component->SetBoundsScale(1.001f);Component->SetMaterial(0,Water?ContextWaterMaterial.Get():(Kind==2?ContextSeabedMaterial.Get():LandRender));
            if(Water){Component->SetMobility(EComponentMobility::Movable);Component->SetVisibility(!(bVisualTest&&FParse::Param(FCommandLine::Get(),TEXT("TTInspectSeabed"))));ContextWaterMeshes.Add(Component);}}
        Components+=Partitioned.Num();Triangles+=Indices.Num()/3;
    }
    if(UseWaterV2) {
        if(WaterV2.bSeabed)if(auto* Seabed=truthwater2::BuildContextSeabed(this,RootComponent,LoadedScene)){SceneComponents.Add(Seabed);++Components;}
        if(!HasSpectralCoast())truthwater2::BuildSurf(this,RootComponent,LoadedScene,TEXT("context"),SceneComponents);
    }
    UpdateWater(0);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CONTEXT_READY components=%d triangles=%d native_water=%d radius_m=%.1f"),Components,Triangles,NativeOcean!=nullptr,S->GetNumberField(TEXT("radius_m")));
    return BuildContextFeatures()&&BuildFarBlocks();
}
