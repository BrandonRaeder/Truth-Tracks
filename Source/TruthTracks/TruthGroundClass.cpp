// Original MIT. GroundClassV3 binding: soft class weights + calibrated far-field tint + per-class PBR sets.
#include "TruthGroundClass.h"
#include "TruthImageryTexture.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/Texture2D.h"
#include "ImageUtils.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

UTexture2D* TruthTrailsTreadMask(const TSharedPtr<FJsonObject>& Scene,double West,double East,double South,double North);  // TruthTrailsBarriers.cpp

namespace {
const TCHAR* MaterialPath=TEXT("/Game/Materials/GroundClassV3/M_GroundClassV3.M_GroundClassV3");
bool HashedBytes(const TSharedPtr<FJsonObject>& Spec,TArray<uint8>& Bytes) {
    FString Relative,Hash;
    if(!Spec||!Spec->TryGetStringField(TEXT("file"),Relative)||!Spec->TryGetStringField(TEXT("sha256"),Hash)||!FPaths::IsRelative(Relative))return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),Path=FPaths::ConvertRelativePathToFull(Root/Relative);
    const int64 Size=IFileManager::Get().FileSize(*Path);
    if(!FPaths::IsUnderDirectory(Path,Root)||Size<=0||Size>64ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path))return false;
    uint8 Digest[SHA256_DIGEST_LENGTH];
    return SHA256(Bytes.GetData(),Bytes.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash.ToLower();
}
UTexture2D* LinearMask(const TSharedPtr<FJsonObject>& Spec) {
    TArray<uint8> Bytes;if(!HashedBytes(Spec,Bytes))return nullptr;
    UTexture2D* Texture=FImageUtils::ImportBufferAsTexture2D(Bytes);if(!Texture)return nullptr;
    Texture->SRGB=false;Texture->AddressX=TA_Clamp;Texture->AddressY=TA_Clamp;Texture->Filter=TF_Trilinear;Texture->UpdateResource();
    return Texture;
}
FLinearColor Rgb(const TSharedPtr<FJsonObject>& O,const TCHAR* Key,const FLinearColor& Default) {
    const TArray<TSharedPtr<FJsonValue>>* A=nullptr;
    if(!O->TryGetArrayField(Key,A)||A->Num()<3)return Default;
    return FLinearColor((*A)[0]->AsNumber(),(*A)[1]->AsNumber(),(*A)[2]->AsNumber(),1);
}
// Directional structure of the library scans (tools/scan_structure_v1.py), keyed by asset id; read once. Looked up by the
// class's bound asset (scene files stay untouched: crowd / wildlife / traffic bind to the scene file hash).
const TSharedPtr<FJsonObject>* ScanStructure(const FString& Asset) {
    static TSharedPtr<FJsonObject> Assets;static bool Loaded=false;
    if(!Loaded) {
        Loaded=true;FString Text;
        const FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/assets/surfaces_v3/scan_structure_v1.json"));
        TSharedPtr<FJsonObject> Doc;
        if(FFileHelper::LoadFileToString(Text,*Path)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Doc)&&Doc.IsValid()) {
            const TSharedPtr<FJsonObject>* A=nullptr;if(Doc->TryGetObjectField(TEXT("assets"),A))Assets=*A;
        }
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_SCAN_STRUCTURE assets=%d"),Assets.IsValid()?Assets->Values.Num():0);
    }
    const TSharedPtr<FJsonObject>* Rec=nullptr;
    return Assets.IsValid()&&!Asset.IsEmpty()&&Assets->TryGetObjectField(Asset,Rec)?Rec:nullptr;
}
}

namespace {
// Forest floor v1 (tools/prepare_forest_floor_v1.py): litter / moss / root-zone mask over the class extent, four CC0 scan
// sets and prior colours. Absent, stale (extent) or incomplete: FFOn stays 0 and the class scan renders as before.
void ReadForestFloor(const TSharedPtr<FJsonObject>& Scene,const TSharedPtr<FJsonObject>& Spec,truthgroundclass::State& Result) {
    const TSharedPtr<FJsonObject>* Key=nullptr;const TSharedPtr<FJsonObject>* Mask=nullptr;const TSharedPtr<FJsonObject>* Comps=nullptr;
    const TSharedPtr<FJsonObject>* Cols=nullptr;const TSharedPtr<FJsonObject>* Ext=nullptr;const TSharedPtr<FJsonObject>* ClassExt=nullptr;
    if(!Scene->TryGetObjectField(TEXT("forest_floor_v1"),Key)||!(*Key)->TryGetObjectField(TEXT("mask"),Mask)||!(*Key)->TryGetObjectField(TEXT("components"),Comps)||
       !(*Key)->TryGetObjectField(TEXT("colours_linear"),Cols)||!(*Key)->TryGetObjectField(TEXT("extent_m"),Ext)||!Spec->TryGetObjectField(TEXT("extent_m"),ClassExt))return;
    for(const TCHAR* K:{TEXT("west_m"),TEXT("east_m"),TEXT("south_m"),TEXT("north_m")})
        if(FMath::Abs((*Ext)->GetNumberField(K)-(*ClassExt)->GetNumberField(K))>.01){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_FOREST_FLOOR_V1_STALE extent"));return;}
    UTexture2D* Texture=LinearMask(*Mask);if(!Texture){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_FOREST_FLOOR_V1_MASK_INVALID"));return;}
    // Scans live in one static Texture2DArray bound by the material (ForestFloorArray, tools/build_forest_floor_array_v1.py);
    // each component names its colour and normal+roughness slices.
    TArray<TPair<FName,FLinearColor>> Vectors;float Tiles[4]={160,140,90,240},Slices[4]={0,2,3,5};double NormalOffset=-1;int32 I=0;
    for(const TCHAR* Role:{TEXT("broadleaf"),TEXT("needle"),TEXT("moss"),TEXT("soil")}) {
        const TSharedPtr<FJsonObject>* C=nullptr;double Color=-1,Normal=-1;
        if(!(*Comps)->TryGetObjectField(Role,C)||!(*C)->TryGetNumberField(TEXT("color_slice"),Color)||!(*C)->TryGetNumberField(TEXT("normal_slice"),Normal)||
           Color<0||Color>63||(NormalOffset>=0&&Normal-Color!=NormalOffset)){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_FOREST_FLOOR_V1_COMPONENT_INVALID %s"),Role);return;}
        NormalOffset=Normal-Color;Slices[I]=float(Color);
        double Tile=1.5;(*C)->TryGetNumberField(TEXT("tile_m"),Tile);Tiles[I]=float(FMath::Clamp(Tile,.25,10.)*100);
        Vectors.Add({FName(FString::Printf(TEXT("FFMean%c"),TEXT("BNMS")[I])),Rgb(*C,TEXT("mean_linear_rgb"),FLinearColor(.2,.2,.2,1))});++I;
    }
    for(const auto& N:{TPair<const TCHAR*,const TCHAR*>(TEXT("broadleaf_aged"),TEXT("FFColAged")),TPair<const TCHAR*,const TCHAR*>(TEXT("broadleaf_fresh"),TEXT("FFColFresh")),
                       TPair<const TCHAR*,const TCHAR*>(TEXT("needle"),TEXT("FFColNeedle")),TPair<const TCHAR*,const TCHAR*>(TEXT("moss"),TEXT("FFColMoss")),TPair<const TCHAR*,const TCHAR*>(TEXT("soil"),TEXT("FFColSoil")),TPair<const TCHAR*,const TCHAR*>(TEXT("rock"),TEXT("FFColRock"))})
        Vectors.Add({FName(N.Value),Rgb(*Cols,N.Key,FLinearColor(.1,.075,.05,1))});
    double Fall=288,Deciduous=1,Sky=.45;(*Key)->TryGetNumberField(TEXT("leaf_fall_doy"),Fall);(*Key)->TryGetNumberField(TEXT("deciduous"),Deciduous);(*Key)->TryGetNumberField(TEXT("sky_occlusion"),Sky);
    Vectors.Add({TEXT("FFSeason"),FLinearColor(float(Fall),float(FMath::Clamp(Deciduous,0.,1.)),float(FMath::Clamp(Sky,0.,.9)),0)});
    Vectors.Add({TEXT("FFTile"),FLinearColor(Tiles[0],Tiles[1],Tiles[2],Tiles[3])});
    Vectors.Add({TEXT("FFSlices"),FLinearColor(Slices[0],Slices[1],Slices[2],Slices[3])});Vectors.Add({TEXT("FFSlices2"),FLinearColor(float(NormalOffset),0,0,0)});
    // The mask goes into the forest_floor class normal slot (unused while FFOn): no SRV of its own.
    Result.Textures.Add({TEXT("C2Normal"),Texture});Result.Vectors.Append(Vectors);Result.Scalars.Add({TEXT("FFOn"),1.f});
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOREST_FLOOR_V1 leaf_fall=%.0f deciduous=%.2f sky=%.2f"),Fall,Deciduous,Sky);
}
}

namespace truthgroundclass {
State ReadSpec(const TSharedPtr<FJsonObject>& SpecObject);
State Read(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* Ground=nullptr;const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("ground_materials"),Ground)||!(*Ground)->TryGetObjectField(TEXT("surface_classes_v3"),Spec))return State();
    State Result=ReadSpec(*Spec);
    // trails & barriers: pixel-exact soil treads in the core ground (TruthTrailsBarriers.cpp; absent key / TT_TRAILS_GROUND=0: none)
    const TSharedPtr<FJsonObject>* Extent=nullptr;
    if(Result.Valid&&(*Spec)->TryGetObjectField(TEXT("extent_m"),Extent))
        if(UTexture2D* Tread=TruthTrailsTreadMask(Scene,(*Extent)->GetNumberField(TEXT("west_m")),(*Extent)->GetNumberField(TEXT("east_m")),
                                                  (*Extent)->GetNumberField(TEXT("south_m")),(*Extent)->GetNumberField(TEXT("north_m")))){
            Result.Textures.Add({TEXT("TreadMask"),Tread});Result.Scalars.Add({TEXT("TreadOn"),1.f});}
    if(Result.Valid&&!FParse::Param(FCommandLine::Get(),TEXT("TTForestFloorV1Off"))&&FPlatformMisc::GetEnvironmentVariable(TEXT("TT_FOREST_FLOOR_V1"))!=TEXT("0"))ReadForestFloor(Scene,*Spec,Result);
    return Result;
}

State ReadContext(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* Surroundings=nullptr;const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("surroundings"),Surroundings)||!(*Surroundings)->TryGetObjectField(TEXT("surface_classes_v3"),Spec))return State();
    return ReadSpec(*Spec);
}

// Street surfaces v2.1 (tools/ground_paving_v1.py): slab-joint orientation field for paved ground, indexed by the sha256 of
// this exact ground spec's tint (scene files untouched). Point-sampled (R = joint direction mod 90 deg, G = edge found).
// Absent / disabled (TT_GROUND_PAVING=0) / invalid: PaveOn stays 0 and the paved classes render as before.
static void ReadPaving(const FString& TintSha,State& Result) {
    if(TintSha.Len()!=64||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_GROUND_PAVING"))==TEXT("0"))return;
    FString Text;TSharedPtr<FJsonObject> Index;const TSharedPtr<FJsonObject> *By=nullptr,*Rec=nullptr;
    if(!FFileHelper::LoadFileToString(Text,*(FPaths::ConvertRelativePathToFull(FPaths::ProjectDir())/TEXT("data/ground_paving_v1/index.json")))||
       !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Index)||!Index||!Index->TryGetObjectField(TEXT("by_tint_sha256"),By)||!(*By)->TryGetObjectField(TintSha.ToLower(),Rec))return;
    FString Rel;TArray<uint8> Bytes;
    if(!(*Rec)->TryGetStringField(TEXT("file"),Rel)||!Rel.StartsWith(TEXT("data/ground_paving_v1/"))||Rel.Contains(TEXT(".."))||!HashedBytes(*Rec,Bytes)){
        UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_GROUND_PAVING_V1_INVALID"));return;}
    UTexture2D* Field=FImageUtils::ImportBufferAsTexture2D(Bytes);if(!Field)return;
    Field->SRGB=false;Field->Filter=TF_Nearest;Field->AddressX=TA_Clamp;Field->AddressY=TA_Clamp;Field->UpdateResource();
    double U=1.5,V=1.5,J=.012;(*Rec)->TryGetNumberField(TEXT("slab_u_m"),U);(*Rec)->TryGetNumberField(TEXT("slab_v_m"),V);(*Rec)->TryGetNumberField(TEXT("joint_w_m"),J);
    Result.Textures.Add({TEXT("PavingField"),Field});Result.Scalars.Add({TEXT("PaveOn"),1.f});
    Result.Vectors.Add({TEXT("PaveSlab"),FLinearColor(float(FMath::Clamp(U,.3,6.)),float(FMath::Clamp(V,.3,6.)),float(FMath::Clamp(J,.003,.03)),0)});
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GROUND_PAVING_V1 slab=%.2fx%.2f joint=%.3f"),U,V,J);
}

State ReadSpec(const TSharedPtr<FJsonObject>& SpecObject) {
    State Result;const TSharedPtr<FJsonObject>* Spec=&SpecObject;
    Result.Declared=true;
    double Version=0;const TSharedPtr<FJsonObject>* Extent=nullptr;const TArray<TSharedPtr<FJsonValue>>* Weights=nullptr;const TArray<TSharedPtr<FJsonValue>>* Classes=nullptr;
    const TSharedPtr<FJsonObject>* Tint=nullptr;
    if(!(*Spec)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=3||!(*Spec)->TryGetObjectField(TEXT("extent_m"),Extent)||
       !(*Spec)->TryGetArrayField(TEXT("weights"),Weights)||Weights->Num()!=4||!(*Spec)->TryGetArrayField(TEXT("classes"),Classes)||Classes->Num()!=ClassCount||
       !(*Spec)->TryGetObjectField(TEXT("tint"),Tint))return Result;
    const double W=(*Extent)->GetNumberField(TEXT("west_m")),E=(*Extent)->GetNumberField(TEXT("east_m")),S=(*Extent)->GetNumberField(TEXT("south_m")),N=(*Extent)->GetNumberField(TEXT("north_m"));
    if(!(E>W&&N>S))return Result;
    Result.Origin=FLinearColor(W*100,-N*100,0,0);Result.Size=FLinearColor((E-W)*100,(N-S)*100,1,1);
    for(int32 I=0;I<4;++I)if(!(Result.Weights[I]=LinearMask((*Weights)[I]->AsObject())))return Result;
    {const TSharedPtr<FJsonObject>* AuxSpec=nullptr;if(!(*Spec)->TryGetObjectField(TEXT("aux"),AuxSpec)||!(Result.Aux=LinearMask(*AuxSpec)))return Result;}
    {TArray<uint8> Bytes;if(!HashedBytes(*Tint,Bytes)||!(Result.Tint=TruthImportImagery(Bytes,TEXT("GroundClassV3Tint"))))return Result;}
    {FString TintSha;(*Tint)->TryGetStringField(TEXT("sha256"),TintSha);ReadPaving(TintSha,Result);}   // street surfaces v2.1
    (*Spec)->TryGetStringField(TEXT("biome"),Result.Biome);
    for(int32 I=0;I<ClassCount;++I) {
        const auto Class=(*Classes)[I]->AsObject();if(!Class)return Result;
        const FString Prefix=FString::Printf(TEXT("C%d"),I);
        for(const TCHAR* Kind:{TEXT("color"),TEXT("normal")}) {   // SRV budget: normal (RG) + roughness (B) packed in T_<scan>_nr (tools/pack_surface_nr_v1.py)
            FString Package;if(!Class->TryGetStringField(FString(Kind)+TEXT("_texture"),Package))return Result;
            const bool bNormal=FCString::Strcmp(Kind,TEXT("normal"))==0;
            if(bNormal)Package=Package.Replace(TEXT("_normal"),TEXT("_nr"));
            UTexture* Texture=LoadObject<UTexture>(nullptr,*Package);
            if(!Texture){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_TEXTURE_MISSING %s"),*Package);if(bNormal)continue;return Result;}
            Result.Textures.Add({FName(Prefix+(bNormal?TEXT("Normal"):TEXT("Color"))),Texture});
        }
        double Tile=2;Class->TryGetNumberField(TEXT("tile_m"),Tile);
        Result.Scalars.Add({FName(Prefix+TEXT("Tile")),float(FMath::Clamp(Tile,.25,20.)*100)});
        Result.Vectors.Add({FName(Prefix+TEXT("Mean")),Rgb(Class,TEXT("mean_linear_rgb"),FLinearColor(.2,.2,.2,1))});
        Result.Vectors.Add({FName(Prefix+TEXT("Scale")),Rgb(Class,TEXT("albedo_scale"),FLinearColor(1,1,1,1))});
        // Directional scan structure (tools/scan_structure_v1.py): run angle (rad), directionality, seam centre, seam half-width.
        FLinearColor Dir(0,0,0,0);FString Asset;Class->TryGetStringField(TEXT("asset"),Asset);
        if(const TSharedPtr<FJsonObject>* Structure=ScanStructure(Asset)) {
            double Run=0,D=0,SeamU=0,SeamHalf=0;
            (*Structure)->TryGetNumberField(TEXT("run_deg"),Run);(*Structure)->TryGetNumberField(TEXT("directionality"),D);
            (*Structure)->TryGetNumberField(TEXT("seam_u"),SeamU);(*Structure)->TryGetNumberField(TEXT("seam_half"),SeamHalf);
            Dir=FLinearColor(float(FMath::DegreesToRadians(Run)),float(FMath::Clamp(D,0.,1.)),float(FMath::Frac(SeamU)),float(FMath::Clamp(SeamHalf,0.,.35)));
        }
        Result.Vectors.Add({FName(Prefix+TEXT("Dir")),Dir});
    }
    double Near=60,Far=450;(*Spec)->TryGetNumberField(TEXT("tint_near_m"),Near);(*Spec)->TryGetNumberField(TEXT("tint_far_m"),Far);
    Result.Scalars.Add({TEXT("TintNearCm"),float(Near*100)});Result.Scalars.Add({TEXT("TintFarCm"),float(Far*100)});
    // Rice paddy water film (tools/prepare_paddy_state_v1.py): optional; only wet paddy states carry a mask.
    {const TSharedPtr<FJsonObject>* Paddy=nullptr;const TSharedPtr<FJsonObject>* PaddyMask=nullptr;const TSharedPtr<FJsonObject>* Shader=nullptr;
     if((*Spec)->TryGetObjectField(TEXT("paddy_v1"),Paddy)&&(*Paddy)->TryGetObjectField(TEXT("mask"),PaddyMask)&&(*Paddy)->TryGetObjectField(TEXT("shader"),Shader)) {
        if(UTexture2D* Mask=LinearMask(*PaddyMask)) {
            double PlotM=0,StepM=0,RowDry=0,Rough=.08;
            (*Shader)->TryGetNumberField(TEXT("plot_m"),PlotM);(*Shader)->TryGetNumberField(TEXT("terrace_step_m"),StepM);
            (*Shader)->TryGetNumberField(TEXT("row_dry"),RowDry);(*Shader)->TryGetNumberField(TEXT("film_roughness"),Rough);
            Result.Textures.Add({TEXT("PaddyMask"),Mask});
            Result.Scalars.Add({TEXT("PaddyOn"),1.f});Result.Scalars.Add({TEXT("PaddyPlotM"),float(FMath::Clamp(PlotM,0.,500.))});
            Result.Scalars.Add({TEXT("PaddyTerraceStepM"),float(FMath::Clamp(StepM,0.,10.))});Result.Scalars.Add({TEXT("PaddyRowDry"),float(FMath::Clamp(RowDry,0.,1.))});
            Result.Scalars.Add({TEXT("PaddyFilmRough"),float(FMath::Clamp(Rough,.02,1.))});
            Result.Vectors.Add({TEXT("PaddyWaterColor"),Rgb(*Shader,TEXT("water_linear_rgb"),FLinearColor(.05,.045,.035,1))});
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_PADDY plot=%.1f terrace_step=%.2f"),PlotM,StepM);
        } else UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_GROUND_CLASS_V3_PADDY_MASK_INVALID"));
     }}
    Result.Valid=true;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_GROUND_CLASS_V3 biome=%s textures=%d"),*Result.Biome,Result.Textures.Num());
    return Result;
}

UMaterialInterface* Material() {return LoadObject<UMaterialInterface>(nullptr,MaterialPath);}

bool Bind(UMaterialInstanceDynamic* Dynamic,const State& Source) {
    if(!Dynamic||!Source.Valid)return false;
    const TCHAR* Names[4]={TEXT("ClassWeights0"),TEXT("ClassWeights1"),TEXT("ClassWeights2"),TEXT("ClassWeights3")};
    for(int32 I=0;I<4;++I)Dynamic->SetTextureParameterValue(Names[I],Source.Weights[I]);
    Dynamic->SetTextureParameterValue(TEXT("ClassAux"),Source.Aux);
    Dynamic->SetTextureParameterValue(TEXT("ClassTint"),Source.Tint);
    Dynamic->SetVectorParameterValue(TEXT("ClassOrigin"),Source.Origin);Dynamic->SetVectorParameterValue(TEXT("ClassSize"),Source.Size);
    for(const auto& P:Source.Textures)Dynamic->SetTextureParameterValue(P.Key,P.Value);
    for(const auto& P:Source.Scalars)Dynamic->SetScalarParameterValue(P.Key,P.Value);
    for(const auto& P:Source.Vectors)Dynamic->SetVectorParameterValue(P.Key,P.Value);
    UTexture* Readback=nullptr;
    return Dynamic->GetTextureParameterValue(FMaterialParameterInfo(TEXT("ClassWeights0")),Readback)&&Readback==Source.Weights[0];
}

TSharedPtr<FJsonObject> Manifest(const State& Source) {
    auto Proof=MakeShared<FJsonObject>();
    Proof->SetBoolField(TEXT("declared"),Source.Declared);Proof->SetBoolField(TEXT("valid"),Source.Valid);Proof->SetStringField(TEXT("biome"),Source.Biome);
    Proof->SetStringField(TEXT("material"),MaterialPath);Proof->SetNumberField(TEXT("bound_textures"),Source.Textures.Num());
    Proof->SetStringField(TEXT("scope"),TEXT("Appearance only: imagery-derived soft surface classes with CC0 PBR sets and a calibrated low-pass far-field tint. Not calibrated albedo or ground truth."));
    return Proof;
}
}
