#include "TruthSimulation.h"
#include "Components/InstancedSkinnedMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/Texture.h"
#include "Animation/Skeleton.h"
#include "Rendering/SkeletalMeshRenderData.h"
#if TT_WITH_TRUTH_DYNAMIC_WIND   // plugin present (TruthTracks.Build.cs); otherwise the stubs at the end
#include "DynamicWindSkeletalData.h"
#include "TruthDynamicWindData.h"
#include "TruthDynamicWindSubsystem.h"

bool ATruthSimulation::BuildNativeWindVegetation(const TArray<TSharedPtr<FJsonValue>>& Instances) {
    TreeWindTimeS=TreeWindPreviousTimeS=TreeWindLastSubmittedTimeS=0;FixedTreeWindTimeS=-1;TreeWindStrength=15;
    FParse::Value(FCommandLine::Get(),TEXT("TTTreeWindClock="),FixedTreeWindTimeS);
    FParse::Value(FCommandLine::Get(),TEXT("TTTreeWindStrength="),TreeWindStrength);
    if(!FMath::IsFinite(FixedTreeWindTimeS)||!FMath::IsFinite(TreeWindStrength)||TreeWindStrength<0||TreeWindStrength>100){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_NATIVE_WIND_INVALID parameters"));return false;}
    const TCHAR* Paths[]={TEXT("/ProceduralVegetationEditor/SampleAssets/StarterContent/ConiferTree_01/PVE_Conifer_01"),TEXT("/ProceduralVegetationEditor/SampleAssets/StarterContent/DeciduousTree_01/PVE_Deciduous_Tree_01")};
    TArray<UInstancedSkinnedMeshComponent*> Groups;
    TArray<TSharedPtr<FJsonValue>> AssetRecords;NativeWindProvenance=MakeShared<FJsonObject>();
    for(const TCHAR* Path:Paths){
        auto* Mesh=LoadObject<USkeletalMesh>(nullptr,Path);
        if(!Mesh||!Mesh->GetAssetUserData<UDynamicWindSkeletalData>()){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_NATIVE_WIND_INVALID asset=%s"),Path);return false;}
        auto* Group=NewObject<UInstancedSkinnedMeshComponent>(this);Group->SetSkinnedAssetAndUpdate(Mesh);
        Group->SetTransformProvider(NewObject<UTruthDynamicWindData>(Group));Group->SetAnimationMinScreenSize(.01f);
        Group->SetMobility(EComponentMobility::Movable);Group->SetupAttachment(RootComponent);Group->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Group->RegisterComponent();SceneComponents.Add(Group);Groups.Add(Group);
        const bool HasNanite=Mesh->GetResourceForRendering()&&Mesh->GetResourceForRendering()->HasValidNaniteData();
        int32 Assembly=-1;
#if WITH_EDITOR
        Assembly=Mesh->IsNaniteAssembly()?1:0;
#endif
        auto Record=MakeShared<FJsonObject>();Record->SetStringField(TEXT("path"),Path);Record->SetStringField(TEXT("skeleton_guid"),Mesh->GetSkeleton()->GetGuid().ToString());
        Record->SetNumberField(TEXT("bones"),Mesh->GetRefSkeleton().GetNum());Record->SetBoolField(TEXT("nanite_data"),HasNanite);if(Assembly>=0)Record->SetBoolField(TEXT("nanite_assembly"),Assembly==1);
        AssetRecords.Add(MakeShared<FJsonValueObject>(Record));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_NATIVE_WIND_ASSET path=%s bones=%d nanite=%d assembly=%d"),Path,Mesh->GetRefSkeleton().GetNum(),HasNanite,Assembly);
    }
    for(const auto& Value:Instances){const auto Item=Value->AsObject();const auto& P=Item->GetArrayField(TEXT("position"));
        auto* Group=Groups[Item->GetStringField(TEXT("kind"))==TEXT("conifer")?0:1];const auto Bounds=Group->GetSkinnedAsset()->GetBounds();
        const double Scale=Item->GetNumberField(TEXT("height_m"))*100/FMath::Max(1.,double(Bounds.BoxExtent.Z*2));
        const double Width=Item->GetNumberField(TEXT("width_scale"));FVector Location(P[0]->AsNumber()*100,-P[1]->AsNumber()*100,0);
        Location.Z=RenderedTerrainHeight(Location.X,Location.Y)-5-(Bounds.Origin.Z-Bounds.BoxExtent.Z)*Scale;
        RecordTreeRoot(Item->GetStringField(TEXT("id")),Location,Scale,Bounds.Origin.Z-Bounds.BoxExtent.Z);
        Group->AddInstance(FTransform(FRotator(0,Item->GetNumberField(TEXT("yaw_deg")),0),Location,FVector(Scale*Width,Scale*Width,Scale)),0,true);++NativeWindTreeCount;
    }
    NativeWindTexture=LoadObject<UTexture>(nullptr,TEXT("/ProceduralVegetationEditor/SampleAssets/Materials/MaterialFunctions/Textures/T_WindNoise"));
    if(!NativeWindTexture||!GetWorld()->GetSubsystem<UTruthDynamicWindSubsystem>()){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_NATIVE_WIND_INVALID subsystem_or_noise"));return false;}
    bNativeWindActive=true;UpdateNativeWind(0);
    NativeWindProvenance->SetArrayField(TEXT("assets"),AssetRecords);NativeWindProvenance->SetStringField(TEXT("noise_texture"),NativeWindTexture->GetPathName());
    NativeWindProvenance->SetStringField(TEXT("asset_terms"),TEXT("Epic Procedural Vegetation Editor examples, Unreal Engine terms; not CC0"));
    NativeWindProvenance->SetStringField(TEXT("strength_units"),TEXT("uncalibrated engine artistic parameter, not metres per second"));
    NativeWindProvenance->SetArrayField(TEXT("direction_enu"),{MakeShared<FJsonValueNumber>(.9284767),MakeShared<FJsonValueNumber>(-.3713907),MakeShared<FJsonValueNumber>(0)});NativeWindProvenance->SetNumberField(TEXT("amplitude"),1);
    NativeWindProvenance->SetNumberField(TEXT("animation_min_screen_size"),.01);NativeWindProvenance->SetStringField(TEXT("adapter_version"),TEXT("TruthDynamicWind explicit-clock-v1"));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_NATIVE_WIND instances=%d strength=%.3f explicit_clock=1"),NativeWindTreeCount,TreeWindStrength);return true;
}

void ATruthSimulation::UpdateNativeWind(double TimeS) {
    if(!bNativeWindActive)return;
    const double Current=FixedTreeWindTimeS>=0?FixedTreeWindTimeS:TimeS;
    TreeWindPreviousTimeS=FixedTreeWindTimeS>=0?Current:(bDatasetRendering?TreeWindLastSubmittedTimeS:TreeWindTimeS);TreeWindTimeS=Current;
    FTruthDynamicWindParameters Params;Params.bUseExplicitClock=true;Params.EvaluationTime=float(Current);Params.PreviousEvaluationTime=float(TreeWindPreviousTimeS);
    Params.WindSpeed=TreeWindStrength;Params.WindAmplitude=1;Params.WindDirection=FVector(.9284767,.3713907,0);Params.WindTexture=NativeWindTexture;
    GetWorld()->GetSubsystem<UTruthDynamicWindSubsystem>()->UpdateWindParameters(Params);
}

#else   // built without Plugins/TruthDynamicWind (Epic-derived, not redistributable): trees use the material wind only
bool ATruthSimulation::BuildNativeWindVegetation(const TArray<TSharedPtr<FJsonValue>>&) {
    UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_NATIVE_WIND_UNAVAILABLE built without TruthDynamicWind"));return false;
}
void ATruthSimulation::UpdateNativeWind(double) {}
#endif
