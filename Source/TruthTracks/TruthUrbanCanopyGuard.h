#pragma once
// Original MIT. Optional urban-canopy policy guard; undeclared scenes unchanged.
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

inline bool ValidateTruthUrbanCanopy(const TSharedPtr<FJsonObject>& Scene,FString& Error,int32 ActualNativeTerrain=-1) {
    if(!Scene||!Scene->HasField(TEXT("urban_canopy_generation")))return true;
    const TSharedPtr<FJsonObject>* Declaration=nullptr;
    auto Reject=[&](const TCHAR* Reason){Error=Reason;return false;};
    if(!Scene->TryGetObjectField(TEXT("urban_canopy_generation"),Declaration)||!Declaration||!Declaration->IsValid())
        return Reject(TEXT("Urban canopy declaration is invalid. Reprepare the optional urban trees."));
    const auto& D=*Declaration;double Version=0,Maximum=0,Original=0,Added=0;bool Enabled=false;FString Palette,Terrain;
    auto Count=[&](const TCHAR* Key,double& Out,double Limit){return D->TryGetNumberField(Key,Out)&&FMath::IsFinite(Out)&&Out>=0&&Out<=Limit&&Out==FMath::FloorToDouble(Out);};
    const TSharedPtr<FJsonObject>* Vegetation=nullptr;const TArray<TSharedPtr<FJsonValue>>* Trees=nullptr;
    if(!D->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!D->TryGetBoolField(TEXT("enabled"),Enabled)||!Enabled||
       !D->TryGetStringField(TEXT("palette_mode"),Palette)||Palette!=TEXT("static_default")||
       !D->TryGetStringField(TEXT("terrain_mode"),Terrain)||(Terrain!=TEXT("runtime")&&Terrain!=TEXT("native"))||
       !Count(TEXT("maximum_additions"),Maximum,512)||!Count(TEXT("existing_rows_preserved"),Original,100000)||!Count(TEXT("additions"),Added,512)||Added>Maximum||
       !Scene->TryGetObjectField(TEXT("vegetation"),Vegetation)||!(*Vegetation)->TryGetArrayField(TEXT("instances"),Trees)||Trees->Num()!=Original+Added)
        return Reject(TEXT("Urban canopy metadata or bounded tree counts do not match the scene. Reprepare the optional urban trees."));
    if(D->HasField(TEXT("same_mesh_sway"))) {
        const TSharedPtr<FJsonObject>* Mode=nullptr,*Catalog=nullptr;double ModeVersion=0,Strength=0;bool Pending=true,Extra=false;FString Model,File,Hash;
        if(!D->TryGetObjectField(TEXT("same_mesh_sway"),Mode)||!(*Mode)->TryGetNumberField(TEXT("schema_version"),ModeVersion)||ModeVersion!=1||
           !(*Mode)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("height_squared_two_sine_v1")||!(*Mode)->TryGetNumberField(TEXT("strength_maximum"),Strength)||Strength!=1||
           !(*Mode)->TryGetBoolField(TEXT("extra_radial_clearance"),Extra)||!Extra||!(*Mode)->TryGetBoolField(TEXT("material_authoring_and_native_integration_pending"),Pending)||Pending||
           !(*Mode)->TryGetObjectField(TEXT("material_catalog"),Catalog)||!(*Catalog)->TryGetStringField(TEXT("file"),File)||File!=TEXT("data/assets/urban_canopy_sway_v1.json")||
           !(*Catalog)->TryGetStringField(TEXT("sha256"),Hash)||Hash.Len()!=64)return Reject(TEXT("Urban tree sway is not fully prepared. Bind audited same-mesh materials and freshly expanded clearance."));
        for(int32 I=int32(Original);I<Trees->Num();++I) {
            const auto Tree=(*Trees)[I]->AsObject();const TSharedPtr<FJsonObject>* Evidence=nullptr,*Clearance=nullptr;double Height=0,Padding=0,SourcePadding=0;
            if(!Tree||!Tree->TryGetNumberField(TEXT("height_m"),Height)||!Tree->TryGetObjectField(TEXT("urban_canopy"),Evidence)||!(*Evidence)->TryGetObjectField(TEXT("clearance"),Clearance)||
               !(*Clearance)->TryGetNumberField(TEXT("wind_padding_m"),Padding)||!FMath::IsFinite(Padding)||FMath::Abs(Padding-FMath::Min(.12,.008*Height))>1e-8||
               !(*Clearance)->TryGetNumberField(TEXT("source_padding_m"),SourcePadding)||!FMath::IsFinite(SourcePadding)||SourcePadding<.25)
                return Reject(TEXT("Urban tree sway crown clearance is missing its separate bounded motion allowance. Reprepare the optional trees."));
        }
    }
    const TCHAR* Command=FCommandLine::Get();
    if(FParse::Param(Command,TEXT("TTNativeWind")))
        return Reject(TEXT("These optional urban trees were cleared for the static tree palette. Disable native tree wind or reprepare with matching wind-asset bounds."));
    if(FParse::Param(Command,TEXT("TTLegacyTreeShapes"))||FParse::Param(Command,TEXT("TTLegacyWarmTrees")))
        return Reject(TEXT("These optional urban trees require the default tree shapes. Remove the legacy tree-shape override or reprepare matching bounds."));
    if(ActualNativeTerrain>=0&&Terrain!=(ActualNativeTerrain?TEXT("native"):TEXT("runtime")))
        return Reject(TEXT("Urban tree support uses a different terrain mode. Reprepare the optional urban trees for the active terrain."));
    return true;
}
