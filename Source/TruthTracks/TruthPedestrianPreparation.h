#pragma once
// Original MIT. UI request guard only; actual geometry admission stays separate.
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

inline bool ValidateTruthRequestedFootways(const TSharedPtr<FJsonObject>& Scene,bool Requested,FString& Error) {
    if(!Requested)return true;
    auto Fail=[&](){Error=TEXT("This cached scene has not completed the selected mapped-footway option. Prepare the GPS location again, or clear the option before loading it.");return false;};
    if(!Scene)return Fail();
    const TSharedPtr<FJsonObject>* Layer=nullptr;double Version=0;FString Model,Mode;
    if(Scene->TryGetObjectField(TEXT("pedestrian_surfaces"),Layer)) {
        const TSharedPtr<FJsonObject> *Ground=nullptr,*Appearance=nullptr;FString AppearanceModel,File,Hash;double AppearanceVersion=0;
        if(!Scene->TryGetObjectField(TEXT("ground_materials"),Ground)||!(*Ground)->TryGetObjectField(TEXT("appearance_coverage"),Appearance)||
           !(*Appearance)->TryGetNumberField(TEXT("schema_version"),AppearanceVersion)||AppearanceVersion!=1||
           !(*Appearance)->TryGetStringField(TEXT("model"),AppearanceModel)||AppearanceModel!=TEXT("retained_pre_footway_ground_roles_v1")||
           !(*Appearance)->TryGetStringField(TEXT("file"),File)||File.IsEmpty()||!(*Appearance)->TryGetStringField(TEXT("sha256"),Hash)||Hash.Len()!=64)return Fail();
        return ((*Layer)->TryGetNumberField(TEXT("schema_version"),Version)&&Version==1&&
            (*Layer)->TryGetStringField(TEXT("model"),Model)&&Model==TEXT("mapped_linear_footways_v1")&&
            (*Layer)->TryGetStringField(TEXT("terrain_mode"),Mode)&&Mode==TEXT("runtime"))||Fail();
    }
    const TSharedPtr<FJsonObject>* Empty=nullptr;double Option=0,Ways=-1;bool Checked=false,Rebuilt=true;FString Status;
    if(!Scene->TryGetObjectField(TEXT("pedestrian_surface_preparation"),Empty)||
       !(*Empty)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||
       !(*Empty)->TryGetNumberField(TEXT("option_version"),Option)||Option!=2||
       !(*Empty)->TryGetBoolField(TEXT("requested"),Checked)||!Checked||
       !(*Empty)->TryGetStringField(TEXT("terrain_mode"),Mode)||Mode!=TEXT("runtime")||
       !(*Empty)->TryGetStringField(TEXT("status"),Status)||(Status!=TEXT("checked_no_eligible_paths")&&Status!=TEXT("checked_no_supported_paths"))||
       !(*Empty)->TryGetNumberField(TEXT("ways"),Ways)||Ways!=0||
       !(*Empty)->TryGetBoolField(TEXT("mask_regeneration_performed"),Rebuilt)||Rebuilt)return Fail();
    return true;
}
