#pragma once
// Original MIT. Selected-option cache guard; actual profile binding is separate.
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
inline bool ValidateTruthRequestedGroundAlbedo(const TSharedPtr<FJsonObject>& Scene,bool Requested,FString& Error){
    if(!Requested)return true;
    auto Fail=[&](){Error=TEXT("This cached scene has not completed natural ground shading. Prepare the GPS location again, or clear the option before loading it.");return false;};
    const TSharedPtr<FJsonObject>* S=nullptr;double Version=0;FString Model,Mode,File,Hash;
    if(!Scene||!Scene->TryGetObjectField(TEXT("ground_albedo"),S)||!(*S)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1||!(*S)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("scan_anchored_macro_albedo_v1")||!(*S)->TryGetStringField(TEXT("terrain_mode"),Mode)||Mode!=TEXT("runtime")||!(*S)->TryGetStringField(TEXT("file"),File)||File.IsEmpty()||!(*S)->TryGetStringField(TEXT("sha256"),Hash)||Hash.Len()!=64)return Fail();
    for(TCHAR C:Hash)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return Fail();return true;
}
