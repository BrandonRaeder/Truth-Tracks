// Original TruthTracks implementation, MIT. Unreal remains external.
// Desktop matched-fog profile; inactive launches leave the renderer unchanged.
#include "TruthSimulation.h"
#include "Engine/DirectionalLight.h"
#include "Components/DirectionalLightComponent.h"
#include "Engine/ExponentialHeightFog.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "MaterialShared.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "HAL/IConsoleManager.h"
#include "HAL/FileManager.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
constexpr const TCHAR* SolarMaterialPath=TEXT("/Game/Materials/Diagnostics/M_TruthFogSolarProbe.M_TruthFogSolarProbe");
constexpr const TCHAR* OwnedPrefix=TEXT("TruthTracksFogSolarOwned");
constexpr float OwnedFadeCm=1.e9f,OwnedDisabledBrightness=1.f;
constexpr double SolarLn2=.69314718055994530942;

FString SolarLightingHash(const TArray<uint8>& Bytes) {
    uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}

bool SolarLightingMaterial(UMaterialInterface*& Material,TSharedPtr<FJsonObject>& Asset) {
    const FString AuditFile=FPaths::ProjectSavedDir()/TEXT("Diagnostics/fog_solar_probe/materials.json");
    if(IFileManager::Get().FileSize(*AuditFile)<=0||IFileManager::Get().FileSize(*AuditFile)>1024*1024)return false;
    FString Text;TSharedPtr<FJsonObject> Spec;const TSharedPtr<FJsonObject>* Materials=nullptr;const TSharedPtr<FJsonObject>* Record=nullptr;const TSharedPtr<FJsonObject>* Sources=nullptr;
    if(!FFileHelper::LoadFileToString(Text,*AuditFile)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Spec)||!Spec)return false;
    bool Passed=false;FString Version;
    if(!Spec->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Spec->TryGetStringField(TEXT("version"),Version)||Version!=TEXT("truthtracks_fog_solar_probe_materials_v1")||
       !Spec->TryGetObjectField(TEXT("materials"),Materials)||!(*Materials)->TryGetObjectField(TEXT("height_light_function"),Record)||!Spec->TryGetObjectField(TEXT("source_sha256"),Sources)||(*Sources)->Values.Num()!=3)return false;
    for(const TCHAR* Source:{TEXT("tmp/fog_solar_probe/tools/author_fog_solar_probe.py"),TEXT("tmp/fog_solar_probe/tools/audit_fog_solar_probe.py"),TEXT("tmp/fog_solar_probe/tools/fog_solar_probe_material.py")}) {
        FString Hash;TArray<uint8> Bytes;if(!(*Sources)->TryGetStringField(Source,Hash)||!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/Source))||Bytes.Num()>1024*1024||SolarLightingHash(Bytes)!=Hash)return false;
    }
    FString Path,File,Hash;const FString ExpectedFile=TEXT("Content/Materials/Diagnostics/M_TruthFogSolarProbe.uasset");TArray<uint8> Bytes;
    if(!(*Record)->TryGetStringField(TEXT("path"),Path)||Path!=SolarMaterialPath||!(*Record)->TryGetStringField(TEXT("file"),File)||File!=ExpectedFile||!(*Record)->TryGetStringField(TEXT("sha256"),Hash)||
       !FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/File))||Bytes.IsEmpty()||Bytes.Num()>4*1024*1024||SolarLightingHash(Bytes)!=Hash)return false;
    Material=LoadObject<UMaterialInterface>(nullptr,SolarMaterialPath);if(!Material||!Material->GetMaterial()||Material->GetMaterial()->MaterialDomain!=MD_LightFunction)return false;
    Material->EnsureIsComplete();if(!Material->IsComplete())return false;auto* Resource=Material->GetMaterial()->GetMaterialResource(GMaxRHIShaderPlatform);
    if(!Resource||Resource->MaterialIsLightFunctionAtlasCompatible_GameThread())return false;
    Asset=*Record;return true;
}

bool SolarLightingOwned(UDirectionalLightComponent* Light) {
    auto* MID=Cast<UMaterialInstanceDynamic>(Light->LightFunctionMaterial);
    return MID&&MID->GetOuter()==Light&&MID->GetName().StartsWith(OwnedPrefix)&&MID->Parent&&MID->Parent->GetPathName()==SolarMaterialPath;
}
}

bool ATruthSimulation::UpdateFogSolarLighting() {
    const auto* Profile=IConsoleManager::Get().FindConsoleVariable(TEXT("r.TruthFogSolar.Profile"));
    if(!Profile||Profile->GetInt()!=1)return true; // No component, material or state changes while opt-in profile is inactive.
    auto Fail=[&](const FString& Error){SetStatus(TEXT("Fog solar lighting: ")+Error);UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FOG_SOLAR_LIGHTING_REJECTED %s"),*Error);return false;};
    for(auto It=FogSolarSavedFadeControls.CreateIterator();It;++It)if(!It.Key().IsValid())It.RemoveCurrent();

    TArray<UExponentialHeightFogComponent*> Fogs;
    for(TActorIterator<AExponentialHeightFog> It(GetWorld());It;++It) {
        auto* Fog=It->GetComponent();if(Fog&&Fog->IsRegistered()&&Fog->IsVisible()&&!It->IsHidden())Fogs.Add(Fog);
    }
    if(Fogs.Num()>1)return Fail(TEXT("The matched shader profile requires exactly one visible exponential-fog component; no light functions were changed."));
    auto* Fog=Fogs.IsEmpty()?nullptr:Fogs[0];
    const bool Active=Fog&&Fog->FogDensity>0;
    if(Fog&&(!FMath::IsFinite(Fog->FogDensity)||Fog->FogDensity<0||!FMath::IsFinite(Fog->FogHeightFalloff)||Fog->FogHeightFalloff<=0||
       Fog->SecondFogData.FogDensity!=0||!FMath::IsFinite(Fog->GetComponentLocation().Z)||Fog->VolumetricFogExtinctionScale!=float(2*SolarLn2*SolarLn2)))
        return Fail(TEXT("Actual fog density/falloff/reference, zero second layer or matched 2*ln(2)^2 volumetric scale invariant failed; existing light functions were preserved."));

    TArray<UDirectionalLightComponent*> Lights;int32 Counts[2]={0,0};
    for(TActorIterator<ADirectionalLight> It(GetWorld());It;++It) {
        auto* Light=Cast<UDirectionalLightComponent>(It->GetLightComponent());
        if(!Light||!Light->IsRegistered()||!Light->bAtmosphereSunLight||Light->AtmosphereSunLightIndex<0||Light->AtmosphereSunLightIndex>1)continue;
        if(++Counts[Light->AtmosphereSunLightIndex]>1)return Fail(TEXT("Duplicate atmosphere sun/moon index; existing light functions were preserved."));Lights.Add(Light);
    }
    if(Active&&Lights.IsEmpty())return Fail(TEXT("No actual atmosphere sun/moon directional component is available."));
    for(auto* Light:Lights)if(SolarLightingOwned(Light)&&!FogSolarSavedFadeControls.Contains(TWeakObjectPtr<UDirectionalLightComponent>(Light)))
        return Fail(TEXT("An owned-looking light function has no saved fade snapshot (for example after actor reinstancing). It was preserved; exact restoration cannot be inferred."));
    // Preflight all owned/unknown controls before changing any component.
    for(const auto& Entry:FogSolarSavedFadeControls)if(auto* Light=Entry.Key.Get()) {
        if(!SolarLightingOwned(Light)||Light->LightFunctionFadeDistance!=OwnedFadeCm||Light->DisabledBrightness!=OwnedDisabledBrightness)
            return Fail(TEXT("A previously owned light function or fade control was externally changed. It is preserved; clear the conflict before applying this profile."));
    }
    if(Active)for(auto* Light:Lights) {
        const TWeakObjectPtr<UDirectionalLightComponent> Key(Light);
        if(Light->LightFunctionMaterial&&(!FogSolarSavedFadeControls.Contains(Key)||!SolarLightingOwned(Light)))return Fail(TEXT("An atmosphere light already has an unowned light function. It was preserved; combining unknown extinction is unsupported."));
        if(!FMath::IsFinite(Light->LightFunctionFadeDistance)||!FMath::IsFinite(Light->DisabledBrightness)||!FMath::IsFinite(Light->GetForwardVector().Z))return Fail(TEXT("Actual light fade/direction controls are nonfinite."));
    }
    auto State=MakeShared<FJsonObject>();State->SetNumberField(TEXT("version"),1);State->SetNumberField(TEXT("actual_shader_profile"),1);State->SetBoolField(TEXT("enabled"),Active);
    State->SetStringField(TEXT("scope"),TEXT("Verified original non-atlas light function on deferred opaque sun/moon lighting. Actual renderer fog units and light directions; separate shader profile handles SLW and volumetric direct in-scattering. Plane-parallel infinite-column horizon approximation; no changes to light tint/intensity, sky irradiance or view-path fog."));
    if(!Active) {
        for(const auto& Entry:FogSolarSavedFadeControls)if(auto* Light=Entry.Key.Get()) {
            Light->SetLightFunctionMaterial(nullptr);Light->SetLightFunctionFadeDistance(Entry.Value.X);Light->SetLightFunctionDisabledBrightness(Entry.Value.Y);
            if(Light->LightFunctionMaterial||Light->LightFunctionFadeDistance!=Entry.Value.X||Light->DisabledBrightness!=Entry.Value.Y)return Fail(TEXT("Owned light-function clear/fade restoration failed."));
        }
        FogSolarSavedFadeControls.Empty();if(EnvironmentManifest)EnvironmentManifest->SetObjectField(TEXT("fog_solar_opaque_lighting"),State);return true;
    }
    UMaterialInterface* Material=nullptr;TSharedPtr<FJsonObject> Asset;
    if(!SolarLightingMaterial(Material,Asset))return Fail(TEXT("Original non-atlas height light-function material, compiled state, package hash or author dependency audit failed."));
    const float RendererDensityCm=Fog->FogDensity/1000.f,RendererFalloffCm=Fog->FogHeightFalloff/1000.f,RendererReferenceCm=float(Fog->GetComponentLocation().Z);
    const float BetaPerM=float(100*SolarLn2*SolarLn2*double(RendererDensityCm));
    const float HeightM=float(1./(100*SolarLn2*double(RendererFalloffCm))),ReferenceM=RendererReferenceCm*.01f;
    if(!FMath::IsFinite(BetaPerM)||!FMath::IsFinite(HeightM)||!FMath::IsFinite(ReferenceM)||BetaPerM<=0||HeightM<=0)return Fail(TEXT("Actual float renderer profile cannot produce finite material units."));
    TArray<UMaterialInstanceDynamic*> Prepared;TArray<TSharedPtr<FJsonValue>> Rows;
    // Fresh instances are fully configured/read back before a component is
    // rebound, so a failed preflight cannot partially rewrite existing MIDs.
    for(auto* Light:Lights) {
        const FName Name=MakeUniqueObjectName(Light,UMaterialInstanceDynamic::StaticClass(),FName(OwnedPrefix));auto* MID=UMaterialInstanceDynamic::Create(Material,Light,Name);
        if(!MID||MID->Parent!=Material||MID->GetOuter()!=Light)return Fail(TEXT("Native owned material-instance parent/outer creation failed."));
        const float Mu=float(-Light->GetForwardVector().Z);const TMap<FName,float> Scalars={{TEXT("FogReferenceLocalM"),ReferenceM},{TEXT("FogBetaReferencePerM"),BetaPerM},{TEXT("FogScaleHeightM"),HeightM},{TEXT("LightSineElevation"),Mu}};
        auto Row=MakeShared<FJsonObject>(),Actual=MakeShared<FJsonObject>();
        for(const auto& Scalar:Scalars){MID->SetScalarParameterValue(Scalar.Key,Scalar.Value);float Value=0;if(!MID->GetScalarParameterValue(FMaterialParameterInfo(Scalar.Key),Value)||Value!=Scalar.Value)return Fail(TEXT("Actual material scalar readback differs from the renderer profile."));Actual->SetNumberField(Scalar.Key.ToString(),Value);}
        Row->SetStringField(TEXT("light"),Light->GetPathName());Row->SetNumberField(TEXT("atmosphere_index"),Light->AtmosphereSunLightIndex);Row->SetStringField(TEXT("material_instance"),MID->GetPathName());Row->SetStringField(TEXT("parent_material"),Material->GetPathName());Row->SetObjectField(TEXT("actual_scalars"),Actual);
        Rows.Add(MakeShared<FJsonValueObject>(Row));Prepared.Add(MID);
    }
    for(int32 I=0;I<Lights.Num();++I) {
        auto* Light=Lights[I];const TWeakObjectPtr<UDirectionalLightComponent> Key(Light);
        if(!FogSolarSavedFadeControls.Contains(Key))FogSolarSavedFadeControls.Add(Key,FVector2f(Light->LightFunctionFadeDistance,Light->DisabledBrightness));
        Light->SetLightFunctionFadeDistance(OwnedFadeCm);Light->SetLightFunctionDisabledBrightness(OwnedDisabledBrightness);Light->SetLightFunctionMaterial(Prepared[I]);
        if(Light->LightFunctionMaterial!=Prepared[I]||!SolarLightingOwned(Light)||Light->LightFunctionFadeDistance!=OwnedFadeCm||Light->DisabledBrightness!=OwnedDisabledBrightness)return Fail(TEXT("Owned light binding/fade property readback failed."));
        const auto Saved=FogSolarSavedFadeControls.FindChecked(Key);const auto Row=Rows[I]->AsObject();Row->SetNumberField(TEXT("actual_fade_distance_cm"),Light->LightFunctionFadeDistance);Row->SetNumberField(TEXT("actual_disabled_brightness"),Light->DisabledBrightness);Row->SetNumberField(TEXT("saved_original_fade_distance_cm"),Saved.X);Row->SetNumberField(TEXT("saved_original_disabled_brightness"),Saved.Y);
    }
    State->SetObjectField(TEXT("material_asset"),Asset);State->SetArrayField(TEXT("lights"),Rows);State->SetStringField(TEXT("fog_component"),Fog->GetPathName());
    State->SetNumberField(TEXT("actual_renderer_density_per_cm"),RendererDensityCm);State->SetNumberField(TEXT("actual_renderer_falloff_log2_per_cm"),RendererFalloffCm);State->SetNumberField(TEXT("actual_renderer_reference_z_cm"),RendererReferenceCm);State->SetNumberField(TEXT("owned_fade_distance_cm"),OwnedFadeCm);
    if(EnvironmentManifest)EnvironmentManifest->SetObjectField(TEXT("fog_solar_opaque_lighting"),State);return true;
}
