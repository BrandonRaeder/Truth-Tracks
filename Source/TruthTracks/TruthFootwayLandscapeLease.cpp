// Original MIT. Existing SceneComponents destruction releases before BuildTerrain.
#include "TruthFootwayLandscapeLease.h"
#include "Landscape.h"
#include "LandscapeComponent.h"
#include "Engine/Texture2D.h"
#include "Dom/JsonObject.h"
#include "UObject/UnrealType.h"

bool TruthFootwayNonNanite(const ALandscape* Landscape) {
    if(!Landscape)return false;
    const auto* Flag=FindFProperty<FBoolProperty>(Landscape->GetClass(),TEXT("bEnableNanite"));
    return Flag&&!Flag->GetPropertyValue_InContainer(Landscape);
}

bool UTruthFootwayLandscapeLease::Acquire(ALandscape* InLandscape) {
    if(bHeld||!InLandscape||!TruthFootwayNonNanite(InLandscape)||InLandscape->LandscapeComponents.IsEmpty())return false;
    Landscape=InLandscape;PriorMaxLOD=InLandscape->MaxLODLevel;
    for(ULandscapeComponent* C:InLandscape->LandscapeComponents){if(!C||!C->GetHeightmap()){Components.Empty();PriorForcedLOD.Empty();Landscape.Reset();return false;}Components.Add(C);PriorForcedLOD.Add(C->ForcedLOD);}
    TSet<UTexture2D*> UniqueHeightmaps;for(auto C:Components){auto* T=C->GetHeightmap();if(!UniqueHeightmaps.Contains(T)){UniqueHeightmaps.Add(T);Heightmaps.Add(T);PriorForceResident.Add(T->bForceMiplevelsToBeResident);PriorIgnoreBias.Add(T->bIgnoreStreamingMipBias);}}
    bHeld=true;for(auto T:Heightmaps){T->bForceMiplevelsToBeResident=true;T->bIgnoreStreamingMipBias=true;T->WaitForStreaming();if(T->GetNumResidentMips()!=T->GetNumMips())return false;}
    InLandscape->MaxLODLevel=0;for(auto C:Components)C->SetForcedLOD(0);InLandscape->MarkComponentsRenderStateDirty();return IsHeld();
}
bool UTruthFootwayLandscapeLease::IsHeld() const {
    if(!bHeld||!Landscape.IsValid()||!TruthFootwayNonNanite(Landscape.Get())||Landscape->MaxLODLevel!=0||Components.Num()!=Landscape->LandscapeComponents.Num())return false;
    for(int32 I=0;I<Components.Num();++I)if(!Components[I].IsValid()||Components[I]->ForcedLOD!=0||!Landscape->LandscapeComponents.Contains(Components[I].Get()))return false;
    for(auto T:Heightmaps)if(!T.IsValid()||!T->bForceMiplevelsToBeResident||!T->bIgnoreStreamingMipBias||T->GetNumResidentMips()!=T->GetNumMips())return false;
    return true;
}
bool UTruthFootwayLandscapeLease::IsHeldFor(const ALandscape* InLandscape) const {
    return Landscape.Get()==InLandscape&&IsHeld();
}
TSharedPtr<FJsonObject> UTruthFootwayLandscapeLease::Describe() const {
    auto R=MakeShared<FJsonObject>();R->SetBoolField(TEXT("held"),IsHeld());R->SetNumberField(TEXT("actual_max_lod"),Landscape.IsValid()?Landscape->MaxLODLevel:-2);R->SetNumberField(TEXT("prior_max_lod"),PriorMaxLOD);R->SetNumberField(TEXT("components"),Components.Num());TArray<TSharedPtr<FJsonValue>> A;for(int32 I=0;I<Components.Num();++I){auto C=MakeShared<FJsonObject>();C->SetNumberField(TEXT("actual_forced_lod"),Components[I].IsValid()?Components[I]->ForcedLOD:-2);C->SetNumberField(TEXT("prior_forced_lod"),PriorForcedLOD[I]);A.Add(MakeShared<FJsonValueObject>(C));}R->SetArrayField(TEXT("component_lods"),A);TArray<TSharedPtr<FJsonValue>> Textures;for(auto T:Heightmaps){auto C=MakeShared<FJsonObject>();C->SetStringField(TEXT("path"),T.IsValid()?T->GetPathName():TEXT("missing"));C->SetNumberField(TEXT("resident_mips"),T.IsValid()?T->GetNumResidentMips():-1);C->SetNumberField(TEXT("total_mips"),T.IsValid()?T->GetNumMips():-1);Textures.Add(MakeShared<FJsonValueObject>(C));}R->SetArrayField(TEXT("heightmap_residency"),Textures);R->SetStringField(TEXT("release"),TEXT("SceneComponents OnUnregister/OnComponentDestroyed, before next BuildTerrain. Restore only LOD/texture residency flags still owned."));return R;
}
void UTruthFootwayLandscapeLease::Release() {
    if(!bHeld)return;bHeld=false;bool Restored=Landscape.IsValid();
    if(Landscape.IsValid()){if(Landscape->MaxLODLevel==0)Landscape->MaxLODLevel=PriorMaxLOD;else Restored=false;for(int32 I=0;I<Components.Num();++I){if(Components[I].IsValid()&&Components[I]->ForcedLOD==0)Components[I]->SetForcedLOD(PriorForcedLOD[I]);else Restored=false;}Landscape->MarkComponentsRenderStateDirty();}
    for(int32 I=0;I<Heightmaps.Num();++I){if(Heightmaps[I].IsValid()){if(Heightmaps[I]->bForceMiplevelsToBeResident)Heightmaps[I]->bForceMiplevelsToBeResident=PriorForceResident[I];else Restored=false;if(Heightmaps[I]->bIgnoreStreamingMipBias)Heightmaps[I]->bIgnoreStreamingMipBias=PriorIgnoreBias[I];else Restored=false;}else Restored=false;}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FOOTWAY_LOD_RELEASE owner_alive=%d restored_owned_values=%d max_lod=%d prior_max_lod=%d components=%d heightmaps=%d"),Landscape.IsValid(),Restored,Landscape.IsValid()?Landscape->MaxLODLevel:-2,PriorMaxLOD,Components.Num(),Heightmaps.Num());
    Components.Empty();PriorForcedLOD.Empty();Heightmaps.Empty();PriorForceResident.Empty();PriorIgnoreBias.Empty();Landscape.Reset();
}
void UTruthFootwayLandscapeLease::OnUnregister(){Release();Super::OnUnregister();}
void UTruthFootwayLandscapeLease::OnComponentDestroyed(bool bDestroyingHierarchy){Release();Super::OnComponentDestroyed(bDestroyingHierarchy);}
