// Original MIT. Regional building material binding; v1 wall/roof appearance paths remain unchanged.
#include "TruthBuildingMaterialV2.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "Engine/Texture.h"

namespace truthbuildingv2 {
UMaterialInstanceDynamic* MakeFromSpec(UObject* Outer,const TSharedPtr<FJsonObject>& SpecObject,bool Roof);
UMaterialInstanceDynamic* Make(UObject* Outer,const TSharedPtr<FJsonObject>& Detail,bool Roof) {
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Detail||!Detail->TryGetObjectField(TEXT("material_v2"),Spec))return nullptr;
    return MakeFromSpec(Outer,*Spec,Roof);
}

UMaterialInstanceDynamic* MakeContext(UObject* Outer,const TSharedPtr<FJsonObject>& Scene,const FString& V1Role,bool Roof) {
    const TSharedPtr<FJsonObject> *Root=nullptr,*Roles=nullptr,*Kind=nullptr,*Spec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("building_material_v2"),Root)||!(*Root)->TryGetObjectField(TEXT("context_roles"),Roles)||
       !(*Roles)->TryGetObjectField(Roof?TEXT("roof"):TEXT("wall"),Kind)||!(*Kind)->TryGetObjectField(V1Role,Spec))return nullptr;
    auto* Dynamic=MakeFromSpec(Outer,*Spec,Roof);
    if(Dynamic&&!Roof&&V1Role!=TEXT("glass"))Dynamic->SetScalarParameterValue(TEXT("ContextWindows"),1); // procedural windows on merged context walls
    if(Dynamic&&!Roof&&V1Role==TEXT("glass")&&Scene->HasField(TEXT("building_typology_v1")))Dynamic->SetScalarParameterValue(TEXT("ContextCurtain"),1); // typology v1 curtain grid
    return Dynamic;
}

UMaterialInstanceDynamic* MakeFromSpec(UObject* Outer,const TSharedPtr<FJsonObject>& SpecObject,bool Roof) {
    const TSharedPtr<FJsonObject>* Spec=&SpecObject;
    UMaterialInterface* Parent=nullptr;FString Master;
    // roof imagery v1: an optional derived master (same texture parameters) under /Game/Buildings/, else the v2 default
    if((*Spec)->TryGetStringField(TEXT("master"),Master)&&Master.StartsWith(TEXT("/Game/Buildings/"))&&!Master.Contains(TEXT("..")))Parent=LoadObject<UMaterialInterface>(nullptr,*Master);
    if(!Parent)Parent=LoadObject<UMaterialInterface>(nullptr,Roof?TEXT("/Game/Buildings/MaterialV2/M_RoofV2.M_RoofV2"):TEXT("/Game/Buildings/MaterialV2/M_WallV2.M_WallV2"));
    if(!Parent)return nullptr;
    UTexture* Textures[3]={nullptr,nullptr,nullptr};const TCHAR* Keys[3]={TEXT("color_texture"),TEXT("normal_texture"),TEXT("roughness_texture")};
    for(int32 I=0;I<3;++I){FString Path;if(!(*Spec)->TryGetStringField(Keys[I],Path)||!(Textures[I]=LoadObject<UTexture>(nullptr,*Path))){
        if(I==2)continue; // roughness is optional (some scans ship without it); the master default is used
        UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_BUILDING_V2_TEXTURE_MISSING %s"),*Path);return nullptr;}}
    auto* Dynamic=UMaterialInstanceDynamic::Create(Parent,Outer);
    Dynamic->SetTextureParameterValue(TEXT("ColorTex"),Textures[0]);Dynamic->SetTextureParameterValue(TEXT("NormalTex"),Textures[1]);if(Textures[2])Dynamic->SetTextureParameterValue(TEXT("RoughTex"),Textures[2]);
    double Tile=2;(*Spec)->TryGetNumberField(TEXT("tile_m"),Tile);Dynamic->SetScalarParameterValue(TEXT("TileM"),float(FMath::Clamp(Tile,.2,20.)));
    const TArray<TSharedPtr<FJsonValue>>* Mul=nullptr;
    if((*Spec)->TryGetArrayField(TEXT("mul"),Mul)&&Mul->Num()==3)Dynamic->SetVectorParameterValue(TEXT("ColorMul"),FLinearColor((*Mul)[0]->AsNumber(),(*Mul)[1]->AsNumber(),(*Mul)[2]->AsNumber(),1));
    const TSharedPtr<FJsonObject> *Scalars=nullptr,*Vectors=nullptr;
    if((*Spec)->TryGetObjectField(TEXT("scalars"),Scalars))for(const auto& Pair:(*Scalars)->Values){double V=0;if(Pair.Value->TryGetNumber(V)&&FMath::IsFinite(V))Dynamic->SetScalarParameterValue(FName(*Pair.Key),float(FMath::Clamp(V,-1e6,1e6)));}
    if((*Spec)->TryGetObjectField(TEXT("vectors"),Vectors))for(const auto& Pair:(*Vectors)->Values){
        const TArray<TSharedPtr<FJsonValue>>* A=nullptr;double C[4]={0,0,0,0};
        if(!Pair.Value->TryGetArray(A)||A->Num()<3||A->Num()>4)continue;bool Ok=true;
        for(int32 I=0;I<A->Num();++I)Ok&=(*A)[I]->TryGetNumber(C[I])&&FMath::IsFinite(C[I]);
        if(Ok)Dynamic->SetVectorParameterValue(FName(*Pair.Key),FLinearColor(C[0],C[1],C[2],C[3]));
    }
    return Dynamic;
}
}
