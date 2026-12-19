// Original MIT. Seasons v1: see TruthSeasons.h and docs/SEASONS_V1.md.
#include "TruthSeasons.h"
#include "Engine/World.h"
#include "Materials/MaterialParameterCollection.h"
#include "Materials/MaterialParameterCollectionInstance.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include "Dom/JsonObject.h"

namespace {
constexpr const TCHAR* SeasonsMpcPath=TEXT("/Game/Materials/SeasonsV1/MPC_SeasonsV1.MPC_SeasonsV1");

struct FCrop {FString System;TArray<float> Stage,Height;TArray<FLinearColor> Colours;};
struct FState {
    bool bLoaded=false,bValid=false;FString Scene;
    TMap<FString,TArray<float>> Tables;
    float Events[4]={-400,-390,1000,1010};float Jitter=7,ShareBroadleaf=0,ShareNeedle=0,AreaShare=0,Red=1,Brown=.25,SnowOnVegetation=0,FernEvergreen=1;
    FLinearColor Dormant=FLinearColor(.30f,.24f,.13f),Green=FLinearColor(.075f,.125f,.035f);
    TMap<FString,FLinearColor> TypeDormant;TMap<FString,float> TypeC4;
    FString MainCrop;TMap<FString,FCrop> Crops;
    int32 ImageryDoy=196;float ImageryGrass=1,ImageryPresence=1,ImageryAutumn=0,ImageryCropStage=2;
};

FState& S() {static FState State;return State;}

TArray<float> Floats(const TSharedPtr<FJsonObject>& O,const TCHAR* Name) {
    TArray<float> Out;const TArray<TSharedPtr<FJsonValue>>* A=nullptr;
    if(O&&O->TryGetArrayField(Name,A))for(const auto& V:*A)Out.Add(float(V->AsNumber()));
    return Out;
}
FLinearColor Rgb(const TSharedPtr<FJsonObject>& O,const TCHAR* Name,const FLinearColor& Default) {
    const TArray<float> F=Floats(O,Name);return F.Num()>=3?FLinearColor(F[0],F[1],F[2]):Default;
}

const FState& Load() {
    FState& St=S();if(St.bLoaded)return St;St.bLoaded=true;
    FString Path;if(!FParse::Value(FCommandLine::Get(),TEXT("TTSeasons="),Path))return St;
    FString Text;TSharedPtr<FJsonObject> Root;
    if(!FFileHelper::LoadFileToString(Text,*Path)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Root)||!Root||
       Root->GetStringField(TEXT("version"))!=TEXT("truthtracks_seasons_v1")){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SEASONS_V1_INVALID %s"),*Path);return St;}
    const TSharedPtr<FJsonObject>* Model=nullptr;const TSharedPtr<FJsonObject>* Table=nullptr;const TSharedPtr<FJsonObject>* State=nullptr;
    if(!Root->TryGetObjectField(TEXT("model"),Model)||!(*Model)->TryGetObjectField(TEXT("table"),Table)||!Root->TryGetObjectField(TEXT("state"),State)){
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SEASONS_V1_INVALID keys"));return St;}
    Root->TryGetStringField(TEXT("scene"),St.Scene);
    for(const auto& Pair:(*Table)->Values){TArray<float> F=Floats(*Table,*FString(*Pair.Key));if(F.Num()==365)St.Tables.Add(FString(*Pair.Key),MoveTemp(F));}
    if(!St.Tables.Contains(TEXT("grass"))||!St.Tables.Contains(TEXT("presence"))){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SEASONS_V1_INVALID tables"));return St;}
    const TSharedPtr<FJsonObject>* Trees=nullptr;
    if((*Model)->TryGetObjectField(TEXT("trees"),Trees)) {
        const TArray<float> E=Floats(*Trees,TEXT("events_doy"));if(E.Num()==4)for(int32 I=0;I<4;++I)St.Events[I]=E[I];
        double V=0;
        if((*Trees)->TryGetNumberField(TEXT("jitter_days"),V))St.Jitter=float(V);
        if((*Trees)->TryGetNumberField(TEXT("share_broadleaf"),V))St.ShareBroadleaf=float(FMath::Clamp(V,0.,1.));
        if((*Trees)->TryGetNumberField(TEXT("share_needle"),V))St.ShareNeedle=float(FMath::Clamp(V,0.,1.));
        if((*Trees)->TryGetNumberField(TEXT("deciduous_area_share"),V))St.AreaShare=float(FMath::Clamp(V,0.,1.));
        if((*Trees)->TryGetNumberField(TEXT("red_share"),V))St.Red=float(FMath::Clamp(V,0.,5.));
        if((*Trees)->TryGetNumberField(TEXT("brown_bias"),V))St.Brown=float(FMath::Clamp(V,0.,1.));
    }
    const TSharedPtr<FJsonObject>* Grass=nullptr;
    if((*Model)->TryGetObjectField(TEXT("grass"),Grass)) {
        St.Dormant=Rgb(*Grass,TEXT("dormant"),St.Dormant);St.Green=Rgb(*Grass,TEXT("green"),St.Green);
        const TSharedPtr<FJsonObject>* Types=nullptr;
        if((*Grass)->TryGetObjectField(TEXT("types"),Types))for(const auto& Pair:(*Types)->Values)if(const auto O=Pair.Value->AsObject()){
            St.TypeDormant.Add(FString(*Pair.Key),Rgb(O,TEXT("dormant"),St.Dormant));double C4=0;O->TryGetNumberField(TEXT("c4"),C4);St.TypeC4.Add(FString(*Pair.Key),float(C4));}
    }
    const TSharedPtr<FJsonObject>* Ferns=nullptr;double FernEv=1;
    if((*Model)->TryGetObjectField(TEXT("ferns"),Ferns)&&(*Ferns)->TryGetNumberField(TEXT("evergreen_share"),FernEv))St.FernEvergreen=float(FMath::Clamp(FernEv,0.,1.));
    (*Model)->TryGetStringField(TEXT("main_crop"),St.MainCrop);
    const TSharedPtr<FJsonObject>* Crops=nullptr;
    if((*Model)->TryGetObjectField(TEXT("crops"),Crops))for(const auto& Pair:(*Crops)->Values)if(const auto O=Pair.Value->AsObject()){
        FCrop C;O->TryGetStringField(TEXT("system"),C.System);C.Stage=Floats(O,TEXT("stage"));C.Height=Floats(O,TEXT("height"));
        const TArray<TSharedPtr<FJsonValue>>* Cols=nullptr;
        if(O->TryGetArrayField(TEXT("colours"),Cols))for(const auto& V:*Cols){const auto& A=V->AsArray();if(A.Num()>=3)C.Colours.Add(FLinearColor(A[0]->AsNumber(),A[1]->AsNumber(),A[2]->AsNumber()));}
        if(C.Stage.Num()==365&&C.Height.Num()==365&&C.Colours.Num()==5)St.Crops.Add(FString(*Pair.Key),MoveTemp(C));
    }
    const TSharedPtr<FJsonObject>* Img=nullptr;
    if((*State)->TryGetObjectField(TEXT("imagery"),Img)) {
        double V=0;
        if((*Img)->TryGetNumberField(TEXT("doy"),V))St.ImageryDoy=FMath::Clamp(int32(V),1,365);
        if((*Img)->TryGetNumberField(TEXT("grass"),V))St.ImageryGrass=float(V);
        if((*Img)->TryGetNumberField(TEXT("presence"),V))St.ImageryPresence=float(V);
        if((*Img)->TryGetNumberField(TEXT("autumn"),V))St.ImageryAutumn=float(V);
        if((*Img)->TryGetNumberField(TEXT("crop_stage"),V))St.ImageryCropStage=float(V);
    }
    double Snow=0;if(Root->TryGetNumberField(TEXT("snow_on_vegetation"),Snow))St.SnowOnVegetation=float(FMath::Clamp(Snow,0.,1.));
    St.bValid=true;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SEASONS_V1_LOADED scene=%s events=%.0f/%.0f/%.0f/%.0f share=%.2f/%.2f area=%.2f imagery_doy=%d crops=%d"),*St.Scene,
        St.Events[0],St.Events[1],St.Events[2],St.Events[3],St.ShareBroadleaf,St.ShareNeedle,St.AreaShare,St.ImageryDoy,St.Crops.Num());
    return St;
}

int32 Doy(const FDateTime& Utc){return FMath::Clamp(Utc.GetDayOfYear(),1,365);}
float At(const TArray<float>& T,int32 D){return T.Num()==365?T[D-1]:0.f;}
float TableAt(const FState& St,const TCHAR* Name,int32 D,float Default){const TArray<float>* T=St.Tables.Find(Name);return T?At(*T,D):Default;}

FLinearColor StageColour(const FCrop& C,float Stage) {
    const float Sg=FMath::Clamp(Stage,0.f,4.f);const int32 I=FMath::Min(3,int32(Sg));const float F=Sg-I;
    return C.Colours[I]*(1-F)+C.Colours[I+1]*F;
}
float Lum(const FLinearColor& C){return .2126f*C.R+.7152f*C.G+.0722f*C.B;}
float GrassAt(const FState& St,const FString& Type,int32 D) {
    const float* C4=St.TypeC4.Find(Type);
    if(!C4)return TableAt(St,TEXT("grass"),D,1);
    return FMath::Lerp(TableAt(St,TEXT("c3"),D,1),TableAt(St,TEXT("c4"),D,1),*C4);
}
}

namespace truthseasons {
bool Active(){return Load().bValid;}
float FernEvergreenShare(){const FState& St=Load();return St.bValid?St.FernEvergreen:1.f;}
float BroadleafLeafPresence(const FDateTime& Utc) {
    const FState& St=Load();if(!St.bValid)return 1.f;
    return 1.f-St.ShareBroadleaf*(1.f-FMath::Clamp(TableAt(St,TEXT("presence"),Doy(Utc),1),0.f,1.f));
}

float Factor(const TCHAR* Table,const FDateTime& Utc,float Default) {
    const FState& St=Load();return St.bValid?TableAt(St,Table,Doy(Utc),Default):Default;
}

void Apply(UWorld* World,const FDateTime& Utc) {
    const FState& St=Load();if(!St.bValid||!World)return;
    UMaterialParameterCollection* Collection=LoadObject<UMaterialParameterCollection>(nullptr,SeasonsMpcPath);
    UMaterialParameterCollectionInstance* I=Collection?World->GetParameterCollectionInstance(Collection):nullptr;
    if(!I){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SEASONS_V1_MPC_MISSING %s (run tools/author_seasons_v1.py)"),SeasonsMpcPath);return;}
    const int32 D=Doy(Utc);
    // trees: event days relative to the render date, from the yearly cycle whose leaf season is centred nearest to it
    float Off=0,Best=1e9f;
    for(const float O:{-365.f,0.f,365.f}){const float C=FMath::Abs((St.Events[0]+St.Events[3])*.5f+O-D);if(C<Best){Best=C;Off=O;}}
    I->SetVectorParameterValue(TEXT("SnTree"),FLinearColor(St.Events[0]+Off-D,St.Events[1]+Off-D,St.Events[2]+Off-D,St.Events[3]+Off-D));
    I->SetVectorParameterValue(TEXT("SnTree2"),FLinearColor(St.ShareBroadleaf,St.ShareNeedle,St.Jitter,St.Red));
    const float EvergreenWinter=TableAt(St,TEXT("evergreen_winter"),D,0);
    I->SetVectorParameterValue(TEXT("SnTree3"),FLinearColor(EvergreenWinter,St.SnowOnVegetation,1,St.Brown));
    // ground: grass greenness delta, crop stage colours, deciduous canopy seen from above
    const float G=TableAt(St,TEXT("grass"),D,1);
    I->SetVectorParameterValue(TEXT("SnGrass"),FLinearColor(G-St.ImageryGrass,0,0,1));
    I->SetVectorParameterValue(TEXT("SnDormant"),St.Dormant);I->SetVectorParameterValue(TEXT("SnGreen"),St.Green);
    float Stage=-1,A12=0,A13=0;
    if(const FCrop* C=St.Crops.Find(St.MainCrop)) {
        Stage=At(C->Stage,D);
        const float S12=FMath::Clamp(St.ImageryCropStage,1.f,3.f);   // crop_green pixels: the imagery date's growing state
        const float S13=(St.ImageryCropStage<.8f||St.ImageryCropStage>3.5f)?St.ImageryCropStage:0.f;   // crop_bare pixels: bare / stubble
        const FLinearColor Target=StageColour(*C,Stage);
        A12=FMath::Clamp(FMath::Abs(Stage-S12)*1.5f,0.f,1.f);A13=FMath::Clamp(FMath::Abs(Stage-S13)*1.5f,0.f,1.f);
        I->SetVectorParameterValue(TEXT("SnCropA"),FLinearColor(Target.R,Target.G,Target.B,A12));
        I->SetVectorParameterValue(TEXT("SnCropB"),FLinearColor(Target.R,Target.G,Target.B,A13));
        I->SetVectorParameterValue(TEXT("SnCropL"),FLinearColor(Lum(StageColour(*C,S12)),Lum(StageColour(*C,S13)),0,0));
    }
    const float P=TableAt(St,TEXT("presence"),D,1),A=TableAt(St,TEXT("autumn"),D,0);
    const float Bare=St.AreaShare*FMath::Max(0.f,St.ImageryPresence-P),Autumn=St.AreaShare*FMath::Max(0.f,A-St.ImageryAutumn)*P,
                Greener=St.AreaShare*FMath::Max(0.f,P-St.ImageryPresence)*(1-A);
    I->SetVectorParameterValue(TEXT("SnCanopy"),FLinearColor(Bare,Autumn,Greener,1));
    // ferns (understory v2 / shrub ferns, SeasonKind 4): die-back 0..1 from the fern factor (0.2 dormant .. 1 full), evergreen share
    const float FernDieback=FMath::Clamp((.95f-TableAt(St,TEXT("fern"),D,1))/.75f,0.f,1.f);
    I->SetVectorParameterValue(TEXT("SnFern"),FLinearColor(FernDieback,St.FernEvergreen,0,1));
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SEASONS_V1_APPLY doy=%d imagery_doy=%d tree_rel=%.0f/%.0f/%.0f/%.0f grass=%.2f(img %.2f) crop=%s stage=%.2f a12=%.2f a13=%.2f canopy_bare=%.2f autumn=%.2f green=%.2f evergreen_winter=%.2f snow_veg=%.2f fern_dieback=%.2f fern_evergreen=%.2f"),
        D,St.ImageryDoy,St.Events[0]+Off-D,St.Events[1]+Off-D,St.Events[2]+Off-D,St.Events[3]+Off-D,G,St.ImageryGrass,*St.MainCrop,Stage,A12,A13,Bare,Autumn,Greener,EvergreenWinter,St.SnowOnVegetation,FernDieback,St.FernEvergreen);
}

FScatter Scatter(const FString& Species,const FDateTime& Utc) {
    FScatter Out;const FState& St=Load();if(!St.bValid)return Out;const int32 D=Doy(Utc);
    if(Species.StartsWith(TEXT("grass_"))) {   // per-instance clump colour is the imagery date's; move it to the render date's greenness
        const float Gi=GrassAt(St,Species,St.ImageryDoy),Gr=GrassAt(St,Species,D);
        const FLinearColor* Dm=St.TypeDormant.Find(Species);const FLinearColor Dormant=Dm?*Dm:St.Dormant;
        const FLinearColor Ci=Dormant*(1-Gi)+St.Green*Gi,Cr=Dormant*(1-Gr)+St.Green*Gr;
        if(FMath::Abs(Gr-Gi)>.02f){Out.bTint=true;Out.Tint=FLinearColor(Cr.R/FMath::Max(Ci.R,1e-3f),Cr.G/FMath::Max(Ci.G,1e-3f),Cr.B/FMath::Max(Ci.B,1e-3f),1);}
        return Out;
    }
    const FCrop* C=St.Crops.Find(Species);
    if(!C)return Out;   // rice (paddy_v1 state), vines, hay: unchanged
    const float Stage=At(C->Stage,D),H=At(C->Height,D);
    if(Stage<.8f||Stage>=3.5f||H<.08f){Out.bSkip=true;return Out;}   // tilled / emerging / harvested: the ground shows soil, rows or stubble
    Out.Height=FMath::Clamp(H,.15f,1.f);
    // green -> ripe: crop meshes carry their own (green) texture; tint by the stage colour ratio
    if(Stage>2.f){const FLinearColor R=C->Colours[3],Gc=C->Colours[2];const float F=FMath::Clamp(Stage-2.f,0.f,1.f);
        Out.bTint=true;Out.Tint=FLinearColor(FMath::Lerp(1.f,FMath::Min(4.f,R.R/Gc.R),F),FMath::Lerp(1.f,FMath::Min(4.f,R.G/Gc.G),F),FMath::Lerp(1.f,FMath::Min(4.f,R.B/Gc.B),F),1);}
    return Out;
}
}
