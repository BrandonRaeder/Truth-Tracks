// Original MIT. Wildlife layer runtime (wildlife_v1): loads a prepared wildlife file (tools/prepare_wildlife_v1.py: habitat raster,
// regional species priors, groups, landing spots, thermals), the imported asset manifest (data/assets/wildlife_v1/
// wildlife_assets_v1.json: CC0 procedural animals baked to vertex-animation textures, tools/bake_wildlife_v1_blender.py +
// tools/import_wildlife_v1.py), runs the deterministic truthwild::FSim and draws every animal as one instance of its model's
// instanced component. Opt-in: -TTWildlife=<data/wildlife/*_wildlife_v1.json> (or scene key wildlife_v1.file).
// Replay contract (as crowds): state = pure function of (prepared file, asset manifest, seed, UTC, coordinates, time); threats are the
// crowd pedestrians (a private copy of the crowd simulation evaluated at every wildlife step: identical states, no rewinds of the
// rendered crowd) and the replayed lane-traffic vehicles (exact paths + schedules at the step time).
// Animation (as crowd v3/v4): per-instance custom data 0-4 = (rowA, rowB, tAB, rowC, wC) blend two adjacent frames of the state's clip
// and a cross-faded pose, 5-9 = the previous update's values (previous-frame WPO -> per-vertex motion vectors), 10 = colour variant
// tile, 11-13 = tint. Locomotion phase = travelled distance / (clip stride x instance scale): feet stay planted.
// Leashed dogs: pure function of their owner's crowd state (truthwild::LeashPose); owners are crowd adults picked by a regional
// owner_share prior (hash of agent id + seed).
// Outputs: wildlife_tracks.csv (leading columns = crowd_tracks.csv schema), run_manifest "wildlife", per-sample checksums in the log,
// label info for TruthLabels.cpp (class per model component, per-instance track id and pose-dependent local box).
#include "TruthSimulation.h"
#include "TruthCrowdSim.h"
#include "TruthWildlifeSim.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "HAL/FileManager.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

truthcrowd::FSim* TruthCrowdSimOf(FTruthCrowd* Crowd);   // TruthCrowd.cpp

namespace {
constexpr int32 NumWildFloats=22;   // 0-4 pose, 5-9 previous pose, 10 variant, 11-13 tint, 14-17 gait variants (turn row offset / weight, settle row offset / weight), 18-21 previous
constexpr int32 NumWildPose=9;
struct FWClip {int32 Row=-1,Count=0;bool bDistance=false;double Stride=1,Rate=1,Speed=1,Turn=0;};
struct FWModel {
    FString Key;UStaticMesh* Mesh=nullptr;UInstancedStaticMeshComponent* Ism=nullptr;int32 Count=0;
    TMap<FString,FWClip> Clips;TArray<FBox> FrameBounds;TArray<FString> Variants;double Length=1,Width=.4,Height=1,Wingspan=0;bool bBird=false;
    TSet<int32> HybridGroundRows;bool bHybrid=false;   // v3 bird hybrid: rows of the ground clips (the other bird is shown in the flight clips)
    const FWClip* Find(std::initializer_list<const TCHAR*> Names) const {for(const TCHAR* N:Names)if(const FWClip* C=Clips.Find(N))return C;return nullptr;}
};
struct FWDog {int32 Agent=-1;FString Id;truthwild::FLeashParams P;int32 Model=-1,Slot=0;float Scale=1;uint8 Variant=0;float Tint[3]={1,1,1};};
FString WildSha(const TArray<uint8>& Bytes){uint8 H[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),H);return BytesToHex(H,SHA256_DIGEST_LENGTH).ToLower();}
double Smooth01W(double X){X=FMath::Clamp(X,0.,1.);return X*X*(3-2*X);}
uint64 WildHash(uint64 A,uint64 B){uint64 X=A*0x9E3779B97F4A7C15ULL^(B+0x632BE59BD9B4E019ULL+(A<<6)+(A>>2));X^=X>>31;X*=0xBF58476D1CE4E5B9ULL;X^=X>>27;return X;}
double WildU(uint64 A,uint64 B){return double(WildHash(A,B)>>11)*(1.0/9007199254740992.0);}
}

// Threats at a wildlife step time: a private copy of the crowd simulation (never rewinds the rendered crowd) + replayed vehicles.
struct FWildThreatSource:truthwild::IWildThreats {
    TUniquePtr<truthcrowd::FSim> Crowd;const std::vector<truthtraffic::Path>* Paths=nullptr;int32 People=0,Vehicles=0;
    void Get(double TimeS,TArray<truthwild::FThreat>& Out) override {
        if(Crowd&&Crowd->Agents.Num()) {
            Crowd->EvaluateTo(FMath::Max(0.,TimeS-Crowd->Config.Dt));   // current crowd state = this step time
            for(const auto& A:Crowd->Agents){if(A.Mode==truthcrowd::EMode::Inside)continue;truthwild::FThreat T;T.P=A.Pos;T.V=(A.Pos-A.PrevPos)/Crowd->Config.Dt;T.R=A.bCyclist?.8f:.3f;T.Kind=A.bCyclist?1:0;Out.Add(T);++People;}
        }
        if(Paths)for(const auto& P:*Paths) {
            if(!P.scheduled())continue;double S=0,V=0;P.scheduleAt(TimeS,S,V);if(S<0)continue;
            const auto Pose=P.at(S);const auto U=Pose.tangent.unit();truthwild::FThreat T;T.P=FVector2D(Pose.position.x,Pose.position.y);T.V=FVector2D(U.x*V,U.y*V);T.R=1.6f;T.Kind=1;Out.Add(T);++Vehicles;
        }
    }
};

struct FTruthWildlife {
    truthwild::FSim Sim;FWildThreatSource Threats;
    TArray<FWModel> Models;TArray<int32> SpeciesModel;TArray<FString> SpeciesKey,SpeciesClass;TArray<int32> AnimalModel,AnimalSlot;
    TArray<FString> SimKey,SimClass;TArray<int32> SimModel;   // per simulated species (Config.Species order)
    TArray<FString> GroupKey;TArray<FWDog> Dogs;int32 DogSpecies=-1;double OwnerShare=0;
    TArray<FTransform> LastXf;TArray<TArray<float>> LastVat;TArray<uint8> LastVisible;TArray<int8> LastSide;   // per instance (animals, then dogs)
    TArray<FBox> InstBox;TArray<FString> InstGroup;TMap<const UPrimitiveComponent*,int32> ModelOfIsm;TArray<TArray<int32>> SlotInstance; // per model: slot -> instance
    FString File,FileHash,FileText,GridHash,AssetsPath,AssetsHash,AssetsPathV3,AssetsHashV3,Summary;TArray<FString> V3Models;TSharedPtr<FJsonObject> Doc;
    TUniquePtr<FArchive> Tracks;double LastTime=-1;int32 GroupsPrepared=0,GroupsActive=0;double LocalSolarHour=12,SunElevationDeg=30;int32 DayOfYear=172;
    int64 InitialChecksum=0;double InitSeconds=0;TArray<FString> Skipped;
};

void ATruthSimulation::DestroyWildlife() {
    if(!Wildlife)return;
    for(auto& M:Wildlife->Models)if(M.Ism){SceneComponents.Remove(M.Ism);M.Ism->DestroyComponent();}
    Wildlife.Reset();
}

namespace {
// Activity factor at the clip's solar time (mirror of tools/wildlife_sim_harness.py activity_factor / seasonal).
double WildActivity(const FString& Kind,double SunEl,int32 Doy,double Lat,double ColdestC) {
    const double Day=FMath::Clamp((SunEl+2.)/10.,0.,1.);
    if(Kind==TEXT("diurnal")||Kind==TEXT("diurnal_wild"))return .08+.92*Day;
    if(Kind==TEXT("diurnal_thermal"))return .05+.95*Day*FMath::Clamp((SunEl-15.)/15.,0.,1.);
    if(Kind==TEXT("crepuscular")){const double Twi=FMath::Exp(-FMath::Square((SunEl-2.)/9.));return .25+.1*Day+.65*Twi;}
    if(Kind==TEXT("cathemeral"))return .5+.2*Day;
    if(Kind==TEXT("dusk_roost"))return FMath::Exp(-FMath::Square((SunEl-1.5)/4.5));   // wildlife v2: starling murmurations around sunset
    if(Kind==TEXT("livestock")){if(ColdestC< -3){const bool Winter=Lat>=0?(Doy<60||Doy>335):(Doy>152&&Doy<244);if(Winter)return .15;}return 1.;}
    return 1.;
}
bool WildFrozen(double Lat,int32 Doy,double ColdestC){if(ColdestC>=-3)return false;return Lat>=0?(Doy<60||Doy>335):(Doy>152&&Doy<244);}
// wildlife v2 seasons (mirror of tools/wildlife_sim_harness.py seasonal): summer visitors are absent in the local winter half outside
// tropical climates; winter flocks (starling roosts) are present Oct-Mar north / Apr-Sep south (always in the tropics).
double WildSeason(const FString& Season,double Lat,int32 Doy,double ColdestC,const FString& Koppen) {
    const bool Tropical=Koppen.StartsWith(TEXT("A"));
    if(Season==TEXT("absent_frozen"))return WildFrozen(Lat,Doy,ColdestC)?0.:1.;
    if(Season==TEXT("summer_visitor")){if(Tropical)return 1.;const bool Winter=Lat>=0?(Doy<60||Doy>305):(Doy>121&&Doy<244);return Winter?0.:1.;}
    if(Season==TEXT("winter_flocks")){if(Tropical)return 1.;const bool Cold=Lat>=0?(Doy<91||Doy>273):(Doy>90&&Doy<274);return Cold?1.:.15;}
    return 1.;
}
}

bool ATruthSimulation::LoadWildlife(bool Recording) {
    DestroyWildlife();
    FString Requested;
    if(!FParse::Value(FCommandLine::Get(),TEXT("TTWildlife="),Requested)) {
        const TSharedPtr<FJsonObject>* Key=nullptr;
        if(!LoadedScene||!LoadedScene->TryGetObjectField(TEXT("wildlife_v1"),Key)||!(*Key)->TryGetStringField(TEXT("file"),Requested)) {
            // Interactive demo only: the wildlife layer prepared next to the scene (tools/prepare_wildlife_v1.py output name).
            const FString Sidecar=TEXT("data/wildlife/")+FPaths::GetBaseFilename(LoadedScenePath)+TEXT("_wildlife_v1.json");
            if(bAutoTest||bVisualTest||bDatasetTest||FParse::Param(FCommandLine::Get(),TEXT("TTWorldOnly"))||!FPaths::FileExists(FPaths::ProjectDir()/Sidecar))return true;
            Requested=Sidecar;
        }
    }
    const double T0=FPlatformTime::Seconds();
    auto Fail=[&](const FString& Why){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WILDLIFE_INVALID %s"),*Why);SetStatus(TEXT("Wildlife layer rejected: ")+Why);Wildlife.Reset();return false;};
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    const FString Path=FPaths::IsRelative(Requested)?FPaths::ConvertRelativePathToFull(Root/Requested):Requested;
    auto W=MakeShared<FTruthWildlife>();W->File=Path;
    TArray<uint8> Bytes;
    if(IFileManager::Get().FileSize(*Path)>64ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||!FFileHelper::LoadFileToString(W->FileText,*Path)||
       !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(W->FileText),W->Doc)||!W->Doc)return Fail(TEXT("unreadable wildlife file ")+Path);
    W->FileHash=WildSha(Bytes);const auto& D=W->Doc;FString Model;
    if(!D->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("wildlife_v1"))return Fail(TEXT("model"));
    // Scene binding: name + origin (the scene file changes often for unrelated layers; tools/prepare_wildlife_v1.py --check reports staleness).
    {const auto S=D->GetObjectField(TEXT("scene"));const auto O=S->GetObjectField(TEXT("origin"));
     if(FMath::Abs(O->GetNumberField(TEXT("latitude"))-Latitude)>1e-6||FMath::Abs(O->GetNumberField(TEXT("longitude"))-Longitude)>1e-6)
         return Fail(FString::Printf(TEXT("prepared for origin %.6f,%.6f, loaded scene origin is %.6f,%.6f"),O->GetNumberField(TEXT("latitude")),O->GetNumberField(TEXT("longitude")),Latitude,Longitude));
     FString Sha;S->TryGetStringField(TEXT("sha256"),Sha);FTCHARToUTF8 U(*LoadedSceneText);TArray<uint8> SB;SB.Append(reinterpret_cast<const uint8*>(U.Get()),U.Length());
     if(Sha!=WildSha(SB))UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WILDLIFE_SCENE_CHANGED prepared=%s (scene edited since preparation; habitat inputs: tools/prepare_wildlife_v1.py --check)"),*Sha);}
    // Habitat raster.
    auto& G=W->Sim.Grid;
    {const auto Gj=D->GetObjectField(TEXT("grid"));TArray<uint8> GB;const FString GF=Root/Gj->GetStringField(TEXT("file"));
     if(!FFileHelper::LoadFileToArray(GB,*GF)||WildSha(GB)!=Gj->GetStringField(TEXT("sha256")))return Fail(TEXT("grid raster hash"));
     G.X0=Gj->GetNumberField(TEXT("x0"));G.Y0=Gj->GetNumberField(TEXT("y0"));G.Cell=Gj->GetNumberField(TEXT("cell_m"));G.W=int32(Gj->GetNumberField(TEXT("width")));G.H=int32(Gj->GetNumberField(TEXT("height")));
     const int64 N=int64(G.W)*G.H;if(GB.Num()!=N*14)return Fail(TEXT("grid raster size"));
     G.Ground.SetNumUninitialized(N);G.Level.SetNumUninitialized(N);G.Top.SetNumUninitialized(N);G.Hab.SetNumUninitialized(N);G.Flags.SetNumUninitialized(N);
     FMemory::Memcpy(G.Ground.GetData(),GB.GetData(),N*4);FMemory::Memcpy(G.Level.GetData(),GB.GetData()+N*4,N*4);FMemory::Memcpy(G.Top.GetData(),GB.GetData()+N*8,N*4);
     FMemory::Memcpy(G.Hab.GetData(),GB.GetData()+N*12,N);FMemory::Memcpy(G.Flags.GetData(),GB.GetData()+N*13,N);W->GridHash=WildSha(GB);}
    // Asset manifest.
    W->AssetsPath=Root/TEXT("data/assets/wildlife_v1/wildlife_assets_v1.json");
    TArray<uint8> AB;FString AText;TSharedPtr<FJsonObject> Assets;
    if(!FFileHelper::LoadFileToArray(AB,*W->AssetsPath)||!FFileHelper::LoadFileToString(AText,*W->AssetsPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(AText),Assets)||!Assets)return Fail(TEXT("wildlife asset manifest (run tools/import_wildlife_v1.py)"));
    W->AssetsHash=WildSha(AB);
    const auto ModelsJ=Assets->GetObjectField(TEXT("models"));const bool VerifyPackages=!FParse::Param(FCommandLine::Get(),TEXT("TTWildlifeSkipPackageHash"));
    // Wildlife v3 (docs/WILDLIFE_V3.md): fitted third-party meshes replace the procedural model of the same key (same record layout);
    // -TTWildlifeProcedural keeps the procedural v1/v2 models; a v3 mesh that fails to load falls back to its procedural model.
    TSharedPtr<FJsonObject> ModelsV3;
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTWildlifeProcedural"))){
        const FString P3=Root/TEXT("data/assets/wildlife_v3/wildlife_assets_v3.json");TArray<uint8> B3;FString T3;TSharedPtr<FJsonObject> A3;const TSharedPtr<FJsonObject>* M3=nullptr;
        if(FFileHelper::LoadFileToArray(B3,*P3)&&FFileHelper::LoadFileToString(T3,*P3)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(T3),A3)&&A3&&A3->TryGetObjectField(TEXT("models"),M3)){
            ModelsV3=*M3;W->AssetsPathV3=P3;W->AssetsHashV3=WildSha(B3);}}
    TMap<FString,int32> ModelIndex;
    auto UseModel=[&](const FString& Key)->int32{
        if(const int32* I=ModelIndex.Find(Key))return *I;
        const TSharedPtr<FJsonObject>* R=nullptr;bool V3=ModelsV3.IsValid()&&ModelsV3->TryGetObjectField(Key,R);
        if(V3){FString Mp;(*R)->TryGetStringField(TEXT("mesh"),Mp);if(!LoadObject<UStaticMesh>(nullptr,*Mp)){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_WILDLIFE_V3_FALLBACK %s"),*Key);V3=false;R=nullptr;}}
        if(!V3&&!ModelsJ->TryGetObjectField(Key,R))return -1;
        if(V3)W->V3Models.AddUnique(Key);
        FWModel M;M.Key=Key;
        if(VerifyPackages){TArray<uint8> PB;if(!FFileHelper::LoadFileToArray(PB,*(Root/(*R)->GetStringField(TEXT("package"))))||WildSha(PB)!=(*R)->GetStringField(TEXT("package_sha256"))){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_WILDLIFE_PACKAGE_HASH %s"),*Key);return -2;}}
        M.Mesh=LoadObject<UStaticMesh>(nullptr,*(*R)->GetStringField(TEXT("mesh")));if(!M.Mesh)return -2;
        for(const auto& KV:(*R)->GetObjectField(TEXT("clips"))->Values){const auto C=KV.Value->AsObject();FWClip X;X.Row=int32(C->GetNumberField(TEXT("row")));X.Count=int32(C->GetNumberField(TEXT("count")));
            FString Kind;C->TryGetStringField(TEXT("kind"),Kind);X.bDistance=Kind==TEXT("distance");C->TryGetNumberField(TEXT("stride_m"),X.Stride);C->TryGetNumberField(TEXT("rate_hz"),X.Rate);C->TryGetNumberField(TEXT("speed_mps"),X.Speed);C->TryGetNumberField(TEXT("turn_rad"),X.Turn);
            if(X.bDistance&&X.Stride<=.01)X.Stride=1;M.Clips.Add(FString(KV.Key),X);}
        for(const auto& V:(*R)->GetArrayField(TEXT("frame_bounds_cm"))){const auto& B=V->AsArray();M.FrameBounds.Add(FBox(FVector(B[0]->AsNumber(),B[1]->AsNumber(),B[2]->AsNumber()),FVector(B[3]->AsNumber(),B[4]->AsNumber(),B[5]->AsNumber())));}
        const auto Dm=(*R)->GetObjectField(TEXT("dims_m"));Dm->TryGetNumberField(TEXT("length"),M.Length);Dm->TryGetNumberField(TEXT("width"),M.Width);Dm->TryGetNumberField(TEXT("height"),M.Height);Dm->TryGetNumberField(TEXT("wingspan"),M.Wingspan);
        FString Bc;(*R)->TryGetStringField(TEXT("body_class"),Bc);M.bBird=Bc==TEXT("bird");
        {const TSharedPtr<FJsonObject>* Hy=nullptr;if((*R)->TryGetObjectField(TEXT("hybrid"),Hy)){M.bHybrid=true;
         for(const auto& V:(*Hy)->GetArrayField(TEXT("ground_clips")))if(const FWClip* C=M.Clips.Find(V->AsString()))for(int32 K=0;K<C->Count;++K)M.HybridGroundRows.Add(C->Row+K);}}
        {const TSharedPtr<FJsonObject>* BcObj=nullptr;if((*R)->TryGetObjectField(TEXT("base_color"),BcObj))for(const auto& V:(*BcObj)->GetArrayField(TEXT("variants")))M.Variants.Add(V->AsString());}
        const int32 I=W->Models.Add(MoveTemp(M));ModelIndex.Add(Key,I);return I;};
    // Species -> sim parameters (mirror of tools/wildlife_sim_harness.py species_rows).
    static const TCHAR* Habitats[truthwild::NumHabitats]={TEXT("none"),TEXT("building"),TEXT("carriageway"),TEXT("paved"),TEXT("urban_green"),TEXT("pasture"),TEXT("grassland"),TEXT("cropland"),TEXT("shrub"),TEXT("forest"),
        TEXT("wetland"),TEXT("bare"),TEXT("beach"),TEXT("snow"),TEXT("water_shallow"),TEXT("water_deep"),TEXT("sea")};
    auto Num=[](const TSharedPtr<FJsonObject>& O,const TCHAR* K,double Def){double V=Def;if(O)O->TryGetNumberField(K,V);return V;};
    auto Pair=[](const TSharedPtr<FJsonObject>& O,const TCHAR* K,double A,double B,double& OutA,double& OutB){OutA=A;OutB=B;const TArray<TSharedPtr<FJsonValue>>* Arr=nullptr;if(O&&O->TryGetArrayField(K,Arr)&&Arr->Num()==2){OutA=(*Arr)[0]->AsNumber();OutB=(*Arr)[1]->AsNumber();}};
    auto Obj=[](const TSharedPtr<FJsonObject>& O,const TCHAR* K)->TSharedPtr<FJsonObject>{const TSharedPtr<FJsonObject>* R=nullptr;return O&&O->TryGetObjectField(K,R)?*R:TSharedPtr<FJsonObject>();};
    truthwild::FConfig Config;TMap<FString,int32> SpeciesIndex;TMap<FString,FString> SpeciesActivity,SpeciesSeason;
    const TSharedPtr<FJsonObject> Climate=Obj(D,TEXT("climate"));const double Coldest=Climate?Num(Climate,TEXT("coldest_month_c"),10):10.;
    FString KoppenCode;if(Climate)Climate->TryGetStringField(TEXT("koppen_code"),KoppenCode);
    for(const auto& KV:D->GetObjectField(TEXT("species"))->Values) {
        const FString Key(KV.Key);const auto E=KV.Value->AsObject();FString Beh,Label,ModelKey,Fallback;E->TryGetStringField(TEXT("behaviour"),Beh);E->TryGetStringField(TEXT("label_class"),Label);
        E->TryGetStringField(TEXT("model"),ModelKey);E->TryGetStringField(TEXT("fallback_model"),Fallback);
        int32 Mi=UseModel(ModelKey);if(Mi==-1&&!Fallback.IsEmpty())Mi=UseModel(Fallback);
        if(Mi==-2)return Fail(TEXT("cannot load wildlife model for ")+Key);
        if(Mi<0){W->Skipped.Add(Key+TEXT(" (no model ")+ModelKey+TEXT(")"));continue;}
        const FWModel& M=W->Models[Mi];
        if(Beh==TEXT("leash_dog")){W->DogSpecies=Mi;W->OwnerShare=Num(E,TEXT("owner_share"),.02);
            W->SpeciesKey.Add(Key);W->SpeciesClass.Add(Label);W->SpeciesModel.Add(Mi);SpeciesIndex.Add(Key,-1);continue;}
        static const TMap<FString,uint8> BehMap={{TEXT("ground_flock_bird"),0},{TEXT("coastal_bird"),1},{TEXT("soaring_bird"),2},{TEXT("water_bird"),3},{TEXT("wading_bird"),4},{TEXT("herd"),5},{TEXT("free_dog"),6},{TEXT("solitary_small"),7},
            {TEXT("aerial_hawker"),8},{TEXT("formation_bird"),9},{TEXT("murmuration"),10}};
        if(!BehMap.Contains(Beh)){W->Skipped.Add(Key+TEXT(" (behaviour ")+Beh+TEXT(")"));continue;}
        truthwild::FSpecies S;S.Behaviour=truthwild::EBehaviour(BehMap[Beh]);S.bBird=Label==TEXT("bird");
        const auto Sp=Obj(E,TEXT("speeds_mps")),Fl=Obj(E,TEXT("flee")),Fh=Obj(E,TEXT("flight")),Hd=Obj(E,TEXT("herd"));
        S.Walk=float(Num(Sp,TEXT("walk"),S.bBird?.5:1.));S.Trot=float(Num(Sp,TEXT("trot"),S.Walk*2.2));S.Run=float(Num(Sp,TEXT("run"),S.Trot*1.8));
        S.Fly=float(Num(Sp,TEXT("fly"),10.));S.Glide=float(Num(Sp,TEXT("glide"),0.));S.Swim=float(Num(Sp,TEXT("swim"),.4));
        S.FleePerson=float(Num(Fl,TEXT("person_m"),5));S.FleeVehicle=float(Num(Fl,TEXT("vehicle_m"),8));
        {FString Fm=TEXT("run");if(Fl)Fl->TryGetStringField(TEXT("mode"),Fm);S.FleeMode=Fm==TEXT("none")?0:Fm==TEXT("fly")?2:Fm==TEXT("swim")?3:1;}
        double A,B;Pair(Fh,TEXT("alt_m"),5,30,A,B);S.AltLo=float(A);S.AltHi=float(B);Pair(Fh,TEXT("flight_s"),10,40,A,B);S.FlightLo=float(A);S.FlightHi=float(B);
        S.SpontPerMin=float(Num(Fh,TEXT("spontaneous_per_min"),.05));S.SoarFraction=float(Num(Fh,TEXT("soar_fraction"),0));Pair(Fh,TEXT("thermal_radius_m"),25,50,A,B);S.ThermalRLo=float(A);S.ThermalRHi=float(B);
        {bool Aa=false;if(Fh)Fh->TryGetBoolField(TEXT("always_airborne"),Aa);S.bAlwaysAir=Aa;}
        {bool Bv=false;if(Fh&&Fh->TryGetBoolField(TEXT("transit"),Bv))S.bTransit=Bv;Bv=false;if(Fh&&Fh->TryGetBoolField(TEXT("circle_blocks"),Bv))S.bCircle=Bv;S.TurnG=float(Num(Fh,TEXT("turn_g"),1.5));}
        Pair(Hd,TEXT("spacing_m"),2,6,A,B);S.SpacingLo=float(A);S.SpacingHi=float(B);Pair(Hd,TEXT("graze_s"),30,120,A,B);S.GrazeLo=float(A);S.GrazeHi=float(B);
        Pair(Hd,TEXT("move_s"),6,25,A,B);S.MoveLo=float(A);S.MoveHi=float(B);S.LieFraction=float(Num(Hd,TEXT("lie_fraction"),0));
        {const FWClip* Wk=M.Find({TEXT("walk")});const FWClip* Tl=M.Find({TEXT("walk_turn_l")});
         if(Wk&&Tl&&Wk->bDistance&&FMath::Abs(Tl->Turn)>1e-3){S.GaitStride=float(Wk->Stride);S.TurnPerCycle=float(FMath::Abs(Tl->Turn));}}
        S.Length=float(M.Length);S.Wingspan=float(M.Wingspan);S.Radius=float(S.bBird?M.Length*.32:FMath::Max(M.Width*.5,M.Length*.2));
        auto Rate=[&](std::initializer_list<const TCHAR*> Names,double Def){const FWClip* C=M.Find(Names);return float(C&&C->Rate>0&&!C->bDistance?C->Rate:Def);};
        S.FlapHz=Rate({TEXT("flap")},5.);if(Fh&&Fh->HasField(TEXT("wingbeat_hz")))S.FlapHz=float(Num(Fh,TEXT("wingbeat_hz"),S.FlapHz));   // species sharing a modelS.GrazeHz=Rate({TEXT("graze"),TEXT("peck"),TEXT("sniff"),TEXT("dabble"),TEXT("feed"),TEXT("strike"),TEXT("browse")},.5);
        {const FWClip* St=M.Find({TEXT("stand")});S.StandHz=float(St&&St->Count>1&&St->Rate>0?St->Rate:.2);}S.SwimHz=Rate({TEXT("swim")},.6);
        S.bHasTrot=M.Clips.Contains(TEXT("trot"));S.bHasLie=M.Clips.Contains(TEXT("lie"))||M.Clips.Contains(TEXT("kneel"));S.bHasSit=M.Clips.Contains(TEXT("sit"));S.bHasSwim=M.Clips.Contains(TEXT("swim"));
        {const TArray<TSharedPtr<FJsonValue>>* Sc=nullptr;if(E->TryGetArrayField(TEXT("scale"),Sc)&&Sc->Num()==2){S.ScaleMean=(*Sc)[0]->AsNumber();S.ScaleSd=(*Sc)[1]->AsNumber();}}
        {const auto Vw=Obj(E,TEXT("variants")),Vs=Obj(E,TEXT("variant_scale"));double Sum=0;
         for(const FString& N:M.Variants){S.VariantW.Add(float(Num(Vw,*N,0)));S.VariantScale.Add(float(Num(Vs,*N,1)));Sum+=S.VariantW.Last();}
         if(M.Variants.IsEmpty()){S.VariantW.Add(1);S.VariantScale.Add(1);}else if(Sum<=0)for(auto& X:S.VariantW)X=1;}
        {const auto Hb=Obj(E,TEXT("habitat"));for(int32 H=0;H<truthwild::NumHabitats;++H)S.Pref[H]=float(Num(Hb,Habitats[H],0));}
        for(const auto& V:E->GetArrayField(TEXT("spots"))){const auto& P=V->AsArray();truthwild::FSpot X;X.XY=FVector2D(P[0]->AsNumber(),P[1]->AsNumber());X.Z=float(P[2]->AsNumber());X.Kind=uint8(P[3]->AsNumber());if(P.Num()>4)X.Dir=float(P[4]->AsNumber());S.Spots.Add(X);}
        {const TArray<TSharedPtr<FJsonValue>>* Th=nullptr;if(E->TryGetArrayField(TEXT("thermals"),Th))for(const auto& V:*Th){const auto& P=V->AsArray();S.Thermals.Add(truthwild::FV3(P[0]->AsNumber(),P[1]->AsNumber(),P[2]->AsNumber()));}}
        truthwild::FinalizeSpecies(S);
        FString Act=TEXT("diurnal"),Season;E->TryGetStringField(TEXT("activity"),Act);E->TryGetStringField(TEXT("season"),Season);SpeciesActivity.Add(Key,Act);SpeciesSeason.Add(Key,Season);
        SpeciesIndex.Add(Key,Config.Species.Num());Config.Species.Add(S);W->SpeciesKey.Add(Key);W->SpeciesClass.Add(Label);W->SpeciesModel.Add(Mi);
        W->SimKey.Add(Key);W->SimClass.Add(Label);W->SimModel.Add(Mi);
    }
    // Active groups at the clip's local solar time / season.
    W->LocalSolarHour=FMath::Fmod(EnvironmentUtc.GetHour()+EnvironmentUtc.GetMinute()/60.+Longitude/15.+48.,24.);W->DayOfYear=EnvironmentUtc.GetDayOfYear();
    {const double Decl=FMath::DegreesToRadians(23.44)*FMath::Sin(2*PI*(284.+W->DayOfYear)/365.);const double Ha=FMath::DegreesToRadians(15.*(W->LocalSolarHour-12.));const double La=FMath::DegreesToRadians(Latitude);
     W->SunElevationDeg=FMath::RadiansToDegrees(FMath::Asin(FMath::Sin(La)*FMath::Sin(Decl)+FMath::Cos(La)*FMath::Cos(Decl)*FMath::Cos(Ha)));}
    for(const auto& V:D->GetArrayField(TEXT("groups"))) {
        const auto O=V->AsObject();++W->GroupsPrepared;const FString Sk=O->GetStringField(TEXT("species"));const int32* Si=SpeciesIndex.Find(Sk);if(!Si||*Si<0)continue;
        double F=WildActivity(SpeciesActivity[Sk],W->SunElevationDeg,W->DayOfYear,Latitude,Coldest);
        F*=WildSeason(SpeciesSeason[Sk],Latitude,W->DayOfYear,Coldest,KoppenCode);
        if(FParse::Param(FCommandLine::Get(),TEXT("TTWildlifeAllGroups")))F=1;
        if(O->GetNumberField(TEXT("activity_rank"))>=F)continue;
        truthwild::FGroupDef Gd;Gd.Species=*Si;const auto& H=O->GetArrayField(TEXT("home"));Gd.Home=FVector2D(H[0]->AsNumber(),H[1]->AsNumber());
        Gd.PatchArea=float(O->GetNumberField(TEXT("patch_area_m2")));Gd.Size=int32(O->GetNumberField(TEXT("size")));Config.Groups.Add(Gd);W->GroupKey.Add(O->GetStringField(TEXT("id")));++W->GroupsActive;
    }
    int32 WSeed=Seed;FParse::Value(FCommandLine::Get(),TEXT("TTWildlifeSeed="),WSeed);Config.Seed=WSeed;Config.SunElevationDeg=W->SunElevationDeg;
    // Threats: private crowd copy + replayed lane-traffic schedules.
    truthcrowd::FSim* CrowdSim=TruthCrowdSimOf(Crowd.Get());
    if(CrowdSim&&CrowdSim->Agents.Num()&&!FParse::Param(FCommandLine::Get(),TEXT("TTWildlifeNoPeople")))W->Threats.Crowd=MakeUnique<truthcrowd::FSim>(*CrowdSim);
    if(bLaneTraffic&&!FParse::Param(FCommandLine::Get(),TEXT("TTWildlifeNoVehicles")))W->Threats.Paths=&TrafficPaths;
    W->Sim.Threats=&W->Threats;
    W->Sim.Init(Config);W->InitialChecksum=W->Sim.Checksum();
    // Leashed dogs: crowd adults by the regional owner share.
    if(W->DogSpecies>=0&&CrowdSim&&CrowdSim->Agents.Num()) {
        int32 DogSeed=WSeed;TSet<int32> GroupsWithDog;   // at most one dog per walking group (side-by-side owners would overlap their dogs)
        for(int32 I=0;I<CrowdSim->Agents.Num();++I) {
            const auto& A=CrowdSim->Agents[I];if(A.bCyclist||A.bChild)continue;
            if(CrowdSim->Config.Bodies.IsValidIndex(A.Body)&&CrowdSim->Config.Bodies[A.Body].AgeClass==0)continue;
            if(WildU(uint64(A.Id)+1,uint64(uint32(DogSeed))*7919+3)>=W->OwnerShare||GroupsWithDog.Contains(A.Group))continue;
            GroupsWithDog.Add(A.Group);
            FWDog Dg;Dg.Agent=I;Dg.Id=FString::Printf(TEXT("dog_crowd_%05d"),A.Id);Dg.Model=W->DogSpecies;
            const uint64 H=WildHash(uint64(A.Id)+11,uint64(uint32(DogSeed)));
            Dg.P.Length=1.+(H%1000)/1000.;Dg.P.Side=((H>>10)&1)?.45+((H>>11)%100)/200.:-(.45+((H>>11)%100)/200.);Dg.P.Phase=((H>>20)%6283)/1000.;Dg.P.Wander=.05+((H>>33)%60)/1000.;Dg.P.bSitter=((H>>40)%3)==0;
            Dg.Scale=float(FMath::Clamp(1.+.18*(WildU(H,1)*2-1)*1.7,.6,1.4));
            const FWModel& M=W->Models[Dg.Model];const auto Ds=Obj(Obj(D,TEXT("species")),TEXT("dog_leashed"));const auto Vw=Obj(Ds,TEXT("variants"));
            double Sum=0;for(const FString& N:M.Variants)Sum+=Num(Vw,*N,0);double X=WildU(H,2)*Sum;
            for(int32 V=0;V<M.Variants.Num();++V){X-=Num(Vw,*M.Variants[V],0);if(X<=0){Dg.Variant=uint8(V);break;}}
            const double L=.9+.2*WildU(H,3);Dg.Tint[0]=Dg.Tint[1]=Dg.Tint[2]=float(L);
            W->Dogs.Add(Dg);
        }
    }
    // Instanced components: one per model in use; instance slot per animal / dog.
    const FTransform Hidden(FQuat::Identity,FVector(0,0,-1e7),FVector(1e-3));
    W->AnimalModel.SetNum(W->Sim.Animals.Num());W->AnimalSlot.SetNum(W->Sim.Animals.Num());
    for(int32 I=0;I<W->Sim.Animals.Num();++I){const int32 Mi=W->SimModel[W->Sim.Animals[I].Species];W->AnimalModel[I]=Mi;W->AnimalSlot[I]=W->Models[Mi].Count++;}
    for(auto& Dg:W->Dogs)Dg.Slot=W->Models[Dg.Model].Count++;
    W->SlotInstance.SetNum(W->Models.Num());
    for(int32 Mi=0;Mi<W->Models.Num();++Mi) {
        auto& M=W->Models[Mi];W->SlotInstance[Mi].Init(-1,M.Count);if(!M.Count)continue;
        auto* Ism=NewObject<UInstancedStaticMeshComponent>(this);Ism->SetStaticMesh(M.Mesh);Ism->SetMobility(EComponentMobility::Movable);
        Ism->SetCollisionEnabled(ECollisionEnabled::NoCollision);Ism->SetCastShadow(true);Ism->NumCustomDataFloats=NumWildFloats;Ism->SetCanEverAffectNavigation(false);
        Ism->SetupAttachment(RootComponent);Ism->RegisterComponent();SceneComponents.Add(Ism);
        TArray<FTransform> Xf;Xf.Init(Hidden,M.Count);Ism->AddInstances(Xf,false,true);Ism->SetHasPerInstancePrevTransforms(true);M.Ism=Ism;W->ModelOfIsm.Add(Ism,Mi);
    }
    const int32 NI=W->Sim.Animals.Num()+W->Dogs.Num();
    W->LastXf.Init(FTransform::Identity,NI);W->LastVat.SetNum(NI);W->LastSide.Init(-1,NI);W->LastVisible.Init(0,NI);W->InstBox.Init(FBox(ForceInit),NI);W->InstGroup.SetNum(NI);
    for(int32 I=0;I<W->Sim.Animals.Num();++I){W->SlotInstance[W->AnimalModel[I]][W->AnimalSlot[I]]=I;W->InstGroup[I]=FString::Printf(TEXT("animal_%05d"),W->Sim.Animals[I].Id);}
    for(int32 K=0;K<W->Dogs.Num();++K){const int32 I=W->Sim.Animals.Num()+K;W->SlotInstance[W->Dogs[K].Model][W->Dogs[K].Slot]=I;W->InstGroup[I]=W->Dogs[K].Id;}
    W->InitSeconds=FPlatformTime::Seconds()-T0;Wildlife=W;
    {TMap<FString,int32> Per;for(const auto& A:W->Sim.Animals)Per.FindOrAdd(W->SimKey[A.Species])++;
     for(const auto& KV:Per)W->Summary+=FString::Printf(TEXT("%s:%d "),*KV.Key,KV.Value);if(W->Dogs.Num())W->Summary+=FString::Printf(TEXT("leashed_dogs:%d"),W->Dogs.Num());}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WILDLIFE_READY animals=%d dogs=%d groups=%d/%d species=%d models=%d solar_hour=%.2f sun_el=%.1f people_threats=%d vehicle_threats=%d init_s=%.2f checksum=%lld skipped=[%s] models=[%s] file=%s"),
        W->Sim.Animals.Num(),W->Dogs.Num(),W->GroupsActive,W->GroupsPrepared,Config.Species.Num(),W->Models.Num(),W->LocalSolarHour,W->SunElevationDeg,W->Threats.Crowd?1:0,W->Threats.Paths?1:0,W->InitSeconds,W->InitialChecksum,
        *FString::Join(W->Skipped,TEXT("; ")),*W->Summary,*Path);
    UpdateWildlife(0);
    return true;
}

namespace {
// VAT pose for one instance: (rowA, rowB, tAB, rowC, wC) and the local box of the rows in use.
void LoopRows(const FWClip& C,double Phase,int32& A,int32& B,double& T){const double F=FMath::Frac(Phase)*C.Count;const int32 I=FMath::Clamp(int32(F),0,C.Count-1);A=C.Row+I;B=C.Row+(C.Count>1?(I+1)%C.Count:I);T=C.Count>1?F-I:0.;}
const FWClip* StateClip(const FWModel& M,truthwild::EState S,double Speed) {
    using truthwild::EState;
    switch(S) {
        case EState::Walk:return M.Find({TEXT("walk"),TEXT("hop"),TEXT("crawl"),TEXT("trot")});
        case EState::Trot:return M.Find({TEXT("trot"),TEXT("walk"),TEXT("hop")});
        case EState::Run:return M.Find({TEXT("run"),TEXT("gallop"),TEXT("hop"),TEXT("trot"),TEXT("walk")});
        case EState::Graze:return M.Find({TEXT("graze"),TEXT("peck"),TEXT("sniff"),TEXT("dabble"),TEXT("feed"),TEXT("browse"),TEXT("strike"),TEXT("stand")});
        case EState::Lie:return M.Find({TEXT("lie"),TEXT("kneel"),TEXT("sit"),TEXT("stand")});
        case EState::Sit:return M.Find({TEXT("sit"),TEXT("lie"),TEXT("stand")});
        case EState::TakeOff:case EState::Fly:case EState::Land:case EState::Glide:return M.Find({TEXT("flap"),TEXT("glide"),TEXT("stand")});
        case EState::Swim:return M.Find({TEXT("swim"),TEXT("stand")});
        default:return M.Find({TEXT("stand"),TEXT("idle")});
    }
}
// Leashed dog position: the farthest point from the owner towards the leash pose that is on the owner's walkable corridors and not
// inside a building (binary search along owner -> dog: continuous while the corridor boundary moves smoothly).
FVector2D LeashClamp(const truthcrowd::FSim& CS,const truthwild::FGrid& G,const FVector2D& Owner,const FVector2D& Want,int32 Edge) {
    auto Ok=[&](const FVector2D& P){int32 E=Edge;return CS.Nav.Walkable(P,.15f,Edge,&E)&&G.HabAt(P)!=truthwild::HBuilding;};
    if(Ok(Want))return Want;double Lo=0,Hi=1;
    for(int32 It=0;It<10;++It){const double M=.5*(Lo+Hi);if(Ok(FMath::Lerp(Owner,Want,M)))Lo=M;else Hi=M;}
    return FMath::Lerp(Owner,Want,Lo);
}
struct FPose5 {float V[NumWildPose]={0,0,0,0,0,0,0,0,0};FBox Box=FBox(ForceInit);int8 Side=-1;};   // Side: hybrid bird shown (0 ground bird, 1 flight bird)
// Gait-variant motion of one step (wildlife v3 walk_turn_l / walk_turn_r / walk_settle, docs/WILDLIFE_V3.md): the travelled distance and
// the accumulated |heading change| both advance the walk phase; the turning share of that advance blends the walk into the pivoting
// variant (planted feet stay on the ground on curved paths), the slowing gait blends into the settle variant (swing feet set down).
struct FGaitMotion {double TurnDist=0,YawRate=0,StepSpeed=0,TurnK=0;};   // YawRate: signed ground yaw rate; StepSpeed: this step's travelled distance / dt; TurnK: sim turning share
FPose5 WildPose(const FWModel& M,truthwild::EState State,truthwild::EState From,double SinceSwitch,double Speed,double Gait,double ClipT,double GlideW,double Scale,const FGaitMotion& Gm=FGaitMotion()) {
    using truthwild::EState;FPose5 P;
    const FWClip* C=StateClip(M,State,Speed);if(!C)C=M.Clips.Num()?&M.Clips.CreateConstIterator().Value():nullptr;if(!C)return P;
    const FWClip* Walk=M.Find({TEXT("walk")});const FWClip* TurnL=M.Find({TEXT("walk_turn_l")});const FWClip* TurnR=M.Find({TEXT("walk_turn_r")});const FWClip* Settle=M.Find({TEXT("walk_settle")});
    auto WalkVariants=[&](const FWClip* X){return X&&X==Walk&&TurnL&&TurnR&&Settle&&TurnL->Count==X->Count&&TurnR->Count==X->Count&&Settle->Count==X->Count&&FMath::Abs(TurnL->Turn)>1e-3;};
    auto DistPhase=[&](const FWClip* X){double Ph=Gait/FMath::Max(.05,X->Stride*Scale);if(WalkVariants(X))Ph+=Gm.TurnDist/FMath::Abs(TurnL->Turn);return Ph;};
    int32 A=C->Row,B=C->Row;double T=0;
    const double Phase=C->bDistance?DistPhase(C):ClipT;
    LoopRows(*C,C->Count>1?Phase:0.,A,B,T);
    int32 Cr=A;double Wc=0;
    const bool Loco=State==EState::Walk||State==EState::Trot||State==EState::Run;
    const bool Air=State==EState::TakeOff||State==EState::Fly||State==EState::Land||State==EState::Glide;
    const FWClip* Stand=M.Find({TEXT("stand")});
    if(Air){const FWClip* Gl=M.Find({TEXT("glide")});if(Gl){Cr=Gl->Row;Wc=State==EState::TakeOff||State==EState::Land?0.:GlideW;}}
    else if(Loco&&WalkVariants(C)) {
        // turning share of the phase advance (FAnimal::TurnK: eased with gait progress in the simulation)
        const double Psi=FMath::Abs(TurnL->Turn);
        P.V[5]=float(((Gm.TurnK>=0?TurnL:TurnR)->Row)-C->Row);P.V[6]=float(FMath::Clamp(FMath::Abs(Gm.TurnK),0.,1.));
        // settle by the phase advance expressed as a walking speed (the step's own speed: the smoothed one lags when setting off)
        const double Equiv=FMath::Max(Speed,Gm.StepSpeed)+FMath::Abs(Gm.YawRate)*C->Stride*Scale/Psi;
        P.V[7]=float(Settle->Row-C->Row);P.V[8]=float(1.-Smooth01W(Equiv/FMath::Max(.08,.45*C->Speed*Scale)));
    }
    else if(Loco&&Stand){Cr=Stand->Row;Wc=1.-Smooth01W(Speed/FMath::Max(.08,.45*C->Speed*Scale));}
    // cross-fade from the previous state's clip (a distance clip at its own phase; a walk with variants from its settle pose)
    const double Fade=Air||From==EState::Lie||State==EState::Lie||From==EState::Sit||State==EState::Sit?.9:.4;
    if(SinceSwitch<Fade&&From!=State) {
        const FWClip* F=StateClip(M,From,Speed);
        if(F&&M.bHybrid&&M.HybridGroundRows.Contains(F->Row)!=M.HybridGroundRows.Contains(C->Row))F=nullptr;   // ground <-> flight bird: swap, no morph
        if(F&&F!=C){int32 Fa,Fb;double Ft;const FWClip* Fs=WalkVariants(F)&&!Loco?Settle:F;
            LoopRows(*Fs,F->bDistance?DistPhase(F):FMath::Frac(Phase),Fa,Fb,Ft);Cr=Ft<.5?Fa:Fb;Wc=1.-Smooth01W(SinceSwitch/Fade);}
    }
    P.V[0]=float(A);P.V[1]=float(B);P.V[2]=float(T);P.V[3]=float(Cr);P.V[4]=float(FMath::Clamp(Wc,0.,1.));
    if(M.bHybrid)P.Side=M.HybridGroundRows.Contains(A)?0:1;
    for(int32 R:{A,B,Cr})if(M.FrameBounds.IsValidIndex(R))P.Box+=M.FrameBounds[R];
    for(int32 K:{5,7})if(P.V[K+1]>0)for(int32 R:{A,B})if(M.FrameBounds.IsValidIndex(R+int32(P.V[K])))P.Box+=M.FrameBounds[R+int32(P.V[K])];
    return P;
}
}

void ATruthSimulation::UpdateWildlife(double TimeS) {
    if(!Wildlife)return;auto& W=*Wildlife;auto& Sim=W.Sim;
    Sim.EvaluateTo(FMath::Max(0.,TimeS));W.LastTime=TimeS;
    const double Alpha=Sim.Alpha(FMath::Max(0.,TimeS));const FTransform Hidden(FQuat::Identity,FVector(0,0,-1e7),FVector(1e-3));
    TArray<FTransform> Cur,Prev;Cur.SetNum(1);Prev.SetNum(1);TSet<UInstancedStaticMeshComponent*> Dirty;float Data[NumWildFloats]={};
    auto Write=[&](int32 Inst,int32 Mi,int32 Slot,bool Visible,const FTransform& Xf,const FPose5& P,const float* Tint,uint8 Variant){
        auto& M=W.Models[Mi];if(!M.Ism)return;
        // a hybrid bird swap is a topology change for the motion vectors: no previous-frame VAT pose across it
        const bool HadPrevXf=W.LastVisible[Inst]&&Visible&&W.LastVat[Inst].Num()==NumWildPose;
        const bool HadPrev=HadPrevXf&&(P.Side<0||W.LastSide[Inst]==P.Side);
        Cur[0]=Visible?Xf:Hidden;Prev[0]=HadPrevXf?W.LastXf[Inst]:Cur[0];M.Ism->BatchUpdateInstancesTransforms(Slot,Cur,Prev,false,false,false);
        for(int32 K=0;K<5;++K){Data[K]=P.V[K];Data[5+K]=HadPrev?W.LastVat[Inst][K]:P.V[K];}
        for(int32 K=0;K<4;++K){Data[14+K]=P.V[5+K];Data[18+K]=HadPrev?W.LastVat[Inst][5+K]:P.V[5+K];}
        Data[10]=float(Variant);Data[11]=Tint[0];Data[12]=Tint[1];Data[13]=Tint[2];
        M.Ism->SetCustomData(Slot,TArrayView<const float>(Data,NumWildFloats),false);Dirty.Add(M.Ism);
        W.LastXf[Inst]=Cur[0];W.LastVisible[Inst]=Visible;W.LastVat[Inst]=TArray<float>(P.V,NumWildPose);W.LastSide[Inst]=P.Side;W.InstBox[Inst]=Visible?P.Box:FBox(ForceInit);
    };
    for(int32 I=0;I<Sim.Animals.Num();++I) {
        const auto& A=Sim.Animals[I];const int32 Mi=W.AnimalModel[I];const FWModel& M=W.Models[Mi];
        const double Px=FMath::Lerp(A.PrevPos.X,A.Pos.X,Alpha),Py=FMath::Lerp(A.PrevPos.Y,A.Pos.Y,Alpha),Pz=FMath::Lerp(A.PrevPos.Z,A.Pos.Z,Alpha);
        const double Yaw=A.PrevHeading+FMath::FindDeltaAngleRadians(A.PrevHeading,A.Heading)*Alpha;
        const double Pitch=FMath::Lerp(A.PrevPitch,A.Pitch,Alpha),Bank=FMath::Lerp(A.PrevBank,A.Bank,Alpha);
        const double Gait=FMath::Lerp(A.PrevGaitDist,A.GaitDist,Alpha),Clip=FMath::Lerp(A.PrevClipT,A.ClipT,Alpha),Speed=FMath::Lerp(double(A.PrevSpeed),double(A.Speed),Alpha);
        const double GlideW=FMath::Lerp(double(A.PrevGlideW),double(A.GlideW),Alpha);
        FGaitMotion Gm;Gm.TurnDist=FMath::Lerp(A.PrevTurnDist,A.TurnDist,Alpha);Gm.YawRate=A.YawRate;Gm.StepSpeed=(A.GaitDist-A.PrevGaitDist)/FMath::Max(1e-6,Sim.Config.Dt);Gm.TurnK=FMath::Lerp(double(A.PrevTurnK),double(A.TurnK),Alpha);
        const FPose5 P=WildPose(M,A.State,A.FromState,TimeS-A.StateT0,Speed,Gait,Clip,GlideW,A.Scale,Gm);
        const FTransform Xf(FRotator(FMath::RadiansToDegrees(Pitch),-FMath::RadiansToDegrees(Yaw),-FMath::RadiansToDegrees(Bank)),FVector(Px*100,-Py*100,Pz*100),FVector(A.Scale));
        Write(I,Mi,W.AnimalSlot[I],true,Xf,P,A.Tint,A.Variant);
    }
    // leashed dogs on the rendered crowd (already evaluated at TimeS by UpdateCrowd)
    if(W.Dogs.Num()&&TruthCrowdSimOf(Crowd.Get())) {
        const auto& CS=*TruthCrowdSimOf(Crowd.Get());const double Ca=CS.Alpha(FMath::Max(0.,TimeS));
        for(int32 K=0;K<W.Dogs.Num();++K) {
            const auto& Dg=W.Dogs[K];const int32 Inst=Sim.Animals.Num()+K;const auto& O=CS.Agents[Dg.Agent];const FWModel& M=W.Models[Dg.Model];
            const bool Visible=O.Mode!=truthcrowd::EMode::Inside&&O.PrevMode!=truthcrowd::EMode::Inside;
            if(!Visible){Write(Inst,Dg.Model,Dg.Slot,false,Hidden,FPose5(),Dg.Tint,Dg.Variant);continue;}
            const FVector2D Op=FMath::Lerp(O.PrevPos,O.Pos,Ca);const FVector2D Ov=(O.Pos-O.PrevPos)/CS.Config.Dt;const double Oh=O.PrevHeading+FMath::FindDeltaAngleRadians(O.PrevHeading,O.Heading)*Ca;
            const bool Still=O.Mode==truthcrowd::EMode::Idle||O.Mode==truthcrowd::EMode::Sit||(O.Mode==truthcrowd::EMode::WaitCross&&Ov.Size()<.2);
            const auto L=truthwild::LeashPose(Op,Ov,Oh,FMath::Lerp(O.PrevGaitDist,O.GaitDist,Ca),Still,TimeS,Dg.P);
            const FVector2D Pd=LeashClamp(CS,W.Sim.Grid,Op,L.Pos,O.Edge);
            const double Z=CS.Nav.HeightAt(Pd);const double Spd=L.Vel.Size();
            const FPose5 P=WildPose(M,L.State,L.State,1e9,Spd,L.Gait,TimeS*.8,0.,Dg.Scale);
            const FTransform Xf(FRotator(0,-FMath::RadiansToDegrees(L.Heading),0),FVector(Pd.X*100,-Pd.Y*100,Z*100+.5),FVector(Dg.Scale));
            Write(Inst,Dg.Model,Dg.Slot,true,Xf,P,Dg.Tint,Dg.Variant);
        }
    }
    for(auto* Ism:Dirty)Ism->MarkRenderStateDirty();
}

void ATruthSimulation::SampleWildlife(double TimeS) {
    if(!Wildlife||!Wildlife->Tracks)return;auto& W=*Wildlife;auto& Sim=W.Sim;
    Sim.EvaluateTo(TimeS);const double Alpha=Sim.Alpha(TimeS);FString Lines;
    for(int32 I=0;I<Sim.Animals.Num();++I) {
        const auto& A=Sim.Animals[I];const FWModel& M=W.Models[W.AnimalModel[I]];
        const double Px=FMath::Lerp(A.PrevPos.X,A.Pos.X,Alpha),Py=FMath::Lerp(A.PrevPos.Y,A.Pos.Y,Alpha),Pz=FMath::Lerp(A.PrevPos.Z,A.Pos.Z,Alpha);
        const double Yaw=A.PrevHeading+FMath::FindDeltaAngleRadians(A.PrevHeading,A.Heading)*Alpha;
        const int32 Si=A.Species;
        Lines+=FString::Printf(TEXT("%d,%.6f,animal_%05d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%s,%s,%.4f,%.4f,%.4f,%.3f,%.3f,%d,%d,%s,\n"),Frame,TimeS,A.Id,A.Group,ANSI_TO_TCHAR(truthwild::StateName(A.State)),Px,Py,Pz,
            (A.Pos.X-A.PrevPos.X)/Sim.Config.Dt,(A.Pos.Y-A.PrevPos.Y)/Sim.Config.Dt,Yaw,*W.SimClass[Si],*W.SimKey[Si],(A.Pos.Z-A.PrevPos.Z)/Sim.Config.Dt,
            FMath::Lerp(A.PrevPitch,A.Pitch,Alpha),FMath::Lerp(A.PrevBank,A.Bank,Alpha),double(A.Speed),double(A.Scale),int32(A.Variant),A.bAirborne?1:0,*W.GroupKey[A.Group]);
        (void)M;
    }
    if(W.Dogs.Num()&&TruthCrowdSimOf(Crowd.Get())) {
        auto& CS=*TruthCrowdSimOf(Crowd.Get());CS.EvaluateTo(TimeS);const double Ca=CS.Alpha(TimeS);
        for(const auto& Dg:W.Dogs) {
            const auto& O=CS.Agents[Dg.Agent];if(O.Mode==truthcrowd::EMode::Inside)continue;
            const FVector2D Op=FMath::Lerp(O.PrevPos,O.Pos,Ca);const FVector2D Ov=(O.Pos-O.PrevPos)/CS.Config.Dt;const double Oh=O.PrevHeading+FMath::FindDeltaAngleRadians(O.PrevHeading,O.Heading)*Ca;
            const bool Still=O.Mode==truthcrowd::EMode::Idle||O.Mode==truthcrowd::EMode::Sit||(O.Mode==truthcrowd::EMode::WaitCross&&Ov.Size()<.2);
            const auto L=truthwild::LeashPose(Op,Ov,Oh,FMath::Lerp(O.PrevGaitDist,O.GaitDist,Ca),Still,TimeS,Dg.P);
            const FVector2D Pd=LeashClamp(CS,W.Sim.Grid,Op,L.Pos,O.Edge);
            Lines+=FString::Printf(TEXT("%d,%.6f,%s,-1,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,dog,dog_leashed,0,0,0,%.3f,%.3f,%d,0,leash,crowd_%05d\n"),Frame,TimeS,*Dg.Id,ANSI_TO_TCHAR(truthwild::StateName(L.State)),
                Pd.X,Pd.Y,CS.Nav.HeightAt(Pd),L.Vel.X,L.Vel.Y,L.Heading,L.Vel.Size(),double(Dg.Scale),int32(Dg.Variant),O.Id);
        }
    }
    FTCHARToUTF8 B(*Lines);W.Tracks->Serialize((void*)B.Get(),B.Length());W.Tracks->Flush();
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WILDLIFE_TRACK frame=%d time=%.9f step=%lld checksum=%lld"),Frame,TimeS,Sim.StepIndex,Sim.Checksum());
}

bool ATruthSimulation::SaveWildlifeProvenance() {
    if(!Wildlife)return true;auto& W=*Wildlife;
    auto Proof=MakeShared<FJsonObject>();
    Proof->SetStringField(TEXT("model"),TEXT("wildlife_v1/v2 deterministic 20 Hz wildlife simulation on a prepared habitat raster (flocks, soaring / thermalling, swimming, wading, herds, solitary animals; v2: aerial hawkers, V formations and transit skeins, starling murmurations, perching on roofs / tree crowns / utility wires, state-dependent wingbeat) + leashed dogs on crowd owners"));
    Proof->SetStringField(TEXT("wildlife_file"),TEXT("wildlife.json"));Proof->SetStringField(TEXT("wildlife_sha256"),W.FileHash);Proof->SetStringField(TEXT("source_path"),W.File);
    Proof->SetStringField(TEXT("grid_sha256"),W.GridHash);Proof->SetStringField(TEXT("assets_manifest"),W.AssetsPath);Proof->SetStringField(TEXT("assets_manifest_sha256"),W.AssetsHash);
    if(!W.AssetsPathV3.IsEmpty()){Proof->SetStringField(TEXT("assets_manifest_v3"),W.AssetsPathV3);Proof->SetStringField(TEXT("assets_manifest_v3_sha256"),W.AssetsHashV3);
        Proof->SetStringField(TEXT("assets_v3_models"),FString::Join(W.V3Models,TEXT(",")));Proof->SetStringField(TEXT("assets_v3"),TEXT("third-party CC0 / CC-BY 4.0 meshes (data/assets/wildlife_v3/ATTRIBUTION.md) fitted to the procedural wildlife rig (tools/wildlife_v3_fit.py): same skeleton, gaits, clips, strides and VAT contract"));}
    Proof->SetStringField(TEXT("assets"),TEXT("original CC0 procedural animals (tools/bake_wildlife_v1_blender.py): parametric bodies, procedural rigs and gaits baked to vertex-animation textures, colour variant tiles"));
    Proof->SetNumberField(TEXT("seed"),W.Sim.Config.Seed);Proof->SetNumberField(TEXT("animals"),W.Sim.Animals.Num());Proof->SetNumberField(TEXT("leashed_dogs"),W.Dogs.Num());
    Proof->SetNumberField(TEXT("groups_prepared"),W.GroupsPrepared);Proof->SetNumberField(TEXT("groups_active"),W.GroupsActive);Proof->SetNumberField(TEXT("local_solar_hour"),W.LocalSolarHour);
    Proof->SetNumberField(TEXT("sun_elevation_deg"),W.SunElevationDeg);Proof->SetNumberField(TEXT("day_of_year"),W.DayOfYear);Proof->SetNumberField(TEXT("leash_owner_share"),W.OwnerShare);
    Proof->SetStringField(TEXT("summary"),W.Summary);Proof->SetStringField(TEXT("skipped_species"),FString::Join(W.Skipped,TEXT("; ")));
    Proof->SetBoolField(TEXT("people_threats"),W.Threats.Crowd.IsValid());Proof->SetBoolField(TEXT("vehicle_threats"),W.Threats.Paths!=nullptr);
    Proof->SetStringField(TEXT("initial_checksum"),FString::Printf(TEXT("%lld"),W.InitialChecksum));Proof->SetNumberField(TEXT("dt_s"),W.Sim.Config.Dt);Proof->SetNumberField(TEXT("preroll_s"),W.Sim.Config.PrerollS);
    Proof->SetStringField(TEXT("tracks_file"),TEXT("wildlife_tracks.csv"));
    Proof->SetStringField(TEXT("tracks_schema"),TEXT("frame,time_s,target_id,group,state,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,heading_rad (= crowd_tracks.csv leading columns), class, species, velocity_up_mps, pitch_rad, bank_rad, speed_mps, scale, variant, airborne, group_key, owner_id (leashed dogs: crowd track id of the owner)"));
    Proof->SetStringField(TEXT("replay_contract"),TEXT("State is a pure function of (wildlife file, asset manifest, seed, UTC, coordinates, crowd file + crowd parameters, lane traffic, time): fixed-step simulation from pre-roll with deterministic snapshots; threats come from a private copy of the crowd simulation and the replayed vehicle schedules at every step time; leashed dogs are a pure function of their owner's interpolated crowd state."));
    Proof->SetStringField(TEXT("animation"),TEXT("GPU vertex animation (M_WildlifeV1): two adjacent frames of the state's clip + one cross-faded pose (glide pose in flight, stand pose at low speed, previous state's clip after a switch); locomotion phase = travelled distance / (clip stride x scale), time clips by their baked rate; previous-frame values drive the previous-frame WPO (per-vertex motion vectors). Wildlife v3 walks with gait variants (M_WildlifeV3): phase also advances by accumulated |heading change| / turn per cycle, the turning share blends the walk into the pivoting walk and the slowing gait into the settle pose (planted feet stay put); a hybrid bird swaps between its ground and flight bird in one frame (no morph)."));
    Proof->SetStringField(TEXT("limitations"),TEXT("Presence/counts are regional and habitat priors (data/wildlife_v1/species_v1.json), not surveys. Birds perch on ground, water, flat roofs, tree crowns and utility wires (no facade ledges). Vehicles do not react to animals; animals avoid carriageways (leashed dogs cross with their owners). Procedural CC0 models (no fur/feather cards); leash not rendered."));
    RunManifest->SetObjectField(TEXT("wildlife"),Proof);
    if(!FFileHelper::SaveStringToFile(W.FileText,*(RunDirectory/TEXT("wildlife.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
    W.Tracks.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("wildlife_tracks.csv"))));if(!W.Tracks)return false;
    const FString Header=TEXT("frame,time_s,target_id,group,state,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,heading_rad,class,species,velocity_up_mps,pitch_rad,bank_rad,speed_mps,scale,variant,airborne,group_key,owner_id\n");
    FTCHARToUTF8 B(*Header);W.Tracks->Serialize((void*)B.Get(),B.Length());return true;
}

void ATruthSimulation::RecordWildlifeRenderSample(int32 OutputFrame,int32 TemporalSample,double TimeS) {
    if(!Wildlife)return;
    const bool Passed=FMath::Abs(Wildlife->LastTime-TimeS)<1e-8;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WILDLIFE_SAMPLE frame=%d sample=%d time=%.9f actual=%.9f step=%lld checksum=%lld passed=%d"),OutputFrame,TemporalSample,TimeS,Wildlife->LastTime,Wildlife->Sim.StepIndex,Wildlife->Sim.Checksum(),Passed?1:0);
    bDatasetWriteError|=!Passed;
}

void ATruthSimulation::WildlifeLabelComponents(TArray<FTruthWildlifeLabel>& Out) const {
    if(!Wildlife)return;const auto& W=*Wildlife;
    for(int32 Mi=0;Mi<W.Models.Num();++Mi) {
        const auto& M=W.Models[Mi];if(!M.Ism)continue;FString Cls;
        for(int32 J=0;J<W.SpeciesModel.Num();++J)if(W.SpeciesModel[J]==Mi){Cls=W.SpeciesClass[J];break;}
        FTruthWildlifeLabel L;L.Component=M.Ism;L.Class=Cls.IsEmpty()?FString(TEXT("bird")):Cls;L.Attr=TEXT("model=")+M.Key;Out.Add(L);
    }
}

bool ATruthSimulation::WildlifeInstanceLabel(const UPrimitiveComponent* Component,int32 Instance,FString& OutGroup,FBox& OutLocalBox) const {
    if(!Wildlife)return false;const auto& W=*Wildlife;const int32* Mi=W.ModelOfIsm.Find(Component);if(!Mi||!W.SlotInstance[*Mi].IsValidIndex(Instance))return false;
    const int32 I=W.SlotInstance[*Mi][Instance];if(I<0)return false;
    OutGroup=W.InstGroup[I];OutLocalBox=W.InstBox[I];return W.LastVisible[I]&&OutLocalBox.IsValid;
}
