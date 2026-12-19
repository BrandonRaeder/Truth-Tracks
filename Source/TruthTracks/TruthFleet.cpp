#include "TruthSimulation.h"
#include "TruthRotorRotation.h"
#include "Components/StaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/Crc.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "Engine/StaticMesh.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
constexpr int64 FleetCatalogByteLimit=4ll*1024*1024;
FString FleetHash(const void* Data,uint32 Size) {
    uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(static_cast<const uint8*>(Data),Size,Hash))return FString();
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}
bool FleetToken(const FString& Id) {
    if(Id.IsEmpty()||Id.Len()>64||!((Id[0]>='A'&&Id[0]<='Z')||(Id[0]>='a'&&Id[0]<='z')))return false;
    for(TCHAR C:Id)if(!((C>='A'&&C<='Z')||(C>='a'&&C<='z')||(C>='0'&&C<='9')||C=='_'))return false;
    return true;
}
bool FleetShipSelection(const TSharedPtr<FJsonObject>& Manifest,TArray<FString>& Selection,TMap<FString,FString>& ModelsByActor,TMap<FString,FString>& RolesByActor) {
    Selection.Empty();ModelsByActor.Empty();RolesByActor.Empty();
    const TArray<TSharedPtr<FJsonValue>>* Items=nullptr;const TArray<TSharedPtr<FJsonValue>>* Actors=nullptr;
    if(!Manifest->TryGetArrayField(TEXT("ship_fleet"),Items)||Items->IsEmpty()||Items->Num()>32||!Manifest->TryGetArrayField(TEXT("actors"),Actors)||Actors->IsEmpty()||Actors->Num()>32)return false;
    int32 Boats=0,Large=0,Planes=0;TSet<FString> Ids;
    for(int32 I=0;I<Items->Num();++I) {
        const auto Item=(*Items)[I]->AsObject();FString Actor,Model,Role;double Index=0;
        if(!Item||Item->Values.Num()!=4||!Item->TryGetStringField(TEXT("actor_id"),Actor)||!FleetToken(Actor)||ModelsByActor.Contains(Actor)||!Item->TryGetStringField(TEXT("model_id"),Model)||!FleetToken(Model)||!Item->TryGetStringField(TEXT("role"),Role)||(Role!=TEXT("boat")&&Role!=TEXT("large_ship"))||!Item->TryGetNumberField(TEXT("request_index"),Index)||Index!=I)return false;
        Selection.Add(Model);ModelsByActor.Add(Actor,Model);RolesByActor.Add(Actor,Role);
        if(Role==TEXT("boat"))++Boats;else ++Large;
    }
    int32 Ships=0;
    for(const auto& Value:*Actors) {
        const auto Actor=Value->AsObject();FString Id,Class,Model,Role;
        if(!Actor||!Actor->TryGetStringField(TEXT("id"),Id)||!FleetToken(Id)||Ids.Contains(Id)||!Actor->TryGetStringField(TEXT("class"),Class)||!Actor->TryGetStringField(TEXT("visual_model"),Model)||!FleetToken(Model)||!Actor->TryGetStringField(TEXT("fleet_role"),Role))return false;
        Ids.Add(Id);
        if(Class==TEXT("ship")){if(!ModelsByActor.Contains(Id)||ModelsByActor[Id]!=Model||RolesByActor[Id]!=Role)return false;++Ships;}
        else if(Class==TEXT("aircraft")&&Role==TEXT("aircraft")){if(ModelsByActor.Contains(Id))return false;++Planes;}
        else return false;
    }
    double ExpectedBoats=0,ExpectedLarge=0,ExpectedPlanes=0;
    return Ships==Items->Num()&&Manifest->TryGetNumberField(TEXT("ships"),ExpectedBoats)&&ExpectedBoats==Boats&&Manifest->TryGetNumberField(TEXT("large_ships"),ExpectedLarge)&&ExpectedLarge==Large&&Manifest->TryGetNumberField(TEXT("aircraft"),ExpectedPlanes)&&ExpectedPlanes==Planes;
}
// Schema 4: per-actor aircraft models (mixed airport traffic, tools/prepare_airport_ops_v1.py). Every aircraft actor is
// bound exactly once to its visual model; ships are not part of a schema-4 clip.
bool FleetAircraftSelection(const TSharedPtr<FJsonObject>& Manifest,TMap<FString,FString>& ModelsByActor) {
    ModelsByActor.Empty();const TArray<TSharedPtr<FJsonValue>>* Items=nullptr;const TArray<TSharedPtr<FJsonValue>>* Actors=nullptr;double Ships=1,Large=1;
    if(!Manifest->TryGetArrayField(TEXT("aircraft_fleet"),Items)||Items->IsEmpty()||Items->Num()>32||!Manifest->TryGetArrayField(TEXT("actors"),Actors)||Actors->Num()!=Items->Num()||
       !Manifest->TryGetNumberField(TEXT("ships"),Ships)||Ships!=0||!Manifest->TryGetNumberField(TEXT("large_ships"),Large)||Large!=0)return false;
    for(const auto& Value:*Items){const auto Item=Value->AsObject();FString Actor,Model;
        if(!Item||!Item->TryGetStringField(TEXT("actor_id"),Actor)||!FleetToken(Actor)||ModelsByActor.Contains(Actor)||!Item->TryGetStringField(TEXT("model_id"),Model)||!FleetToken(Model))return false;
        ModelsByActor.Add(Actor,Model);}
    for(const auto& Value:*Actors){const auto Actor=Value->AsObject();FString Id,Class,Model;
        if(!Actor||!Actor->TryGetStringField(TEXT("id"),Id)||!Actor->TryGetStringField(TEXT("class"),Class)||Class!=TEXT("aircraft")||!Actor->TryGetStringField(TEXT("visual_model"),Model)||!ModelsByActor.Contains(Id)||ModelsByActor[Id]!=Model)return false;}
    return true;
}
bool FleetPlacementRadius(const TSharedPtr<FJsonObject>& Manifest,double& Radius) {
    Radius=0;if(!Manifest->HasField(TEXT("scenario_metadata")))return true;
    const TSharedPtr<FJsonObject>* Scenario=nullptr;
    if(!Manifest->TryGetObjectField(TEXT("scenario_metadata"),Scenario))return false;
    if(!(*Scenario)->HasField(TEXT("placement_radius_m")))return true;
    const TArray<TSharedPtr<FJsonValue>>* Centre=nullptr;
    if(!(*Scenario)->TryGetNumberField(TEXT("placement_radius_m"),Radius)||!FMath::IsFinite(Radius)||Radius<50||Radius>100000||!(*Scenario)->TryGetArrayField(TEXT("placement_center_enu_m"),Centre)||Centre->Num()!=3)return false;
    for(const auto& Value:*Centre){double Number=1;if(!Value->TryGetNumber(Number)||Number!=0)return false;}
    return true;
}
bool FleetPaintColor(const FString& Requested,const FString& ActorId,int32 Seed,FString& Selected,FLinearColor& Color) {
    // Original unbranded CC0 colors, in linear RGB. This changes solid paint;
    // it does not replace source artwork or claim a real operator's livery.
    const TCHAR* Names[]={TEXT("White"),TEXT("Blue"),TEXT("Red"),TEXT("Yellow"),TEXT("Gray")};
    const FLinearColor Colors[]={FLinearColor(.72f,.74f,.76f),FLinearColor(.035f,.14f,.46f),FLinearColor(.5f,.035f,.025f),FLinearColor(.65f,.4f,.02f),FLinearColor(.12f,.145f,.17f)};
    Selected=Requested;
    if(Requested==TEXT("Source"))return true;
    if(Requested==TEXT("Varied")){FRandomStream Random(uint32(Seed)^FCrc::StrCrc32(*ActorId));Selected=Names[Random.RandRange(0,4)];}
    for(int32 I=0;I<5;++I)if(Selected==Names[I]){Color=Colors[I];return true;}
    return false;
}
bool FleetPaintSlot(const TSharedPtr<FJsonObject>& Slot,UStaticMesh* Mesh,TMap<FString,UMaterialInterface*>& Templates) {
    double Number=0;FString Source,Path;bool Sided=false;
    if(!Slot||!Slot->TryGetNumberField(TEXT("slot"),Number)||!FMath::IsFinite(Number)||Number<0||Number>=Mesh->GetStaticMaterials().Num()||Number!=FMath::FloorToDouble(Number)||!Slot->TryGetStringField(TEXT("source_material"),Source)||!Slot->TryGetStringField(TEXT("template"),Path)||!Slot->TryGetBoolField(TEXT("two_sided"),Sided))return false;
    auto* Original=Mesh->GetMaterial(int32(Number));
    if(!Original||Original->GetPathName()!=Source||Original->GetBlendMode()!=BLEND_Opaque||Original->IsTwoSided()!=Sided||Path!=(Sided?TEXT("/Game/Vehicles/Paint/M_AircraftPaint_TwoSided"):TEXT("/Game/Vehicles/Paint/M_AircraftPaint_OneSided")))return false;
    for(const TCHAR* Field:{TEXT("metallic"),TEXT("roughness"),TEXT("specular")}){double Value=0;if(!Slot->TryGetNumberField(Field,Value)||!FMath::IsFinite(Value)||Value<0||Value>1)return false;}
    auto* Template=Templates.FindRef(Path);
    if(!Template){Template=LoadObject<UMaterialInterface>(nullptr,*Path);if(!Template)return false;Templates.Add(Path,Template);}
    FLinearColor Color;float Value=0;
    return Template->GetBlendMode()==BLEND_Opaque&&Template->IsTwoSided()==Sided&&Template->GetVectorParameterValue(FMaterialParameterInfo(TEXT("PaintColor")),Color)&&Template->GetScalarParameterValue(FMaterialParameterInfo(TEXT("Metallic")),Value)&&Template->GetScalarParameterValue(FMaterialParameterInfo(TEXT("Roughness")),Value)&&Template->GetScalarParameterValue(FMaterialParameterInfo(TEXT("Specular")),Value);
}
bool FleetVector(const TSharedPtr<FJsonObject>& Item,const TCHAR* Key,FVector& Out,double Limit) {
    const TArray<TSharedPtr<FJsonValue>>* Values=nullptr;
    if(!Item->TryGetArrayField(Key,Values)||Values->Num()!=3)return false;
    double V[3];for(int32 I=0;I<3;++I)if(!(*Values)[I]->TryGetNumber(V[I])||!FMath::IsFinite(V[I])||FMath::Abs(V[I])>Limit)return false;
    Out=FVector(V[0],V[1],V[2]);return true;
}
bool FleetRotor(const TSharedPtr<FJsonObject>& Item,const FString& Name,FVector& Axis,double& Rpm,double& Phase) {
    FString Motion;const bool Legacy=Name==TEXT("Propeller");
    if(Item->TryGetStringField(TEXT("motion"),Motion)?Motion!=TEXT("rotor"):(!Legacy||Item->HasField(TEXT("motion"))))return false;
    Axis=FVector::ForwardVector;Phase=0;
    if(Item->HasField(TEXT("axis_flu"))?!FleetVector(Item,TEXT("axis_flu"),Axis,1.000001):!Legacy)return false;
    if(FMath::Abs(Axis.SizeSquared()-1)>1e-6)return false;
    if(!Item->TryGetNumberField(TEXT("spin_rpm"),Rpm)||!FMath::IsFinite(Rpm)||FMath::Abs(Rpm)<=0||FMath::Abs(Rpm)>10000)return false;
    if(Item->HasField(TEXT("phase_rad"))&&(!Item->TryGetNumberField(TEXT("phase_rad"),Phase)||!FMath::IsFinite(Phase)||FMath::Abs(Phase)>2*UE_DOUBLE_PI))return false;
    return true;
}
bool FleetProfileGeometry(const TSharedPtr<FJsonObject>& Actor,const TSharedPtr<FJsonObject>& Model,double Length,double Beam) {
    const TSharedPtr<FJsonObject>* Profile=nullptr;double ProfileLength=0,ProfileSpan=0;
    if(!Actor->TryGetObjectField(TEXT("flight_profile"),Profile)||!(*Profile)->TryGetNumberField(TEXT("reference_length_m"),ProfileLength)||!(*Profile)->TryGetNumberField(TEXT("wing_span_m"),ProfileSpan)||!FMath::IsFinite(ProfileLength)||!FMath::IsFinite(ProfileSpan)||!FMath::IsNearlyEqual(ProfileLength,Length,1e-4))return false;
    double ExpectedSpan=Beam;
    if(Model->HasField(TEXT("aerodynamic_reference"))) {
        const TSharedPtr<FJsonObject>* Reference=nullptr;const TSharedPtr<FJsonObject>* Geometry=nullptr;FString Basis,Integration;double Height=0;
        const TArray<TSharedPtr<FJsonValue>>* Full=nullptr;const TArray<TSharedPtr<FJsonValue>>* Selected=nullptr;const TArray<TSharedPtr<FJsonValue>>* Names=nullptr;const TArray<TSharedPtr<FJsonValue>>* BoundNames=nullptr;
        if(!Model->TryGetObjectField(TEXT("aerodynamic_reference"),Reference)||(*Reference)->Values.Num()!=3||!(*Reference)->TryGetNumberField(TEXT("wing_span_m"),ExpectedSpan)||!FMath::IsFinite(ExpectedSpan)||ExpectedSpan<1||ExpectedSpan>128||!(*Reference)->TryGetStringField(TEXT("basis"),Basis)||Basis.TrimStartAndEnd().IsEmpty()||Basis.Len()>4096||!(*Profile)->TryGetStringField(TEXT("integration"),Integration)||Integration!=TEXT("parametric_generic_v1"))return false;
        if(!Model->TryGetNumberField(TEXT("height_m"),Height)||!Model->TryGetObjectField(TEXT("geometry_reference"),Geometry)||!(*Geometry)->TryGetArrayField(TEXT("dimensions_flu_m"),Full)||Full->Num()!=3||!(*Geometry)->TryGetArrayField(TEXT("reference_dimensions_flu_m"),Selected)||Selected->Num()!=3||!(*Geometry)->TryGetArrayField(TEXT("dimension_reference_objects"),Names)||Names->IsEmpty()||Names->Num()>256||!(*Reference)->TryGetArrayField(TEXT("dimension_reference_objects"),BoundNames)||!FJsonValue::CompareEqual(FJsonValueArray(*Names),FJsonValueArray(*BoundNames)))return false;
        TSet<FString> Unique;
        for(const auto& Item:*Names){FString Name;if(!Item->TryGetString(Name)||Name.IsEmpty()||Name.Len()>128||Unique.Contains(Name))return false;Unique.Add(Name);}
        const double Envelope[]={Length,Beam,Height};
        for(int32 I=0;I<3;++I){double F=0,R=0;if(!(*Full)[I]->TryGetNumber(F)||!(*Selected)[I]->TryGetNumber(R)||!FMath::IsFinite(F)||!FMath::IsFinite(R)||F<=0||F>300||R<=0||R>F+1e-4||!FMath::IsNearlyEqual(F,Envelope[I],1e-4)||(I==1&&!FMath::IsNearlyEqual(R,ExpectedSpan,1e-4)))return false;}
    }
    return FMath::IsNearlyEqual(ProfileSpan,ExpectedSpan,1e-4);
}
bool FleetFileHash(const FString& Path,const FString& Expected,int64 Limit) {
    TArray<uint8> Bytes;const int64 Size=IFileManager::Get().FileSize(*Path);
    return Size>0&&Size<=Limit&&FFileHelper::LoadFileToArray(Bytes,*Path)&&FleetHash(Bytes.GetData(),Bytes.Num())==Expected;
}
bool FleetJsonFile(const FString& Path,const FString& Hash,int64 Limit,TSharedPtr<FJsonObject>& Out) {
    FString Text;return FleetFileHash(Path,Hash,Limit)&&FFileHelper::LoadFileToString(Text,*Path)&&FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Out)&&Out;
}
bool FleetSha256(const FString& Hash) {
    if(Hash.Len()!=64)return false;for(TCHAR C:Hash)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;return true;
}
bool FleetOceanForcing(const TSharedPtr<FJsonObject>& Manifest,bool Spectral,int32 Grid,double Wind,double Fetch,double Direction,int32 Seed) {
    FString Mode;Manifest->TryGetStringField(TEXT("seakeeping_mode"),Mode);
    const double Ships=Manifest->GetNumberField(TEXT("ships"))+Manifest->GetNumberField(TEXT("large_ships"));
    if(Mode!=TEXT("spectral_pressure"))return !Spectral||Ships==0;
    if(!Spectral)return false;
    const TSharedPtr<FJsonObject>* Ocean=nullptr;FString Model,Sampling,Response;double G=0,W=0,F=0,D=0,S=0;
    return Manifest->TryGetObjectField(TEXT("ocean_forcing"),Ocean)&&
        (*Ocean)->TryGetStringField(TEXT("model"),Model)&&Model==TEXT("truthtracks_deep_water_jonswap_fft_v2")&&
        (*Ocean)->TryGetStringField(TEXT("spatial_sampling"),Sampling)&&Sampling==TEXT("fft_nodes_iL_over_N_bilinear_periodic")&&
        (*Ocean)->TryGetStringField(TEXT("ship_response"),Response)&&Response==TEXT("incident_pressure_hull_v1")&&
        (*Ocean)->TryGetNumberField(TEXT("grid"),G)&&G==Grid&&(*Ocean)->TryGetNumberField(TEXT("wind_u10_mps"),W)&&W==Wind&&
        (*Ocean)->TryGetNumberField(TEXT("fetch_m"),F)&&F==Fetch&&(*Ocean)->TryGetNumberField(TEXT("wind_from_deg"),D)&&D==Direction&&
        (*Ocean)->TryGetNumberField(TEXT("seed"),S)&&S==Seed;
}
// A matched pressure-driven clip is prepared offline. Bounded immutable records
// bind its hull and generated field to replay; native code does not certify the
// solver equations or treat a checksum as hydrodynamic calibration.
bool FleetSpectralFiles(const TSharedPtr<FJsonObject>& Manifest,const FString& Directory,const FString& CopyTo,uint32 ExpectedTicks) {
    const TSharedPtr<FJsonObject>* Ocean=nullptr;if(!Manifest->TryGetObjectField(TEXT("ocean_forcing"),Ocean))return false;
    auto Preserve=[&](const FString& Relative,const FString& Hash,int64 Limit,TSharedPtr<FJsonObject>& Object){
        if(!FleetSha256(Hash)||!FleetJsonFile(Directory/Relative,Hash,Limit,Object))return false;
        if(CopyTo.IsEmpty())return true;
        IFileManager::Get().MakeDirectory(*FPaths::GetPath(CopyTo/Relative),true);
        return IFileManager::Get().Copy(*(CopyTo/Relative),*(Directory/Relative))==COPY_OK&&FleetFileHash(CopyTo/Relative,Hash,Limit);
    };
    FString Relative,Hash,Kind,SceneHash;TSharedPtr<FJsonObject> Environment;const TSharedPtr<FJsonObject>* BoundOcean=nullptr;
    if(!Manifest->TryGetStringField(TEXT("seakeeping_environment_file"),Relative)||Relative!=TEXT("seakeeping_environment.json")||
       !Manifest->TryGetStringField(TEXT("seakeeping_environment_sha256"),Hash)||!Preserve(Relative,Hash,131072,Environment)||
       !Environment->TryGetStringField(TEXT("kind"),Kind)||Kind!=TEXT("truthtracks_spectral_seakeeping_environment_v1")||
       !Environment->TryGetStringField(TEXT("scene_sha256"),SceneHash)||SceneHash!=Manifest->GetStringField(TEXT("scene_sha256"))||
       !Environment->TryGetObjectField(TEXT("ocean_forcing"),BoundOcean)||!FJsonValue::CompareEqual(FJsonValueObject(*BoundOcean),FJsonValueObject(*Ocean)))return false;
    for(const auto& Value:Manifest->GetArrayField(TEXT("actors"))) {
        const auto Actor=Value->AsObject();if(Actor->GetStringField(TEXT("class"))!=TEXT("ship"))continue;
        FString Mode,Id,Model,HullHash,HullFile,ForcingFile,ForcingHash;
        const TSharedPtr<FJsonObject>* Response=nullptr;
        // ocean dataset v2: small fast craft above hump speed replay a prescribed kinematic planing path (bank, trim,
        // squat, heave/pitch slam oscillator) instead of the displacement pressure model; they carry no force history.
        if(Actor->TryGetStringField(TEXT("seakeeping_mode"),Mode)&&Mode==TEXT("kinematic_planing_v1")) {
            const TSharedPtr<FJsonObject>* Planing=nullptr;FString PlaningModel;
            if(!Actor->TryGetStringField(TEXT("id"),Id)||!FleetToken(Id)||!Actor->TryGetObjectField(TEXT("planing"),Planing)||
               !(*Planing)->TryGetStringField(TEXT("model"),PlaningModel)||PlaningModel!=TEXT("kinematic_planing_v1"))return false;
            continue;
        }
        if(!Actor->TryGetStringField(TEXT("seakeeping_mode"),Mode)||Mode!=TEXT("spectral_pressure")||
           !Actor->TryGetStringField(TEXT("id"),Id)||!FleetToken(Id)||!Actor->TryGetObjectField(TEXT("spectral_response"),Response)||
           !(*Response)->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("incident_pressure_hull_v1")||
           !(*Response)->TryGetStringField(TEXT("hull_sha256"),HullHash)||!FleetSha256(HullHash)||
           !(*Response)->TryGetStringField(TEXT("hull_file"),HullFile)||HullFile!=TEXT("hydrodynamic_hulls/")+HullHash+TEXT(".json")||
           !(*Response)->TryGetStringField(TEXT("forcing_sha256"),ForcingHash)||
           !(*Response)->TryGetStringField(TEXT("forcing_file"),ForcingFile)||ForcingFile!=TEXT("spectral_response/")+Id+TEXT(".json"))return false;
        TSharedPtr<FJsonObject> Hull,Forcing;const TSharedPtr<FJsonObject>* Audit=nullptr;const TSharedPtr<FJsonObject>* Sources=nullptr;bool Passed=false;FString ActorId;
        if(!Preserve(ForcingFile,ForcingHash,1024*1024,Forcing))return false;
        FString GeometryMatch;Forcing->TryGetStringField(TEXT("geometry_match"),GeometryMatch);
        const bool Proxy=GeometryMatch==TEXT("parametric_scenario_proxy");
        if(!Preserve(HullFile,HullHash,Proxy?1024*1024:131072,Hull)||
           !Forcing->TryGetStringField(TEXT("model"),Model)||Model!=TEXT("incident_pressure_hull_v1")||
           !Forcing->TryGetStringField(TEXT("actor_id"),ActorId)||ActorId!=Id||
           !Forcing->TryGetStringField(TEXT("hull_sha256"),Hash)||Hash!=HullHash||
           !Forcing->TryGetObjectField(TEXT("ocean_forcing"),BoundOcean)||!FJsonValue::CompareEqual(FJsonValueObject(*BoundOcean),FJsonValueObject(*Ocean))||
           !Forcing->TryGetObjectField(TEXT("audit"),Audit)||!(*Audit)->TryGetBoolField(TEXT("passed"),Passed)||!Passed||
           !Forcing->TryGetObjectField(TEXT("source_sha256"),Sources))return false;
        for(const TCHAR* Source:{TEXT("Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h"),TEXT("Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanFluid.h"),TEXT("tools/ocean_fluid.cpp"),TEXT("tools/ocean_fluid.py"),TEXT("tools/spectral_seakeeping.py"),TEXT("tools/hydrodynamic_hull.py"),TEXT("tools/marine_dynamics.py")}) {
            if(!(*Sources)->TryGetStringField(Source,Hash)||!FleetSha256(Hash)||!FleetFileHash(FPaths::ProjectDir()/Source,Hash,1024*1024))return false;
        }
        FString HullGeometry;Hull->TryGetStringField(TEXT("geometry_match"),HullGeometry);
        if(Proxy||HullGeometry==TEXT("parametric_scenario_proxy")) {
            if(!Proxy||HullGeometry!=GeometryMatch||!(*Sources)->TryGetStringField(TEXT("tools/marine_hull_profiles.py"),Hash)||!FleetSha256(Hash)||!FleetFileHash(FPaths::ProjectDir()/TEXT("tools/marine_hull_profiles.py"),Hash,1024*1024))return false;
            FString VisualModel,VisualFile,VisualHash,ActorGeometry,HullModel;TSharedPtr<FJsonObject> Catalog;const TSharedPtr<FJsonObject>* CatalogModels=nullptr;const TSharedPtr<FJsonObject>* Spec=nullptr;const TSharedPtr<FJsonObject>* Profile=nullptr;bool Allowed=false;FString Declared,Operating,ProfileFile;
            if(!Actor->TryGetStringField(TEXT("geometry_match"),ActorGeometry)||ActorGeometry!=GeometryMatch||!Actor->TryGetStringField(TEXT("visual_model"),VisualModel)||!Hull->TryGetStringField(TEXT("model_id"),HullModel)||HullModel!=VisualModel||!Manifest->TryGetStringField(TEXT("visual_catalog_file"),VisualFile)||VisualFile!=TEXT("data/assets/vehicles/fleet_catalog.json")||!Manifest->TryGetStringField(TEXT("visual_catalog_sha256"),VisualHash)||!FleetJsonFile(FPaths::ProjectDir()/VisualFile,VisualHash,FleetCatalogByteLimit,Catalog)||!Catalog->TryGetObjectField(TEXT("models"),CatalogModels)||!(*CatalogModels)->TryGetObjectField(VisualModel,Spec)||!(*Spec)->TryGetObjectField(TEXT("hydrodynamic_hull"),Profile)||!(*Profile)->TryGetStringField(TEXT("geometry_match"),Declared)||Declared!=GeometryMatch||!(*Profile)->TryGetBoolField(TEXT("allow_scenario_proxy"),Allowed)||!Allowed||!(*Profile)->TryGetStringField(TEXT("operating_mode"),Operating)||Operating!=TEXT("surface_displacement")||!(*Profile)->TryGetStringField(TEXT("file"),ProfileFile)||ProfileFile.IsEmpty()||FPaths::IsRelative(ProfileFile)==false||ProfileFile.Contains(TEXT(".."))||!(*Profile)->TryGetStringField(TEXT("sha256"),Hash)||Hash!=HullHash||!FleetFileHash(FPaths::ProjectDir()/ProfileFile,HullHash,1024*1024))return false;
            const TSharedPtr<FJsonObject>* BodyParts=nullptr;const TSharedPtr<FJsonObject>* Body=nullptr;FString Source,SourceHash,ExpectedSource,ExpectedHash;
            if(!(*Spec)->TryGetObjectField(TEXT("parts"),BodyParts)||!(*BodyParts)->TryGetObjectField(TEXT("Body"),Body)||!(*Body)->TryGetStringField(TEXT("file"),ExpectedSource)||!(*Body)->TryGetStringField(TEXT("sha256"),ExpectedHash)||!Hull->TryGetStringField(TEXT("source_fbx"),Source)||Source!=ExpectedSource||!Hull->TryGetStringField(TEXT("source_fbx_sha256"),SourceHash)||SourceHash!=ExpectedHash)return false;
            for(const TCHAR* Field:{TEXT("scenario_loading"),TEXT("proxy_definition")}) {
                const TSharedPtr<FJsonObject>* A=nullptr;const TSharedPtr<FJsonObject>* B=nullptr;
                if(!Hull->TryGetObjectField(Field,A)||!Forcing->TryGetObjectField(Field,B)||!FJsonValue::CompareEqual(FJsonValueObject(*A),FJsonValueObject(*B)))return false;
            }
            FVector Dimensions,ActorDimensions;if(!FleetVector(Forcing,TEXT("hydrodynamic_dimensions_m"),Dimensions,450)||!FleetVector(Actor,TEXT("hydrodynamic_dimensions_m"),ActorDimensions,450)||!Dimensions.Equals(ActorDimensions,1e-9))return false;
            double L=0,B=0,T=0;if(!Hull->TryGetNumberField(TEXT("length_m"),L)||!Hull->TryGetNumberField(TEXT("beam_m"),B)||!Hull->TryGetNumberField(TEXT("draft_m"),T)||!Dimensions.Equals(FVector(L,B,T),1e-9))return false;
        }
        const TSharedPtr<FJsonObject>* History=nullptr;const TArray<TSharedPtr<FJsonValue>>* Fields=nullptr;double Rows=0,Columns=0,Rate=0;
        if(!Forcing->TryGetObjectField(TEXT("force_history"),History)||!(*History)->TryGetStringField(TEXT("file"),Relative)||Relative!=TEXT("spectral_response/")+Id+TEXT(".bin")||
           !(*History)->TryGetStringField(TEXT("sha256"),Hash)||!FleetSha256(Hash)||!(*History)->TryGetNumberField(TEXT("rows"),Rows)||Rows!=ExpectedTicks||
           !(*History)->TryGetNumberField(TEXT("columns"),Columns)||Columns!=13||!(*History)->TryGetArrayField(TEXT("fields"),Fields)||Fields->Num()!=13||
           !Manifest->TryGetNumberField(TEXT("sample_hz"),Rate)||Rate!=120||!FleetFileHash(Directory/Relative,Hash,64ll*1024*1024))return false;
        const TCHAR* ExpectedFields[]={TEXT("time_s"),TEXT("heave_m"),TEXT("roll_rad"),TEXT("pitch_rad"),TEXT("heave_velocity_mps"),TEXT("roll_rate_rad_s"),TEXT("pitch_rate_rad_s"),TEXT("heave_acceleration_mps2"),TEXT("roll_acceleration_rad_s2"),TEXT("pitch_acceleration_rad_s2"),TEXT("force_up_n"),TEXT("roll_moment_nm"),TEXT("pitch_moment_nm")};
        for(int32 I=0;I<13;++I){FString Field;if(!(*Fields)[I]->TryGetString(Field)||Field!=ExpectedFields[I])return false;}
        TArray<uint8> HistoryBytes;if(!FFileHelper::LoadFileToArray(HistoryBytes,*(Directory/Relative))||HistoryBytes.Num()!=int64(ExpectedTicks)*13*sizeof(double))return false;
        for(uint32 Row=0;Row<ExpectedTicks;++Row)for(int32 Column=0;Column<13;++Column) {
            double Number=0;FMemory::Memcpy(&Number,HistoryBytes.GetData()+(int64(Row)*13+Column)*sizeof(double),sizeof(double));
            if(!FMath::IsFinite(Number)||(Column==0&&!FMath::IsNearlyEqual(Number,double(Row)/120,1e-9)))return false;
        }
        if(!CopyTo.IsEmpty()&&(IFileManager::Get().Copy(*(CopyTo/Relative),*(Directory/Relative))!=COPY_OK||!FleetFileHash(CopyTo/Relative,Hash,64ll*1024*1024)))return false;
    }
    return true;
}
// Unreal replays the clip and preserves bounded provenance files. It does not
// execute Capytaine or claim to validate hydrodynamic equations at render time.
bool FleetSeakeepingFiles(const TSharedPtr<FJsonObject>& Manifest,const FString& Directory,const FString& CopyTo=FString(),uint32 ExpectedTicks=0) {
    FString Mode;if(!Manifest->TryGetStringField(TEXT("seakeeping_mode"),Mode))return true;
    if(Mode==TEXT("spectral_pressure"))return FleetSpectralFiles(Manifest,Directory,CopyTo,ExpectedTicks);
    if(Mode!=TEXT("appearance")&&Mode!=TEXT("bem_linear"))return false;
    if(Mode==TEXT("bem_linear")&&Manifest->GetNumberField(TEXT("ships"))+Manifest->GetNumberField(TEXT("large_ships"))>0) {
        FString EnvironmentFile,EnvironmentHash;
        if(!Manifest->TryGetStringField(TEXT("seakeeping_environment_file"),EnvironmentFile)||EnvironmentFile!=TEXT("seakeeping_environment.json")||!Manifest->TryGetStringField(TEXT("seakeeping_environment_sha256"),EnvironmentHash)||!FleetFileHash(Directory/EnvironmentFile,EnvironmentHash,131072))return false;
        if(!CopyTo.IsEmpty()&&(IFileManager::Get().Copy(*(CopyTo/EnvironmentFile),*(Directory/EnvironmentFile))!=COPY_OK||!FleetFileHash(CopyTo/EnvironmentFile,EnvironmentHash,131072)))return false;
    }
    for(const auto& Value:Manifest->GetArrayField(TEXT("actors"))) {
        const auto Actor=Value->AsObject();if(Actor->GetStringField(TEXT("class"))!=TEXT("ship"))continue;
        FString ActorMode;const bool HasMode=Actor->TryGetStringField(TEXT("seakeeping_mode"),ActorMode);
        if(Mode==TEXT("appearance")){if(HasMode&&ActorMode!=Mode)return false;continue;}
        FString Model;const TArray<TSharedPtr<FJsonValue>>* Records=nullptr;
        if(!HasMode||ActorMode!=Mode||!Actor->TryGetStringField(TEXT("visual_model"),Model)||!FleetToken(Model)||!Actor->TryGetArrayField(TEXT("seakeeping_records"),Records)||Records->Num()!=2)return false;
        for(int32 I=0;I<Records->Num();++I) {
            const auto Record=(*Records)[I]->AsObject();const TSharedPtr<FJsonObject>* Item=nullptr;const TSharedPtr<FJsonObject>* Convergence=nullptr;const TSharedPtr<FJsonObject>* Request=nullptr;
            if(!Record||!Record->TryGetObjectField(TEXT("coefficients"),Item)||!Record->TryGetObjectField(TEXT("convergence"),Convergence)||!Record->TryGetObjectField(TEXT("request"),Request))return false;
            bool Passed=false,Resolved=false;FString Relative,Hash,Declared,RequestHash;double Wavelength=0,Change=0,AbsoluteChange=0;
            const double ExpectedWavelength=I==0?24.:9.;
            if(!(*Convergence)->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!(*Convergence)->TryGetNumberField(TEXT("relative_change"),Change)||!FMath::IsFinite(Change)||Change<0)return false;
            const bool HasAbsolute=(*Convergence)->TryGetNumberField(TEXT("absolute_change_per_unit_wave_m"),AbsoluteChange);
            if(Change>=.05&&(!HasAbsolute||!FMath::IsFinite(AbsoluteChange)||AbsoluteChange<0||AbsoluteChange>=.001))return false;
            if(!(*Item)->TryGetBoolField(TEXT("recommended_wavelength_resolution_passed"),Resolved)||!Resolved||!(*Item)->TryGetNumberField(TEXT("wavelength_m"),Wavelength)||Wavelength!=ExpectedWavelength||!(*Item)->TryGetStringField(TEXT("model_id"),Declared)||Declared!=Model||!(*Item)->TryGetStringField(TEXT("hull_file"),Relative)||!(*Item)->TryGetStringField(TEXT("hull_sha256"),Hash)||Hash.Len()!=64||Relative!=TEXT("hydrodynamic_hulls/")+Hash+TEXT(".json"))return false;
            for(TCHAR C:Hash)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;
            if(!(*Request)->TryGetStringField(TEXT("model_id"),Declared)||Declared!=Model||!(*Request)->TryGetStringField(TEXT("hull_sha256"),RequestHash)||RequestHash!=Hash||!FleetFileHash(Directory/Relative,Hash,131072))return false;
            if(!CopyTo.IsEmpty()) {
                IFileManager::Get().MakeDirectory(*(CopyTo/TEXT("hydrodynamic_hulls")),true);
                if(IFileManager::Get().Copy(*(CopyTo/Relative),*(Directory/Relative))!=COPY_OK||!FleetFileHash(CopyTo/Relative,Hash,131072))return false;
            }
        }
    }
    return true;
}
// Only replay the bounded XML snapshots next to the clip. They are provenance;
// Unreal never executes or dynamically loads their model code.
bool FleetFlightFiles(const TSharedPtr<FJsonObject>& Manifest,const FString& Directory) {
    const TArray<TSharedPtr<FJsonValue>>* Models=nullptr;
    if(!Manifest->TryGetArrayField(TEXT("flight_models"),Models)||Models->Num()>32)return false;
    TMap<FString,FString> Profiles;
    TMap<FString,TSharedPtr<FJsonObject>> Definitions;
    FString ExpectedLibraryHash;
    if(!Models->IsEmpty()&&!Manifest->TryGetStringField(TEXT("flight_profile_library_sha256"),ExpectedLibraryHash))return false;
    FString LibraryPath=FPaths::ProjectDir()/TEXT("data/dynamics/flight_profiles.json"),RelativeLibrary;
    if(Manifest->TryGetStringField(TEXT("flight_profile_library_file"),RelativeLibrary)) {
        if(RelativeLibrary!=TEXT("flight_profile_library.json"))return false;
        LibraryPath=Directory/RelativeLibrary;
    }
    FString LibraryText;TSharedPtr<FJsonObject> Library;
    if(!Models->IsEmpty()&&(!FleetFileHash(LibraryPath,ExpectedLibraryHash,1024*1024)||!FFileHelper::LoadFileToString(LibraryText,*LibraryPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(LibraryText),Library)||!Library||!Library->HasTypedField<EJson::Object>(TEXT("profiles"))||Library->GetObjectField(TEXT("profiles"))->Values.Num()>512))return false;
    for(const auto& Value:*Models) {
        const auto Item=Value->AsObject();FString Id,Relative,Hash;const TSharedPtr<FJsonObject>* Profile=nullptr;
        if(!Item||!Item->TryGetStringField(TEXT("profile_id"),Id)||!FleetToken(Id)||Profiles.Contains(Id)||!Item->TryGetStringField(TEXT("model_xml_file"),Relative)||!Item->TryGetStringField(TEXT("model_xml_sha256"),Hash)||!Item->TryGetObjectField(TEXT("profile"),Profile)||Hash.Len()!=64||Relative!=TEXT("flight_models/")+Hash+TEXT(".xml"))return false;
        for(TCHAR C:Hash)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;
        if(!FleetFileHash(Directory/Relative,Hash,65536))return false;
        const TSharedPtr<FJsonObject>* Original=nullptr;FString DeclaredId,LibraryHash;
        if(!Library->GetObjectField(TEXT("profiles"))->TryGetObjectField(Id,Original)||(*Profile)->Values.Num()!=(*Original)->Values.Num()+2||!(*Profile)->TryGetStringField(TEXT("id"),DeclaredId)||DeclaredId!=Id||!(*Profile)->TryGetStringField(TEXT("library_sha256"),LibraryHash)||LibraryHash!=ExpectedLibraryHash)return false;
        for(const auto& Pair:(*Original)->Values){const auto Declared=(*Profile)->TryGetField(FString(*Pair.Key));if(!Declared||!FJsonValue::CompareEqual(*Declared,*Pair.Value))return false;}
        Profiles.Add(Id,Hash);
        Definitions.Add(Id,*Profile);
    }
    for(const auto& Value:Manifest->GetArrayField(TEXT("actors"))) {
        const auto Actor=Value->AsObject();if(Actor->GetStringField(TEXT("class"))!=TEXT("aircraft"))continue;
        FString Id,Hash;const TSharedPtr<FJsonObject>* Definition=nullptr;
        if(!Actor->TryGetStringField(TEXT("flight_profile_id"),Id)||!Actor->TryGetStringField(TEXT("flight_model_xml_sha256"),Hash)||!Profiles.Contains(Id)||Profiles[Id]!=Hash||!Actor->TryGetObjectField(TEXT("flight_profile"),Definition)||!FJsonValue::CompareEqual(FJsonValueObject(*Definition),FJsonValueObject(Definitions[Id])))return false;
    }
    return true;
}
// Every quad motor is bound to the preserved profile, an explicit visual part
// and one analytically validated TTM1 trajectory. Missing streams fail closed.
bool FleetMotorFiles(const TSharedPtr<FJsonObject>& Manifest,const FString& Directory,truthmotor::Clip& Clip,TMap<FString,int32>& Tracks,const FString& CopyTo=FString()) {
    Clip=truthmotor::Clip();Tracks.Empty();TMap<FString,truthmotor::Law> Expected;
    const auto& Actors=Manifest->GetArrayField(TEXT("actors"));
    for(const auto& Value:Actors){const auto Actor=Value->AsObject();const TSharedPtr<FJsonObject>* Profile=nullptr;FString Integration;
        if(!Actor->TryGetObjectField(TEXT("flight_profile"),Profile)||!(*Profile)->TryGetStringField(TEXT("integration"),Integration)||Integration!=TEXT("multirotor_powered_v1"))continue;
        const TArray<TSharedPtr<FJsonValue>>* Motors=nullptr;double Tau=0,Acceleration=0;
        if(!(*Profile)->TryGetArrayField(TEXT("motors"),Motors)||Motors->Num()!=4||!(*Profile)->TryGetNumberField(TEXT("motor_tau_s"),Tau)||!(*Profile)->TryGetNumberField(TEXT("motor_acceleration_rad_s2"),Acceleration))return false;
        for(const auto& M:*Motors){const auto Motor=M->AsObject();FString Name;double Spin=0;
            if(!Motor||!Motor->TryGetStringField(TEXT("part_name"),Name)||!FleetToken(Name)||!Motor->TryGetNumberField(TEXT("spin"),Spin)||(Spin!=1&&Spin!=-1))return false;
            const FString Key=Actor->GetStringField(TEXT("id"))+TEXT("/")+Name;if(Expected.Contains(Key))return false;
            Expected.Add(Key,{Tau,Acceleration,Spin});}}
    const TSharedPtr<FJsonObject>* Stream=nullptr;
    if(!Manifest->TryGetObjectField(TEXT("motor_stream"),Stream))return Expected.IsEmpty()&&!Manifest->HasField(TEXT("motor_stream"));
    if(Expected.IsEmpty())return false;
    FString Relative,Hash;double Count=0,Ticks=0,Step=0;const TArray<TSharedPtr<FJsonValue>>* Bindings=nullptr;
    if(!(*Stream)->TryGetStringField(TEXT("binary_file"),Relative)||Relative!=TEXT("motors.bin")||!(*Stream)->TryGetStringField(TEXT("binary_sha256"),Hash)||!(*Stream)->TryGetNumberField(TEXT("tracks"),Count)||Count!=Expected.Num()||!(*Stream)->TryGetNumberField(TEXT("ticks"),Ticks)||!(*Stream)->TryGetNumberField(TEXT("step_s"),Step)||!(*Stream)->TryGetArrayField(TEXT("bindings"),Bindings)||Bindings->Num()!=Expected.Num()||!FleetFileHash(Directory/Relative,Hash,512ll*1024*1024))return false;
    TArray<uint8> Bytes;std::string Error;
    if(!FFileHelper::LoadFileToArray(Bytes,*(Directory/Relative))||!Clip.load(Bytes.GetData(),Bytes.Num(),Error)||Count!=Clip.count||Ticks!=Clip.ticks||Step!=Clip.step)return false;
    TSet<int32> Indices;
    for(const auto& Value:*Bindings){const auto Binding=Value->AsObject();FString Actor,Part;double Index=0;
        if(!Binding||!Binding->TryGetStringField(TEXT("actor_id"),Actor)||!Binding->TryGetStringField(TEXT("part_name"),Part)||!Binding->TryGetNumberField(TEXT("track_index"),Index)||!FMath::IsFinite(Index)||Index<0||Index>=Count||Index!=FMath::FloorToDouble(Index)||Indices.Contains(int32(Index)))return false;
        const FString Key=Actor+TEXT("/")+Part;if(!Expected.Contains(Key)||Tracks.Contains(Key))return false;
        const auto& A=Expected[Key];const auto& B=Clip.laws[int32(Index)];if(A.tau!=B.tau||A.acceleration!=B.acceleration||A.spin!=B.spin)return false;
        Tracks.Add(Key,int32(Index));Indices.Add(int32(Index));}
    if(Tracks.Num()!=Expected.Num())return false;
    if(!CopyTo.IsEmpty()&&(IFileManager::Get().Copy(*(CopyTo/Relative),*(Directory/Relative))!=COPY_OK||!FleetFileHash(CopyTo/Relative,Hash,512ll*1024*1024)))return false;
    return true;
}
}
bool ATruthSimulation::LoadFleetClip(const FString& Path) {
    FString Text;TSharedPtr<FJsonObject> Manifest;
    auto Fail=[this](const TCHAR* Message){SetStatus(Message);return false;};
    if(IFileManager::Get().FileSize(*Path)>4*1024*1024)return Fail(TEXT("Fleet manifest exceeds size limit."));
    if(!FFileHelper::LoadFileToString(Text,*Path)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Manifest)||!Manifest)return Fail(TEXT("Cannot read fleet manifest."));
    FString Binary,Hash,SceneHash,Utc;double Duration=0,Ships=0,Large=0,Planes=0,ClipSeed=0;bool Static=false;
    const TArray<TSharedPtr<FJsonValue>>* Actors=nullptr;
    if(!Manifest->TryGetStringField(TEXT("binary_file"),Binary)||!Manifest->TryGetStringField(TEXT("binary_sha256"),Hash)||!Manifest->TryGetStringField(TEXT("scene_sha256"),SceneHash)||!Manifest->TryGetStringField(TEXT("utc"),Utc)||!Manifest->TryGetNumberField(TEXT("duration_s"),Duration)||!Manifest->TryGetNumberField(TEXT("ships"),Ships)||!Manifest->TryGetNumberField(TEXT("large_ships"),Large)||!Manifest->TryGetNumberField(TEXT("aircraft"),Planes)||!Manifest->TryGetNumberField(TEXT("seed"),ClipSeed)||!Manifest->TryGetBoolField(TEXT("static_water"),Static)||!Manifest->TryGetArrayField(TEXT("actors"),Actors))return Fail(TEXT("Incomplete fleet manifest."));
    if(!FMath::IsFinite(Duration)||Duration<.1||Duration>3600||!FMath::IsFinite(ClipSeed)||ClipSeed<int64(MIN_int32)||ClipSeed>MAX_int32||ClipSeed!=FMath::FloorToDouble(ClipSeed))return Fail(TEXT("Invalid fleet duration or seed."));
    for(double Count:{Ships,Large,Planes})if(!FMath::IsFinite(Count)||Count<0||Count>32||Count!=FMath::FloorToDouble(Count))return Fail(TEXT("Invalid fleet counts."));
    double PlacementRadius=0;if(!FleetPlacementRadius(Manifest,PlacementRadius))return Fail(TEXT("Invalid fleet placement radius or local origin."));
    if(!FleetOceanForcing(Manifest,HasSpectralCoast(),OceanGrid,OceanWindU10,OceanFetchM,OceanWindFromDeg,OceanSeed)) {
        UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_SHIP_CLIP_REJECTED"));
        return Fail(TEXT("Ship clip and water forcing differ. Prepare matching pressure-driven motion for the applied ocean settings."));
    }
    FDateTime Date;if(!Utc.EndsWith(TEXT("Z"))||!FDateTime::ParseIso8601(*Utc,Date))return Fail(TEXT("Invalid fleet UTC."));
    const TSharedPtr<FJsonObject>* Audit=nullptr;bool Passed=false;
    if(!Manifest->TryGetObjectField(TEXT("audit"),Audit)||!(*Audit)->TryGetBoolField(TEXT("passed"),Passed)||!Passed)return Fail(TEXT("Fleet preparation audit did not pass."));
    FTCHARToUTF8 SceneBytes(*LoadedSceneText);
    if(SceneHash!=FleetHash(SceneBytes.Get(),SceneBytes.Length()))return Fail(TEXT("Fleet belongs to a different scene snapshot. Prepare it again."));
    if(Actors->Num()!=Ships+Large+Planes||Actors->IsEmpty()||Actors->Num()>32)return Fail(TEXT("Fleet actor count mismatch."));
    TSet<FString> Ids;int32 ShipActors=0,PlaneActors=0;
    for(const auto& Value:*Actors) {
        const auto Actor=Value->AsObject();FString Id,Class;double Length=0,Beam=0;
        if(!Actor||!Actor->TryGetStringField(TEXT("id"),Id)||!Actor->TryGetStringField(TEXT("class"),Class)||!Actor->TryGetNumberField(TEXT("length_m"),Length)||!Actor->TryGetNumberField(TEXT("beam_m"),Beam)||Id.IsEmpty()||Id.Len()>64||Ids.Contains(Id)||!FMath::IsFinite(Length)||Length<(Class==TEXT("aircraft")?.1:2.)||Length>(Class==TEXT("aircraft")?300:450)||!FMath::IsFinite(Beam)||Beam<(Class==TEXT("aircraft")?.1:1.)||Beam>128)return Fail(TEXT("Invalid fleet actor description."));
        for(TCHAR C:Id)if(!FChar::IsAlnum(C)&&C!='_')return Fail(TEXT("Invalid fleet actor ID."));
        if(Class==TEXT("ship")){++ShipActors;double Draft=0;if(!Actor->TryGetNumberField(TEXT("draft_m"),Draft)||!FMath::IsFinite(Draft)||Draft<=0||Draft>20)return Fail(TEXT("Invalid ship draft."));}
        else if(Class==TEXT("aircraft"))++PlaneActors;else return Fail(TEXT("Unknown fleet class."));
        Ids.Add(Id);
    }
    if(ShipActors!=Ships+Large||PlaneActors!=Planes)return Fail(TEXT("Fleet classes differ from requested counts."));
    double Schema=0;if(!Manifest->TryGetNumberField(TEXT("schema_version"),Schema)||(Schema!=1&&Schema!=2&&Schema!=3&&Schema!=4))return Fail(TEXT("Unsupported fleet schema."));
    {TMap<FString,FString> MixedAircraft;if(Schema==4&&!FleetAircraftSelection(Manifest,MixedAircraft))return Fail(TEXT("Mixed aircraft selection or actor membership differs."));}
    FString Mode;Manifest->TryGetStringField(TEXT("seakeeping_mode"),Mode);
    if(Mode==TEXT("spectral_pressure")&&Schema<2)return Fail(TEXT("Spectral ship motion requires version 2 or 3 fleet bindings and preserved hull/forcing records."));
    FString VisualPath=FPaths::ProjectDir()/TEXT("data/assets/vehicles/original_fleet/runtime_catalog.json");
    FString Boat=TEXT("Workboat"),LargeBoat=TEXT("CargoShip"),Plane=TEXT("Aircraft");
    TArray<FString> ShipSelection;TMap<FString,FString> ShipModels,ShipRoles;
    if(Schema>=2) {
        FString Relative,VisualHash;const TSharedPtr<FJsonObject>* Requested=nullptr;
        if(!Manifest->TryGetStringField(TEXT("visual_catalog_file"),Relative)||Relative!=TEXT("data/assets/vehicles/fleet_catalog.json")||!Manifest->TryGetStringField(TEXT("visual_catalog_sha256"),VisualHash)||!Manifest->TryGetObjectField(TEXT("requested_models"),Requested))return Fail(TEXT("Fleet visual bindings missing."));
        VisualPath=FPaths::ProjectDir()/Relative;
        if(!FleetFileHash(VisualPath,VisualHash,FleetCatalogByteLimit))return Fail(TEXT("Fleet model catalog changed. Prepare it again."));
        if(Schema==3) {
            if(!FleetShipSelection(Manifest,ShipSelection,ShipModels,ShipRoles))return Fail(TEXT("Mixed ship selection, role counts or actor membership differ."));
            TSharedPtr<FJsonObject> BoundCatalog;const TSharedPtr<FJsonObject>* BoundModels=nullptr;
            if(!FleetJsonFile(VisualPath,VisualHash,FleetCatalogByteLimit,BoundCatalog)||!BoundCatalog->TryGetObjectField(TEXT("models"),BoundModels))return Fail(TEXT("Cannot read mixed ship visual registry."));
            for(const auto& Item:Manifest->GetArrayField(TEXT("ship_fleet"))){const auto Entry=Item->AsObject();const TSharedPtr<FJsonObject>* Spec=nullptr;FString VesselRole,Class;bool Geometry=false,Playback=false;
                if(!(*BoundModels)->TryGetObjectField(Entry->GetStringField(TEXT("model_id")),Spec)||!(*Spec)->TryGetStringField(TEXT("fleet_role"),VesselRole)||VesselRole!=Entry->GetStringField(TEXT("role"))||!(*Spec)->TryGetStringField(TEXT("class_name"),Class)||Class!=TEXT("ship")||!(*Spec)->TryGetBoolField(TEXT("geometry_ready"),Geometry)||!Geometry||!(*Spec)->TryGetBoolField(TEXT("playback_ready"),Playback)||!Playback)return Fail(TEXT("Mixed ship model is unavailable or has a different catalog role."));}
            bool FoundBoat=false,FoundLarge=false;
            for(const auto& Item:Manifest->GetArrayField(TEXT("ship_fleet"))){const auto Entry=Item->AsObject();const FString VesselRole=Entry->GetStringField(TEXT("role"));if(VesselRole==TEXT("boat")&&!FoundBoat){Boat=Entry->GetStringField(TEXT("model_id"));FoundBoat=true;}if(VesselRole==TEXT("large_ship")&&!FoundLarge){LargeBoat=Entry->GetStringField(TEXT("model_id"));FoundLarge=true;}}
        }
        for(const auto& Entry:TArray<TPair<const TCHAR*,FString*>>{{TEXT("boat"),&Boat},{TEXT("large_ship"),&LargeBoat},{TEXT("aircraft"),&Plane}}) {
            const double Count=Entry.Value==&Boat?Ships:Entry.Value==&LargeBoat?Large:Planes;
            if(Count>0&&(Schema==2||Entry.Value==&Plane)&&(!(*Requested)->TryGetStringField(Entry.Key,*Entry.Value)||!FleetToken(*Entry.Value)))return Fail(TEXT("Invalid requested fleet model."));
        }
        if(!FleetFlightFiles(Manifest,FPaths::GetPath(Path)))return Fail(TEXT("Flight model snapshot checksum or binding failed."));
        FString LibraryHash;
        if(Planes>0&&(!Manifest->TryGetStringField(TEXT("flight_profile_library_sha256"),LibraryHash)||!FleetFileHash(FPaths::ProjectDir()/TEXT("data/dynamics/flight_profiles.json"),LibraryHash,1024*1024)))return Fail(TEXT("Flight profile library changed. Prepare it again."));
    }
    TArray<uint8> Bytes;
    if(FPaths::IsRelative(Binary))Binary=FPaths::GetPath(Path)/Binary;
    if(IFileManager::Get().FileSize(*Binary)>512ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Binary)||FleetHash(Bytes.GetData(),Bytes.Num())!=Hash)return Fail(TEXT("Fleet binary missing, oversized or checksum mismatch."));
    truthfleet::Clip Prepared;std::string Error;
    if(!Prepared.load(Bytes.GetData(),Bytes.Num(),Error)||Prepared.count!=Actors->Num()||Prepared.duration()+1e-9<Duration+.04)return Fail(TEXT("Fleet replay bounds or duration failed."));
    if(Schema>=2&&!FleetSeakeepingFiles(Manifest,FPaths::GetPath(Path),FString(),Prepared.ticks))return Fail(TEXT("Ship wave-response provenance, hull snapshot or force history failed."));
    truthmotor::Clip Motors;TMap<FString,int32> MotorTracks;
    if(!FleetMotorFiles(Manifest,FPaths::GetPath(Path),Motors,MotorTracks)||(!Motors.samples.empty()&&(Motors.ticks!=Prepared.ticks||Motors.step!=Prepared.step)))return Fail(TEXT("Motor trajectory, profile binding or duration failed."));
    FleetMotorClip=MoveTemp(Motors);FleetMotorTracks=MoveTemp(MotorTracks);
    Manifest->SetStringField(TEXT("binary_file"),Binary);FleetClip=MoveTemp(Prepared);FleetManifest=Manifest;
    FleetVisualCatalogPath=VisualPath;FleetClipDirectory=FPaths::ConvertRelativePathToFull(FPaths::GetPath(Path));BoatModelId=Boat;LargeShipModelId=LargeBoat;AircraftModelId=Plane;
    ShipFleetModelIds=MoveTemp(ShipSelection);
    ShipCount=int32(Ships);LargeShipCount=int32(Large);AircraftCount=int32(Planes);
    const auto RejectCommitted=[this,&Fail](const TCHAR* Message) {
        // These helpers require the candidate's committed paths and count.
        // A failed integrity check must not leave reusable candidate motion.
        FleetManifest.Reset();FleetClip=truthfleet::Clip();FleetMotorClip=truthmotor::Clip();FleetMotorTracks.Empty();
        FleetClipDirectory.Empty();FleetVisualAssignments.Empty();FleetInspectionIndex=INDEX_NONE;
        return Fail(Message);
    };
    if(!FleetWindMatches()||!PreserveAircraftWeather(FString()))return RejectCommitted(TEXT("Aircraft wind settings, input history or source provenance differ. Prepare matching physical aircraft motion."));
    if(!PreserveFleetHistoryReuse(FString()))return RejectCommitted(TEXT("Composed fleet parent snapshots or reuse provenance failed."));
    FString SeakeepingMode;Manifest->TryGetStringField(TEXT("seakeeping_mode"),SeakeepingMode);bLinearShipSeakeeping=SeakeepingMode==TEXT("bem_linear");
    if(SeakeepingMode==TEXT("spectral_pressure"))UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SPECTRAL_SHIP_CLIP_BOUND ships=%d grid=%d wind_u10=%.9f fetch=%.9f from=%.9f seed=%d ticks=%u"),ShipActors,OceanGrid,OceanWindU10,OceanFetchM,OceanWindFromDeg,OceanSeed,FleetClip.ticks);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FLEET_LOADED ships=%d aircraft=%d seconds=%.3f"),ShipActors,PlaneActors,Duration);return true;
}
bool ATruthSimulation::FleetMatches() const {
    if(!FleetManifest)return false;
    if(!FleetWindMatches())return false;
    if(!FleetOceanForcing(FleetManifest,HasSpectralCoast(),OceanGrid,OceanWindU10,OceanFetchM,OceanWindFromDeg,OceanSeed))return false;
    FString SeakeepingMode;FleetManifest->TryGetStringField(TEXT("seakeeping_mode"),SeakeepingMode);
    if((SeakeepingMode==TEXT("bem_linear"))!=bLinearShipSeakeeping)return false;
    const double Schema=FleetManifest->GetNumberField(TEXT("schema_version"));
    if(Schema>=2) {
        if(!FleetFileHash(FleetVisualCatalogPath,FleetManifest->GetStringField(TEXT("visual_catalog_sha256")),FleetCatalogByteLimit))return false;
        if(Schema==3){TArray<FString> Selection;TMap<FString,FString> Models,Roles;if(!FleetShipSelection(FleetManifest,Selection,Models,Roles)||Selection!=ShipFleetModelIds)return false;}
        else if(!ShipFleetModelIds.IsEmpty())return false;
        const auto Models=FleetManifest->GetObjectField(TEXT("requested_models"));FString Id;
        for(const auto& Entry:TArray<TPair<const TCHAR*,FString>>{{TEXT("boat"),BoatModelId},{TEXT("large_ship"),LargeShipModelId},{TEXT("aircraft"),AircraftModelId}}) {
            const int32 Count=Entry.Key==FString(TEXT("boat"))?ShipCount:Entry.Key==FString(TEXT("large_ship"))?LargeShipCount:AircraftCount;
            if(Count>0&&(Schema==2||Entry.Key==FString(TEXT("aircraft")))&&(!Models->TryGetStringField(Entry.Key,Id)||Id!=Entry.Value))return false;
        }
        if(AircraftCount>0&&!FleetFileHash(FPaths::ProjectDir()/TEXT("data/dynamics/flight_profiles.json"),FleetManifest->GetStringField(TEXT("flight_profile_library_sha256")),1024*1024))return false;
    } else if((ShipCount>0&&BoatModelId!=TEXT("Workboat"))||(LargeShipCount>0&&LargeShipModelId!=TEXT("CargoShip"))||(AircraftCount>0&&AircraftModelId!=TEXT("Aircraft")))return false;
    FDateTime Date;FDateTime::ParseIso8601(*FleetManifest->GetStringField(TEXT("utc")),Date);
    return Date==EnvironmentUtc&&FleetManifest->GetBoolField(TEXT("static_water"))==!bTidesEnabled&&FleetManifest->GetNumberField(TEXT("ships"))==ShipCount&&FleetManifest->GetNumberField(TEXT("large_ships"))==LargeShipCount&&FleetManifest->GetNumberField(TEXT("aircraft"))==AircraftCount&&FleetManifest->GetNumberField(TEXT("seed"))==Seed&&FleetManifest->GetNumberField(TEXT("duration_s"))+1e-8>=DurationS;
}
void ATruthSimulation::PrepareFleet(bool bRecord) {
    if(HasSpectralCoast()&&ShipCount+LargeShipCount>0&&OceanGrid>256) {SetStatus(TEXT("Matched spectral ship motion supports ocean grids up to 256. Choose 64, 128 or 256; grid 512 remains available for scenery-only runs."));if(bAutoTest)FPlatformMisc::RequestExitWithStatus(false,3);return;}
    if(!FleetToken(BoatModelId)||!FleetToken(LargeShipModelId)||!FleetToken(AircraftModelId)){SetStatus(TEXT("Invalid fleet model selection."));return;}
    if(!ShipFleetModelIds.IsEmpty()){
        if(ShipFleetModelIds.Num()>32||ShipFleetModelIds.Num()!=ShipCount+LargeShipCount){SetStatus(TEXT("Mixed ship selection count differs. Choose ship counts/models again."));return;}
        for(const FString& Id:ShipFleetModelIds)if(!FleetToken(Id)){SetStatus(TEXT("Invalid mixed ship model selection."));return;}
    }
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir());
    const FString Directory=Root/TEXT("data/fleet_clips")/FGuid::NewGuid().ToString(EGuidFormats::Digits);
    IFileManager::Get().MakeDirectory(*Directory,true);
    const FString Snapshots=Root/TEXT("data/fleet_clips/scenes");IFileManager::Get().MakeDirectory(*Snapshots,true);
    FTCHARToUTF8 SceneBytes(*LoadedSceneText);const FString SceneHash=FleetHash(SceneBytes.Get(),SceneBytes.Length());
    const FString Snapshot=Snapshots/(SceneHash+TEXT(".json"));TArray<uint8> Existing;
    const bool Matches=FFileHelper::LoadFileToArray(Existing,*Snapshot)&&FleetHash(Existing.GetData(),Existing.Num())==SceneHash;
    if(!Matches&&!FFileHelper::SaveStringToFile(LoadedSceneText,*Snapshot,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)){SetStatus(TEXT("Cannot stage fleet scene."));return;}
    FString Args=FString::Printf(TEXT("\"%s\" --scene \"%s\" --output \"%s\" --ships %d --large-ships %d --aircraft %d --duration %.9f --seed %d --utc %s%s"),*(Root/TEXT("tools/prepare_fleet.py")),*Snapshot,*Directory,ShipCount,LargeShipCount,AircraftCount,DurationS,Seed,*EnvironmentUtc.ToIso8601(),bTidesEnabled?TEXT(""):TEXT(" --static-water"));
    Args+=FString::Printf(TEXT(" --boat-model %s --large-ship-model %s --aircraft-model %s"),*BoatModelId,*LargeShipModelId,*AircraftModelId);
    Args+=AircraftWeatherPrepareArguments();
    if(!ShipFleetModelIds.IsEmpty()){Args+=TEXT(" --ship-fleet");for(const FString& Id:ShipFleetModelIds)Args+=TEXT(" ")+Id;}
    if(FleetManifest){double PlacementRadius=0;if(!FleetPlacementRadius(FleetManifest,PlacementRadius)){SetStatus(TEXT("Invalid saved fleet placement radius."));return;}if(PlacementRadius>0)Args+=FString::Printf(TEXT(" --placement-radius %.17g"),PlacementRadius);}
    if(FleetManifest&&AircraftCount>0&&FleetManifest->HasField(TEXT("scenario_metadata"))) {
        const TSharedPtr<FJsonObject>* Scenario=nullptr;
        if(!FleetManifest->TryGetObjectField(TEXT("scenario_metadata"),Scenario)){SetStatus(TEXT("Invalid saved aircraft scenario settings."));return;}
        if((*Scenario)->HasField(TEXT("aircraft_altitude_override_asl_m"))) {
            double Altitude=0;
            if(!(*Scenario)->TryGetNumberField(TEXT("aircraft_altitude_override_asl_m"),Altitude)||!FMath::IsFinite(Altitude)||Altitude< -500||Altitude>20000) {
                SetStatus(TEXT("Invalid saved aircraft altitude override. Choose a valid fleet clip before preparing motion."));return;
            }
            Args+=FString::Printf(TEXT(" --aircraft-altitude %.17g"),Altitude);
        }
    }
    if(HasSpectralCoast()&&ShipCount+LargeShipCount>0)Args+=FString::Printf(TEXT(" --seakeeping spectral_pressure --ocean-grid %d --ocean-wind %.17g --ocean-fetch %.17g --ocean-wind-from %.17g --ocean-seed %d"),OceanGrid,OceanWindU10,OceanFetchM,OceanWindFromDeg,OceanSeed);
    else if(bLinearShipSeakeeping)Args+=TEXT(" --seakeeping bem_linear");
    FString Python=FPlatformMisc::GetEnvironmentVariable(TEXT("TRUTHTRACKS_PYTHON"));if(Python.IsEmpty())Python=Root/TEXT(".venv/Scripts/python.exe");
    PreparationProcess=FPlatformProcess::CreateProc(*Python,*Args,false,true,true,nullptr,0,*Root,nullptr);
    if(!PreparationProcess.IsValid()){SetStatus(TEXT("Cannot launch fleet preparation. Install tools/requirements-fleet.lock.txt."));return;}
    bPreparing=true;bPreparingFleet=true;bPendingRecord=bRecord;PreparedScenePath=Directory/TEXT("manifest.json");PreparationStatusPath=Directory/TEXT("status.json");LastPreparationMessage.Empty();PreparationPollElapsed=0;
    SetStatus(TEXT("Preparing ships and aircraft; checking depth, hull clearance and flight envelope…"));
}
bool ATruthSimulation::BuildFleet() {
    for(auto& Target:FleetTargets)for(int32 I=Target.Parts.Num()-1;I>=0;--I){SceneComponents.Remove(Target.Parts[I]);Target.Parts[I]->DestroyComponent();}
    FleetTargets.Empty();FleetVisualAssignments.Empty();FleetInspectionIndex=INDEX_NONE;FleetNoise.Initialize(Seed^0x7139);
    if(ShipCount+LargeShipCount+AircraftCount==0){UpdateVesselWakes(0);return true;}
    FString CatalogText;TSharedPtr<FJsonObject> Catalog;
    const FString CatalogPath=FleetVisualCatalogPath;
    const bool Bound=FleetManifest&&FleetManifest->GetNumberField(TEXT("schema_version"))>=2;
    const bool Heterogeneous=FleetManifest&&FleetManifest->GetNumberField(TEXT("schema_version"))==3;
    TMap<FString,FString> AircraftModels;const bool MixedAircraft=FleetManifest&&FleetManifest->GetNumberField(TEXT("schema_version"))==4;
    if(MixedAircraft&&!FleetAircraftSelection(FleetManifest,AircraftModels))return false;
    const TSharedPtr<FJsonObject>* Models=nullptr;
    auto Fail=[this](){SetStatus(TEXT("Fleet model geometry, profile or catalog is mismatched. Prepare the assets and fleet again."));UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FLEET_ASSET_MISSING"));return false;};
    if(!FFileHelper::LoadFileToString(CatalogText,*CatalogPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(CatalogText),Catalog)||!Catalog||!Catalog->TryGetObjectField(TEXT("models"),Models))return Fail();
    TArray<FString> ShipSelection;TMap<FString,FString> ShipModels,ShipRoles;
    if(Heterogeneous&&!FleetShipSelection(FleetManifest,ShipSelection,ShipModels,ShipRoles))return Fail();
    TMap<FString,UStaticMesh*> Meshes;
    TMap<FString,UMaterialInterface*> PaintTemplates;
    bool PaintReadbacksPassed=true;
    FString PaintName;FLinearColor PaintColor;
    if(!FleetPaintColor(AircraftPaint,TEXT(""),Seed,PaintName,PaintColor))return Fail();
    TMap<FString,TSharedPtr<FJsonObject>> Selected;
    TMap<FString,int32> RoleCounts;
    auto ModelFor=[Bound](const TSharedPtr<FJsonObject>& Actor){return Bound?Actor->GetStringField(TEXT("visual_model")):(Actor->GetStringField(TEXT("class"))==TEXT("ship")?(Actor->GetNumberField(TEXT("length_m"))>50?FString(TEXT("CargoShip")):FString(TEXT("Workboat"))):FString(TEXT("Aircraft")));};
    // Preflight every model before allocating scene components. Unsupported
    // dimensions fail visibly; detailed models are never stretched to fit.
    for(const auto& Value:FleetManifest->GetArrayField(TEXT("actors"))) {
        const auto Actor=Value->AsObject();const bool Ship=Actor->GetStringField(TEXT("class"))==TEXT("ship");
        const double L=Actor->GetNumberField(TEXT("length_m")),B=Actor->GetNumberField(TEXT("beam_m"));
        FString Model;if(Bound&&(!Actor->TryGetStringField(TEXT("visual_model"),Model)||!FleetToken(Model)))return Fail();Model=ModelFor(Actor);
        const TSharedPtr<FJsonObject>* Spec=nullptr;const TSharedPtr<FJsonObject>* Parts=nullptr;
        double ModelL=0,ModelB=0,ModelDraft=0;
        if(!(*Models)->TryGetObjectField(Model,Spec)||!(*Spec)->TryGetNumberField(TEXT("length_m"),ModelL)||!(*Spec)->TryGetNumberField(TEXT("beam_m"),ModelB)||!FMath::IsNearlyEqual(L,ModelL,1e-6)||!FMath::IsNearlyEqual(B,ModelB,1e-6)||!(*Spec)->TryGetObjectField(TEXT("parts"),Parts))return Fail();
        if(Ship&&(!(*Spec)->TryGetNumberField(TEXT("draft_m"),ModelDraft)||!FMath::IsNearlyEqual(Actor->GetNumberField(TEXT("draft_m")),ModelDraft,1e-6)))return Fail();
        if(Bound) {
            FString Class,FleetRole,Profile,ActorProfile;bool Geometry=false,Playback=false;double H=0,ActorH=0;
            if(!(*Spec)->TryGetStringField(TEXT("class_name"),Class)||Class!=Actor->GetStringField(TEXT("class"))||!(*Spec)->TryGetStringField(TEXT("fleet_role"),FleetRole)||!(*Spec)->TryGetBoolField(TEXT("geometry_ready"),Geometry)||!Geometry||!(*Spec)->TryGetBoolField(TEXT("playback_ready"),Playback)||!Playback||!(*Spec)->TryGetNumberField(TEXT("height_m"),H)||!Actor->TryGetNumberField(TEXT("height_m"),ActorH)||!FMath::IsFinite(ActorH)||!FMath::IsNearlyEqual(H,ActorH,1e-6))return Fail();
            const auto Requested=FleetManifest->GetObjectField(TEXT("requested_models"));FString RequestedId;
            if((Ship&&FleetRole!=TEXT("boat")&&FleetRole!=TEXT("large_ship"))||(!Ship&&FleetRole!=TEXT("aircraft")))return Fail();
            if(Ship&&Heterogeneous){const FString ActorId=Actor->GetStringField(TEXT("id"));if(!ShipModels.Contains(ActorId)||ShipModels[ActorId]!=Model||ShipRoles[ActorId]!=FleetRole)return Fail();}
            else if(!Ship&&MixedAircraft){if(AircraftModels.FindRef(Actor->GetStringField(TEXT("id")))!=Model)return Fail();}
            else if(!Requested->TryGetStringField(FleetRole,RequestedId)||RequestedId!=Model)return Fail();
            RoleCounts.FindOrAdd(FleetRole)++;
            if(!Ship&&(!(*Spec)->TryGetStringField(TEXT("trajectory_profile"),Profile)||!Actor->TryGetStringField(TEXT("flight_profile_id"),ActorProfile)||Profile!=ActorProfile))return Fail();
            if(!Ship&&!FleetProfileGeometry(Actor,*Spec,L,B)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FLEET_PROFILE_GEOMETRY_REJECTED model=%s"),*Model);return Fail();}
        }
        if(!(*Parts)->HasTypedField<EJson::Object>(TEXT("Body"))||(*Parts)->Values.Num()>17||(Ship&&(*Parts)->Values.Num()!=1))return Fail();
        if(Bound&&!Ship){const auto Profile=Actor->GetObjectField(TEXT("flight_profile"));
            if(Profile->GetStringField(TEXT("integration"))==TEXT("multirotor_powered_v1")){
                if((*Parts)->Values.Num()!=5)return Fail();
                for(const auto& Entry:(*Parts)->Values)if(Entry.Key!=TEXT("Body")&&!FleetMotorTracks.Contains(Actor->GetStringField(TEXT("id"))+TEXT("/")+Entry.Key))return Fail();}}
        TSet<FString> PartNames;
        for(const auto& Entry:(*Parts)->Values) {
            const FString Part(*Entry.Key);const auto Item=Entry.Value->AsObject();FString Path;FVector Position;
            if(!FleetToken(Part)||Part.Len()>32||PartNames.Contains(Part.ToLower())||!Item||!Item->TryGetStringField(TEXT("path"),Path)||Path.Len()>256||!Path.StartsWith(TEXT("/Game/Vehicles/")))return Fail();
            if((Part.ToLower()==TEXT("body")&&Part!=TEXT("Body"))||(Part.ToLower()==TEXT("propeller")&&Part!=TEXT("Propeller")))return Fail();
            PartNames.Add(Part.ToLower());
            if(Bound&&(!FleetVector(Item,TEXT("position_flu_m"),Position,300)||(Part==TEXT("Body")&&!Position.IsNearlyZero(1e-9))))return Fail();
            FVector Axis;double Rpm=0,Phase=0;
            if(Part!=TEXT("Body")&&(Bound?!FleetRotor(Item,Part,Axis,Rpm,Phase):Part!=TEXT("Propeller")))return Fail();
            FString Motion;if(Part==TEXT("Body")&&Item->HasField(TEXT("motion"))&&(!Item->TryGetStringField(TEXT("motion"),Motion)||Motion!=TEXT("static")))return Fail();
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Path);if(!Mesh)return Fail();
            FVector Origin,Extent;const auto Bounds=Mesh->GetBounds();
            if(!FleetVector(Item,TEXT("bounds_origin_cm"),Origin,30000)||!FleetVector(Item,TEXT("bounds_extent_cm"),Extent,30000)||!Bounds.Origin.Equals(Origin,.1)||!Bounds.BoxExtent.Equals(Extent,.1))return Fail();
            Meshes.Add(Model+TEXT("/")+Part,Mesh);
        }
        Selected.Add(Model,*Spec);
        if(!Ship&&AircraftPaint!=TEXT("Source")) {
            const TSharedPtr<FJsonObject>* Paint=nullptr;const TSharedPtr<FJsonObject>* PaintParts=nullptr;const TSharedPtr<FJsonObject>* PaintMeshes=nullptr;
            if(!(*Spec)->TryGetObjectField(TEXT("solid_paint"),Paint)||!(*Paint)->TryGetObjectField(TEXT("parts"),PaintParts)||(*PaintParts)->Values.IsEmpty()||!(*Paint)->TryGetObjectField(TEXT("mesh_paths"),PaintMeshes))return Fail();
            for(const auto& Entry:(*PaintParts)->Values){const FString Name(*Entry.Key);auto* Mesh=Meshes.FindRef(Model+TEXT("/")+Name);FString Path;const TArray<TSharedPtr<FJsonValue>>* Slots=nullptr;
                if(!Mesh||!(*PaintMeshes)->TryGetStringField(Name,Path)||Mesh->GetPathName()!=Path||!Entry.Value->TryGetArray(Slots)||Slots->IsEmpty()||Slots->Num()>256)return Fail();
                TSet<int32> Seen;for(const auto& SlotValue:*Slots){const auto Slot=SlotValue->AsObject();if(!FleetPaintSlot(Slot,Mesh,PaintTemplates))return Fail();const int32 Index=Slot->GetIntegerField(TEXT("slot"));if(Seen.Contains(Index))return Fail();Seen.Add(Index);}
            }
        }
    }
    if(Bound&&(RoleCounts.FindRef(TEXT("boat"))!=ShipCount||RoleCounts.FindRef(TEXT("large_ship"))!=LargeShipCount||RoleCounts.FindRef(TEXT("aircraft"))!=AircraftCount))return Fail();
    for(const auto& Value:FleetManifest->GetArrayField(TEXT("actors"))) {
        const auto Actor=Value->AsObject();FTruthFleetTarget Target;Target.Id=Actor->GetStringField(TEXT("id"));Target.Class=Actor->GetStringField(TEXT("class"));
        const double L=Actor->GetNumberField(TEXT("length_m")),B=Actor->GetNumberField(TEXT("beam_m"));
        const FString Model=ModelFor(Actor);Target.ModelId=Model;
        const auto Spec=Selected[Model],Parts=Spec->GetObjectField(TEXT("parts"));
        auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("id"),Target.Id);Proof->SetStringField(TEXT("model_id"),Model);
        const bool PaintApplied=Target.Class==TEXT("aircraft")&&AircraftPaint!=TEXT("Source");
        FString SelectedPaint=TEXT("Source");FLinearColor SelectedColor;
        if(PaintApplied&&!FleetPaintColor(AircraftPaint,Target.Id,Seed,SelectedPaint,SelectedColor))return Fail();
        Proof->SetStringField(TEXT("paint_request"),Target.Class==TEXT("aircraft")?AircraftPaint:TEXT("Source"));Proof->SetStringField(TEXT("paint_selected"),SelectedPaint);Proof->SetBoolField(TEXT("solid_paint_applied"),PaintApplied);
        Proof->SetNumberField(TEXT("length_m"),L);Proof->SetNumberField(TEXT("beam_m"),B);Proof->SetArrayField(TEXT("root_scale"),{MakeShared<FJsonValueNumber>(1),MakeShared<FJsonValueNumber>(1),MakeShared<FJsonValueNumber>(1)});
        TArray<TSharedPtr<FJsonValue>> PartProof;
        // Root has unit scale and its origin matches the replay reference.
        Target.Root=Box(FVector::ZeroVector,FVector(100),FLinearColor::Black);Target.Root->SetVisibility(false);Target.Parts.Add(Target.Root);
        auto AddPart=[&](const FString& Name,FVector Position){
            auto* Part=NewObject<UStaticMeshComponent>(this);Part->SetStaticMesh(Meshes[Model+TEXT("/")+Name]);Part->SetMobility(EComponentMobility::Movable);
            Part->SetupAttachment(Target.Root);Part->SetRelativeLocation(FVector(Position.X,-Position.Y,Position.Z)*100);Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);
            Part->SetRenderCustomDepth(true);Part->SetCustomDepthStencilValue(1+(Targets.Num()+FleetTargets.Num())%254);Part->RegisterComponent();
            Target.Parts.Add(Part);SceneComponents.Add(Part);
            auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("name"),Name);Item->SetStringField(TEXT("mesh_path"),Part->GetStaticMesh()->GetPathName());
            TArray<TSharedPtr<FJsonValue>> MaterialProof;
            if(PaintApplied){const auto PaintParts=Spec->GetObjectField(TEXT("solid_paint"))->GetObjectField(TEXT("parts"));const TArray<TSharedPtr<FJsonValue>>* Slots=nullptr;
                if(PaintParts->TryGetArrayField(Name,Slots))for(const auto& SlotValue:*Slots){const auto Slot=SlotValue->AsObject();const int32 Index=Slot->GetIntegerField(TEXT("slot"));const FString Path=Slot->GetStringField(TEXT("template"));
                    auto* Dynamic=UMaterialInstanceDynamic::Create(PaintTemplates[Path],this);Dynamic->SetVectorParameterValue(TEXT("PaintColor"),SelectedColor);
                    for(const TCHAR* Field:{TEXT("Metallic"),TEXT("Roughness"),TEXT("Specular")})Dynamic->SetScalarParameterValue(FName(Field),Slot->GetNumberField(FString(Field).ToLower()));
                    Part->SetMaterial(Index,Dynamic);FLinearColor Actual(0,0,0,0);float Metallic=0,Roughness=0,Specular=0;
                    const bool Readback=Part->GetMaterial(Index)==Dynamic&&Dynamic->GetVectorParameterValue(FMaterialParameterInfo(TEXT("PaintColor")),Actual)&&Actual.Equals(SelectedColor,1e-6)&&Dynamic->GetScalarParameterValue(FMaterialParameterInfo(TEXT("Metallic")),Metallic)&&Dynamic->GetScalarParameterValue(FMaterialParameterInfo(TEXT("Roughness")),Roughness)&&Dynamic->GetScalarParameterValue(FMaterialParameterInfo(TEXT("Specular")),Specular)&&FMath::IsNearlyEqual(double(Metallic),Slot->GetNumberField(TEXT("metallic")),1e-6)&&FMath::IsNearlyEqual(double(Roughness),Slot->GetNumberField(TEXT("roughness")),1e-6)&&FMath::IsNearlyEqual(double(Specular),Slot->GetNumberField(TEXT("specular")),1e-6);
                    auto Material=MakeShared<FJsonObject>();Material->SetNumberField(TEXT("slot"),Index);Material->SetStringField(TEXT("source_material"),Slot->GetStringField(TEXT("source_material")));Material->SetStringField(TEXT("template"),Path);Material->SetArrayField(TEXT("base_color_linear_rgb"),{MakeShared<FJsonValueNumber>(Actual.R),MakeShared<FJsonValueNumber>(Actual.G),MakeShared<FJsonValueNumber>(Actual.B)});Material->SetNumberField(TEXT("metallic"),Metallic);Material->SetNumberField(TEXT("roughness"),Roughness);Material->SetNumberField(TEXT("specular"),Specular);Material->SetBoolField(TEXT("two_sided"),Dynamic->IsTwoSided());Material->SetBoolField(TEXT("readback_passed"),Readback);MaterialProof.Add(MakeShared<FJsonValueObject>(Material));if(!Readback)PaintReadbacksPassed=false;
                }
            }
            Item->SetArrayField(TEXT("material_overrides"),MaterialProof);
            TArray<TSharedPtr<FJsonValue>> Unchanged;
            for(int32 Index=0;Index<Part->GetNumMaterials();++Index)if(Part->GetMaterial(Index)==Part->GetStaticMesh()->GetMaterial(Index)){auto Material=MakeShared<FJsonObject>();Material->SetNumberField(TEXT("slot"),Index);Material->SetStringField(TEXT("material"),Part->GetMaterial(Index)?Part->GetMaterial(Index)->GetPathName():TEXT(""));Unchanged.Add(MakeShared<FJsonValueObject>(Material));}
            Item->SetArrayField(TEXT("unchanged_materials"),Unchanged);
            Item->SetArrayField(TEXT("position_flu_m"),{MakeShared<FJsonValueNumber>(Position.X),MakeShared<FJsonValueNumber>(Position.Y),MakeShared<FJsonValueNumber>(Position.Z)});
            const auto Bounds=Part->GetStaticMesh()->GetBounds();
            Item->SetArrayField(TEXT("bounds_origin_cm"),{MakeShared<FJsonValueNumber>(Bounds.Origin.X),MakeShared<FJsonValueNumber>(Bounds.Origin.Y),MakeShared<FJsonValueNumber>(Bounds.Origin.Z)});
            Item->SetArrayField(TEXT("bounds_extent_cm"),{MakeShared<FJsonValueNumber>(Bounds.BoxExtent.X),MakeShared<FJsonValueNumber>(Bounds.BoxExtent.Y),MakeShared<FJsonValueNumber>(Bounds.BoxExtent.Z)});
            PartProof.Add(MakeShared<FJsonValueObject>(Item));return Part;};
        AddPart(TEXT("Body"),FVector::ZeroVector);
        for(const auto& Entry:Parts->Values)if(Entry.Key!=TEXT("Body")) {
            const FString Name(*Entry.Key);FTruthFleetRotor Rotor;Rotor.PartName=Name;
            Rotor.Id=Target.Id+(Name==TEXT("Propeller")?FString(TEXT("_propeller")):TEXT("_")+Name);
            FVector Position(3.94,0,0);Rotor.Rpm=2100;
            if(Bound){const auto Item=Entry.Value->AsObject();FleetVector(Item,TEXT("position_flu_m"),Position,300);FleetRotor(Item,Name,Rotor.AxisFlu,Rotor.Rpm,Rotor.PhaseRad);}
            const FString MotorKey=Target.Id+TEXT("/")+Name;
            if(FleetMotorTracks.Contains(MotorKey)){
                Rotor.MotorTrack=FleetMotorTracks[MotorKey];const auto& Law=FleetMotorClip.laws[Rotor.MotorTrack];
                if(!Rotor.AxisFlu.Equals(FVector::UpVector,1e-12)||Rotor.Rpm*Law.spin<=0)return Fail();
                const auto& Motors=Actor->GetObjectField(TEXT("flight_profile"))->GetArrayField(TEXT("motors"));bool Found=false;
                for(const auto& M:Motors){const auto Motor=M->AsObject();if(Motor->GetStringField(TEXT("part_name"))==Name){FVector Arm;if(!FleetVector(Motor,TEXT("position_flu_m"),Arm,3)||!Arm.Equals(Position,1e-9))return Fail();Found=true;}}
                if(!Found)return Fail();}
            Rotor.Mesh=AddPart(Name,Position);Target.Rotors.Add(Rotor);
        }
        // aircraft gear v1: airport operations of models whose meshes have no landing gear (tools/aircraft_gear_v1.py)
        FString Operation;
        if(Bound&&Target.Class==TEXT("aircraft")&&Actor->TryGetStringField(TEXT("airport_operation"),Operation)) {
            static TSharedPtr<FJsonObject> GearCatalog;static bool bGearLoaded=false;
            if(!bGearLoaded){bGearLoaded=true;FString Text;
                if(FFileHelper::LoadFileToString(Text,*(FPaths::ProjectDir()/TEXT("data/assets/vehicles/aircraft_gear_v1.json"))))FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),GearCatalog);}
            const TSharedPtr<FJsonObject>* GearModels=nullptr;const TSharedPtr<FJsonObject>* GearModel=nullptr;const TSharedPtr<FJsonObject>* Vis=nullptr;const TArray<TSharedPtr<FJsonValue>>* Ops=nullptr;
            bool OpOk=false;
            if(GearCatalog&&GearCatalog->TryGetObjectField(TEXT("visibility"),Vis)&&(*Vis)->TryGetArrayField(TEXT("operations"),Ops))for(const auto& O:*Ops)OpOk|=O->AsString()==Operation;
            if(OpOk&&GearCatalog->TryGetObjectField(TEXT("models"),GearModels)&&(*GearModels)->TryGetObjectField(Model,GearModel)) {
                static UStaticMesh* Cylinder=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
                static UMaterialInterface* Master=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Vehicles/V2/Materials/M_VehV2_Opaque_OneSided_v1.M_VehV2_Opaque_OneSided_v1"));
                TMap<FString,UMaterialInstanceDynamic*> Mats;const TSharedPtr<FJsonObject>* MatSpec=nullptr;GearCatalog->TryGetObjectField(TEXT("materials"),MatSpec);
                const TSharedPtr<FJsonObject>* Heights=nullptr;double MaxH=1e9;
                if((*Vis)->TryGetObjectField(TEXT("max_height_above_clip_ground_m"),Heights)&&!(*Heights)->TryGetNumberField(Operation,MaxH))(*Heights)->TryGetNumberField(TEXT("default"),MaxH);
                double GroundZ=TNumericLimits<double>::Max();
                for(double T=0;T<=FleetClip.duration();T+=.1){truthfleet::Sample S;if(FleetClip.at(FleetTargets.Num(),T,S))GroundZ=FMath::Min(GroundZ,S.position.z);}
                Target.GearGroundZ=GroundZ;Target.GearMaxHeightM=MaxH;
                for(const auto& V:(*GearModel)->GetArrayField(TEXT("primitives"))) {
                    const auto Prim=V->AsObject();FVector C;if(!Cylinder||!Master||!FleetVector(Prim,TEXT("centre"),C,100))continue;
                    const FString Kind=Prim->GetStringField(TEXT("kind")),Axis=Prim->GetStringField(TEXT("axis"));
                    const double D=Prim->GetNumberField(TEXT("diameter")),Len=Prim->GetNumberField(TEXT("length"));
                    if(!Mats.Contains(Kind)){const TArray<TSharedPtr<FJsonValue>>* M=nullptr;auto* Dyn=UMaterialInstanceDynamic::Create(Master,this);
                        if(MatSpec&&(*MatSpec)->TryGetArrayField(Kind,M)&&M->Num()==5){Dyn->SetVectorParameterValue(TEXT("BaseTint"),FLinearColor((*M)[0]->AsNumber(),(*M)[1]->AsNumber(),(*M)[2]->AsNumber()));
                            Dyn->SetScalarParameterValue(TEXT("Roughness"),(*M)[3]->AsNumber());Dyn->SetScalarParameterValue(TEXT("Metallic"),(*M)[4]->AsNumber());}
                        Mats.Add(Kind,Dyn);}
                    auto* Part=NewObject<UStaticMeshComponent>(this);Part->SetStaticMesh(Cylinder);Part->SetMobility(EComponentMobility::Movable);Part->SetupAttachment(Target.Root);
                    Part->SetRelativeLocation(FVector(C.X,-C.Y,C.Z)*100);
                    Part->SetRelativeRotation(Axis==TEXT("y")?FRotator(0,0,90):Axis==TEXT("x")?FRotator(90,0,0):FRotator::ZeroRotator);
                    Part->SetRelativeScale3D(FVector(D,D,Len));Part->SetMaterial(0,Mats[Kind]);Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);
                    Part->SetRenderCustomDepth(true);Part->SetCustomDepthStencilValue(1+(Targets.Num()+FleetTargets.Num())%254);Part->ComponentTags.Add(FName(TEXT("tt_part:landing_gear")));Part->RegisterComponent();
                    Target.Parts.Add(Part);Target.Gear.Add(Part);SceneComponents.Add(Part);
                }
                Proof->SetNumberField(TEXT("landing_gear_v1_primitives"),Target.Gear.Num());Proof->SetNumberField(TEXT("landing_gear_v1_ground_z_m"),GroundZ);Proof->SetNumberField(TEXT("landing_gear_v1_max_height_m"),MaxH);
            }
        }
        Proof->SetArrayField(TEXT("parts"),PartProof);Proof->SetBoolField(TEXT("propeller_active"),!Target.Rotors.IsEmpty());FleetVisualAssignments.Add(MakeShared<FJsonValueObject>(Proof));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FLEET_VISUAL id=%s model=%s parts=%d propeller=%d rotors=%d"),*Target.Id,*Model,PartProof.Num(),Target.Rotors.IsEmpty()?0:1,Target.Rotors.Num());
        FleetTargets.Add(Target);
    }
    if(!PaintReadbacksPassed)return Fail();
    UpdateFleet(0);UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FLEET_ACTIVE actors=%d bound_models=%d"),FleetTargets.Num(),Bound?1:0);return true;
}
void ATruthSimulation::UpdateFleet(double TimeS) {
    for(int32 I=0;I<FleetTargets.Num();++I){truthfleet::Sample Sample;const bool Active=FleetClip.at(I,TimeS,Sample);auto& Target=FleetTargets[I];for(auto* Part:Target.Parts)if(Part!=Target.Root)Part->SetVisibility(Active);if(!Active)continue;
        const auto& P=Sample.position;const auto& Q=Sample.rotation;Target.Root->SetWorldLocationAndRotation(FVector(P.x,-P.y,P.z)*100,FQuat(-Q.x,Q.y,-Q.z,Q.w));
        // Reflect the polar axis across Y and negate the right-handed angle.
        // Absolute shutter time avoids accumulated phase error and supports rewind.
        for(const auto& Rotor:Target.Rotors){const auto& A=Rotor.AxisFlu;double Angle=FMath::Fmod(TimeS*Rotor.Rpm/60.0,1.0)*2.0*UE_DOUBLE_PI+Rotor.PhaseRad;
            if(Rotor.MotorTrack!=INDEX_NONE){truthmotor::State Motor;if(!FleetMotorClip.at(Rotor.MotorTrack,TimeS,Motor)){bDatasetWriteError=true;Rotor.Mesh->SetVisibility(false);continue;}Angle=FMath::Fmod(Motor.angle,2*UE_DOUBLE_PI)+Rotor.PhaseRad;}
            truthrotor::SetRotation(*Rotor.Mesh,FQuat(FVector(A.X,-A.Y,A.Z).GetSafeNormal(),-Angle));}
        if(!Target.Gear.IsEmpty()){const bool Down=P.z-Target.GearGroundZ<=Target.GearMaxHeightM;for(auto* G:Target.Gear)G->SetVisibility(Down);}}
    UpdateFleetInspectionCamera();
    UpdateVesselWakes(TimeS);
}
bool ATruthSimulation::SaveFleetRecording() {
    if(FleetTargets.IsEmpty())return true;
    const FString VisualPath=FleetVisualCatalogPath;
    TArray<uint8> VisualBytes;
    if(!FFileHelper::LoadFileToArray(VisualBytes,*VisualPath)||!FFileHelper::SaveArrayToFile(VisualBytes,*(RunDirectory/TEXT("fleet_visuals.json"))))return false;
    RunManifest->SetStringField(TEXT("fleet_visual_catalog"),TEXT("fleet_visuals.json"));RunManifest->SetStringField(TEXT("fleet_visual_catalog_sha256"),FleetHash(VisualBytes.GetData(),VisualBytes.Num()));
    RunManifest->SetArrayField(TEXT("fleet_visual_assignments"),FleetVisualAssignments);
    RunManifest->SetStringField(TEXT("aircraft_paint_request"),AircraftPaint);
    if(!PreserveAircraftWeather(RunDirectory))return false;
    if(!PreserveFleetHistoryReuse(RunDirectory))return false;
    if(FleetManifest->GetNumberField(TEXT("schema_version"))>=2) {
        if(!FleetFlightFiles(FleetManifest,FleetClipDirectory)||!FleetFileHash(VisualPath,FleetManifest->GetStringField(TEXT("visual_catalog_sha256")),FleetCatalogByteLimit))return false;
        if(!FleetSeakeepingFiles(FleetManifest,FleetClipDirectory,RunDirectory,FleetClip.ticks))return false;
        IFileManager::Get().MakeDirectory(*(RunDirectory/TEXT("flight_models")),true);
        for(const auto& Value:FleetManifest->GetArrayField(TEXT("flight_models"))) {
            const auto Item=Value->AsObject();const FString Relative=Item->GetStringField(TEXT("model_xml_file"));
            if(IFileManager::Get().Copy(*(RunDirectory/Relative),*(FleetClipDirectory/Relative))!=COPY_OK||!FleetFileHash(RunDirectory/Relative,Item->GetStringField(TEXT("model_xml_sha256")),65536))return false;
        }
    }
    truthmotor::Clip MotorProof;TMap<FString,int32> MotorTracks;
    if(!FleetMotorFiles(FleetManifest,FleetClipDirectory,MotorProof,MotorTracks,RunDirectory))return false;
    TArray<TSharedPtr<FJsonValue>> Articulations;
    for(const auto& Target:FleetTargets)for(const auto& Rotor:Target.Rotors){
        auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("id"),Rotor.Id);Item->SetStringField(TEXT("parent_id"),Target.Id);Item->SetStringField(TEXT("part_name"),Rotor.PartName);
        Item->SetNumberField(TEXT("rpm"),Rotor.Rpm);Item->SetNumberField(TEXT("phase_rad"),Rotor.PhaseRad);Item->SetStringField(TEXT("rotation_axis"),TEXT("axis_flu, right handed FLU; signed RPM"));
        if(Rotor.MotorTrack!=INDEX_NONE){Item->SetStringField(TEXT("motion_source"),TEXT("motor_stream"));Item->SetNumberField(TEXT("motor_track_index"),Rotor.MotorTrack);Item->SetStringField(TEXT("rpm_role"),TEXT("catalog hover reference only; actual speed and phase from motors.bin"));}
        Item->SetArrayField(TEXT("axis_flu"),{MakeShared<FJsonValueNumber>(Rotor.AxisFlu.X),MakeShared<FJsonValueNumber>(Rotor.AxisFlu.Y),MakeShared<FJsonValueNumber>(Rotor.AxisFlu.Z)});
        const auto Pivot=Rotor.Mesh->GetRelativeLocation()/100;
        Item->SetArrayField(TEXT("pivot_flu_m"),{MakeShared<FJsonValueNumber>(Pivot.X),MakeShared<FJsonValueNumber>(-Pivot.Y),MakeShared<FJsonValueNumber>(Pivot.Z)});
        Articulations.Add(MakeShared<FJsonValueObject>(Item));
    }
    RunManifest->SetArrayField(TEXT("fleet_articulations"),Articulations);
    if(IFileManager::Get().Copy(*(RunDirectory/TEXT("fleet.bin")),*FleetManifest->GetStringField(TEXT("binary_file")))!=COPY_OK)return false;
    FString Text;TSharedPtr<FJsonObject> Preserved;
    if(!FJsonSerializer::Serialize(FleetManifest.ToSharedRef(),TJsonWriterFactory<>::Create(&Text))||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Preserved))return false;
    Preserved->SetStringField(TEXT("binary_file"),TEXT("fleet.bin"));
    if(FleetManifest->GetNumberField(TEXT("schema_version"))>=2&&AircraftCount>0) {
        FString LibrarySource=FPaths::ProjectDir()/TEXT("data/dynamics/flight_profiles.json"),Relative;
        if(FleetManifest->TryGetStringField(TEXT("flight_profile_library_file"),Relative))LibrarySource=FleetClipDirectory/Relative;
        if(IFileManager::Get().Copy(*(RunDirectory/TEXT("flight_profile_library.json")),*LibrarySource)!=COPY_OK||!FleetFileHash(RunDirectory/TEXT("flight_profile_library.json"),FleetManifest->GetStringField(TEXT("flight_profile_library_sha256")),1024*1024))return false;
        Preserved->SetStringField(TEXT("flight_profile_library_file"),TEXT("flight_profile_library.json"));
    }
    if(!FJsonSerializer::Serialize(Preserved.ToSharedRef(),TJsonWriterFactory<>::Create(&Text))||!FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("fleet_manifest.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))return false;
    RunManifest->SetObjectField(TEXT("fleet_provenance"),Preserved);RunManifest->SetStringField(TEXT("fleet_pose_file"),TEXT("fleet_poses.csv"));
    FleetPoseFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("fleet_poses.csv"))));if(!FleetPoseFile)return false;
    const FString Header=TEXT("frame,time_s,target_id,east_m,north_m,up_m,qx,qy,qz,qw,angular_east_rad_s,angular_north_rad_s,angular_up_rad_s\n");FTCHARToUTF8 Bytes(*Header);FleetPoseFile->Serialize((void*)Bytes.Get(),Bytes.Length());return !FleetPoseFile->IsError();
}
void ATruthSimulation::SampleFleet(double TimeS) {
    if(!FleetPoseFile)return;
    auto Normal=[this](){double U=FMath::Max(double(FleetNoise.FRand()),1e-8);return FMath::Sqrt(-2*FMath::Loge(U))*FMath::Cos(2*PI*FleetNoise.FRand())*NoiseSigmaM;};
    FString Tracks,Poses;
    for(int32 I=0;I<FleetTargets.Num();++I){truthfleet::Sample S;if(!FleetClip.at(I,TimeS,S)){bDatasetWriteError=true;continue;}
        const auto& T=FleetTargets[I];const auto& P=S.position;const auto& V=S.velocity;const auto& Q=S.rotation;const auto& W=S.angularVelocity;
        Tracks+=FString::Printf(TEXT("%d,%.9f,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n"),Frame,TimeS,*T.Id,*T.Class,P.x,P.y,P.z,V.x,V.y,V.z,P.x+Normal(),P.y+Normal(),P.z+Normal());
        Poses+=FString::Printf(TEXT("%d,%.9f,%s,%.9f,%.9f,%.9f,%.12f,%.12f,%.12f,%.12f,%.9f,%.9f,%.9f\n"),Frame,TimeS,*T.Id,P.x,P.y,P.z,Q.x,Q.y,Q.z,Q.w,W.x,W.y,W.z);
    }
    FTCHARToUTF8 A(*Tracks),B(*Poses);TrackFile->Serialize((void*)A.Get(),A.Length());FleetPoseFile->Serialize((void*)B.Get(),B.Length());
}
