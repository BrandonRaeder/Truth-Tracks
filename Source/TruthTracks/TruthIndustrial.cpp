// Original MIT. Industrial v1 runtime (see TruthIndustrial.h). The scene record is the whole contract: every object is a
// list of mesh parts with local offsets, rotations, scales and colours prepared by tools/industrial_v1.py; this file only
// supports them (terrain / building base), instances them and applies the roof overrides.
#include "TruthIndustrial.h"
#include "GameFramework/Actor.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "ProceduralMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/FileManager.h"
#include "Misc/Parse.h"
#include "HAL/PlatformMisc.h"
#include "TruthInlandWaterV4.h"
#include "TruthPorts.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
bool Disabled() {
    return FParse::Param(FCommandLine::Get(),TEXT("TTNoIndustrial"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_INDUSTRIAL"))==TEXT("0");
}
const TSharedPtr<FJsonObject>* Spec(const TSharedPtr<FJsonObject>& Scene) {
    const TSharedPtr<FJsonObject>* S=nullptr;
    if(!Scene||Disabled()||!Scene->TryGetObjectField(TEXT("industrial_v1"),S))return nullptr;
    double Version=0;if(!(*S)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1)return nullptr;
    return S;
}
double Num(const TArray<TSharedPtr<FJsonValue>>& A,int32 I,double D=0) {
    double V=D;if(A.IsValidIndex(I)&&A[I].IsValid()&&A[I]->TryGetNumber(V)&&FMath::IsFinite(V))return V;return D;
}
// UE-space (cm, Y south) ring of a building record: roof_detail.wall_ring (what the walls are built from) else footprint.
bool Ring(const TSharedPtr<FJsonObject>& B,TArray<FVector2D>& Out) {
    Out.Reset();const TArray<TSharedPtr<FJsonValue>>* R=nullptr;const TSharedPtr<FJsonObject>* D=nullptr;
    if(!(B->TryGetObjectField(TEXT("roof_detail"),D)&&(*D)->TryGetArrayField(TEXT("wall_ring"),R))&&!B->TryGetArrayField(TEXT("footprint"),R))return false;
    for(const auto& V:*R){const TArray<TSharedPtr<FJsonValue>>* P=nullptr;if(V->TryGetArray(P)&&P->Num()>=2)Out.Emplace(Num(*P,0)*100,-Num(*P,1)*100);}
    return Out.Num()>=3;
}
bool Inside(const TArray<FVector2D>& Poly,double X,double Y) {
    bool In=false;
    for(int32 I=0,J=Poly.Num()-1;I<Poly.Num();J=I++)
        if(((Poly[I].Y>Y)!=(Poly[J].Y>Y))&&(X<(Poly[J].X-Poly[I].X)*(Y-Poly[I].Y)/(Poly[J].Y-Poly[I].Y+1e-12)+Poly[I].X))In=!In;
    return In;
}
// Cull distances (m) for small dressing; large structures are never culled.
double CullM(const FString& Mesh,const FString& Cls) {
    if(Cls==TEXT("road_marking"))return 900;
    static const TSet<FString> Small={TEXT("pallet_stack"),TEXT("ibc_tote"),TEXT("skip_bin"),TEXT("fuel_dispenser"),TEXT("ev_charger"),TEXT("dock_bumper"),
        TEXT("roof_fan"),TEXT("ladder"),TEXT("ring_rail"),TEXT("wheel_stop"),TEXT("canopy_lamp"),TEXT("solar_post"),TEXT("pipe_support")};
    return Small.Contains(Mesh)?800:0;
}
}

TSet<FString> TruthIndustrialReplacedBuildings(const TSharedPtr<FJsonObject>& Scene) {
    TSet<FString> Out;const TSharedPtr<FJsonObject>* S=Spec(Scene);const TArray<TSharedPtr<FJsonValue>>* A=nullptr;
    if(S&&(*S)->TryGetArrayField(TEXT("replaced_buildings"),A))for(const auto& V:*A){FString Id;if(V->TryGetString(Id))Out.Add(Id);}
    return Out;
}

TArray<UActorComponent*> TruthBuildIndustrial(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
                                              TFunctionRef<double(double,double)> Ground,TFunctionRef<double(double,double)> Terrain,
                                              const TMap<FString,TObjectPtr<UProceduralMeshComponent>>& BuildingMeshes,
                                              TMap<FString,TObjectPtr<UHierarchicalInstancedStaticMeshComponent>>& FacadeGroups) {
    TArray<UActorComponent*> Out;const TSharedPtr<FJsonObject>* S=Spec(Scene);
    if(!S)return Out;
    const TSharedPtr<FJsonObject>* Meshes=nullptr;const TArray<TSharedPtr<FJsonValue>>* Objects=nullptr;
    if(!(*S)->TryGetObjectField(TEXT("meshes"),Meshes)||!(*S)->TryGetArrayField(TEXT("objects"),Objects)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_INDUSTRIAL_INVALID"));return Out;}
    // building records by id (only the referenced ones are looked up)
    TMap<FString,TSharedPtr<FJsonObject>> Records;const TArray<TSharedPtr<FJsonValue>>* Buildings=nullptr;
    if(Scene->TryGetArrayField(TEXT("buildings"),Buildings))for(const auto& V:*Buildings){const TSharedPtr<FJsonObject>* B=nullptr;FString Id;if(V->TryGetObject(B)&&(*B)->TryGetStringField(TEXT("id"),Id))Records.Add(Id,*B);}
    TMap<FString,FVector2D> BaseCache;   // id -> (wall base z, wall top z) in cm
    auto BuildingZ=[&](const FString& Id,double& Base,double& Top)->bool {
        // Base: the same rule as ATruthSimulation::Building (highest source terrain under the wall ring, minus the buildings v5
        // street-grade drop); Top: the rendered wall top (section 0) when the building has a procedural facade mesh.
        if(const FVector2D* C=BaseCache.Find(Id)){Base=C->X;Top=C->Y;return FMath::IsFinite(Base);}
        Base=Top=std::numeric_limits<double>::quiet_NaN();
        if(const TSharedPtr<FJsonObject>* B=Records.Find(Id)) {
            TArray<FVector2D> R;if(Ring(*B,R)){Base=-DBL_MAX;for(const auto& P:R)Base=FMath::Max(Base,Terrain(P.X,P.Y));
                const TSharedPtr<FJsonObject>* P5=nullptr;double Drop=0;if((*B)->TryGetObjectField(TEXT("placement_v5"),P5)&&(*P5)->TryGetNumberField(TEXT("base_drop_m"),Drop)&&FMath::IsFinite(Drop))Base-=FMath::Clamp(Drop,-40.,40.)*100;
                double H=0;(*B)->TryGetNumberField(TEXT("height_m"),H);Top=Base+H*100;}
        }
        if(FMath::IsFinite(Base))if(const TObjectPtr<UProceduralMeshComponent>* M=BuildingMeshes.Find(Id))if(*M)if(const FProcMeshSection* W=(*M)->GetProcMeshSection(0))
            if(W->ProcVertexBuffer.Num()>0&&W->SectionLocalBox.Max.Z>Base)Top=W->SectionLocalBox.Max.Z;
        BaseCache.Add(Id,FVector2D(Base,Top));return FMath::IsFinite(Base);
    };
    // ---- roof overrides: hide the replaced roof section, remove rooftop modules (HVAC, vents, skylights, penthouse boxes)
    int32 HiddenRoofs=0,RemovedModules=0;const TArray<TSharedPtr<FJsonValue>>* Overrides=nullptr;
    if((*S)->TryGetArrayField(TEXT("roof_overrides"),Overrides)) {
        TArray<TArray<FVector2D>> Polys;TArray<double> Eaves;
        for(const auto& V:*Overrides) {
            const TSharedPtr<FJsonObject>* O=nullptr;FString Id;if(!V->TryGetObject(O)||!(*O)->TryGetStringField(TEXT("id"),Id))continue;
            bool Hide=false,Remove=false;(*O)->TryGetBoolField(TEXT("hide_roof"),Hide);(*O)->TryGetBoolField(TEXT("remove_roof_modules"),Remove);
            const TObjectPtr<UProceduralMeshComponent>* M=BuildingMeshes.Find(Id);
            if(Hide&&M&&*M){(*M)->SetMeshSectionVisible(1,false);if((*M)->GetProcMeshSection(3))(*M)->SetMeshSectionVisible(3,false);++HiddenRoofs;}
            double Base=0,Top=0;TArray<FVector2D> R;
            if(Remove&&Records.Contains(Id)&&Ring(Records[Id],R)&&BuildingZ(Id,Base,Top)){Polys.Add(R);Eaves.Add(Top);}
        }
        if(!Polys.IsEmpty())for(auto& Pair:FacadeGroups) {
            UHierarchicalInstancedStaticMeshComponent* H=Pair.Value;if(!H)continue;
            const FString& K=Pair.Key;
            if(!(K.StartsWith(TEXT("Roof"))&&!K.Contains(TEXT("Parapet"))&&!K.Contains(TEXT("Coping")))&&!K.StartsWith(TEXT("TypologyV1/Box")))continue;
            TArray<int32> Remove;
            for(int32 I=0;I<H->GetInstanceCount();++I) {
                FTransform T;H->GetInstanceTransform(I,T,false);const FVector P=T.GetLocation();
                for(int32 J=0;J<Polys.Num();++J)if(P.Z>=Eaves[J]-30&&Inside(Polys[J],P.X,P.Y)){Remove.Add(I);break;}
            }
            if(!Remove.IsEmpty()){H->RemoveInstances(Remove);RemovedModules+=Remove.Num();}
        }
    }
    // ---- instanced objects
    struct FGroup{UHierarchicalInstancedStaticMeshComponent* C=nullptr;TArray<FTransform> X;TArray<float> D;};
    TMap<FString,FGroup> Groups;TSet<FString> Missing;int32 Placed=0,Parts=0,Skipped=0,Submerged=0;
    // Parked vehicles (parts "veh:<model>" body, "vehw:<model>:<wheel>" wheel): meshes and paint slots from the scene-bound
    // vehicle catalogue (industrial_v1.vehicle_catalog, sha256-checked), one HISM per (mesh, paint colour).
    TSharedPtr<FJsonObject> VehicleModels;
    if(const TSharedPtr<FJsonObject>* VC=nullptr;(*S)->TryGetObjectField(TEXT("vehicle_catalog"),VC)) {
        FString File,Hash;(*VC)->TryGetStringField(TEXT("catalog"),File);(*VC)->TryGetStringField(TEXT("catalog_sha256"),Hash);
        const FString Path=FPaths::ProjectDir()/File;TArray<uint8> Bytes;FString Text;TSharedPtr<FJsonObject> Catalog;uint8 Digest[SHA256_DIGEST_LENGTH];
        if(FPaths::IsRelative(File)&&!File.Contains(TEXT(".."))&&IFileManager::Get().FileSize(*Path)<16ll*1024*1024&&FFileHelper::LoadFileToArray(Bytes,*Path)&&
           SHA256(Bytes.GetData(),Bytes.Num(),Digest)&&BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()==Hash.ToLower()&&FFileHelper::LoadFileToString(Text,*Path)&&
           FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Catalog)&&Catalog){const TSharedPtr<FJsonObject>* M=nullptr;if(Catalog->TryGetObjectField(TEXT("models"),M))VehicleModels=*M;}
        if(!VehicleModels)UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INDUSTRIAL_VEHICLE_CATALOG_UNAVAILABLE %s"),*File);
    }
    auto VehicleMesh=[&](const FString& Mesh,const TSharedPtr<FJsonObject>*& Row,FString& Path)->bool {
        TArray<FString> Bits;Mesh.ParseIntoArray(Bits,TEXT(":"));if(!VehicleModels||Bits.Num()<2||!VehicleModels->TryGetObjectField(Bits[1],Row))return false;
        if(Bits[0]==TEXT("veh"))return (*Row)->TryGetStringField(TEXT("mesh_path"),Path)&&Path.StartsWith(TEXT("/Game/Vehicles/"));
        const TArray<TSharedPtr<FJsonValue>>* Wheels=nullptr;const int32 K=Bits.Num()>2?FCString::Atoi(*Bits[2]):-1;const TSharedPtr<FJsonObject>* W=nullptr;
        return Bits[0]==TEXT("vehw")&&(*Row)->TryGetArrayField(TEXT("wheels"),Wheels)&&Wheels->IsValidIndex(K)&&(*Wheels)[K]->TryGetObject(W)&&
               (*W)->TryGetStringField(TEXT("mesh_path"),Path)&&Path.StartsWith(TEXT("/Game/Vehicles/"));
    };
    auto Group=[&](const FString& Mesh,const FString& Cls,const FLinearColor& Paint)->FGroup* {
        const bool bVehicle=Mesh.StartsWith(TEXT("veh"));
        const FString Key=Mesh+TEXT("|")+Cls+(Mesh.StartsWith(TEXT("veh:"))?TEXT("|")+Paint.ToFColor(false).ToHex():FString());
        if(FGroup* G=Groups.Find(Key))return G->C?G:nullptr;
        FGroup& G=Groups.Add(Key);FString Path;const TSharedPtr<FJsonObject>* Row=nullptr;
        if(bVehicle?!VehicleMesh(Mesh,Row,Path):(!(*Meshes)->TryGetStringField(Mesh,Path)||!Path.StartsWith(TEXT("/Game/IndustrialV1/")))){Missing.Add(Mesh);return nullptr;}
        auto* Asset=LoadObject<UStaticMesh>(nullptr,*Path);if(!Asset){Missing.Add(Path);return nullptr;}
        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Static);
        C->SetStaticMesh(Asset);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCanEverAffectNavigation(false);
        C->SetCastShadow(Cls!=TEXT("road_marking")&&Mesh!=TEXT("canopy_lamp"));
        if(Mesh.StartsWith(TEXT("veh:"))&&Row) {   // body paint: dynamic instance of each paint slot's own material (same parameters as traffic v2)
            const TArray<TSharedPtr<FJsonValue>>* Slots=nullptr;
            if((*Row)->TryGetArrayField(TEXT("paint_slots"),Slots))for(const auto& SV:*Slots) {
                const TSharedPtr<FJsonObject>* Slot=nullptr;double Index=-1;
                if(!SV->TryGetObject(Slot)||!(*Slot)->TryGetNumberField(TEXT("slot"),Index)||Index<0||Index>=C->GetNumMaterials())continue;
                if(UMaterialInterface* Original=C->GetMaterial(int32(Index))) {
                    auto* D=UMaterialInstanceDynamic::Create(Original,Owner);D->SetVectorParameterValue(TEXT("PaintColor"),Paint);D->SetScalarParameterValue(TEXT("PaintAmount"),1.f);
                    const float Lum=.2126f*Paint.R+.7152f*Paint.G+.0722f*Paint.B;
                    D->SetScalarParameterValue(TEXT("Metallic"),Lum>.4f&&Lum<.6f?.75f:.3f);D->SetScalarParameterValue(TEXT("Roughness"),.32f);C->SetMaterial(int32(Index),D);
                }
            }
        }
        const double Cull=bVehicle?1500:CullM(Mesh,Cls);C->InstanceStartCullDistance=0;C->InstanceEndCullDistance=int32(Cull*100);
        C->bAutoRebuildTreeOnInstanceChanges=false;C->SetNumCustomDataFloats(7);
        // parked-car wheels carry no tag: the labels_v1 rule (wheel meshes, attach=car) joins them to the nearest car body instance
        if(!Mesh.StartsWith(TEXT("vehw:")))C->ComponentTags.Add(FName(*(TEXT("tt_label:")+Cls)));C->ComponentTags.Add(TEXT("TruthTracksIndustrial"));
        C->RegisterComponent();Out.Add(C);G.C=C;return &G;
    };
    const TSet<FString> PortOwned=TruthPortsSuppressedIndustrial(Scene);   // port v1 draws the cranes / containers of its terminals
    for(const auto& V:*Objects) {
        const TSharedPtr<FJsonObject>* O=nullptr;if(!V->TryGetObject(O)){++Skipped;continue;}
        if(!PortOwned.IsEmpty()){FString Id;if((*O)->TryGetStringField(TEXT("id"),Id)&&PortOwned.Contains(Id))continue;}
        if(FParse::Param(FCommandLine::Get(),TEXT("TTNoParkedCars"))){FString Kind;if((*O)->TryGetStringField(TEXT("kind"),Kind)&&Kind==TEXT("parked_vehicle"))continue;}   // demo: no static cars
        FString Cls,Sup;const TArray<TSharedPtr<FJsonValue>> *XY=nullptr,*PartList=nullptr;
        if(!(*O)->TryGetStringField(TEXT("cls"),Cls)||!(*O)->TryGetStringField(TEXT("sup"),Sup)||!(*O)->TryGetArrayField(TEXT("xy"),XY)||XY->Num()!=2||
           !(*O)->TryGetArrayField(TEXT("parts"),PartList)){++Skipped;continue;}
        const double X=Num(*XY,0)*100,Y=-Num(*XY,1)*100;double Yaw=0,R=0;(*O)->TryGetNumberField(TEXT("yaw"),Yaw);(*O)->TryGetNumberField(TEXT("r"),R);
        if(FMath::Abs(X)>1e7||FMath::Abs(Y)>1e7||!FMath::IsFinite(Yaw)){++Skipped;continue;}
        double BaseZ=0;
        if(Sup==TEXT("building")) {
            FString Bld;double Top=0;if(!(*O)->TryGetStringField(TEXT("bld"),Bld)||!BuildingZ(Bld,BaseZ,Top)){++Skipped;continue;}
        } else if(Sup==TEXT("ground")) {
            BaseZ=Ground(X,Y);const double Rc=FMath::Clamp(R,0.,200.)*100;
            if(Rc>50)for(int32 K=0;K<8;++K){const double A=K*PI/4;BaseZ=FMath::Min(BaseZ,Ground(X+Rc*FMath::Cos(A),Y+Rc*FMath::Sin(A)));}
            if(truthinland4::Submerged(X,Y,BaseZ)){++Submerged;continue;}
        } else if(Sup==TEXT("abs")) {   // context ring: stored context geometry height (context building base / land mesh), metres
            double Z=0;if(!(*O)->TryGetNumberField(TEXT("z"),Z)||!FMath::IsFinite(Z)||FMath::Abs(Z)>20000){++Skipped;continue;}BaseZ=Z*100;
        } else if(Sup!=TEXT("ground_each")){++Skipped;continue;}
        const FQuat ObjQ=FRotator(0,-Yaw,0).Quaternion();bool Any=false;
        for(const auto& PV:*PartList) {
            const TArray<TSharedPtr<FJsonValue>>* P=nullptr;if(!PV->TryGetArray(P)||P->Num()<17)continue;
            FString Mesh;if(!(*P)[0]->TryGetString(Mesh))continue;
            const FVector Local(Num(*P,1)*100,-Num(*P,2)*100,Num(*P,3)*100);
            auto Sc=[&](int32 I){const double V=Num(*P,I,1);return FMath::Sign(V==0?1.:V)*FMath::Clamp(FMath::Abs(V),.001,2000.);};   // negative = mirrored (vehicle wheels)
            const FVector Scale(Sc(7),Sc(8),Sc(9));
            FVector Pos=FVector(X,Y,0)+ObjQ.RotateVector(FVector(Local.X,Local.Y,0));
            if(Sup==TEXT("ground_each")){const double G0=Ground(Pos.X,Pos.Y);if(truthinland4::Submerged(Pos.X,Pos.Y,G0)){++Submerged;continue;}Pos.Z=G0+Local.Z;}
            else Pos.Z=BaseZ+Local.Z;
            if(!Pos.ContainsNaN()&&FMath::Abs(Pos.Z)<1e7) {
                FGroup* G=Group(Mesh,Cls,FLinearColor(Num(*P,10,.5),Num(*P,11,.5),Num(*P,12,.5)));if(!G)continue;
                const FQuat Q=ObjQ*FRotator(Num(*P,5),-Num(*P,4),-Num(*P,6)).Quaternion();
                G->X.Emplace(Q,Pos,Scale);
                for(int32 I=10;I<17;++I)G->D.Add(float(Num(*P,I,.5)));
                ++Parts;Any=true;
            }
        }
        if(Any)++Placed;
    }
    // ---- wall overrides: industrial cladding on big boxes (section 0 of the building mesh) and plain steel personnel doors
    // in place of the generic glazed door panels of those buildings
    int32 Clad=0,Doors=0;const TArray<TSharedPtr<FJsonValue>>* Walls=nullptr;
    if((*S)->TryGetArrayField(TEXT("wall_overrides"),Walls)) {
        struct FClad{const TCHAR* Parent;float Pitch,Depth,Seam,Metal,Rough;};
        static const TMap<FString,FClad> Kinds={
            {TEXT("tilt_up"),{TEXT("/Game/IndustrialV1/MI_IND_Concrete.MI_IND_Concrete"),0,0,0,0.f,.88f}},
            {TEXT("imp"),{TEXT("/Game/IndustrialV1/MI_IND_Plate.MI_IND_Plate"),1.f,0,1,.35f,.4f}},
            {TEXT("trapezoid"),{TEXT("/Game/IndustrialV1/MI_IND_CorrV.MI_IND_CorrV"),.3f,.6f,0,.4f,.38f}},
            {TEXT("corrugated"),{TEXT("/Game/IndustrialV1/MI_IND_CorrV.MI_IND_CorrV"),.076f,.35f,0,.55f,.36f}}};
        TArray<TArray<FVector2D>> Polys;TArray<FLinearColor> DoorColours;
        for(const auto& V:*Walls) {
            const TSharedPtr<FJsonObject>* W=nullptr;FString Id,Kind;const TArray<TSharedPtr<FJsonValue>>* C=nullptr;
            if(!V->TryGetObject(W)||!(*W)->TryGetStringField(TEXT("id"),Id)||!(*W)->TryGetStringField(TEXT("cladding"),Kind)||!(*W)->TryGetArrayField(TEXT("colour"),C)||C->Num()!=3)continue;
            const FClad* K=Kinds.Find(Kind);const TObjectPtr<UProceduralMeshComponent>* M=BuildingMeshes.Find(Id);
            if(!K||!M||!*M||!(*M)->GetProcMeshSection(0))continue;
            UMaterialInterface* Parent=LoadObject<UMaterialInterface>(nullptr,K->Parent);if(!Parent){Missing.Add(K->Parent);continue;}
            const FLinearColor Colour(Num(*C,0,.6),Num(*C,1,.6),Num(*C,2,.6));
            auto* D=UMaterialInstanceDynamic::Create(Parent,Owner);D->SetScalarParameterValue(TEXT("UseInstance"),0.f);D->SetVectorParameterValue(TEXT("Color"),Colour);
            if(K->Pitch>0)D->SetScalarParameterValue(TEXT("Pitch"),K->Pitch);if(K->Depth>0)D->SetScalarParameterValue(TEXT("Depth"),K->Depth);
            D->SetScalarParameterValue(TEXT("Seam"),K->Seam);D->SetScalarParameterValue(TEXT("Metallic"),K->Metal);D->SetScalarParameterValue(TEXT("Roughness"),K->Rough);
            D->SetScalarParameterValue(TEXT("Streaks"),.35f);
            (*M)->SetMaterial(0,D);++Clad;
            TArray<FVector2D> R;if(Records.Contains(Id)&&Ring(Records[Id],R)){Polys.Add(R);DoorColours.Add(Colour*.8f);}
        }
        // generic door modules of the clad buildings: glazed personnel doors -> painted steel doors (box), garage / entry
        // shutters -> sectional roll-up doors (dock_door)
        for(const TCHAR* Kit:{TEXT("DoorPanel"),TEXT("Shutter")}) {
            const TObjectPtr<UHierarchicalInstancedStaticMeshComponent>* Panels=FacadeGroups.Find(Kit);
            if(!Panels||!*Panels||Polys.IsEmpty())continue;
            const bool bRollUp=FCString::Strcmp(Kit,TEXT("Shutter"))==0;TArray<int32> Remove;
            for(int32 I=0;I<(*Panels)->GetInstanceCount();++I) {
                FTransform T;(*Panels)->GetInstanceTransform(I,T,false);const FVector P=T.GetLocation();const FQuat Q=T.GetRotation();
                const double Wd=T.GetScale3D().X,Ht=T.GetScale3D().Z*2.1;
                for(int32 J=0;J<Polys.Num();++J) {
                    // the module sits on the wall line: test a point 30 cm inside the wall (module local -Y is inward)
                    const FVector In=P+Q.RotateVector(FVector(Wd*50,-30,0));
                    if(!Inside(Polys[J],In.X,In.Y))continue;
                    FGroup* G=Group(bRollUp?TEXT("dock_door"):TEXT("box"),TEXT("building"),FLinearColor::Gray);
                    if(G){Remove.Add(I);
                        if(bRollUp){G->X.Emplace(Q*FRotator(0,90,0).Quaternion(),P+Q.RotateVector(FVector(Wd*50,1,0)),FVector(1,Wd,Ht));G->D.Append({.7f,.71f,.7f,.2f,.2f,.2f,.3f});}
                        else{G->X.Emplace(Q,P+Q.RotateVector(FVector(Wd*50,1,0)),FVector(Wd*.98,.05,Ht*.98));const FLinearColor DC=DoorColours[J];G->D.Append({DC.R,DC.G,DC.B,.2f,.2f,.2f,.3f});}
                        ++Doors;}
                    break;
                }
            }
            if(!Remove.IsEmpty())(*Panels)->RemoveInstances(Remove);
        }
    }
    for(auto& Pair:Groups) {
        FGroup& G=Pair.Value;if(!G.C||G.X.IsEmpty())continue;
        G.C->AddInstances(G.X,false,false,false);
        static_cast<UInstancedStaticMeshComponent*>(G.C)->SetCustomData(0,G.X.Num()-1,G.D,false);
        G.C->bAutoRebuildTreeOnInstanceChanges=true;G.C->BuildTreeIfOutdated(false,true);
    }
    for(const FString& M:Missing)UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_INDUSTRIAL_ASSET_MISSING %s"),*M);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_INDUSTRIAL objects=%d parts=%d components=%d skipped=%d submerged=%d hidden_roofs=%d removed_roof_modules=%d cladding=%d doors=%d missing=%d"),
           Placed,Parts,Out.Num(),Skipped,Submerged,HiddenRoofs,RemovedModules,Clad,Doors,Missing.Num());
    return Out;
}
