#pragma once
#include "CoreMinimal.h"
#include "Dom/JsonObject.h"
#include "TruthTideData.h"
#include "TruthLakeBedData.h"

// Validate before touching live state. Public UI inputs must never reach checked JSON accessors unchecked.
inline bool ValidateTruthScene(const TSharedPtr<FJsonObject>& Scene, FString& Error) {
    auto Number=[](const TSharedPtr<FJsonObject>& O,const TCHAR* Key,double Min,double Max) {
        double N=0; return O && O->TryGetNumberField(Key,N) && FMath::IsFinite(N) && N>=Min && N<=Max;
    };
    auto String=[](const TSharedPtr<FJsonObject>& O,const TCHAR* Key) {
        FString S; return O && O->TryGetStringField(Key,S) && !S.IsEmpty();
    };
    auto Point=[](const TSharedPtr<FJsonValue>& V) {
        const TArray<TSharedPtr<FJsonValue>>* A=nullptr;
        if(!V || !V->TryGetArray(A) || A->Num()!=3) return false;
        for(const auto& C:*A) { double N; if(!C->TryGetNumber(N) || !FMath::IsFinite(N) || FMath::Abs(N)>100000) return false; }
        return true;
    };
    const TSharedPtr<FJsonObject>* Origin=nullptr;
    const TArray<TSharedPtr<FJsonValue>> *Roads=nullptr,*Buildings=nullptr;
    if(!Scene || !Number(Scene,TEXT("schema_version"),1,1) || !String(Scene,TEXT("name")) || !Number(Scene,TEXT("radius_m"),1,10000) || !Scene->TryGetObjectField(TEXT("origin"),Origin) || !Number(*Origin,TEXT("latitude"),-85,85) || !Number(*Origin,TEXT("longitude"),-180,180) || !Scene->TryGetArrayField(TEXT("roads"),Roads) || !Scene->TryGetArrayField(TEXT("buildings"),Buildings) || Roads->Num()>100000 || Buildings->Num()>100000) {
        Error=TEXT("Invalid scene header, coordinates, or feature arrays."); return false;
    }
    const TSharedPtr<FJsonObject>* Terrain=nullptr;
    if(Scene->HasField(TEXT("terrain"))) {
        const TArray<TSharedPtr<FJsonValue>>* Heights=nullptr;
        if(!Scene->TryGetObjectField(TEXT("terrain"),Terrain) || !Number(*Terrain,TEXT("width"),2,2049) || !Number(*Terrain,TEXT("height"),2,2049) || !(*Terrain)->TryGetArrayField(TEXT("heights_m"),Heights)) { Error=TEXT("Invalid terrain dimensions."); return false; }
        const double W=(*Terrain)->GetNumberField(TEXT("width")),H=(*Terrain)->GetNumberField(TEXT("height"));
        if(W!=FMath::FloorToDouble(W) || H!=FMath::FloorToDouble(H) || Heights->Num()!=W*H) {Error=TEXT("Terrain sample count mismatch.");return false;}
        for(const auto& V:*Heights) {double N;if(!V->TryGetNumber(N)||!FMath::IsFinite(N)||FMath::Abs(N)>12000){Error=TEXT("Invalid terrain elevation.");return false;}}
        for(const TCHAR* Key:{TEXT("west_m"),TEXT("east_m"),TEXT("south_m"),TEXT("north_m")}) if(!Number(*Terrain,Key,-100000,100000)){Error=TEXT("Invalid terrain bounds.");return false;}
        if((*Terrain)->GetNumberField(TEXT("west_m"))>=(*Terrain)->GetNumberField(TEXT("east_m")) || (*Terrain)->GetNumberField(TEXT("south_m"))>=(*Terrain)->GetNumberField(TEXT("north_m")) || !String(*Terrain,TEXT("material"))) {Error=TEXT("Invalid terrain extent or material.");return false;}
        if((*Terrain)->HasField(TEXT("imagery_extent_m"))) {
            const TSharedPtr<FJsonObject>* E=nullptr;
            if(!(*Terrain)->TryGetObjectField(TEXT("imagery_extent_m"),E)) {Error=TEXT("Invalid imagery extent.");return false;}
            for(const TCHAR* Key:{TEXT("west_m"),TEXT("east_m"),TEXT("south_m"),TEXT("north_m")}) if(!Number(*E,Key,-100000,100000)){Error=TEXT("Invalid imagery bounds.");return false;}
            if((*E)->GetNumberField(TEXT("west_m"))>=(*E)->GetNumberField(TEXT("east_m")) || (*E)->GetNumberField(TEXT("south_m"))>=(*E)->GetNumberField(TEXT("north_m"))) {Error=TEXT("Empty imagery extent.");return false;}
        }
    }
    for(const TCHAR* LayerName:{TEXT("terrain_bathymetry"),TEXT("inland_bathymetry"),TEXT("terrain_grading")}) {
        if(!Scene->HasField(LayerName))continue;
        const TSharedPtr<FJsonObject>* Grading=nullptr;const TArray<TSharedPtr<FJsonValue>>* Overrides=nullptr;
        if(!Terrain || !Scene->TryGetObjectField(LayerName,Grading) || !Number(*Grading,TEXT("schema_version"),1,1) || !(*Grading)->TryGetArrayField(TEXT("vertex_overrides"),Overrides)) {Error=TEXT("Invalid derived terrain layer header");return false;}
        const int32 Count=(*Terrain)->GetArrayField(TEXT("heights_m")).Num();int32 Previous=-1;
        const bool SyntheticBed=FCString::Strcmp(LayerName,TEXT("inland_bathymetry"))==0;
        if(SyntheticBed){
            FString Status;
            if(!Scene->HasTypedField<EJson::Object>(TEXT("inland_water"))||!(*Grading)->TryGetStringField(TEXT("status"),Status)||Status!=TEXT("synthetic_unmeasured")) {Error=TEXT("Synthetic lake bed requires explicit unmeasured status and mapped water");return false;}
            for(const TCHAR* Key:{TEXT("sha256"),TEXT("source_dem_sha256"),TEXT("source_water_sha256")})if(!String(*Grading,Key)||(*Grading)->GetStringField(Key).Len()!=64){Error=TEXT("Synthetic lake bed provenance missing");return false;}
        }
        if(Overrides->Num()>Count){Error=TEXT("Too many terrain grading overrides");return false;}
        for(const auto& V:*Overrides){
            const TArray<TSharedPtr<FJsonValue>>* Pair=nullptr;double Index=0,Height=0;
            if(!V->TryGetArray(Pair)||Pair->Num()!=2||!(*Pair)[0]->TryGetNumber(Index)||!(*Pair)[1]->TryGetNumber(Height)||!FMath::IsFinite(Index)||!FMath::IsFinite(Height)||Index!=FMath::FloorToDouble(Index)||Index<=Previous||Index>=Count||FMath::Abs(Height)>12000){Error=TEXT("Invalid terrain grading override");return false;}
            if(SyntheticBed){const double Lowering=(*Terrain)->GetArrayField(TEXT("heights_m"))[int32(Index)]->AsNumber()-Height;if(Lowering<-.0000001||Lowering>6.0000001){Error=TEXT("Synthetic lake bed exceeds bounded lowering");return false;}}
            Previous=int32(Index);
        }
    }
    if(Scene->HasField(TEXT("ground_materials"))) {
        const TSharedPtr<FJsonObject> *G=nullptr,*E=nullptr;
        if(!Terrain || !Scene->TryGetObjectField(TEXT("ground_materials"),G) || !String(*G,TEXT("mask_file")) || !String(*G,TEXT("mask_sha256")) || !Number(*G,TEXT("mask_width"),1,2048) || !Number(*G,TEXT("mask_height"),1,2048) || !(*G)->TryGetObjectField(TEXT("extent_m"),E)) {Error=TEXT("Invalid ground material mask.");return false;}
        const FString Path=(*G)->GetStringField(TEXT("mask_file"));
        if(!Path.StartsWith(TEXT("data/rasters/")) || Path.Contains(TEXT("..")) || Path.Contains(TEXT("\\")) || !Path.EndsWith(TEXT(".png"))) {Error=TEXT("Ground mask must reference a prepared local raster.");return false;}
        for(const TCHAR* Key:{TEXT("west_m"),TEXT("east_m"),TEXT("south_m"),TEXT("north_m")}) if(!Number(*E,Key,-100000,100000)){Error=TEXT("Invalid ground mask bounds.");return false;}
        if((*E)->GetNumberField(TEXT("west_m"))>=(*E)->GetNumberField(TEXT("east_m")) || (*E)->GetNumberField(TEXT("south_m"))>=(*E)->GetNumberField(TEXT("north_m"))) {Error=TEXT("Empty ground mask extent.");return false;}
        if((*G)->HasField(TEXT("inspection_points"))) {
            const TSharedPtr<FJsonObject>* Points=nullptr;
            if(!(*G)->TryGetObjectField(TEXT("inspection_points"),Points)){Error=TEXT("Invalid surface inspection points.");return false;}
            for(const auto& Entry:(*Points)->Values) if(!Point(Entry.Value)){Error=TEXT("Invalid surface inspection point.");return false;}
        }
        if((*G)->HasField(TEXT("schema_version")) && !Number(*G,TEXT("schema_version"),1,2)){Error=TEXT("Unsupported surface mask schema.");return false;}
        if((*G)->HasField(TEXT("grass_appearance"))) {
            const TSharedPtr<FJsonObject> *Style=nullptr,*Extent=nullptr;
            if(!(*G)->TryGetObjectField(TEXT("grass_appearance"),Style)||!Number(*Style,TEXT("schema_version"),1,1)||
               !String(*Style,TEXT("file"))||!String(*Style,TEXT("sha256"))||!String(*Style,TEXT("source_mask_sha256"))||!String(*Style,TEXT("source_imagery_sha256"))||
               !Number(*Style,TEXT("width"),1,512)||!Number(*Style,TEXT("height"),1,512)||!(*Style)->TryGetObjectField(TEXT("extent_m"),Extent)){Error=TEXT("Invalid grass appearance field.");return false;}
            const FString StylePath=(*Style)->GetStringField(TEXT("file"));
            if(!StylePath.StartsWith(TEXT("data/rasters/"))||StylePath.Contains(TEXT(".."))||StylePath.Contains(TEXT("\\"))||!StylePath.EndsWith(TEXT(".png"))){Error=TEXT("Grass appearance must reference a prepared local raster.");return false;}
            for(const TCHAR* K:{TEXT("west_m"),TEXT("east_m"),TEXT("north_m"),TEXT("south_m")})if(!Number(*Extent,K,-100000,100000)||FMath::Abs((*Extent)->GetNumberField(K)-(*E)->GetNumberField(K))>1e-6){Error=TEXT("Grass appearance extent mismatch.");return false;}
        }
        if((*G)->HasField(TEXT("grass_forms"))) {
            const TSharedPtr<FJsonObject> *Forms=nullptr,*Extent=nullptr;
            if(!(*G)->TryGetObjectField(TEXT("grass_forms"),Forms)||!Number(*Forms,TEXT("schema_version"),1,2)||
               !String(*Forms,TEXT("file"))||!String(*Forms,TEXT("sha256"))||!String(*Forms,TEXT("source_mask_sha256"))||
               !String(*Forms,TEXT("source_landcover_sha256"))||!String(*Forms,TEXT("source_osm_sha256"))||
               !Number(*Forms,TEXT("width"),1,512)||!Number(*Forms,TEXT("height"),1,512)||!(*Forms)->TryGetObjectField(TEXT("extent_m"),Extent)) {Error=TEXT("Invalid grass form field.");return false;}
            const FString PathForms=(*Forms)->GetStringField(TEXT("file"));
            if(!PathForms.StartsWith(TEXT("data/rasters/"))||PathForms.Contains(TEXT(".."))||PathForms.Contains(TEXT("\\"))||!PathForms.EndsWith(TEXT(".png"))){Error=TEXT("Grass forms must reference a prepared raster.");return false;}
            for(const TCHAR* K:{TEXT("west_m"),TEXT("east_m"),TEXT("north_m"),TEXT("south_m")})if(!Number(*Extent,K,-100000,100000)||FMath::Abs((*Extent)->GetNumberField(K)-(*E)->GetNumberField(K))>1e-6){Error=TEXT("Grass form extent mismatch.");return false;}
        }
        if((*G)->HasField(TEXT("forest_floor"))) {
            const TSharedPtr<FJsonObject> *Forms=nullptr,*Extent=nullptr;
            if(!(*G)->TryGetObjectField(TEXT("forest_floor"),Forms)||!Number(*Forms,TEXT("schema_version"),1,2)||
               !String(*Forms,TEXT("file"))||!String(*Forms,TEXT("sha256"))||!String(*Forms,TEXT("source_mask_sha256"))||
               !String(*Forms,TEXT("source_landcover_sha256"))||!String(*Forms,TEXT("source_osm_sha256"))||
               !Number(*Forms,TEXT("width"),1,512)||!Number(*Forms,TEXT("height"),1,512)||!(*Forms)->TryGetObjectField(TEXT("extent_m"),Extent)) {Error=TEXT("Invalid forest floor field.");return false;}
            const FString PathForms=(*Forms)->GetStringField(TEXT("file"));
            if(!PathForms.StartsWith(TEXT("data/rasters/"))||PathForms.Contains(TEXT(".."))||PathForms.Contains(TEXT("\\"))||!PathForms.EndsWith(TEXT(".png"))){Error=TEXT("Forest floor must reference a prepared raster.");return false;}
            for(const TCHAR* K:{TEXT("west_m"),TEXT("east_m"),TEXT("north_m"),TEXT("south_m")})if(!Number(*Extent,K,-100000,100000)||FMath::Abs((*Extent)->GetNumberField(K)-(*E)->GetNumberField(K))>1e-6){Error=TEXT("Forest floor extent mismatch.");return false;}
        }
        if((*G)->HasField(TEXT("coastal_wetness"))) {
            const TSharedPtr<FJsonObject>* Wet=nullptr;
            if(!(*G)->TryGetObjectField(TEXT("coastal_wetness"),Wet) || !String(*Wet,TEXT("mask_file")) || !String(*Wet,TEXT("sha256")) ||
               !Number(*Wet,TEXT("width"),(*G)->GetNumberField(TEXT("mask_width")),(*G)->GetNumberField(TEXT("mask_width"))) ||
               !Number(*Wet,TEXT("height"),(*G)->GetNumberField(TEXT("mask_height")),(*G)->GetNumberField(TEXT("mask_height")))){Error=TEXT("Invalid coastal wetness mask.");return false;}
            const FString WetPath=(*Wet)->GetStringField(TEXT("mask_file"));
            if(!WetPath.StartsWith(TEXT("data/rasters/")) || WetPath.Contains(TEXT("..")) || WetPath.Contains(TEXT("\\")) || !WetPath.EndsWith(TEXT(".png"))){Error=TEXT("Wetness mask must reference a prepared local raster.");return false;}
        }
    }
    if(Scene->HasField(TEXT("coastal_surface"))) {
        const TSharedPtr<FJsonObject> *Coastal=nullptr,*Inspect=nullptr;
        if(!Scene->TryGetObjectField(TEXT("coastal_surface"),Coastal) || !Number(*Coastal,TEXT("schema_version"),1,1)){Error=TEXT("Invalid coastal surface schema.");return false;}
        const TArray<TSharedPtr<FJsonValue>>* Land=nullptr;
        if(!(*Coastal)->TryGetArrayField(TEXT("land_polygons"),Land) || Land->Num()>1000 || !Scene->HasTypedField<EJson::Object>(TEXT("coast")) || !Number(Scene->GetObjectField(TEXT("coast")),TEXT("water_surface_local_m"),-12000,12000)){Error=TEXT("Invalid coastal render land domain.");return false;}
        for(const auto& Ring:*Land) {
            const TArray<TSharedPtr<FJsonValue>>* Points=nullptr;
            if(!Ring->TryGetArray(Points) || Points->Num()<3 || Points->Num()>16384){Error=TEXT("Invalid coastal render land polygon.");return false;}
            for(const auto& P:*Points)if(!Point(P)){Error=TEXT("Invalid coastal render land vertex.");return false;}
        }
        if((*Coastal)->HasField(TEXT("inspection"))) {
            if(!(*Coastal)->TryGetObjectField(TEXT("inspection"),Inspect)){Error=TEXT("Invalid shoreline inspection.");return false;}
            for(const TCHAR* Key:{TEXT("camera_xy_m"),TEXT("look_xy_m")}) {
                const TArray<TSharedPtr<FJsonValue>>* XY=nullptr;
                if(!(*Inspect)->TryGetArrayField(Key,XY) || XY->Num()!=2){Error=TEXT("Invalid shoreline camera coordinates.");return false;}
                for(const auto& V:*XY){double N=0;if(!V->TryGetNumber(N)||!FMath::IsFinite(N)||FMath::Abs(N)>100000){Error=TEXT("Invalid shoreline camera coordinate.");return false;}}
            }
        }
    }
    for(const auto& V:*Roads) {
        const TSharedPtr<FJsonObject>* O=nullptr; const TArray<TSharedPtr<FJsonValue>>* Points=nullptr;
        if(!V->TryGetObject(O)||!String(*O,TEXT("id"))||!Number(*O,TEXT("speed_mps"),0,100)||!Number(*O,TEXT("width_m"),.1,100)||!(*O)->TryGetArrayField(TEXT("points"),Points)||Points->Num()<2||Points->Num()>10000) {Error=TEXT("Invalid road attributes.");return false;}
        for(const auto& P:*Points) if(!Point(P)){Error=TEXT("Invalid road point.");return false;}
        if((*O)->HasField(TEXT("traffic"))) {
            const TSharedPtr<FJsonObject>* Policy=nullptr;
            if(!(*O)->TryGetObjectField(TEXT("traffic"),Policy)){Error=TEXT("Invalid road traffic policy.");return false;}
            for(const TCHAR* Direction:{TEXT("forward"),TEXT("backward")}) {
                const TSharedPtr<FJsonObject>* Rule=nullptr;
                if(!(*Policy)->TryGetObjectField(Direction,Rule)||!Number(*Rule,TEXT("desired_speed_mps"),0,70)){Error=TEXT("Invalid directional road speed.");return false;}
            }
        }
    }
    // Facade opening budgets (tools/load_all_scenes_v1.py measures load time / peak memory / facade modules per scene):
    //  * entries: every opening record incl. buildings-v5 skipped ones (v5_skip, never drawn) bounds JSON parse + validation;
    //  * drawn: openings that become facade-kit instances (~2.5 HISM instances each: frame, glass, room shell/furniture).
    // Measured (reports/load_all_scenes_v1.json): Osaka 263k drawn -> 655k kit instances, LoadMap 21 s, peak 10.4 GB vs
    // Siena 67k drawn -> 353k, 17 s, 9.6 GB; 400k drawn ~ 1M instances. Scenes above it need opening LOD, not a bigger cap.
    constexpr int MaxFacadeOpeningEntries=600000,MaxDrawnFacadeOpenings=400000;
    int FacadeOpeningCount=0,DrawnFacadeOpeningCount=0,RoofModuleCount=0;
    for(const auto& V:*Buildings) {
        const TSharedPtr<FJsonObject>* O=nullptr; const TArray<TSharedPtr<FJsonValue>> *Points=nullptr,*Indices=nullptr;
        if(!V->TryGetObject(O)||!Number(*O,TEXT("height_m"),.1,1000)||!(*O)->TryGetArrayField(TEXT("footprint"),Points)||Points->Num()<3||Points->Num()>10000||!(*O)->TryGetArrayField(TEXT("roof_triangles"),Indices)||Indices->Num()%3 || Indices->IsEmpty()) {Error=TEXT("Invalid building geometry.");return false;}
        for(const auto& P:*Points) if(!Point(P)){Error=TEXT("Invalid building point.");return false;}
        for(const auto& I:*Indices) {double N;if(!I->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>=Points->Num()||N!=FMath::FloorToDouble(N)){Error=TEXT("Invalid roof triangle index.");return false;}}
        if((*O)->HasField(TEXT("roof_detail"))) {
            const TSharedPtr<FJsonObject>* Roof=nullptr;const TArray<TSharedPtr<FJsonValue>> *RV=nullptr,*RT=nullptr,*RW=nullptr;
            if(!(*O)->TryGetObjectField(TEXT("roof_detail"),Roof)||!(*Roof)->TryGetArrayField(TEXT("vertices"),RV)||!(*Roof)->TryGetArrayField(TEXT("triangles"),RT)||!(*Roof)->TryGetArrayField(TEXT("wall_ring"),RW)||RV->Num()<3||RW->Num()<3||RT->IsEmpty()||RT->Num()%3) {Error=TEXT("Invalid detailed roof.");return false;}
            for(const auto& P:*RV) if(!Point(P)){Error=TEXT("Invalid detailed roof point.");return false;}
            for(const auto& P:*RW) if(!Point(P)){Error=TEXT("Invalid wall point.");return false;}
            for(const auto& I:*RT) {double N;if(!I->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>=RV->Num()||N!=FMath::FloorToDouble(N)){Error=TEXT("Invalid detailed roof index.");return false;}}
        }
        if((*O)->HasField(TEXT("facade_detail"))) {
            const TSharedPtr<FJsonObject>* F=nullptr;const TArray<TSharedPtr<FJsonValue>> *Edges=nullptr,*Tint=nullptr,*Ring=Points;
            const TSharedPtr<FJsonObject>* Roof=nullptr;if((*O)->TryGetObjectField(TEXT("roof_detail"),Roof))(*Roof)->TryGetArrayField(TEXT("wall_ring"),Ring);
            if(!(*O)->TryGetObjectField(TEXT("facade_detail"),F)||!Number(*F,TEXT("version"),1,2)||!String(*F,TEXT("material"))||!String(*F,TEXT("roof_material"))||!String(*F,TEXT("use"))||!(*F)->TryGetArrayField(TEXT("edges"),Edges)||Edges->Num()!=Ring->Num()||!(*F)->TryGetArrayField(TEXT("tint"),Tint)||Tint->Num()!=3){Error=TEXT("Invalid facade detail.");return false;}
            const TSet<FString> Materials={TEXT("brick"),TEXT("plaster"),TEXT("concrete"),TEXT("timber"),TEXT("metal"),TEXT("glass")},Roofs={TEXT("slate"),TEXT("metal"),TEXT("membrane"),TEXT("shingle"),TEXT("glass"),TEXT("grass")},Uses={TEXT("canopy"),TEXT("garage"),TEXT("industrial"),TEXT("parking"),TEXT("residential"),TEXT("commercial")};
            if(!Materials.Contains((*F)->GetStringField(TEXT("material")))||!Roofs.Contains((*F)->GetStringField(TEXT("roof_material")))||!Uses.Contains((*F)->GetStringField(TEXT("use")))){Error=TEXT("Unsupported facade material or use.");return false;}
            for(const auto& C:*Tint){double N;if(!C->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>1){Error=TEXT("Invalid facade tint.");return false;}}
            for(int I=0;I<Edges->Num();++I) {
                const TSharedPtr<FJsonObject>* Edge=nullptr;const TArray<TSharedPtr<FJsonValue>>* Openings=nullptr;
                if(!(*Edges)[I]->TryGetObject(Edge)||!(*Edge)->TryGetArrayField(TEXT("openings"),Openings)||Openings->Num()>20000||(FacadeOpeningCount+=Openings->Num())>MaxFacadeOpeningEntries){Error=TEXT("Invalid facade opening count.");return false;}
                const auto& A=(*Ring)[I]->AsArray();const auto& B=(*Ring)[(I+1)%Ring->Num()]->AsArray();const double Length=FVector2D(B[0]->AsNumber()-A[0]->AsNumber(),B[1]->AsNumber()-A[1]->AsNumber()).Size();
                const double Top=Roof?FMath::Min(A[2]->AsNumber(),B[2]->AsNumber()):(*O)->GetNumberField(TEXT("height_m"));TArray<FVector4> Rects;
                for(const auto& V0:*Openings){const TSharedPtr<FJsonObject>* Hole=nullptr;
                    if(!V0->TryGetObject(Hole)||!Number(*Hole,TEXT("x0"),0,Length)||!Number(*Hole,TEXT("x1"),0,Length)||!Number(*Hole,TEXT("z0"),0,Top)||!Number(*Hole,TEXT("z1"),0,Top)||!String(*Hole,TEXT("kind"))){Error=TEXT("Facade opening outside wall.");return false;}
                    const auto H=*Hole;bool Skip=false;if(!H->TryGetBoolField(TEXT("v5_skip"),Skip)||!Skip)++DrawnFacadeOpeningCount;
                    if(DrawnFacadeOpeningCount>MaxDrawnFacadeOpenings){Error=FString::Printf(TEXT("Drawn facade openings exceed the instancing budget (%d)."),MaxDrawnFacadeOpenings);return false;}
                    const FVector4 R(H->GetNumberField(TEXT("x0")),H->GetNumberField(TEXT("x1")),H->GetNumberField(TEXT("z0")),H->GetNumberField(TEXT("z1")));const FString K=H->GetStringField(TEXT("kind"));
                    if(R.Y-R.X<.1||R.W-R.Z<.1||(K!=TEXT("window")&&K!=TEXT("curtain")&&K!=TEXT("door")&&K!=TEXT("garage_door")&&K!=TEXT("parking"))){Error=TEXT("Invalid facade opening dimensions or kind.");return false;}Rects.Add(R);
                    if(H->HasField(TEXT("room"))) {
                        const TSharedPtr<FJsonObject>* Room=nullptr;
                        if((K!=TEXT("window")&&K!=TEXT("curtain"))||!H->TryGetObjectField(TEXT("room"),Room)||!Number(*Room,TEXT("x0"),0,R.X)||!Number(*Room,TEXT("x1"),R.Y,Length)||!Number(*Room,TEXT("z0"),0,R.Z)||!Number(*Room,TEXT("z1"),R.W,Top)||!Number(*Room,TEXT("depth_m"),.1,10)||!Number(*Room,TEXT("variant"),0,2)){Error=TEXT("Invalid facade room bounds.");return false;}
                    }
                }
                Rects.Sort([](const auto& A,const auto& B){return A.X<B.X;});for(int J=0;J<Rects.Num();++J)for(int K=J+1;K<Rects.Num()&&Rects[K].X<Rects[J].Y-1e-7;++K)if(FMath::Min(Rects[J].W,Rects[K].W)>FMath::Max(Rects[J].Z,Rects[K].Z)+1e-7){Error=TEXT("Overlapping facade openings.");return false;}
            }
        }
        if((*O)->HasField(TEXT("roof_furnishings"))) {
            const TSharedPtr<FJsonObject>* F=nullptr;const TArray<TSharedPtr<FJsonValue>> *Modules=nullptr,*Color=nullptr;
            if(!(*O)->HasField(TEXT("facade_detail"))||!(*O)->TryGetObjectField(TEXT("roof_furnishings"),F)||!Number(*F,TEXT("version"),1,1)||!(*F)->TryGetArrayField(TEXT("albedo_linear"),Color)||Color->Num()!=3||!(*F)->TryGetArrayField(TEXT("modules"),Modules)||Modules->Num()>20000||(RoofModuleCount+=Modules->Num())>250000){Error=TEXT("Invalid roof furnishings.");return false;}
            for(const auto& C:*Color){double N;if(!C->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>1){Error=TEXT("Invalid roof albedo.");return false;}}
            const TSet<FString> Kinds={TEXT("RoofParapet"),TEXT("RoofCoping"),TEXT("RoofHVAC"),TEXT("RoofVent")};
            for(const auto& V0:*Modules){const TSharedPtr<FJsonObject>* M=nullptr;const TArray<TSharedPtr<FJsonValue>> *Position=nullptr,*Scale=nullptr;
                if(!V0->TryGetObject(M)||!String(*M,TEXT("kind"))||!Kinds.Contains((*M)->GetStringField(TEXT("kind")))||!Number(*M,TEXT("yaw_degrees"),-180,180)||!(*M)->TryGetArrayField(TEXT("position_m"),Position)||Position->Num()!=3||!(*M)->TryGetArrayField(TEXT("scale"),Scale)||Scale->Num()!=3){Error=TEXT("Invalid roof module.");return false;}
                for(const auto& C:*Position){double N;if(!C->TryGetNumber(N)||!FMath::IsFinite(N)||FMath::Abs(N)>100000){Error=TEXT("Invalid roof module position.");return false;}}
                for(const auto& C:*Scale){double N;if(!C->TryGetNumber(N)||!FMath::IsFinite(N)||N<.01||N>10000){Error=TEXT("Invalid roof module scale.");return false;}}
            }
        }
        if((*O)->HasField(TEXT("facade_style"))) {
            const TSharedPtr<FJsonObject>* Style=nullptr;
            if(!(*O)->TryGetObjectField(TEXT("facade_style"),Style)){Error=TEXT("Invalid facade style.");return false;}
            for(const TCHAR* Key:{TEXT("base_color"),TEXT("roof_color")}) {
                const TArray<TSharedPtr<FJsonValue>>* C=nullptr;
                if(!(*Style)->TryGetArrayField(Key,C)||C->Num()!=3){Error=TEXT("Invalid facade color.");return false;}
                for(const auto& Value:*C){double N;if(!Value->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>1){Error=TEXT("Facade color outside linear 0–1 range.");return false;}}
            }
        }
    }
    if(Scene->HasField(TEXT("building_inspection"))) {
        const TSharedPtr<FJsonObject>* Inspect=nullptr;if(!Scene->TryGetObjectField(TEXT("building_inspection"),Inspect)||!String(*Inspect,TEXT("building_id"))||!Number(*Inspect,TEXT("look_height_m"),0,1000)){Error=TEXT("Invalid building inspection.");return false;}
        for(const TCHAR* Key:{TEXT("camera_xy_m"),TEXT("look_xy_m")}){const TArray<TSharedPtr<FJsonValue>>* XY=nullptr;if(!(*Inspect)->TryGetArrayField(Key,XY)||XY->Num()!=2){Error=TEXT("Invalid building inspection point.");return false;}for(const auto& C:*XY){double N;if(!C->TryGetNumber(N)||!FMath::IsFinite(N)||FMath::Abs(N)>100000){Error=TEXT("Invalid inspection coordinate.");return false;}}}
    }
    if(Scene->HasField(TEXT("road_surfaces"))) {
        const TSharedPtr<FJsonObject>* Surfaces=nullptr;
        if(!Scene->TryGetObjectField(TEXT("road_surfaces"),Surfaces)){Error=TEXT("Invalid road surfaces.");return false;}
        for(const TCHAR* Key:{TEXT("asphalt"),TEXT("sidewalk"),TEXT("markings"),TEXT("curbs")}) {
            const bool bCurbs=FCString::Strcmp(Key,TEXT("curbs"))==0;
            if(bCurbs && !(*Surfaces)->HasField(Key)) continue;
            const TSharedPtr<FJsonObject>* O=nullptr;const TArray<TSharedPtr<FJsonValue>> *V=nullptr,*T=nullptr;
            if(!(*Surfaces)->TryGetObjectField(Key,O)||!(*O)->TryGetArrayField(TEXT("vertices"),V)||!(*O)->TryGetArrayField(TEXT("triangles"),T)||V->Num()>1000000||T->Num()>6000000||T->Num()%3){Error=TEXT("Invalid road surface mesh.");return false;}
            for(const auto& P:*V) if(!Point(P)){Error=TEXT("Invalid road surface point.");return false;}
            for(const auto& I:*T){double N;if(!I->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>=V->Num()||N!=FMath::FloorToDouble(N)){Error=TEXT("Invalid road surface index.");return false;}}
            if(bCurbs) {
                bool Baked=false,Absolute=false;const TArray<TSharedPtr<FJsonValue>>* UV=nullptr;
                if(!(*O)->TryGetBoolField(TEXT("baked_terrain_height"),Baked)||!Baked||!(*O)->TryGetBoolField(TEXT("absolute_height"),Absolute)||!Absolute||!(*O)->TryGetArrayField(TEXT("uv_m"),UV)||UV->Num()!=V->Num()||V->Num()%4||T->Num()!=V->Num()/4*6){Error=TEXT("Invalid curb face layout.");return false;}
                for(const auto& Value:*UV) {const TArray<TSharedPtr<FJsonValue>>* Pair=nullptr;if(!Value->TryGetArray(Pair)||Pair->Num()!=2){Error=TEXT("Invalid curb UV.");return false;}for(const auto& C:*Pair){double N;if(!C->TryGetNumber(N)||!FMath::IsFinite(N)||FMath::Abs(N)>1000000){Error=TEXT("Invalid curb UV value.");return false;}}}
                const int32 Pattern[]={0,1,2,0,2,3};
                for(int32 I=0;I<T->Num();++I) if((*T)[I]->AsNumber()!=I/6*4+Pattern[I%6]) {Error=TEXT("Invalid curb quad winding.");return false;}
            }
        }
    }
    if(Scene->HasField(TEXT("water_surfaces"))) {
        const TSharedPtr<FJsonObject>* O=nullptr;
        const TArray<TSharedPtr<FJsonValue>> *V=nullptr,*T=nullptr,*Fade=nullptr;
        if(!Scene->TryGetObjectField(TEXT("water_surfaces"),O)||!(*O)->TryGetArrayField(TEXT("vertices"),V)||!(*O)->TryGetArrayField(TEXT("triangles"),T)||!(*O)->TryGetArrayField(TEXT("shore_fade"),Fade)||V->Num()>1000000||T->Num()>6000000||T->Num()%3||Fade->Num()!=V->Num()) {Error=TEXT("Invalid water surface mesh.");return false;}
        for(const auto& P:*V) if(!Point(P)){Error=TEXT("Invalid water point.");return false;}
        for(const auto& I:*T){double N;if(!I->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>=V->Num()||N!=FMath::FloorToDouble(N)){Error=TEXT("Invalid water index.");return false;}}
        for(const auto& F:*Fade){double N;if(!F->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>1){Error=TEXT("Invalid water shore fade.");return false;}}
        if((*O)->HasField(TEXT("terrain_shore_cuts"))) {
            const TSharedPtr<FJsonObject>* Cuts=nullptr;const TArray<TSharedPtr<FJsonValue>>* Rows=nullptr;
            if(!Terrain||!(*O)->TryGetObjectField(TEXT("terrain_shore_cuts"),Cuts)||!Number(*Cuts,TEXT("schema_version"),1,1)||
               !Number(*Cuts,TEXT("width"),(*Terrain)->GetNumberField(TEXT("width")),(*Terrain)->GetNumberField(TEXT("width")))||
               !Number(*Cuts,TEXT("height"),(*Terrain)->GetNumberField(TEXT("height")),(*Terrain)->GetNumberField(TEXT("height")))||
               !(*Cuts)->TryGetArrayField(TEXT("cuts"),Rows)||Rows->Num()>100000){Error=TEXT("Invalid coastal terrain cuts header");return false;}
            const int64 Quads=((*Terrain)->GetIntegerField(TEXT("width"))-1ll)*((*Terrain)->GetIntegerField(TEXT("height"))-1ll);
            double Previous=-1;int64 Total=0,TotalIndices=0;
            for(const auto& Row:*Rows){
                const TSharedPtr<FJsonObject>* Cut=nullptr;const TArray<TSharedPtr<FJsonValue>> *UV=nullptr,*Indices=nullptr;double Quad;
                if(!Row->TryGetObject(Cut)||!(*Cut)->TryGetNumberField(TEXT("quad"),Quad)||!FMath::IsFinite(Quad)||Quad!=FMath::FloorToDouble(Quad)||Quad<=Previous||Quad>=Quads||
                   !(*Cut)->TryGetArrayField(TEXT("uv"),UV)||!(*Cut)->TryGetArrayField(TEXT("triangles"),Indices)||Indices->Num()%3){Error=TEXT("Invalid coastal terrain cut");return false;}
                Previous=Quad;Total+=UV->Num();TotalIndices+=Indices->Num();
                if(Total>250000||TotalIndices>1500000){Error=TEXT("Coastal terrain cuts exceed budget");return false;}
                for(const auto& Coordinate:*UV){const TArray<TSharedPtr<FJsonValue>>* XY=nullptr;if(!Coordinate->TryGetArray(XY)||XY->Num()!=2){Error=TEXT("Invalid coastal terrain coordinate");return false;}
                    for(const auto& Axis:*XY){double X;if(!Axis->TryGetNumber(X)||!FMath::IsFinite(X)||X<0||X>1){Error=TEXT("Coastal terrain coordinate outside cell");return false;}}}
                for(const auto& Index:*Indices){double X;if(!Index->TryGetNumber(X)||!FMath::IsFinite(X)||X<0||X>=UV->Num()||X!=FMath::FloorToDouble(X)){Error=TEXT("Invalid coastal terrain index");return false;}}
            }
        }
        if((*O)->HasField(TEXT("terrain_quad_exclusions"))) {
            const TSharedPtr<FJsonObject>* E=nullptr;const TArray<TSharedPtr<FJsonValue>>* Runs=nullptr;
            if(!Terrain || !(*O)->TryGetObjectField(TEXT("terrain_quad_exclusions"),E)||!Number(*E,TEXT("width"),(*Terrain)->GetNumberField(TEXT("width")),(*Terrain)->GetNumberField(TEXT("width")))||!Number(*E,TEXT("height"),(*Terrain)->GetNumberField(TEXT("height")),(*Terrain)->GetNumberField(TEXT("height")))||!(*E)->TryGetArrayField(TEXT("runs"),Runs)) {Error=TEXT("Invalid water terrain mask.");return false;}
            const double Quads=((*Terrain)->GetNumberField(TEXT("width"))-1)*((*Terrain)->GetNumberField(TEXT("height"))-1);
            double End=0;
            for(const auto& Run:*Runs) {
                const TArray<TSharedPtr<FJsonValue>>* P=nullptr;double Start,Count;
                if(!Run->TryGetArray(P)||P->Num()!=2||!(*P)[0]->TryGetNumber(Start)||!(*P)[1]->TryGetNumber(Count)||!FMath::IsFinite(Start)||!FMath::IsFinite(Count)||Start<End||Count<1||Start+Count>Quads||Start!=FMath::FloorToDouble(Start)||Count!=FMath::FloorToDouble(Count)){Error=TEXT("Invalid water terrain mask range.");return false;}
                End=Start+Count;
            }
        }
    }
    if(Scene->HasField(TEXT("inland_water"))) {
        const TSharedPtr<FJsonObject> *Inland=nullptr,*Holes=nullptr;const TArray<TSharedPtr<FJsonValue>> *Bodies=nullptr,*Runs=nullptr;
        if(!Terrain||!Scene->TryGetObjectField(TEXT("inland_water"),Inland)||!Number(*Inland,TEXT("version"),1,1)||!(*Inland)->TryGetArrayField(TEXT("bodies"),Bodies)||Bodies->Num()>1000||!(*Inland)->TryGetObjectField(TEXT("terrain_node_holes"),Holes)||!(*Holes)->TryGetArrayField(TEXT("runs"),Runs)
            ||!Number(*Holes,TEXT("width"),(*Terrain)->GetNumberField(TEXT("width")),(*Terrain)->GetNumberField(TEXT("width")))||!Number(*Holes,TEXT("height"),(*Terrain)->GetNumberField(TEXT("height")),(*Terrain)->GetNumberField(TEXT("height")))){Error=TEXT("Invalid inland water header");return false;}
        double End=0,Nodes=(*Terrain)->GetNumberField(TEXT("width"))*(*Terrain)->GetNumberField(TEXT("height"));
        for(const auto& Value:*Runs){const TArray<TSharedPtr<FJsonValue>>* Pair=nullptr;double Start,Count;
            if(!Value->TryGetArray(Pair)||Pair->Num()!=2||!(*Pair)[0]->TryGetNumber(Start)||!(*Pair)[1]->TryGetNumber(Count)||!FMath::IsFinite(Start)||!FMath::IsFinite(Count)||Start<End||Count<1||Start+Count>Nodes||Start!=FMath::FloorToDouble(Start)||Count!=FMath::FloorToDouble(Count)){Error=TEXT("Invalid inland terrain holes");return false;}End=Start+Count;
        }
        int64 TotalVertices=0,TotalIndices=0;TSet<FString> Ids;
        for(const auto& Value:*Bodies){const TSharedPtr<FJsonObject>* Body=nullptr;const TArray<TSharedPtr<FJsonValue>> *V=nullptr,*T=nullptr,*Fade=nullptr;
            if(!Value->TryGetObject(Body)||!String(*Body,TEXT("id"))||!Number(*Body,TEXT("water_level_local_m"),-12000,12000)||!(*Body)->TryGetArrayField(TEXT("vertices"),V)||!(*Body)->TryGetArrayField(TEXT("triangles"),T)||!(*Body)->TryGetArrayField(TEXT("shore_fade"),Fade)||V->IsEmpty()||T->Num()%3||Fade->Num()!=V->Num()){Error=TEXT("Invalid inland water mesh");return false;}
            const FString Id=(*Body)->GetStringField(TEXT("id"));if(Ids.Contains(Id)){Error=TEXT("Duplicate inland water id");return false;}Ids.Add(Id);
            TotalVertices+=V->Num();TotalIndices+=T->Num();if(TotalVertices>1000000||TotalIndices>6000000){Error=TEXT("Inland water exceeds mesh budget");return false;}
            const double Level=(*Body)->GetNumberField(TEXT("water_level_local_m"));
            if((*Body)->HasField(TEXT("optics"))){
                const TSharedPtr<FJsonObject>* Optics=nullptr;FString Status;
                if(!(*Body)->TryGetObjectField(TEXT("optics"),Optics)||!Number(*Optics,TEXT("version"),1,1)||!(*Optics)->TryGetStringField(TEXT("status"),Status)||(Status!=TEXT("fallback")&&Status!=TEXT("inferred"))){Error=TEXT("Invalid inland optics header");return false;}
                if(Status==TEXT("inferred")){
                    if(!Number(*Optics,TEXT("phase_g"),-.95,.95)){Error=TEXT("Invalid inland optical phase");return false;}
                    for(const TCHAR* Key:{TEXT("scattering_per_m"),TEXT("absorption_per_m")}){
                        const TArray<TSharedPtr<FJsonValue>>* Values=nullptr;
                        if(!(*Optics)->TryGetArrayField(Key,Values)||Values->Num()!=3){Error=TEXT("Invalid inland optical coefficients");return false;}
                        for(const auto& Entry:*Values){double N;if(!Entry->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>100){Error=TEXT("Invalid inland optical coefficient");return false;}}
                    }
                }
            }
            if((*Body)->HasField(TEXT("inspection"))){const TSharedPtr<FJsonObject>* Inspect=nullptr;if(!(*Body)->TryGetObjectField(TEXT("inspection"),Inspect)||!Point((*Inspect)->TryGetField(TEXT("camera_enu_m")))||!Point((*Inspect)->TryGetField(TEXT("look_at_enu_m")))){Error=TEXT("Invalid inland inspection camera");return false;}}
            for(const auto& P:*V)if(!Point(P)||!FMath::IsNearlyEqual(P->AsArray()[2]->AsNumber(),Level,1e-6)){Error=TEXT("Invalid inland water plane");return false;}
            for(const auto& I:*T){double N;if(!I->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>=V->Num()||N!=FMath::FloorToDouble(N)){Error=TEXT("Invalid inland water triangle");return false;}}
            for(const auto& F:*Fade){double N;if(!F->TryGetNumber(N)||!FMath::IsFinite(N)||N<0||N>1){Error=TEXT("Invalid inland wave fade");return false;}}
        }
    }
    if(Scene->HasField(TEXT("wetland_hydrology"))){
        const TSharedPtr<FJsonObject>* Stage=nullptr;
        if(!Terrain||!Scene->TryGetObjectField(TEXT("wetland_hydrology"),Stage)||!Number(*Stage,TEXT("schema_version"),1,1)||
           !String(*Stage,TEXT("sha256"))||(*Stage)->GetStringField(TEXT("sha256")).Len()!=64||!String(*Stage,TEXT("surface_day"))||
           !String(*Stage,TEXT("vertical_datum"))||!String(*Origin,TEXT("vertical_datum"))||!String(*Terrain,TEXT("vertical_datum"))||
           (*Stage)->GetStringField(TEXT("vertical_datum"))!=(*Terrain)->GetStringField(TEXT("vertical_datum"))||
           (*Stage)->GetStringField(TEXT("vertical_datum"))!=(*Origin)->GetStringField(TEXT("vertical_datum"))||
           !Number(*Stage,TEXT("latitude"),-85,85)||!Number(*Stage,TEXT("longitude"),-180,180)||
           FMath::Abs((*Stage)->GetNumberField(TEXT("latitude"))-(*Origin)->GetNumberField(TEXT("latitude")))>1e-8||
           FMath::Abs((*Stage)->GetNumberField(TEXT("longitude"))-(*Origin)->GetNumberField(TEXT("longitude")))>1e-8){Error=TEXT("Invalid dated wetland stage identity/datum");return false;}
    }
    if(Scene->HasField(TEXT("wetland_water"))){
        const TSharedPtr<FJsonObject>* Water=nullptr;const TSharedPtr<FJsonObject>* Meshes=nullptr;
        if(!Scene->HasField(TEXT("wetland_hydrology"))||!Scene->TryGetObjectField(TEXT("wetland_water"),Water)||
           !Number(*Water,TEXT("schema_version"),1,1)||!(*Water)->TryGetObjectField(TEXT("meshes"),Meshes)) {Error=TEXT("Invalid dated wetland water header");return false;}
        for(const TCHAR* K:{TEXT("runtime"),TEXT("native")}){const TSharedPtr<FJsonObject>* Mesh=nullptr;
            if(!(*Meshes)->TryGetObjectField(K,Mesh)||!String(*Mesh,TEXT("status"))){Error=TEXT("Invalid dated water terrain mode");return false;}
            const FString Status=(*Mesh)->GetStringField(TEXT("status"));if(Status==TEXT("no_positive_supported_stage"))continue;
            if(Status!=TEXT("ready")||!Number(*Mesh,TEXT("vertices"),3,1000000)||!Number(*Mesh,TEXT("triangles"),1,2000000)||
               !String(*Mesh,TEXT("sha256"))||(*Mesh)->GetStringField(TEXT("sha256")).Len()!=64||!String(*Mesh,TEXT("file"))){Error=TEXT("Invalid dated water mesh");return false;}
        }
    }
    if(Scene->HasField(TEXT("lake_wetness"))) {
        const TSharedPtr<FJsonObject> *Wet=nullptr,*Extent=nullptr,*Ground=nullptr,*Inland=nullptr;const TArray<TSharedPtr<FJsonValue>>* Names=nullptr;
        if(!Terrain||!Scene->TryGetObjectField(TEXT("lake_wetness"),Wet)||!Number(*Wet,TEXT("version"),1,2)||!Number(*Wet,TEXT("width"),2,1024)||!Number(*Wet,TEXT("height"),2,1024)||!Number(*Wet,TEXT("supported_texels"),0,1048576)||!String(*Wet,TEXT("file"))||!(*Wet)->TryGetObjectField(TEXT("extent_m"),Extent)||!(*Wet)->TryGetArrayField(TEXT("body_ids"),Names)||!Scene->TryGetObjectField(TEXT("ground_materials"),Ground)||!Scene->TryGetObjectField(TEXT("inland_water"),Inland)) {Error=TEXT("Invalid lake wetness header");return false;}
        const bool HasStage=(*Wet)->GetNumberField(TEXT("version"))==2;
        if(!HasStage&&(*Wet)->GetNumberField(TEXT("version"))!=1){Error=TEXT("Invalid wetness version");return false;}
        if(HasStage){const TSharedPtr<FJsonObject>* Stage=nullptr;const TArray<TSharedPtr<FJsonValue>>* Range=nullptr;
            if(!Scene->TryGetObjectField(TEXT("wetland_hydrology"),Stage)||!String(*Wet,TEXT("source_stage_sha256"))||
               (*Wet)->GetStringField(TEXT("source_stage_sha256"))!=(*Stage)->GetStringField(TEXT("sha256"))||
               !String(*Wet,TEXT("surface_day"))||(*Wet)->GetStringField(TEXT("surface_day"))!=(*Stage)->GetStringField(TEXT("surface_day"))||
               !String(*Wet,TEXT("vertical_datum"))||(*Wet)->GetStringField(TEXT("vertical_datum"))!=(*Stage)->GetStringField(TEXT("vertical_datum"))||
               !Number(*Wet,TEXT("stage_body_index_plus_one"),1,100001)||!(*Wet)->TryGetArrayField(TEXT("stage_level_range_local_m"),Range)||Range->Num()!=2){Error=TEXT("Invalid stage wetness provenance");return false;}
            for(const auto& Value:*Range){double V;if(!Value->TryGetNumber(V)||!FMath::IsFinite(V)||FMath::Abs(V)>100){Error=TEXT("Invalid stage wetness level range");return false;}}
        }
        if((*Wet)->HasField(TEXT("enable_material"))){bool Enabled;if(!(*Wet)->TryGetBoolField(TEXT("enable_material"),Enabled)){Error=TEXT("Invalid wet shore material option");return false;}}
        for(const TCHAR* K:{TEXT("width"),TEXT("height"),TEXT("supported_texels")}){const double V=(*Wet)->GetNumberField(K);if(V!=FMath::FloorToDouble(V)){Error=TEXT("Invalid lake wetness dimensions");return false;}}
        for(const TCHAR* K:{TEXT("sha256"),TEXT("source_water_sha256"),TEXT("source_mask_sha256"),TEXT("source_rendered_dem_sha256")})if(!String(*Wet,K)||(*Wet)->GetStringField(K).Len()!=64){Error=TEXT("Invalid lake wetness provenance");return false;}
        const TSharedPtr<FJsonObject>* Natural=nullptr;if((*Ground)->TryGetObjectField(TEXT("natural_surfaces"),Natural)&&!String(*Natural,TEXT("sha256"))){Error=TEXT("Invalid lake wetness natural evidence");return false;}
        const FString File=(*Wet)->GetStringField(TEXT("file"));if(!File.StartsWith(TEXT("data/rasters/"))||File.Contains(TEXT(".."))||File.Contains(TEXT("\\"))||!File.EndsWith(TEXT(".ttwet"))){Error=TEXT("Invalid lake wetness file");return false;}
        for(const TCHAR* K:{TEXT("west_m"),TEXT("east_m"),TEXT("south_m"),TEXT("north_m")})if(!Number(*Extent,K,-100000,100000)||FMath::Abs((*Extent)->GetNumberField(K)-(*Terrain)->GetNumberField(K))>1e-6){Error=TEXT("Invalid lake wetness extent");return false;}
        const auto& Bodies=(*Inland)->GetArrayField(TEXT("bodies"));if(Names->Num()!=Bodies.Num()+(HasStage?1:0)||(!HasStage&&Bodies.IsEmpty())){Error=TEXT("Invalid lake wetness bodies");return false;}
        if(HasStage){FString Name;if((*Wet)->GetNumberField(TEXT("stage_body_index_plus_one"))!=Bodies.Num()+1||!Names->Last()->TryGetString(Name)||Name!=TEXT("dated_model_stage")){Error=TEXT("Invalid stage wetness identity");return false;}}
        for(int32 I=0;I<Bodies.Num();++I){const auto Body=Bodies[I]->AsObject();FString Name;if(!(*Names)[I]->TryGetString(Name)||Name!=Body->GetStringField(TEXT("id"))){Error=TEXT("Invalid lake wetness identity");return false;}
            const TArray<TSharedPtr<FJsonValue>>* Regions=nullptr;if(!Body->TryGetArrayField(TEXT("regions"),Regions)||Regions->IsEmpty()){Error=TEXT("Invalid lake wetness regions");return false;}
            auto Ring=[](const TArray<TSharedPtr<FJsonValue>>& Points){if(Points.Num()<3||Points.Num()>1000000)return false;for(const auto& P:Points){const TArray<TSharedPtr<FJsonValue>>* XY=nullptr;if(!P->TryGetArray(XY)||XY->Num()<2)return false;for(int C=0;C<2;++C){double V;if(!(*XY)[C]->TryGetNumber(V)||!FMath::IsFinite(V)||FMath::Abs(V)>100000)return false;}}return true;};
            for(const auto& R:*Regions){const TSharedPtr<FJsonObject>* Region=nullptr;const TArray<TSharedPtr<FJsonValue>> *Outer=nullptr,*Holes=nullptr;if(!R->TryGetObject(Region)||!(*Region)->TryGetArrayField(TEXT("exterior"),Outer)||!(*Region)->TryGetArrayField(TEXT("holes"),Holes)||!Ring(*Outer)){Error=TEXT("Invalid lake wetness polygon");return false;}for(const auto& H:*Holes){const TArray<TSharedPtr<FJsonValue>>* Points=nullptr;if(!H->TryGetArray(Points)||!Ring(*Points)){Error=TEXT("Invalid lake wetness island");return false;}}}
        }
        if((*Wet)->HasField(TEXT("inspection"))){const TSharedPtr<FJsonObject>* I=nullptr;if(!(*Wet)->TryGetObjectField(TEXT("inspection"),I)||!Point((*I)->TryGetField(TEXT("camera_enu_m")))||!Point((*I)->TryGetField(TEXT("look_at_enu_m")))){Error=TEXT("Invalid lake wetness inspection");return false;}}
    }
    if(Scene->HasField(TEXT("rocks"))) {
        const TSharedPtr<FJsonObject>* Rocks=nullptr;const TArray<TSharedPtr<FJsonValue>>* Instances=nullptr;
        if(!Scene->TryGetObjectField(TEXT("rocks"),Rocks)||!Number(*Rocks,TEXT("version"),1,2)||!(*Rocks)->TryGetArrayField(TEXT("instances"),Instances)){Error=TEXT("Invalid rock detail layer");return false;}
        const double RockVersion=(*Rocks)->GetNumberField(TEXT("version"));
        if((RockVersion!=1&&RockVersion!=2)||Instances->Num()>(RockVersion==2?30000:10000)){Error=TEXT("Invalid rock version or budget");return false;}
        if(RockVersion==2){
            const TArray<TSharedPtr<FJsonValue>>* Variants=nullptr;
            const TCHAR* Meshes[]={TEXT("/Game/Nature/Rocks/SM_Boulder01"),TEXT("/Game/Nature/Rocks/SM_Rock07"),TEXT("/Game/Nature/Rocks/SM_Rock09")};
            if(!(*Rocks)->TryGetArrayField(TEXT("variants"),Variants)||Variants->Num()!=3){Error=TEXT("Invalid rock variants");return false;}
            for(int32 V=0;V<3;++V){const TSharedPtr<FJsonObject>* Spec=nullptr;FString Mesh;
                if(!(*Variants)[V]->TryGetObject(Spec)||!(*Spec)->TryGetStringField(TEXT("mesh"),Mesh)||Mesh!=Meshes[V]||!Point((*Spec)->TryGetField(TEXT("dimensions_m")))){Error=TEXT("Invalid rock variant asset");return false;}
                for(const auto& D:(*Spec)->GetArrayField(TEXT("dimensions_m")))if(D->AsNumber()<=0||D->AsNumber()>10){Error=TEXT("Invalid rock variant bounds");return false;}
            }
        }
        TSet<FString> Ids;
        for(const auto& Entry:*Instances){const TSharedPtr<FJsonObject>* Item=nullptr;
            if(!Entry->TryGetObject(Item)||!String(*Item,TEXT("id"))||!Point((*Item)->TryGetField(TEXT("position_enu_m")))||!Point((*Item)->TryGetField(TEXT("normal_enu")))||!Number(*Item,TEXT("scale"),.1,2)||!Number(*Item,TEXT("yaw_deg"),0,360)){Error=TEXT("Invalid rock transform");return false;}
            if(RockVersion==2 && (!Number(*Item,TEXT("variant"),0,2)||(*Item)->GetNumberField(TEXT("variant"))!=(*Item)->GetIntegerField(TEXT("variant")))){Error=TEXT("Invalid rock variant index");return false;}
            const auto& N=(*Item)->GetArrayField(TEXT("normal_enu"));const FVector Normal(N[0]->AsNumber(),N[1]->AsNumber(),N[2]->AsNumber());
            const FString Id=(*Item)->GetStringField(TEXT("id"));if(Ids.Contains(Id)||FMath::Abs(Normal.SizeSquared()-1)>1e-4||Normal.Z<.8){Error=TEXT("Invalid rock normal or duplicate id");return false;}Ids.Add(Id);
            const TArray<TSharedPtr<FJsonValue>>* Colour=nullptr;if(!(*Item)->TryGetArrayField(TEXT("tint_linear_rgb"),Colour)||Colour->Num()!=3){Error=TEXT("Invalid rock appearance colour");return false;}
            for(const auto& Channel:*Colour){double ChannelValue;if(!Channel->TryGetNumber(ChannelValue)||!FMath::IsFinite(ChannelValue)||ChannelValue<0||ChannelValue>1){Error=TEXT("Invalid rock appearance channel");return false;}}
        }
        if((*Rocks)->HasField(TEXT("inspection"))){const TSharedPtr<FJsonObject>* I=nullptr;if(!(*Rocks)->TryGetObjectField(TEXT("inspection"),I)||!Point((*I)->TryGetField(TEXT("camera_enu_m")))||!Point((*I)->TryGetField(TEXT("look_at_enu_m")))){Error=TEXT("Invalid rock inspection camera");return false;}}
    }
    for(bool Shore:{false,true})if(Scene->HasField(Shore?TEXT("shore_outcrops"):TEXT("outcrops"))) {
        const TSharedPtr<FJsonObject> *Layer=nullptr,*Asset=nullptr;const TArray<TSharedPtr<FJsonValue>>* Instances=nullptr;
        if(!Scene->TryGetObjectField(Shore?TEXT("shore_outcrops"):TEXT("outcrops"),Layer)||!Number(*Layer,TEXT("version"),1,Shore?1:2)||!(*Layer)->TryGetArrayField(TEXT("instances"),Instances)||Instances->Num()>(Shore?512:128)){Error=TEXT("Invalid outcrop layer or asset");return false;}
        const double Version=(*Layer)->GetNumberField(TEXT("version"));
        if(Version!=1&&Version!=2){Error=TEXT("Invalid outcrop version");return false;}
        TArray<TSharedPtr<FJsonValue>> Assets;
        if(Version==2){const TArray<TSharedPtr<FJsonValue>>* Variants=nullptr;if(!(*Layer)->TryGetArrayField(TEXT("variants"),Variants)||Variants->IsEmpty()||Variants->Num()>4){Error=TEXT("Invalid outcrop variants");return false;}Assets=*Variants;}
        else {if(!(*Layer)->TryGetObjectField(TEXT("asset_provenance"),Asset)){Error=TEXT("Invalid outcrop layer or asset");return false;}Assets.Add(MakeShared<FJsonValueObject>(*Asset));}
        TSet<FString> Meshes;
        for(const auto& V:Assets){FGuid Revision;
            if(!V->TryGetObject(Asset)||!String(*Asset,TEXT("mesh"))||!String(*Asset,TEXT("mesh_revision_guid"))||!FGuid::Parse((*Asset)->GetStringField(TEXT("mesh_revision_guid")),Revision)||!Point((*Asset)->TryGetField(TEXT("dimensions_m")))){Error=TEXT("Invalid outcrop layer or asset");return false;}
            const FString Mesh=(*Asset)->GetStringField(TEXT("mesh"));
            if((Mesh!=TEXT("/Game/Nature/Rocks/SM_RockFace01")&&(Version!=2||Mesh!=TEXT("/Game/Nature/Rocks/SM_RockFace02")))||Meshes.Contains(Mesh)){Error=TEXT("Invalid outcrop asset path or duplicate variant");return false;}Meshes.Add(Mesh);
            for(const auto& D:(*Asset)->GetArrayField(TEXT("dimensions_m")))if(D->AsNumber()<=0||D->AsNumber()>20){Error=TEXT("Invalid outcrop bounds");return false;}
        }
        if((Shore||Version==2)&&!Instances->IsEmpty()) {
            const TSharedPtr<FJsonObject> *Ground=nullptr,*Natural=nullptr,*Water=nullptr;
            if(!Scene->TryGetObjectField(TEXT("ground_materials"),Ground)||!(*Ground)->TryGetObjectField(TEXT("natural_surfaces"),Natural)||!String(*Natural,TEXT("sha256"))||!String(*Natural,TEXT("mask_file"))||!Number(*Natural,TEXT("width"),1,2048)||!Number(*Natural,TEXT("height"),1,2048)||!String(*Layer,TEXT("mask_sha256"))||
               (*Layer)->GetStringField(TEXT("mask_sha256"))!=(*Natural)->GetStringField(TEXT("sha256"))||(Shore&&(!Scene->TryGetObjectField(TEXT("inland_water"),Water)||(*Water)->GetArrayField(TEXT("bodies")).IsEmpty()))){
                Error=Shore?TEXT("Shore outcrops require matching rock evidence and mapped lakes"):TEXT("Invalid outcrop rock evidence");return false;
            }
        }
        TSet<FString> Ids;
        for(const auto& Value:*Instances){const TSharedPtr<FJsonObject>* Item=nullptr;
            if(!Value->TryGetObject(Item)||!String(*Item,TEXT("id"))||!Point((*Item)->TryGetField(TEXT("position_enu_m")))||!Point((*Item)->TryGetField(TEXT("normal_enu")))
                ||!Number(*Item,TEXT("scale"),Shore?.2:.8,Shore?.5:1.25)||!Number(*Item,TEXT("yaw_deg"),0,360)||!Number(*Item,TEXT("exposed_area_fraction"),.12,1)||!Number(*Item,TEXT("maximum_exposed_relief_m"),Shore?.05:.12,Shore?.9:2)){
                Error=TEXT("Invalid outcrop transform or relief");return false;}
            if(Shore&&!Number(*Item,TEXT("shore_distance_m"),.5,12.000001)){Error=TEXT("Invalid shore outcrop distance");return false;}
            if(Version==2&&(!Number(*Item,TEXT("variant"),0,Assets.Num()-1)||(*Item)->GetNumberField(TEXT("variant"))!=FMath::FloorToDouble((*Item)->GetNumberField(TEXT("variant"))))){Error=TEXT("Invalid outcrop variant index");return false;}
            const auto& N=(*Item)->GetArrayField(TEXT("normal_enu"));const FVector Normal(N[0]->AsNumber(),N[1]->AsNumber(),N[2]->AsNumber());
            const FString Id=(*Item)->GetStringField(TEXT("id"));if(Ids.Contains(Id)||FMath::Abs(Normal.SizeSquared()-1)>1e-4||Normal.Z<(Version==2?.2588190451:.5)){Error=TEXT("Invalid outcrop normal or duplicate id");return false;}Ids.Add(Id);
            const TArray<TSharedPtr<FJsonValue>> *Colour=nullptr,*Clearance=nullptr;
            if(!(*Item)->TryGetArrayField(TEXT("tint_linear_rgb"),Colour)||Colour->Num()!=3||!(*Item)->TryGetArrayField(TEXT("boundary_clearance_m"),Clearance)||Clearance->Num()!=2){Error=TEXT("Invalid outcrop colour or support");return false;}
            for(const auto& C:*Colour){double V;if(!C->TryGetNumber(V)||!FMath::IsFinite(V)||V<0||V>1){Error=TEXT("Invalid outcrop colour");return false;}}
            for(const auto& C:*Clearance){double V;if(!C->TryGetNumber(V)||!FMath::IsFinite(V)||V<.029||V>100){Error=TEXT("Invalid outcrop support");return false;}}
        }
        if((*Layer)->HasField(TEXT("inspection"))){const TSharedPtr<FJsonObject>* I=nullptr;if(!(*Layer)->TryGetObjectField(TEXT("inspection"),I)||!Point((*I)->TryGetField(TEXT("camera_enu_m")))||!Point((*I)->TryGetField(TEXT("look_at_enu_m")))){Error=TEXT("Invalid outcrop inspection camera");return false;}}
    }
    if(Scene->HasField(TEXT("shrubs"))) {
        const TSharedPtr<FJsonObject>* Layer=nullptr;const TArray<TSharedPtr<FJsonValue>>* Instances=nullptr;
        if(!Scene->TryGetObjectField(TEXT("shrubs"),Layer)||!Number(*Layer,TEXT("schema_version"),1,1)||!String(*Layer,TEXT("asset_catalog_sha256"))||!(*Layer)->TryGetArrayField(TEXT("instances"),Instances)||Instances->Num()>30000){Error=TEXT("Invalid shrub layer");return false;}
        TSet<FString> Ids;
        if((*Layer)->HasField(TEXT("inspection"))){const TSharedPtr<FJsonObject>* I=nullptr;if(!(*Layer)->TryGetObjectField(TEXT("inspection"),I)||!Point((*I)->TryGetField(TEXT("camera_enu_m")))||!Point((*I)->TryGetField(TEXT("look_at_enu_m")))){Error=TEXT("Invalid shrub inspection camera");return false;}}
        for(const auto& V:*Instances) {
            const TSharedPtr<FJsonObject>* Item=nullptr;
            if(!V->TryGetObject(Item)||!String(*Item,TEXT("id"))||!Point((*Item)->TryGetField(TEXT("position_enu_m")))||!Number(*Item,TEXT("variant"),0,7)||!Number(*Item,TEXT("scale"),.1,3)||!Number(*Item,TEXT("height_m"),.05,5)||!Number(*Item,TEXT("yaw_deg"),0,360)||!Number(*Item,TEXT("wind_phase"),0,1)||!Number(*Item,TEXT("footprint_radius_m"),.01,5)){Error=TEXT("Invalid shrub instance");return false;}
            const double Variant=(*Item)->GetNumberField(TEXT("variant"));const FString Id=(*Item)->GetStringField(TEXT("id"));
            if(Variant!=FMath::FloorToDouble(Variant)||Ids.Contains(Id)){Error=TEXT("Invalid shrub variant or duplicate ID");return false;}Ids.Add(Id);
        }
    }
    if(Scene->HasField(TEXT("vegetation"))) {
        const TSharedPtr<FJsonObject>* O=nullptr;const TArray<TSharedPtr<FJsonValue>>* Instances=nullptr;
        if(!Scene->TryGetObjectField(TEXT("vegetation"),O)||!(*O)->TryGetArrayField(TEXT("instances"),Instances)||Instances->Num()>100000) {Error=TEXT("Invalid vegetation array.");return false;}
        for(const auto& V:*Instances) {
            const TSharedPtr<FJsonObject>* Tree=nullptr;FString Kind;
            if(!V->TryGetObject(Tree)||!(*Tree)->TryGetStringField(TEXT("kind"),Kind)||(Kind!=TEXT("conifer")&&Kind!=TEXT("broadleaf"))||!Number(*Tree,TEXT("height_m"),.2,100)||!Number(*Tree,TEXT("yaw_deg"),0,360)||!Number(*Tree,TEXT("width_scale"),.2,3)||!Number(*Tree,TEXT("variant"),0,Kind==TEXT("conifer")?1:0)||!(*Tree)->HasField(TEXT("position"))||!Point((*Tree)->TryGetField(TEXT("position")))) {Error=TEXT("Invalid vegetation instance.");return false;}
        }
    }
    if(Scene->HasField(TEXT("street_lighting"))) {
        const TSharedPtr<FJsonObject>* O=nullptr;const TArray<TSharedPtr<FJsonValue>>* Fixtures=nullptr;
        if(!Scene->TryGetObjectField(TEXT("street_lighting"),O)||!(*O)->TryGetArrayField(TEXT("fixtures"),Fixtures)||Fixtures->Num()>2000) {Error=TEXT("Invalid street-light array.");return false;}
        for(const auto& V:*Fixtures) {
            const TSharedPtr<FJsonObject>* Lamp=nullptr;const TArray<TSharedPtr<FJsonValue>>* D=nullptr;
            if(!V->TryGetObject(Lamp)||!String(*Lamp,TEXT("id"))||!Point((*Lamp)->TryGetField(TEXT("position")))||!Number(*Lamp,TEXT("height_m"),2,25)||!Number(*Lamp,TEXT("lumens"),0,100000)||!Number(*Lamp,TEXT("temperature_k"),1500,10000)||!(*Lamp)->TryGetArrayField(TEXT("arm_direction_enu"),D)||D->Num()!=2) {Error=TEXT("Invalid street-light fixture.");return false;}
            for(const auto& Component:*D) {double N;if(!Component->TryGetNumber(N)||!FMath::IsFinite(N)||FMath::Abs(N)>1) {Error=TEXT("Invalid street-light direction.");return false;}}
        }
    }
    if(Scene->HasField(TEXT("utilities"))) {
        const TSharedPtr<FJsonObject>* U=nullptr;const TArray<TSharedPtr<FJsonValue>> *Poles=nullptr,*Spans=nullptr;TSet<FString> Ids;
        if(!Scene->TryGetObjectField(TEXT("utilities"),U)||!(*U)->TryGetArrayField(TEXT("poles"),Poles)||!(*U)->TryGetArrayField(TEXT("spans"),Spans)||Poles->Num()>2000||Spans->Num()>3000){Error=TEXT("Invalid utility arrays.");return false;}
        for(const auto& V:*Poles) {
            const TSharedPtr<FJsonObject>* P=nullptr;FString Id;
            if(!V->TryGetObject(P)||!(*P)->TryGetStringField(TEXT("id"),Id)||Id.IsEmpty()||Ids.Contains(Id)||!Point((*P)->TryGetField(TEXT("position")))||!Number(*P,TEXT("height_m"),7,30)){Error=TEXT("Invalid utility pole.");return false;}
            Ids.Add(Id);
        }
        for(const auto& V:*Spans) {
            const TSharedPtr<FJsonObject>* S=nullptr;FString A,B;
            if(!V->TryGetObject(S)||!(*S)->TryGetStringField(TEXT("a"),A)||!(*S)->TryGetStringField(TEXT("b"),B)||A==B||!Ids.Contains(A)||!Ids.Contains(B)||!Number(*S,TEXT("sag_m"),0,3)||!Number(*S,TEXT("diameter_m"),.001,.1)||!Number(*S,TEXT("cables"),1,6)){Error=TEXT("Invalid utility span.");return false;}
            const double Count=(*S)->GetNumberField(TEXT("cables"));if(Count!=FMath::FloorToDouble(Count)){Error=TEXT("Non-integer utility cable count.");return false;}
        }
    }
    if(Scene->HasField(TEXT("coastal_tides"))) {
        const TSharedPtr<FJsonObject>* Tides=nullptr;truthtide::Curve Curve;FString Datum;
        if(!Terrain || !(*Terrain)->TryGetStringField(TEXT("vertical_datum"),Datum) || !Datum.Replace(TEXT(" "),TEXT("")).Contains(TEXT("NAVD88")) ||
           !Scene->TryGetObjectField(TEXT("coastal_tides"),Tides) || !ParseTruthTides(*Tides,(*Origin)->GetNumberField(TEXT("latitude")),(*Origin)->GetNumberField(TEXT("longitude")),Curve,Error)) {
            if(Error.IsEmpty())Error=TEXT("Tides require NAVD88 terrain and a valid snapshot");return false;
        }
    }
    return ValidateTruthLakeBed(Scene,Error);
}
