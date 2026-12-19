#include "TruthLakeBedData.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
struct FSignature {
    TArray<uint8> Bytes;
    template<class T> void Add(const T& V){static_assert(PLATFORM_LITTLE_ENDIAN,"Basin signature requires little-endian");Bytes.Append(reinterpret_cast<const uint8*>(&V),sizeof(V));}
    void Text(const FString& V){Add(uint8('s'));FTCHARToUTF8 S(*V);Add(uint32(S.Length()));Bytes.Append(reinterpret_cast<const uint8*>(S.Get()),S.Length());}
    bool Json(const TSharedPtr<FJsonValue>& V,int32 Depth=0){
        if(Depth>64||Bytes.Num()>256*1024*1024)return false;
        if(!V.IsValid()||V->Type==EJson::Null){Add(uint8('n'));return true;}
        switch(V->Type){
            case EJson::Boolean:Add(uint8(V->AsBool()?'t':'f'));return true;
            case EJson::Number:{double N=V->AsNumber();if(!FMath::IsFinite(N))return false;Add(uint8('d'));Add(N);return true;}
            case EJson::String:Text(V->AsString());return true;
            case EJson::Array:Add(uint8('a'));Add(uint32(V->AsArray().Num()));for(const auto& Item:V->AsArray())if(!Json(Item,Depth+1))return false;return true;
            case EJson::Object:{const auto O=V->AsObject();TArray<FString> Keys;for(const auto& Pair:O->Values)Keys.Add(FString(*Pair.Key));Keys.Sort([](const FString& A,const FString& B){return A.Compare(B,ESearchCase::CaseSensitive)<0;});Add(uint8('o'));Add(uint32(Keys.Num()));for(const auto& K:Keys){Text(K);if(!Json(O->TryGetField(K),Depth+1))return false;}return true;}
            default:return false;
        }
    }
    FString Finish() const {uint8 Hash[SHA256_DIGEST_LENGTH];SHA256(Bytes.GetData(),Bytes.Num(),Hash);return BytesToHex(Hash,sizeof(Hash)).ToLower();}
};
bool ReadRing(const TSharedPtr<FJsonValue>& Value,TArray<FVector2D>& Out){
    const TArray<TSharedPtr<FJsonValue>>* Points=nullptr;if(!Value.IsValid()||!Value->TryGetArray(Points)||Points->Num()<3||Points->Num()>1000000)return false;
    for(const auto& P:*Points){const TArray<TSharedPtr<FJsonValue>>* XY=nullptr;double X,Y;if(!P->TryGetArray(XY)||XY->Num()!=2||!(*XY)[0]->TryGetNumber(X)||!(*XY)[1]->TryGetNumber(Y)||!FMath::IsFinite(X)||!FMath::IsFinite(Y)||FMath::Abs(X)>100000||FMath::Abs(Y)>100000)return false;Out.Emplace(X,Y);}return true;
}
bool Contains(const TArray<FVector2D>& Ring,const FVector2D P){
    bool Inside=false;for(int32 I=0,J=Ring.Num()-1;I<Ring.Num();J=I++){
        const auto A=Ring[I],B=Ring[J];if((A.Y>P.Y)!=(B.Y>P.Y)&&P.X<(B.X-A.X)*(P.Y-A.Y)/(B.Y-A.Y)+A.X)Inside=!Inside;
    }return Inside;
}
struct FRegion {TArray<FVector2D> Outer;TArray<TArray<FVector2D>> Holes;double Level=0;};
}

bool ValidateTruthLakeBed(const TSharedPtr<FJsonObject>& Scene,FString& Error){
    const TSharedPtr<FJsonObject>* Spec=nullptr;if(!Scene->TryGetObjectField(TEXT("inland_bathymetry"),Spec))return true;
    auto Fail=[&](const TCHAR* Why){Error=FString(TEXT("Synthetic lake bed: "))+Why;return false;};
    for(const TCHAR* K:{TEXT("source_dem_sha256"),TEXT("source_water_sha256"),TEXT("source_geometry_sha256"),TEXT("overrides_binary_sha256")}){FString H;if(!(*Spec)->TryGetStringField(K,H)||H.Len()!=64)return Fail(TEXT("missing source signature; prepare the scene again"));}
    const auto Terrain=Scene->GetObjectField(TEXT("terrain")),Water=Scene->GetObjectField(TEXT("inland_water"));
    const auto& Bodies=Water->GetArrayField(TEXT("bodies"));TArray<FRegion> Regions;
    for(const auto& Value:Bodies){const auto Body=Value->AsObject();const TArray<TSharedPtr<FJsonValue>>* Parts=nullptr;double Level;
        if(!Body->TryGetNumberField(TEXT("estimated_level_local_m"),Level)||!FMath::IsFinite(Level)||!Body->TryGetArrayField(TEXT("regions"),Parts)||Parts->IsEmpty())return Fail(TEXT("invalid mapped regions or level"));
        for(const auto& P:*Parts){const TSharedPtr<FJsonObject>* Part=nullptr;const TArray<TSharedPtr<FJsonValue>>* Holes=nullptr;FRegion Region;Region.Level=Level;
            if(!P->TryGetObject(Part)||!ReadRing((*Part)->TryGetField(TEXT("exterior")),Region.Outer)||!(*Part)->TryGetArrayField(TEXT("holes"),Holes))return Fail(TEXT("invalid mapped boundary"));
            for(const auto& H:*Holes){TArray<FVector2D> Ring;if(!ReadRing(H,Ring))return Fail(TEXT("invalid island boundary"));Region.Holes.Add(MoveTemp(Ring));}Regions.Add(MoveTemp(Region));
        }
    }
    if((*Spec)->GetStringField(TEXT("source_water_sha256"))!=TruthLakeWaterDigest(Bodies))return Fail(TEXT("mapped water changed; prepare the scene again"));
    const auto& Heights=Terrain->GetArrayField(TEXT("heights_m"));FSignature Dem;Dem.Bytes.Reserve(Heights.Num()*sizeof(double));for(const auto& H:Heights)Dem.Add(H->AsNumber());
    if(Dem.Finish()!=(*Spec)->GetStringField(TEXT("source_dem_sha256")))return Fail(TEXT("source elevation changed; prepare the scene again"));
    auto Protected=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Buildings,Roads;
    for(const auto& B:Scene->GetArrayField(TEXT("buildings")))Buildings.Add(B->AsObject()->TryGetField(TEXT("footprint")));
    for(const auto& R:Scene->GetArrayField(TEXT("roads"))){auto Road=MakeShared<FJsonObject>();Road->SetField(TEXT("points"),R->AsObject()->TryGetField(TEXT("points")));Road->SetField(TEXT("width_m"),R->AsObject()->TryGetField(TEXT("width_m")));Roads.Add(MakeShared<FJsonValueObject>(Road));}
    Protected->SetArrayField(TEXT("buildings"),Buildings);Protected->SetArrayField(TEXT("roads"),Roads);
    auto Surfaces=MakeShared<FJsonObject>();const TSharedPtr<FJsonObject>* SourceSurfaces=nullptr;
    if(Scene->TryGetObjectField(TEXT("road_surfaces"),SourceSurfaces))for(const TCHAR* Role:{TEXT("asphalt"),TEXT("sidewalk")}){const TSharedPtr<FJsonObject>* Surface=nullptr;if((*SourceSurfaces)->TryGetObjectField(Role,Surface)){auto Shape=MakeShared<FJsonObject>();for(const TCHAR* K:{TEXT("vertices"),TEXT("triangles")})if((*Surface)->HasField(K))Shape->SetField(K,(*Surface)->TryGetField(K));Surfaces->SetObjectField(Role,Shape);}}
    Protected->SetObjectField(TEXT("road_surfaces"),Surfaces);const TSharedPtr<FJsonObject>* Grading=nullptr;
    Protected->SetArrayField(TEXT("terrain_grading"),Scene->TryGetObjectField(TEXT("terrain_grading"),Grading)?(*Grading)->GetArrayField(TEXT("vertex_overrides")):TArray<TSharedPtr<FJsonValue>>{});
    FSignature Geometry;if(!Geometry.Json(MakeShared<FJsonValueObject>(Protected))||Geometry.Finish()!=(*Spec)->GetStringField(TEXT("source_geometry_sha256")))return Fail(TEXT("roads, buildings or grading changed; prepare the scene again"));
    const auto& Overrides=(*Spec)->GetArrayField(TEXT("vertex_overrides"));FSignature Applied;Applied.Add(uint32(Overrides.Num()));
    const int32 W=Terrain->GetIntegerField(TEXT("width")),H=Terrain->GetIntegerField(TEXT("height"));
    const double West=Terrain->GetNumberField(TEXT("west_m")),North=Terrain->GetNumberField(TEXT("north_m")),DX=(Terrain->GetNumberField(TEXT("east_m"))-West)/(W-1),DY=(North-Terrain->GetNumberField(TEXT("south_m")))/(H-1);
    for(const auto& V:Overrides){const auto& Pair=V->AsArray();const uint32 Index=uint32(Pair[0]->AsNumber());const double Z=Pair[1]->AsNumber();Applied.Add(Index);Applied.Add(Z);
        const FVector2D P(West+(Index%W)*DX,North-(Index/W)*DY);bool Supported=false;
        for(const auto& Region:Regions){if(FMath::Abs(Heights[Index]->AsNumber()-Region.Level)>.1000001||!Contains(Region.Outer,P))continue;
            if(!Region.Holes.ContainsByPredicate([&](const TArray<FVector2D>& Ring){return Contains(Ring,P);})){Supported=true;break;}}
        if(!Supported)return Fail(TEXT("override is outside mapped surface fill or crosses an island"));
    }
    if(Applied.Finish()!=(*Spec)->GetStringField(TEXT("overrides_binary_sha256")))return Fail(TEXT("override payload changed; prepare the scene again"));
    if(!Water->GetObjectField(TEXT("terrain_node_holes"))->GetArrayField(TEXT("runs")).IsEmpty())return Fail(TEXT("synthetic basin cannot retain an empty terrain cutout"));
    return true;
}
