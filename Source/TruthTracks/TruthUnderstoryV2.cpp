// Original MIT. Understory v2 (tools/prepare_understory_v2.py, scene key understory_v2): camera-streamed forest understory.
// A 1 m density raster (R ferns, G shrubs, B saplings, A forbs; plants / m2 = 2.55 (v/255)^2) is turned into plants around the camera:
// every 1 m cell draws a Poisson-like count per form from deterministic cell hashes (stable wherever the camera is), full
// density within near_m, larger forms thinned with distance to far_m, forbs near only; Nanite HISM per mesh, instance cap.
// Saplings pick conifer / broadleaf forms by the forest floor v1 needle share. Nurse-log seedlings are fixed instances.
// Shrub wind (custom data 0 phase, 1 height cm, 2 anchor cm) through ShrubMaterials. -TTUnderstoryV2Off disables.
// Forest floor v3: optional second raster `ground` (R moss cushions, G lichen mats, same code), near the camera only.
#include "TruthSimulation.h"
#include "TruthOpaqueVegV3.h"
#include "TruthSeasons.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "Serialization/JsonSerializer.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

struct FUnderstoryV2State {
    struct FVariant {int32 Group=0;float HMin=.5f,HMax=1.f,Weight=1.f,NativeH=1.f;};
    TArray<TArray<FVariant>> Forms;                 // 0 fern, 1 shrub, 2 sapling conifer, 3 sapling broadleaf, 4 forb, 5 moss cushion, 6 lichen mat
    TArray<UHierarchicalInstancedStaticMeshComponent*> Groups;TArray<float> GroupNativeH;
    TArray<FColor> Density;int32 W=0,H=0;double West=0,East=0,South=0,North=0;
    TArray<FColor> Ground;int32 GW=0,GH=0;
    TArray<uint8> Needle,Cover;int32 NW=0,NH=0;
    double NearM=45,FarM=110;int32 MaxInstances=60000;float ForbSeason=1,FernSeason=1,FernDensity=1,ShrubDensity=1;
    FIntPoint Selection=FIntPoint(MAX_int32,MAX_int32);int32 Active=0,FixedCount=0;
    TArray<int32> FormCounts;
    struct FFixed {int32 Group;FTransform T;float C0,C1,C2;};TArray<FFixed> Fixed;   // nurse-log seedlings, re-added on every rebuild
};

namespace {
bool HashedFile(const TSharedPtr<FJsonObject>& Spec,TArray<uint8>& Bytes) {
    FString Rel,Expected;if(!Spec||!Spec->TryGetStringField(TEXT("file"),Rel)||!Spec->TryGetStringField(TEXT("sha256"),Expected)||!FPaths::IsRelative(Rel))return false;
    const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()),Path=FPaths::ConvertRelativePathToFull(Root/Rel);
    const int64 Size=IFileManager::Get().FileSize(*Path);uint8 Hash[SHA256_DIGEST_LENGTH];
    return FPaths::IsUnderDirectory(Path,Root)&&Size>0&&Size<=64ll*1024*1024&&FFileHelper::LoadFileToArray(Bytes,*Path)&&
        SHA256(Bytes.GetData(),Bytes.Num(),Hash)&&BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()==Expected.ToLower();
}
bool Decode(const TArray<uint8>& Bytes,TArray<FColor>& Pixels,int32& W,int32& H) {
    FImage Image,BGRA;if(!FImageUtils::DecompressImage(Bytes.GetData(),Bytes.Num(),Image))return false;
    Image.CopyTo(BGRA,ERawImageFormat::BGRA8,Image.GammaSpace);W=BGRA.SizeX;H=BGRA.SizeY;Pixels=TArray<FColor>(BGRA.AsBGRA8());return W>1&&H>1;   // raw codes: no sRGB->linear conversion
}
inline uint32 Mix(int32 X,int32 Y,uint32 S) {uint32 H=uint32(X)*1597334677u^uint32(Y)*3812015801u^S*2246822519u;H^=H>>15;H*=2246822519u;H^=H>>13;H*=3266489917u;H^=H>>16;return H;}
inline double U01(int32 X,int32 Y,uint32 S){return (Mix(X,Y,S)&0xffffff)/16777216.;}
}

bool ATruthSimulation::BuildUnderstoryV2() {
    UnderstoryV2.Reset();
    const TSharedPtr<FJsonObject>* Key=nullptr;
    if(FParse::Param(FCommandLine::Get(),TEXT("TTUnderstoryV2Off"))||FPlatformMisc::GetEnvironmentVariable(TEXT("TT_UNDERSTORY_V2"))==TEXT("0")||
       !LoadedScene->TryGetObjectField(TEXT("understory_v2"),Key))return true;
    auto Invalid=[](const TCHAR* Why){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_UNDERSTORY_V2_INVALID %s"),Why);return false;};
    auto S=MakeShared<FUnderstoryV2State>();TArray<uint8> Bytes;
    const TSharedPtr<FJsonObject>* Dens=nullptr;const TSharedPtr<FJsonObject>* Ext=nullptr;const TSharedPtr<FJsonObject>* Forms=nullptr;
    if(!(*Key)->TryGetObjectField(TEXT("density"),Dens)||!(*Key)->TryGetObjectField(TEXT("extent_m"),Ext)||!(*Key)->TryGetObjectField(TEXT("forms"),Forms))return Invalid(TEXT("key"));
    if(!HashedFile(*Dens,Bytes)||!Decode(Bytes,S->Density,S->W,S->H))return Invalid(TEXT("density raster"));
    S->West=(*Ext)->GetNumberField(TEXT("west_m"));S->East=(*Ext)->GetNumberField(TEXT("east_m"));S->South=(*Ext)->GetNumberField(TEXT("south_m"));S->North=(*Ext)->GetNumberField(TEXT("north_m"));
    if(!(S->East>S->West&&S->North>S->South))return Invalid(TEXT("extent"));
    {const TSharedPtr<FJsonObject>* FF=nullptr;const TSharedPtr<FJsonObject>* Mask=nullptr;TArray<FColor> P;
     if(LoadedScene->TryGetObjectField(TEXT("forest_floor_v1"),FF)&&(*FF)->TryGetObjectField(TEXT("mask"),Mask)&&HashedFile(*Mask,Bytes)&&Decode(Bytes,P,S->NW,S->NH)){
        S->Needle.SetNumUninitialized(P.Num());S->Cover.SetNumUninitialized(P.Num());for(int32 I=0;I<P.Num();++I){S->Needle[I]=P[I].R;S->Cover[I]=P[I].B;}}}
    {const TSharedPtr<FJsonObject>* GroundSpec=nullptr;
     if((*Key)->TryGetObjectField(TEXT("ground"),GroundSpec)&&!(HashedFile(*GroundSpec,Bytes)&&Decode(Bytes,S->Ground,S->GW,S->GH))){S->Ground.Reset();
        UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_UNDERSTORY_V2_GROUND_INVALID"));}}
    (*Key)->TryGetNumberField(TEXT("near_m"),S->NearM);(*Key)->TryGetNumberField(TEXT("far_m"),S->FarM);(*Key)->TryGetNumberField(TEXT("max_instances"),S->MaxInstances);
    S->NearM=FMath::Clamp(S->NearM,10.,120.);S->FarM=FMath::Clamp(S->FarM,S->NearM,250.);S->MaxInstances=FMath::Clamp(S->MaxInstances,1000,150000);
    // seasonal forbs: full in the growing season, ~15 % in winter (day of year from the render date)
    {const TSharedPtr<FJsonObject>* Season=nullptr;bool Seasonal=false;double Peak=196;
     if((*Key)->TryGetObjectField(TEXT("season"),Season)){(*Season)->TryGetBoolField(TEXT("seasonal_forbs"),Seasonal);(*Season)->TryGetNumberField(TEXT("peak_doy"),Peak);}
     if(Seasonal)S->ForbSeason=float(.15+.85*FMath::Clamp(.5+.75*FMath::Cos(2*PI*(EnvironmentUtc.GetDayOfYear()-Peak)/365.),0.,1.));
     if(truthseasons::Active()){S->ForbSeason=truthseasons::Factor(TEXT("forb"),EnvironmentUtc);S->FernSeason=truthseasons::Factor(TEXT("fern"),EnvironmentUtc);
        // seasons v1: dying fronds brown in the fern material (SnFern); only ~55 % of deciduous ferns collapse out of sight
        S->FernDensity=1.f-.55f*(1.f-truthseasons::FernEvergreenShare())*FMath::Clamp((.95f-S->FernSeason)/.75f,0.f,1.f);
        // leafless season: most deciduous shrubs read as bare twigs, not as leaf masses (opaque cut leaves cannot drop clump by clump)
        S->ShrubDensity=.35f+.65f*truthseasons::BroadleafLeafPresence(EnvironmentUtc);}}   // seasons v1 climate model
    TMap<FString,int32> GroupOf;
    auto GroupFor=[&](const FString& Path,int32 FormIndex)->int32 {
        if(const int32* G=GroupOf.Find(Path))return *G;
        UStaticMesh* Mesh=LoadObject<UStaticMesh>(nullptr,*Path);
        if(!Mesh){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_UNDERSTORY_V2_MESH_MISSING %s"),*Path);GroupOf.Add(Path,-1);return -1;}
        UStaticMesh* Render=TruthOpaqueVegV3::RenderMesh(LoadedScene,Mesh);
        auto* G=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);G->SetStaticMesh(Render);
        for(int32 M=0;M<Render->GetStaticMaterials().Num();++M)if(auto* Mat=UMaterialInstanceDynamic::Create(Render->GetMaterial(M),this)){G->SetMaterial(M,Mat);ShrubMaterials.Add(Mat);}
        // v1.1: understory saplings take the canopy trees' imagery-calibrated leaf tint (canopy_trees_v1.leaf_tint) on
        // foliage slots that expose "Tint", so young firs no longer read lighter than the canopy firs around them
        if(Path.Contains(TEXT("sapling"))) {
            const TSharedPtr<FJsonObject>* Canopy=nullptr;const TArray<TSharedPtr<FJsonValue>>* LT=nullptr;
            if(LoadedScene->TryGetObjectField(TEXT("canopy_trees_v1"),Canopy)&&(*Canopy)->TryGetArrayField(TEXT("leaf_tint"),LT)&&LT->Num()==3)
                for(int32 M=0;M<Render->GetStaticMaterials().Num();++M)if(auto* Mat=Cast<UMaterialInstanceDynamic>(G->GetMaterial(M))) {
                    FLinearColor Cur;const FString N=Mat->GetName().ToLower();
                    if(N.Contains(TEXT("bark"))||N.Contains(TEXT("trunk"))||!Mat->GetVectorParameterValue(FMaterialParameterInfo(TEXT("Tint")),Cur))continue;
                    Mat->SetVectorParameterValue(TEXT("Tint"),FLinearColor(Cur.R*(*LT)[0]->AsNumber(),Cur.G*(*LT)[1]->AsNumber(),Cur.B*(*LT)[2]->AsNumber(),Cur.A));
                }
        }
        G->SetMobility(EComponentMobility::Movable);G->SetupAttachment(RootComponent);G->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        G->NumCustomDataFloats=3;G->bAutoRebuildTreeOnInstanceChanges=false;G->SetBoundsScale(1.1f);
        const float EndM=FormIndex==4?float(S->NearM+5):float(S->FarM+20);G->SetCullDistances(int32(EndM*70),int32(EndM*100));
        G->RegisterComponent();SceneComponents.Add(G);
        const int32 Index=S->Groups.Add(G);S->GroupNativeH.Add(FMath::Max(.02f,float(Mesh->GetBounds().BoxExtent.Z*.02)));GroupOf.Add(Path,Index);return Index;
    };
    const TCHAR* Names[]={TEXT("fern"),TEXT("shrub"),TEXT("sapling_conifer"),TEXT("sapling_broadleaf"),TEXT("forb"),TEXT("moss"),TEXT("lichen")};
    S->Forms.SetNum(7);S->FormCounts.Init(0,8);
    for(int32 F=0;F<7;++F) {
        const TArray<TSharedPtr<FJsonValue>>* List=nullptr;if(!(*Forms)->TryGetArrayField(Names[F],List))continue;
        for(const auto& V:*List) {
            const auto O=V->AsObject();if(!O)continue;FString Mesh;if(!O->TryGetStringField(TEXT("mesh"),Mesh))continue;
            const int32 G=GroupFor(Mesh,F>=5?4:F);if(G<0)continue;   // ground-layer forms cull like forbs (near only)
            FUnderstoryV2State::FVariant Var;Var.Group=G;Var.NativeH=S->GroupNativeH[G];
            double A=.5,B=1,Wt=1;O->TryGetNumberField(TEXT("h_min"),A);O->TryGetNumberField(TEXT("h_max"),B);O->TryGetNumberField(TEXT("w"),Wt);
            Var.HMin=float(FMath::Clamp(A,.05,6.));Var.HMax=float(FMath::Clamp(B,Var.HMin,6.));Var.Weight=float(FMath::Max(Wt,.01));S->Forms[F].Add(Var);
        }
    }
    // nurse-log seedlings: fixed, placed once on the log tops
    {const TArray<TSharedPtr<FJsonValue>>* Meshes=nullptr;const TArray<TSharedPtr<FJsonValue>>* Nurse=nullptr;TArray<int32> NG;
     if((*Key)->TryGetArrayField(TEXT("nurse_meshes"),Meshes)&&(*Key)->TryGetArrayField(TEXT("nurse"),Nurse)) {
        for(const auto& M:*Meshes)NG.Add(GroupFor(M->AsString(),1));
        S->FixedCount=0;
        for(const auto& R:*Nurse){const auto& A=R->AsArray();if(A.Num()!=6)continue;const int32 MI=int32(A[0]->AsNumber());if(!NG.IsValidIndex(MI)||NG[MI]<0)continue;
            const int32 G=NG[MI];const double Scale=A[4]->AsNumber()/S->GroupNativeH[G];
            const FVector P(A[1]->AsNumber()*100,-A[2]->AsNumber()*100,A[3]->AsNumber()*100-2);
            S->Fixed.Add({G,FTransform(FRotator(0,A[5]->AsNumber(),0),P,FVector(Scale)),float(FMath::Frac(A[1]->AsNumber()*.37+A[2]->AsNumber()*.11)),float(A[4]->AsNumber()*100),float(P.Z)});++S->FixedCount;}}}
    UnderstoryV2=S;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_UNDERSTORY_V2_READY groups=%d forms=%d/%d/%d/%d/%d ground=%d/%d nurse=%d near=%.0f far=%.0f cap=%d forb_season=%.2f fern_season=%.2f fern_density=%.2f shrub_density=%.2f"),S->Groups.Num(),
        S->Forms[0].Num(),S->Forms[1].Num(),S->Forms[2].Num(),S->Forms[3].Num(),S->Forms[4].Num(),S->Ground.IsEmpty()?0:S->Forms[5].Num(),S->Ground.IsEmpty()?0:S->Forms[6].Num(),S->FixedCount,S->NearM,S->FarM,S->MaxInstances,S->ForbSeason,S->FernSeason,S->FernDensity,S->ShrubDensity);
    UpdateUnderstoryV2();
    return true;
}

void ATruthSimulation::UpdateUnderstoryV2() {
    if(!UnderstoryV2.IsValid()||!OverviewCamera)return;
    auto& S=*UnderstoryV2;
    const FVector C=OverviewCamera->GetActorLocation();const FIntPoint Sel(FMath::RoundToInt(C.X/400),FMath::RoundToInt(-C.Y/400));
    if(Sel==S.Selection)return;
    const double Started=FPlatformTime::Seconds();S.Selection=Sel;
    // Forest floor v3: software Lumen resolves crowns as near-opaque occluders, so the sky light that real canopies pass
    // (leaf transmission, sub-resolution gaps and light scattered between crowns) is missing on the floor. Leak 25 % of the
    // sky light x the crown cover at the camera (forest_floor_v1 B), fading out by 30 m above the ground (aerial views
    // see the crowns from above and are unchanged). -TTNoCanopyLeak / TT_CANOPY_LEAK=0 disables.
    if(!S.Cover.IsEmpty()&&!FParse::Param(FCommandLine::Get(),TEXT("TTNoCanopyLeak"))&&FPlatformMisc::GetEnvironmentVariable(TEXT("TT_CANOPY_LEAK"))!=TEXT("0")) {
        const double E=C.X*.01,N=-C.Y*.01;
        const int32 NX=FMath::Clamp(int32((E-S.West)/(S.East-S.West)*S.NW),0,S.NW-1),NY=FMath::Clamp(int32((S.North-N)/(S.North-S.South)*S.NH),0,S.NH-1);
        const double G=RenderedTerrainHeight(C.X,C.Y);const double AboveM=FMath::IsFinite(G)?(C.Z-G)*.01:1e3;
        // crown cover averaged over a 30 m disc around the camera (one leak value lights the whole frame: a single cell
        // made the view brighten / darken stepwise while flying across gaps)
        const double CellE=(S.East-S.West)/S.NW,CellN=(S.North-S.South)/S.NH;const int32 RX=FMath::Max(0,int32(30./CellE)),RY=FMath::Max(0,int32(30./CellN));
        double Sum=0;int32 Count=0;
        for(int32 Y=FMath::Max(0,NY-RY);Y<=FMath::Min(S.NH-1,NY+RY);++Y)for(int32 X=FMath::Max(0,NX-RX);X<=FMath::Min(S.NW-1,NX+RX);++X)
            if(FMath::Square((X-NX)*CellE)+FMath::Square((Y-NY)*CellN)<=900.){Sum+=S.Cover[Y*S.NW+X];++Count;}
        const float Leak=.25f*float(Count?Sum/Count:S.Cover[NY*S.NW+NX])/255.f*float(1.-FMath::SmoothStep(15.,30.,AboveM));
        auto& PP=OverviewCamera->GetCameraComponent()->PostProcessSettings;PP.bOverride_LumenSkylightLeaking=true;PP.LumenSkylightLeaking=Leak;
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_CANOPY_LEAK cover=%.2f above_m=%.1f leak=%.3f"),S.Cover[NY*S.NW+NX]/255.f,AboveM,Leak);
    }
    for(auto* G:S.Groups){G->bAutoRebuildTreeOnInstanceChanges=false;G->ClearInstances();}
    for(const auto& Fx:S.Fixed){auto* G=S.Groups[Fx.Group];const int32 I=G->AddInstance(Fx.T,true);
        G->SetCustomDataValue(I,0,Fx.C0,false);G->SetCustomDataValue(I,1,Fx.C1,false);G->SetCustomDataValue(I,2,Fx.C2,false);}
    const double CE=C.X*.01,CN=-C.Y*.01,Near=S.NearM,Far=S.FarM;int32 Added=0;S.FormCounts.Init(0,8);
    const int32 X0=FMath::FloorToInt(FMath::Max(CE-Far,S.West)),X1=FMath::CeilToInt(FMath::Min(CE+Far,S.East));
    const int32 Y0=FMath::FloorToInt(FMath::Max(CN-Far,S.South)),Y1=FMath::CeilToInt(FMath::Min(CN+Far,S.North));
    for(int32 Y=Y0;Y<Y1&&Added<S.MaxInstances;++Y)for(int32 X=X0;X<X1&&Added<S.MaxInstances;++X) {
        const double D=FMath::Sqrt(FMath::Square(X+.5-CE)+FMath::Square(Y+.5-CN));if(D>Far)continue;
        const int32 PX=FMath::Clamp(int32((X+.5-S.West)/(S.East-S.West)*S.W),0,S.W-1),PY=FMath::Clamp(int32((S.North-(Y+.5))/(S.North-S.South)*S.H),0,S.H-1);
        const FColor& V=S.Density[PY*S.W+PX];
        FColor GV(0,0,0,0);
        if(!S.Ground.IsEmpty()&&D<=Near){const int32 GX=FMath::Clamp(int32((X+.5-S.West)/(S.East-S.West)*S.GW),0,S.GW-1),GY=FMath::Clamp(int32((S.North-(Y+.5))/(S.North-S.South)*S.GH),0,S.GH-1);
            GV=S.Ground[GY*S.GW+GX];}
        if(V.R==0&&V.G==0&&V.B==0&&V.A==0&&GV.R==0&&GV.G==0)continue;
        auto Dec=[](uint8 C){const double U=C/255.;return 2.55*U*U;};   // sqrt code (tools/prepare_understory_v2.py)
        const double Lambda[6]={Dec(V.R)*S.FernDensity,Dec(V.G)*S.ShrubDensity,Dec(V.B),Dec(V.A)*S.ForbSeason,Dec(GV.R),Dec(GV.G)};
        for(int32 F=0;F<6;++F) {
            double L=Lambda[F];if(L<=0)continue;
            if(D>Near){if(F>=3)continue;L*=FMath::Pow(Near/D,F==2?1.2:1.6);}   // forbs / ground layer near only; saplings persist further
            const int32 N=FMath::Min(3,int32(L+U01(X,Y,101u+F)));
            for(int32 K=0;K<N;++K) {
                const uint32 Sd=1000u+F*16u+K;int32 FormIndex=F==3?4:F>=4?F+1:F;
                if(F==2&&!S.Needle.IsEmpty()){const int32 NX=FMath::Clamp(int32((X+.5-S.West)/(S.East-S.West)*S.NW),0,S.NW-1),NY=FMath::Clamp(int32((S.North-(Y+.5))/(S.North-S.South)*S.NH),0,S.NH-1);
                    FormIndex=U01(X,Y,Sd+7)<S.Needle[NY*S.NW+NX]/255.?2:3;}
                const auto& Vars=S.Forms[FormIndex];if(Vars.IsEmpty())continue;
                double Wsum=0;for(const auto& Va:Vars)Wsum+=Va.Weight;double Pick=U01(X,Y,Sd+3)*Wsum;int32 VI=0;
                for(;VI<Vars.Num()-1;++VI){Pick-=Vars[VI].Weight;if(Pick<=0)break;}
                const auto& Va=Vars[VI];
                const double E=X+U01(X,Y,Sd+1),No=Y+U01(X,Y,Sd+2);
                const double Hm=FMath::Lerp(Va.HMin,Va.HMax,FMath::Pow(U01(X,Y,Sd+4),1.3));const double Scale=Hm/Va.NativeH;
                const double Ground=RenderedTerrainHeight(E*100,-No*100);if(!FMath::IsFinite(Ground))continue;
                const double Anchor=Ground-(FormIndex>=5?.8:FMath::Min(4.,Hm*100*.03));   // cushions / mats sit on the litter
                auto* G=S.Groups[Va.Group];
                const int32 I=G->AddInstance(FTransform(FRotator(0,U01(X,Y,Sd+5)*360,0),FVector(E*100,-No*100,Anchor),FVector(Scale)),true);
                G->SetCustomDataValue(I,0,float(U01(X,Y,Sd+6)),false);G->SetCustomDataValue(I,1,float(Hm*100),false);G->SetCustomDataValue(I,2,float(Anchor),false);
                ++Added;++S.FormCounts[FormIndex];
            }
        }
    }
    for(auto* G:S.Groups){G->bAutoRebuildTreeOnInstanceChanges=true;G->BuildTreeIfOutdated(false,true);G->MarkRenderStateDirty();}
    S.Active=Added;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_UNDERSTORY_V2_STREAM centre=%.0f,%.0f instances=%d fern=%d shrub=%d sapling=%d/%d forb=%d moss=%d lichen=%d nurse=%d cap=%d rebuild_ms=%.1f"),
        CE,CN,Added,S.FormCounts[0],S.FormCounts[1],S.FormCounts[2],S.FormCounts[3],S.FormCounts[4],S.FormCounts[5],S.FormCounts[6],S.FixedCount,S.MaxInstances,(FPlatformTime::Seconds()-Started)*1000);
}
