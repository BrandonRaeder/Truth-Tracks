// Original MIT. Street furniture v1 (scene key street_furniture_v1, prepared by tools/prepare_street_furniture_v1.py):
// regionally styled signs, bins, bollards, racks + parked two-wheelers, hydrants, post boxes, meters, bus shelters,
// cabinets, planters, vending / newspaper boxes, drain / tree grates, tactile paving, shop fascia / blade signs, OSM street
// trees (CanopyV1 proxies, canopy_trees_v1 record layout) and region-typical overhead distribution lines.
// Items are instanced per mesh part (HISM, 7 custom floats: main rgb, trim rgb, atlas cell). Support codes: 0 = rendered
// terrain (resampled here), 1 = sidewalk top, 2 = asphalt top, 3 = building base (stored z). -TTNoStreetFurniture or env
// TT_STREET_FURNITURE=0 disables.
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Dom/JsonObject.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformMisc.h"
#include "TruthInlandWaterV4.h"
#include "TruthFacadesV1.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

void TruthRegisterRoadPaint(const AActor* Owner,UMaterialInstanceDynamic* Material);   // TruthRoadWear.cpp (Night parameter)

namespace {
bool AllowedPath(const FString& P) {
    return P.StartsWith(TEXT("/Game/StreetFurnitureV1/"))||P.StartsWith(TEXT("/Game/Vehicles/Shared/"))||P.StartsWith(TEXT("/Game/Vegetation/"));
}
double Num(const TArray<TSharedPtr<FJsonValue>>& A,int32 I,double D=0){return A.IsValidIndex(I)?A[I]->AsNumber():D;}
}

TArray<UActorComponent*> TruthBuildStreetFurniture(AActor* Owner,USceneComponent* Root,const TSharedPtr<FJsonObject>& Scene,
                                                   TFunctionRef<double(double,double)> Ground,UMaterialInterface* PlainBase) {
    TArray<UActorComponent*> Out;
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!Scene||!Scene->TryGetObjectField(TEXT("street_furniture_v1"),Spec)||FParse::Param(FCommandLine::Get(),TEXT("TTNoStreetFurniture"))||
       FPlatformMisc::GetEnvironmentVariable(TEXT("TT_STREET_FURNITURE"))==TEXT("0"))return Out;   // before/after comparisons
    const TSharedPtr<FJsonObject>* Meshes=nullptr;const TArray<TSharedPtr<FJsonValue>>* Items=nullptr;
    if(!(*Spec)->TryGetObjectField(TEXT("meshes"),Meshes)||!(*Spec)->TryGetArrayField(TEXT("items"),Items))return Out;
    struct FPart{UHierarchicalInstancedStaticMeshComponent* C=nullptr;FVector Offset=FVector::ZeroVector;TArray<FTransform> X;TArray<float> D;};
    TMap<FString,TArray<FPart>> Parts;TSet<FString> Missing;
    UMaterialInstanceDynamic* FaceNight=nullptr;
    auto NewHism=[&](UStaticMesh* Mesh,double CullM,bool Shadow) {
        auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);C->SetupAttachment(Root);C->SetMobility(EComponentMobility::Static);
        C->SetStaticMesh(Mesh);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCastShadow(Shadow);C->SetCanEverAffectNavigation(false);
        C->InstanceStartCullDistance=0;C->InstanceEndCullDistance=int32(CullM*100);C->bAutoRebuildTreeOnInstanceChanges=false;
        C->SetNumCustomDataFloats(7);
        for(int32 S=0;S<Mesh->GetStaticMaterials().Num();++S) {   // sign faces: one shared dynamic instance whose Night the sun drives
            UMaterialInterface* M=Mesh->GetMaterial(S);
            if(M&&M->GetName()==TEXT("MI_SF_Face")){if(!FaceNight){FaceNight=UMaterialInstanceDynamic::Create(M,Owner);TruthRegisterRoadPaint(Owner,FaceNight);}C->SetMaterial(S,FaceNight);}
        }
        C->RegisterComponent();Out.Add(C);return C;
    };
    auto Resolve=[&](const FString& Name)->TArray<FPart>* {
        if(auto* Found=Parts.Find(Name))return Found;
        TArray<FPart>& List=Parts.Add(Name);
        const TSharedPtr<FJsonObject>* Rec=nullptr;
        if(!(*Meshes)->TryGetObjectField(Name,Rec)){Missing.Add(Name);return &List;}
        double Cull=300;(*Rec)->TryGetNumberField(TEXT("cull_m"),Cull);bool Shadow=true;(*Rec)->TryGetBoolField(TEXT("shadow"),Shadow);
        const TArray<TSharedPtr<FJsonValue>>* Ps=nullptr;if(!(*Rec)->TryGetArrayField(TEXT("parts"),Ps))return &List;
        for(const auto& PV:*Ps) {
            const auto& A=PV->AsArray();if(A.IsEmpty())continue;const FString Path=A[0]->AsString();
            if(!AllowedPath(Path)){Missing.Add(Path);continue;}
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,*Path);if(!Mesh){Missing.Add(Path);continue;}
            FPart P;P.C=NewHism(Mesh,Cull,Shadow);P.Offset=FVector(Num(A,1)*100,-Num(A,2)*100,Num(A,3)*100);List.Add(P);
        }
        return &List;
    };
    int32 Placed=0,Submerged=0;
    TMap<int32,FVector> PoleTop;TMap<int32,FVector> PoleAcross;
    for(const auto& V:*Items) {
        const auto O=V->AsObject();if(!O)continue;
        const auto& XY=O->GetArrayField(TEXT("xy"));const auto& S=O->GetArrayField(TEXT("s"));const auto& Cc=O->GetArrayField(TEXT("c"));
        const double X=Num(XY,0)*100,Y=-Num(XY,1)*100;
        int32 Sup=int32(O->GetNumberField(TEXT("sup")));double Z=O->GetNumberField(TEXT("z"))*100;
        if(Sup==0){Z=Ground(X,Y);if(truthinland4::Submerged(X,Y,Z)){++Submerged;continue;}}
        double Dz=0;O->TryGetNumberField(TEXT("dz"),Dz);
        const FQuat Rot=FRotator(0,-FMath::RadiansToDegrees(O->GetNumberField(TEXT("yaw"))),0).Quaternion();
        const FVector Scale(Num(S,0,1),Num(S,1,1),Num(S,2,1));const FVector Pivot(X,Y,Z+Dz*100);
        float Data[7];for(int32 I=0;I<6;++I)Data[I]=float(Num(Cc,I,.5));Data[6]=float(O->GetNumberField(TEXT("f")));
        {const FString SignMesh=O->GetStringField(TEXT("mesh"));if(SignMesh==TEXT("fascia")||SignMesh==TEXT("blade_sign"))Data[6]=truthfacadesv1::SignCell(Scene,O,Data[6]);}   // facades v2 shop words
        TArray<FPart>* List=Resolve(O->GetStringField(TEXT("mesh")));
        for(FPart& P:*List){P.X.Emplace(Rot,Pivot+Rot.RotateVector(P.Offset),Scale);P.D.Append(Data,7);}
        if(!List->IsEmpty())++Placed;
        FString Kind;O->TryGetStringField(TEXT("kind"),Kind);
        if(Kind==TEXT("utility_pole")){PoleTop.Add(PoleTop.Num(),Pivot+FVector(0,0,Scale.Z*100));PoleAcross.Add(PoleAcross.Num(),Rot.RotateVector(FVector(0,1,0)));}
    }
    for(auto& KV:Parts)for(FPart& P:KV.Value) {
        if(P.X.IsEmpty())continue;
        P.C->AddInstances(P.X,false,false,false);
        static_cast<UInstancedStaticMeshComponent*>(P.C)->SetCustomData(0,P.X.Num()-1,P.D,false);
        P.C->bAutoRebuildTreeOnInstanceChanges=true;P.C->BuildTreeIfOutdated(false,true);
    }
    // ---- overhead lines: crossarm / transformer on each pole, sagging cables between poles, service drops
    int32 Wires=0;
    const TSharedPtr<FJsonObject>* Overhead=nullptr;
    if((*Spec)->TryGetObjectField(TEXT("overhead"),Overhead)&&PlainBase) {
        const auto& Poles=(*Overhead)->GetArrayField(TEXT("poles"));
        auto* Cylinder=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
        TArray<FVector> Top;TArray<FVector> Across;TArray<FVector> Along;
        TArray<FTransform> ArmX,TrX;TArray<float> ArmD,TrD;
        for(const auto& PV:Poles) {
            const auto P=PV->AsObject();const auto& XY=P->GetArrayField(TEXT("xy"));const auto& T=P->GetArrayField(TEXT("t"));const auto& N=P->GetArrayField(TEXT("n"));
            const double X=Num(XY,0)*100,Y=-Num(XY,1)*100;double Z=P->GetNumberField(TEXT("z"))*100;
            if(int32(P->GetNumberField(TEXT("sup")))==0)Z=Ground(X,Y);
            const FVector Base(X,Y,Z),Dir(Num(T,0),-Num(T,1),0),Nrm(Num(N,0),-Num(N,1),0);
            Top.Add(Base+FVector(0,0,P->GetNumberField(TEXT("h"))*100));Across.Add(Nrm.GetSafeNormal());Along.Add(Dir.GetSafeNormal());
            const FQuat R=FRotator(0,FMath::RadiansToDegrees(FMath::Atan2(Dir.Y,Dir.X)),0).Quaternion();
            ArmX.Emplace(R,Top.Last()-FVector(0,0,45),FVector(1));const float AD[7]={.2f,.2f,.19f,.3f,.3f,.3f,0};ArmD.Append(AD,7);
            bool Tr=false;P->TryGetBoolField(TEXT("transformer"),Tr);
            if(Tr){TrX.Emplace(R,Top.Last()-FVector(0,0,260)-Nrm.GetSafeNormal()*38,FVector(1));TrD.Append(AD,7);}
        }
        auto AddGroup=[&](const TCHAR* Name,TArray<FTransform>& X,TArray<float>& D){
            if(X.IsEmpty())return;TArray<FPart>* L=Resolve(Name);
            for(FPart& P:*L){P.C->AddInstances(X,false,false,false);static_cast<UInstancedStaticMeshComponent*>(P.C)->SetCustomData(0,X.Num()-1,D,false);P.C->BuildTreeIfOutdated(false,true);}
        };
        AddGroup(TEXT("crossarm"),ArmX,ArmD);AddGroup(TEXT("transformer"),TrX,TrD);
        if(Cylinder) {
            auto* WireMat=UMaterialInstanceDynamic::Create(PlainBase,Owner);WireMat->SetVectorParameterValue(TEXT("BaseColor"),FLinearColor(.012f,.012f,.013f));
            auto* W=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);W->SetupAttachment(Root);W->SetMobility(EComponentMobility::Static);
            W->SetStaticMesh(Cylinder);W->SetMaterial(0,WireMat);W->SetCollisionEnabled(ECollisionEnabled::NoCollision);W->SetCastShadow(true);
            W->InstanceEndCullDistance=90000;W->bAutoRebuildTreeOnInstanceChanges=false;W->ComponentTags.Add(TEXT("tt_label:overhead_wire"));W->RegisterComponent();Out.Add(W);
            const FVector Size=Cylinder->GetBounds().BoxExtent*2;TArray<FTransform> WX;
            auto Seg=[&](const FVector& A,const FVector& B,double Diam){const FVector D=B-A;if(D.IsNearlyZero())return;
                WX.Emplace(FQuat::FindBetweenNormals(FVector::UpVector,D.GetSafeNormal()),(A+B)*.5,FVector(Diam/Size.X,Diam/Size.Y,D.Size()/Size.Z));};
            auto Cable=[&](const FVector& A,const FVector& B,double Sag,double Diam){
                const int32 Steps=FMath::Clamp(FMath::CeilToInt((B-A).Size()/150),6,40);
                for(int32 I=0;I<Steps;++I){const double T0=double(I)/Steps,T1=double(I+1)/Steps;
                    Seg(FMath::Lerp(A,B,T0)-FVector(0,0,4*Sag*T0*(1-T0)),FMath::Lerp(A,B,T1)-FVector(0,0,4*Sag*T1*(1-T1)),Diam);}
                ++Wires;};
            int32 Telecom=2;const TSharedPtr<FJsonObject>* Cab=nullptr;
            if((*Overhead)->TryGetObjectField(TEXT("cables"),Cab))(*Cab)->TryGetNumberField(TEXT("telecom"),Telecom);
            for(const auto& SV:(*Overhead)->GetArrayField(TEXT("spans"))) {
                const auto Sp=SV->AsObject();const int32 A=int32(Sp->GetNumberField(TEXT("a"))),B=int32(Sp->GetNumberField(TEXT("b")));
                if(!Top.IsValidIndex(A)||!Top.IsValidIndex(B))continue;
                const double Sag=Sp->GetNumberField(TEXT("sag_m"))*100;
                for(int32 K=-1;K<=1;++K)Cable(Top[A]-FVector(0,0,26)+Across[A]*80*K,Top[B]-FVector(0,0,26)+Across[B]*80*K,Sag,1.6);
                for(int32 K=0;K<Telecom;++K){const double H=Top[A].Z-Top[A].Z+(560+K*28);
                    const FVector Ta(Top[A].X,Top[A].Y,0),Tb(Top[B].X,Top[B].Y,0);
                    const double Za=Top[A].Z-(Top[A].Z-Ground(Top[A].X,Top[A].Y))+H,Zb=Top[B].Z-(Top[B].Z-Ground(Top[B].X,Top[B].Y))+H;
                    Cable(Ta+FVector(0,0,Za)+Across[A]*22,Tb+FVector(0,0,Zb)+Across[B]*22,Sag*1.3,K==0?3.2:2.2);}
            }
            for(const auto& DV:(*Overhead)->GetArrayField(TEXT("drops"))) {
                const auto D=DV->AsObject();const int32 P=int32(D->GetNumberField(TEXT("pole")));if(!Top.IsValidIndex(P))continue;
                const auto& XY=D->GetArrayField(TEXT("xy"));const FVector B(Num(XY,0)*100,-Num(XY,1)*100,D->GetNumberField(TEXT("z"))*100);
                const FVector A(Top[P].X,Top[P].Y,Ground(Top[P].X,Top[P].Y)+600);
                Cable(A,B,35,1.4);
            }
            W->AddInstances(WX,false,false,false);W->bAutoRebuildTreeOnInstanceChanges=true;W->BuildTreeIfOutdated(false,true);
        }
    }
    // ---- OSM street trees (same record layout and shading convention as TruthCanopyTrees.cpp)
    int32 Trees=0;
    const TSharedPtr<FJsonObject>* StreetTrees=nullptr;const TArray<TSharedPtr<FJsonValue>>* Groups=nullptr;
    if((*Spec)->TryGetObjectField(TEXT("street_trees"),StreetTrees)&&(*StreetTrees)->TryGetArrayField(TEXT("groups"),Groups)) {
        FLinearColor Tint(1,1,1,1);bool HasTint=false;const TArray<TSharedPtr<FJsonValue>>* TA=nullptr;
        if((*StreetTrees)->TryGetArrayField(TEXT("leaf_tint"),TA)&&TA->Num()==3){Tint=FLinearColor((*TA)[0]->AsNumber(),(*TA)[1]->AsNumber(),(*TA)[2]->AsNumber(),1);HasTint=true;}
        double Lai=0;if((*StreetTrees)->TryGetNumberField(TEXT("leaf_area_index"),Lai))Tint.A=FMath::Clamp(Lai,0.,8.);
        for(const auto& GV:*Groups) {
            const auto G=GV->AsObject();FString MeshPath,File,Hash;
            if(!G||!G->TryGetStringField(TEXT("mesh"),MeshPath)||!G->TryGetStringField(TEXT("file"),File)||!G->TryGetStringField(TEXT("sha256"),Hash)||
               !AllowedPath(MeshPath)||!FPaths::IsRelative(File)||File.Contains(TEXT("..")))continue;
            auto* Mesh=LoadObject<UStaticMesh>(nullptr,*MeshPath);if(!Mesh){Missing.Add(MeshPath);continue;}
            TArray<uint8> Bytes;const FString Path=FPaths::ProjectDir()/File;
            if(IFileManager::Get().FileSize(*Path)>64ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||Bytes.Num()%(4*11))continue;
            uint8 Digest[SHA256_DIGEST_LENGTH];
            if(!SHA256(Bytes.GetData(),Bytes.Num(),Digest)||BytesToHex(Digest,SHA256_DIGEST_LENGTH).ToLower()!=Hash.ToLower()){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_STREET_TREES_HASH_MISMATCH %s"),*File);continue;}
            const FBoxSphereBounds B=Mesh->GetBounds();
            const double NativeH=FMath::Max(1.,B.BoxExtent.Z*2),NativeD=FMath::Max(1.,2*FMath::Max(B.BoxExtent.X,B.BoxExtent.Y)),MinZ=B.Origin.Z-B.BoxExtent.Z;
            auto* C=NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);C->SetStaticMesh(Mesh);C->SetMobility(EComponentMobility::Static);
            C->SetupAttachment(Root);C->SetCollisionEnabled(ECollisionEnabled::NoCollision);C->SetCastShadow(true);
            C->SetWorldPositionOffsetDisableDistance(12000);C->bAutoRebuildTreeOnInstanceChanges=false;C->SetNumCustomDataFloats(8);C->RegisterComponent();Out.Add(C);
            const float* F=reinterpret_cast<const float*>(Bytes.GetData());const int32 Count=Bytes.Num()/(4*11);
            TArray<FTransform> X;TArray<float> D;
            for(int32 I=0;I<Count;++I) {
                const float* R=F+11*I;const double Xc=R[0]*100.,Yc=-R[1]*100.,HeightCm=FMath::Clamp(double(R[4]),1.,40.)*100.;
                const double Sc=HeightCm/NativeH,Width=FMath::Clamp(double(R[5])*100./(NativeD*Sc),.45,2.2);
                const double G0=Ground(Xc,Yc);if(truthinland4::Submerged(Xc,Yc,G0))continue;
                const FVector L(Xc,Yc,G0-5-MinZ*Sc);
                X.Emplace(FRotator(0,R[3],0),L,FVector(Sc*Width,Sc*Width,Sc));
                D.Append({R[6],float(HeightCm),float(L.Z+MinZ*Sc),FMath::Clamp(R[7],.4f,1.2f),FMath::Clamp(R[8],.02f,8.f),FMath::Clamp(R[9],.02f,8.f),FMath::Clamp(R[10],.02f,8.f),0.f});
            }
            if(!X.IsEmpty()){C->AddInstances(X,false,false,false);static_cast<UInstancedStaticMeshComponent*>(C)->SetCustomData(0,X.Num()-1,D,false);Trees+=X.Num();}
            if(HasTint)for(int32 S=0;S<Mesh->GetStaticMaterials().Num();++S) {
                UMaterialInterface* M=C->GetMaterial(S);FLinearColor Cur;if(!M||!M->GetVectorParameterValue(FMaterialParameterInfo(TEXT("Tint")),Cur))continue;
                const FString Nm=M->GetName().ToLower();if(Nm.Contains(TEXT("bark"))||Nm.Contains(TEXT("trunk")))continue;
                auto* Dyn=UMaterialInstanceDynamic::Create(M,Owner);Dyn->SetVectorParameterValue(TEXT("Tint"),FLinearColor(Cur.R*Tint.R,Cur.G*Tint.G,Cur.B*Tint.B,Tint.A));C->SetMaterial(S,Dyn);
            }
            C->bAutoRebuildTreeOnInstanceChanges=true;C->BuildTreeIfOutdated(false,true);
        }
    }
    for(const FString& M:Missing)UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_STREET_FURNITURE_MISSING %s"),*M);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_STREET_FURNITURE items=%d submerged_skipped=%d components=%d wires=%d street_trees=%d missing=%d"),
           Placed,Submerged,Out.Num(),Wires,Trees,Missing.Num());
    return Out;
}
