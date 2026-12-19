#include "TruthSimulation.h"
#include "TruthBuildingMaterialV2.h"
#include "TruthBuildingTypology.h"
#include "TruthWallAppearance.h"
#include "FacadeCore.h"
#include "TruthOpenStructures.h"
#include "TruthFacadesV1.h"
#include "TruthFloatingParts.h"
#include "ProceduralMeshComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/StaticMesh.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Crc.h"

void ATruthSimulation::AddFacadeModule(const FString& Kind,const FVector& Position,const FQuat& Rotation,const FVector& Scale) {
        auto& H=FacadeInstances.FindOrAdd(Kind);
        if(!H) {
            auto* Asset=LoadObject<UStaticMesh>(nullptr,*(TEXT("/Game/Buildings/Kit/SM_")+Kind));
            if(!Asset){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_FACADE_KIT_MISSING %s"),*Kind);return;}
            H=NewObject<UHierarchicalInstancedStaticMeshComponent>(this);H->SetupAttachment(RootComponent);H->SetStaticMesh(Asset);H->SetCollisionEnabled(ECollisionEnabled::NoCollision);H->bAutoRebuildTreeOnInstanceChanges=false;
            H->InstancingRandomSeed=FMath::Max(1,int32((FCrc::StrCrc32(*Kind)^uint32(Seed))&0x7fffffff));
            if(Kind==TEXT("RoomShell"))for(int32 Slot=0;Slot<H->GetNumMaterials();++Slot) {
                auto* Dynamic=UMaterialInstanceDynamic::Create(H->GetMaterial(Slot),this);
                H->SetMaterial(Slot,Dynamic);NightRoomMaterials.Add(Dynamic);
            }
            if(Kind==TEXT("VisionGlass")||Kind==TEXT("CurtainGlass")) {
                H->SetCastShadow(false);
                if(bVisualTest&&FParse::Param(FCommandLine::Get(),TEXT("TTGlassOpaque"))) {
                    auto* Diagnostic=UMaterialInstanceDynamic::Create(H->GetMaterial(0),this);Diagnostic->SetVectorParameterValue(TEXT("Transmittance"),FLinearColor::Black);H->SetMaterial(0,Diagnostic);
                }
            }
            if(Kind==TEXT("RoomOffice")||Kind==TEXT("RoomLiving")||Kind==TEXT("WindowBlind"))H->SetCullDistances(12000,16000);
            H->RegisterComponent();SceneComponents.Add(H);
        }
        H->AddInstance(FTransform(Rotation,Position,Scale),true);
}

bool ATruthSimulation::BuildFacadeWalls(const TSharedPtr<FJsonObject>& Object,const TArray<FVector>& Points,const TArray<double>& Heights,UProceduralMeshComponent* Mesh) {
    const TSharedPtr<FJsonObject>* Detail=nullptr;
    if(!Object->TryGetObjectField(TEXT("facade_detail"),Detail))return false;
    const auto F=*Detail;const auto& Edges=F->GetArrayField(TEXT("edges"));if(Edges.Num()!=Points.Num())return false;
    const bool PreparedWall=BuildingWallAppearance&&BuildingWallAppearance->Enabled();FString WallRole;FLinearColor WallAlbedo;
    if(PreparedWall&&!FTruthWallAppearance::Read(Object,WallRole,WallAlbedo)){bSurroundingsValid=false;return false;}
    auto* Surface=PreparedWall?BuildingWallAppearance->Material(WallRole):LoadObject<UMaterialInterface>(nullptr,*(TEXT("/Game/Buildings/Materials/M_")+F->GetStringField(TEXT("material"))));
    if(!Surface){UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_FACADE_KIT_MISSING"));return false;}
    FString BuildingId;if(Object->TryGetStringField(TEXT("id"),BuildingId))FacadeMeshes.Add(BuildingId,Mesh);
    TArray<FVector> V,N;TArray<FVector2D> UV;TArray<int32> Tri;TArray<FLinearColor> Colors;TArray<FProcMeshTangent> Tangents;
    auto Quad=[&](const FVector& A,const FVector& B,const FVector& C,const FVector& D,const FVector& Normal,const FVector& Along,double U0,double U1,double V0,double V1,double V2,double V3) {
        const int Start=V.Num();V.Append({A,B,C,D});for(int J=0;J<4;++J){N.Add(Normal);Tangents.Add(FProcMeshTangent(Along,false));}
        UV.Append({FVector2D(U0,V0),FVector2D(U1,V1),FVector2D(U1,V2),FVector2D(U0,V3)});Tri.Append({Start,Start+1,Start+2,Start,Start+2,Start+3});
    };
    truthstructures::FOpenSpec Open;truthstructures::ReadOpen(Object,Open); // building structures v1: roof slab on prepared posts
    truthstructures::FFloatSpec Float;truthstructures::ReadFloating(Object,Float); // floating homes: pontoon hull + deck
    const bool Canopy=F->GetStringField(TEXT("use"))==TEXT("canopy")||Open.bValid;const double SlabCm=Open.bValid?Open.SlabCm:8;
    truthtypology::FSpec Typology;truthtypology::Read(F,Typology); // opt-in typology_v1: reflective glazing above the ground floor
    truthfacadesv1::FSpec FacadesV1;const bool bFacadesV1=!Canopy&&!Float.bValid&&truthfacadesv1::Find(LoadedScene,BuildingId,Edges,FacadesV1); // facades v1
    const double FloorHeightM=F->HasField(TEXT("floor_height_m"))?F->GetNumberField(TEXT("floor_height_m")):3.2;
    for(int I=0;I<Points.Num();++I) {
        const FVector A=Points[I],B=Points[(I+1)%Points.Num()],Along=(B-A).GetSafeNormal(),Out(-Along.Y,Along.X,0);
        const auto Rotation=Along.Rotation().Quaternion();const double Length=(B-A).Size()/100;
        if(Canopy){
            const double HA=Heights[I],HB=Heights[(I+1)%Points.Num()];
            if(!Open.bValid){const double Ground=RenderedTerrainHeight(A.X,A.Y);AddFacadeModule(TEXT("Column"),FVector(A.X,A.Y,Ground-1),Rotation,FVector(1,1,(A.Z+HA-Ground+1)/100));}
            Quad(A+FVector(0,0,HA-SlabCm),B+FVector(0,0,HB-SlabCm),B+FVector(0,0,HB),A+FVector(0,0,HA),Out,Along,0,Length,0,0,-SlabCm/100,-SlabCm/100);
            if(Open.bValid)Quad(B+FVector(0,0,HB-SlabCm),A+FVector(0,0,HA-SlabCm),A+FVector(0,0,HA),B+FVector(0,0,HB),-Out,-Along,0,Length,0,0,-SlabCm/100,-SlabCm/100); // inner fascia
            continue;}
        const auto Edge=Edges[I]->AsObject();std::vector<truthfacade::Opening> Holes;
        auto Reveal=[&](double X0,double X1,double Z0,double Z1,double DepthCm,bool Bottom) { // facades v1: wall-material reveal of a recessed opening
            auto WP=[&](double X,double Z,double In){return A+Along*(X*100)+FVector(0,0,Z*100)-Out*In;};const double Dm=DepthCm/100;
            Quad(WP(X0,Z0,0),WP(X0,Z0,DepthCm),WP(X0,Z1,DepthCm),WP(X0,Z1,0),Along,-Out,0,Dm,-Z0,-Z0,-Z1,-Z1);
            Quad(WP(X1,Z0,DepthCm),WP(X1,Z0,0),WP(X1,Z1,0),WP(X1,Z1,DepthCm),-Along,Out,0,Dm,-Z0,-Z0,-Z1,-Z1);
            Quad(WP(X0,Z1,DepthCm),WP(X1,Z1,DepthCm),WP(X1,Z1,0),WP(X0,Z1,0),-FVector::UpVector,Along,X0,X1,-Dm,-Dm,0,0);
            if(Bottom&&Z0>.05)Quad(WP(X0,Z0,0),WP(X1,Z0,0),WP(X1,Z0,DepthCm),WP(X0,Z0,DepthCm),FVector::UpVector,Along,X0,X1,0,0,-Dm,-Dm);
        };
        for(const auto& Value:Edge->GetArrayField(TEXT("openings"))) {
            const auto O=Value->AsObject();bool V5Skip=false;if(O->TryGetBoolField(TEXT("v5_skip"),V5Skip)&&V5Skip)continue; // buildings v5: buried / party-wall / off-grade opening
            const double X0=O->GetNumberField(TEXT("x0")),X1=O->GetNumberField(TEXT("x1")),Z0=O->GetNumberField(TEXT("z0")),Z1=O->GetNumberField(TEXT("z1"));
            Holes.push_back({X0,X1,Z0,Z1});const FString Kind=O->GetStringField(TEXT("kind"));
            // buildings v4: arched head (opening.arch_rise_m). Wall-material spandrels fill the rectangle above the arc, and
            // 14 cm masonry reveals (jambs + soffit) give the opening depth; the rectangular kit frame is omitted.
            double Rise=0;const bool Arched=O->TryGetNumberField(TEXT("arch_rise_m"),Rise)&&FMath::IsFinite(Rise)&&Rise>=.1&&Rise<=(X1-X0)*.5+1e-3&&Rise<Z1-Z0-.3;
            if(Arched) {
                const int32 Steps=14;const double Cx=(X0+X1)*.5,Ax=(X1-X0)*.5,Zs=Z1-Rise,Depth=14;
                auto ArcPoint=[&](int32 S){const double T=PI*(1-double(S)/Steps);return FVector2D(Cx+Ax*FMath::Cos(T),Zs+Rise*FMath::Sin(T));};
                auto WallPoint=[&](double X,double Z,double In){return A+Along*(X*100)+FVector(0,0,Z*100)-Out*In;};
                for(int32 S=0;S<Steps;++S) {
                    const FVector2D P0=ArcPoint(S),P1=ArcPoint(S+1);
                    Quad(WallPoint(P0.X,P0.Y,0),WallPoint(P1.X,P1.Y,0),WallPoint(P1.X,Z1,0),WallPoint(P0.X,Z1,0),Out,Along,P0.X,P1.X,-P0.Y,-P1.Y,-Z1,-Z1);
                    const FVector Inward=(FVector(0,0,(Zs-(P0.Y+P1.Y)*.5)*100)+Along*((Cx-(P0.X+P1.X)*.5)*100)).GetSafeNormal();
                    Quad(WallPoint(P0.X,P0.Y,Depth),WallPoint(P1.X,P1.Y,Depth),WallPoint(P1.X,P1.Y,0),WallPoint(P0.X,P0.Y,0),Inward,Along,P0.X,P1.X,-.14,-.14,0,0);
                }
                Quad(WallPoint(X0,Z0,0),WallPoint(X0,Z0,Depth),WallPoint(X0,Zs,Depth),WallPoint(X0,Zs,0),Along,-Out,0,.14,-Z0,-Z0,-Zs,-Zs);
                Quad(WallPoint(X1,Z0,Depth),WallPoint(X1,Z0,0),WallPoint(X1,Zs,0),WallPoint(X1,Zs,Depth),-Along,Out,0,.14,-Z0,-Z0,-Zs,-Zs);
                if(Z0>.05)Quad(WallPoint(X0,Z0,0),WallPoint(X1,Z0,0),WallPoint(X1,Z0,Depth),WallPoint(X0,Z0,Depth),FVector::UpVector,Along,X0,X1,0,0,-.14,-.14);
            }
            const FVector P=A+Along*(X0*100)+FVector(0,0,Z0*100);const double Width=X1-X0,Height=Z1-Z0;
            if(bFacadesV1&&!Arched&&Kind!=TEXT("parking")) {   // facades v1: recessed punched windows / doors / storefronts
                bool Store=false;O->TryGetBoolField(TEXT("storefront"),Store);
                if(Kind==TEXT("window")&&!Store) {
                    Reveal(X0,X1,Z0,Z1,FMath::Min(FacadesV1.RecessCm,FMath::Min(Width,Height)*100*.3),FacadesV1.SillKind==0);
                    truthfacadesv1::AddWindow(this,FacadeInstances,SceneComponents,FacadesV1,P,Rotation,Out,Width,Height,Z0,FloorHeightM);
                    continue;
                }
                if(Kind==TEXT("door")||Kind==TEXT("garage_door")||(Kind==TEXT("curtain")&&Store)) {
                    const double D=Store?FacadesV1.ShopRecessCm:FacadesV1.DoorRecessCm;const FVector PD=P-Out*D;
                    Reveal(X0,X1,Z0,Z1,D,false);
                    if(Store) {
                        truthfacadesv1::AddStorefront(this,FacadeInstances,SceneComponents,FacadesV1,P,Rotation,Out,Width,Height,Z0);
                        const TSharedPtr<FJsonObject>* Room=nullptr;
                        if(O->TryGetObjectField(TEXT("room"),Room)) {   // thin glass + modelled shop room (night storefront hook), set back with the glass
                            AddFacadeModule(TEXT("CurtainGlass"),PD,Rotation,FVector(Width,1,Height));
                            const auto R=*Room;const double RX=R->GetNumberField(TEXT("x0")),RZ=R->GetNumberField(TEXT("z0"));
                            const FVector RP=A+Along*(RX*100)-Out*(18+D)+FVector(0,0,RZ*100),RS(R->GetNumberField(TEXT("x1"))-RX,R->GetNumberField(TEXT("depth_m")),R->GetNumberField(TEXT("z1"))-RZ);
                            bool bOwner=true;R->TryGetBoolField(TEXT("owner"),bOwner);
                            if(bOwner){AddFacadeModule(TEXT("RoomShell"),RP,Rotation,RS);if(RS.Y>=1.5&&RS.X>=1.2)AddFacadeModule(int(R->GetNumberField(TEXT("variant")))==1?TEXT("RoomLiving"):TEXT("RoomOffice"),RP,Rotation,FVector(RS.X,RS.Y,FMath::Min(RS.Z,3.0)));}
                        } else AddFacadeModule(TEXT("CurtainOpaque"),PD,Rotation,FVector(Width,1,Height));
                    } else {
                        AddFacadeModule(TEXT("DoorFrame"),PD,Rotation,FVector(Width,1,Height/2.1));
                        AddFacadeModule(Kind==TEXT("door")?TEXT("DoorPanel"):TEXT("Shutter"),PD,Rotation,FVector(Width,1,Height/2.1));
                    }
                    continue;
                }
            }
            if(Kind==TEXT("door")||Kind==TEXT("garage_door")) {
                if(Arched)AddFacadeModule(Kind==TEXT("door")?TEXT("DoorPanel"):TEXT("Shutter"),P-Along*(Width*6/.88)-FVector(0,0,Height/2.03),Rotation,FVector(Width/.88,1,Height/2.03)); // panel spans the whole recessed opening
                else {
                AddFacadeModule(TEXT("DoorFrame"),P,Rotation,FVector(Width,1,Height/2.1));
                AddFacadeModule(Kind==TEXT("door")?TEXT("DoorPanel"):TEXT("Shutter"),P,Rotation,FVector(Width,1,Height/2.1));
                }
            } else {
                const bool Curtain=Kind==TEXT("curtain");
                if(Typology.bGlazing&&Kind!=TEXT("parking")&&Z0>=Typology.ReflectiveMinZ&&truthtypology::AddGlazing(this,FacadeInstances,SceneComponents,Typology,Curtain,P,Rotation,Width,Height)) {
                    if(!Curtain&&!Arched)AddFacadeModule(TEXT("WindowFrame"),P,Rotation,FVector(Width,1,Height));
                    continue;
                }
                if(!Arched)AddFacadeModule(Curtain?TEXT("CurtainFrame"):TEXT("WindowFrame"),P,Rotation,FVector(Width,1,Height));
                const TSharedPtr<FJsonObject>* Room=nullptr;
                if(O->TryGetObjectField(TEXT("room"),Room)) {
                    AddFacadeModule(Curtain?TEXT("CurtainGlass"):TEXT("VisionGlass"),P,Rotation,FVector(Width,1,Height));
                    const auto R=*Room;const double RX=R->GetNumberField(TEXT("x0")),RZ=R->GetNumberField(TEXT("z0"));
                    const FVector RP=A+Along*(RX*100)-Out*18+FVector(0,0,RZ*100),RS(R->GetNumberField(TEXT("x1"))-RX,R->GetNumberField(TEXT("depth_m")),R->GetNumberField(TEXT("z1"))-RZ);
                    const int Variant=int(R->GetNumberField(TEXT("variant")));
                    bool bOwner=true;R->TryGetBoolField(TEXT("owner"),bOwner);
                    if(bOwner) {
                        AddFacadeModule(TEXT("RoomShell"),RP,Rotation,RS);
                        if(RS.Y>=1.5&&RS.X>=1.2)AddFacadeModule(Variant==1?TEXT("RoomLiving"):TEXT("RoomOffice"),RP,Rotation,FVector(RS.X,RS.Y,FMath::Min(RS.Z,3.0)));
                    }
                    if(Variant==2&&!Curtain)AddFacadeModule(TEXT("WindowBlind"),P,Rotation,FVector(Width,1,Height));
                } else if(Kind!=TEXT("parking"))AddFacadeModule(Curtain?TEXT("CurtainOpaque"):TEXT("WindowGlass"),P,Rotation,FVector(Width,1,Height));
            }
        }
        for(const auto& WallPanel:truthfacade::panels(Length,Heights[I]/100,Heights[(I+1)%Points.Num()]/100,Holes)) {
            const FVector P=A+Along*(WallPanel.x0*100),Q=A+Along*(WallPanel.x1*100);
            Quad(P+FVector(0,0,WallPanel.z0*100),Q+FVector(0,0,WallPanel.z0*100),Q+FVector(0,0,WallPanel.zb*100),P+FVector(0,0,WallPanel.za*100),Out,Along,WallPanel.x0,WallPanel.x1,-WallPanel.z0,-WallPanel.z0,-WallPanel.zb,-WallPanel.za);
        }
    }
    Mesh->CreateMeshSection_LinearColor(0,V,Tri,N,UV,Colors,Tangents,true);
    if(Open.bValid&&!Points.IsEmpty()){double Eaves=DBL_MAX;for(const double H:Heights)Eaves=FMath::Min(Eaves,H);truthstructures::BuildPosts(this,Mesh,4,Open,Points[0].Z+Eaves-SlabCm,[this](double X,double Y){return RenderedTerrainHeight(X,Y);});}
    if(!Canopy&&!Points.IsEmpty())truthtypology::AddModules(this,FacadeInstances,SceneComponents,F,Points[0].Z); // penthouses, crowns, awnings
    if(bFacadesV1&&!Points.IsEmpty())truthfacadesv1::AddItems(this,FacadeInstances,SceneComponents,FacadesV1,Points[0].Z); // cornices, balconies, AC, roof kit
    auto* Material=UMaterialInstanceDynamic::Create(Surface,this);const auto& Tint=F->GetArrayField(TEXT("tint"));
    if(PreparedWall){Material->SetVectorParameterValue(TEXT("WallAlbedo"),WallAlbedo);Material->SetScalarParameterValue(TEXT("ContextFacade"),0);if(!BuildingWallAppearance->CoreReadback(BuildingId,WallRole,Material,WallAlbedo)){bSurroundingsValid=false;return false;}}
    else Material->SetVectorParameterValue(TEXT("Tint"),FLinearColor(Tint[0]->AsNumber(),Tint[1]->AsNumber(),Tint[2]->AsNumber()));
    Mesh->SetMaterial(0,Material);
    if(auto* RegionalWall=truthbuildingv2::Make(this,F,false))Mesh->SetMaterial(0,RegionalWall); // opt-in regional CC0 facade
    if(bFacadesV1)if(auto* WallV3=truthfacadesv1::WallMaterial(this,Mesh->GetMaterial(0),FacadesV1))Mesh->SetMaterial(0,WallV3); // facades v2: scale, tone, weathering
    // A subdivided foundation closes the old floating wall-bottom gaps.
    V.Empty();N.Empty();UV.Empty();Tri.Empty();Tangents.Empty();
    const TSharedPtr<FJsonObject>* MassingPart=nullptr;double PartMin=0; // elevated building:part volumes sit on their podium: no foundation skirt
    const bool Elevated=Object->TryGetObjectField(TEXT("massing_part_v1"),MassingPart)&&(*MassingPart)->TryGetNumberField(TEXT("min_height_m"),PartMin)&&PartMin>.05;
    const bool Grounded=Elevated&&truthparts::CoreFloating().Contains(BuildingId);   // floating part: wall-material pedestal down to the terrain
    const TSharedPtr<FJsonObject>* Plinth=nullptr; // buildings v5 (facade_detail.plinth_v5): stepped stone plinth + basement windows down to the rendered terrain
    if(!Canopy&&!Elevated&&F->TryGetObjectField(TEXT("plinth_v5"),Plinth)) {
        double BandM=.55,StepM=.25;(*Plinth)->TryGetNumberField(TEXT("band_m"),BandM);(*Plinth)->TryGetNumberField(TEXT("step_m"),StepM);
        const double Band=FMath::Clamp(FMath::IsFinite(BandM)?BandM:.55,0.,3.)*100,StepQ=FMath::Clamp(FMath::IsFinite(StepM)?StepM:.25,.05,2.)*100;
        TArray<TArray<truthfacade::Opening>> Below;Below.SetNum(Points.Num());const TArray<TSharedPtr<FJsonValue>>* Basement=nullptr;
        if((*Plinth)->TryGetArrayField(TEXT("basement"),Basement))for(const auto& Value:*Basement){
            const TSharedPtr<FJsonObject>* O=nullptr;double E=-1,X0=0,X1=0,Z0=0,Z1=0;
            if(!Value->TryGetObject(O)||!(*O)->TryGetNumberField(TEXT("edge"),E)||!(*O)->TryGetNumberField(TEXT("x0"),X0)||!(*O)->TryGetNumberField(TEXT("x1"),X1)||!(*O)->TryGetNumberField(TEXT("z0"),Z0)||!(*O)->TryGetNumberField(TEXT("z1"),Z1))continue;
            if(!FMath::IsFinite(X0+X1+Z0+Z1)||E<0||E>=Points.Num()||X1-X0<.2||Z1-Z0<.2||Z0<-40||Z1>0)continue;Below[int32(E)].Add({X0,X1,Z0,Z1});
        }
        for(int I=0;I<Points.Num();++I) {
            const FVector A=Points[I],B=Points[(I+1)%Points.Num()],Along=(B-A).GetSafeNormal(),Out(-Along.Y,Along.X,0);const double Length=(B-A).Size();
            if(Length<1)continue;const auto Rotation=Along.Rotation().Quaternion();
            std::vector<truthfacade::Opening> Holes;
            for(const auto& Value:Edges[I]->AsObject()->GetArrayField(TEXT("openings"))){const auto O=Value->AsObject();bool Skip=false;if(O->TryGetBoolField(TEXT("v5_skip"),Skip)&&Skip)continue;Holes.push_back({O->GetNumberField(TEXT("x0")),O->GetNumberField(TEXT("x1")),O->GetNumberField(TEXT("z0")),O->GetNumberField(TEXT("z1"))});}
            for(const auto& O:Below[I]){Holes.push_back(O);const FVector P=A+Along*(O.x0*100)+FVector(0,0,O.z0*100);AddFacadeModule(TEXT("WindowFrame"),P,Rotation,FVector(O.x1-O.x0,1,O.z1-O.z0));AddFacadeModule(TEXT("WindowGlass"),P,Rotation,FVector(O.x1-O.x0,1,O.z1-O.z0));}
            const int Steps=FMath::Max(1,FMath::CeilToInt(Length/150));
            for(int J=0;J<Steps;++J) {
                const double Xa=Length*J/Steps,Xb=Length*(J+1)/Steps;double GMin=DBL_MAX,GMax=-DBL_MAX;
                for(int S=0;S<=4;++S){const FVector Q=A+Along*FMath::Lerp(Xa,Xb,S/4.);const double G=RenderedTerrainHeight(Q.X,Q.Y)-A.Z;GMin=FMath::Min(GMin,G);GMax=FMath::Max(GMax,G);}
                const double Bottom=GMin-15,Top=FMath::Max(Band,FMath::CeilToDouble((GMax+Band)/StepQ)*StepQ);if(Top<=Bottom+1)continue;
                std::vector<truthfacade::Opening> Local;
                for(const auto& O:Holes){const double X0=FMath::Max(O.x0*100,Xa),X1=FMath::Min(O.x1*100,Xb),Z0=FMath::Max(O.z0*100,Bottom),Z1=FMath::Min(O.z1*100,Top);if(X1-X0>1&&Z1-Z0>1)Local.push_back({(X0-Xa)/100,(X1-Xa)/100,(Z0-Bottom)/100,(Z1-Bottom)/100});}
                const double H=(Top-Bottom)/100;
                for(const auto& WallPanel:truthfacade::panels((Xb-Xa)/100,H,H,Local)) {
                    const FVector P=A+Along*(Xa+WallPanel.x0*100)+Out*2.5+FVector(0,0,Bottom),Q=A+Along*(Xa+WallPanel.x1*100)+Out*2.5+FVector(0,0,Bottom);const double U0=Xa/100+WallPanel.x0,U1=Xa/100+WallPanel.x1,B0=Bottom/100;
                    Quad(P+FVector(0,0,WallPanel.z0*100),Q+FVector(0,0,WallPanel.z0*100),Q+FVector(0,0,WallPanel.zb*100),P+FVector(0,0,WallPanel.za*100),Out,Along,U0,U1,-(B0+WallPanel.z0),-(B0+WallPanel.z0),-(B0+WallPanel.zb),-(B0+WallPanel.za));
                }
                const FVector P=A+Along*Xa+FVector(0,0,Top),Q=A+Along*Xb+FVector(0,0,Top); // ledge on the plinth top
                Quad(P+Out*2.5,Q+Out*2.5,Q,P,FVector::UpVector,Along,Xa/100,Xb/100,0,0,.025,.025);
            }
        }
    } else
    if(!Canopy&&(!Elevated||Grounded)&&!Float.bValid)for(int I=0;I<Points.Num();++I) {
        const FVector A=Points[I],B=Points[(I+1)%Points.Num()],Along=(B-A).GetSafeNormal(),Out(-Along.Y,Along.X,0);const double Length=(B-A).Size();const int Steps=FMath::Max(1,FMath::CeilToInt(Length/100));
        for(int J=0;J<Steps;++J){const auto P=FMath::Lerp(A,B,double(J)/Steps),Q=FMath::Lerp(A,B,double(J+1)/Steps);const double ZP=FMath::Min(A.Z-1,RenderedTerrainHeight(P.X,P.Y)-10),ZQ=FMath::Min(A.Z-1,RenderedTerrainHeight(Q.X,Q.Y)-10);Quad(FVector(P.X,P.Y,ZP),FVector(Q.X,Q.Y,ZQ),Q,P,Out,Along,Length*J/Steps/100,Length*(J+1)/Steps/100,-ZP/100,-ZQ/100,-A.Z/100,-A.Z/100);}
    }
    Mesh->CreateMeshSection_LinearColor(2,V,Tri,N,UV,Colors,Tangents,true);
    if(Float.bValid&&!Points.IsEmpty())truthstructures::BuildFloating(this,Mesh,5,Float,Points[0].Z); // deck top = the floating base (water level + freeboard)
    UMaterialInterface* FoundationMaterial=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Buildings/Materials/M_concrete"));
    if(Plinth){if(auto* Stone=truthbuildingv2::Make(this,*Plinth,false))FoundationMaterial=Stone;else FoundationMaterial=Mesh->GetMaterial(0);}
    if(Plinth&&bFacadesV1){truthfacadesv1::FSpec PlinthSpec=FacadesV1;PlinthSpec.TileM=FacadesV1.PlinthTileM;PlinthSpec.Sat=.6f;PlinthSpec.StreakP=0;   // facades v2: plinth stone tone + splash grime
        if(auto* Stone3=truthfacadesv1::WallMaterial(this,FoundationMaterial,PlinthSpec))FoundationMaterial=Stone3;}
    Mesh->SetMaterial(2,Grounded?Mesh->GetMaterial(0):FoundationMaterial);
    return true;
}

void ATruthSimulation::FinishFacadeInstances() {
    int Count=0;for(auto& Pair:FacadeInstances)if(Pair.Value){Pair.Value->bAutoRebuildTreeOnInstanceChanges=true;Pair.Value->BuildTreeIfOutdated(false,true);Pair.Value->MarkRenderStateDirty();Count+=Pair.Value->GetInstanceCount();}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FACADES modules=%d groups=%d"),Count,FacadeInstances.Num());
    int32 V1Records=0,V1Stale=0,V1Items=0;truthfacadesv1::Summary(V1Records,V1Stale,V1Items);
    if(V1Records)UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FACADES_V1 records=%d stale=%d items=%d enabled=%d"),V1Records,V1Stale,V1Items,truthfacadesv1::Enabled()?1:0);
}

void ATruthSimulation::SaveBuildingVisualAudit() const {
    if(!bVisualTest||RunDirectory.IsEmpty()||FacadeMeshes.IsEmpty())return;
    auto Audit=MakeShared<FJsonObject>();Audit->SetBoolField(TEXT("native_terrain"),bNativeTerrainActive);Audit->SetBoolField(TEXT("diagnostic_zero_glass_transmittance"),FParse::Param(FCommandLine::Get(),TEXT("TTGlassOpaque")));TArray<TSharedPtr<FJsonValue>> BuildingsJson,Groups;
    for(const auto& Pair:FacadeMeshes) {
        auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("id"),Pair.Key);double Area=0;int Triangles=0;
        if(const auto* Section=Pair.Value->GetProcMeshSection(0)) {
            Triangles=Section->ProcIndexBuffer.Num()/3;
            for(int I=0;I<Section->ProcIndexBuffer.Num();I+=3){const auto A=Section->ProcVertexBuffer[Section->ProcIndexBuffer[I]].Position,B=Section->ProcVertexBuffer[Section->ProcIndexBuffer[I+1]].Position,C=Section->ProcVertexBuffer[Section->ProcIndexBuffer[I+2]].Position;Area+=FVector::CrossProduct(B-A,C-A).Size()*.5/10000;}
        }
        Item->SetNumberField(TEXT("wall_area_m2"),Area);Item->SetNumberField(TEXT("wall_triangles"),Triangles);
        if(const auto* RoofSection=Pair.Value->GetProcMeshSection(1)) {
            double MinimumNormalZ=1;for(const auto& Vertex:RoofSection->ProcVertexBuffer)MinimumNormalZ=FMath::Min(MinimumNormalZ,double(Vertex.Normal.Z));
            Item->SetNumberField(TEXT("roof_minimum_normal_z"),MinimumNormalZ);Item->SetNumberField(TEXT("roof_triangles"),RoofSection->ProcIndexBuffer.Num()/3);
            if(auto* Material=Cast<UMaterialInstanceDynamic>(Pair.Value->GetMaterial(1))) {
                Item->SetStringField(TEXT("roof_material_parent"),Material->Parent?Material->Parent->GetPathName():TEXT(""));
                const auto C=Material->K2_GetVectorParameterValue(TEXT("RoofAlbedo"));TArray<TSharedPtr<FJsonValue>> Color;for(float Value:{C.R,C.G,C.B})Color.Add(MakeShared<FJsonValueNumber>(Value));Item->SetArrayField(TEXT("roof_albedo_linear"),Color);
            }
        }
        BuildingsJson.Add(MakeShared<FJsonValueObject>(Item));
    }
    TArray<uint8> Bytes;int Offset=0;
    for(const auto& Pair:FacadeInstances)if(Pair.Value) {
        auto Group=MakeShared<FJsonObject>();Group->SetStringField(TEXT("kind"),Pair.Key);Group->SetNumberField(TEXT("offset_records"),Offset);Group->SetNumberField(TEXT("count"),Pair.Value->GetInstanceCount());Group->SetBoolField(TEXT("compiled_nanite_data"),Pair.Value->GetStaticMesh()->HasValidNaniteData());
        for(int I=0;I<Pair.Value->GetInstanceCount();++I){FTransform Transform;Pair.Value->GetInstanceTransform(I,Transform,true);const auto P=Transform.GetLocation()/100,S=Transform.GetScale3D();const auto Q=Transform.GetRotation();const float Record[10]={float(P.X),float(-P.Y),float(P.Z),float(Q.X),float(Q.Y),float(Q.Z),float(Q.W),float(S.X),float(S.Y),float(S.Z)};Bytes.Append(reinterpret_cast<const uint8*>(Record),sizeof(Record));++Offset;}
        Groups.Add(MakeShared<FJsonValueObject>(Group));
    }
    Audit->SetArrayField(TEXT("buildings"),BuildingsJson);Audit->SetArrayField(TEXT("instance_groups"),Groups);Audit->SetStringField(TEXT("instance_format"),TEXT("little-endian float32: ENU metres[3], Unreal quaternion xyzw[4], scale xyz[3]"));Audit->SetNumberField(TEXT("record_bytes"),40);
    FString Text;FJsonSerializer::Serialize(Audit,TJsonWriterFactory<>::Create(&Text));FFileHelper::SaveStringToFile(Text,*(RunDirectory/TEXT("building_scene_audit.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);FFileHelper::SaveArrayToFile(Bytes,*(RunDirectory/TEXT("building_instances.bin")));
}
