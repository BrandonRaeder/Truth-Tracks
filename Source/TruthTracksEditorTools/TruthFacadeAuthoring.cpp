#include "TruthAuthoringLibrary.h"
#include "Engine/StaticMesh.h"
#include "MeshDescription.h"
#include "StaticMeshAttributes.h"
#include "AssetRegistry/AssetRegistryModule.h"

UStaticMesh* UTruthAuthoringLibrary::CreateFacadeModule(const FString& Kind) {
    FMeshDescription D;FStaticMeshAttributes A(D);A.Register();auto P=A.GetVertexPositions();auto N=A.GetVertexInstanceNormals();auto T=A.GetVertexInstanceTangents();auto S=A.GetVertexInstanceBinormalSigns();auto UV=A.GetVertexInstanceUVs();UV.SetNumChannels(1);
    auto Group=D.CreatePolygonGroup();
    auto Quad=[&](FVector3f A0,FVector3f B,FVector3f C,FVector3f E) {
        // Clockwise front faces in Unreal; V runs downward on vertical faces.
        const FVector3f Normal=-FVector3f::CrossProduct(B-A0,C-A0).GetSafeNormal(),Tangent=(B-A0).GetSafeNormal();
        TArray<FVertexInstanceID> Instances;const FVector2f Coords[4]={{0,1},{1,1},{1,0},{0,0}};int I=0;
        for(const auto Point:{A0,B,C,E}){const auto V=D.CreateVertex();P[V]=Point;const auto VI=D.CreateVertexInstance(V);N[VI]=Normal;T[VI]=Tangent;S[VI]=1;UV.Set(VI,0,Coords[I++]);Instances.Add(VI);}
        D.CreatePolygon(Group,Instances);
    };
    auto Box=[&](FVector3f L,FVector3f H) {
        Quad({L.X,H.Y,L.Z},{H.X,H.Y,L.Z},{H.X,H.Y,H.Z},{L.X,H.Y,H.Z});
        Quad({H.X,L.Y,L.Z},{L.X,L.Y,L.Z},{L.X,L.Y,H.Z},{H.X,L.Y,H.Z});
        Quad({L.X,L.Y,L.Z},{L.X,H.Y,L.Z},{L.X,H.Y,H.Z},{L.X,L.Y,H.Z});
        Quad({H.X,H.Y,L.Z},{H.X,L.Y,L.Z},{H.X,L.Y,H.Z},{H.X,H.Y,H.Z});
        Quad({L.X,L.Y,H.Z},{L.X,H.Y,H.Z},{H.X,H.Y,H.Z},{H.X,L.Y,H.Z});
        Quad({L.X,H.Y,L.Z},{L.X,L.Y,L.Z},{H.X,L.Y,L.Z},{H.X,H.Y,L.Z});
    };
    if(Kind==TEXT("WindowFrame")||Kind==TEXT("DoorFrame")) {
        const float H=Kind==TEXT("DoorFrame")?210:100;
        Box({0,-15,0},{6,3,H});Box({94,-15,0},{100,3,H});Box({6,-15,H-6},{94,3,H});
        if(Kind==TEXT("WindowFrame")){Box({6,-15,0},{94,3,6});Box({48,-13,6},{52,1,H-6});Box({-4,-15,-3},{104,9,3});}
        else {Box({80,-1,92},{84,7,112});Box({6,-15,-2},{94,4,1});}
    } else if(Kind==TEXT("VisionGlass"))Quad({6,-12.5f,6},{94,-12.5f,6},{94,-12.5f,94},{6,-12.5f,94});
    else if(Kind==TEXT("CurtainGlass")||Kind==TEXT("CurtainOpaque"))Quad({2,-6,2},{98,-6,2},{98,-6,98},{2,-6,98});
    else if(Kind==TEXT("CurtainFrame")) {
        Box({0,-12,0},{2,2,100});Box({98,-12,0},{100,2,100});Box({2,-12,0},{98,2,2});Box({2,-12,98},{98,2,100});
    } else if(Kind==TEXT("RoomShell")) {
        // Open toward +Y. Three wall faces, a floor and a ceiling; normals face inside.
        Quad({0,-100,0},{100,-100,0},{100,-100,100},{0,-100,100});
        Quad({0,0,0},{0,-100,0},{0,-100,100},{0,0,100});
        Quad({100,-100,0},{100,0,0},{100,0,100},{100,-100,100});
        Group=D.CreatePolygonGroup();Quad({0,0,0},{100,0,0},{100,-100,0},{0,-100,0});
        Group=D.CreatePolygonGroup();Quad({0,-100,100},{100,-100,100},{100,0,100},{0,0,100});
    } else if(Kind==TEXT("RoomOffice")||Kind==TEXT("RoomLiving")) {
        if(Kind==TEXT("RoomOffice")) {
            Box({40,-82,24},{92,-53,27});Box({42,-80,0},{45,-56,24});Box({87,-80,0},{90,-56,24});
            Box({8,-97,0},{12,-81,73});Box({30,-97,0},{34,-81,73});Box({12,-97,0},{30,-95,73});
            for(int I=0;I<5;++I)Box({12,-95,float(I*18)},{30,-81,float(I*18+2)});
        } else {Box({30,-50,13},{78,-32,16});Box({32,-48,0},{35,-34,13});Box({73,-48,0},{76,-34,13});}
        Group=D.CreatePolygonGroup();
        if(Kind==TEXT("RoomOffice")){Box({55,-45,12},{76,-25,16});Box({55,-28,16},{76,-24,33});}
        else {Box({8,-95,0},{90,-68,23});Box({8,-97,23},{90,-91,35});Box({8,-92,23},{14,-68,31});Box({84,-92,23},{90,-68,31});}
        Group=D.CreatePolygonGroup();
        if(Kind==TEXT("RoomOffice")){Box({56,-71,27},{72,-69,43});Box({62,-75,27},{67,-63,28});Box({61,-34,0},{66,-29,12});}
        else Box({41,-47,16},{60,-36,17});
        Group=D.CreatePolygonGroup();Box({45,-99,53},{70,-98,76});
    } else if(Kind==TEXT("WindowBlind")) {
        // An inferred partially lowered blind. Slats stay behind the glazing.
        for(int I=0;I<12;++I){const float Z=40+I*4.5f;Box({6,-21,Z},{94,-16,Z+1.2f});}
        Box({6,-22,94},{94,-15,97});
    } else if(Kind==TEXT("WindowGlass"))Box({6,-13,6},{94,-12,94});
    else if(Kind==TEXT("DoorPanel")||Kind==TEXT("Shutter"))Box({6,-13,1},{94,-8,204});
    else if(Kind==TEXT("Column"))Box({-10,-10,0},{10,10,100});
    else if(Kind==TEXT("RoofParapet")||Kind==TEXT("RoofCoping"))Box({-50,-50,0},{50,50,100});
    else if(Kind==TEXT("RoofHVAC")) {
        // Normalized envelope: one metre square, one metre high. Original
        // generic packaged unit, mounted on a curb with explicit louvres/fans.
        Box({-46,-46,0},{46,46,14});Box({-50,-50,14},{50,50,88});
        Group=D.CreatePolygonGroup();
        for(int I=0;I<8;++I){float Z=25+I*7;Box({-50,-50.0f,Z},{50,-49,Z+2});Box({-50,49,Z},{50,50,Z+2});}
        for(float Y:{-25.f,25.f}) {
            // Instance envelope is 2.4 x 4.0 m, with uniform size variation.
            // Compensate local Y so installed fans remain circular.
            const int Sides=32;const float Outer=20,Inner=17;
            auto F=[&](float R,float Angle,float Z){return FVector3f(R*FMath::Cos(Angle),Y+R*.6f*FMath::Sin(Angle),Z);};
            for(int I=0;I<Sides;++I){const float A0=2*PI*I/Sides,A1=2*PI*(I+1)/Sides;
                Quad(F(Outer,A0,88),F(Outer,A0,100),F(Outer,A1,100),F(Outer,A1,88));
                Quad(F(Outer,A0,100),F(Inner,A0,100),F(Inner,A1,100),F(Outer,A1,100));
                Quad(F(Inner,A0,89),F(Inner,A1,89),F(Inner,A1,100),F(Inner,A0,100));
                Quad(F(Inner,A0,89),F(.1f,A0,89),F(.1f,A1,89),F(Inner,A1,89));
            }
            Box({-17,Y-1.2f,93},{17,Y+1.2f,96});Box({-2,Y-10.2f,93},{2,Y+10.2f,96});
        }
    } else if(Kind==TEXT("RoofVent")) {
        Box({-50,-50,0},{50,50,10});Box({-23,-23,10},{23,23,82});Box({-40,-40,86},{40,40,100});
        Box({-30,-30,75},{-26,30,86});Box({26,-30,75},{30,30,86});
    }
    else return nullptr;
    const FString Name=TEXT("SM_")+Kind,PackageName=TEXT("/Game/Buildings/Kit/")+Name;
    auto* Mesh=LoadObject<UStaticMesh>(nullptr,*(PackageName+TEXT(".")+Name));
    if(!Mesh){Mesh=NewObject<UStaticMesh>(CreatePackage(*PackageName),*Name,RF_Public|RF_Standalone);FAssetRegistryModule::AssetCreated(Mesh);}
    Mesh->SetNumSourceModels(1);Mesh->GetStaticMaterials().Empty();for(int I=0;I<D.PolygonGroups().Num();++I)Mesh->GetStaticMaterials().Add(FStaticMaterial());
    auto Nanite=Mesh->GetNaniteSettings();Nanite.bEnabled=Kind!=TEXT("VisionGlass")&&Kind!=TEXT("CurtainGlass");Mesh->SetNaniteSettings(Nanite);
    auto& Settings=Mesh->GetSourceModel(0).BuildSettings;Settings.bRecomputeNormals=false;Settings.bRecomputeTangents=false;Settings.bUseFullPrecisionUVs=true;Settings.bGenerateLightmapUVs=false;
    Mesh->CreateMeshDescription(0,MoveTemp(D));Mesh->CommitMeshDescription(0);TArray<FText> Errors;Mesh->Build(false,&Errors);Mesh->PostEditChange();Mesh->MarkPackageDirty();
    return Mesh->HasValidRenderData(true)?Mesh:nullptr;
}
