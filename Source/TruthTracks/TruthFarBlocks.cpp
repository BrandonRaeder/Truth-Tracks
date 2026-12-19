// Far city ring (tools/far_blocks_v1.py): plain OSM building blocks beyond the surrounding-building collar, display only.
// Binary TTFB v1: "TTFB", u32 version, u32 count, then per block: f32 base_z, f32 top_z, f32 floor_m, u8 wall rgb, u8 roof rgb,
// u16 ring vertices, u16 roof triangles, u16 pad, f32 x/y per ring vertex (scene metres, CCW), u16 x3 per roof triangle.
// Same material as the collar's legacy path (M_ContextBuilding: vertex colour albedo, alpha 1 wall / 0 roof, bay/floor UVs).
#include "TruthSimulation.h"
#include "TruthMeshPartition.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/Crc.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

bool ATruthSimulation::BuildFarBlocks() {
    const TSharedPtr<FJsonObject>* Spec=nullptr;
    if(!LoadedScene->GetObjectField(TEXT("surroundings"))->TryGetObjectField(TEXT("far_blocks"),Spec)||FParse::Param(FCommandLine::Get(),TEXT("TTNoFarBlocks")))return true;
    FString Stage=TEXT("metadata");auto Fail=[&Stage](){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_FAR_BLOCKS_INVALID stage=%s"),*Stage);return false;};
    FString Relative,Expected;double Version=0;
    if(!(*Spec)->TryGetStringField(TEXT("file"),Relative)||!(*Spec)->TryGetStringField(TEXT("sha256"),Expected)||Expected.Len()!=64||!(*Spec)->TryGetNumberField(TEXT("schema_version"),Version)||Version!=1)return Fail();
    FString Directory=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/TEXT("data/context_features/"));FPaths::MakeStandardFilename(Directory);if(!Directory.EndsWith(TEXT("/")))Directory+=TEXT("/");
    FString Path=FPaths::ConvertRelativePathToFull(FPaths::ProjectDir()/Relative);FPaths::CollapseRelativeDirectories(Path);FPaths::MakeStandardFilename(Path);
    const int64 Size=IFileManager::Get().FileSize(*Path);TArray<uint8> Bytes;uint8 Hash[SHA256_DIGEST_LENGTH];
    Stage=TEXT("file");
    if(!Path.StartsWith(Directory)||Size<12||Size>192ll*1024*1024||!FFileHelper::LoadFileToArray(Bytes,*Path)||!SHA256(Bytes.GetData(),Bytes.Num(),Hash)||BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower()!=Expected.ToLower())return Fail();
    int64 At=0;
    auto Take=[&](void* Out,int64 N){if(At+N>Bytes.Num())return false;FMemory::Memcpy(Out,Bytes.GetData()+At,N);At+=N;return true;};
    char Magic[4];uint32 FileVersion=0,Count=0;
    Stage=TEXT("header");
    if(!Take(Magic,4)||FMemory::Memcmp(Magic,"TTFB",4)!=0||!Take(&FileVersion,4)||FileVersion!=1||!Take(&Count,4)||Count>1000000)return Fail();
    auto* Template=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Materials/M_ContextBuilding.M_ContextBuilding"));if(!Template)return Fail();
    TArray<FVector> V,N;TArray<FVector2D> UV;TArray<FProcMeshTangent> Tangents;TArray<int32> Triangles;TArray<FLinearColor> Colors;
    auto AddTriangle=[&](const FVector& A,const FVector& B,const FVector& C,FVector2D UA,FVector2D UB,FVector2D UC,const FLinearColor& Color) {
        const FVector Normal=FVector::CrossProduct(C-A,B-A).GetSafeNormal();if(Normal.IsNearlyZero())return;
        const int32 Start=V.Num();V.Append({A,B,C});UV.Append({UA,UB,UC});Triangles.Append({Start,Start+1,Start+2});
        const FVector Along=(B-A).GetSafeNormal();for(int32 J=0;J<3;++J){N.Add(Normal);Tangents.Add(FProcMeshTangent(Along,false));Colors.Add(Color);}
    };
    const double Bay=3.5;TArray<FVector2D> Ring;
    Stage=TEXT("blocks");
    for(uint32 I=0;I<Count;++I) {
        float Base=0,Top=0,Floor=0;uint8 RGB[6];uint16 RingCount=0,TriCount=0,Pad=0;
        if(!Take(&Base,4)||!Take(&Top,4)||!Take(&Floor,4)||!Take(RGB,6)||!Take(&RingCount,2)||!Take(&TriCount,2)||!Take(&Pad,2))return Fail();
        if(!FMath::IsFinite(Base)||!FMath::IsFinite(Top)||Top<=Base||FMath::Abs(Base)>15000||Top-Base>700||!(Floor>0)||RingCount<3||RingCount>256||TriCount<1||TriCount>RingCount)return Fail();
        Ring.Reset();
        for(uint16 J=0;J<RingCount;++J){float XY[2];if(!Take(XY,8)||!FMath::IsFinite(XY[0])||!FMath::IsFinite(XY[1])||FMath::Abs(XY[0])>50000||FMath::Abs(XY[1])>50000)return Fail();Ring.Add(FVector2D(XY[0],XY[1]));}
        const FLinearColor Wall(RGB[0]/255.f,RGB[1]/255.f,RGB[2]/255.f,1),Roof(RGB[3]/255.f,RGB[4]/255.f,RGB[5]/255.f,0);
        double Along=double(I%32768);
        for(int32 J=0;J<Ring.Num();++J) {
            const FVector2D& A=Ring[J];const FVector2D& B=Ring[(J+1)%Ring.Num()];
            const double Next=Along+FVector2D::Distance(A,B)/Bay;
            const FVector AB(A.X*100,-A.Y*100,Base*100),BB(B.X*100,-B.Y*100,Base*100),AT(A.X*100,-A.Y*100,Top*100),BT(B.X*100,-B.Y*100,Top*100);
            const double H=(Top-Base)/Floor;
            AddTriangle(AB,BB,BT,FVector2D(Along,0),FVector2D(Next,0),FVector2D(Next,H),Wall);AddTriangle(AB,BT,AT,FVector2D(Along,0),FVector2D(Next,H),FVector2D(Along,H),Wall);
            Along=Next;
        }
        for(uint16 J=0;J<TriCount;++J) {
            uint16 T[3];if(!Take(T,6)||T[0]>=RingCount||T[1]>=RingCount||T[2]>=RingCount)return Fail();
            FVector P[3];for(int32 K=0;K<3;++K)P[K]=FVector(Ring[T[K]].X*100,-Ring[T[K]].Y*100,Top*100);
            // Triangles are CCW in scene x/y (far_blocks_v1.py); with AddTriangle's Cross(C-A,B-A) and the y flip that faces up.
            AddTriangle(P[0],P[1],P[2],FVector2D(P[0].X,P[0].Y)/200,FVector2D(P[1].X,P[1].Y)/200,FVector2D(P[2].X,P[2].Y)/200,Roof);
        }
    }
    if(At!=Bytes.Num()||V.Num()>40000000)return Fail();
    auto* Material=UMaterialInstanceDynamic::Create(Template,this);NightRoomMaterials.Add(Material);
    auto Components=TruthPartitionMesh(this,RootComponent,V,Triangles,N,UV,Tangents,false,50000,&Colors);
    for(auto* Component:Components){Component->SetMaterial(0,Material);Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);SceneComponents.Add(Component);}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_FAR_BLOCKS_READY blocks=%u triangles=%d components=%d"),Count,Triangles.Num()/3,Components.Num());
    return true;
}
