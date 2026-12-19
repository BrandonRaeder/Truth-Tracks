// MIT. Roof overhangs v1: eaves / rakes past the walls along each roof plane, with fascia and soffit.
#include "TruthRoofOverhangs.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/PlatformMisc.h"

namespace truthroofoverhang {
namespace {
struct FRecord{TArray<double> DepthCm;double FasciaCm=20;};
const FJsonObject* CachedScene=nullptr;TMap<FString,FRecord> Cache;bool bCachedEnabled=false;

bool Enabled() {
    if(FParse::Param(FCommandLine::Get(),TEXT("TTNoRoofOverhangs")))return false;
    return FPlatformMisc::GetEnvironmentVariable(TEXT("TT_ROOF_OVERHANGS"))!=TEXT("0");
}
void Load(const TSharedPtr<FJsonObject>& Scene) {
    if(CachedScene==Scene.Get())return;
    CachedScene=Scene.Get();Cache.Reset();bCachedEnabled=Enabled();
    const TSharedPtr<FJsonObject>* Key=nullptr;const TSharedPtr<FJsonObject>* Buildings=nullptr;double Schema=0;
    if(!bCachedEnabled||!Scene||!Scene->TryGetObjectField(TEXT("roof_overhangs_v1"),Key)||!(*Key)->TryGetNumberField(TEXT("schema_version"),Schema)||Schema!=1||
       !(*Key)->TryGetObjectField(TEXT("buildings"),Buildings))return;
    for(const auto& Pair:(*Buildings)->Values) {
        const auto B=Pair.Value->AsObject();if(!B)continue;const TArray<TSharedPtr<FJsonValue>>* D=nullptr;if(!B->TryGetArrayField(TEXT("depth_m"),D))continue;
        FRecord R;for(const auto& X:*D)R.DepthCm.Add(FMath::Clamp(X->AsNumber(),0.,1.5)*100);
        double F=.2;B->TryGetNumberField(TEXT("fascia_m"),F);R.FasciaCm=FMath::Clamp(F,.05,.4)*100;
        Cache.Add(FString(Pair.Key),MoveTemp(R));
    }
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ROOF_OVERHANGS buildings=%d"),Cache.Num());
}
FIntVector Q(const FVector& P){return FIntVector(FMath::RoundToInt(P.X),FMath::RoundToInt(P.Y),FMath::RoundToInt(P.Z));} // 1 cm weld
}

int32 Extend(const TSharedPtr<FJsonObject>& Scene,const FString& BuildingId,const TArray<FVector>& Ring,const TArray<double>& WallTops,
             TArray<FVector>& V,TArray<int32>& Tri,TArray<FVector2D>& UV,TArray<FVector>& FV,TArray<int32>& FTri,TArray<FVector2D>& FUV) {
    Load(Scene);
    const FRecord* R=Cache.Find(BuildingId);const int32 N=Ring.Num();
    if(!R||R->DepthCm.Num()!=N||N<3||V.Num()%3||Tri.Num()!=V.Num())return 0;
    // ring orientation and outward edge normals (UE XY)
    double Area=0;for(int32 I=0;I<N;++I){const FVector& A=Ring[I];const FVector& B=Ring[(I+1)%N];Area+=A.X*B.Y-B.X*A.Y;}
    const double Sign=Area>0?1:-1;
    TArray<FVector2D> Out;Out.SetNum(N);
    for(int32 I=0;I<N;++I){const FVector2D D=FVector2D(Ring[(I+1)%N]-Ring[I]).GetSafeNormal();Out[I]=FVector2D(D.Y,-D.X)*Sign;} // CCW: outward = right of the edge
    // boundary edges of the roof soup (welded)
    TMap<TPair<FIntVector,FIntVector>,int32> Count;
    auto EdgeKey=[](const FIntVector& A,const FIntVector& B){return (A.X<B.X||(A.X==B.X&&(A.Y<B.Y||(A.Y==B.Y&&A.Z<B.Z))))?TPair<FIntVector,FIntVector>(A,B):TPair<FIntVector,FIntVector>(B,A);};
    const int32 NT=V.Num()/3;
    for(int32 T=0;T<NT;++T)for(int32 E=0;E<3;++E)Count.FindOrAdd(EdgeKey(Q(V[T*3+E]),Q(V[T*3+(E+1)%3])))++;
    // ring edge of a point on the wall top (XY within 4 cm of the segment, Z within 6 cm of the wall top line)
    auto OnRing=[&](const FVector& P,int32& Edge,double& Along)->bool{
        double Best=4;Edge=-1;
        for(int32 I=0;I<N;++I){
            const FVector2D A(Ring[I]),B(Ring[(I+1)%N]),D=B-A;const double L2=D.SizeSquared();if(L2<1)continue;
            const double T=FMath::Clamp(FVector2D::DotProduct(FVector2D(P)-A,D)/L2,0.,1.);const double Dist=FVector2D::Distance(FVector2D(P),A+D*T);
            const double Top=Ring[I].Z+FMath::Lerp(WallTops[I],WallTops[(I+1)%N],T);
            if(Dist<Best&&FMath::Abs(P.Z-Top)<6){Best=Dist;Edge=I;Along=T;}
        }
        return Edge>=0;
    };
    // offset of a ring point: corner -> intersection of both offset lines (miter), else the edge normal x depth
    auto Offset=[&](int32 Edge,double T)->FVector2D{
        const double D=R->DepthCm[Edge];
        int32 Other=-1;if(T<.02)Other=(Edge+N-1)%N;else if(T>.98)Other=(Edge+1)%N;
        if(Other<0)return Out[Edge]*D;
        const FVector2D N1=Out[Edge],N2=Out[Other];const double D2=R->DepthCm[Other];const double Det=N1.X*N2.Y-N1.Y*N2.X;
        if(FMath::Abs(Det)<.15)return N1*FMath::Max(D,D2);
        const FVector2D X((D*N2.Y-D2*N1.Y)/Det,(N1.X*D2-N2.X*D)/Det);   // N1.X = D, N2.X = D2
        return X.Size()>3*FMath::Max(D,D2)?N1*D:X;
    };
    int32 Added=0;const int32 Orig=NT;
    for(int32 T=0;T<Orig;++T) {
        const FVector P0=V[T*3],P1=V[T*3+1],P2=V[T*3+2];FVector Nrm=FVector::CrossProduct(P1-P0,P2-P0);const double Len=Nrm.Size();if(Len<1)continue;Nrm/=Len;
        const double Wind=Nrm.Z>=0?1:-1;const FVector Up=Nrm*Wind;
        if(Up.Z<.15||Up.Z>.995)continue;                      // vertical faces / flat parts: no eave
        for(int32 E=0;E<3;++E) {
            const FVector A=V[T*3+E],B=V[T*3+(E+1)%3],C=V[T*3+(E+2)%3];
            if(Count.FindRef(EdgeKey(Q(A),Q(B)))!=1)continue;
            int32 EA,EB;double TA,TB;if(!OnRing(A,EA,TA)||!OnRing(B,EB,TB))continue;
            if(EA!=EB){ // a corner vertex can match the neighbouring edge: re-express on the shared edge
                if(TA>.98&&(EA+1)%N==EB){EA=EB;TA=0;}else if(TB<.02&&(EA+1)%N==EB){EB=EA;TB=1;}
                else if(TA<.02&&(EB+1)%N==EA){EA=EB;TA=1;}else if(TB>.98&&(EB+1)%N==EA){EB=EA;TB=0;}
            }
            if(EA!=EB||R->DepthCm[EA]<5)continue;
            // the edge must face outward: the third vertex lies inside
            if(FVector2D::DotProduct(FVector2D(C-A),Out[EA])>0)continue;
            auto Ext=[&](const FVector& P,int32 Edge,double Tt){const FVector2D O=Offset(Edge,Tt);return FVector(P.X+O.X,P.Y+O.Y,P.Z-(Up.X*O.X+Up.Y*O.Y)/Up.Z);};
            const FVector A2=Ext(A,EA,TA),B2=Ext(B,EB,TB);
            auto TriAdd=[&](TArray<FVector>& VV,TArray<int32>& TT,TArray<FVector2D>& UU,const FVector& X,const FVector& Y,const FVector& Z,const FVector& Want){
                const bool Flip=FVector::DotProduct(FVector::CrossProduct(Y-X,Z-X),Want)<0;
                for(const FVector& P:{X,Flip?Z:Y,Flip?Y:Z}){TT.Add(VV.Num());VV.Add(P);UU.Add(FVector2D(P.X/200,P.Y/200));}
            };
            // eave top (roof plane; winding as the roof)
            const FVector Want=Nrm;
            TriAdd(V,Tri,UV,A,B,B2,Want);TriAdd(V,Tri,UV,A,B2,A2,Want);
            // fascia (vertical, facing out) and soffit (horizontal, facing down) back to the wall
            const FVector OutN(Out[EA].X,Out[EA].Y,0),Dn(0,0,R->FasciaCm);
            TriAdd(FV,FTri,FUV,A2,B2,B2-Dn,OutN);TriAdd(FV,FTri,FUV,A2,B2-Dn,A2-Dn,OutN);
            // soffit parallel to the eave top, one fascia depth below it (raked soffit), from the wall face to the fascia
            TriAdd(FV,FTri,FUV,A-Dn,B-Dn,B2-Dn,-Up);TriAdd(FV,FTri,FUV,A-Dn,B2-Dn,A2-Dn,-Up);
            ++Added;
        }
    }
    return Added;
}
}
