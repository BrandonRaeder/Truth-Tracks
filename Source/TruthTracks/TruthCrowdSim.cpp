// Original MIT. See TruthCrowdSim.h.
#include "TruthCrowdSim.h"

namespace truthcrowd {
namespace {
constexpr double HashCell=2.0;
double Cross2(const FVector2D& A,const FVector2D& B){return A.X*B.Y-A.Y*B.X;}
FVector2D Perp(const FVector2D& D){return FVector2D(-D.Y,D.X);} // left normal
double WrapPi(double A){return FMath::UnwindRadians(A);}
// Realistic clothing palettes (linear RGB).
const float Shirts[][3]={{.02f,.02f,.025f},{.6f,.6f,.58f},{.75f,.74f,.7f},{.18f,.18f,.19f},{.03f,.05f,.12f},{.1f,.15f,.25f},{.25f,.05f,.05f},{.45f,.38f,.27f},
    {.12f,.25f,.12f},{.55f,.25f,.05f},{.4f,.08f,.2f},{.28f,.3f,.33f},{.65f,.55f,.1f},{.08f,.3f,.4f},{.45f,.45f,.5f},{.2f,.1f,.05f}};
const float Trousers[][3]={{.03f,.05f,.1f},{.05f,.09f,.18f},{.02f,.02f,.02f},{.15f,.15f,.16f},{.32f,.27f,.18f},{.08f,.08f,.09f},{.22f,.2f,.17f},{.1f,.13f,.2f}};
const float Skins[][3]={{.62f,.44f,.34f},{.55f,.36f,.26f},{.45f,.28f,.19f},{.33f,.19f,.12f},{.22f,.12f,.07f},{.13f,.07f,.04f},{.58f,.42f,.3f},{.4f,.26f,.16f}};
const float Hairs[][3]={{.01f,.008f,.006f},{.03f,.018f,.01f},{.07f,.04f,.02f},{.2f,.13f,.06f},{.35f,.27f,.15f},{.25f,.24f,.23f},{.015f,.012f,.01f}};
const float Shoes[][3]={{.015f,.015f,.015f},{.6f,.6f,.6f},{.1f,.06f,.03f},{.05f,.05f,.06f},{.25f,.25f,.27f}};
// v2: outerwear (coats/jackets/cardigans), greying hair, eyes, accessories (linear RGB).
const float Outers[][3]={{.02f,.02f,.022f},{.04f,.05f,.09f},{.3f,.22f,.13f},{.12f,.12f,.12f},{.09f,.11f,.07f},{.22f,.04f,.04f},{.38f,.36f,.33f},{.06f,.04f,.03f},{.05f,.12f,.2f},{.45f,.3f,.15f}};
const float GreyHairs[][3]={{.3f,.29f,.28f},{.48f,.47f,.45f},{.62f,.61f,.58f},{.18f,.17f,.16f}};
const float Eyes[][3]={{.035f,.02f,.012f},{.06f,.035f,.015f},{.05f,.07f,.1f},{.05f,.06f,.035f}};
const float Accs[][3]={{.02f,.02f,.02f},{.03f,.04f,.08f},{.25f,.06f,.05f},{.3f,.24f,.15f},{.08f,.12f,.07f},{.5f,.5f,.48f},{.12f,.08f,.05f},{.4f,.3f,.05f}};
const float Umbrellas[][3]={{.01f,.01f,.012f},{.02f,.03f,.08f},{.3f,.03f,.03f},{.05f,.12f,.06f},{.5f,.48f,.4f},{.25f,.15f,.3f}};
// v3 regional appearance: skin index (0 very light .. 1 very dark) anchors and natural hair classes (linear RGB).
const float SkinAnchors[6][3]={{.66f,.48f,.38f},{.57f,.40f,.30f},{.46f,.295f,.20f},{.34f,.205f,.125f},{.22f,.125f,.072f},{.12f,.066f,.04f}};
const float HairByClass[5][3]={{.012f,.009f,.007f},{.03f,.018f,.01f},{.075f,.045f,.022f},{.32f,.22f,.11f},{.24f,.075f,.03f}};
const float BlueGreenEyes[3][3]={{.10f,.14f,.20f},{.07f,.11f,.15f},{.08f,.10f,.06f}};
double Normal01(FRng& R){return (R.U()+R.U()+R.U()+R.U()-2.)*1.7320508;} // ~N(0,1) (Irwin-Hall, 4 terms)
// v5: stateless deterministic draw in [0,1) (splitmix64) for per-agent constants that must not shift the agent RNG streams.
double Hash01(uint64 A,uint64 B){uint64 Z=A*0x9E3779B97F4A7C15ULL+B*0xBF58476D1CE4E5B9ULL+0x94D049BB133111EBULL;Z=(Z^(Z>>30))*0xBF58476D1CE4E5B9ULL;Z=(Z^(Z>>27))*0x94D049BB133111EBULL;Z^=Z>>31;return double(Z>>11)*(1.0/9007199254740992.0);}
template<int N> void PickColor(float* Out,const float (&Table)[N][3],FRng& R,float Jitter=.08f){
    const int32 I=R.Int(N);for(int32 C=0;C<3;++C)Out[C]=FMath::Clamp(Table[I][C]*(1.f+Jitter*float(R.Range(-1,1))),0.f,1.f);}
}

const char* const GaitNames[NumGaits]={"walk","jog","run","sprint","sneak","crawl","limp"};
const float GaitSpeed[NumGaits][2]={{1.1f,1.6f},{2.2f,3.0f},{3.4f,4.6f},{5.8f,7.4f},{.45f,.8f},{.3f,.5f},{.6f,.95f}};

// ------------------------------------------------------------------------------------------------ nav
bool FNav::VehicleConflict(int32 Edge,double T0,double T1) const {
    if(!Conflicts.IsValidIndex(Edge))return false;
    for(const FVector2D& Win:Conflicts[Edge])if(Win.X<T1&&Win.Y>T0)return true;
    return false;
}

void FNav::Finalize() {
    Adjacent.SetNum(Nodes.Num());NodeRadius.Init(0.f,Nodes.Num());
    for(int32 I=0;I<Nodes.Num()&&I<PreparedNodeRadius.Num();++I)NodeRadius[I]=FMath::Clamp(PreparedNodeRadius[I],0.f,3.f);
    for(int32 E=0;E<Edges.Num();++E) {
        auto& Ed=Edges[E];const FVector2D D=Nodes[Ed.B]-Nodes[Ed.A];Ed.Length=FMath::Max(.05,D.Size());Ed.Dir=D/Ed.Length;
        Adjacent[Ed.A].Add(E);Adjacent[Ed.B].Add(E);
        // Prepared files carry the true free-disc radius (clearance to buildings/water/road); only older files without it
        // fall back to the corridor half-widths (which can overstate the clearance at corners).
        if(!PreparedNodeRadius.Num()){const float R=FMath::Min(2.5f,FMath::Min(Ed.LW,Ed.RW));
            NodeRadius[Ed.A]=FMath::Max(NodeRadius[Ed.A],R);NodeRadius[Ed.B]=FMath::Max(NodeRadius[Ed.B],R);}
    }
    CrossNode.Init(0,Nodes.Num());for(const auto& Ed:Edges)if(Ed.Kind==EKind::Crossing){CrossNode[Ed.A]=1;CrossNode[Ed.B]=1;}
    Component.Init(-1,Nodes.Num());int32 Next=0;
    for(int32 S=0;S<Nodes.Num();++S){if(Component[S]>=0)continue;TArray<int32> Stack={S};Component[S]=Next;
        while(Stack.Num()){const int32 N=Stack.Pop(EAllowShrinking::No);for(int32 E:Adjacent[N]){const int32 O=Edges[E].A==N?Edges[E].B:Edges[E].A;if(Component[O]<0){Component[O]=Next;Stack.Add(O);}}}++Next;}
    double MinX=1e30,MinY=1e30,MaxX=-1e30,MaxY=-1e30;
    for(const auto& N:Nodes){MinX=FMath::Min(MinX,N.X);MinY=FMath::Min(MinY,N.Y);MaxX=FMath::Max(MaxX,N.X);MaxY=FMath::Max(MaxY,N.Y);}
    GX0=MinX-10;GY0=MinY-10;GW=FMath::Max(1,int32((MaxX-GX0+10)/GCell)+1);GH=FMath::Max(1,int32((MaxY-GY0+10)/GCell)+1);
    EdgeCells.SetNum(GW*GH);ObstacleCells.SetNum(GW*GH);
    for(int32 E=0;E<Edges.Num();++E) {
        const auto& Ed=Edges[E];const double Pad=FMath::Max(Ed.LW,Ed.RW)+1.;
        const FVector2D A=Nodes[Ed.A],B=Nodes[Ed.B];
        const int32 X0i=FMath::Clamp(int32((FMath::Min(A.X,B.X)-Pad-GX0)/GCell),0,GW-1),X1i=FMath::Clamp(int32((FMath::Max(A.X,B.X)+Pad-GX0)/GCell),0,GW-1);
        const int32 Y0i=FMath::Clamp(int32((FMath::Min(A.Y,B.Y)-Pad-GY0)/GCell),0,GH-1),Y1i=FMath::Clamp(int32((FMath::Max(A.Y,B.Y)+Pad-GY0)/GCell),0,GH-1);
        for(int32 Y=Y0i;Y<=Y1i;++Y)for(int32 X=X0i;X<=X1i;++X)EdgeCells[Y*GW+X].Add(E);
    }
    for(int32 O=0;O<Obstacles.Num();++O){int32 X0i,Y0i,X1i,Y1i;CellRange(Obstacles[O].XY,Obstacles[O].R+1,X0i,Y0i,X1i,Y1i);for(int32 Y=Y0i;Y<=Y1i;++Y)for(int32 X=X0i;X<=X1i;++X)ObstacleCells[Y*GW+X].Add(O);}
}

void FNav::CellRange(const FVector2D& P,double Radius,int32& X0i,int32& Y0i,int32& X1i,int32& Y1i) const {
    X0i=FMath::Clamp(int32((P.X-Radius-GX0)/GCell),0,GW-1);X1i=FMath::Clamp(int32((P.X+Radius-GX0)/GCell),0,GW-1);
    Y0i=FMath::Clamp(int32((P.Y-Radius-GY0)/GCell),0,GH-1);Y1i=FMath::Clamp(int32((P.Y+Radius-GY0)/GCell),0,GH-1);
}

float FNav::HeightAt(const FVector2D& P) const {
    if(W<2||H<2)return 0;
    const double U=FMath::Clamp((P.X-X0)/Cell-.5,0.,W-1.001),V=FMath::Clamp((P.Y-Y0)/Cell-.5,0.,H-1.001);
    const int32 I=int32(U),J=int32(V);const double A=U-I,B=V-J;
    const float Z00=Heights[J*W+I],Z10=Heights[J*W+I+1],Z01=Heights[(J+1)*W+I],Z11=Heights[(J+1)*W+I+1];
    // Kerb steps: bilinear blending between a raised kerb and the road would float feet; prefer the nearest
    // cell when neighbours differ by more than 8 cm.
    const float Lo=FMath::Min(FMath::Min(Z00,Z10),FMath::Min(Z01,Z11)),Hi=FMath::Max(FMath::Max(Z00,Z10),FMath::Max(Z01,Z11));
    if(Hi-Lo>.08f){const int32 NI=A<.5?I:I+1,NJ=B<.5?J:J+1;return Heights[NJ*W+NI];}
    return float((Z00*(1-A)+Z10*A)*(1-B)+(Z01*(1-A)+Z11*A)*B);
}

bool FNav::InCorridor(int32 E,const FVector2D& P,float R) const {
    const auto& Ed=Edges[E];const FVector2D D=P-Nodes[Ed.A];const double T=FVector2D::DotProduct(D,Ed.Dir);
    if(T>=0&&T<=Ed.Length){const double Lat=Cross2(Ed.Dir,D);const double L=Ed.LW-R,Rr=Ed.RW-R;
        if(L+Rr<0)return FMath::Abs(Lat-(Ed.LW-Ed.RW)*.5)<.05;return Lat<=L&&Lat>=-Rr;}
    const int32 N=T<0?Ed.A:Ed.B;return FVector2D::Distance(P,Nodes[N])<=FMath::Max(0.f,NodeRadius[N]-R);
}

bool FNav::Walkable(const FVector2D& P,float R,int32 Hint,int32* OutEdge) const {
    if(Hint>=0&&InCorridor(Hint,P,R)){if(OutEdge)*OutEdge=Hint;return true;}
    const int32 X=FMath::Clamp(int32((P.X-GX0)/GCell),0,GW-1),Y=FMath::Clamp(int32((P.Y-GY0)/GCell),0,GH-1);
    for(int32 E:EdgeCells[Y*GW+X])if(InCorridor(E,P,R)){if(OutEdge)*OutEdge=E;return true;}
    return false;
}

FVector2D FNav::Constrain(const FVector2D& P,float R,int32 Hint,int32& OutEdge) const {
    if(Walkable(P,R,Hint,&OutEdge))return P;
    int32 X0i,Y0i,X1i,Y1i;CellRange(P,3.,X0i,Y0i,X1i,Y1i);
    double Best=1e30;FVector2D BestP=P;int32 BestE=Hint;
    auto Try=[&](int32 E){
        const auto& Ed=Edges[E];const FVector2D D=P-Nodes[Ed.A];
        const double T=FMath::Clamp(FVector2D::DotProduct(D,Ed.Dir),0.,Ed.Length);double Lat=Cross2(Ed.Dir,D);
        const double L=Ed.LW-R-.01,Rr=Ed.RW-R-.01;Lat=L+Rr<0?(Ed.LW-Ed.RW)*.5:FMath::Clamp(Lat,-Rr,L);
        const FVector2D Q=Nodes[Ed.A]+Ed.Dir*T+Perp(Ed.Dir)*Lat;const double Dd=FVector2D::DistSquared(P,Q);
        if(Dd<Best){Best=Dd;BestP=Q;BestE=E;}
        // Corner discs at both end nodes are walkable too (InCorridor accepts them): project onto them as well, so an
        // agent leaving a corner disc is not thrown onto a distant corridor rectangle.
        for(const int32 Nd:{Ed.A,Ed.B}){const double Rd=NodeRadius[Nd]-R-.01;if(Rd<=0)continue;const FVector2D V=P-Nodes[Nd];const double Lv=V.Size();
            const FVector2D Qd=Lv>Rd?Nodes[Nd]+V/Lv*Rd:P;const double Dn=FVector2D::DistSquared(P,Qd);if(Dn<Best){Best=Dn;BestP=Qd;BestE=E;}}
    };
    if(Hint>=0)Try(Hint);
    for(int32 Y=Y0i;Y<=Y1i;++Y)for(int32 X=X0i;X<=X1i;++X)for(int32 E:EdgeCells[Y*GW+X])Try(E);
    if(BestE<0){double T=0;const int32 E=NearestEdge(P,T);if(E>=0)Try(E);}
    OutEdge=BestE>=0?BestE:FMath::Max(0,Hint);return BestE>=0?BestP:P;
}

int32 FNav::NearestEdge(const FVector2D& P,double& OutT) const {
    int32 X0i,Y0i,X1i,Y1i;CellRange(P,8.,X0i,Y0i,X1i,Y1i);double Best=1e30;int32 BestE=-1;
    auto Try=[&](int32 E){const auto& Ed=Edges[E];const double T=FMath::Clamp(FVector2D::DotProduct(P-Nodes[Ed.A],Ed.Dir),0.,Ed.Length);
        const double D=FVector2D::DistSquared(P,Nodes[Ed.A]+Ed.Dir*T);if(D<Best){Best=D;BestE=E;OutT=T/Ed.Length;}};
    for(int32 Y=Y0i;Y<=Y1i;++Y)for(int32 X=X0i;X<=X1i;++X)for(int32 E:EdgeCells[Y*GW+X])Try(E);
    if(BestE<0)for(int32 E=0;E<Edges.Num();++E)Try(E);
    return BestE;
}

int32 FNav::SignalState(int32 Signal,int32 Phase,double TimeS,double& Remaining) const {
    Remaining=1e9;if(!Signals.IsValidIndex(Signal)||Phase<0||Phase>1)return 1;
    const auto& S=Signals[Signal];const double C=FMath::Fmod(TimeS+S.Offset+1e6*S.Cycle,S.Cycle);
    if(S.TlT.Num()) {
        // Scene-published pedestrian timeline folded to one cycle (dataset clock, shared with the vehicle controllers).
        int32 I=S.TlT.Num()-1;for(int32 K=0;K<S.TlT.Num();++K)if(S.TlT[K]<=C+1e-9)I=K;
        const int32 State=S.TlS[I];if(State==0)return 0;
        // Seconds until the next DON'T WALK, scanning forward across the cycle wrap.
        double Acc=0;double T=C;
        for(int32 Step=1;Step<=S.TlT.Num();++Step){const int32 K=(I+Step)%S.TlT.Num();double Next=S.TlT[K];if(Next<=T+1e-9)Next+=S.Cycle*FMath::CeilToDouble((T-Next+1e-9)/S.Cycle);
            Acc+=Next-T;T=Next;if(S.TlS[K]==0){Remaining=Acc;break;}}
        return State;
    }
    double Rel=C-S.Start[Phase];if(Rel<0)Rel+=S.Cycle;
    if(Rel<S.Walk[Phase]){Remaining=S.Walk[Phase]-Rel+S.Flash[Phase];return 1;}
    if(Rel<S.Walk[Phase]+S.Flash[Phase]){Remaining=S.Walk[Phase]+S.Flash[Phase]-Rel;return 2;}
    return 0;
}

// ------------------------------------------------------------------------------------------------ sim
double FSim::Alpha(double TimeS) const {return FMath::Clamp((TimeS-(CurrentTime()-Config.Dt))/Config.Dt,0.,1.);}
int32 FSim::VisibleCount() const {int32 N=0;for(const auto& A:Agents)N+=A.Mode!=EMode::Inside;return N;}
int64 FSim::Checksum() const {int64 S=0;for(const auto& A:Agents)S=S*1000003+int64(A.Pos.X*1000)*31+int64(A.Pos.Y*1000)+int64(A.Mode)+int64(A.Outfit)*7+int64(A.IdlePose)*13+int64(A.Seat+1)*17;return S;}

int32 FSim::PickDest(FRng& R,const FVector2D& From,int32 Comp,bool AllowNear) const {
    double Total=0;TArray<double> Cum;Cum.SetNum(Nav.Dests.Num());
    for(int32 I=0;I<Nav.Dests.Num();++I){const auto& D=Nav.Dests[I];double W=D.Weight;
        if(Comp>=0&&Nav.Component[Nav.Edges[D.Edge].A]!=Comp)W=0;
        const double Dist=FVector2D::Distance(D.XY,From);if(!AllowNear&&Dist<25)W*=.05;
        W*=1./(1.+Dist/450.); // prefer moderate trip lengths
        if(D.Kind==3&&Dist<35)W*=.1;
        Total+=W;Cum[I]=Total;}
    if(Total<=0)return -1;const double X=R.U()*Total;
    for(int32 I=0;I<Cum.Num();++I)if(X<Cum[I])return I;return Cum.Num()-1;
}

bool FSim::PlanRoute(FAgent& A,int32 DestIndex) {
    A.Route.Reset();A.RouteIdx=0;A.ApprovedLeg=-1;A.ProgIdx=0;A.ProgRemain=1e9;A.RunLeg=-2;if(!Nav.Dests.IsValidIndex(DestIndex))return false;
    const auto& D=Nav.Dests[DestIndex];A.Dest=DestIndex;A.Goal=D.XY;
    // v6: an agent standing on the footway end of a crossing corridor (kerb-end disc) plans from the footway edge there: a route that
    // starts on the crossing leg counts as already crossing and was walked regardless of the signal (re-plans at kerb ends).
    if(Nav.Edges[A.Edge].Kind==EKind::Crossing){const int32 Fe=FootwayEdgeAt(A.Pos,A.Radius);if(Fe>=0)A.Edge=Fe;}
    if(D.Kind==1){int32 Out=D.Edge;A.Goal=Nav.Constrain(D.XY+FVector2D(A.Rng.Range(-4,4),A.Rng.Range(-4,4)),.3f,D.Edge,Out);}
    const auto& Cur=Nav.Edges[A.Edge];const auto& Tgt=Nav.Edges[D.Edge];
    const double Along=FMath::Clamp(FVector2D::DotProduct(A.Pos-Nav.Nodes[Cur.A],Cur.Dir),0.,Cur.Length);
    if(A.Edge==D.Edge){A.Route.Add(D.T*Tgt.Length>=Along?A.Edge+1:-(A.Edge+1));return true;}
    auto Cost=[&](const FEdge& E){double F=1;switch(E.Kind){case EKind::Crossing:F=1.25;break;case EKind::Steps:F=1.6;break;case EKind::Plaza:F=.95;break;case EKind::Strip:F=1.08;break;case EKind::Link:F=1.1;break;default:break;}
        return E.Length*F+(E.Kind==EKind::Crossing?4.:0.);};
    const int32 N=Nav.Nodes.Num();TArray<double> G;G.Init(1e30,N);TArray<int32> Prev;Prev.Init(-1,N);TArray<bool> Done;Done.Init(false,N);
    struct FItem{double F;int32 Node;bool operator<(const FItem& O)const{return F<O.F||(F==O.F&&Node<O.Node);}};
    TArray<FItem> Heap;
    auto H=[&](int32 Node){return FVector2D::Distance(Nav.Nodes[Node],D.XY);};
    G[Cur.A]=Along;G[Cur.B]=Cur.Length-Along;Heap.HeapPush({G[Cur.A]+H(Cur.A),Cur.A});Heap.HeapPush({G[Cur.B]+H(Cur.B),Cur.B});
    const double GoalA=D.T*Tgt.Length,GoalB=(1-D.T)*Tgt.Length;double Best=1e30;int32 BestEnd=-1;
    while(Heap.Num()) {
        FItem It;Heap.HeapPop(It,EAllowShrinking::No);if(Done[It.Node])continue;Done[It.Node]=true;
        if(It.F>=Best)break;
        if(It.Node==Tgt.A&&G[It.Node]+GoalA<Best){Best=G[It.Node]+GoalA;BestEnd=Tgt.A;}
        if(It.Node==Tgt.B&&G[It.Node]+GoalB<Best){Best=G[It.Node]+GoalB;BestEnd=Tgt.B;}
        for(int32 E:Nav.Adjacent[It.Node]){if(E==D.Edge)continue;const auto& Ed=Nav.Edges[E];const int32 O=Ed.A==It.Node?Ed.B:Ed.A;
            const double Ng=G[It.Node]+Cost(Ed);if(Ng<G[O]){G[O]=Ng;Prev[O]=E;Heap.HeapPush({Ng+H(O),O});}}
    }
    if(BestEnd<0)return false;
    TArray<int32> Rev;int32 Node=BestEnd;
    Rev.Add(BestEnd==Tgt.A?D.Edge+1:-(D.Edge+1));
    while(Prev[Node]>=0){const int32 E=Prev[Node];const auto& Ed=Nav.Edges[E];const int32 From=Ed.A==Node?Ed.B:Ed.A;Rev.Add(Ed.B==Node?E+1:-(E+1));Node=From;}
    // Node is now Cur.A or Cur.B: first leg walks along the current edge toward it.
    Rev.Add(Node==Cur.B?A.Edge+1:-(A.Edge+1));
    for(int32 I=Rev.Num()-1;I>=0;--I)A.Route.Add(Rev[I]);
    // Remove a duplicated current edge (e.g. route starts by walking A.Edge then the same edge again).
    if(A.Route.Num()>=2&&FMath::Abs(A.Route[0])==FMath::Abs(A.Route[1]))A.Route.RemoveAt(0);
    return true;
}

// Clothing insulation wanted at an air temperature (clo): ~0.3 (shorts/tee) in heat .. ~1.3 (coat) near freezing.
static double CloForTemp(double T){return FMath::Clamp(1.32-.034*(T-2.),.28,1.4);}

void FSim::Dress(FAgent& A,FRng& R,int32 AgeClass,int32 Female) {
    // Body for (sex, age class); stature from global anthropometric priors (no regional tables); scale vs the baked body.
    int32 Body=-1;for(int32 B=0;B<Config.Bodies.Num();++B)if(Config.Bodies[B].AgeClass==AgeClass&&Config.Bodies[B].Female==Female){Body=B;break;}
    if(Body<0)for(int32 B=0;B<Config.Bodies.Num();++B)if(Config.Bodies[B].Female==Female&&Config.Bodies[B].AgeClass==1){Body=B;break;} // v7: same sex first (no body of that age)
    if(Body<0)for(int32 B=0;B<Config.Bodies.Num();++B)if(Config.Bodies[B].AgeClass==AgeClass){Body=B;break;}
    if(Body<0)Body=0;
    const auto& BD=Config.Bodies[Body];A.Body=uint8(Body);
    const double N3=(R.U()+R.U()+R.U()-1.5)*2.; // ~N(0,1) (Irwin-Hall)
    double Stature;
    if(AgeClass==0)Stature=R.Range(1.04,1.46);
    else if(AgeClass==2)Stature=(Female?1.595:1.715)+(Female?.06:.065)*N3;
    else Stature=(Female?1.635:1.765)+(Female?.065:.07)*N3;
    if(Config.bRegional) {
        // v3: national mean stature by sex (NCD-RisC birth cohorts 1996 / 1950), children scaled by the national adult mean.
        if(AgeClass==0)Stature*=Config.StatureCm[1][Female][0]/(Female?163.5:176.5);
        else Stature=(Config.StatureCm[AgeClass][Female][0]+Config.StatureCm[AgeClass][Female][1]*N3)/100.;
    }
    A.StatureM=float(Stature);A.Scale=float(Stature/BD.StatureM);A.bChild=AgeClass==0;
    A.Girth=float(AgeClass==0?R.Range(.92,1.06):AgeClass==2?R.Range(.95,1.14):R.Range(.9,1.12));
    if(Config.bRegional&&AgeClass!=0) {
        // v3: BMI band by national prevalence (NCD-RisC), uniform within the band; girth of the average-weight body ~ sqrt(BMI).
        double X=R.U(),Acc=0;int32 Band=6;for(int32 K=0;K<7;++K){Acc+=Config.BmiP[Female][K];if(X<Acc){Band=K;break;}}
        const double Bmi=FMath::Lerp(Config.BmiBand[Band][0],Config.BmiBand[Band][1],R.U());
        A.Bmi=float(Bmi);A.Girth=float(FMath::Clamp(FMath::Sqrt(Bmi/22.5),.88,1.22));
    }
    A.MorphW=0;
    if(AgeClass!=0&&BD.BmiHeavy>BD.BmiAvg+.1f) {
        // v4: body shape from the heavy-body VAT (MakeHuman maxweight target) instead of uniform width scaling. Morph weight is
        // linear in BMI (calibrated by body volume in the bake), extrapolated up to 3x; only the remainder becomes a width scale.
        double Bmi=A.Bmi;
        if(!Config.bRegional){Bmi=FMath::Clamp(23.5+3.2*Normal01(R),17.,38.);A.Bmi=float(Bmi);}
        const double Span=double(BD.BmiHeavy)-BD.BmiAvg;const double W=FMath::Clamp((Bmi-BD.BmiAvg)/Span,-1.,3.);
        A.MorphW=float(W);A.Girth=float(FMath::Clamp(FMath::Sqrt(Bmi/(BD.BmiAvg+Span*W)),.9,1.12));
    }
    A.Radius=AgeClass==0?.17f:FMath::Clamp(.22f+.04f*(A.Girth*(1.f+.05f*A.MorphW)-.9f)/.22f,.2f,.3f);
    // Outfit: Gaussian match of garment insulation to the clothing temperature; rain outfits (umbrella) only while it rains.
    const double Want=CloForTemp(Config.AirTempC)+.12*(AgeClass==2)+R.Range(-.08,.08);
    const bool Rain=Config.RainAmount>.05&&AgeClass!=0&&R.U()<FMath::Min(.85,.35+.6*Config.RainAmount);
    double Total=0;TArray<double> Wt;Wt.Init(0.,Config.OutfitDefs.Num());
    // v7: several bodies may share the (sex, age class) of the first match (one avatar each): the outfit choice spans all of them.
    auto Cand=[&](int32 B){return B==Body||(Config.Bodies.IsValidIndex(B)&&Config.Bodies[B].Female==BD.Female&&Config.Bodies[B].AgeClass==BD.AgeClass);};
    // v7 textured avatars (fixed skin tone): with the regional appearance model, the avatar choice follows a skin tone drawn from the
    // regional skin mixture (hashed per agent: the RNG sequence of recoloured assets is unchanged).
    double WantSkin=-1;
    if(Config.bRegional&&Config.SkinComps.Num()) {
        bool Tones=false;for(const auto& D:Config.OutfitDefs)Tones|=D.Skin>=0;
        if(Tones){double Tot=0;for(const auto& Cm:Config.SkinComps)Tot+=Cm.W;double Xs=Hash01(uint64(A.Id)*7919+11,uint64(Config.Seed))*Tot;int32 Ci=Config.SkinComps.Num()-1;
            for(int32 K=0;K<Config.SkinComps.Num();++K){Xs-=Config.SkinComps[K].W;if(Xs<=0){Ci=K;break;}}
            WantSkin=FMath::Clamp(Config.SkinComps[Ci].Skin+Config.SkinComps[Ci].Sd*(Hash01(uint64(A.Id)*7919+12,uint64(Config.Seed))*2.-1.)*1.5,0.,1.);}
    }
    for(int32 O=0;O<Config.OutfitDefs.Num();++O){const auto& D=Config.OutfitDefs[O];if(!Cand(D.Body)||D.bRain!=Rain)continue;
        double W=FMath::Exp(-FMath::Square((D.Clo-Want)/.22));if(WantSkin>=0&&D.Skin>=0)W*=FMath::Exp(-FMath::Square((D.Skin-WantSkin)/.2))+1e-3;
        W*=D.Prior;
        if(Config.bAvatarVariety) {
            // v7.1: identical avatars side by side read as clones: strongly avoid the avatar of an already dressed member of the same group,
            // mildly the avatars of the previous six people (initial spawn order; state = the Agents array, replay safe).
            for(int32 K=FMath::Max(0,Agents.Num()-6);K<Agents.Num();++K)if(Agents[K].Body==D.Body&&Agents[K].Id!=A.Id)W*=Agents[K].Group==A.Group?.03:.3;
        }if(Config.RainAmount>.05&&D.bSkirt)W*=.5;Wt[O]=W;Total+=W;}
    if(Total<=0)for(int32 O=0;O<Config.OutfitDefs.Num();++O)if(Cand(Config.OutfitDefs[O].Body)){Wt[O]=1;Total+=1;}
    double X=R.U()*Total;int32 Pick=0;for(int32 O=0;O<Wt.Num();++O){if(Wt[O]<=0)continue;Pick=O;X-=Wt[O];if(X<=0)break;}
    A.Outfit=uint8(Pick);A.bUmbrella=Config.OutfitDefs[Pick].bRain;
    if(Config.OutfitDefs[Pick].Body!=Body){Body=Config.OutfitDefs[Pick].Body;A.Body=uint8(Body);A.Scale=float(A.StatureM/Config.Bodies[Body].StatureM);}
    // Colours: tops 62% neutrals, outerwear dark/neutral, hair greys with age, eyes.
    if(R.U()<.62){const int32 I=R.Int(8);for(int32 C=0;C<3;++C)A.Color[C]=FMath::Clamp(Shirts[I][C]*(1.f+.08f*float(R.Range(-1,1))),0.f,1.f);}else PickColor(A.Color,Shirts,R);
    for(int32 C=0;C<3;++C)A.Color[C]*=.85f;PickColor(A.Color+3,Trousers,R);PickColor(A.Color+6,Skins,R,.05f);
    if(AgeClass==2&&R.U()<.8)PickColor(A.Color+9,GreyHairs,R,.08f);else PickColor(A.Color+9,Hairs,R,.1f);
    PickColor(A.Color+12,Shoes,R,.1f);PickColor(A.Color+15,Outers,R,.1f);PickColor(A.Color+18,Eyes,R,.1f);
    if(Config.OutfitDefs[Pick].bSkirt&&R.U()<.5)PickColor(A.Color+3,Shirts,R); // skirts/dresses: wider colour range
    if(Config.bRegional&&Config.SkinComps.Num()) {
        // v3: skin index and natural hair class from the regional mixture (one component per person, so skin and hair co-vary).
        double Tot=0;for(const auto& C:Config.SkinComps)Tot+=C.W;double Xs=R.U()*Tot;int32 Ci=Config.SkinComps.Num()-1;
        for(int32 K=0;K<Config.SkinComps.Num();++K){Xs-=Config.SkinComps[K].W;if(Xs<=0){Ci=K;break;}}
        const auto& C=Config.SkinComps[Ci];
        A.SkinIndex=float(FMath::Clamp(C.Skin+C.Sd*Normal01(R),0.,1.));
        const double Sx=A.SkinIndex*5.;const int32 Si=FMath::Min(4,int32(Sx));const double Sf=Sx-Si;
        const double Bright=1.+.05*R.Range(-1,1),Red=1.+.04*R.Range(-1,1);
        for(int32 K=0;K<3;++K)A.Color[6+K]=float(FMath::Lerp(double(SkinAnchors[Si][K]),double(SkinAnchors[Si+1][K]),Sf)*Bright*(K==0?Red:1.));
        double H=R.U();int32 Hc=4;for(int32 K=0;K<5;++K){H-=C.Hair[K];if(H<=0){Hc=K;break;}}
        A.HairClass=uint8(Hc);
        if(AgeClass==2&&R.U()<.8)PickColor(A.Color+9,GreyHairs,R,.08f);
        else for(int32 K=0;K<3;++K)A.Color[9+K]=FMath::Clamp(HairByClass[Hc][K]*(1.f+.12f*float(R.Range(-1,1))),0.f,1.f);
        const double PLight=Hc>=3?.55:Hc==2?.2:Hc==1?.06:.02;
        if(R.U()<PLight)PickColor(A.Color+18,BlueGreenEyes,R,.1f);else PickColor(A.Color+18,Eyes,R,.1f);
    }
    // Accessories: hats (sun hats/caps with heat and daylight, beanies in cold), bags/backpacks (adults and children).
    const double T=Config.AirTempC;const double Sun=FMath::Clamp(Config.SunElevationDeg/45.,0.,1.);
    A.Hat=-1;A.Bag=-1;
    if(!A.bUmbrella){const double PBeanie=FMath::Clamp((4.-T)/14.,0.,.45),PSun=Sun*FMath::Clamp((T-20.)/40.,0.,.12),PCap=Sun*.05+.02;
        const double H=R.U();if(H<PBeanie)A.Hat=1;else if(H<PBeanie+PSun)A.Hat=AgeClass==1&&Female&&R.U()<.6?2:0;else if(H<PBeanie+PSun+PCap)A.Hat=0;}
    {const double B=R.U();if(B<(AgeClass==0?.35:AgeClass==1?.16:.04))A.Bag=0;else if(AgeClass!=0&&B<(AgeClass==1?.16:.04)+(Female?.3:.08))A.Bag=1;}
    PickColor(A.AccColor,Accs,R,.1f);PickColor(A.AccColor+3,Accs,R,.1f);
    if(A.bUmbrella)PickColor(A.AccColor,Umbrellas,R,.08f);
    if(A.Hat==1)PickColor(A.AccColor,Outers,R,.15f);
    if(!Config.bHatsFitted)A.Hat=-1; // v7.2 (draws above kept: replay / other appearance unchanged)
}

void FSim::Spawn(FAgent& A,FRng& R,bool Initial) {
    if(Config.Bodies.Num()) {
        const int32 AgeClass=R.U()<.17?2:1;const int32 Female=R.U()<.5?1:0;Dress(A,R,AgeClass,Female);
        A.PrefSpeed=float(FMath::Clamp(1.34+.2*(R.U()+R.U()-1.)*1.6-(AgeClass==2?.2:0.),.75,1.75));
        A.GaitSet=A.PrefSpeed>=1.32f?1:0;A.Stride=Config.Bodies[A.Body].StrideM[A.GaitSet]*A.Scale;A.LaneFrac=float(R.Range(.15,.6));
        A.IdlePose=uint8(R.Int(Config.IdlePoses));A.Facing=R.Range(-PI,PI);
        // v5: personal space while waiting (centre distance = radii + 0.18..0.48 m) and a persistent limp (antalgic gait prior:
        // ~1.2 % of adults, ~5 % of elderly pedestrians; rate multiplier from the scenario flags).
        A.PersonalGap=float(.18+.3*Hash01(uint64(Config.Seed)*7+3,A.Id));
        A.bLimp=Hash01(uint64(Config.Seed)*7+5,A.Id)<(AgeClass==2?.05:.012)*Config.LocoRate[uint8(EGait::Limp)];
        return;
    }
    // Appearance and body (v1 assets: one body, outfits by warmth).
    A.bChild=false;
    A.Scale=float(FMath::Clamp(1.70+.085*(R.U()+R.U()+R.U()-1.5)*2.,Config.MinStatureM,Config.MaxStatureM)/1.75);
    A.Girth=float(R.Range(.9,1.12));
    {const double W=FMath::Clamp(Config.Warmth,0.,1.);const double Shorts=.02+.42*W*W,Short=.15+.45*W,X=R.U();
     A.Outfit=uint8(X<Shorts?2:X<Shorts+Short?0:1);} // a short sleeves, b long sleeves, c shorts
    if(R.U()<.62){const int32 I=R.Int(8);for(int32 C=0;C<3;++C)A.Color[C]=FMath::Clamp(Shirts[I][C]*(1.f+.08f*float(R.Range(-1,1))),0.f,1.f);}else PickColor(A.Color,Shirts,R);
    for(int32 C=0;C<3;++C)A.Color[C]*=.85f;PickColor(A.Color+3,Trousers,R);PickColor(A.Color+6,Skins,R,.05f);PickColor(A.Color+9,Hairs,R,.1f);PickColor(A.Color+12,Shoes,R,.1f);
    if(A.Outfit==1&&R.U()<.3)for(int32 C=0;C<3;++C)A.Color[3+C]=A.Color[C]*.8f; // matching suit
    A.PrefSpeed=float(FMath::Clamp(1.34+.2*(R.U()+R.U()-1.)*1.6,.85,1.75));
    A.GaitSet=A.PrefSpeed>=1.32f?1:0;A.Radius=.22f+.04f*(A.Girth-.9f)/.22f;A.LaneFrac=float(R.Range(.15,.6));
    A.IdlePose=uint8(R.Int(Config.IdlePoses));A.Facing=R.Range(-PI,PI);A.StatureM=A.Scale*1.75f;A.Stride=float(Config.StrideM[A.GaitSet])*A.Scale;
}

void FSim::Init(const FConfig& InConfig) {
    Config=InConfig;Agents.Reset();Groups.Reset();Snapshots.Reset();StepIndex=0;
    FRng R(uint64(uint32(Config.Seed))*7919+17);
    // Edge sampling weights for initial placement.
    TMap<int32,int32> CompDests;for(const auto& D:Nav.Dests)CompDests.FindOrAdd(Nav.Component[Nav.Edges[D.Edge].A])++;
    TArray<double> Cum;double Total=0;
    for(const auto& E:Nav.Edges){const int32* N=CompDests.Find(Nav.Component[E.A]);Total+=E.Length*E.Weight*(E.Kind==EKind::Crossing||!N||*N<2?0.:1.);Cum.Add(Total);}
    auto SampleEdge=[&](){const double X=R.U()*Total;int32 Lo=0,Hi=Cum.Num()-1;while(Lo<Hi){const int32 M=(Lo+Hi)/2;if(Cum[M]>X)Hi=M;else Lo=M+1;}return Lo;};
    int32 Id=0;int32 Spots=0;
    // v6: standing groups only where they leave a passing lane: capacity of each idle spot from the walkable clearance around it (a
    // disc of radius r fits a corridor: r < 0.9 m -> none, 0.9 -> 2, 1.2 -> 4, 1.5 -> 6, 2 -> 8 people). v5 stacked up to 3 groups on a spot,
    // which on a 1 m sidewalk strip blocked it for everyone (walkers gridlocked behind standing clusters).
    TArray<int32> SpotRoom;for(const auto& Sp:Nav.Idle){int32 Cap=0;const float Rs[]={2.f,1.5f,1.2f,.9f};const int32 Cs[]={8,6,4,2};
        for(int32 K=0;K<4&&!Cap;++K)if(Nav.Walkable(Sp.XY,Rs[K]))Cap=Cs[K];SpotRoom.Add(Cap);}
    while(Agents.Num()<Config.Count) {
        const double S=R.U();int32 Size=S<.52?1:S<.82?2:S<.94?3:4;Size=FMath::Min(Size,Config.Count-Agents.Num());
        FGroup G;const int32 GI=Groups.Num();
        const bool Standing=Nav.Idle.Num()>0&&R.U()<.14&&Spots<Nav.Idle.Num()*3;
        const int32 E=SampleEdge();const auto& Ed=Nav.Edges[E];
        const double T=R.Range(.05,.95)*Ed.Length;
        for(int32 M=0;M<Size;++M) {
            FAgent A;A.Id=Id++;A.Group=GI;A.Slot=M;A.Rng=FRng(uint64(uint32(Config.Seed))*1000003+A.Id*7+1);
            Spawn(A,A.Rng,true);
            if(Size>=3&&M>=2&&A.Rng.U()<.55) {
                if(Config.Bodies.Num())Dress(A,A.Rng,0,A.Rng.U()<.5?1:0);
                else{A.bChild=true;A.Scale=float(A.Rng.Range(1.1,1.45)/1.75);A.Radius=.17f;A.Outfit=uint8(A.Rng.Int(3));A.StatureM=A.Scale*1.75f;}
            }
            if(M>0){A.PrefSpeed=Agents.Last().PrefSpeed;A.GaitSet=Agents.Last().GaitSet;}
            A.Stride=(Config.Bodies.Num()?Config.Bodies[A.Body].StrideM[A.GaitSet]:float(Config.StrideM[A.GaitSet]))*A.Scale;
            const double MaxLat=FMath::Max(0.,FMath::Min(Ed.LW,Ed.RW)-A.Radius-.05);
            A.Pos=Nav.Nodes[Ed.A]+Ed.Dir*FMath::Clamp(T-M*.9,0.,Ed.Length)+Perp(Ed.Dir)*R.Range(-MaxLat,MaxLat)*.8;
            A.Edge=E;int32 Out=E;A.Pos=Nav.Constrain(A.Pos,A.Radius,E,Out);A.Edge=Out;
            A.PrevPos=A.Pos;A.GaitDist=A.Rng.Range(0,3);A.PrevGaitDist=A.GaitDist;A.GaitPhase=A.PrevGaitPhase=A.GaitDist/FMath::Max(.2f,A.Stride);
            G.Members.Add(Agents.Num());Agents.Add(MoveTemp(A));
        }
        Groups.Add(G);
        int32 Spot=-1;
        if(Standing){double W=0;for(int32 K=0;K<Nav.Idle.Num();++K)W+=SpotRoom[K]>=Size?Nav.Idle[K].Weight:0.;const double X0=R.U()*W;
            if(W>0){double X=X0;for(int32 K=0;K<Nav.Idle.Num();++K){if(SpotRoom[K]<Size)continue;Spot=K;X-=Nav.Idle[K].Weight;if(X<=0)break;}}}
        if(Spot>=0){++Spots;SpotRoom[Spot]-=Size;EnterStanding(GI,Spot,R.Range(30,240),true);}
        else {
            auto& L=Agents[G.Members[0]];const int32 D=PickDest(L.Rng,L.Pos,Nav.Component[Nav.Edges[L.Edge].A]);
            if(D<0||!PlanRoute(L,D)){EnterStanding(GI,-1,R.Range(20,90),true);continue;}
            for(int32 M=1;M<G.Members.Num();++M){auto& F=Agents[G.Members[M]];F.Route=L.Route;F.Dest=L.Dest;F.Goal=L.Goal;}
            ChooseTripGait(L);
        }
    }
    // v3: some groups start seated on the placed benches / cafe chairs (fully seated, no transition).
    for(int32 D=0;D<Nav.Dests.Num()&&Groups.Num();++D) {
        const auto& Ds=Nav.Dests[D];if(Ds.Kind!=5||R.U()>.55)continue;
        const int32 GI=R.Int(Groups.Num());auto& G=Groups[GI];if(G.bStanding||G.Members.Num()>Ds.SeatEnd-Ds.SeatBegin)continue;
        for(int32 M:G.Members){auto& A=Agents[M];int32 Out=Ds.Edge;A.Pos=Nav.Constrain(Ds.XY,A.Radius,Ds.Edge,Out);A.Edge=Out;A.PrevPos=A.Pos;}
        if(!EnterSeats(GI,D))continue;
        G.Until=CurrentTime()+R.Range(10,250);
        for(int32 M:G.Members){auto& A=Agents[M];if(A.Seat<0)continue;const auto& St=Nav.Seats[A.Seat];A.Mode=EMode::Sit;A.SitDir=1;A.SitT0=CurrentTime()-5;A.bHold=false;
            A.Access=St.Access;A.Pos=A.PrevPos=St.XY;A.Heading=A.PrevHeading=A.Facing;A.IdlePose=A.FromIdlePose=uint8(Config.SitPose);}
    }
    // v4: cyclists (one-member groups) on the cycling network.
    FirstCyclist=Agents.Num();
    if(Nav.CycEdges.Num()&&Config.Bodies.Num())for(int32 K=0;K<Config.Cyclists;++K) {
        FAgent A;A.Id=Id++;A.Group=Groups.Num();A.Slot=0;A.Rng=FRng(uint64(uint32(Config.Seed))*1000003+A.Id*7+1);
        SpawnCyclist(A,A.Rng,true);FGroup G;G.Members.Add(Agents.Num());Agents.Add(MoveTemp(A));Groups.Add(G);
    }
    const int64 Steps=FMath::RoundToInt64(Config.PrerollS/Config.Dt);
    for(int64 I=0;I<Steps;++I)Step();
    Snapshots.Add({StepIndex,Agents,Groups});
}

void FSim::SetIdlePose(FAgent& A,uint8 Pose,double Fade) {
    if(Pose==A.IdlePose)return;
    A.FromIdlePose=A.IdlePose;A.IdlePose=Pose;A.IdleSwitchT=CurrentTime();A.IdleFade=float(Fade);
}

void FSim::EnterStanding(int32 GI,int32 Spot,double Dwell,bool Place) {
    auto& G=Groups[GI];G.bStanding=true;G.Spot=Spot;G.Until=CurrentTime()+Dwell;
    FVector2D C=Agents[G.Members[0]].Pos;
    if(Nav.Idle.IsValidIndex(Spot)){C=Nav.Idle[Spot].XY;}
    G.Center=C;const int32 N=G.Members.Num();
    for(int32 M=0;M<N;++M) {
        auto& A=Agents[G.Members[M]];
        // Walkers arrive in the standing pose; the idle pose then cross-fades in (v3 runtime blends poses).
        if(A.Mode!=EMode::Idle){A.IdlePose=0;A.FromIdlePose=0;}
        A.Mode=EMode::Idle;A.Route.Reset();A.Vel=FVector2D::ZeroVector;A.bHold=false;
        if(Nav.Idle.IsValidIndex(Spot)) {
            const double Ang=2*PI*M/FMath::Max(1,N)+A.Rng.Range(-.3,.3);const double Rad=N==1?A.Rng.Range(.2,.7):.42+.1*N; // v6: single standers off the spot centre (two singles at one spot were coincident)
            int32 Out=A.Edge;const FVector2D Target=Nav.Constrain(C+FVector2D(FMath::Cos(Ang),FMath::Sin(Ang))*Rad,A.Radius,-1,Out);
            if(N==1)A.Facing=A.Rng.Range(-PI,PI);else A.Facing=FMath::Atan2(C.Y-Target.Y,C.X-Target.X);
            // Initial placement (before the pre-roll) puts agents on their spots; later arrivals walk there (no teleport).
            if(Place){A.Pos=Target;A.Edge=Out;A.PrevPos=A.Pos;}else{A.HoldPos=Target;A.bHold=true;}
        }else A.Facing=A.Heading;
        static const uint8 GroupPoses[]={0,1,3,4,4,0},SolePoses[]={0,1,2,2,0,1};
        SetIdlePose(A,N>1?GroupPoses[A.Rng.Int(6)]:SolePoses[A.Rng.Int(6)],.8);A.NextPoseSwitch=CurrentTime()+A.Rng.Range(3,12);
    }
}

bool FSim::EnterSeats(int32 GI,int32 DestIndex) {
    const auto& D=Nav.Dests[DestIndex];auto& G=Groups[GI];const double Now=CurrentTime();
    TArray<int32> Free;
    for(int32 S=D.SeatBegin;S<D.SeatEnd;++S){if(!Nav.Seats.IsValidIndex(S))continue;bool Used=false;for(const auto& O:Agents)if(O.Seat==S){Used=true;break;}if(!Used)Free.Add(S);}
    if(Free.IsEmpty())return false;
    G.bStanding=true;G.bSeated=true;G.bRising=false;G.bBoard=false;G.Spot=-1;G.Until=Now+Agents[G.Members[0]].Rng.Range(40,300);
    // Order members and the chosen seats along the bench axis so the sit-down paths never cross; stagger the starts.
    const FVector2D Axis(-FMath::Sin(double(Nav.Seats[Free[0]].Yaw)),FMath::Cos(double(Nav.Seats[Free[0]].Yaw)));
    auto SortBy=[&](TArray<int32>& L,auto Key){for(int32 I=1;I<L.Num();++I)for(int32 J=I;J>0&&Key(L[J])<Key(L[J-1]);--J){const int32 T=L[J];L[J]=L[J-1];L[J-1]=T;}};
    TArray<int32> Ms=G.Members;
    const int32 NS=FMath::Min(Ms.Num(),Free.Num());
    {TArray<int32> Use;for(int32 I=0;I<NS;++I)Use.Add(Free[I]);Free=Use;}
    SortBy(Free,[&](int32 S){return FVector2D::DotProduct(Nav.Seats[S].XY,Axis);});
    TArray<int32> Seated;for(int32 I=0;I<NS;++I)Seated.Add(Ms[I]);
    SortBy(Seated,[&](int32 M){return FVector2D::DotProduct(Agents[M].Pos,Axis);});
    int32 K=0;
    for(int32 M:G.Members) {
        auto& A=Agents[M];A.Route.Reset();A.Vel=FVector2D::ZeroVector;
        if(A.Mode!=EMode::Idle){A.IdlePose=0;A.FromIdlePose=0;}
        int32 Rank=-1;for(int32 I=0;I<Seated.Num();++I)if(Seated[I]==M)Rank=I;
        if(Rank>=0) {
            // Walk to this seat's own access point first (parallel sit-down paths, no crossing), then sit (Step).
            const int32 S=Free[Rank];const auto& St=Nav.Seats[S];A.Seat=S;A.Mode=EMode::Idle;A.SitDir=0;A.SitT0=Now;++K;
            int32 Out=A.Edge;A.HoldPos=Nav.Constrain(St.Access,A.Radius,St.Edge,Out);A.bHold=true;A.Facing=St.Yaw;A.NextPoseSwitch=Now+1e6;
        }else {
            // No seat left: stand next to the companions.
            A.Mode=EMode::Idle;int32 Out=A.Edge;A.HoldPos=Nav.Constrain(D.XY+FVector2D(A.Rng.Range(-.8,.8),A.Rng.Range(-.8,.8)),A.Radius,D.Edge,Out);A.bHold=true;
            A.Facing=D.Facing;SetIdlePose(A,4,.8);A.NextPoseSwitch=Now+A.Rng.Range(4,14);
        }
    }
    return true;
}

double FSim::NextDwell(int32 DestIndex,double After) const {
    if(!Nav.Dwells.IsValidIndex(DestIndex))return -1;
    double Best=-1;
    for(const FVector2D& W:Nav.Dwells[DestIndex]){if(W.Y<After+2.)continue;const double T=FMath::Max(W.X,After);if(Best<0||T<Best)Best=T;}
    return Best;
}

void FSim::EnterQueue(int32 GI,int32 DestIndex) {
    const auto& D=Nav.Dests[DestIndex];auto& G=Groups[GI];const double Now=CurrentTime();
    const TArray<FVector2D>* Slots=Nav.QueueSlots.IsValidIndex(DestIndex)&&Nav.QueueSlots[DestIndex].Num()?&Nav.QueueSlots[DestIndex]:nullptr;
    if(!Slots) {
        EnterStanding(GI,-1,Agents[G.Members[0]].Rng.Range(20,240));G.bBoard=true;
        for(int32 M:G.Members)Agents[M].Facing=D.Facing+Agents[M].Rng.Range(-.5,.5);
        return;
    }
    int32 Rank=0;for(const auto& O:Agents)Rank+=O.QueueDest==DestIndex&&O.Mode!=EMode::Inside;
    const int32 Rank0=Rank;
    G.bStanding=true;G.bBoard=true;G.bSeated=false;G.Spot=-1;
    for(int32 M=0;M<G.Members.Num();++M) {
        auto& A=Agents[G.Members[M]];
        if(A.Mode!=EMode::Idle){A.IdlePose=0;A.FromIdlePose=0;}
        A.Mode=EMode::Idle;A.Route.Reset();A.Vel=FVector2D::ZeroVector;A.QueueDest=DestIndex;A.QueueSeq=StepIndex*16+M;
        const int32 Sl=FMath::Min(Rank,Slots->Num()-1);
        FVector2D Q=(*Slots)[Sl];if(Rank>=Slots->Num())Q+=FVector2D(A.Rng.Range(-.6,.6),A.Rng.Range(-.6,.6)); // queue full: wait around its end
        ++Rank;
        int32 Out=A.Edge;A.HoldPos=Nav.Constrain(Q,A.Radius,D.Edge,Out);A.bHold=true;A.Facing=D.Facing+A.Rng.Range(-.25,.25);
        static const uint8 QueuePoses[]={0,1,2,0,1,3};SetIdlePose(A,QueuePoses[A.Rng.Int(6)],.8);A.NextPoseSwitch=Now+A.Rng.Range(4,14);
    }
    // Board on the next replayed bus dwell at this stop (front of the queue first), else after a random wait.
    const double Bus=NextDwell(DestIndex,Now+2.);
    G.Until=Bus>=0?Bus+1.+1.1*Rank0:Now+Agents[G.Members[0]].Rng.Range(20,240);
}

void FSim::CompactQueue(int32 DestIndex) {
    if(!Nav.QueueSlots.IsValidIndex(DestIndex)||Nav.QueueSlots[DestIndex].IsEmpty())return;
    const auto& Slots=Nav.QueueSlots[DestIndex];
    TArray<int32> Q;for(int32 I=0;I<Agents.Num();++I)if(Agents[I].QueueDest==DestIndex&&Agents[I].Mode!=EMode::Inside)Q.Add(I);
    for(int32 I=1;I<Q.Num();++I)for(int32 J=I;J>0&&Agents[Q[J]].QueueSeq<Agents[Q[J-1]].QueueSeq;--J){const int32 T=Q[J];Q[J]=Q[J-1];Q[J-1]=T;}
    for(int32 R=0;R<Q.Num()&&R<Slots.Num();++R){auto& A=Agents[Q[R]];int32 Out=A.Edge;A.HoldPos=Nav.Constrain(Slots[R],A.Radius,A.Edge,Out);A.bHold=true;}
}

bool FSim::OnCrossingMayGo(const FAgent& A,int32 CrossEdge,double ToEnd) const {
    // v4: an agent pushed up to 2.5 m onto a crossing without approval only continues if it could have started there (signal
    // time left for the rest of the chain, no replayed traffic / cyclists); otherwise it steps back to the kerb.
    // v6: only when really out on the carriageway: OSM crossing ways often start on the footway (several metres of the first piece lie
    // over the sidewalk), and walkers there were waved through on DON'T WALK.
    const auto& CE=Nav.Edges[CrossEdge];const double Now=CurrentTime();
    // (and not on raised ground: the carriageway lies below both kerb-end nodes of the crossing)
    if(ToEnd<-2.5&&!FootwayAt(A.Pos,.05f)&&Nav.HeightAt(A.Pos)<FMath::Min(Nav.HeightAt(Nav.Nodes[CE.A]),Nav.HeightAt(Nav.Nodes[CE.B]))-.04f)return true;
    double CL=0;for(int32 K=A.PendingLeg;K>=0&&K<A.Route.Num();++K){const auto& Ek=Nav.Edges[FMath::Abs(A.Route[K])-1];if(Ek.Kind!=EKind::Crossing||Ek.Signal!=CE.Signal)break;CL+=Ek.Length;}
    if(CE.Signal>=0){double Rem;const int32 St=Nav.SignalState(CE.Signal,CE.Phase,Now,Rem);if(St==0||Rem<(CL+ToEnd)/FMath::Max(.8,A.PrefSpeed*.9))return false;}
    return CrossingClear(A,A.PendingLeg,0.,0.);
}

bool FSim::CrossingClear(const FAgent& A,int32 FromLeg,double DistToKerb,double Spread) const {
    if((!Nav.bVehicles&&Nav.PedCycle.IsEmpty())||!A.Route.IsValidIndex(FromLeg))return true;
    const double Now=CurrentTime();const double V=FMath::Max(.8,A.PrefSpeed*.9);double Acc=FMath::Max(0.,DistToKerb);
    for(int32 K=FromLeg;K<A.Route.Num();++K) {
        const int32 E=FMath::Abs(A.Route[K])-1;const auto& Ei=Nav.Edges[E];if(Ei.Kind!=EKind::Crossing||Ei.Signal!=Nav.Edges[FMath::Abs(A.Route[FromLeg])-1].Signal)break;
        // Gap acceptance: no replayed vehicle in the crossing zone from 1.5 s before arrival to 2 s after the last member clears it.
        if(Nav.VehicleConflict(E,Now+Acc/V-1.5,Now+(Acc+Ei.Length+Spread+.6)/V+2.))return false;
        if(!CyclistsClear(E,Now+Acc/V-1.5,Now+(Acc+Ei.Length+Spread+.6)/V+1.5))return false; // v4: approaching cyclists
        Acc+=Ei.Length;
    }
    return true;
}

void FSim::LeaveStanding(int32 GI) {
    auto& G=Groups[GI];const double Now=CurrentTime();
    if(G.bSeated&&!G.bRising) {
        // Stand up (1.2 s pose/position transition back to the access point), then leave.
        for(int32 M:G.Members){auto& A=Agents[M];if(A.Mode==EMode::Sit){A.SitDir=-1;A.SitT0=Now;SetIdlePose(A,0,1.2);}}
        G.bRising=true;G.Until=Now+1.25;return;
    }
    if(G.bSeated){for(int32 M:G.Members){auto& A=Agents[M];if(A.Mode==EMode::Sit){A.Mode=EMode::Idle;A.Pos=A.Access;}A.Seat=-1;A.SitDir=0;A.bHold=false;}G.bSeated=G.bRising=false;}
    G.bStanding=false;auto& L=Agents[G.Members[0]];
    for(int32 M:G.Members)Agents[M].bHold=false;
    if(G.bBoard) {
        // Transit riders board (leave the scene) and re-emerge later from another entrance/exit/stop.
        G.bBoard=false;int32 Stop=-1;
        for(int32 M:G.Members){Agents[M].Mode=EMode::Inside;Agents[M].Vel=FVector2D::ZeroVector;if(Agents[M].QueueDest>=0)Stop=Agents[M].QueueDest;Agents[M].QueueDest=-1;}
        L.Timer=Now+L.Rng.Range(60,300);if(Stop>=0)CompactQueue(Stop);return;
    }
    const int32 D=PickDest(L.Rng,L.Pos,Nav.Component[Nav.Edges[L.Edge].A]);
    if(D<0||!PlanRoute(L,D)){G.bStanding=true;G.Until=CurrentTime()+30;return;}
    for(int32 M=0;M<G.Members.Num();++M){auto& A=Agents[G.Members[M]];A.Mode=EMode::Walk;SetIdlePose(A,0,.6);if(M){A.Route=L.Route;A.RouteIdx=0;A.ApprovedLeg=-1;A.PendingLeg=-1;A.Dest=L.Dest;A.Goal=L.Goal;}}
    ChooseTripGait(L);
}

void FSim::Emerge(int32 GI) {
    auto& G=Groups[GI];auto& L=Agents[G.Members[0]];
    // Re-enter from a weighted entrance/exit point.
    int32 Src=-1;for(int32 Try=0;Try<6&&Src<0;++Try){const int32 D=PickDest(L.Rng,L.Pos,-1,true);if(D>=0&&Nav.Dests[D].Kind!=1&&Nav.Dests[D].Kind!=5)Src=D;}
    if(Src<0){G.bStanding=false;L.Timer=CurrentTime()+10;return;}
    const auto& S=Nav.Dests[Src];
    // v4: emerge only into free space (a door blocked by standing or passing people delays the group by 1 s).
    for(int32 M=0;M<G.Members.Num();++M){const double Ang=S.Facing+PI+(M-(G.Members.Num()-1)*.5)*.9;int32 Oe=S.Edge;
        const FVector2D Q=Nav.Constrain(S.XY+FVector2D(FMath::Cos(Ang),FMath::Sin(Ang))*(.25+.5*M),Agents[G.Members[M]].Radius,S.Edge,Oe);
        for(const auto& O:Agents){if(O.Mode==EMode::Inside||O.Group==GI)continue;if(FVector2D::DistSquared(O.Pos,Q)<FMath::Square(O.Radius+.62)){L.Timer=CurrentTime()+1.;return;}}}
    for(int32 M=0;M<G.Members.Num();++M){auto& A=Agents[G.Members[M]];
        const double Ang=S.Facing+PI+(M-(G.Members.Num()-1)*.5)*.9;A.Pos=S.XY+FVector2D(FMath::Cos(Ang),FMath::Sin(Ang))*(.25+.5*M)+FVector2D(A.Rng.Range(-.1,.1),A.Rng.Range(-.1,.1));
        int32 Out=S.Edge;A.Pos=Nav.Constrain(A.Pos,A.Radius,S.Edge,Out);A.Edge=Out;
        A.PrevPos=A.Pos;A.Vel=FVector2D::ZeroVector;A.Mode=EMode::Walk;A.Heading=A.PrevHeading=S.Facing+PI;}
    const int32 D=PickDest(L.Rng,L.Pos,Nav.Component[Nav.Edges[L.Edge].A]);
    if(D<0||!PlanRoute(L,D)){EnterStanding(GI,-1,20);return;}
    for(int32 M=1;M<G.Members.Num();++M){auto& F=Agents[G.Members[M]];F.Route=L.Route;F.RouteIdx=0;F.ApprovedLeg=-1;F.Dest=L.Dest;F.Goal=L.Goal;}
    ChooseTripGait(L);
}

void FSim::ShareRoute(int32 GI) {
    // v6: members near the leader share its (re)planned route; a member more than 3 m away (held at the other kerb, behind a crowd)
    // plans its own way to the same destination - v5 copied the leader's route, whose first leg started at the leader, and the member
    // walked straight to it (across the carriageway, without a crossing / signal check).
    const auto& G=Groups[GI];if(G.Members.Num()<2)return;const FAgent& L=Agents[G.Members[0]];
    for(int32 M=1;M<G.Members.Num();++M){auto& F=Agents[G.Members[M]];
        if(FVector2D::Distance(F.Pos,L.Pos)>3.&&PlanRoute(F,L.Dest)){F.Goal=L.Goal;F.PendingLeg=-1;continue;}
        F.Route=L.Route;F.RouteIdx=0;F.ApprovedLeg=-1;F.PendingLeg=-1;F.Dest=L.Dest;F.Goal=L.Goal;}
}

FVector2D FSim::Carrot(FAgent& A,double Look,int32& OutEdge,bool& AtCrossing,int32& CrossingEdge,double& DistToEnd) {
    AtCrossing=false;CrossingEdge=-1;DistToEnd=1e9;
    if(A.Route.IsEmpty()){OutEdge=A.Edge;DistToEnd=FVector2D::Distance(A.Pos,A.Goal);return A.Goal;}
    // Advance the route index while the agent has passed the end of the current leg.
    auto Leg=[&](int32 I,int32& E,FVector2D& From,FVector2D& To,bool& Fwd){const int32 S=A.Route[I];E=FMath::Abs(S)-1;Fwd=S>0;const auto& Ed=Nav.Edges[E];From=Nav.Nodes[Fwd?Ed.A:Ed.B];To=Nav.Nodes[Fwd?Ed.B:Ed.A];};
    int32 E;FVector2D From,To;bool Fwd;
    while(A.RouteIdx<A.Route.Num()-1) {
        Leg(A.RouteIdx,E,From,To,Fwd);const FVector2D D=(To-From).GetSafeNormal();const double L=FVector2D::Distance(From,To);
        const double U=FVector2D::DotProduct(A.Pos-From,D);
        // v6: on a crossing leg, within the far end node's footway disc (<= 1 m) counts as at its end: a member copying a route that begins with
        // the crossing it already stands at the far end of took the crossing's start (across the road) as its next target.
        const double Adv=Nav.Edges[E].Kind!=EKind::Crossing?.35:FMath::Max(.35,FMath::Min(1.,double(Nav.FootDisc(Fwd?Nav.Edges[E].B:Nav.Edges[E].A))));
        if(U>=L-Adv||FVector2D::Distance(A.Pos,To)<FMath::Max(.6,Adv))++A.RouteIdx;else break;
    }
    Leg(A.RouteIdx,E,From,To,Fwd);
    const bool Last=A.RouteIdx==A.Route.Num()-1;
    FVector2D D=(To-From).GetSafeNormal();double L=FVector2D::Distance(From,To);double U=FMath::Clamp(FVector2D::DotProduct(A.Pos-From,D),0.,L);
    if(Last){const auto& Ed=Nav.Edges[E];const double GoalU=Fwd?Nav.Dests[A.Dest].T*Ed.Length:(1-Nav.Dests[A.Dest].T)*Ed.Length;L=FMath::Max(U,GoalU);}
    DistToEnd=L-U;A.LegRemain=L-U;
    // Next leg a crossing? report its entry for signal logic.
    // Next crossing chain along the route (looks past short link legs): report its first leg and the distance to its kerb
    // start (negative once on it). Legs already approved (crossing started on WALK) and mid-chain legs are not reported.
    {double Acc=L-U;
     for(int32 I=A.RouteIdx;I<A.Route.Num()&&I<=A.RouteIdx+6;++I) {
        const int32 EI=FMath::Abs(A.Route[I])-1;const auto& Ei=Nav.Edges[EI];
        if(Ei.Kind==EKind::Crossing) {
            // v4: a crossing piece controlled by a different signal than the previous piece (median island) starts a new chain.
            const auto& Pv=Nav.Edges[FMath::Abs(A.Route[FMath::Max(0,I-1)])-1];
            const bool ChainStart=I==0||Pv.Kind!=EKind::Crossing||Pv.Signal!=Ei.Signal;
            // An approval expires when the agent has not stepped onto the crossing within 2.5 s (it re-checks signal and traffic).
            const bool Stale=A.ApprovedLeg==I&&I>=A.RouteIdx&&(I>A.RouteIdx||U<.3)&&CurrentTime()-A.ApprovedT>2.5;
            if(ChainStart&&(A.ApprovedLeg!=I||Stale)){AtCrossing=true;CrossingEdge=EI;A.PendingLeg=I;DistToEnd=I==A.RouteIdx?-U:Acc;break;}
        }
        if(I>A.RouteIdx){Acc+=Ei.Length;}
        if(Acc>20)break; // v5: 20 m (was 6): far enough to decide to run for a WALK phase
     }}
    double Remain=Look;int32 I=A.RouteIdx;double Pos=U;FVector2D P;int32 CE=E;bool CF=Fwd;
    while(true) {
        if(Pos+Remain<=L||I==A.Route.Num()-1){const double S=FMath::Min(Pos+Remain,L);P=From+D*S;break;}
        Remain-=(L-Pos);++I;Leg(I,CE,From,To,CF);D=(To-From).GetSafeNormal();Pos=0;L=FVector2D::Distance(From,To);
        if(I==A.Route.Num()-1){const auto& Ed=Nav.Edges[CE];L=CF?Nav.Dests[A.Dest].T*Ed.Length:(1-Nav.Dests[A.Dest].T)*Ed.Length;}
    }
    if(I==A.Route.Num()-1&&FVector2D::Distance(P,A.Goal)<Look*.5&&Last){OutEdge=E;return A.Goal;}
    // Keep-right lane offset within the carrot leg corridor.
    const auto& Ed=Nav.Edges[CE];const float Left=CF?Ed.LW:Ed.RW,Right=CF?Ed.RW:Ed.LW;
    const double Half=(Left+Right)*.5-A.Radius-.05;
    if(Half>0){const double Centre=(Left-Right)*.5;const double Frac=Ed.Kind==EKind::Crossing?A.LaneFrac*.5:A.LaneFrac;P+=Perp(D)*(Centre-Frac*Half);}
    OutEdge=E;return P;
}

void FSim::BuildHash() {
    if(HW==0){HX0=Nav.GX0;HY0=Nav.GY0;HW=int32(Nav.GW*Nav.GCell/HashCell)+1;HH=int32(Nav.GH*Nav.GCell/HashCell)+1;}
    CellHead.Init(-1,HW*HH);CellNext.Init(-1,Agents.Num());
    for(int32 I=Agents.Num()-1;I>=0;--I){if(Agents[I].Mode==EMode::Inside)continue;
        const int32 X=FMath::Clamp(int32((Agents[I].Pos.X-HX0)/HashCell),0,HW-1),Y=FMath::Clamp(int32((Agents[I].Pos.Y-HY0)/HashCell),0,HH-1);
        CellNext[I]=CellHead[Y*HW+X];CellHead[Y*HW+X]=I;}
}

void FSim::Step() {
    const double Dt=Config.Dt;const double Now=CurrentTime();
    // v5: PrevPedalPhase / PrevLean / PrevWheelRot are carried too (v4 never updated the first two, so the rendered crank phase was
    // lerp(0, phase, alpha): pedals and legs spun back and forth every 20 Hz step - the 'bike moving backwards').
    for(auto& A:Agents){A.PrevPos=A.Pos;A.PrevHeading=A.Heading;A.PrevGaitDist=A.GaitDist;A.PrevMode=A.Mode;A.PrevIdlePose=A.IdlePose;A.PrevGaitSpeed=A.GaitSpeed;
        A.PrevPedalPhase=A.PedalPhase;A.PrevLean=A.Lean;A.PrevWheelRot=A.WheelRot;A.PrevGaitPhase=A.GaitPhase;A.PrevGait=A.Gait;A.PrevRootOff=A.RootOff;A.PrevTurnPhase=A.TurnPhase;A.PrevDirPhase=A.DirPhase;A.PrevCurv=A.Curv;}
    // Group-level events (standing dwell end, inside dwell end).
    for(int32 GI=0;GI<Groups.Num();++GI) {
        auto& G=Groups[GI];if(G.Members.IsEmpty())continue;auto& L=Agents[G.Members[0]];if(L.bCyclist)continue;
        if(L.Mode==EMode::Inside){if(Now>=L.Timer)Emerge(GI);continue;}
        if(G.bStanding&&Now>=G.Until)LeaveStanding(GI);
    }
    RecruitYield();
    BuildHash();
    TArray<FVector2D> NewVel;NewVel.SetNumZeroed(Agents.Num());TArray<int32> Detach;TArray<float> WantV;WantV.SetNumZeroed(Agents.Num());
    for(int32 I=0;I<Agents.Num();++I) {
        auto& A=Agents[I];if(A.Mode==EMode::Inside||A.bCyclist)continue;
        if(A.Mode==EMode::Sit){NewVel[I]=FVector2D::ZeroVector;continue;}
        const auto& G=Groups[A.Group];const bool Leader=A.Slot==0;
        FVector2D Desired=FVector2D::ZeroVector;double Speed=A.PrefSpeed;bool HoldFar=false;
        if(A.Mode==EMode::Idle) {
            if(Now>=A.NextPoseSwitch){static const uint8 GroupPoses[]={0,1,3,4,4,0},SolePoses[]={0,1,2,2,0,1};
                SetIdlePose(A,G.Members.Num()>1?GroupPoses[A.Rng.Int(6)]:SolePoses[A.Rng.Int(6)],.8);A.NextPoseSwitch=Now+A.Rng.Range(4,14);
                if(G.Members.Num()==1&&A.Rng.U()<.3)A.Facing=WrapPi(A.Facing+A.Rng.Range(-.8,.8));}
            // v6: never stand on the carriageway part of a crossing (a group that stopped at a kerb end, a member pushed onto the
            // crossing corridor): step onto the nearest footway point.
            if(!A.bHold&&A.Seat<0&&!FootwayAt(A.Pos,BodyR(A))){FVector2D Q;if(ProjectFootway(A.Pos,BodyR(A)+.05f,Q)){A.HoldPos=Q;A.bHold=true;}}
            // v3: walk to the assigned standing / queue spot instead of being placed there.
            if(A.bHold){const FVector2D E=A.HoldPos-A.Pos;const double D=E.Size();if(D>.12){Desired=E/D*FMath::Min(1.1,D*1.4);HoldFar=D>.3;}
                // Reached the seat access point (or gave up approaching after 8 s): sit down over 1.2 s.
                if(A.Seat>=0&&A.SitDir==0&&(D<.15||Now>A.SitT0+8.)){A.Mode=EMode::Sit;A.SitDir=1;A.SitT0=Now;A.Access=A.Pos;A.bHold=false;
                    SetIdlePose(A,uint8(Config.SitPose),1.2);NewVel[I]=FVector2D::ZeroVector;continue;}}
        }else if(!Leader&&Agents[G.Members[0]].Mode!=EMode::Inside) {
            const auto& L=Agents[G.Members[0]];
            // Formation slot in the leader frame: abreast when the corridor allows, else single file.
            const FVector2D F(FMath::Cos(L.Heading),FMath::Sin(L.Heading));const FVector2D Side=Perp(F);
            const auto& Ed=Nav.Edges[L.Edge];const double Width=Ed.LW+Ed.RW;const int32 N=G.Members.Num();
            FVector2D Slot;
            if(Width>=.7*N+.4&&N<=3){const double Off=(A.Slot%2?-1.:1.)*.68*((A.Slot+1)/2);Slot=L.Pos+Side*Off-F*.12*A.Slot;}
            else if(Width>=1.6){Slot=L.Pos-F*(.75*((A.Slot+1)/2))+Side*(A.Slot%2?-.35:.35);}
            else Slot=L.Pos-F*(.8*A.Slot);
            // v5: children in a walking group now and then run a few metres ahead (2-3 s bursts) and fall back into formation.
            if(A.bChild&&L.Mode==EMode::Walk&&Config.LocoRate[uint8(EGait::Run)]>0) {
                if(A.ChildBurstT<=0)A.ChildBurstT=Now+5.+40.*Hash01(uint64(Config.Seed)*7+11,A.Id);
                else if(Now>=A.ChildBurstT){A.ChildBurstT=Now+A.Rng.Range(30.,90.)/Config.LocoRate[uint8(EGait::Run)];if(A.Rng.U()<.3&&Nav.Edges[L.Edge].Kind!=EKind::Crossing)A.BurstUntil=Now+A.Rng.Range(1.5,3.);}
                if(Now<A.BurstUntil)Slot+=F*3.5;
            }
            // v6: a formation slot off the footway (abreast next to a leader standing / waiting at a kerb end lies over the crossing
            // corridor) moves to the nearest footway point unless the leader is crossing: members no longer drift onto the carriageway.
            if(!(L.Mode==EMode::Walk&&Nav.Edges[L.Edge].Kind==EKind::Crossing)&&!FootwayAt(Slot,BodyR(A))){FVector2D Q;if(ProjectFootway(Slot,BodyR(A)+.05f,Q))Slot=Q;}
            const FVector2D Err=Slot-A.Pos;
            // v5: a member that has fallen > 2 m behind (or a child on a burst) jogs / runs to catch up, then walks again.
            if(A.Gait==EGait::Walk&&L.Mode==EMode::Walk&&((Err.Size()>3.5&&L.Vel.Size()>.8)||Now<A.BurstUntil)&&FVector2D::DotProduct(Err,F)>0)SetGait(A,A.bChild?EGait::Run:EGait::Jog,Now+1.);
            else if(A.Gait!=EGait::Walk&&(Err.Size()<.8||L.Mode!=EMode::Walk)&&Now>=A.GaitUntil&&Now>=A.BurstUntil)SetGait(A,EGait::Walk,1e18);
            const double Mx=A.Gait==EGait::Walk?A.PrefSpeed*1.45:FMath::Max(A.PrefSpeed*1.45,double(A.ModeV));
            Desired=L.Vel+Err*1.3;if(Desired.Size()>Mx)Desired=Desired.GetSafeNormal()*Mx;
            // Fallen behind (e.g. separated by a crowd or a corner): catch up along the shared route, not in a straight line.
            if(Err.Size()>2.5&&A.Route.Num()&&L.Mode==EMode::Walk){int32 CE;bool AC;int32 CX;double TE;const FVector2D Cf=Carrot(A,1.9,CE,AC,CX,TE);
                if((Cf-A.Pos).SizeSquared()>1e-6)Desired=(Cf-A.Pos).GetSafeNormal()*Mx;}
            if(L.Mode!=EMode::Walk&&Err.Size()<.4)Desired=FVector2D::ZeroVector;
            if(L.Mode==EMode::WaitCross){A.WaitDir=L.WaitDir;A.WaitFace=L.WaitFace*.5f;}
            // v4: never hold a formation slot on a crossing (the slot behind a leader waiting at the next kerb can lie on the
            // carriageway): finish the crossing along the shared route first.
            if(Nav.Edges[A.Edge].Kind==EKind::Crossing&&A.Route.Num()&&A.ApprovedLeg>=0){int32 CE2;bool AC2;int32 CX2;double TE2;const FVector2D Cf=Carrot(A,1.9,CE2,AC2,CX2,TE2);
                if((Cf-A.Pos).SizeSquared()>1e-6)Desired=(Cf-A.Pos).GetSafeNormal()*A.PrefSpeed*1.05;}
            const int32 HeldKey=A.Mode==EMode::WaitCross?A.WaitKey:-1; // v6: spot held last step (hysteresis below)
            if(L.Mode==EMode::Idle){A.Mode=EMode::Idle;A.Facing=L.Facing;}
            else{const EMode Was=A.Mode;A.Mode=L.Mode==EMode::WaitCross?EMode::WaitCross:EMode::Walk;if(A.Mode==EMode::Walk&&Was!=EMode::Walk)SetIdlePose(A,0,.6);}
            // v3: a member that has fallen behind does not step onto a crossing on DON'T WALK or into replayed traffic; it waits
            // at the kerb (trailing members may still finish a group crossing on flashing).
            if(A.Mode!=EMode::Idle&&A.Route.Num()) {
                int32 FE;bool FAt;int32 FX;double FTo;Carrot(A,1.9,FE,FAt,FX,FTo);
                if(FAt&&FTo<-1.&&OnCrossingMayGo(A,FX,FTo)){A.ApprovedLeg=A.PendingLeg;A.ApprovedT=CurrentTime();}
                else if(FAt&&FTo<1.4+(HeldKey>=0&&A.Route.IsValidIndex(A.PendingLeg)&&HeldKey==FX*2+(A.Route[A.PendingLeg]>0?0:1)?4.:0.)) {
                    const auto& Ce=Nav.Edges[FX];double Rem;const int32 St=Nav.SignalState(Ce.Signal,Ce.Phase,Now,Rem);
                    // v4: a trailing member only starts if the signal leaves it time to clear the whole (same-signal) chain.
                    double CL=0;for(int32 K=A.PendingLeg;K<A.Route.Num();++K){const auto& Ek=Nav.Edges[FMath::Abs(A.Route[K])-1];if(Ek.Kind!=EKind::Crossing||Ek.Signal!=Ce.Signal)break;CL+=Ek.Length;}
                    const double FNeed=(CL+FMath::Max(0.,FTo))/FMath::Max(.8,A.PrefSpeed*.9);
                    if((Ce.Signal>=0&&(St==0||Rem<FNeed))||!CrossingClear(A,A.PendingLeg,FMath::Max(0.,FTo),0.)) {
                        // v5: a held-back member takes its own waiting spot next to the group (no single-file line onto the kerb).
                        const int32 Sg=A.Route[A.PendingLeg];if(A.WaitKey!=FX*2+(Sg>0?0:1))PickWaitSpot(A,FX,Sg>0?1:-1);
                        double Sp0=0;HoldWaitSpot(A,Desired,Sp0);A.Mode=EMode::WaitCross;
                    }else {A.ApprovedLeg=A.PendingLeg;A.ApprovedT=CurrentTime();}
                }
            }
            if(Err.Size()>25&&L.Mode==EMode::Walk&&A.Dest>=0)Detach.Add(I); // lost the group: continue alone (no teleport)
        }else if(A.Dest<0||A.Route.IsEmpty()) {
            if(!G.bStanding)EnterStanding(A.Group,-1,A.Rng.Range(10,40));
            continue;
        }else {
            // v6: the re-plan keeps the stuck clock running (ProgRemain < 0 = re-baseline without counting as progress); v5 reset it with
            // the new route, so a blocked walker re-planned every 2.5 s forever and the 7 s give-up below never fired (stationary walkers).
            if(A.Stuck>2.5&&A.Stuck<2.5+Dt*1.5){PlanRoute(A,A.Dest);A.ProgRemain=-1;A.LaneFrac*=.3f;ShareRoute(A.Group);}
            // v6: give up after 7 s without progress: head somewhere else (another destination, a different way out of the jam);
            // only stand when nothing is reachable (v5 always stood 4-14 s in place - in a narrow corridor that kept the jam).
            if(A.Stuck>7){A.Stuck=0;const int32 Nd=PickDest(A.Rng,A.Pos,Nav.Component[Nav.Edges[A.Edge].A]);
                if(Nd>=0&&Nd!=A.Dest&&PlanRoute(A,Nd))ShareRoute(A.Group);
                else{EnterStanding(A.Group,-1,A.Rng.Range(4,14));continue;}}
            int32 CarrotEdge;bool AtCrossing;int32 CrossEdge;double ToEnd;
            const FVector2D C=Carrot(A,A.Stuck>2.5?.7:1.9,CarrotEdge,AtCrossing,CrossEdge,ToEnd);
            const bool Arrived=A.RouteIdx>=A.Route.Num()-1&&FVector2D::Distance(A.Pos,A.Goal)<.7;
            if(Arrived) {
                // Wait for group members, then go inside / stand.
                bool Together=true;for(int32 M:G.Members)Together&=FVector2D::Distance(Agents[M].Pos,A.Pos)<3.5;
                if(Together||Now>A.Timer+20) {
                    const auto& D=Nav.Dests[A.Dest];
                    if(D.Kind==3){const int32 Next=PickDest(A.Rng,A.Pos,Nav.Component[Nav.Edges[A.Edge].A]);
                        if(Next>=0&&PlanRoute(A,Next)){for(int32 M=1;M<G.Members.Num();++M){auto& F=Agents[G.Members[M]];F.Route=A.Route;F.RouteIdx=0;F.ApprovedLeg=-1;F.PendingLeg=-1;F.Dest=A.Dest;F.Goal=A.Goal;}ChooseTripGait(A);}
                        else EnterStanding(A.Group,-1,A.Rng.Range(5,20));}
                    else if(D.Kind==1)EnterStanding(A.Group,-1,A.Rng.Range(15,60));
                    else if(D.Kind==4)EnterQueue(A.Group,A.Dest);
                    else if(D.Kind==5){if(!EnterSeats(A.Group,A.Dest))EnterStanding(A.Group,-1,A.Rng.Range(10,40));}
                    else{for(int32 M:G.Members){Agents[M].Mode=EMode::Inside;Agents[M].Vel=FVector2D::ZeroVector;}A.Timer=Now+A.Rng.Range(8,90);}
                    continue;
                }
            }
            // v5 locomotion: mode episodes end; sneaking / crawling never continue up to a kerb; single walkers run (rarely sprint) to
            // catch a WALK phase they could not make walking, or a bus dwelling at their stop.
            {const bool Single=G.Members.Num()==1&&!A.bChild&&Config.Bodies.IsValidIndex(A.Body)&&Config.Bodies[A.Body].AgeClass!=2;
             if(A.Gait!=A.TripGait&&Now>=A.GaitUntil)SetGait(A,A.TripGait,1e18);
             if((A.Gait==EGait::Sneak||A.Gait==EGait::Crawl)&&AtCrossing&&ToEnd<6.)SetGait(A,A.TripGait,1e18);
             const bool Free=Single&&A.Gait==EGait::Walk&&A.TripGait==EGait::Walk&&!A.bUmbrella;
             if(Free&&AtCrossing&&ToEnd>1.4&&ToEnd<22.&&A.RunLeg!=A.PendingLeg&&Nav.Edges[CrossEdge].Signal>=0&&Config.LocoRate[uint8(EGait::Run)]>0) {
                const auto& CE=Nav.Edges[CrossEdge];double Rem;const int32 State=Nav.SignalState(CE.Signal,CE.Phase,Now,Rem);
                double ChainLen=0;for(int32 K=A.PendingLeg;K<A.Route.Num();++K){const auto& Ei=Nav.Edges[FMath::Abs(A.Route[K])-1];if(Ei.Kind!=EKind::Crossing||Ei.Signal!=CE.Signal)break;ChainLen+=Ei.Length;}
                const double RunV=FMath::Lerp(double(GaitSpeed[2][0]),double(GaitSpeed[2][1]),Hash01(uint64(A.Id)*131+2,uint64(Config.Seed)));
                if(State==1&&(ToEnd+ChainLen)/FMath::Max(.8,A.PrefSpeed*.9)>Rem&&(ToEnd+ChainLen)/(RunV*.9)+1.<Rem) {
                    A.RunLeg=A.PendingLeg;
                    if(Hash01(uint64(A.Id)*977+uint64(A.PendingLeg),uint64(Config.Seed)+uint64(StepIndex/40))<.45*Config.LocoRate[uint8(EGait::Run)])SetGait(A,EGait::Run,Now+(ToEnd+ChainLen)/RunV+1.5);
                }
             }
             if(Free&&A.RunLeg!=-3&&A.Dest>=0&&Nav.Dests[A.Dest].Kind==4&&Nav.Dwells.IsValidIndex(A.Dest)) {
                const double Dist=FVector2D::Distance(A.Pos,A.Goal)*1.25;
                if(Dist<90.)for(const FVector2D& W:Nav.Dwells[A.Dest]) {
                    if(W.Y<Now+1.||W.X>Now+Dist/A.PrefSpeed)continue;
                    A.RunLeg=-3; // one decision per trip
                    if(Now+Dist/A.PrefSpeed<W.Y-1.)break; // makes it walking
                    const double H=Hash01(uint64(A.Id)*313+7,uint64(Config.Seed)+uint64(FMath::Max(0.,W.X)));
                    const double RunV=FMath::Lerp(double(GaitSpeed[2][0]),double(GaitSpeed[2][1]),Hash01(uint64(A.Id)*131+2,uint64(Config.Seed)));
                    const double SprV=FMath::Lerp(double(GaitSpeed[3][0]),double(GaitSpeed[3][1]),Hash01(uint64(A.Id)*131+3,uint64(Config.Seed)));
                    if(Now+Dist/RunV<W.Y-2.){if(H<.6*Config.LocoRate[uint8(EGait::Run)])SetGait(A,EGait::Run,Now+Dist/RunV+2.);}
                    else if(Dist<45.&&Now+Dist/SprV<W.Y-1.5&&H<.35*Config.LocoRate[uint8(EGait::Sprint)])SetGait(A,EGait::Sprint,Now+Dist/SprV+1.5);
                    break;
                }
             }
             Speed=ModeSpeed(A);}
            // Signalised crossing: wait at the kerb unless WALK (or already on the crossing).
            if(AtCrossing&&ToEnd<-1.&&OnCrossingMayGo(A,CrossEdge,ToEnd)){{A.ApprovedLeg=A.PendingLeg;A.ApprovedT=CurrentTime();}AtCrossing=false;} // pushed well onto the road: finish crossing
            // v5: signalised crossings are judged from 4.5 m out, so walkers that cannot go take a waiting spot spread along the
            // kerb / back onto the footway instead of all converging on the kerb end of the crossing.
            // v6: hysteresis - a walker already holding a waiting spot for this crossing keeps judging it from up to 4 m further out (the
            // spot lattice reaches ~4.3 m behind the kerb node); v5 dropped it back to Walk as soon as stepping toward its spot carried it
            // past the 1.4 / 4.5 m decision line, so it flickered walk <-> wait_crossing every few frames (velocity reversals, mode labels).
            const bool HoldsSpot=AtCrossing&&A.Mode==EMode::WaitCross&&A.Route.IsValidIndex(A.PendingLeg)&&A.WaitKey==CrossEdge*2+(A.Route[A.PendingLeg]>0?0:1);
            if(AtCrossing&&ToEnd<(Nav.Edges[CrossEdge].Signal>=0?4.5:1.4)+(HoldsSpot?4.:0.)) {
                const auto& CE=Nav.Edges[CrossEdge];double Rem;const int32 State=Nav.SignalState(CE.Signal,CE.Phase,Now,Rem);
                // Whole crossing chain length (split crossings) for the remaining-time test.
                double ChainLen=0;for(int32 K=A.PendingLeg;K<A.Route.Num();++K){const auto& Ei=Nav.Edges[FMath::Abs(A.Route[K])-1];if(Ei.Kind!=EKind::Crossing||Ei.Signal!=CE.Signal)break;ChainLen+=Ei.Length;}
                // Time to clear the crossing, including the trailing members of the group (they follow without their own check),
                // v5: plus the approach to the kerb.
                double Spread=0;for(int32 M:G.Members)Spread=FMath::Max(Spread,FVector2D::Distance(Agents[M].Pos,A.Pos));
                const double Need=(ChainLen+Spread+(G.Members.Num()>1?1.:0.)+FMath::Max(0.,ToEnd))/FMath::Max(.8,ModeSpeed(A)*.9);
                // v3: gap acceptance against the replayed vehicles (all crossings), on top of the pedestrian signal.
                const bool Clear=CrossingClear(A,A.PendingLeg,FMath::Max(0.,ToEnd),Spread+(G.Members.Num()>1?1.:0.));
                bool Go=Clear&&(CE.Signal<0?(A.Mode==EMode::WaitCross&&Now>=A.ReactAt):(State==1&&Rem>Need&&(A.Mode!=EMode::WaitCross||Now>=A.ReactAt)));
                if(CE.Signal<0&&Nav.YieldWins.IsValidIndex(CrossEdge)&&Nav.YieldWins[CrossEdge].Num()) {
                    // v4: unsignalised crossing with scheduled vehicle yield windows: cross inside a window (the replayed vehicles
                    // stop), wait for one that opens within 25 s, otherwise gap-accept as before.
                    if(Nav.YieldActive(CrossEdge,Now,Need))Go=Clear&&(A.Mode!=EMode::WaitCross||Now>=A.ReactAt);
                    else if(Nav.NextYield(CrossEdge,Now)-Now<25.)Go=false;
                }
                if(!Clear&&(CE.Signal<0||State==1))A.YieldWaitS+=float(Dt);
                // v5 scenario flag (default 0): a few single waiting pedestrians cross on DON'T WALK, only when no replayed vehicle or
                // cyclist enters the crossing within a generous margin (regional jaywalking behaviour is a scenario choice, no prior).
                if(!Go&&CE.Signal>=0&&State==0&&Config.JaywalkRate>0&&A.Mode==EMode::WaitCross&&G.Members.Num()==1&&Now-A.WaitSince>3.&&
                   Hash01(uint64(A.Id)*53+uint64(CrossEdge),uint64(Config.Seed)+17)<Config.JaywalkRate&&CrossingClear(A,A.PendingLeg,FMath::Max(0.,ToEnd),8.))Go=true;
                if(!Go){
                    const int32 S=A.Route[A.PendingLeg];
                    if(A.Mode!=EMode::WaitCross){A.Mode=EMode::WaitCross;A.ReactAt=Now+A.Rng.Range(.3,1.6);A.WaitSince=Now;}
                    // v5: own waiting spot (spread along the kerb and back onto the footway, personal space, group members together).
                    if(A.WaitKey!=CrossEdge*2+(S>0?0:1)){PickWaitSpot(A,CrossEdge,S>0?1:-1);if(A.Gait!=EGait::Walk&&A.Gait!=EGait::Limp)SetGait(A,A.TripGait==EGait::Limp?EGait::Limp:EGait::Walk,1e18);}
                    // Reaction to the WALK onset: re-armed while the signal is not WALK (v5: per-agent delay drawn at the spot,
                    // ~0.5-2.5 s, some distracted up to ~4.5 s; v4 used 0.4 + (id % 7) x 0.22 s).
                    if(CE.Signal>=0&&State!=1)A.ReactAt=Now+A.ReactDelay;
                    HoldWaitSpot(A,Desired,Speed);
                }else{const bool Was=A.Mode==EMode::WaitCross;A.Mode=EMode::Walk;if(Was)SetIdlePose(A,0,.6);{A.ApprovedLeg=A.PendingLeg;A.ApprovedT=CurrentTime();}}
            }else if(A.Mode==EMode::WaitCross)A.Mode=EMode::Walk;
            if(A.Mode==EMode::Walk) {
                FVector2D To=C-A.Pos;const double Dd=To.Size();
                // Wait for lagging group members.
                double Lag=0;for(int32 M:G.Members)Lag=FMath::Max(Lag,FVector2D::Distance(Agents[M].Pos,A.Pos));
                // v6: no slowing down for lagging members once cleared onto a crossing (the clearance assumed walking pace; a leader dawdling
                // on the approach entered the carriageway after WALK had ended).
                if(Lag>2.5&&!(A.ApprovedLeg>=0&&A.ApprovedLeg>=A.RouteIdx-1&&A.ApprovedLeg<=A.RouteIdx+1))Speed*=FMath::Max(.45,1.-(Lag-2.5)*.25);
                // Flashing crossings: hurry.
                if(Nav.Edges[A.Edge].Kind==EKind::Crossing&&A.Gait==EGait::Walk)Speed*=1.12;
                else if(Nav.Edges[A.Edge].Kind==EKind::Steps)Speed*=.62; // stairs: shorter, slower steps
                const double Arrive=FMath::Min(1.,FVector2D::Distance(A.Pos,A.Goal)/1.5+.35);
                Desired=Dd>1e-6?To/Dd*Speed*(A.RouteIdx>=A.Route.Num()-1?Arrive:1.):FVector2D::ZeroVector;
            }
        }
        // Social forces (neighbours), obstacles, corridor walls.
        FVector2D Force=FVector2D::ZeroVector;
        const int32 CX=FMath::Clamp(int32((A.Pos.X-HX0)/HashCell),0,HW-1),CY=FMath::Clamp(int32((A.Pos.Y-HY0)/HashCell),0,HH-1);
        const FVector2D MyDir=A.Vel.SizeSquared()>.01?A.Vel.GetSafeNormal():FVector2D(FMath::Cos(A.Heading),FMath::Sin(A.Heading));
        for(int32 Y=FMath::Max(0,CY-2);Y<=FMath::Min(HH-1,CY+2);++Y)for(int32 X=FMath::Max(0,CX-2);X<=FMath::Min(HW-1,CX+2);++X)
        for(int32 J=CellHead[Y*HW+X];J>=0;J=CellNext[J]) {
            if(J==I)continue;const auto& B=Agents[J];FVector2D BP=B.Pos;float BR=B.Radius;
            if(B.bCyclist){const FVector2D Bf(FMath::Cos(B.Heading),FMath::Sin(B.Heading));BP=B.Pos+Bf*FMath::Clamp(FVector2D::DotProduct(A.Pos-B.Pos,Bf),-.75,.75);BR=.33f;}
            const FVector2D Dp=A.Pos-BP;const double Dist=Dp.Size();if(Dist>4.5||Dist<1e-6)continue;
            if(!B.bCyclist)BR=BodyR(B);
            const FVector2D N=Dp/Dist;const bool Same=B.Group==A.Group;const double Rsum=BodyR(A)+BR+(Same?.02:.12);
            const double CosPhi=-FVector2D::DotProduct(N,MyDir);const double Aniso=.35+.65*(1+CosPhi)*.5;
            Force+=N*(Same?.8:2.1)*FMath::Exp((Rsum-Dist)/.28)*Aniso;
            // Anticipatory (time-to-collision) avoidance against non-group walkers.
            if(!Same&&A.Mode==EMode::Walk) {
                const FVector2D Vr=A.Vel-B.Vel;const double Vr2=Vr.SizeSquared();
                if(Vr2>.01){const double Tau=-FVector2D::DotProduct(Dp,Vr)/Vr2;
                    if(Tau>0&&Tau<3.5){FVector2D Closest=Dp+Vr*Tau;double Dc=Closest.Size();
                        if(Dc<Rsum+.35){
                            if(Dc<.05){Closest=-Perp(MyDir)*.05;Dc=.05;} // head-on: pass on the right
                            // Social convention: bias deflection to the right of travel.
                            FVector2D Away=Closest/Dc;if(FVector2D::DotProduct(Away,-Perp(MyDir))<0&&FVector2D::DotProduct(B.Vel,MyDir)<-.2)Away=(Away-Perp(MyDir)*.8).GetSafeNormal();
                            Force+=Away*1.6*(Rsum+.35-Dc)/(Tau+.4);}}}
            }
        }
        {int32 X0i,Y0i,X1i,Y1i;Nav.CellRange(A.Pos,1.5,X0i,Y0i,X1i,Y1i);
         for(int32 Y=Y0i;Y<=Y1i;++Y)for(int32 X=X0i;X<=X1i;++X)for(int32 O:Nav.ObstacleCells[Y*Nav.GW+X]){const auto& Ob=Nav.Obstacles[O];
             const FVector2D Dp=A.Pos-Ob.XY;const double Dist=Dp.Size();if(Dist<1e-6||Dist>2.)continue;Force+=Dp/Dist*3.*FMath::Exp((BodyR(A)+Ob.R+.1-Dist)/.2);}}
        // Corridor wall repulsion on the current edge.
        {const auto& Ed=Nav.Edges[A.Edge];const FVector2D D=A.Pos-Nav.Nodes[Ed.A];const double T=FVector2D::DotProduct(D,Ed.Dir);
         if(T>0&&T<Ed.Length){const double Lat=Cross2(Ed.Dir,D);const FVector2D Nl=Perp(Ed.Dir);
            // v6: a wall only repels when the space just beyond it is not walkable on another corridor (crossing, link, corner disc):
            // at junctions v5 pushed walkers back from the side of their current edge that opens onto the next leg (up to 2x the
            // steering acceleration on 0.25 m half-width strips), so they stalled in front of crossings and corners.
            const double Rb=BodyR(A),Fl=1.2*FMath::Exp((Rb+.25-(Ed.LW-Lat))/.15),Fr=1.2*FMath::Exp((Rb+.25-(Ed.RW+Lat))/.15);
            // Beyond-the-wall test: any non-crossing corridor, or the next legs of the agent's own route (a crossing leg only once cleared
            // to start it) - a wall facing the carriageway keeps repelling waiting / following agents.
            auto Open=[&](const FVector2D& Q){if(FootwayAt(Q,.05f))return true;
                for(int32 K=A.RouteIdx;K<A.Route.Num()&&K<=A.RouteIdx+2;++K){const int32 Ek=FMath::Abs(A.Route[K])-1;
                    if(Nav.Edges[Ek].Kind==EKind::Crossing){bool Ok=A.Mode==EMode::Walk&&A.ApprovedLeg>=0&&A.ApprovedLeg<=K;
                        for(int32 J=FMath::Max(0,A.ApprovedLeg);Ok&&J<=K;++J)Ok=Nav.Edges[FMath::Abs(A.Route[J])-1].Kind==EKind::Crossing;if(!Ok)break;}
                    if(Nav.InCorridor(Ek,Q,.05f))return true;}
                return false;};
            if(Fl>.02&&!Open(A.Pos+Nl*(FMath::Max(0.,Ed.LW-Lat)+.12)))Force+=-Nl*Fl;
            if(Fr>.02&&!Open(A.Pos-Nl*(FMath::Max(0.,Ed.RW+Lat)+.12)))Force+=Nl*Fr;}}
        // v5: a waiting agent standing on its spot only yields to real pushes (social-force ripples between stationary neighbours
        // made v4 waiters jitter / oscillate), and settles.
        const bool OnSpot=A.Mode==EMode::WaitCross&&Desired.SizeSquared()<.0225;
        if(OnSpot)Force*=Force.Size()<.8?.15:.5;
        FVector2D V=A.Vel+((Desired-A.Vel)/.45+Force)*Dt;
        const double Mx=A.Mode==EMode::Idle?(HoldFar?1.2:.35):A.Gait==EGait::Walk?A.PrefSpeed*1.4:FMath::Max(A.PrefSpeed*1.4,ModeSpeed(A)*1.1);if(V.Size()>Mx)V=V.GetSafeNormal()*Mx;
        if(A.Mode==EMode::Idle&&!HoldFar&&Force.Size()<.3)V*=.6;
        if(OnSpot&&Force.Size()<.3)V*=.5;
        // v6 (standing foot slide): people standing still do not creep - below 0.12 m/s a standing agent (idle at its place, settled on
        // a waiting spot) stays put; social forces of neighbours at standing distance no longer drift it at 0.05-0.08 m/s for seconds
        // (its planted feet then slid by up to a metre). Real overlaps are still resolved by the position projection (Separate).
        if(((A.Mode==EMode::Idle&&!HoldFar&&Desired.SizeSquared()<1e-4)||OnSpot)&&V.Size()<.12)V=FVector2D::ZeroVector;
        // v5: free walkers (no strong push) move mostly along their facing: the sideways component is limited to 0.5 m/s plus the
        // push, so steering turns the body (and the planted foot pivots) instead of gliding it sideways; pushes are never limited
        // (dense crowds must still resolve).
        if(A.Mode==EMode::Walk&&Force.Size()<.5) {
            const FVector2D Fh(FMath::Cos(A.Heading),FMath::Sin(A.Heading));const double Vf=FVector2D::DotProduct(V,Fh),Vl=FVector2D::DotProduct(V,Perp(Fh));
            V=Fh*Vf+Perp(Fh)*FMath::Clamp(Vl,-.5,.5);
        }
        NewVel[I]=V;WantV[I]=float(A.Mode==EMode::Walk?Desired.Size():0.);
    }
    // Members that lost their group become single walkers heading to the same destination (deterministic, index order).
    for(int32 I:Detach) {
        auto& A=Agents[I];auto& Old=Groups[A.Group];
        TArray<int32> Keep;for(int32 M:Old.Members)if(M!=I)Keep.Add(M);Old.Members=Keep;
        for(int32 K=0;K<Old.Members.Num();++K)Agents[Old.Members[K]].Slot=K;
        FGroup NG;NG.Members.Add(I);A.Group=Groups.Num();A.Slot=0;Groups.Add(NG);
        if(!PlanRoute(A,A.Dest))EnterStanding(A.Group,-1,A.Rng.Range(5,20));
    }
    for(int32 I=0;I<Agents.Num();++I) {
        auto& A=Agents[I];if(A.Mode==EMode::Inside||A.bCyclist)continue;
        if(A.Mode==EMode::Sit&&Nav.Seats.IsValidIndex(A.Seat)) {
            // Sit down / stand up: 1.2 s smooth move between the corridor access point and the seat (pose cross-fades alongside).
            const double U=FMath::Clamp((Now+Dt-A.SitT0)/1.2,0.,1.);const double Sm=U*U*(3-2*U);
            A.Vel=FVector2D::ZeroVector;A.Pos=FMath::Lerp(A.Access,Nav.Seats[A.Seat].XY,A.SitDir<0?1.-Sm:Sm);continue;
        }
        A.Vel=NewVel[I];A.Pos+=A.Vel*Dt;
    }
    // Corridor constraint, then hard non-overlap that keeps every agent walkable (deterministic order).
    for(auto& A:Agents){if(A.Mode==EMode::Inside||A.Mode==EMode::Sit||A.bCyclist)continue;int32 Out=A.Edge;A.Pos=Nav.Constrain(A.Pos,BodyR(A),A.Edge,Out);A.Edge=Out;}
    Separate(8,true);
    StepCyclists();
    for(auto& A:Agents) {
        if(A.Mode==EMode::Inside||A.bCyclist)continue;
        if(A.PrevMode==EMode::Inside)A.PrevPos=A.Pos; // just emerged: no interpolation from the unseparated spawn point
        const FVector2D Moved=A.Pos-A.PrevPos;const double Sp=Moved.Size()/Dt;
        // v6 squeeze: a walker that wants to move (>= 0.5 m/s) but is held below a quarter of that (head-on in a corridor narrower than two
        // bodies, a doorway, a crowd) turns its shoulders: the body radius used for the corridor / non-overlap constraints eases to
        // 0.22 m (shoulder-on; = the adult floor of the overlap audit) over ~0.8 s and back over ~2 s once moving freely.
        {const bool Blocked=A.Mode==EMode::Walk&&WantV[int32(&A-Agents.GetData())]>.5f&&Sp<.25*WantV[int32(&A-Agents.GetData())];
         A.Squeeze=FMath::Clamp(A.Squeeze+float(Blocked?Dt/.8:-Dt/2.),0.f,1.f);}
        // Stuck = time without route progress (leg index advance or 0.25 m along the current leg); jitter does not count.
        // v6: a leader slowing down for members more than 2.5 m behind (held at a kerb, separated by a crowd) is waiting, not stuck.
        double GLag=0;if(A.Slot==0)for(int32 M:Groups[A.Group].Members)GLag=FMath::Max(GLag,FVector2D::Distance(Agents[M].Pos,A.Pos));
        if(A.Mode==EMode::Walk&&A.Slot==0&&A.Route.Num()&&GLag<=2.5) {
            if(A.ProgRemain<0){A.ProgIdx=A.RouteIdx;A.ProgRemain=A.LegRemain;A.Stuck+=Dt;}
            else if(A.RouteIdx>A.ProgIdx||A.LegRemain<A.ProgRemain-.25){A.ProgIdx=A.RouteIdx;A.ProgRemain=A.LegRemain;A.Stuck=0;}else A.Stuck+=Dt;
        }else A.Stuck=FMath::Max(0.,A.Stuck-2*Dt);
        A.GaitDist+=Moved.Size();
        // v5 (no walking in place): the gait phase advances only with FORWARD displacement (along the facing) and only while the agent
        // walks (smoothed speed >= 0.2 m/s; below that the pose is the standing idle). v4 advanced it by |displacement| every step,
        // so avoidance jitter / sideways pushes of waiting agents cycled the legs on the spot.
        A.GaitSpeed+=float((A.Mode==EMode::Sit?0.:Sp)-A.GaitSpeed)*float(FMath::Min(1.,Dt/.15));
        {const double Fwd=FVector2D::DotProduct(Moved,FVector2D(FMath::Cos(A.Heading),FMath::Sin(A.Heading)));
         if((PoseGate(A)?!A.bStood:A.GaitSpeed>=Config.Layout.StandV)||A.Gait==EGait::Crawl)A.GaitPhase+=FMath::Max(0.,Fwd)/StrideOf(A);}
        // v7 directional stepping (mocap side steps / walking backwards): a walker moving 50-130 deg off its facing side-steps, > 135 deg
        // (slower than 1 m/s) steps backwards, instead of carrying the forward cycle sideways (the forward phase only advances with forward
        // motion, so the body glided over planted feet: most slow-walking slides in the v7 Denver audit). Body-frame velocity smoothed over
        // 0.25 s, 0.4 s minimum between switches, angle hysteresis; the phase advances with the displacement along the baked stride vector.
        if(Config.Layout.DirBase[0]>=0&&Config.Bodies.IsValidIndex(A.Body)) {
            const auto& BD=Config.Bodies[A.Body];const FVector2D Fh(FMath::Cos(A.Heading),FMath::Sin(A.Heading)),Lh(-Fh.Y,Fh.X);
            const FVector2D Ml(FVector2D::DotProduct(Moved,Fh),FVector2D::DotProduct(Moved,Lh));
            const bool Able=A.Gait==EGait::Walk&&(A.Mode==EMode::Walk||A.Mode==EMode::WaitCross||A.Mode==EMode::Idle)&&A.TurnClip<0;
            A.LocalV+=(Ml/Dt-A.LocalV)*FMath::Min(1.,Dt/.25);
            const double Sv=A.LocalV.Size(),Ang=FMath::Abs(FMath::Atan2(A.LocalV.Y,A.LocalV.X));
            int8 Want=-1;
            if(Able&&Sv>=(A.DirMode>=0?FMath::Max(.04,double(Config.Layout.StandV)-.02):FMath::Max(.06,double(Config.Layout.StandV)))&&Sv<1.) {
                const bool Side=A.DirMode==0||A.DirMode==1?(Ang>.7&&Ang<2.45):(Ang>.87&&Ang<2.27);
                const bool Back=A.DirMode==2?Ang>2.2:Ang>2.36;
                if(Back&&BD.DirVec[2][0]!=0)Want=2;else if(Side)Want=int8(A.LocalV.Y>0?0:1);
                if(Want>=0&&BD.DirVec[Want][0]==0&&BD.DirVec[Want][1]==0)Want=-1;
            }
            if(Want!=A.DirMode&&(Now-A.DirSwitchT>.4||!Able))A.PendingDir=Want;else if(Want==A.DirMode)A.PendingDir=-2;
            if(A.PendingDir!=-2) {
                // v7.1: on a direction change the new cycle starts at its stop phase of the foot that is in stance now, so both poses share
                // the planted foot during the 0.3 s cross-fade (v7 started the new cycle at whatever phase it had: ~40 % of slow slides).
                const int32 S=FMath::Min<int32>(A.GaitSet,3);const bool FromFwd=A.DirMode<0;
                const float* SP=FromFwd?BD.StandPhase[S]:BD.DirStand[A.DirMode];const double Cyc=FromFwd?BD.WalkCycleS[S]:BD.DirSec[A.DirMode];
                double& Ph=FromFwd?A.GaitPhase:A.DirPhase;
                int32 Foot=0;(void)Cyc;
                // the foot whose stop phase is nearest the current phase is the one in stance: the new cycle starts at that foot's stop
                // phase, so the cross-fade keeps one planted foot (FootLock holds it; the root offset absorbs the pose difference)
                if(!(A.bStood||SP[0]<0||SP[1]<0||A.Gait!=EGait::Walk)){const double F=FMath::Frac(Ph);auto Cd=[&](double X){const double D=FMath::Frac(X-F+1.);return FMath::Min(D,1.-D);};
                    Foot=Cd(SP[0])<=Cd(SP[1])?0:1;}
                {
                    const int8 To=A.PendingDir;A.FromDir=A.DirMode;A.DirMode=To;A.DirSwitchT=Now;A.PendingDir=-2;
                    const float* SN=To<0?BD.StandPhase[S]:BD.DirStand[To];double& Pn=To<0?A.GaitPhase:A.DirPhase;double& Pp=To<0?A.PrevGaitPhase:A.PrevDirPhase;
                    if(A.bStood&&SN[Foot]>=0){Pn=Pn-FMath::Frac(Pn)+SN[Foot];Pp=Pn;} // only from standing (while stepping a snap measured worse)
                }
            }
            if(A.DirMode>=0){const FVector2D Dv(BD.DirVec[A.DirMode][0],BD.DirVec[A.DirMode][1]);const double L=Dv.Size()*A.Scale;
                if(L>.05)A.DirPhase+=FMath::Max(0.,FVector2D::DotProduct(Ml,Dv/Dv.Size()))/L;}
        }
        // v7 stop / start at a planted phase (mocap assets with stand phases): a walker slowing below the standing threshold finishes its
        // step to the nearest phase at which a foot is planted where the standing pose has it (the walking pose stays, the cycle advances at
        // the captured cadence, FootLock carries the body over the planted foot); then the standing pose blends in with that foot in place
        // and the other in swing. Starting again resumes from the stop phase. v5 blended at whatever phase (73 % of slow stance slides).
        // v7: standing / stepping is a pose state with hysteresis (start stepping at 1.6 x StandV, stop below 0.8 x): agents hovering around
        // the threshold do not flicker between the standing and walking poses.
        if(PoseGate(A)&&Config.Bodies.IsValidIndex(A.Body)&&A.TurnClip<0) {
            const auto& BD=Config.Bodies[A.Body];const int32 S=FMath::Min<int32>(A.GaitSet,3);
            const float Up=Config.Layout.StandV*1.6f,Down=Config.Layout.StandV*.8f;
            // the active cycle (forward walk set or directional cycle; v7.1) and its stop phases
            const bool Fwd=A.DirMode<0;const float* SP=Fwd?BD.StandPhase[S]:BD.DirStand[A.DirMode];const double Cyc=Fwd?BD.WalkCycleS[S]:BD.DirSec[A.DirMode];
            double& Ph=Fwd?A.GaitPhase:A.DirPhase;double& PrevPh=Fwd?A.PrevGaitPhase:A.PrevDirPhase;
            if(A.bStood){if(A.GaitSpeed>=Up){A.bStood=false;A.bStepHold=false;A.StartT=Now+Dt;
                // start from a stop phase (the standing feet are where the cycle has them there), whatever the cycle was left at
                if(SP[0]>=0&&SP[1]>=0){const double F=FMath::Frac(Ph);const double D0=FMath::Frac(SP[0]-F+1.),D1=FMath::Frac(SP[1]-F+1.);
                    Ph+=FMath::Min(D0,D1);PrevPh=Ph;}}}
            else if(A.GaitSpeed<Down) {
                const bool Gate=SP[0]>=0&&SP[1]>=0;
                const double F=FMath::Frac(Ph);
                const double D=Gate?FMath::Min(FMath::Frac(SP[0]-F+1.),FMath::Frac(SP[1]-F+1.)):0.;
                const double Rate=Dt/FMath::Max(.4,Cyc>0?Cyc:1.2);
                if(!Gate||D<.015||D>.985||D<=Rate){Ph+=D>.5?0.:D;A.bStood=true;A.bStepHold=false;A.StoodT=Now+Dt;}
                else{Ph+=Rate;A.bStepHold=true;}
            }
            else A.bStepHold=false;
        }
        // v5: a jogger / runner held to walking pace (crowd, queue, group) walks until it can run again (no slow-motion running).
        if((A.Gait==EGait::Jog||A.Gait==EGait::Run||A.Gait==EGait::Sprint)&&A.GaitSpeed<GaitSpeed[uint8(A.Gait)][0]*(A.bChild?.55f:.75f)&&Now-A.GaitSwitchT>.5)SetGait(A,EGait::Walk,Now+2.);
        // v5: walking stride follows speed (constant walk ratio: stride = 2 sqrt(0.0064 x 60 x v x stature / 1.70 m)): pick the baked walk
        // set whose stride is closest (10 % hysteresis, >= 1 s between switches; the renderer cross-fades 0.35 s at equal phase).
        if(A.Gait==EGait::Walk&&Config.Bodies.IsValidIndex(A.Body)&&Config.Bodies[A.Body].WalkStride[0]>0&&(A.Mode==EMode::Walk||A.Mode==EMode::WaitCross)&&A.GaitSpeed>=.2f&&Now-A.SetSwitchT>3.) {
            const auto& BD=Config.Bodies[A.Body];const double Want=2.*FMath::Sqrt(.0064*60.*FMath::Max(.3,double(A.GaitSpeed))*A.StatureM/1.7);
            // v7 (mocap cycles): the set whose natural speed (stride / clip cycle time, x stature scale) is closest to the walking speed, so the
            // cadence stays the captured one (root motion drives the speed match); v5: closest stride (walk ratio).
            auto Err=[&](int32 S){if(BD.WalkStride[S]<=0)return 1e9;if(BD.WalkSpeed[S]>0)return FMath::Abs(FMath::Loge(BD.WalkSpeed[S]*A.Scale/FMath::Max(.3,double(A.GaitSpeed))));
                return FMath::Abs(FMath::Loge(BD.WalkStride[S]*A.Scale/Want));};
            int32 BestS=A.GaitSet;for(int32 S=0;S<4;++S)if(Err(S)<Err(BestS))BestS=S;
            if(BestS!=A.GaitSet&&Err(BestS)<Err(A.GaitSet)-.18){A.FromSet=A.GaitSet;A.GaitSet=uint8(BestS);A.SetSwitchT=Now;A.Stride=BD.WalkStride[BestS]*A.Scale;}
        }
        if(A.Mode!=EMode::WaitCross){A.WaitKey=-1;A.Glance=0;}
        double Target=A.Heading;double TurnRate=Sp>.3?4.:2.2;
        if(A.Mode==EMode::Idle||A.Mode==EMode::Sit)Target=A.Facing;
        else if(A.Mode==EMode::WaitCross&&Sp<.35) {
            // v5: waiting faces the crossing (personal offset) and now and then glances toward traffic; slow, smooth body turns.
            if(Now>=A.GlanceT){A.GlanceT=Now+A.Rng.Range(4.,10.);A.GlanceUntil=Now+A.Rng.Range(1.,2.5);A.Glance=float(A.Rng.Range(.15,.4)*(A.Rng.U()<.5?-1.:1.));}
            if(Now>=A.GlanceUntil)A.Glance=0;
            // v6: re-orienting after arriving (walked in sideways / backwards to a rear spot) turns at up to 2 rad/s (v5 0.9 rad/s: a 180 deg
            // turn took 3.5 s, the facing outliers); glances and small corrections stay slow.
            Target=FMath::Atan2(A.WaitDir.Y,A.WaitDir.X)+A.WaitFace+A.Glance;TurnRate=FMath::Abs(WrapPi(Target-A.Heading))>.5?2.:.9;
        }
        else if(Sp>.12)Target=FMath::Atan2(Moved.Y,Moved.X);
        // v7.2 crab alignment: while side-stepping / stepping back the body turns (slowly, <= 0.5 rad off its target facing) so the baked
        // stride vector of the cycle points along the actual motion: off-axis motion otherwise fills the foot-lock offset up to its cap
        // (Denver: slow 8.7 -> 8.5 cm, standing 12.4 -> 12.1 cm; 0.8 rad at 0.6 rad/s measured far worse: planted feet twist)
        if(A.DirMode>=0&&Config.Layout.DirBase[0]>=0&&Config.Bodies.IsValidIndex(A.Body)&&A.LocalV.Size()>.05) {
            const float* Dv=Config.Bodies[A.Body].DirVec[A.DirMode];
            const double Err=WrapPi(FMath::Atan2(A.LocalV.Y,A.LocalV.X)-FMath::Atan2(double(Dv[1]),double(Dv[0])));
            Target=Target+FMath::Clamp(WrapPi(A.Heading+Err-Target),-.5,.5);
        }
        const double Delta=WrapPi(Target-A.Heading);
        // v5: the facing catches up quickly with the walking direction when they disagree (> 45 deg: U-turns, avoidance), otherwise
        // turns <= 2.5 rad/s; the planted foot pivots in either case (foot lock below), and the gait phase only advances with
        // displacement along the facing - a body moving sideways / backwards relative to its facing would read as gliding.
        if(TurnRate>3.)TurnRate=FMath::Abs(Delta)>.8?5.:2.5;
        // v6 (foot slide): a planted foot cannot spin with the body. While stepping slowly the body turns at most ~1.2 rad/s (+2 rad/s
        // per m/s above 0.3 m/s), i.e. <= ~0.6 rad per stance; the heel / ball of the stance foot then drift <= ~6 cm.
        if(A.Mode!=EMode::Idle&&A.Mode!=EMode::Sit&&A.GaitSpeed>=.2f&&A.Gait!=EGait::Crawl)TurnRate=FMath::Min(TurnRate,1.2+2.*FMath::Max(0.,double(A.GaitSpeed)-.3));
        // v7 (mocap assets): when the motion is > 45 deg off the facing (U-turns, avoidance) the walker pivots quickly (4 rad/s) instead of
        // walking sideways / backwards for 1-2 s under the 1.2 rad/s twist limit: a planted foot that pivots slides ~0.1 m x angle, a
        // forward cycle carried sideways at 0.5-1 m/s slides the whole displacement (v7 Denver audit: most slow-walking slides).
        if(Config.Layout.TurnBase[1]>=0&&A.Mode==EMode::Walk&&A.GaitSpeed>=.2f&&A.Gait!=EGait::Crawl&&Sp>.25&&FMath::Abs(Delta)>.8)TurnRate=4.;
        // v7.1: side-stepping / stepping back keeps the facing (the stance foot cannot twist with the body); the body turns only slowly
        if(A.DirMode>=0&&Config.Layout.DirBase[0]>=0)TurnRate=FMath::Min(TurnRate,.35);
        // v7 (side-step cycles): a slow walker's body turns <= 0.35 rad per stance (0.45 rad/s at 0.2 m/s .. 1.2 rad/s at 0.8 m/s); motion off the
        // facing meanwhile is stepped sideways / backwards (directional cycles) instead of twisting the planted foot
        else if(Config.Layout.DirBase[0]>=0&&A.Mode!=EMode::Idle&&A.Mode!=EMode::Sit&&A.GaitSpeed>=Config.Layout.StandV&&A.Gait==EGait::Walk)TurnRate=FMath::Min(TurnRate,.45+1.25*FMath::Max(0.,double(A.GaitSpeed)-.2));
        const double MaxTurn=TurnRate*Dt;
        // v7 turning in place (mocap turn clips): a standing person (standing pose, not walking) who must face > 26 deg away steps
        // round with the captured clip whose angle is closest (60 / 90 / 120 / 180 deg, left or right); the heading follows the clip
        // linearly (the baked stance feet counter-rotate in the agent frame); smaller corrections are not made while standing.
        const bool StandingNow=(A.Mode==EMode::Idle||A.Mode==EMode::WaitCross||A.Mode==EMode::Walk)&&(PoseGate(A)?true:A.GaitSpeed<Config.Layout.StandV)&&A.bStood&&!A.bStepHold&&Now+Dt-A.StoodT>.3;
        if(A.TurnClip>=0&&Config.Bodies.IsValidIndex(A.Body)) {
            if(A.GaitSpeed>=.35f){A.TurnClip=-1;A.TurnPhase=0;} // v7.1: only real walking aborts a turn (v7 aborted at 0.1 m/s drift -> pose pop)
            else{A.TurnPhase=FMath::Min(1.,A.TurnPhase+Dt/FMath::Max(.3f,A.TurnDur));A.Heading=WrapPi(A.TurnFrom+A.TurnSpan*A.TurnPhase);
                if(A.TurnPhase>=1.){A.TurnClip=-1;A.TurnPhase=0;A.PrevTurnPhase=0;}}
        }
        else if(StandingNow&&Config.Layout.TurnBase[1]>=0&&Config.Bodies.IsValidIndex(A.Body)) {
            // standing: no foot-spinning body rotation; turns > 26 deg step round with the closest clip, its angle scaled by 0.75-1.25 (the
            // baked feet then rotate by the clip angle while the body turns the requested angle: a small residual foot twist)
            const auto& BD=Config.Bodies[A.Body];int32 Best=-1;double BestE=1e9;
            if(FMath::Abs(Delta)>.45)for(int32 K=0;K<NumTurns;++K)if(BD.TurnSec[K]>0&&BD.TurnRad[K]*Delta>0&&Config.Layout.TurnBase[K]>=0){const double E=FMath::Abs(FMath::Loge(FMath::Abs(Delta)/FMath::Abs(BD.TurnRad[K])));if(E<BestE){BestE=E;Best=K;}}
            if(Best>=0){const double R=FMath::Clamp(FMath::Abs(Delta)/FMath::Abs(BD.TurnRad[Best]),.75,1.25);A.TurnClip=int8(Best);A.TurnPhase=A.PrevTurnPhase=0;A.TurnFrom=A.Heading;
                A.TurnSpan=float(BD.TurnRad[Best]*R);A.TurnDur=float(BD.TurnSec[Best]*FMath::Sqrt(R));}
            else if(FMath::Abs(Delta)>.45)A.Heading=WrapPi(A.Heading+FMath::Clamp(Delta,-MaxTurn,MaxTurn)); // no usable clip that way
        }
        else A.Heading=WrapPi(A.Heading+FMath::Clamp(Delta,-MaxTurn,MaxTurn));
        // v7.1 curved walking: body turn per gait cycle (heading change / phase advance this step), smoothed over ~0.3 s
        if(Config.Layout.CurveRad>0){const double DP=A.GaitPhase-A.PrevGaitPhase;const double Tgt=DP>1e-3&&A.DirMode<0&&A.Gait==EGait::Walk?FMath::Clamp(WrapPi(A.Heading-A.PrevHeading)/DP,-2.*Config.Layout.CurveRad,2.*Config.Layout.CurveRad):0.;
            A.Curv+=float((Tgt-A.Curv)*FMath::Min(1.,Dt/.3));}
        FootLock(A,Now+Dt);
        if(Config.bFootIK)UpdateFootIK(A,Now+Dt);
    }
    ++StepIndex;
    if(StepIndex%FMath::Max<int64>(1,FMath::RoundToInt64(Config.SnapshotEveryS/Config.Dt))==0&&CurrentTime()>-1e-9)Snapshots.Add({StepIndex,Agents,Groups});
}

void FSim::Separate(int32 Iterations,bool bConstrain) {
    // Gauss-Seidel position projection: each overlapping pair is pushed apart; each move is projected back into the walkable
    // corridors immediately, and whatever a pinned agent cannot take is given to its partner. Rebuilds the hash per pass.
    for(int32 Iter=0;Iter<Iterations;++Iter) {
        BuildHash();int32 Fixed=0;
        for(int32 I=0;I<Agents.Num();++I) {
            auto& A=Agents[I];if(A.Mode==EMode::Inside||A.bCyclist)continue;
            const int32 CX=FMath::Clamp(int32((A.Pos.X-HX0)/HashCell),0,HW-1),CY=FMath::Clamp(int32((A.Pos.Y-HY0)/HashCell),0,HH-1);
            for(int32 Y=FMath::Max(0,CY-1);Y<=FMath::Min(HH-1,CY+1);++Y)for(int32 X=FMath::Max(0,CX-1);X<=FMath::Min(HW-1,CX+1);++X)
            for(int32 J=CellHead[Y*HW+X];J>=0;J=CellNext[J]) {
                if(J==I)continue;auto& B=Agents[J];
                if(B.bCyclist) {
                    // v4: a bike (segment +-0.75 m along its heading, 0.33 m half width) is fixed; the pedestrian takes the push.
                    const FVector2D Bf(FMath::Cos(B.Heading),FMath::Sin(B.Heading));const FVector2D Q=B.Pos+Bf*FMath::Clamp(FVector2D::DotProduct(A.Pos-B.Pos,Bf),-.75,.75);
                    FVector2D Dq=A.Pos-Q;double Dd=Dq.Size();const double Mn=BodyR(A)+.33+.03;if(Dd>=Mn)continue;++Fixed;
                    if(Dd<1e-6){Dq=Perp(Bf);Dd=1e-6;}
                    int32 Ex=A.Edge;const FVector2D Want=A.Pos+Dq/Dd*(Mn-Dd);const FVector2D Cp=bConstrain?Nav.Constrain(Want,BodyR(A),A.Edge,Ex):Want;
                    if(FVector2D::Distance(Cp,A.Pos)<.4){A.Pos=Cp;A.Edge=Ex;}
                    continue;
                }if(J<I&&FVector2D::DistSquared(A.Pos,B.Pos)>=FMath::Square(BodyR(A)+BodyR(B)))continue;
                FVector2D Dp=A.Pos-B.Pos;double Dist=Dp.Size();const double Min=BodyR(A)+BodyR(B)+.03;
                if(Dist>=Min)continue;++Fixed;
                if(Dist<1e-6){const FVector2D F(FMath::Cos(A.Heading),FMath::Sin(A.Heading));Dp=Perp(F)*(((I*31+J)%2)?1.:-1.);Dist=1e-6;}
                const FVector2D N=Dp/Dist;const double Need=Min-Dist;
                // A projected move is accepted only if the walkable projection stays close to the intended push (no jumps
                // into a neighbouring corridor) and the pair keeps its relative orientation (no swaps -> no overlap when
                // positions are interpolated between steps).
                if(A.Mode==EMode::Sit&&B.Mode==EMode::Sit)continue;
                auto Move=[&](const FAgent& X,const FVector2D& Want,int32& E,FVector2D& Out)->bool{
                    if(X.Mode==EMode::Sit)return false; // seated agents are fixed; the walker takes the whole push
                    int32 Ex=X.Edge;const FVector2D Cp=bConstrain?Nav.Constrain(Want,BodyR(X),X.Edge,Ex):Want;
                    if(FVector2D::Distance(Cp,Want)>.08||FVector2D::Distance(Cp,X.Pos)>.3)return false;Out=Cp;E=Ex;return true;};
                FVector2D NA=A.Pos,NB=B.Pos;int32 EA=A.Edge,EB=B.Edge;
                const bool MA=Move(A,A.Pos+N*Need*.5,EA,NA),MB=Move(B,B.Pos-N*Need*.5,EB,NB);
                // Whatever one agent cannot take is given to the other.
                if(MA&&!MB)Move(A,A.Pos+N*FMath::Min(Need,.25),EA,NA);
                if(MB&&!MA)Move(B,B.Pos-N*FMath::Min(Need,.25),EB,NB);
                // v6: neither can move along the pair axis (both pinned by corridor walls): separate along the wall instead.
                if(!MA&&!MB){const FVector2D T=Perp(N);if(!Move(A,A.Pos+T*FMath::Min(Need,.25),EA,NA))Move(A,A.Pos-T*FMath::Min(Need,.25),EA,NA);Dp=NA-B.Pos;}
                if(FVector2D::DotProduct(NA-NB,Dp)<=0){NA=A.Pos;NB=B.Pos;EA=A.Edge;EB=B.Edge;}
                A.Pos=NA;A.Edge=EA;B.Pos=NB;B.Edge=EB;
            }
        }
        if(!Fixed)break;
    }
}

void FSim::EvaluateTo(double TimeS) {
    const int64 Base=FMath::RoundToInt64(Config.PrerollS/Config.Dt);
    const int64 Target=Base+FMath::Max<int64>(0,FMath::FloorToInt64(TimeS/Config.Dt+1e-9))+1;
    if(Target<StepIndex) {
        // Rewind to the newest snapshot strictly before Target (snapshots are deterministic copies).
        int32 Best=0;for(int32 I=0;I<Snapshots.Num();++I)if(Snapshots[I].Step<Target)Best=I;
        Agents=Snapshots[Best].Agents;Groups=Snapshots[Best].Groups;StepIndex=Snapshots[Best].Step;
        Snapshots.SetNum(Best+1);
    }
    while(StepIndex<Target)Step();
}

// ------------------------------------------------------------------------------------------------ v4: yield windows, cycling
void FNav::FinalizeCycling() {
    CycOut.Reset();CycOut.SetNum(CycNodes.Num());CycSources.Reset();TArray<int32> In;In.Init(0,CycNodes.Num());
    for(int32 E=0;E<CycEdges.Num();++E){auto& Ed=CycEdges[E];const FVector2D D=CycNodes[Ed.B]-CycNodes[Ed.A];Ed.Length=FMath::Max(.05,D.Size());Ed.Dir=D/Ed.Length;CycOut[Ed.A].Add(E);++In[Ed.B];}
    for(int32 E=0;E<CycEdges.Num();++E)if(CycEdges[E].Kind!=3&&In[CycEdges[E].A]==0)CycSources.Add(E);
    if(CycSources.IsEmpty())for(int32 E=0;E<CycEdges.Num();++E)if(CycEdges[E].Kind!=3)CycSources.Add(E);
}

bool FNav::CycVehicleConflict(int32 Edge,double T0,double T1) const {
    if(!CycConflicts.IsValidIndex(Edge))return false;
    for(const FVector2D& Win:CycConflicts[Edge])if(Win.X<T1&&Win.Y>T0)return true;
    return false;
}

int32 FNav::CycSignalState(int32 Signal,double TimeS) const {
    if(!CycSignals.IsValidIndex(Signal)||CycSignals[Signal].TlT.IsEmpty())return 2;
    const auto& S=CycSignals[Signal];const double C=FMath::Fmod(TimeS+1e6*S.Cycle,S.Cycle);
    int32 I=S.TlT.Num()-1;for(int32 K=0;K<S.TlT.Num();++K)if(S.TlT[K]<=C+1e-9)I=K;
    return S.TlS[I];
}

bool FNav::YieldActive(int32 Edge,double TimeS,double Need) const {
    if(!YieldWins.IsValidIndex(Edge))return false;
    for(const FVector2D& Win:YieldWins[Edge])if(Win.X+.8<=TimeS&&TimeS+Need<=Win.Y)return true;
    return false;
}

double FNav::NextYield(int32 Edge,double TimeS) const {
    double Best=1e9;if(!YieldWins.IsValidIndex(Edge))return Best;
    for(const FVector2D& Win:YieldWins[Edge])if(Win.X>TimeS&&Win.X<Best)Best=Win.X;
    return Best;
}

FVector2D FSim::CycPos(int32 E,double S) const {const auto& Ed=Nav.CycEdges[E];return Nav.CycNodes[Ed.A]+Ed.Dir*FMath::Clamp(S,0.,Ed.Length);}

double FSim::CycAhead(const FAgent& C,int32 E,double S) const {
    if(C.CycEdge<0)return -1;
    if(C.CycEdge==E)return S>=C.CycS-.9?S-C.CycS:-1.;
    double D=Nav.CycEdges[C.CycEdge].Length-C.CycS;
    for(int32 K=0;K<C.CycRoute.Num();++K){if(C.CycRoute[K]==E)return D+S;D+=Nav.CycEdges[C.CycRoute[K]].Length;if(D>60)break;}
    return -1;
}

bool FSim::CyclistsClear(int32 PedEdge,double T0,double T1) const {
    if(!Nav.PedCycle.IsValidIndex(PedEdge)||Nav.PedCycle[PedEdge].IsEmpty())return true;
    const double Now=CurrentTime();
    for(const FPedCycle& X:Nav.PedCycle[PedEdge])for(int32 I=FirstCyclist;I<Agents.Num();++I) {
        const FAgent& C=Agents[I];if(C.Mode!=EMode::Ride)continue;
        if(C.CycEdge==X.CycEdge&&FMath::Abs(C.CycS-X.S)<1.3)return false;
        const double D=CycAhead(C,X.CycEdge,X.S);if(D<0||D>45)continue;
        if(C.CycV<.5){if(D<2.5)return false;continue;}
        const double Eta=D/C.CycV,Exit=(D+2.)/C.CycV;
        if(Now+Eta-1.5<T1&&Now+Exit+1.>T0)return false;
    }
    return true;
}

void FSim::ExtendCycleRoute(FAgent& A) {
    int32 Last=A.CycRoute.Num()?A.CycRoute.Last():A.CycEdge;
    while(A.CycRoute.Num()<6&&Last>=0) {
        const auto& Out=Nav.CycOut[Nav.CycEdges[Last].B];if(Out.IsEmpty())break;
        double Tot=0;TArray<double> W;W.SetNum(Out.Num());
        for(int32 K=0;K<Out.Num();++K){const double C=FVector2D::DotProduct(Nav.CycEdges[Last].Dir,Nav.CycEdges[Out[K]].Dir);W[K]=C<-.3?0.:C>.9?4.:C>.5?1.5:.8;Tot+=W[K];}
        if(Tot<=0)break;
        double X=A.Rng.U()*Tot;int32 Pick=Out.Num()-1;for(int32 K=0;K<Out.Num();++K){X-=W[K];if(X<=0&&W[K]>0){Pick=K;break;}}
        A.CycRoute.Add(Out[Pick]);Last=Out[Pick];
    }
}

void FSim::SpawnCyclist(FAgent& A,FRng& R,bool Initial) {
    static const float BikePaint[][3]={{.012f,.012f,.014f},{.02f,.04f,.1f},{.03f,.1f,.06f},{.25f,.02f,.02f},{.45f,.46f,.47f},{.62f,.62f,.6f},{.55f,.48f,.33f},{.12f,.12f,.13f},{.05f,.16f,.2f}};
    if(Initial) {
        A.bCyclist=true;const int32 Age=R.U()<.12?2:1;Dress(A,R,Age,R.U()<.5?1:0);
        A.bUmbrella=false;if(A.Hat==2)A.Hat=0;if(R.U()<Config.HelmetRate&&Config.bHatsFitted)A.Hat=3;
        A.DesiredV=float(Age==2?R.Range(3.,5.):R.Range(3.6,6.4));A.Radius=.35f;
        PickColor(A.BikeColor,BikePaint,R,.08f);A.GaitSet=0;A.Stride=1;A.LaneFrac=0;A.PedalPhase=R.U();A.GaitDist=R.Range(0,10);
    }
    // Placement: initial cyclists anywhere on the network (length x kind factor), later ones at network entries.
    double Tot=0;TArray<double> Cum;
    const TArray<int32>* Pool=nullptr;TArray<int32> All;
    if(Initial){for(int32 E=0;E<Nav.CycEdges.Num();++E)All.Add(E);Pool=&All;}else Pool=&Nav.CycSources;
    for(int32 E:*Pool){const auto& Ed=Nav.CycEdges[E];Tot+=Ed.Length*Nav.CycKindFactor[FMath::Min<int32>(Ed.Kind,3)];Cum.Add(Tot);}
    A.Mode=EMode::Inside;A.Timer=CurrentTime()+2.;if(Tot<=0)return;
    const double X=R.U()*Tot;int32 K=0;while(K<Cum.Num()-1&&Cum[K]<=X)++K;
    const int32 E=(*Pool)[K];const double S=Initial?R.Range(0.,Nav.CycEdges[E].Length):0.;
    const FVector2D P=CycPos(E,S);
    for(int32 I=FirstCyclist;I<Agents.Num();++I){const auto& O=Agents[I];if(&O!=&A&&O.Mode==EMode::Ride&&FVector2D::Distance(O.Pos,P)<6.)return;} // occupied: retry later
    A.CycEdge=E;A.CycS=S;A.CycRoute.Reset();ExtendCycleRoute(A);A.CycV=A.DesiredV*float(Initial?R.Range(.6,1.):.7);
    A.Mode=EMode::Ride;A.Pos=A.PrevPos=P;A.Heading=A.PrevHeading=FMath::Atan2(Nav.CycEdges[E].Dir.Y,Nav.CycEdges[E].Dir.X);A.Lean=A.PrevLean=0;A.Edge=0;A.Vel=Nav.CycEdges[E].Dir*A.CycV;
    A.GaitSpeed=A.PrevGaitSpeed=A.CycV;
}

void FSim::StepCyclists() {
    if(FirstCyclist>=Agents.Num())return;
    const double Dt=Config.Dt,Now=CurrentTime();BuildHash();
    for(int32 I=FirstCyclist;I<Agents.Num();++I) {
        auto& A=Agents[I];
        if(A.Mode==EMode::Inside){if(Now>=A.Timer){SpawnCyclist(A,A.Rng,false);if(A.Mode==EMode::Ride)A.PrevMode=EMode::Inside;}continue;}
        double Vmax=A.DesiredV,StopD=1e9;
        const auto& E0=Nav.CycEdges[A.CycEdge];
        auto SigStop=[&](int32 E,double DistToEnd){const auto& Ed=Nav.CycEdges[E];if(Ed.Signal<0||DistToEnd<-.3)return;const int32 St=Nav.CycSignalState(Ed.Signal,Now);
            // Yellow: stop if that is comfortable; red: stop unless already committed (could not stop at 5 m/s2 - entered on yellow).
            if((St==1&&A.CycV*A.CycV/(2*2.5)<DistToEnd-1.1)||(St==0&&A.CycV*A.CycV/(2*5.)<DistToEnd-.85+.3))StopD=FMath::Min(StopD,DistToEnd-1.1);};
        double Ds=E0.Length-A.CycS;SigStop(A.CycEdge,Ds);int32 Prev=A.CycEdge;
        // Start (distance) of the current run of segments that ever see replayed traffic: a cyclist waits before the whole run,
        // never inside it (-1e9 = already inside a run, waits at the conflicting segment).
        auto HasWin=[&](int32 E){return Nav.CycConflicts.IsValidIndex(E)&&Nav.CycConflicts[E].Num()>0;};
        double RunStart=HasWin(A.CycEdge)?-1e9:1e18;
        for(int32 K=0;K<A.CycRoute.Num()&&Ds<40;++K) {
            const int32 E=A.CycRoute[K];const auto& Ed=Nav.CycEdges[E];const auto& Pe=Nav.CycEdges[Prev];
            const double C=FMath::Clamp(FVector2D::DotProduct(Pe.Dir,Ed.Dir),-1.,1.);const double Ang=FMath::Acos(C);
            if(Ang>.05){const double Rr=FMath::Min(Pe.Length,Ed.Length)*.5/FMath::Tan(Ang*.5);const double Vc=FMath::Clamp(FMath::Sqrt(2.2*Rr),1.5,9.);
                Vmax=FMath::Min(Vmax,FMath::Sqrt(Vc*Vc+2*1.5*FMath::Max(0.,Ds-.5)));}
            // Gap acceptance against the replayed vehicles at conflict segments (committed once braking would be too hard).
            if(HasWin(E)){if(RunStart>1e17)RunStart=Ds;}else RunStart=1e18;
            const double StopAt=(RunStart>-1e8&&RunStart<1e17?RunStart:Ds)-1.2;
            if(Ds<25&&StopAt>A.CycV*A.CycV/(2*4.)-.3) {
                const double Vr=FMath::Max(double(A.CycV),2.5);
                if(Nav.CycVehicleConflict(E,Now+(StopAt+.3)/Vr-1.,Now+(Ds+Ed.Length+.9)/Vr+1.))StopD=FMath::Min(StopD,StopAt);
            }
            SigStop(E,Ds+Ed.Length);
            Ds+=Ed.Length;Prev=E;
        }
        // Pedestrians on (or about to step onto) the path ahead: brake to stop 1.3 m short of them.
        {double D=.9;int32 Ei=A.CycEdge;double S=A.CycS;int32 Ri=0;bool Found=false;
         for(int32 Sm=0;Sm<12&&!Found;++Sm,D+=1.) {
            double Sn=S+D;int32 Ec=Ei;int32 R=Ri;double Base=0;
            while(Sn-Base>Nav.CycEdges[Ec].Length&&R<A.CycRoute.Num()){Base+=Nav.CycEdges[Ec].Length;Ec=A.CycRoute[R++];}
            const FVector2D P=CycPos(Ec,Sn-Base);
            const int32 CX=FMath::Clamp(int32((P.X-HX0)/HashCell),0,HW-1),CY=FMath::Clamp(int32((P.Y-HY0)/HashCell),0,HH-1);
            for(int32 Y=FMath::Max(0,CY-1);Y<=FMath::Min(HH-1,CY+1)&&!Found;++Y)for(int32 X=FMath::Max(0,CX-1);X<=FMath::Min(HW-1,CX+1)&&!Found;++X)
                for(int32 J=CellHead[Y*HW+X];J>=0;J=CellNext[J]){const auto& B=Agents[J];if(B.bCyclist)continue;
                    const FVector2D Q=B.Pos+(B.Pos-B.PrevPos)/Dt*.6;
                    if(FVector2D::Distance(B.Pos,P)<.55+B.Radius||FVector2D::Distance(Q,P)<.75+B.Radius){StopD=FMath::Min(StopD,D-1.3);Found=true;break;}}
         }}
        // Cyclist ahead on the same path: keep a safe stopping distance.
        for(int32 J=FirstCyclist;J<Agents.Num();++J) {
            if(J==I)continue;const auto& B=Agents[J];if(B.Mode!=EMode::Ride)continue;
            const double G=CycAhead(A,B.CycEdge,B.CycS);if(G<0||G>40)continue;
            StopD=FMath::Min(StopD,G-2.+B.CycV*B.CycV/(2*2.5));
        }
        if(StopD<1e9)Vmax=FMath::Min(Vmax,FMath::Sqrt(FMath::Max(0.,2*2.5*FMath::Max(0.,StopD))));
        double Acc=FMath::Clamp((Vmax-A.CycV)/.4,-5.,1.2);
        if(StopD<1e9&&A.CycV>.05){const double Need=A.CycV*A.CycV/(2*FMath::Max(.05,StopD));if(Need>1.5)Acc=FMath::Min(Acc,-FMath::Min(Need,6.));} // brake to the stop point
        double NewV=FMath::Max(0.,A.CycV+Acc*Dt);if(StopD<.05&&NewV<.4)NewV=0;
        // v5: a stopped cyclist stays stopped (foot down) until it can pull away at >= 1 m/s (v4 crept at 0.1-0.3 m/s behind
        // pedestrians in the stopped-astride pose, which read as the bike rolling by itself).
        if(A.CycV<.05f&&Vmax<1.){NewV=0;Acc=0;}
        const double DS=(A.CycV+NewV)*.5*Dt;A.Accel=float(Acc);A.CycV=float(NewV);
        A.CycS+=DS;bool Gone=false;
        while(A.CycS>Nav.CycEdges[A.CycEdge].Length) {
            if(A.CycRoute.IsEmpty()){Gone=true;break;}
            A.CycS-=Nav.CycEdges[A.CycEdge].Length;A.CycEdge=A.CycRoute[0];A.CycRoute.RemoveAt(0);ExtendCycleRoute(A);
        }
        if(Gone){A.Mode=EMode::Inside;A.Vel=FVector2D::ZeroVector;A.Timer=Now+A.Rng.Range(1.,12.);continue;} // left the network
        A.Pos=CycPos(A.CycEdge,A.CycS);A.Vel=(A.Pos-A.PrevPos)/Dt;
        const double Wheel=WheelRadius(A);A.WheelRot+=DS/Wheel; // rolls forward only (DS >= 0)
        if(Acc>-.5&&NewV>.4)A.PedalPhase+=DS/(2*PI*Wheel*Config.Gear); // coasting while braking
        A.GaitDist+=DS;A.GaitSpeed+=float((NewV-A.GaitSpeed)*FMath::Min(1.,Dt/.3));
        // v5: the bike frame follows the path tangent smoothed by a 0.6 m look-ahead along the route (cuts the polyline corners the
        // way a ridden bike does), so the frame never trails the motion by a large angle on sharp connectors.
        const FVector2D Moved=A.Pos-A.PrevPos;double Target=A.Heading;
        {double Sn=A.CycS+.6;int32 Ec=A.CycEdge,Ri=0;while(Sn>Nav.CycEdges[Ec].Length&&Ri<A.CycRoute.Num()){Sn-=Nav.CycEdges[Ec].Length;Ec=A.CycRoute[Ri++];}
         const FVector2D Ahead=CycPos(Ec,Sn)-A.Pos;if(Ahead.Size()>.3)Target=FMath::Atan2(Ahead.Y,Ahead.X);else if(Moved.Size()>1e-4)Target=FMath::Atan2(Moved.Y,Moved.X);}
        const double TurnMax=FMath::Max(3.,NewV/.5)*Dt;
        const double Delta=WrapPi(Target-A.Heading);A.Heading=WrapPi(A.Heading+FMath::Clamp(Delta,-TurnMax,TurnMax));
        const double Rate=WrapPi(A.Heading-A.PrevHeading)/Dt;const double LeanT=FMath::Clamp(FMath::Atan2(NewV*Rate,9.81),-.45,.45);
        A.Lean=float(A.Lean+(LeanT-A.Lean)*FMath::Min(1.,Dt/.25));
    }
}

void FSim::RecruitYield() {
    if(Nav.YieldWins.IsEmpty())return;
    const double Now=CurrentTime(),Lead=10.;
    for(int32 E=0;E<Nav.YieldWins.Num();++E)for(const FVector2D& W:Nav.YieldWins[E]) {
        if(!(W.X-Lead<=Now&&W.X-Lead>Now-Config.Dt))continue;
        ++YieldWindowsSeen;bool Has=false;
        for(int32 I=0;I<FirstCyclist&&!Has;++I){const auto& A=Agents[I];if(A.Mode!=EMode::Walk&&A.Mode!=EMode::WaitCross)continue;
            for(int32 K=A.RouteIdx;K<A.Route.Num()&&K<=A.RouteIdx+6;++K)if(FMath::Abs(A.Route[K])-1==E){Has=true;break;}}
        if(Has)continue;
        const auto& Ed=Nav.Edges[E];const FVector2D Na=Nav.Nodes[Ed.A],Nb=Nav.Nodes[Ed.B];
        struct FKey{double K;int32 V;};auto SortKeys=[](TArray<FKey>& L){for(int32 I=1;I<L.Num();++I)for(int32 J=I;J>0&&(L[J].K<L[J-1].K||(L[J].K==L[J-1].K&&L[J].V<L[J-1].V));--J){const FKey T=L[J];L[J]=L[J-1];L[J-1]=T;}};
        TArray<FKey> Cand;
        for(int32 GI=0;GI<Groups.Num();++GI){const auto& G=Groups[GI];if(G.bStanding||G.Members.IsEmpty())continue;const auto& L=Agents[G.Members[0]];
            if(L.bCyclist||L.Mode!=EMode::Walk||L.Route.IsEmpty()||Nav.Component[Nav.Edges[L.Edge].A]!=Nav.Component[Ed.A])continue;
            const double D=FMath::Min(FVector2D::Distance(L.Pos,Na),FVector2D::Distance(L.Pos,Nb));if(D<40&&D>2)Cand.Add({D,GI});}
        SortKeys(Cand);
        for(int32 C=0;C<Cand.Num()&&C<4;++C) {
            auto& G=Groups[Cand[C].V];auto& L=Agents[G.Members[0]];
            const bool NearA=FVector2D::Distance(L.Pos,Na)<FVector2D::Distance(L.Pos,Nb);const FVector2D Far=NearA?Nb:Na,Near=NearA?Na:Nb;
            TArray<FKey> Ds;
            for(int32 D=0;D<Nav.Dests.Num();++D){const auto& Dd=Nav.Dests[D];if(Dd.Kind!=0&&Dd.Kind!=2&&Dd.Kind!=3)continue;
                const double Df=FVector2D::Distance(Dd.XY,Far);if(Df<5||Df>150||Df>FVector2D::Distance(Dd.XY,Near)-3)continue;Ds.Add({Df,D});}
            SortKeys(Ds);
            bool Ok=false;
            for(int32 K=0;K<Ds.Num()&&K<6&&!Ok;++K) {
                const FAgent Saved=L;
                if(PlanRoute(L,Ds[K].V))for(int32 R=0;R<L.Route.Num();++R)if(FMath::Abs(L.Route[R])-1==E){Ok=true;break;}
                if(!Ok)L=Saved;
            }
            if(!Ok)continue;
            ShareRoute(Cand[C].V);
            ++YieldRecruits;break;
        }
    }
}

// ------------------------------------------------------------------------------------------------ v5: waiting spots, locomotion
bool FSim::FootwayAt(const FVector2D& P,float R) const {return FootwayEdgeAt(P,R)>=0;}

int32 FSim::FootwayEdgeAt(const FVector2D& P,float R) const {
    // Walkable on a non-crossing corridor (footway / sidewalk / plaza ...): never on the carriageway part of a crossing.
    const int32 X=FMath::Clamp(int32((P.X-Nav.GX0)/Nav.GCell),0,Nav.GW-1),Y=FMath::Clamp(int32((P.Y-Nav.GY0)/Nav.GCell),0,Nav.GH-1);
    // v6: the free disc of a crossing's kerb-end node is measured against buildings only (it reaches up to 3 m over the carriageway);
    // as footway it counts only within 1 m (waiting spots, standing positions and the wall test stay off the road).
    for(int32 E:Nav.EdgeCells[Y*Nav.GW+X]) {
        const auto& Ed=Nav.Edges[E];if(Ed.Kind==EKind::Crossing)continue;
        const FVector2D D=P-Nav.Nodes[Ed.A];const double T=FVector2D::DotProduct(D,Ed.Dir);
        if(T>=0&&T<=Ed.Length){if(Nav.InCorridor(E,P,R))return E;continue;}
        const int32 N=T<0?Ed.A:Ed.B;if(FVector2D::Distance(P,Nav.Nodes[N])<=FMath::Max(0.f,Nav.FootDisc(N)-R))return E;
    }
    return -1;
}

bool FSim::ProjectFootway(const FVector2D& P,float R,FVector2D& Out) const {
    double Best=1e30;int32 X0i,Y0i,X1i,Y1i;Nav.CellRange(P,2.,X0i,Y0i,X1i,Y1i);
    for(int32 Y=Y0i;Y<=Y1i;++Y)for(int32 X=X0i;X<=X1i;++X)for(int32 E:Nav.EdgeCells[Y*Nav.GW+X]) {
        const auto& Ed=Nav.Edges[E];if(Ed.Kind==EKind::Crossing)continue;
        const FVector2D D=P-Nav.Nodes[Ed.A];const double T=FMath::Clamp(FVector2D::DotProduct(D,Ed.Dir),0.,Ed.Length);double Lat=Cross2(Ed.Dir,D);
        const double L=Ed.LW-R-.02,Rr=Ed.RW-R-.02;if(L+Rr<0)continue;Lat=FMath::Clamp(Lat,-Rr,L);
        const FVector2D Q=Nav.Nodes[Ed.A]+Ed.Dir*T+Perp(Ed.Dir)*Lat;const double Dd=FVector2D::DistSquared(P,Q);if(Dd<Best){Best=Dd;Out=Q;}
        for(const int32 Nd:{Ed.A,Ed.B}){const double Rd=Nav.FootDisc(Nd)-R-.02;if(Rd<=0)continue;const FVector2D V=P-Nav.Nodes[Nd];const double Lv=V.Size();
            const FVector2D Qd=Lv>Rd?Nav.Nodes[Nd]+V/Lv*Rd:P;const double Dn=FVector2D::DistSquared(P,Qd);if(Dn<Best){Best=Dn;Out=Qd;}}
    }
    return Best<1e29;
}

bool FSim::PickWaitSpot(FAgent& A,int32 CE,int32 Sign) {
    // Candidate spots on a staggered lattice (0.74 m) spread along the kerb across the crosswalk width + 0.9 m each side and back
    // onto the footway (6 rows from 0.5 m behind the crossing's footway end node), jittered per spot; a spot is free when
    // no other waiting agent's spot (or standing agent) is within both radii + the larger personal gap (0.18-0.48 m; group members
    // 0.14 m). Cost: walking distance + preference for front rows and the crosswalk centre + staying next to the group leader.
    const auto& Ed=Nav.Edges[CE];const FVector2D K=Nav.Nodes[Sign>0?Ed.A:Ed.B];const FVector2D Kd=Sign>0?Ed.Dir:-Ed.Dir;const FVector2D Lt=Perp(Ed.Dir);
    const int32 Key=CE*2+(Sign>0?0:1);const int32 Self=int32(&A-Agents.GetData());
    const double C0=(Ed.LW-Ed.RW)*.5,Half=FMath::Max(.6,double(Ed.LW+Ed.RW)*.5)+.9;const float Zk=Nav.HeightAt(K);
    const FAgent* L=nullptr;{const auto& G=Groups[A.Group];if(A.Slot>0&&G.Members.Num()&&Agents[G.Members[0]].WaitKey==Key)L=&Agents[G.Members[0]];}
    TArray<int32> Near;
    {const int32 CX=FMath::Clamp(int32((K.X-HX0)/HashCell),0,HW-1),CY=FMath::Clamp(int32((K.Y-HY0)/HashCell),0,HH-1);
     for(int32 Y=FMath::Max(0,CY-5);Y<=FMath::Min(HH-1,CY+5);++Y)for(int32 X=FMath::Max(0,CX-5);X<=FMath::Min(HW-1,CX+5);++X)
        for(int32 J=CellHead[Y*HW+X];J>=0;J=CellNext[J])if(J!=Self&&!Agents[J].bCyclist)Near.Add(J);}
    double Best=1e30;FVector2D BestP=FVector2D::ZeroVector;
    struct FCand{FVector2D P;double Lat,Dep;float Z;};TArray<FCand> Cands;float Zfoot=Zk;
    for(int32 Row=0;Row<6;++Row)for(int32 Col=-7;Col<=7;++Col) {
        const double Lat=C0+(Col+(Row%2?.5:0.))*.74;if(FMath::Abs(Lat-C0)>Half)continue;
        const double Dep=.5+.72*Row; // behind the crossing's footway end node like the v4 kerb hold (0.45-0.7 m; the node can sit near the asphalt edge)
        const double Jx=(Hash01(uint64(Key)*7919+uint64(Row)*131,uint64(Col+64))-.5)*.2,Jy=(Hash01(uint64(Key)*7919+uint64(Row)*131+1,uint64(Col+64))-.5)*.2;
        FVector2D P=K-Kd*(Dep+Jy)+Lt*(Lat+Jx);
        if(!FootwayAt(P,A.Radius+.04f)) {
            // Off the walkable footway: take the nearest footway point (non-crossing corridors / their end discs) within 1 m that
            // still lies behind the kerb end (narrow sidewalks: the crowd spreads along the footway instead).
            FVector2D Q;if(!ProjectFootway(P,A.Radius+.05f,Q)||FVector2D::Distance(P,Q)>1.||FVector2D::DotProduct(Q-K,-Kd)<.35)continue;
            P=Q;
        }
        const float Z=Nav.HeightAt(P);Cands.Add({P,Lat,Dep,Z});if(Dep>.2)Zfoot=FMath::Max(Zfoot,Z);
    }
    // Footway level = highest candidate behind the kerb (capped 0.3 m above the crossing end): spots more than 6 cm below it lie on
    // a road-level apron / carriageway edge, not on the footway.
    Zfoot=FMath::Min(Zfoot,Zk+.3f);
    for(const FCand& Cd:Cands) {
        const FVector2D P=Cd.P;const double Lat=Cd.Lat,Dep=Cd.Dep;
        if(Cd.Z<Zfoot-.06f||Cd.Z<Zk-.06f)continue;
        bool Free=true;
        for(int32 J:Near) {
            const auto& B=Agents[J];const bool Same=B.Group==A.Group;
            const double Need=A.Radius+B.Radius+(Same?.14:double(FMath::Max(A.PersonalGap,B.PersonalGap)));
            const bool Holds=B.WaitKey>=0;const FVector2D Q=Holds?B.WaitSpot:B.Pos;
            if((Holds||B.Mode==EMode::Idle||B.Mode==EMode::Sit||B.Mode==EMode::WaitCross)&&FVector2D::DistSquared(Q,P)<Need*Need){Free=false;break;}
        }
        if(!Free)continue;
        double Cost=FVector2D::Distance(P,A.Pos)+.45*Dep+.3*FMath::Abs(Lat-C0)/Half;
        if(L)Cost+=1.5*FVector2D::Distance(P,L->WaitSpot);
        if(Cost<Best){Best=Cost;BestP=P;}
    }
    A.WaitKey=Key;A.WaitDir=Kd;A.bOnSpot=false;A.SpotBest=1e9f;A.SpotT=0;
    if(Best<1e29)A.WaitSpot=BestP;else{FVector2D Q;A.WaitSpot=ProjectFootway(K-Kd*(.6+.25*A.LaneFrac),A.Radius+.05f,Q)?Q:K-Kd*(.6+.25*A.LaneFrac);} // all spots taken: behind the crowd
    A.WaitFace=float(A.Rng.Range(-.2,.2));A.GlanceT=CurrentTime()+A.Rng.Range(1.,5.);A.Glance=0;
    // Reaction to the WALK onset: ~0.5-2.5 s (median ~1.1 s), ~10 % distracted (phone, talking) another 1-2.5 s.
    {const double U=A.Rng.U();A.ReactDelay=float(.45+2.*(.7*U*U+.3*U)+(A.Rng.U()<.1?A.Rng.Range(1.,2.5):0.));}
    // Standing pose while waiting: stand / weight shift / phone / arms crossed (talking in groups).
    static const uint8 SolePoses[]={0,1,1,2,0,3,1,2},GroupPoses[]={0,1,4,4,1,0};
    if(Groups[A.Group].Members.Num()>1)SetIdlePose(A,GroupPoses[A.Rng.Int(6)],.8);else SetIdlePose(A,SolePoses[A.Rng.Int(8)],.8);
    return Best<1e29;
}

void FSim::HoldWaitSpot(FAgent& A,FVector2D& Desired,double& Speed) {
    // Walk to the spot, then stand. v6 arrive behaviour: the desired speed is proportional to the remaining distance with the gain that
    // critically damps the 0.45 s velocity relaxation (k = 1 / (4 x 0.45 s) = 0.55 /s: no overshoot, no hunting); v5 kept >= 0.12 m/s down
    // to the 7 cm dead band, overshot it and was pulled back (velocity reversals ~2.4 per agent-minute). Settled agents stay put until
    // pushed > 0.2 m off the spot (hysteresis), then re-approach the same way.
    const FVector2D E=A.WaitSpot-A.Pos;const double D=E.Size();
    if(A.bOnSpot&&D>.2){A.bOnSpot=false;A.SpotBest=float(D);A.SpotT=0;}
    if(!A.bOnSpot&&D<.07&&A.Vel.Size()<.12)A.bOnSpot=true;
    // Held off the last few decimetres (a neighbour, a wall, the corridor projection): settle where it is instead of pushing into the
    // obstruction and bouncing back (a few agents oscillated for the whole wait).
    if(!A.bOnSpot){if(D<A.SpotBest-.03f){A.SpotBest=float(D);A.SpotT=0;}else A.SpotT+=float(Config.Dt);
        if(A.SpotT>1.f&&D<.8){A.WaitSpot=A.Pos;A.bOnSpot=true;}}
    if(!A.bOnSpot&&D>.03){const double V=FMath::Min(double(A.PrefSpeed),.55*D+FMath::Max(0.,D-1.)*.6);Desired=E/D*V;}else Desired=FVector2D::ZeroVector;
    Speed=Desired.Size();
}

float FSim::StrideOf(const FAgent& A) const {
    if(A.Gait!=EGait::Walk&&Config.Bodies.IsValidIndex(A.Body)){const float S=Config.Bodies[A.Body].LocoStride[uint8(A.Gait)];if(S>0)return S*A.Scale;}
    return FMath::Max(.2f,A.Stride);
}

void FSim::FootLock(FAgent& A,double TimeS) {
    // v5 foot locking (no foot slide): the rendered root is offset from the simulated position so that every baked ground contact
    // that stays planted (heel / ball within 1 cm of the ground in the blended pose) keeps its world position from the previous step:
    // turning pivots about the stance foot, sideways pushes and avoidance jitter move the body over planted feet instead of sliding them.
    // The offset re-centres slowly while a foot is planted (<= 3 cm/s, standing drift / turning residue), fast (0.6 m/s) with no
    // contact, and is bounded to 0.3 m. Pure function of the agent state (snapshot/replay safe).
    const bool Off=!Config.Layout.bValid||!Config.Bodies.IsValidIndex(A.Body)||A.bCyclist||A.Mode==EMode::Inside||A.Mode==EMode::Sit||A.PrevMode==EMode::Inside;
    static const TArray<FVector> NoContacts;const TArray<FVector>& C=Config.Bodies.IsValidIndex(A.Body)?Config.Bodies[A.Body].Contacts:NoContacts;const int32 NF=C.Num()/4;
    if(Off||!NF) {
        const double L=A.RootOff.Size();A.RootOff=L>.6*Config.Dt?A.RootOff*(1.-.6*Config.Dt/L):FVector2D::ZeroVector;
        if(A.Mode==EMode::Inside||A.PrevMode==EMode::Inside){A.RootOff=A.PrevRootOff=FVector2D::ZeroVector;}A.PlantMask=0;return;
    }
    const FPoseBlend Pb=PoseBlend(A,1.,TimeS);
    if(Pb.A<0||Pb.B<0||Pb.C<0||Pb.A>=NF||Pb.B>=NF||Pb.C>=NF||(Pb.CT>0&&Pb.C+1>=NF)){A.PlantMask=0;return;}
    const double Cs=FMath::Cos(A.Heading),Sn=FMath::Sin(A.Heading);
    FVector2D Rel[4];bool Planted[4];FVector2D Sum=FVector2D::ZeroVector;int32 N=0;
    for(int32 K=0;K<4;++K) {
        const FVector P0=C[Pb.A*4+K],P1=C[Pb.B*4+K],P2=Pb.CT>0?C[Pb.C*4+K]*(1.f-Pb.CT)+C[(Pb.C+1)*4+K]*Pb.CT:C[Pb.C*4+K];
        const FVector L=(P0*(1.f-Pb.T)+P1*Pb.T)*(1.f-Pb.W)+P2*Pb.W;
        const double X=L.X*A.Scale,Y=L.Y*A.Scale*A.Girth,Z=L.Z*A.Scale;
        Rel[K]=FVector2D(X*Cs-Y*Sn,X*Sn+Y*Cs);Planted[K]=Z<.01;
        if(Planted[K]&&(A.PlantMask&(1<<K))){Sum+=A.PlantW[K]-(A.Pos+Rel[K]);++N;}
    }
    FVector2D O=N?Sum/double(N):A.RootOff;
    // v6: no re-centring while standing on both feet (it slid planted standing feet at 3 cm/s for as long as they stood) unless the
    // offset exceeds 0.25 m; stepping re-centres at 3 cm/s as before.
    const bool StandingPose=Pb.W>.5f&&(A.Mode==EMode::Idle||A.Mode==EMode::WaitCross||(PoseGate(A)?A.bStood:A.GaitSpeed<Config.Layout.StandV));
    const double Rate=(N?(StandingPose&&A.RootOff.Size()<.25?0.:.03):.6)*Config.Dt,Ol=O.Size();O=Ol>Rate?O*(1.-Rate/Ol):FVector2D::ZeroVector;
    if(O.Size()>.4)O=O.GetSafeNormal()*.4;
    A.RootOff=O;A.PlantMask=0;
    for(int32 K=0;K<4;++K)if(Planted[K]){A.PlantMask|=uint8(1<<K);A.PlantW[K]=A.Pos+O+Rel[K];}
}

bool FSim::ContactsWorld(const FAgent& A,double Alpha,double TimeS,FVector Out[4]) const {
    if(!Config.Layout.bValid||!Config.Bodies.IsValidIndex(A.Body)||A.bCyclist||A.Mode==EMode::Inside||A.Mode==EMode::Sit||A.PrevMode==EMode::Inside)return false;
    const TArray<FVector>& C=Config.Bodies[A.Body].Contacts;const int32 NF=C.Num()/4;if(!NF)return false;
    const FPoseBlend Pb=PoseBlend(A,Alpha,TimeS);
    if(Pb.A<0||Pb.B<0||Pb.C<0||Pb.A>=NF||Pb.B>=NF||Pb.C>=NF||(Pb.CT>0&&Pb.C+1>=NF))return false;
    const FVector2D P=FMath::Lerp(A.PrevPos,A.Pos,Alpha)+FMath::Lerp(A.PrevRootOff,A.RootOff,Alpha);
    const double Yaw=A.PrevHeading+FMath::FindDeltaAngleRadians(A.PrevHeading,A.Heading)*Alpha,Cs=FMath::Cos(Yaw),Sn=FMath::Sin(Yaw);
    for(int32 K=0;K<4;++K) {
        const FVector P0=C[Pb.A*4+K],P1=C[Pb.B*4+K],P2=Pb.CT>0?C[Pb.C*4+K]*(1.f-Pb.CT)+C[(Pb.C+1)*4+K]*Pb.CT:C[Pb.C*4+K];
        const FVector L=(P0*(1.f-Pb.T)+P1*Pb.T)*(1.f-Pb.W)+P2*Pb.W;
        const double X=L.X*A.Scale,Y=L.Y*A.Scale*A.Girth,Z=L.Z*A.Scale;
        Out[K]=FVector(P.X+X*Cs-Y*Sn,P.Y+X*Sn+Y*Cs,Z);
    }
    return true;
}

namespace { constexpr double FootStepS=.3,FootHardCap=.3,FootRotCap=.6; }

FSim::FFootFix FSim::FootCorr(const FAgent& A,int32 Foot,double Alpha,double TimeS) const {
    // v7.4 per-foot lock: a locked foot's pivot contact (heel or ball) stays on its world anchor and the foot keeps its anchored yaw,
    // whatever the blended pose does (walk <-> stand cross-fades, side / back cycle switches, body twists, speed / cycle mismatch); a
    // released foot's correction fades out in 0.3 s (with a lift when re-planting). The renderer moves / turns that leg (baked weights).
    FFootFix X;
    if(!Config.bFootIK||Foot<0||Foot>1)return X;
    FVector W[4];if(!ContactsWorld(A,Alpha,TimeS,W))return X;
    const FVector& Q=W[Foot*2+A.FootPiv[Foot]];X.Pv=FVector2D(Q.X,Q.Y);
    // the state after a step is also evaluated for render times inside that step (TimeS < the step time): a foot locked at this step
    // was not locked yet there, a foot released at this step still was -> the anchored formula applies between lock and release times
    const bool Locked=(A.FootLk[Foot]==1&&TimeS>=A.FootLockT[Foot])||(A.FootLk[Foot]!=1&&TimeS<A.FootRelT[Foot]&&A.FootLockT[Foot]<A.FootRelT[Foot]);
    if(Locked) {
        FVector2D D=A.FootAnc[Foot]-X.Pv;if(D.Size()>FootHardCap)D=D.GetSafeNormal()*FootHardCap;
        const double Yp=FMath::Atan2(W[Foot*2+1].Y-W[Foot*2].Y,W[Foot*2+1].X-W[Foot*2].X); // foot yaw: heel -> ball
        X.T=FVector(D.X,D.Y,0.);X.Rot=FMath::Clamp(FMath::FindDeltaAngleRadians(Yp,double(A.FootYaw[Foot])),-FootRotCap,FootRotCap);
        return X;
    }
    const double U=FMath::Max(0.,(TimeS-A.FootRelT[Foot])/FootStepS);
    if(U>=1.)return X;
    const double S=1.-U*U*(3.-2.*U);
    X.T=FVector(A.FootRelC[Foot].X*S,A.FootRelC[Foot].Y*S,A.FootLift[Foot]*FMath::Sin(PI*U));X.Rot=A.FootRelR[Foot]*S;
    return X;
}

void FSim::UpdateFootIK(FAgent& A,double TimeS) {
    FVector W[4];
    if(!ContactsWorld(A,1.,TimeS,W)){for(int32 F=0;F<2;++F){A.FootLk[F]=0;A.FootRelT[F]=-1e9;A.FootLift[F]=0;}return;}
    const bool Standing=(A.Mode==EMode::Idle||A.Mode==EMode::WaitCross||A.Mode==EMode::Walk)&&(PoseGate(A)?A.bStood:A.GaitSpeed<Config.Layout.StandV);
    const double Cap=Standing?.12:.25; // re-plant: a standing person steps once its foot is 12 cm (or 0.5 rad) off; a walking stance tolerates 25 cm
    auto Drawn=[](const FFootFix& X,const FVector& P){const double C=FMath::Cos(X.Rot),S=FMath::Sin(X.Rot);const FVector2D R(P.X-X.Pv.X,P.Y-X.Pv.Y);
        return FVector2D(X.Pv.X+X.T.X+C*R.X-S*R.Y,X.Pv.Y+X.T.Y+S*R.X+C*R.Y);};
    for(int32 F=0;F<2;++F) {
        const FVector H=W[F*2],B=W[F*2+1];const bool Planted=FMath::Min(H.Z,B.Z)<.01;const uint8 Piv=H.Z<=B.Z?0:1;
        const FFootFix Cur=FootCorr(A,F,1.,TimeS);
        if(A.FootLk[F]==1) {
            if(!Planted){A.FootLk[F]=0;A.FootRelT[F]=TimeS;A.FootRelC[F]=FVector2D(Cur.T.X,Cur.T.Y);A.FootRelR[F]=float(Cur.Rot);A.FootLift[F]=0;continue;}
            if(Piv!=A.FootPiv[F]){A.FootAnc[F]=Drawn(Cur,W[F*2+Piv]);A.FootPiv[F]=Piv;} // the new pivot stays where it is drawn (yaw kept)
            const FFootFix Now2=FootCorr(A,F,1.,TimeS);
            if(FVector2D(Now2.T.X,Now2.T.Y).Size()>Cap||FMath::Abs(Now2.Rot)>.5){A.FootLk[F]=2;A.FootRelT[F]=TimeS;A.FootRelC[F]=FVector2D(Now2.T.X,Now2.T.Y);
                A.FootRelR[F]=float(Now2.Rot);A.FootLift[F]=float(FMath::Clamp(.25*FVector2D(Now2.T.X,Now2.T.Y).Size()+.03*FMath::Abs(Now2.Rot),.02,.05));}
        }
        else if(Planted&&!(A.FootLk[F]==2&&TimeS-A.FootRelT[F]<FootStepS)) {
            // lock where the foot is drawn now (the remaining correction of a release in progress is kept: no jump)
            const FVector2D Hd=Drawn(Cur,W[F*2]),Bd=Drawn(Cur,W[F*2+1]);
            A.FootLk[F]=1;A.FootLockT[F]=TimeS;A.FootPiv[F]=Piv;A.FootAnc[F]=Piv?Bd:Hd;A.FootYaw[F]=float(FMath::Atan2(Bd.Y-Hd.Y,Bd.X-Hd.X));
        }
        else if(A.FootLk[F]==2&&TimeS-A.FootRelT[F]>=FootStepS)A.FootLk[F]=0;
    }
}

FPoseBlend FSim::PoseBlend(const FAgent& A,double Alpha,double TimeS) const {
    // v5 pose blend (renderer + harness): A/B = adjacent baked phases of the current cycle (walk set / locomotion mode / ride), C = the
    // standing pose (or the previous cycle during a 0.35 s mode / walk-set cross-fade), W = its weight. Walking legs only show while
    // the smoothed speed is >= 0.2 m/s (full stride from 0.26 m/s): below that the agent stands (idle) - no stepping without moving.
    auto Smooth=[](double X){X=FMath::Clamp(X,0.,1.);return X*X*(3-2*X);};
    const FPoseLayout& L=Config.Layout;FPoseBlend O;const int32 Ph=L.WalkPhases,IdleBase=L.IdleBase;
    const double Gs=FMath::Lerp(double(A.PrevGaitSpeed),double(A.GaitSpeed),Alpha);
    const int32 IdleFrom=FMath::Clamp<int32>(A.FromIdlePose,0,L.IdleCount),IdleTo=FMath::Clamp<int32>(A.IdlePose,0,L.IdleCount);
    const double U=Smooth((TimeS-A.IdleSwitchT)/FMath::Max(.05,double(A.IdleFade)));
    if(A.Mode==EMode::Ride&&L.RideBase>=0) {
        const double Pp=FMath::Lerp(A.PrevPedalPhase,A.PedalPhase,Alpha);const double Rf=FMath::Frac(Pp)*L.RidePhases;const int32 R0=FMath::Clamp(int32(Rf),0,L.RidePhases-1);
        O.A=L.RideBase+R0;O.B=L.RideBase+(R0+1)%L.RidePhases;O.T=float(Rf-R0);O.C=L.RideStop;O.W=float(1.-Smooth((Gs-.3)/.9));return O;
    }
    const uint8 Gm=uint8(A.Gait);const bool Loco=Gm>0&&L.GaitPh[Gm]>0;const bool Crawl=Loco&&A.Gait==EGait::Crawl;
    if(A.TurnClip>=0&&L.TurnBase[A.TurnClip]>=0&&L.TurnPh[A.TurnClip]>1&&A.Mode!=EMode::Sit) {
        // v7 turning in place: the turn clip at its phase (frame 0 = the standing pose the clip starts / ends in).
        const int32 Tn=L.TurnPh[A.TurnClip];const double Tp=FMath::Clamp(FMath::Lerp(A.PrevTurnPhase,A.TurnPhase,Alpha),0.,1.)*Tn;const int32 T0=FMath::Min(int32(Tp),Tn-1);
        O.A=L.TurnBase[A.TurnClip]+T0;O.B=L.TurnBase[A.TurnClip]+(T0+1)%Tn;O.T=float(Tp-T0);O.C=IdleBase+IdleTo;O.W=0;return O;
    }
    double WIdle=A.Mode==EMode::Sit?1.:Crawl?0.:A.bStepHold?0.:1.-Smooth((Gs-L.StandV)/.06);
    // v7: after finishing the stop step the standing pose cross-fades in over 0.3 s from the walking frame at the stop phase
    if(PoseGate(A)&&!Loco)WIdle=A.bStood?Smooth((TimeS-A.StoodT)/.3):A.bStepHold?0.:1.-Smooth((TimeS-A.StartT)/.25); // v7 pose state: fade in / out // short band: a half-blended stride/stand pose slides its feet
    const double GPh=FMath::Frac(FMath::Lerp(A.PrevGaitPhase,A.GaitPhase,Alpha));
    const int32 Set=L.WalkSetBase[FMath::Min<int32>(A.GaitSet,3)]>=0?A.GaitSet:0;
    const bool Dir=!Loco&&A.DirMode>=0&&A.DirMode<NumDirs&&L.DirBase[A.DirMode]>=0;
    const int32 NPh=Dir?L.DirPh[A.DirMode]:Loco?L.GaitPh[Gm]:Ph;const int32 Base=Dir?L.DirBase[A.DirMode]:Loco?L.GaitBase[Gm]:L.WalkSetBase[Set];
    const double PhaseF=(Dir?FMath::Frac(FMath::Lerp(A.PrevDirPhase,A.DirPhase,Alpha)):GPh)*NPh;const int32 P0=FMath::Clamp(int32(PhaseF),0,NPh-1);
    if(WIdle>.999){O.A=O.B=IdleBase+IdleFrom;O.T=0;O.C=IdleBase+IdleTo;O.W=float(U);return O;}
    O.A=Base+P0;O.B=Base+(P0+1)%NPh;O.T=float(PhaseF-P0);O.C=IdleBase+(U<.5?IdleFrom:IdleTo);O.W=float(WIdle);
    if(WIdle<.5) {
        // Cross-fade from the previous cycle (mode or walk set) at the same phase fraction (all cycles start at left contact).
        const double Gt=TimeS-A.GaitSwitchT,St=TimeS-A.SetSwitchT,Dt2=TimeS-A.DirSwitchT;
        if(!Loco&&A.FromDir!=A.DirMode&&Dt2>-1e-6&&Dt2<.3) {
            // v7: cross-fade from the previous stepping direction (its frame at its own phase)
            const bool FD=A.FromDir>=0&&A.FromDir<NumDirs&&L.DirBase[A.FromDir]>=0;const int32 FN=FD?L.DirPh[A.FromDir]:Ph;
            const double Fp=FD?FMath::Frac(A.DirPhase):GPh;
            O.C=(FD?L.DirBase[A.FromDir]:L.WalkSetBase[Set])+FMath::Clamp(int32(Fp*FN+.5)%FN,0,FN-1);O.W=float(1.-Smooth(FMath::Max(0.,Dt2)/.3));
        }
        else if(!Dir&&A.FromGait!=A.Gait&&Gt>-1e-6&&Gt<.35){const uint8 Fg=uint8(A.FromGait);const bool FL=Fg>0&&L.GaitPh[Fg]>0;const int32 FN=FL?L.GaitPh[Fg]:Ph;
            O.C=(FL?L.GaitBase[Fg]:L.WalkSetBase[Set])+FMath::Clamp(int32(GPh*FN+.5)%FN,0,FN-1);O.W=float(1.-Smooth(FMath::Max(0.,Gt)/.35));}
        else if(!Loco&&!Dir&&A.FromSet!=A.GaitSet&&St>-1e-6&&St<.35&&L.WalkSetBase[FMath::Min<int32>(A.FromSet,3)]>=0){
            O.C=L.WalkSetBase[A.FromSet]+FMath::Clamp(int32(GPh*Ph+.5)%Ph,0,Ph-1);O.W=float(1.-Smooth(FMath::Max(0.,St)/.35));
            if(L.CurveRad>0){const double F=GPh*Ph;const int32 F0=FMath::Clamp(int32(F),0,Ph-1);if(F0<Ph-1){O.C=L.WalkSetBase[A.FromSet]+F0;O.CT=float(F-F0);}}} // v7.1: interpolated
        else if(!Loco&&!Dir&&L.CurveRad>0&&WIdle<.01) {
            // v7.1 curved walk: blend towards the turning variant of this walk set by the body turn per cycle (stance feet counter-rotate)
            const float Cv=FMath::Lerp(A.PrevCurv,A.Curv,float(Alpha));const int32 Sd=Cv>0?0:1;
            if(L.CurveBase[Set][Sd]>=0&&L.CurvePh>2){const int32 Nc=L.CurvePh-1;const double F=GPh*Nc;const int32 F0=FMath::Clamp(int32(F),0,Nc-1);
                O.C=L.CurveBase[Set][Sd]+F0;O.CT=float(F-F0);O.W=float(FMath::Clamp(FMath::Abs(Cv)/L.CurveRad,0.f,1.f));}
        }
    }
    return O;
}

double FSim::ModeSpeed(const FAgent& A) const {return A.Gait==EGait::Walk?double(A.PrefSpeed):double(A.ModeV);}

double FSim::WheelRadius(const FAgent& A) const {return Config.WheelR*(Config.Bodies.IsValidIndex(A.Body)?Config.Bodies[A.Body].LegScale:1.f)*A.Scale;}

bool FSim::SetGait(FAgent& A,EGait G,double Until) {
    // Only modes baked for the agent's body (asset manifest strides); speed = per-agent constant inside the published range
    // (children x0.75 for jog/run/sprint, elderly x0.85).
    if(G!=EGait::Walk&&(!Config.Bodies.IsValidIndex(A.Body)||Config.Bodies[A.Body].LocoStride[uint8(G)]<=0))return false;
    A.GaitUntil=Until;if(G==A.Gait)return true;
    A.FromGait=A.Gait;A.Gait=G;A.GaitSwitchT=CurrentTime();
    double V=FMath::Lerp(double(GaitSpeed[uint8(G)][0]),double(GaitSpeed[uint8(G)][1]),Hash01(uint64(A.Id)*131+uint64(G),uint64(Config.Seed)));
    if(A.bChild&&(G==EGait::Jog||G==EGait::Run||G==EGait::Sprint))V*=.75;
    if(Config.Bodies.IsValidIndex(A.Body)&&Config.Bodies[A.Body].AgeClass==2)V*=.85;
    // v7 (mocap cycles): the mode speed follows the clip's natural speed (x stature scale, +-10 % per person) so the captured cadence is kept.
    if(Config.Bodies.IsValidIndex(A.Body)&&Config.Bodies[A.Body].LocoSpeed[uint8(G)]>0)
        V=double(Config.Bodies[A.Body].LocoSpeed[uint8(G)])*A.Scale*FMath::Lerp(.9,1.1,Hash01(uint64(A.Id)*137+uint64(G),uint64(Config.Seed)));
    A.ModeV=float(V);return true;
}

void FSim::ChooseTripGait(FAgent& A) {
    // Trip locomotion of a single walker: limp (persistent), jog (paths / plazas, commute and evening peaks), else walk; rare
    // sneaking / crawling episodes (scenario variety, rates scaled by the scenario flags; default priors are tiny).
    const bool Hands=!A.bUmbrella&&!(Config.OutfitDefs.IsValidIndex(A.Outfit)&&Config.OutfitDefs[A.Outfit].bHold); // no held umbrella / item
    EGait T=A.bLimp&&Hands?EGait::Limp:EGait::Walk;const double Now=CurrentTime();
    const bool Able=!A.bLimp&&Hands&&Groups[A.Group].Members.Num()==1&&!A.bChild;
    if(Able) {
        double Foot=0,Tot=0;for(int32 S:A.Route){const auto& E=Nav.Edges[FMath::Abs(S)-1];Tot+=E.Length;if(E.Kind==EKind::Footway||E.Kind==EKind::Plaza)Foot+=E.Length;}
        const double Share=Tot>0?Foot/Tot:0.,H=Config.LocalHour;
        const double Tod=(H>=6.&&H<9.5)||(H>=17.&&H<20.5)?1.6:(H>=22.||H<5.5)?.25:.8;
        const double Age=Config.Bodies.IsValidIndex(A.Body)&&Config.Bodies[A.Body].AgeClass==2?.25:1.;
        const double PJog=Config.LocoRate[uint8(EGait::Jog)]*(.008+.12*Share)*Tod*Age;
        const double X=A.Rng.U(),Y=A.Rng.U();
        if(X<PJog)T=EGait::Jog;
        else if(Y<.0015*Config.LocoRate[uint8(EGait::Sneak)]){if(A.Gait==EGait::Walk&&SetGait(A,EGait::Sneak,Now+A.Rng.Range(6.,18.))){A.TripGait=EGait::Walk;return;}}
        else if(Y<.0015*Config.LocoRate[uint8(EGait::Sneak)]+.0004*Config.LocoRate[uint8(EGait::Crawl)]*Age){if(A.Gait==EGait::Walk&&SetGait(A,EGait::Crawl,Now+A.Rng.Range(4.,10.))){A.TripGait=EGait::Walk;return;}}
    }
    if(!SetGait(A,T,1e18)){T=EGait::Walk;SetGait(A,T,1e18);}
    A.TripGait=T;
}

}
