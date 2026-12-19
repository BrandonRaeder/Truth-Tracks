// Original MIT. Deterministic wildlife simulation (see TruthWildlifeSim.h).
#include "TruthWildlifeSim.h"

namespace truthwild {
namespace {
constexpr double Gravity=9.81;
double Wrap(double A){return FMath::UnwindRadians(A);}
FVector2D Perp(const FVector2D& D){return FVector2D(-D.Y,D.X);}
bool IsNaN(double X){return X!=X;}
double Gauss(FRng& R){double S=0;for(int32 I=0;I<6;++I)S+=R.U();return (S-3.)/0.7071;} // ~N(0,1) (Irwin-Hall)
FVector2D Dir(double H){return FVector2D(FMath::Cos(H),FMath::Sin(H));}
FVector2D SafeNorm(const FVector2D& V){const double S=V.Size();return S>1e-9?V/S:FVector2D::ZeroVector;}
bool IsBirdGroup(EBehaviour B){return B==EBehaviour::GroundFlock||B==EBehaviour::CoastalBird||B==EBehaviour::WaterBird||B==EBehaviour::WadingBird||B==EBehaviour::Formation;}
// Roof perching (spot kind 2): a bird stands on a flat roof cell whose obstacle top is at its height; it never walks off the roof.
bool RoofOk(const FGrid& G,const FVector2D& P,double Z){return G.Inside(P,3.)&&G.HabAt(P)==HBuilding&&(G.FlagsAt(P)&FCanopy)==0&&FMath::Abs(double(G.TopAt(P,0))-Z)<.4;}
bool OnRoof(const FGrid& G,const FV3& P){return G.HabAt(P.XY())==HBuilding&&P.Z>double(G.GroundAt(P.XY()))+2.;}
bool Elevated(const FGrid& G,const FAnimal& A){return A.Perch>=3||OnRoof(G,A.Pos);}   // roof / tree / wire perch: no street threats, no ground snapping
}

// ------------------------------------------------------------------------------------------------ species
void FinalizeSpecies(FSpecies& S) {
    auto Bit=[](int32 H){return 1u<<H;};
    S.Allowed=0;for(int32 H=0;H<NumHabitats;++H)if(S.Pref[H]>0)S.Allowed|=Bit(H);
    const uint32 Natural=Bit(HGrassland)|Bit(HPasture)|Bit(HCropland)|Bit(HShrub)|Bit(HBare)|Bit(HUrbanGreen)|Bit(HBeach)|Bit(HSnow)|Bit(HForest);
    if(S.Behaviour==EBehaviour::Herd||S.Behaviour==EBehaviour::FreeDog||S.Behaviour==EBehaviour::Solitary)S.Allowed|=Natural;
    else if(S.Behaviour==EBehaviour::AerialHawker||S.Behaviour==EBehaviour::Murmuration)S.Allowed=0;   // never on the ground
    else if(S.Behaviour!=EBehaviour::SoaringBird&&S.Behaviour!=EBehaviour::WaterBird)S.Allowed|=Natural&~Bit(HForest);
    S.Allowed&=~(Bit(HNone)|Bit(HBuilding)|Bit(HCarriageway)|Bit(HWaterDeep)|Bit(HSea));
    S.MaxWade=S.Pref[HWaterShallow]>0?(S.bBird?.28f:.6f):.05f;
    if(S.Radius<=0)S.Radius=FMath::Max(.05f,S.Length*.3f);
}
const char* StateName(EState S) {
    static const char* N[]={"stand","walk","trot","run","graze","lie","sit","takeoff","fly","glide","land","swim"};
    return N[FMath::Clamp(int32(S),0,11)];
}

// ------------------------------------------------------------------------------------------------ grid
bool FGrid::Cell2(const FVector2D& P,int32& I,int32& J) const {
    I=int32(FMath::FloorToInt64((P.X-X0)/Cell));J=int32(FMath::FloorToInt64((P.Y-Y0)/Cell));return I>=0&&J>=0&&I<W&&J<H;
}
float FGrid::GroundAt(const FVector2D& P) const {
    if(W<2||H<2)return 0.f;
    const double Fx=FMath::Clamp((P.X-X0)/Cell-.5,0.,double(W-1)),Fy=FMath::Clamp((P.Y-Y0)/Cell-.5,0.,double(H-1));
    const int32 I=FMath::Min(int32(Fx),W-2),J=FMath::Min(int32(Fy),H-2);const double U=Fx-I,V=Fy-J;
    const float* G=Ground.GetData();
    return float((G[J*W+I]*(1-U)+G[J*W+I+1]*U)*(1-V)+(G[(J+1)*W+I]*(1-U)+G[(J+1)*W+I+1]*U)*V);
}
float FGrid::LevelAt(const FVector2D& P) const {int32 I,J;if(!Cell2(P,I,J))return NAN;return Level[J*W+I];}
float FGrid::TopAt(const FVector2D& P,double R) const {
    int32 I,J;Cell2(P,I,J);const int32 K=FMath::Clamp(int32(R/Cell+.999),0,8);float M=-1e9f;
    for(int32 Y=J-K;Y<=J+K;++Y)for(int32 X=I-K;X<=I+K;++X){if(X<0||Y<0||X>=W||Y>=H)continue;M=FMath::Max(M,Top[Y*W+X]);}
    return M>-1e8f?M:GroundAt(P);
}
uint8 FGrid::HabAt(const FVector2D& P) const {int32 I,J;if(!Cell2(P,I,J))return HBuilding;return Hab[J*W+I];}
uint8 FGrid::FlagsAt(const FVector2D& P) const {int32 I,J;if(!Cell2(P,I,J))return 0;return Flags[J*W+I];}

// ------------------------------------------------------------------------------------------------ habitat rules
bool FSim::GroundOk(const FSpecies& S,const FVector2D& P) const {
    if(!Grid.Inside(P,3.))return false;
    const uint8 H=Grid.HabAt(P);if(!(S.Allowed&(1u<<H)))return false;
    if(H==HWaterShallow||H==HWetland){const float L=Grid.LevelAt(P);if(!IsNaN(L)&&L-Grid.GroundAt(P)>S.MaxWade)return false;}
    return (Grid.FlagsAt(P)&(FTrunk|FShrub))==0;
}
bool FSim::WaterOk(const FVector2D& P,double MinDepth) const {
    if(!Grid.Inside(P,3.))return false;
    const uint8 H=Grid.HabAt(P);if(H!=HWaterDeep&&H!=HWaterShallow&&H!=HSea)return false;
    const float L=Grid.LevelAt(P);return !IsNaN(L)&&L-Grid.GroundAt(P)>=MinDepth;
}
double FSim::FlightFloor(const FVector2D& P,double R) const {   // obstacles + ground + water surface (birds never fly below the water level)
    double F=FMath::Max(double(Grid.TopAt(P,R)),double(Grid.GroundAt(P)));const float L=Grid.LevelAt(P);if(!IsNaN(L))F=FMath::Max(F,double(L));return F;}

bool FSim::PathClear(const FSpecies& S,const FVector2D& A,const FVector2D& B,bool Water) const {
    const double L=FVector2D::Distance(A,B);const int32 N=FMath::Max(1,int32(L/.8));
    for(int32 K=1;K<=N;++K){const FVector2D P=A+(B-A)*(double(K)/N);if(Water?!WaterOk(P):!GroundOk(S,P))return false;}
    return true;
}

FVector2D FSim::PickTarget(FRng& R,const FSpecies& S,const FVector2D& Around,double Radius,const FVector2D& From,bool Water) const {
    FVector2D Best=From;double BestScore=-1;
    for(int32 K=0;K<14;++K) {
        const double A=R.Range(-PI,PI),D=Radius*FMath::Sqrt(R.U());const FVector2D P=Around+Dir(A)*D;
        if(Water?!WaterOk(P,.3):!GroundOk(S,P))continue;
        const double Score=(Water?1.:S.Pref[Grid.HabAt(P)]+.05)*(PathClear(S,From,P,Water)?1.:.15)+.2*R.U();
        if(Score>BestScore){BestScore=Score;Best=P;}
    }
    return Best;
}

int32 FSim::PickSpot(FRng& R,const FSpecies& S,const FVector2D& From,double MinD,double MaxD,int32 Avoid,int32 KindMask) const {
    TArray<int32> C;int32 Nearest=-1;double ND=1e18;
    for(int32 I=0;I<S.Spots.Num();++I) {
        const auto& Sp=S.Spots[I];if(I==Avoid||!(KindMask&(1<<Sp.Kind)))continue;
        if(Sp.Kind==0&&(Grid.FlagsAt(Sp.XY)&FCanopy))continue; // no landing through tree crowns
        const double D=FVector2D::Distance(Sp.XY,From);if(D>=MinD&&D<=MaxD)C.Add(I);if(D>=MinD*.5&&D<ND){ND=D;Nearest=I;}
    }
    if(C.Num())return C[R.Int(C.Num())];
    return Nearest;
}

// ------------------------------------------------------------------------------------------------ threats
void FSim::BuildThreats(double T) {
    Th.Reset();if(Threats&&T>=0)Threats->Get(T,Th);
    ThX0=Grid.X0;ThY0=Grid.Y0;const double C=8.;ThW=FMath::Max(1,int32(Grid.W*Grid.Cell/C)+1);ThH=FMath::Max(1,int32(Grid.H*Grid.Cell/C)+1);
    ThHead.Init(-1,ThW*ThH);ThNext.Init(-1,Th.Num());
    for(int32 I=0;I<Th.Num();++I){const int32 X=FMath::Clamp(int32((Th[I].P.X-ThX0)/C),0,ThW-1),Y=FMath::Clamp(int32((Th[I].P.Y-ThY0)/C),0,ThH-1);ThNext[I]=ThHead[Y*ThW+X];ThHead[Y*ThW+X]=I;}
}

bool FSim::NearestThreat(const FVector2D& P,double Range,const FSpecies& S,FVector2D& OutDir,double& OutDist) const {
    if(Th.IsEmpty()||S.FleeMode==0||Range<=0)return false;
    const double C=8.;const int32 X0=FMath::Clamp(int32((P.X-Range-ThX0)/C),0,ThW-1),X1=FMath::Clamp(int32((P.X+Range-ThX0)/C),0,ThW-1);
    const int32 Y0=FMath::Clamp(int32((P.Y-Range-ThY0)/C),0,ThH-1),Y1=FMath::Clamp(int32((P.Y+Range-ThY0)/C),0,ThH-1);
    bool Any=false;double Best=1e18;
    for(int32 Y=Y0;Y<=Y1;++Y)for(int32 X=X0;X<=X1;++X)for(int32 I=ThHead[Y*ThW+X];I>=0;I=ThNext[I]) {
        const auto& Q=Th[I];const FVector2D D=P-Q.P;const double Dist=FMath::Max(0.,D.Size()-Q.R);
        double Trigger=0;
        if(Q.Kind==0) {   // person: full distance when approaching, 60 % otherwise
            const double Closing=FVector2D::DotProduct(Q.V,SafeNorm(D));Trigger=S.FleePerson*(Closing>.3?1.:.6);
        } else {          // vehicle: only when moving
            const double Sp=Q.V.Size();Trigger=Sp>1.?S.FleeVehicle:S.FleeVehicle*.3;
        }
        if(Dist<Trigger&&Dist<Best){Best=Dist;OutDir=SafeNorm(D);if(OutDir.SizeSquared()<.5)OutDir=FVector2D(1,0);Any=true;}
    }
    OutDist=Best;return Any;
}

// ------------------------------------------------------------------------------------------------ init
void FSim::Init(const FConfig& InConfig) {
    Config=InConfig;Animals.Reset();Groups.Reset();Snapshots.Reset();StepIndex=0;
    int32 Id=0;
    for(int32 GI=0;GI<Config.Groups.Num();++GI) {
        const auto& Def=Config.Groups[GI];if(!Config.Species.IsValidIndex(Def.Species))continue;const auto& S=Config.Species[Def.Species];
        FGroup Gr;Gr.Species=Def.Species;Gr.Home=Def.Home;Gr.Center=Def.Home;Gr.Rng=FRng(uint64(uint32(Config.Seed))*1000003ULL+uint64(GI)*7919ULL+11);
        const double Patch=FMath::Sqrt(FMath::Max(100.f,Def.PatchArea));
        Gr.Radius=S.Behaviour==EBehaviour::Herd||S.Behaviour==EBehaviour::FreeDog?FMath::Clamp(Patch*.35,25.,140.):S.Behaviour==EBehaviour::Solitary?FMath::Clamp(Patch*.3,8.,30.):
                  S.Behaviour==EBehaviour::WaterBird?FMath::Clamp(Patch*.3,6.,30.):S.Behaviour==EBehaviour::AerialHawker?FMath::Clamp(Patch*.35,35.,120.):S.Behaviour==EBehaviour::WadingBird?FMath::Clamp(Patch*.3,5.,25.):FMath::Clamp(.6*FMath::Sqrt(double(Def.Size))+1.5,2.5,8.);
        Gr.Mode=S.Behaviour==EBehaviour::SoaringBird?EMode::Soar:S.Behaviour==EBehaviour::WaterBird?EMode::Water:
                (S.Behaviour==EBehaviour::Herd||S.Behaviour==EBehaviour::FreeDog)?EMode::Graze:EMode::Ground;
        Gr.Until=Gr.Rng.Range(5.,S.Behaviour==EBehaviour::Herd?S.GrazeHi:60.);
        // nearest spot = the patch the group starts on
        if(S.Spots.Num()&&IsBirdGroup(S.Behaviour)){double ND=1e18;for(int32 I=0;I<S.Spots.Num();++I){if(S.Spots[I].Kind>=3)continue;const double D=FVector2D::Distance(S.Spots[I].XY,Def.Home);if(D<ND){ND=D;Gr.Spot=I;}}
            if(ND>40)Gr.Spot=-1;else{Gr.Center=S.Spots[Gr.Spot].XY;if(S.Spots[Gr.Spot].Kind==1&&S.Behaviour!=EBehaviour::WadingBird)Gr.Mode=EMode::Water;}}
        const bool RoofStart=Gr.Spot>=0&&S.Spots[Gr.Spot].Kind==2&&Gr.Mode==EMode::Ground;const double RoofZ=RoofStart?double(S.Spots[Gr.Spot].Z):0.;
        if(S.Behaviour==EBehaviour::CoastalBird&&Gr.Rng.U()<S.SoarFraction)Gr.Mode=EMode::Soar;
        if(Gr.Mode==EMode::Soar) {
            Gr.Thermal=S.Thermals.Num()?GI%S.Thermals.Num():-1;
            for(int32 K=0;K<S.Thermals.Num();++K)if(FVector2D::Distance(S.Thermals[K].XY(),Def.Home)<60.){Gr.Thermal=K;break;}   // a group seeded at a thermal circles it
            Gr.ThermalR=Gr.Rng.Range(S.ThermalRLo,S.ThermalRHi);Gr.Theta=Gr.Rng.Range(-PI,PI);
            Gr.Alt=Gr.Rng.Range(S.AltLo,S.AltHi);Gr.Until=Gr.Rng.Range(40.,160.);
            if(Gr.Thermal<0||S.Behaviour==EBehaviour::CoastalBird){Gr.Center=Def.Home;}else Gr.Center=S.Thermals[Gr.Thermal].XY();
        }
        const int32 GIdx=Groups.Num();
        for(int32 M=0;M<Def.Size;++M) {
            FAnimal A;A.Id=Id++;A.Group=GIdx;A.Species=Def.Species;A.Slot=M;A.Rng=FRng(uint64(uint32(Config.Seed))*7777777ULL+uint64(A.Id)*13ULL+5);
            // appearance: variant (weighted), size, tint
            double W=0;for(float X:S.VariantW)W+=X;double X=A.Rng.U()*W;A.Variant=0;for(int32 V=0;V<S.VariantW.Num();++V){X-=S.VariantW[V];if(X<=0){A.Variant=uint8(V);break;}}
            // herds / flocks are mostly one colour form (one breed per farm herd): 75 % take the first member's variant
            if(M>0&&S.Behaviour==EBehaviour::Herd&&A.Rng.U()<.75)A.Variant=Animals[Gr.Members[0]].Variant;
            const double Vs=S.VariantScale.IsValidIndex(A.Variant)?S.VariantScale[A.Variant]:1.;
            A.Scale=float(FMath::Clamp(S.ScaleMean*(1+S.ScaleSd*Gauss(A.Rng)),S.ScaleMean*.75,S.ScaleMean*1.3)*Vs);
            const double L=A.Rng.Range(.9,1.1),Hue=A.Rng.Range(-.04,.04);A.Tint[0]=float(L*(1+Hue));A.Tint[1]=float(L);A.Tint[2]=float(L*(1-Hue));
            A.Pace=float(A.Rng.Range(.88,1.12));A.GaitDist=A.Rng.Range(0,5);A.ClipT=A.Rng.U();A.AltOffset=float(A.Rng.Range(-1.5,1.5));
            A.Heading=A.Rng.Range(-PI,PI);
            const bool Water=Gr.Mode==EMode::Water;FVector2D P=Gr.Center;
            const double R0=S.Behaviour==EBehaviour::Herd||S.Behaviour==EBehaviour::FreeDog?FMath::Max(3.,S.SpacingHi*.6*FMath::Sqrt(double(Def.Size))):IsBirdGroup(S.Behaviour)?Gr.Radius*.8:2.;
            {bool Placed=false;const double Gap=2.*S.Radius*A.Scale;   // expanding search; keep clear of members already placed
             for(int32 Ring=0;Ring<4&&!Placed;++Ring)for(int32 K=0;K<30;++K){const FVector2D Q=Gr.Center+Dir(A.Rng.Range(-PI,PI))*R0*double(1<<Ring)*FMath::Sqrt(A.Rng.U());
                if(!(Water?WaterOk(Q,.3):RoofStart?RoofOk(Grid,Q,RoofZ):GroundOk(S,Q)))continue;bool Clear=true;for(int32 Mm:Gr.Members)if(FVector2D::Distance(Animals[Mm].Pos.XY(),Q)<Gap){Clear=false;break;}
                if(Clear||K>25){P=Q;Placed=true;break;}}}
            A.Pos=FV3(P.X,P.Y,Water?double(Grid.LevelAt(P)):RoofStart&&RoofOk(Grid,P,RoofZ)?RoofZ:double(Grid.GroundAt(P)));
            if(IsNaN(A.Pos.Z))A.Pos.Z=Grid.GroundAt(P);
            A.State=Water?EState::Swim:EState::Stand;A.Target=P;
            if(Gr.Mode==EMode::Soar) {
                A.bAirborne=true;A.bLanded=false;A.State=EState::Glide;A.GlideW=1;
                const FVector2D C=Gr.Center+Dir(Gr.Theta+M*PI)*Gr.ThermalR*(1+.15*M);A.Pos=FV3(C.X,C.Y,FlightFloor(C,3.)+Gr.Alt+M*6);
                A.AirOffset=FV3(A.Rng.Range(-3,3),A.Rng.Range(-3,3),A.Rng.Range(-2,2));
            }
            if(Gr.Mode==EMode::Graze&&A.Rng.U()<S.LieFraction){A.State=S.bHasLie?EState::Lie:EState::Graze;A.NextDecision=A.Rng.Range(20.,200.);}
            A.PrevPos=A.Pos;A.PrevHeading=A.Heading;A.PrevGaitDist=A.GaitDist;A.PrevTurnDist=A.TurnDist;A.PrevTurnK=A.TurnK;A.PrevClipT=A.ClipT;A.PrevState=A.State;A.PrevGlideW=A.GlideW;
            Gr.Members.Add(Animals.Num());Animals.Add(MoveTemp(A));
        }
        Gr.Leader=0;Groups.Add(MoveTemp(Gr));
        if(S.Behaviour==EBehaviour::AerialHawker||S.Behaviour==EBehaviour::Formation||S.Behaviour==EBehaviour::Murmuration)InitFlightGroup(GIdx);
    }
    const int64 Steps=FMath::RoundToInt64(Config.PrerollS/Config.Dt);
    for(int64 I=0;I<Steps;++I)Step();
    Snapshots.Add({StepIndex,Animals,Groups});
}

void FSim::EvaluateTo(double TimeS) {
    const int64 Base=FMath::RoundToInt64(Config.PrerollS/Config.Dt);
    const int64 Target=Base+FMath::Max<int64>(0,FMath::FloorToInt64(TimeS/Config.Dt+1e-9))+1;
    if(Target<StepIndex) {
        int32 Best=0;for(int32 I=0;I<Snapshots.Num();++I)if(Snapshots[I].Step<Target)Best=I;
        Animals=Snapshots[Best].Animals;Groups=Snapshots[Best].Groups;StepIndex=Snapshots[Best].Step;Snapshots.SetNum(Best+1);
    }
    while(StepIndex<Target)Step();
}

int64 FSim::Checksum() const {
    int64 S=0;for(const auto& A:Animals)S=S*1000003+int64(A.Pos.X*1000)*31+int64(A.Pos.Y*1000)+int64(A.Pos.Z*1000)*7+int64(A.State)*13;return S;
}

// ------------------------------------------------------------------------------------------------ step
void FSim::SetState(FAnimal& A,EState St,double T){if(A.State!=St){A.FromState=A.State;A.State=St;A.StateT0=T;}}

void FSim::Step() {
    const double T=(StepIndex+1)*Config.Dt-Config.PrerollS;
    BuildThreats(T);
    for(auto& A:Animals){A.PrevPos=A.Pos;A.PrevHeading=A.Heading;A.PrevPitch=A.Pitch;A.PrevBank=A.Bank;A.PrevGaitDist=A.GaitDist;A.PrevTurnDist=A.TurnDist;A.PrevTurnK=A.TurnK;A.PrevClipT=A.ClipT;A.PrevSpeed=A.Speed;A.PrevGlideW=A.GlideW;A.PrevState=A.State;}
    for(int32 G=0;G<Groups.Num();++G) {
        switch(Config.Species[Groups[G].Species].Behaviour) {
            case EBehaviour::SoaringBird:StepSoaring(G,T);break;
            case EBehaviour::Herd:case EBehaviour::FreeDog:StepHerd(G,T);break;
            case EBehaviour::Solitary:StepSolitary(G,T);break;
            case EBehaviour::AerialHawker:StepHawker(G,T);break;
            case EBehaviour::Formation:StepFormation(G,T);break;
            case EBehaviour::Murmuration:StepMurmuration(G,T);break;
            default:StepGroundFlock(G,T);break;
        }
    }
    Separate();
    for(auto& A:Animals)Finish(A,Config.Species[A.Species],T);
    ++StepIndex;
    if(StepIndex%FMath::Max<int64>(1,FMath::RoundToInt64(Config.SnapshotEveryS/Config.Dt))==0&&CurrentTime()>-1e-9)Snapshots.Add({StepIndex,Animals,Groups});
}

// Ground / water locomotion with obstacle probing and sliding; never leaves the allowed habitat.
void FSim::GroundMove(FAnimal& A,const FSpecies& S,const FVector2D& Desired,double Speed,bool Water) {
    if(A.Perch>=3){A.Vel=FV3();return;}   // tree crown / wire perch: stays put until it takes off
    const double Dt=Config.Dt;const FVector2D P=A.Pos.XY();const bool Roof=!Water&&OnRoof(Grid,A.Pos);const double RoofZ=A.Pos.Z;
    auto RoofIn=[&](const FVector2D& Q){for(int32 K=0;K<5;++K)if(!RoofOk(Grid,Q+(K?Dir(K*PI*.5)*.3:FVector2D::ZeroVector),RoofZ))return false;return true;};   // >= 0.3 m from the roof edge
    auto Ok=[&](const FVector2D& Q){return Water?WaterOk(Q,.25):Roof?RoofIn(Q):GroundOk(S,Q);};
    FVector2D D=SafeNorm(Desired);
    if(Speed>1e-3&&D.SizeSquared()>.5) {
        const double Probe=FMath::Max(.8,S.Length*A.Scale*.8+Speed*.6);
        if(!Ok(P+D*Probe)) {
            static const double Angles[]={.45,-.45,.9,-.9,1.35,-1.35,1.9,-1.9,2.5,-2.5};bool Found=false;
            const double H=FMath::Atan2(D.Y,D.X);
            for(double Ang:Angles){const FVector2D Q=Dir(H+Ang);if(Ok(P+Q*Probe)){D=Q;Found=true;break;}}
            if(!Found)D=FVector2D::ZeroVector;
        }
    } else D=FVector2D::ZeroVector;
    const FVector2D Want=D*Speed;const FVector2D Cur(A.Vel.X,A.Vel.Y);
    const double Acc=(S.bBird?6.:FMath::Clamp(9./FMath::Max(.3,double(S.Length)),2.5,8.))*Dt;
    FVector2D Dv=Want-Cur;if(Dv.Size()>Acc)Dv=Dv*(Acc/Dv.Size());
    FVector2D V=Cur+Dv;FVector2D N=P+V*Dt;
    if(!Ok(N)){const FVector2D Nx(P.X+V.X*Dt,P.Y),Ny(P.X,P.Y+V.Y*Dt);
        if(Ok(Nx)){N=Nx;V.Y=0;}else if(Ok(Ny)){N=Ny;V.X=0;}else{N=P;V=FVector2D::ZeroVector;}}
    const float Lv=Grid.LevelAt(N);
    A.Pos=FV3(N.X,N.Y,Roof?RoofZ:Water&&!IsNaN(Lv)?double(Lv):double(Grid.GroundAt(N)));A.Vel=FV3(V.X,V.Y,0);
}

void FSim::Finish(FAnimal& A,const FSpecies& S,double T) {
    const double Dt=Config.Dt;
    const FVector2D D(A.Pos.X-A.PrevPos.X,A.Pos.Y-A.PrevPos.Y);const double Hs=D.Size()/Dt;
    A.Speed=float(A.Speed+(Hs-A.Speed)*FMath::Min(1.,Dt/.25));
    const bool Air=A.bAirborne;
    if(!Air)A.GaitDist+=Hs*Dt;
    // heading
    double TargetH=A.Heading;const double TurnRate=Air?(S.Wingspan<.5?7.:3.5):S.bBird?8.:FMath::Clamp(6./FMath::Max(.4,double(S.Length)),1.2,6.);
    if(Hs>(Air?.3:.05))TargetH=FMath::Atan2(D.Y,D.X);
    else if(!Air&&A.State==EState::Stand&&(A.Target-A.Pos.XY()).Size()>.05&&A.Target.SizeSquared()>0)TargetH=A.Heading; // keep
    const double Dh=Wrap(TargetH-A.Heading);double Turn=FMath::Clamp(Dh,-TurnRate*Dt,TurnRate*Dt);
    if(!Air&&!S.bBird) {   // ground mammals: critically damped yaw (continuous yaw rate: a walking body turns smoothly, and the turning-gait
        constexpr double W0=4.;   // blend follows it without the per-step flicker of instantly snapped heading corrections)
        const double R=FMath::Clamp(double(A.YawRate)+(W0*W0*Dh-2*W0*double(A.YawRate))*Dt,-TurnRate,TurnRate);
        Turn=R*Dt;A.YawRate=float(R);
    } else A.YawRate=float(Air?0.:Turn/Dt);
    A.Heading=Wrap(A.Heading+Turn);if(!Air)A.TurnDist+=FMath::Abs(Turn);
    if(!Air&&S.TurnPerCycle>0) {   // turning share of the gait advance, eased over a tenth of a cycle of progress (no blend jumps while standing)
        const double Ga=Hs*Dt/FMath::Max(.05,double(S.GaitStride)*A.Scale),Tu=FMath::Abs(Turn)/S.TurnPerCycle,Adv=Ga+Tu;
        if(Adv>1e-9){const double Tg=(Turn>=0?1.:-1.)*Tu/Adv;A.TurnK=float(A.TurnK+(Tg-A.TurnK)*FMath::Min(1.,Adv/.1));}
    } else A.TurnK=0;
    // pitch / bank
    if(Air) {
        const double Vz=(A.Pos.Z-A.PrevPos.Z)/Dt;const double Pt=FMath::Clamp(FMath::Atan2(Vz,FMath::Max(Hs,1.)),-.55,.55)*(A.State==EState::Land?.4:1.);
        const double YawRate=Turn/Dt;const double Bk=FMath::Clamp(FMath::Atan2(Hs*YawRate,Gravity),-.9,.9);
        A.Pitch+= (Pt-A.Pitch)*FMath::Min(1.,Dt/.3);A.Bank+=(Bk-A.Bank)*FMath::Min(1.,Dt/.35);
    } else {
        double Pt=0;
        if(!S.bBird&&A.State!=EState::Swim&&A.State!=EState::Lie) {   // follow the terrain slope along the body
            const double L=FMath::Max(.3,S.Length*A.Scale*.5);const FVector2D F=Dir(A.Heading);
            Pt=FMath::Atan2(double(Grid.GroundAt(A.Pos.XY()+F*L)-Grid.GroundAt(A.Pos.XY()-F*L)),2*L);Pt=FMath::Clamp(Pt,-.45,.45);
        }
        A.Pitch+=(Pt-A.Pitch)*FMath::Min(1.,Dt/.2);A.Bank+=(0-A.Bank)*FMath::Min(1.,Dt/.2);
    }
    // gait state from speed (behaviours set Graze/Lie/Sit/Swim/air states explicitly)
    if(A.Perch>=3&&!Air)A.Speed=0;   // perched in a crown / on a wire: no gait from the landing speed
    if(!Air&&(A.State==EState::Stand||A.State==EState::Walk||A.State==EState::Trot||A.State==EState::Run)) {
        const double V=A.Speed;EState St=A.State;
        const double WT=S.bHasTrot?.5*(S.Walk+S.Trot):1e9,TR=S.bHasTrot?.5*(S.Trot+S.Run):.55*(S.Walk+S.Run);
        if(V<.06)St=EState::Stand;else if(V<WT*(St==EState::Trot?.92:1.))St=V<.12&&St==EState::Stand?EState::Stand:EState::Walk;
        else if(V<TR*(St==EState::Run?.92:1.))St=S.bHasTrot?EState::Trot:EState::Walk;else St=EState::Run;
        if(V>=TR*(St==EState::Run?.92:1.)&&!S.bHasTrot&&V>=TR)St=EState::Run;
        SetState(A,St,T);
    }
    if(A.State==EState::Graze&&A.Speed>.6)SetState(A,EState::Walk,T);
    // time-based clip phase
    double Rate=S.StandHz;
    switch(A.State){case EState::TakeOff:Rate=WingbeatHz(S,A,Dt)*1.25;break;case EState::Fly:case EState::Land:case EState::Glide:Rate=WingbeatHz(S,A,Dt);break;
        case EState::Graze:Rate=S.GrazeHz;break;case EState::Swim:Rate=S.SwimHz;break;default:break;}
    A.ClipT+=Rate*(Air?1.:double(A.Pace))*Dt;   // flight: WingbeatHz carries the individual spread
    // flap / glide weight (glide pose blended with the flap loop)
    double GW=0;
    if(A.State==EState::Glide)GW=1;else if(A.State==EState::Fly)GW=0;
    A.GlideW=float(A.GlideW+(GW-A.GlideW)*FMath::Min(1.,Dt/.25));
    if(!Air)A.GlideW=0;
}

// ------------------------------------------------------------------------------------------------ birds
void FSim::PlanFlight(FGroup& Gr,const FSpecies& S,const FVector2D& From,const FVector2D& Away,double T,bool Long) {
    FRng& R=Gr.Rng;
    const int32 Mask=S.Behaviour==EBehaviour::WaterBird?2:S.Behaviour==EBehaviour::CoastalBird?3|4|8:S.Behaviour==EBehaviour::WadingBird?3|8:S.Behaviour==EBehaviour::Formation?3:1|4|8|16;   // bits 2-4: roof, tree crown, wire spots
    Gr.NextSpot=PickSpot(R,S,From,Long?40.:15.,Long?450.:160.,Gr.Spot,Mask);
    {   // of a few candidate spots, the one with the lowest obstacles on the way (birds follow streets / open ground, not tower walls)
        auto Over=[&](int32 Sp){if(Sp<0)return 1e9;const FVector2D B=S.Spots[Sp].XY;const int32 N=FMath::Max(1,int32(FVector2D::Distance(From,B)/6.));double M=-1e9;
            for(int32 K=0;K<=N;++K)M=FMath::Max(M,FlightFloor(From+(B-From)*(double(K)/N),3.));return M-double(S.Spots[Sp].Z);};
        double Bo=Over(Gr.NextSpot);for(int32 C=0;C<4&&Bo>8.;++C){const int32 Alt=PickSpot(R,S,From,Long?40.:15.,Long?450.:160.,Gr.Spot,Mask);const double O=Over(Alt);if(O<Bo){Bo=O;Gr.NextSpot=Alt;}}
    }
    FVector2D Dest=Gr.NextSpot>=0?S.Spots[Gr.NextSpot].XY:Gr.Home;
    if(Gr.NextSpot<0&&FVector2D::Distance(Dest,From)<10)Dest=From+Dir(R.Range(-PI,PI))*30;
    Gr.Alt=R.Range(S.AltLo,S.AltHi);
    Gr.Path.Reset();Gr.PathIdx=0;
    FVector2D Esc=SafeNorm(Away).SizeSquared()>.5?SafeNorm(Away):SafeNorm(Dest-From).SizeSquared()>.5?SafeNorm(Dest-From):Dir(R.Range(-PI,PI));
    double Z0=double(Grid.GroundAt(From));for(int32 M:Gr.Members)if(!Animals[M].bAirborne&&OnRoof(Grid,Animals[M].Pos))Z0=FMath::Max(Z0,Animals[M].Pos.Z);   // take-off from a roof
    const double Reach=FMath::Max(8.,S.Fly*1.2);
    // highest obstacle top along a segment (birds climb over it, they never pass through)
    auto SegFloor=[&](const FVector2D& A,const FVector2D& B){double M=-1e9;const int32 N=FMath::Max(1,int32(FVector2D::Distance(A,B)/4.));for(int32 K=0;K<=N;++K)M=FMath::Max(M,FlightFloor(A+(B-A)*(double(K)/N),5.));return M;};
    {   // escape: the clearest direction near the wanted one (street canyons: along the street, not into a wall)
        const double H0=FMath::Atan2(Esc.Y,Esc.X);double BestF=1e18;FVector2D BestD=Esc;
        static const double Offs[]={0.,.5,-.5,1.,-1.,1.6,-1.6,2.3,-2.3,PI};
        for(double O:Offs){const FVector2D D2=Dir(H0+O);const FVector2D Q=From+D2*Reach;if(!Grid.Inside(Q,10))continue;const double F=SegFloor(From,Q)-Z0+FMath::Abs(O)*1.5;if(F<BestF){BestF=F;BestD=D2;}}
        Esc=BestD;
    }
    FVector2D P1=From+Esc*Reach;if(!Grid.Inside(P1,10))P1=From;
    Gr.Path.Add(FV3(P1.X,P1.Y,FMath::Max(Z0+FMath::Min(Gr.Alt,8.),SegFloor(From,P1)+2.5)));
    // pigeon flocks: one or two laps around a block before landing, only where the lap stays low (not up the side of a tower block)
    bool Circled=false;
    if(Long&&S.bCircle) {
        const double Rc=R.Range(35.,70.);const FVector2D Cc=From+Esc*Rc;const double Dirn=R.U()<.5?1.:-1.;const int32 Np=R.U()<.5?6:10;const double A0=FMath::Atan2(-Esc.Y,-Esc.X);
        TArray<FVector2D> Ws;double RingTop=-1e9;
        for(int32 K=1;K<=Np;++K){FVector2D W=Cc+Dir(A0+Dirn*K*2.*PI/6.)*Rc;for(int32 It=0;It<6&&!Grid.Inside(W,25);++It)W=(W+Cc)*.5;Ws.Add(W);RingTop=FMath::Max(RingTop,SegFloor(Ws.Num()>1?Ws[Ws.Num()-2]:Gr.Path.Last().XY(),W));}
        if(RingTop<=Z0+22.){Circled=true;const double Zr=FMath::Max(RingTop+4.,Z0+FMath::Min(Gr.Alt,12.));for(const FVector2D& W:Ws)Gr.Path.Add(FV3(W.X,W.Y,Zr));}
    }
    if(Long&&!Circled) {   // a loop out and back (flocks circle before landing): the lowest of a few candidate loop points (street canyons)
        const FVector2D Mid=(From+Dest)*.5;const FVector2D Side=Perp(SafeNorm(Dest-From).SizeSquared()>.5?SafeNorm(Dest-From):Esc);
        FVector2D Best=Mid;double BestF=1e18;
        for(int32 C=0;C<5;++C){FVector2D W1=Mid+Side*R.Range(-1.,1.)*R.Range(30.,90.)+Esc*R.Range(10.,40.);
            for(int32 K=0;K<8&&!Grid.Inside(W1,25);++K)W1=(W1+Mid)*.5;
            const double F=FMath::Max(FlightFloor(W1,6.),SegFloor(Gr.Path.Last().XY(),W1));if(F<BestF){BestF=F;Best=W1;}}
        Gr.Path.Add(FV3(Best.X,Best.Y,FMath::Max(FlightFloor(Best,6.)+Gr.Alt,SegFloor(Gr.Path.Last().XY(),Best)+5.)));
    }
    const double Za=(Gr.NextSpot>=0?S.Spots[Gr.NextSpot].Z:Grid.GroundAt(Dest));
    const FVector2D In=SafeNorm(Dest-Gr.Path.Last().XY());const FVector2D Ap=Dest-In*FMath::Max(10.,S.Fly*1.6);
    Gr.Path.Add(FV3(Ap.X,Ap.Y,FMath::Max(Za+4.,SegFloor(Gr.Path.Last().XY(),Ap)+4.)));
    Gr.Path.Add(FV3(Dest.X,Dest.Y,Za+1.5));
    Gr.Anchor=FV3(From.X,From.Y,Z0+.5);Gr.AnchorVel=FV3(Esc.X*S.Fly*.5,Esc.Y*S.Fly*.5,1.5);Gr.bLanding=false;
    Gr.Mode=EMode::Air;Gr.ModeT0=T;Gr.Center=Dest;
    // landing positions on the destination patch (water birds: on water)
    const bool WaterDest=Gr.NextSpot>=0&&S.Spots[Gr.NextSpot].Kind==1,RoofDest=Gr.NextSpot>=0&&S.Spots[Gr.NextSpot].Kind==2;
    for(int32 M=0;M<Gr.Members.Num();++M){auto& A=Animals[Gr.Members[M]];FVector2D Q=Dest;const double Rr=FMath::Max(1.5,.6*FMath::Sqrt(double(Gr.Members.Num()))+1.);
        const uint8 DK=Gr.NextSpot>=0?S.Spots[Gr.NextSpot].Kind:0;
        if(DK==4)Q=Dest+Dir(double(S.Spots[Gr.NextSpot].Dir))*((M-.5*(Gr.Members.Num()-1))*FMath::Max(.18,double(S.Length)*.9)+A.Rng.Range(-.05,.05));   // a row along the wire
        else if(DK==3)Q=Dest+Dir(A.Rng.Range(-PI,PI))*FMath::Min(2.5,.4+.35*FMath::Sqrt(double(M)))*FMath::Sqrt(A.Rng.U());
        else {double BestGap=-1;   // distinct touch-down points: first free candidate, else the one farthest from the others
            for(int32 K=0;K<40;++K){const FVector2D C=Dest+Dir(A.Rng.Range(-PI,PI))*Rr*(K<30?1.:1.8)*FMath::Sqrt(A.Rng.U());if(!(WaterDest?WaterOk(C,.3):RoofDest?RoofOk(Grid,C,Za):GroundOk(S,C)))continue;
                double Gap=1e9;for(int32 J=0;J<M;++J)Gap=FMath::Min(Gap,FVector2D::Distance(Animals[Gr.Members[J]].Target,C));
                if(Gap>BestGap){BestGap=Gap;Q=C;}if(Gap>=2.2*S.Radius*A.Scale)break;}
            if(BestGap<0)Q=Dest+Dir(M*2.39996)*(2.2*S.Radius*A.Scale)*FMath::Sqrt(double(M));}   // nothing valid sampled: sunflower spiral around the spot
        A.Target=Q;A.AirOffset=FV3(A.Rng.Range(-1.,1.),A.Rng.Range(-1.,1.),A.Rng.Range(-.5,.5))*(FMath::Max(.8,double(S.Wingspan))*(1.2+.35*FMath::Sqrt(double(Gr.Members.Num()))));}
}

void FSim::FlyMember(FAnimal& A,const FGroup& Gr,const FSpecies& S,double T) {
    const double Dt=Config.Dt;FV3 V=A.Vel;
    const FVector2D P=A.Pos.XY();
    if(Gr.bLanding) {
        const FVector2D To=A.Target-P;const double Dh=To.Size();
        const float Lv=Grid.LevelAt(A.Target);const bool Water=Gr.NextSpot>=0&&Config.Species[A.Species].Spots.IsValidIndex(Gr.NextSpot)&&S.Spots[Gr.NextSpot].Kind==1&&!IsNaN(Lv);
        const bool Roof=Gr.NextSpot>=0&&S.Spots.IsValidIndex(Gr.NextSpot)&&S.Spots[Gr.NextSpot].Kind>=2;   // roof, tree crown, wire: land at the perch height
        const double Zg=Water?double(Lv):Roof?double(S.Spots[Gr.NextSpot].Z):double(Grid.GroundAt(A.Target));
        const double Sp=FMath::Min(double(S.Fly),Dh*.9+.8);const FVector2D Hv=SafeNorm(To)*Sp;
        const double Zt=Zg+FMath::Min(Dh*.45,FMath::Max(0.,A.Pos.Z-Zg));const double Vz=FMath::Clamp((Zt-A.Pos.Z)*2.,-3.,1.5);
        FV3 Want(Hv.X,Hv.Y,Vz);
        if(Dh>1.5){const double Wl=FMath::Max(.3,double(S.Wingspan)*A.Scale);   // approach: keep half a wingspan from flock mates (distinct touch-down points)
            for(int32 M:Gr.Members){const auto& B=Animals[M];if(&B==&A||!B.bAirborne)continue;const FV3 Dd=A.Pos-B.Pos;const double L=Dd.Size();if(L<Wl*.8&&L>1e-6)Want=Want+Dd*((Wl*.8-L)/(L*Wl)*4.);}}
        FV3 Dv=Want-V;const double Acc=12.*Dt;if(Dv.Size()>Acc)Dv=Dv*(Acc/Dv.Size());V=V+Dv;
        SetState(A,Dh<6.?EState::Land:EState::Fly,T);
        {FV3 N=A.Pos+V*Dt;if(Dh>1.5){const double Fl=FlightFloor(N.XY(),.3)+.3;if(N.Z<Fl){if(N.Z+5.*Dt>=Fl)N.Z=Fl;else{N=FV3(A.Pos.X,A.Pos.Y,A.Pos.Z+5.*Dt);V=FV3(0,0,5.);}}}
         A.Pos=N;A.Vel=V;}
        if(Dh<.5&&A.Pos.Z-Zg<.35) {   // touch down
            A.Pos=FV3(A.Target.X,A.Target.Y,Zg);A.Vel=FV3();A.bAirborne=false;A.bLanded=true;A.Pitch=0;A.Bank=0;A.Perch=Roof?S.Spots[Gr.NextSpot].Kind:0;
            if(A.Perch==4)A.Heading=double(S.Spots[Gr.NextSpot].Dir)+(A.Rng.U()<.5?PI*.5:-PI*.5);   // facing across the wire
            SetState(A,Water?EState::Swim:EState::Stand,T);A.NextDecision=T+A.Rng.Range(.5,3.);
        }
        return;
    }
    const double Ws=FMath::Max(.3,double(S.Wingspan)*A.Scale);
    FV3 Goal=Gr.Anchor+A.AirOffset;
    FV3 Steer=(Goal-A.Pos)*.9+Gr.AnchorVel;
    // separation / alignment within the flock (3D)
    FV3 Sep,Ali;int32 N=0;
    for(int32 M:Gr.Members){const auto& B=Animals[M];if(&B==&A||!B.bAirborne)continue;const FV3 D=A.Pos-B.Pos;const double Dd=D.Size();
        if(Dd<Ws*2.2&&Dd>1e-6){Sep=Sep+D*((Ws*2.2-Dd)/(Dd*Ws*2.2));}if(Dd<Ws*8){Ali=Ali+B.Vel;++N;}}
    Steer=Steer+Sep*(S.Fly*1.2);if(N)Steer=Steer+(Ali*(1./N)-V)*.3;
    // obstacle floor ahead
    const FVector2D Ahead=P+FVector2D(V.X,V.Y)*1.5;const double Floor=FMath::Max(FlightFloor(P,1.5),FlightFloor(Ahead,2.))+1.2;
    if(A.Pos.Z<Floor+1.)Steer.Z=FMath::Max(Steer.Z,(Floor+1.-A.Pos.Z)*2.+.5);
    if(A.State==EState::TakeOff&&T-A.StateT0<.9)Steer.Z=FMath::Max(Steer.Z,2.8);
    // speed envelope
    FVector2D Hz(Steer.X,Steer.Y);double Hs=Hz.Size();const double Lo=A.State==EState::TakeOff?.5:S.Fly*.55,Hi=S.Fly*1.35;
    if(Hs<Lo&&!(A.State==EState::TakeOff)){Hz=Hs>1e-6?Hz*(Lo/Hs):FVector2D(FMath::Cos(A.Heading),FMath::Sin(A.Heading))*Lo;}
    if(Hs>Hi)Hz=Hz*(Hi/Hs);
    FV3 Want(Hz.X,Hz.Y,FMath::Clamp(Steer.Z,-3.,3.5));
    FV3 Dv=Want-V;const double Acc=(S.Wingspan<.5?14.:7.)*Dt;if(Dv.Size()>Acc)Dv=Dv*(Acc/Dv.Size());V=V+Dv;
    {   // obstacles (buildings, crowns): climb at most 5 m/s; if that is not enough, hold the horizontal position (no pass-through, no jumps)
        FV3 Nx=A.Pos+V*Dt;double Fl=FlightFloor(Nx.XY(),.5)+.3;
        if(Nx.Z+5.*Dt<Fl) {   // wall ahead: slide along it (the clearest turn of the velocity), climb only when boxed in
            const FVector2D Vh(V.X,V.Y);const double H0=FMath::Atan2(Vh.Y,Vh.X),Sp=FMath::Max(2.,Vh.Size());bool Slid=false;
            for(double Ang:{.6,-.6,1.2,-1.2,1.9,-1.9}){const FVector2D Vt=Dir(H0+Ang)*Sp;const FVector2D Q=A.Pos.XY()+Vt*Dt;const double Fq=FlightFloor(Q,.5)+.3;
                if(A.Pos.Z+V.Z*Dt>=Fq-5.*Dt){Nx=FV3(Q.X,Q.Y,FMath::Max(A.Pos.Z+V.Z*Dt,Fq));V=FV3(Vt.X,Vt.Y,V.Z);Slid=true;break;}}
            if(!Slid){Nx=FV3(A.Pos.X,A.Pos.Y,A.Pos.Z+5.*Dt);V=FV3(0,0,5.);}
        } else if(Nx.Z<Fl)Nx.Z=Fl;
        A.Pos=Nx;A.Vel=V;
    }
    // flap / glide alternation (per bird timers; species rhythm from wingspan): climbing birds flap
    if(A.State==EState::TakeOff){if(T-A.StateT0>1.2)SetState(A,EState::Fly,T);A.FlapUntil=T+A.Rng.Range(1.,3.);return;}
    if(T>=A.FlapUntil) {
        const bool Small=S.Wingspan<.35,Big=S.Wingspan>1.2;const double GlideBias=S.Glide>0?(Big?3.5:Small?.35:1.):0.;
        if(A.State==EState::Glide||GlideBias<=0){SetState(A,EState::Fly,T);A.FlapUntil=T+(Small?A.Rng.Range(.35,.9):Big?A.Rng.Range(.8,2.5):A.Rng.Range(1.5,4.));}
        else{SetState(A,EState::Glide,T);A.FlapUntil=T+GlideBias*A.Rng.Range(.5,1.6);}
    }
    if(V.Z>1.)SetState(A,EState::Fly,T);
}

// Ground flocks, coastal birds, water birds and waders.
void FSim::StepGroundFlock(int32 G,double T) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];const double Dt=Config.Dt;
    auto Flush=[&](const FVector2D& Away,bool Long){
        FVector2D C=FVector2D::ZeroVector;for(int32 M:Gr.Members)C+=Animals[M].Pos.XY();C=C/FMath::Max(1,Gr.Members.Num());
        PlanFlight(Gr,S,C,Away,T,Long);
        for(int32 M:Gr.Members){auto& A=Animals[M];A.Delay=T+(Away.SizeSquared()>.5?A.Rng.Range(0.,.35):A.Rng.Range(0.,1.4));A.FlightPhase=A.bAirborne?1:0;}
    };
    if(Gr.Mode==EMode::Ground||Gr.Mode==EMode::Water) {
        const bool Water=Gr.Mode==EMode::Water;
        FVector2D Away=FVector2D::ZeroVector;bool Trigger=false;double Closest=1e9;
        for(int32 M:Gr.Members){auto& A=Animals[M];FVector2D Dd;double Dist;if(Elevated(Grid,A))continue;   // street traffic below a roof / tree / wire is no threat
            if(NearestThreat(A.Pos.XY(),FMath::Max(S.FleePerson,S.FleeVehicle)+2.,S,Dd,Dist)){Trigger=true;Away+=Dd;Closest=FMath::Min(Closest,Dist);}}
        // water birds paddle away first and take off only when pressed; everybody else flies
        const bool FlyOff=Trigger&&(S.FleeMode==2||Closest<S.FleePerson*.4||!Water);
        if(FlyOff){Flush(Away,Gr.Rng.U()<.35);return;}
        if(T>Gr.Until) {   // spontaneous relocation (water birds mostly stay)
            if(Gr.Rng.U()<(S.Behaviour==EBehaviour::WaterBird?.15:.6)){Flush(FVector2D::ZeroVector,Gr.Rng.U()<.5);return;}
            Gr.Until=T+Gr.Rng.Range(20.,60.);
        }
        for(int32 M:Gr.Members) {
            auto& A=Animals[M];
            if(A.Perch>=3){A.Vel=FV3();if(T>=A.NextDecision){SetState(A,A.Rng.U()<.3?EState::Graze:EState::Stand,T);A.NextDecision=T+A.Rng.Range(1.5,8.);}continue;}   // perched: preen / look around
            if(Trigger&&Water){const FVector2D To=A.Pos.XY()+SafeNorm(Away)*6.;GroundMove(A,S,To-A.Pos.XY(),S.Swim*2.2*A.Pace,true);SetState(A,EState::Swim,T);continue;}
            if(T>=A.NextDecision) {
                const double U=A.Rng.U();
                if(Water){if(U<.55){A.Target=PickTarget(A.Rng,S,Gr.Center,Gr.Radius,A.Pos.XY(),true);A.NextDecision=T+A.Rng.Range(4.,14.);SetState(A,EState::Swim,T);}
                          else if(U<.8&&S.Behaviour==EBehaviour::WaterBird){A.Target=A.Pos.XY();SetState(A,EState::Graze,T);A.NextDecision=T+A.Rng.Range(2.,6.);}
                          else{A.Target=A.Pos.XY();SetState(A,EState::Swim,T);A.NextDecision=T+A.Rng.Range(3.,10.);}}
                else if(S.Behaviour==EBehaviour::WadingBird){
                    if(U<.25){A.Target=PickTarget(A.Rng,S,A.Pos.XY(),5.,A.Pos.XY());SetState(A,EState::Walk,T);A.NextDecision=T+A.Rng.Range(6.,14.);}
                    else if(U<.45){A.Target=A.Pos.XY();SetState(A,EState::Graze,T);A.NextDecision=T+A.Rng.Range(1.5,3.);}
                    else{A.Target=A.Pos.XY();SetState(A,EState::Stand,T);A.NextDecision=T+A.Rng.Range(8.,40.);}}
                else{
                    const FVector2D C=Gr.Center;const bool Far=FVector2D::Distance(A.Pos.XY(),C)>Gr.Radius;
                    if(U<.38||Far){A.Target=PickTarget(A.Rng,S,Far?C:A.Pos.XY(),Far?Gr.Radius*.6:2.5,A.Pos.XY());SetState(A,EState::Walk,T);A.NextDecision=T+A.Rng.Range(2.,6.);}
                    else if(U<.85){A.Target=A.Pos.XY();SetState(A,EState::Graze,T);A.NextDecision=T+A.Rng.Range(1.,4.);}
                    else{A.Target=A.Pos.XY();SetState(A,EState::Stand,T);A.NextDecision=T+A.Rng.Range(1.,3.5);}}
            }
            const FVector2D To=A.Target-A.Pos.XY();const double D=To.Size();
            const double Sp=Water?S.Swim*A.Pace*(D>.3?1.:0.):(A.State==EState::Walk||D>.25)&&D>.12?S.Walk*A.Pace*(S.Behaviour==EBehaviour::WadingBird?.6:1.):0.;
            GroundMove(A,S,To,Sp,Water);
            if(!Water&&A.State==EState::Walk&&D<.15){SetState(A,A.Rng.U()<.6?EState::Graze:EState::Stand,T);A.NextDecision=T+A.Rng.Range(.8,3.);}
        }
        return;
    }
    if(Gr.Mode==EMode::Soar) {   // coastal soaring loop around a point; ends with a landing flight
        Gr.Theta+=S.Glide*.9/FMath::Max(10.,Gr.ThermalR)*Dt;
        if(T>Gr.Until){Flush(FVector2D::ZeroVector,false);for(int32 M:Gr.Members){auto& A=Animals[M];A.Delay=T;}return;}
        double Ring=-1e9;   // highest obstacle under the whole loop (the birds glide between the goal points: never through roofs)
        for(int32 Q=0;Q<12;++Q)for(double Rf:{1.,1.+.2*FMath::Max(0,Gr.Members.Num()-1)})Ring=FMath::Max(Ring,FlightFloor(Gr.Center+Dir(Q*PI/6.)*Gr.ThermalR*Rf,12.));
        for(int32 K=0;K<Gr.Members.Num();++K){auto& A=Animals[Gr.Members[K]];A.bAirborne=true;
            const FVector2D C=Gr.Center+Dir(Gr.Theta+K*2.1)*Gr.ThermalR*(1+.2*K);const double Z=FMath::Max(FlightFloor(C,12.),Ring)+Gr.Alt+K*1.2+A.AltOffset;   // a loose kettle (1.2 m steps), not a 40 m column
            const FV3 Goal(C.X,C.Y,Z);FV3 V=(Goal-A.Pos)*(1./FMath::Max(Dt,1e-3));const double Vh=FMath::Sqrt(V.X*V.X+V.Y*V.Y);
            if(Vh>S.Glide*1.6)V=V*(S.Glide*1.6/Vh);V.Z=FMath::Clamp(V.Z,-2.5,3.);
            {FV3 N=A.Pos+V*Dt;const double Fl=FlightFloor(N.XY(),.5)+.3;if(N.Z<Fl){if(N.Z+5.*Dt>=Fl)N.Z=Fl;else{N=FV3(A.Pos.X,A.Pos.Y,A.Pos.Z+5.*Dt);V=FV3(0,0,5.);}}A.Pos=N;A.Vel=V;}
            if(T>=A.FlapUntil){if(A.State==EState::Glide){SetState(A,EState::Fly,T);A.FlapUntil=T+A.Rng.Range(.8,2.);}else{SetState(A,EState::Glide,T);A.FlapUntil=T+A.Rng.Range(3.,9.);}}}
        return;
    }
    // Air: anchor along the planned path; members take off after their delay, boids around the anchor, then land.
    {
        const FV3 Wp=Gr.Path.IsValidIndex(Gr.PathIdx)?Gr.Path[Gr.PathIdx]:Gr.Anchor;
        FV3 To=Wp-Gr.Anchor;const double Dh=FMath::Sqrt(To.X*To.X+To.Y*To.Y);
        // horizontal speed drops when the next waypoint is a steep climb (the flock spirals up out of a street canyon instead of hitting walls)
        const double Need=To.Z>0&&Dh>1e-3?To.Z/(Dh/(S.Fly*.9)):0.;const double Sp=S.Fly*.9*(Need>2.5?FMath::Max(.25,2.5/Need):1.);
        FV3 Want=Dh>1e-6?FV3(To.X/Dh*Sp,To.Y/Dh*Sp,FMath::Clamp(To.Z*.6,-2.5,2.5)):FV3();
        const double Floor=FlightFloor(Gr.Anchor.XY()+FVector2D(Want.X,Want.Y)*2.,6.)+3.;if(Gr.Anchor.Z<Floor&&!Gr.bLanding)Want.Z=FMath::Max(Want.Z,1.5);
        FV3 Dv=Want-Gr.AnchorVel;const double Acc=5.*Dt;if(Dv.Size()>Acc)Dv=Dv*(Acc/Dv.Size());Gr.AnchorVel=Gr.AnchorVel+Dv;Gr.Anchor=Gr.Anchor+Gr.AnchorVel*Dt;
        if(Dh<FMath::Max(5.,S.Fly*.7)&&Gr.PathIdx<Gr.Path.Num()-1){++Gr.PathIdx;if(Gr.PathIdx==Gr.Path.Num()-1)Gr.bLanding=true;}
        int32 Down=0;
        for(int32 M:Gr.Members) {
            auto& A=Animals[M];
            if(A.FlightPhase==0) {   // still on the ground: take off after the individual delay
                if(T>=A.Delay){A.bAirborne=true;A.bLanded=false;A.FlightPhase=1;A.Perch=0;SetState(A,EState::TakeOff,T);A.Vel=FV3(Gr.AnchorVel.X*.3,Gr.AnchorVel.Y*.3,2.);}
                else{GroundMove(A,S,FVector2D::ZeroVector,0.,A.State==EState::Swim);continue;}
            }
            if(A.FlightPhase==2){++Down;GroundMove(A,S,FVector2D::ZeroVector,0.,A.State==EState::Swim);continue;}
            FlyMember(A,Gr,S,T);
            if(!A.bAirborne){A.FlightPhase=2;++Down;}
        }
        if(Gr.bLanding&&Down==Gr.Members.Num()) {
            Gr.Spot=Gr.NextSpot;const bool W=Gr.Spot>=0&&S.Spots[Gr.Spot].Kind==1;
            Gr.Mode=W&&S.Behaviour!=EBehaviour::WadingBird?EMode::Water:EMode::Ground;Gr.ModeT0=T;Gr.bLanding=false;
            Gr.Until=T+Gr.Rng.Range(S.FlightLo*2.,S.FlightHi*4.);
            if(S.Behaviour==EBehaviour::CoastalBird&&Gr.Rng.U()<S.SoarFraction){Gr.Until=T+Gr.Rng.Range(20.,60.);}
            for(int32 M:Gr.Members){auto& A=Animals[M];A.bLanded=true;A.FlightPhase=0;A.Target=A.Pos.XY();}
        }
        // a flock that cannot reach its spot (blocked / timeout) lands where it is
        if(T-Gr.ModeT0>S.FlightHi*2.5+30.&&!Gr.bLanding){Gr.PathIdx=Gr.Path.Num()-1;Gr.bLanding=true;}
    }
}

void FSim::StepSoaring(int32 G,double T) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];const double Dt=Config.Dt;
    if(Gr.Mode==EMode::Soar) {
        Gr.Theta+=S.Glide*.85/FMath::Max(12.,Gr.ThermalR)*Dt;
        Gr.Alt=FMath::Min(double(S.AltHi),Gr.Alt+FMath::Clamp(.2+2.4*FMath::Sin(FMath::Max(0.,Config.SunElevationDeg)*PI/180.),.3,2.5)*Dt);   // thermal climb from the sun
        if(T>Gr.Until&&S.Thermals.Num()>1){Gr.Mode=EMode::Transit;Gr.ModeT0=T;int32 N=Gr.Rng.Int(S.Thermals.Num()-1);if(N>=Gr.Thermal)++N;Gr.Thermal=N;}
    } else {
        const FVector2D To=S.Thermals[Gr.Thermal].XY()-Gr.Center;const double D=To.Size();
        Gr.Center+=SafeNorm(To)*FMath::Min(D,double(S.Glide)*Dt);Gr.Alt=FMath::Max(double(S.AltLo),Gr.Alt-double(S.Glide)/14.*Dt);   // inter-thermal glide, glide ratio ~14
        if(D<1.){Gr.Mode=EMode::Soar;Gr.ModeT0=T;Gr.Until=T+Gr.Rng.Range(60.,200.);Gr.ThermalR=Gr.Rng.Range(S.ThermalRLo,S.ThermalRHi);}
    }
    for(int32 K=0;K<Gr.Members.Num();++K) {
        auto& A=Animals[Gr.Members[K]];A.bAirborne=true;A.bLanded=false;
        const double Ang=Gr.Theta+K*PI*.85;const double R=Gr.ThermalR*(1+.18*K);
        const FVector2D C=Gr.Mode==EMode::Soar?Gr.Center+Dir(Ang)*R:Gr.Center+Perp(SafeNorm(S.Thermals[Gr.Thermal].XY()-Gr.Center))*(K*15.);
        const double Z=FlightFloor(C,10.)+Gr.Alt+K*7+A.AltOffset;
        const FV3 Goal(C.X,C.Y,Z);FV3 V=(Goal-A.Pos)*(1./Dt);const double Vh=FMath::Sqrt(V.X*V.X+V.Y*V.Y);
        if(Vh>S.Glide*1.5)V=V*(S.Glide*1.5/Vh);V.Z=FMath::Clamp(V.Z,-2.,2.);A.Pos=A.Pos+V*Dt;A.Vel=V;
        if(T>=A.FlapUntil){if(A.State==EState::Glide&&A.Rng.U()<.25){SetState(A,EState::Fly,T);A.FlapUntil=T+A.Rng.Range(.8,1.6);}else{SetState(A,EState::Glide,T);A.FlapUntil=T+A.Rng.Range(6.,25.);}}
    }
}

// ------------------------------------------------------------------------------------------------ mammals
void FSim::StepHerd(int32 G,double T) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];
    FVector2D Cen=FVector2D::ZeroVector;for(int32 M:Gr.Members)Cen+=Animals[M].Pos.XY();Cen=Cen/FMath::Max(1,Gr.Members.Num());
    // alarm: any member sees a threat
    FVector2D Away=FVector2D::ZeroVector;bool Trigger=false;
    for(int32 M:Gr.Members){FVector2D Dd;double Dist;if(NearestThreat(Animals[M].Pos.XY(),FMath::Max(S.FleePerson,S.FleeVehicle)+2.,S,Dd,Dist)){Trigger=true;Away+=Dd;}}
    if(Trigger){if(Gr.Mode!=EMode::Alarm){Gr.ModeT0=T;}Gr.Mode=EMode::Alarm;Gr.Threat=SafeNorm(Away);Gr.Until=T+Gr.Rng.Range(2.5,5.);}
    auto& L=Animals[Gr.Members[Gr.Leader]];
    if(Gr.Mode==EMode::Graze&&T>Gr.Until) {
        Gr.Mode=EMode::Move;Gr.ModeT0=T;Gr.Until=T+Gr.Rng.Range(S.MoveLo,S.MoveHi);
        L.Target=PickTarget(Gr.Rng,S,Gr.Home,Gr.Radius,L.Pos.XY());
        if(FVector2D::Distance(L.Target,L.Pos.XY())<3.)L.Target=PickTarget(Gr.Rng,S,L.Pos.XY(),Gr.Radius*.5,L.Pos.XY());
    } else if(Gr.Mode==EMode::Move&&(T>Gr.Until||FVector2D::Distance(L.Target,L.Pos.XY())<1.5)) {
        Gr.Mode=EMode::Graze;Gr.ModeT0=T;Gr.Until=T+Gr.Rng.Range(S.GrazeLo,S.GrazeHi);
    } else if(Gr.Mode==EMode::Alarm&&T>Gr.Until) {
        Gr.Mode=EMode::Move;Gr.ModeT0=T;Gr.Until=T+Gr.Rng.Range(S.MoveLo,S.MoveHi)*.6;L.Target=PickTarget(Gr.Rng,S,L.Pos.XY()+Gr.Threat*10.,12.,L.Pos.XY());
    }
    const FVector2D LDir=SafeNorm(FVector2D(L.Vel.X,L.Vel.Y)).SizeSquared()>.5?SafeNorm(FVector2D(L.Vel.X,L.Vel.Y)):Dir(L.Heading);
    const double Spacing=.5*(S.SpacingLo+S.SpacingHi);
    for(int32 K=0;K<Gr.Members.Num();++K) {
        auto& A=Animals[Gr.Members[K]];const bool IsLeader=K==Gr.Leader;
        const bool Down=A.State==EState::Lie||A.State==EState::Sit;
        if(Gr.Mode==EMode::Alarm) {
            if(Down){SetState(A,EState::Stand,T);A.NextDecision=T+A.Rng.Range(.4,1.2);GroundMove(A,S,FVector2D::ZeroVector,0.);continue;}
            if(A.State==EState::Stand&&T<A.NextDecision&&T-A.StateT0<1.5){GroundMove(A,S,FVector2D::ZeroVector,0.);continue;}
            const FVector2D Coh=(Cen-A.Pos.XY())*.08;GroundMove(A,S,Gr.Threat+Coh,(S.FleeMode==1?S.Run:S.Trot)*A.Pace);continue;
        }
        if(Gr.Mode==EMode::Move) {
            if(Down){SetState(A,EState::Stand,T);A.NextDecision=T+A.Rng.Range(1.,4.);GroundMove(A,S,FVector2D::ZeroVector,0.);continue;}
            if(A.State==EState::Stand&&T<A.NextDecision&&T-A.StateT0<4.){GroundMove(A,S,FVector2D::ZeroVector,0.);continue;}
            if(IsLeader){const FVector2D To=L.Target-A.Pos.XY();GroundMove(A,S,To,S.Walk*A.Pace*(To.Size()>1.?1.:To.Size()));continue;}
            const int32 Row=(K+1)/2,Col=((K%3)-1);
            const FVector2D Slot=L.Pos.XY()-LDir*(Spacing*(.8+Row*.7))+Perp(LDir)*(Col*Spacing*.9);
            const FVector2D To=Slot-A.Pos.XY();const double D=To.Size();
            GroundMove(A,S,To,D>Spacing*3.?S.Trot*A.Pace*.8:D>.8?S.Walk*A.Pace*FMath::Min(1.3,.6+D*.25):0.);
            continue;
        }
        // graze: individual decisions; stay near the herd
        if(T>=A.NextDecision) {
            const double U=A.Rng.U();const double Dc=FVector2D::Distance(A.Pos.XY(),Cen);const double Coh=Spacing*(1.2+.35*FMath::Sqrt(double(Gr.Members.Num())));
            if(Down&&U<.85){A.NextDecision=T+A.Rng.Range(20.,120.);}
            else if(Dc>Coh){A.Target=PickTarget(A.Rng,S,Cen,Coh*.6,A.Pos.XY());SetState(A,EState::Walk,T);A.NextDecision=T+A.Rng.Range(6.,15.);}
            else if(U<S.LieFraction*.5&&S.bHasLie){A.Target=A.Pos.XY();SetState(A,EState::Lie,T);A.NextDecision=T+A.Rng.Range(60.,300.);}
            else if(U<.3){A.Target=PickTarget(A.Rng,S,A.Pos.XY(),FMath::Max(1.5,Spacing),A.Pos.XY());SetState(A,EState::Walk,T);A.NextDecision=T+A.Rng.Range(4.,10.);}
            else if(U<.88){A.Target=A.Pos.XY();SetState(A,EState::Graze,T);A.NextDecision=T+A.Rng.Range(6.,25.);}
            else{A.Target=A.Pos.XY();SetState(A,EState::Stand,T);A.NextDecision=T+A.Rng.Range(3.,10.);}
        }
        if(A.State==EState::Lie||A.State==EState::Sit){A.Vel=FV3();continue;}
        const FVector2D To=A.Target-A.Pos.XY();const double D=To.Size();
        const double Sp=A.State==EState::Graze?(D>.4?.18:0.):D>.3?S.Walk*A.Pace*.75:0.;
        GroundMove(A,S,To,Sp);
        if(A.State==EState::Walk&&D<.3){SetState(A,A.Rng.U()<.75?EState::Graze:EState::Stand,T);A.NextDecision=T+A.Rng.Range(4.,15.);}
    }
}

void FSim::StepSolitary(int32 G,double T) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];
    for(int32 M:Gr.Members) {
        auto& A=Animals[M];FVector2D Dd;double Dist;
        if(NearestThreat(A.Pos.XY(),FMath::Max(S.FleePerson,S.FleeVehicle)+2.,S,Dd,Dist)&&A.State!=EState::Run){
            A.Target=PickTarget(A.Rng,S,A.Pos.XY()+Dd*7.,3.,A.Pos.XY());SetState(A,EState::Run,T);A.NextDecision=T+A.Rng.Range(3.,6.);}
        if(T>=A.NextDecision) {
            const double U=A.Rng.U();
            if(U<.45){A.Target=PickTarget(A.Rng,S,Gr.Home,Gr.Radius,A.Pos.XY());SetState(A,EState::Walk,T);A.NextDecision=T+A.Rng.Range(8.,25.);}
            else if(U<.8&&S.bHasSit){A.Target=A.Pos.XY();SetState(A,EState::Sit,T);A.NextDecision=T+A.Rng.Range(15.,90.);}
            else{A.Target=A.Pos.XY();SetState(A,EState::Stand,T);A.NextDecision=T+A.Rng.Range(4.,15.);}
        }
        if(A.State==EState::Sit||A.State==EState::Lie){A.Vel=FV3();continue;}
        const FVector2D To=A.Target-A.Pos.XY();const double D=To.Size();
        const double Sp=D<.25?0.:A.State==EState::Run?S.Trot*A.Pace:S.Walk*A.Pace;
        GroundMove(A,S,To,Sp);
        if(D<.25&&(A.State==EState::Walk||A.State==EState::Run)){SetState(A,S.bHasSit&&A.Rng.U()<.6?EState::Sit:EState::Stand,T);A.NextDecision=T+A.Rng.Range(5.,40.);}
    }
}

// ------------------------------------------------------------------------------------------------ hard separation (ground / water)
void FSim::Separate() {
    const double C=4.;CellHead.Init(-1,FMath::Max(1,int32(Grid.W*Grid.Cell/C+1)*int32(Grid.H*Grid.Cell/C+1)));CellNext.Init(-1,Animals.Num());
    const int32 W=int32(Grid.W*Grid.Cell/C+1),H=int32(Grid.H*Grid.Cell/C+1);
    for(int32 I=0;I<Animals.Num();++I){const auto& A=Animals[I];if(A.bAirborne)continue;const int32 X=FMath::Clamp(int32((A.Pos.X-Grid.X0)/C),0,W-1),Y=FMath::Clamp(int32((A.Pos.Y-Grid.Y0)/C),0,H-1);CellNext[I]=CellHead[Y*W+X];CellHead[Y*W+X]=I;}
    for(int32 Iter=0;Iter<2;++Iter)for(int32 I=0;I<Animals.Num();++I) {
        auto& A=Animals[I];if(A.bAirborne)continue;const FSpecies& SA=Config.Species[A.Species];
        const int32 CX=FMath::Clamp(int32((A.Pos.X-Grid.X0)/C),0,W-1),CY=FMath::Clamp(int32((A.Pos.Y-Grid.Y0)/C),0,H-1);
        for(int32 Y=FMath::Max(0,CY-1);Y<=FMath::Min(H-1,CY+1);++Y)for(int32 X=FMath::Max(0,CX-1);X<=FMath::Min(W-1,CX+1);++X)for(int32 J=CellHead[Y*W+X];J>=0;J=CellNext[J]) {
            if(J<=I)continue;auto& B=Animals[J];if(B.bAirborne)continue;const FSpecies& SB=Config.Species[B.Species];
            const double Min=SA.Radius*A.Scale+SB.Radius*B.Scale;FVector2D D=A.Pos.XY()-B.Pos.XY();double Dd=D.Size();
            if(Dd>=Min)continue;if(Dd<1e-6){D=Dir(double((I*31+J)%17));Dd=1e-6;}
            const FVector2D N=D/Dd;const double Need=(Min-Dd)*.5;
            const bool WA=A.State==EState::Swim,WB=B.State==EState::Swim;
            const FVector2D PA=A.Pos.XY()+N*Need,PB=B.Pos.XY()-N*Need;
            const bool LockA=A.State==EState::Lie||A.State==EState::Sit,LockB=B.State==EState::Lie||B.State==EState::Sit;
            if(A.Perch>=3||B.Perch>=3)continue;   // tree / wire perches keep their slots
            const bool RA=OnRoof(Grid,A.Pos),RB=OnRoof(Grid,B.Pos);if(RA!=RB)continue;   // a roof bird and a street bird do not touch
            if(!LockA&&(WA?WaterOk(PA,.25):RA?RoofOk(Grid,PA,A.Pos.Z):GroundOk(SA,PA))){A.Pos.X=PA.X;A.Pos.Y=PA.Y;}
            if(!LockB&&(WB?WaterOk(PB,.25):RB?RoofOk(Grid,PB,B.Pos.Z):GroundOk(SB,PB))){B.Pos.X=PB.X;B.Pos.Y=PB.Y;}
        }
    }
    for(auto& A:Animals){if(A.bAirborne||Elevated(Grid,A))continue;const float Lv=Grid.LevelAt(A.Pos.XY());const double Gz=Grid.GroundAt(A.Pos.XY());
        const bool Float=!IsNaN(Lv)&&(A.State==EState::Swim||(A.State==EState::Graze&&double(Lv)-Gz>Config.Species[A.Species].MaxWade));   // dabbling on deep water floats
        A.Pos.Z=Float?double(Lv):Gz;}
}

// ------------------------------------------------------------------------------------------------ leashed dogs
FLeashPose LeashPose(const FVector2D& OwnerPos,const FVector2D& OwnerVel,double OwnerHeading,double OwnerGait,bool OwnerStill,double T,const FLeashParams& P) {
    FLeashPose Out;const double W=2*PI*P.Wander,Ph=P.Phase;
    // owner frame: f forward, s to the dog's side
    const FVector2D F=Dir(OwnerHeading),Sd=Perp(F)*(P.Side>=0?1.:-1.);
    double Fw,Sw,dFw,dSw;
    if(!OwnerStill) {
        Fw=P.Length*(.15+.35*FMath::Sin(W*T+Ph)+.12*FMath::Sin(2.3*W*T+1.7*Ph));dFw=P.Length*(.35*W*FMath::Cos(W*T+Ph)+.12*2.3*W*FMath::Cos(2.3*W*T+1.7*Ph));
        Sw=FMath::Abs(P.Side)*(1+.35*FMath::Sin(1.7*W*T+2.1*Ph));dSw=FMath::Abs(P.Side)*.35*1.7*W*FMath::Cos(1.7*W*T+2.1*Ph);
    } else {   // owner standing: the dog circles slowly within the leash (sniffing), or sits beside
        const double A=Ph+.25*W*T*(P.bSitter?.2:1.);const double R=P.bSitter?.55:P.Length*.75;
        Fw=R*FMath::Cos(A);Sw=FMath::Abs(P.Side)*.6+R*.5*FMath::Sin(A);dFw=-R*.25*W*FMath::Sin(A)*(P.bSitter?.2:1.);dSw=R*.5*.25*W*FMath::Cos(A)*(P.bSitter?.2:1.);
    }
    Out.Pos=OwnerPos+F*Fw+Sd*Sw;Out.Vel=OwnerVel+F*dFw+Sd*dSw;
    const double Sp=Out.Vel.Size();
    Out.Heading=Sp>.12?FMath::Atan2(Out.Vel.Y,Out.Vel.X):OwnerHeading+(OwnerStill?.6*FMath::Sin(.3*W*T+Ph):0.);
    Out.Gait=OwnerGait+Fw;   // travelled distance along the owner's path + forward wander (feet stay planted on the way)
    Out.State=Sp<.12?(OwnerStill&&P.bSitter?EState::Sit:OwnerStill?EState::Graze:EState::Stand):Sp<2.?EState::Walk:EState::Trot;
    return Out;
}

}
