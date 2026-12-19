// Original MIT. Wildlife v2 flight behaviours for truthwild::FSim (see TruthWildlifeSim.h; same determinism contract: pure
// functions of the group / animal RNG streams, fixed 20 Hz steps, no engine dependency).
//   aerial hawkers (swallows, martins, swifts): always airborne, agile foraging flight on random waypoints inside a foraging area
//     (swallows low over water / fields, sometimes skimming the water to drink; swifts higher in chasing "screaming parties"),
//     flap bursts and glides, swallows rest in rows on overhead wires (spot kind 4) when the scene has utility lines;
//   formation flyers (geese, cranes): ground / water life of a flock (grazing, swimming, flushing, landing: StepGroundFlock), but
//     flights in a V or echelon (slot behind and beside the bird ahead, arm spacing ~1.2 wingspans), take-off runs on water;
//     transit skeins (always airborne) cross the scene at altitude on straight flight lines and come back later on another line;
//   murmurations (starlings at dusk): one large flock over its roost, topological boids (7 nearest neighbours: separation,
//     alignment, cohesion), a soft roost tether and a virtual falcon whose passes make the escape waves.
// Wingbeat: the flap clip is baked at the species' cruise wingbeat frequency; WingbeatHz raises it in slow flight (power curve:
// induced power), climbs and take-off, with a small individual spread (Pennycuick 2008, Modelling the flying bird, ch. 3/6).
#include "TruthWildlifeSim.h"

namespace truthwild {
namespace flightv2 {
constexpr double G0=9.81;
FVector2D Dir2(double H){return FVector2D(FMath::Cos(H),FMath::Sin(H));}
FVector2D Unit2(const FVector2D& V){const double S=V.Size();return S>1e-9?V/S:FVector2D::ZeroVector;}
FVector2D Left2(const FVector2D& D){return FVector2D(-D.Y,D.X);}
bool Nan(double X){return X!=X;}
// rotate horizontal velocity V towards direction D by at most MaxTurn radians
FVector2D TurnTowards(const FVector2D& V,const FVector2D& D,double MaxTurn,double Speed) {
    const double H=V.SizeSquared()>1e-6?FMath::Atan2(V.Y,V.X):FMath::Atan2(D.Y,D.X);const double Hd=FMath::Atan2(D.Y,D.X);
    const double Dh=FMath::UnwindRadians(Hd-H);return Dir2(H+FMath::Clamp(Dh,-MaxTurn,MaxTurn))*Speed;
}
}
using namespace flightv2;

double WingbeatHz(const FSpecies& S,const FAnimal& A,double Dt) {
    const double Vh=FVector2D(A.Pos.X-A.PrevPos.X,A.Pos.Y-A.PrevPos.Y).Size()/FMath::Max(Dt,1e-6);
    const double Vz=(A.Pos.Z-A.PrevPos.Z)/FMath::Max(Dt,1e-6);
    const double Vmp=FMath::Max(1.,S.Fly*.8);                                   // ~ minimum-power speed
    const double Slow=FMath::Clamp((Vmp-Vh)/Vmp,0.,1.);                          // induced power rises as speed drops
    const double Climb=FMath::Clamp(Vz/FMath::Max(1.,.25*S.Fly),0.,1.);
    const double Ind=1.+.4*(double(A.Pace)-1.);                                   // +-5 % individual spread
    return S.FlapHz*(1.+.35*Slow*FMath::Sqrt(Slow)+.2*Climb)*Ind;
}

double FSim::AirFloor(const FVector2D& P,double R) const {
    double F=FlightFloor(P,R);const float L=Grid.LevelAt(P);if(!Nan(L))F=FMath::Max(F,double(L));return F;
}

// ------------------------------------------------------------------------------------------------ init (called by Init per group)
void FSim::InitFlightGroup(int32 G) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];FRng& R=Gr.Rng;
    const double Margin=12.;auto Inside=[&](const FVector2D& P){return Grid.Inside(P,Margin);};
    if(S.Behaviour==EBehaviour::AerialHawker) {
        Gr.Mode=EMode::Air;Gr.Center=Gr.Home;Gr.Until=R.Range(40.,140.);
        for(int32 K=0;K<Gr.Members.Num();++K) {
            FAnimal& A=Animals[Gr.Members[K]];FVector2D P=Gr.Center+Dir2(A.Rng.Range(-PI,PI))*Gr.Radius*FMath::Sqrt(A.Rng.U());if(!Inside(P))P=Gr.Center;
            const double Z=AirFloor(P,1.)+A.Rng.Range(S.AltLo,S.AltHi);A.Pos=FV3(P.X,P.Y,Z);A.bAirborne=true;A.bLanded=false;A.State=EState::Fly;
            A.Heading=A.Rng.Range(-PI,PI);A.Vel=FV3(FMath::Cos(A.Heading)*S.Fly,FMath::Sin(A.Heading)*S.Fly,0);A.AirOffset=A.Pos;A.NextDecision=0;A.FlapUntil=A.Rng.Range(0.,.6);
            A.PrevPos=A.Pos;A.PrevHeading=A.Heading;A.PrevState=A.State;A.FromState=A.State;
        }
    } else if(S.Behaviour==EBehaviour::Formation&&!S.bTransit) {
        Gr.Theta=R.Range(.45,.7);Gr.ThermalR=R.U()<.2?1.:0.;   // V half-angle (rad, full V 52-80 deg), echelon flag (kept for every flight of the flock)
    } else if(S.Behaviour==EBehaviour::Formation&&S.bTransit) {
        Gr.Mode=EMode::Transit;Gr.Alt=R.Range(S.AltLo,S.AltHi);Gr.Theta=R.Range(.45,.7);Gr.ThermalR=R.U()<.2?1.:0.;   // V half-angle (rad), echelon flag
        // a flight line through a random point of the scene; the skein starts somewhere on it (inside or up to ~1 min away)
        const FVector2D C(Grid.X0+Grid.W*Grid.Cell*R.Range(.2,.8),Grid.Y0+Grid.H*Grid.Cell*R.Range(.2,.8));const FVector2D D=Dir2(R.Range(-PI,PI));
        const FVector2D P0=C-D*R.Range(-150.,S.Fly*60.);
        Gr.Anchor=FV3(P0.X,P0.Y,AirFloor(C,10.)+Gr.Alt);Gr.AnchorVel=FV3(D.X*S.Fly,D.Y*S.Fly,0);Gr.Center=C;Gr.Until=-1;
        for(int32 K=0;K<Gr.Members.Num();++K){FAnimal& A=Animals[Gr.Members[K]];A.bAirborne=true;A.bLanded=false;A.State=EState::Fly;A.Pos=Gr.Anchor-FV3(D.X,D.Y,0)*(K*3.);
            A.Vel=Gr.AnchorVel;A.Heading=FMath::Atan2(D.Y,D.X);A.PrevPos=A.Pos;A.PrevHeading=A.Heading;A.PrevState=A.State;A.FromState=A.State;A.FlapUntil=A.Rng.Range(0.,2.);}
        FormationAir(G,0.,true);
        for(int32 M:Gr.Members){FAnimal& A=Animals[M];A.PrevPos=A.Pos;}
    } else if(S.Behaviour==EBehaviour::Murmuration) {
        Gr.Mode=EMode::Air;Gr.Center=Gr.Home;Gr.Alt=R.Range(S.AltLo,S.AltHi);Gr.Radius=FMath::Clamp(18.*FMath::Exp(FMath::Loge(double(FMath::Max(1,Gr.Members.Num())))/3.),40.,140.);
        Gr.Threat=Gr.Home;Gr.Until=R.Range(4.,12.);   // virtual falcon: next pass
        const FVector2D D=Dir2(R.Range(-PI,PI));
        for(int32 K=0;K<Gr.Members.Num();++K) {
            FAnimal& A=Animals[Gr.Members[K]];const double Rr=.35*Gr.Radius*FMath::Exp(FMath::Loge(FMath::Max(1e-6,A.Rng.U()))/3.);const double Az=A.Rng.Range(-PI,PI),El=A.Rng.Range(-.5,.5);
            A.Pos=FV3(Gr.Center.X+Rr*FMath::Cos(Az)*FMath::Cos(El),Gr.Center.Y+Rr*FMath::Sin(Az)*FMath::Cos(El),AirFloor(Gr.Center,20.)+Gr.Alt+Rr*.4*FMath::Sin(El));
            A.Vel=FV3(D.X*S.Fly,D.Y*S.Fly,0)+FV3(A.Rng.Range(-1.,1.),A.Rng.Range(-1.,1.),A.Rng.Range(-.3,.3));A.Heading=FMath::Atan2(A.Vel.Y,A.Vel.X);
            A.bAirborne=true;A.bLanded=false;A.State=EState::Fly;A.PrevPos=A.Pos;A.PrevHeading=A.Heading;A.PrevState=A.State;A.FromState=A.State;A.FlapUntil=A.Rng.Range(0.,.8);
        }
    }
}

// ------------------------------------------------------------------------------------------------ swallows / swifts
void FSim::StepHawker(int32 G,double T) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];const double Dt=Config.Dt;
    const bool High=S.AltLo>=8.;   // swifts: high chasing parties; swallows / martins: low over water and fields
    // wire rest: the party settles on one wire for a while (swallows / martins; needs utility wires in the scene)
    int32 Wire=-1;for(int32 I=0;I<S.Spots.Num();++I)if(S.Spots[I].Kind==4&&(Wire<0||FVector2D::DistSquared(S.Spots[I].XY,Gr.Center)<FVector2D::DistSquared(S.Spots[Wire].XY,Gr.Center)))Wire=I;
    if(Gr.Mode==EMode::Air&&T>Gr.Until) {
        if(Wire>=0&&!High&&Gr.Rng.U()<.45){Gr.Mode=EMode::Ground;Gr.Spot=Wire;Gr.ModeT0=T;Gr.Until=T+Gr.Rng.Range(25.,90.);
            for(int32 K=0;K<Gr.Members.Num();++K){FAnimal& A=Animals[Gr.Members[K]];const auto& Sp=S.Spots[Wire];
                const double Off=(K-.5*(Gr.Members.Num()-1))*A.Rng.Range(.22,.45)+A.Rng.Range(-.06,.06);
                A.Target=Sp.XY+Dir2(Sp.Dir)*Off;A.FlightPhase=0;}}
        else Gr.Until=T+Gr.Rng.Range(40.,140.);
    } else if(Gr.Mode==EMode::Ground&&T>Gr.Until){Gr.Mode=EMode::Air;Gr.ModeT0=T;Gr.Until=T+Gr.Rng.Range(60.,180.);
        for(int32 M:Gr.Members){FAnimal& A=Animals[M];A.Delay=T+A.Rng.Range(0.,6.);}}
    const double Turn=FMath::Max(1.,double(S.TurnG))*G0;   // lateral acceleration limit (agile)
    for(int32 K=0;K<Gr.Members.Num();++K) {
        FAnimal& A=Animals[Gr.Members[K]];
        // perched on the wire
        if(!A.bAirborne) {
            if(Gr.Mode==EMode::Air&&T>=A.Delay){A.bAirborne=true;A.bLanded=false;A.Perch=0;SetState(A,EState::TakeOff,T);A.Vel=FV3(FMath::Cos(A.Heading)*2.,FMath::Sin(A.Heading)*2.,-.5);A.AirOffset=A.Pos;A.NextDecision=T;}
            else{A.Vel=FV3();if(T>=A.NextDecision){SetState(A,A.Rng.U()<.25?EState::Graze:EState::Stand,T);A.NextDecision=T+A.Rng.Range(1.5,6.);}continue;}
        }
        const FVector2D P=A.Pos.XY();FVector2D Vh(A.Vel.X,A.Vel.Y);
        double ZWant;FVector2D To;double Sp=S.Fly*(.85+.2*FMath::Sin(T*1.3+A.Id*1.7));
        if(Gr.Mode==EMode::Ground&&Gr.Spot>=0) {   // approach the wire slot and land
            const auto& Spot=S.Spots[Gr.Spot];To=A.Target-P;const double D=To.Size();ZWant=Spot.Z+FMath::Min(D*.3,6.);Sp=FMath::Min(Sp,D*1.2+.6);
            if(D<.35&&FMath::Abs(A.Pos.Z-Spot.Z)<.4){A.Pos=FV3(A.Target.X,A.Target.Y,Spot.Z);A.Vel=FV3();A.bAirborne=false;A.bLanded=true;A.Perch=4;A.Pitch=0;A.Bank=0;
                A.Heading=Spot.Dir+(A.Rng.U()<.5?PI*.5:-PI*.5);SetState(A,EState::Stand,T);A.NextDecision=T+A.Rng.Range(1.,4.);continue;}
            if(D<6.)SetState(A,EState::Land,T);
        } else {
            // waypoints: random inside the foraging area; swifts chase the bird ahead in their party
            if(T>=A.NextDecision||FVector2D::Distance(A.AirOffset.XY(),P)<4.) {
                // next waypoint: random inside the foraging area, preferring legs without tall obstacles (fly round towers, not up them)
                auto SegTop=[&](const FVector2D& Aa,const FVector2D& Bb){const int32 Ns=FMath::Max(1,int32(FVector2D::Distance(Aa,Bb)/6.));double M=-1e9;
                    for(int32 Kk=0;Kk<=Ns;++Kk)M=FMath::Max(M,AirFloor(Aa+(Bb-Aa)*(double(Kk)/Ns),2.));return M;};
                FVector2D Q=P;double Qz=0,BestCost=1e18;
                for(int32 Try=0;Try<4;++Try) {
                    FVector2D Cq=Gr.Center+Dir2(A.Rng.Range(-PI,PI))*Gr.Radius*FMath::Sqrt(A.Rng.U());
                    for(int32 It=0;It<6&&!Grid.Inside(Cq,15.);++It)Cq=(Cq+Gr.Center)*.5;
                    const uint8 H=Grid.HabAt(Cq);const bool Water=H==HWaterShallow||H==HWaterDeep||H==HSea;
                    double Alt=A.Rng.Range(S.AltLo,S.AltHi);
                    if(!High&&(Water||H==HPasture||H==HGrassland||H==HCropland||H==HWetland))Alt=S.AltLo+(Alt-S.AltLo)*.35;   // low over water / fields
                    if(!High&&Water&&A.Rng.U()<.15)Alt=.25;                                                                    // drinking skim
                    const double Top=SegTop(P,Cq);const double Z=FMath::Max(AirFloor(Cq,1.5)+Alt,Top+4.);const double Cost=FMath::Max(0.,Top-A.Pos.Z);
                    if(Cost<BestCost){BestCost=Cost;Q=Cq;Qz=Z;}if(Cost<5.)break;
                }
                A.AirOffset=FV3(Q.X,Q.Y,Qz);A.NextDecision=T+A.Rng.Range(1.5,5.);
            }
            FV3 Goal=A.AirOffset;
            if(High&&K>0&&(K%4)!=0){const FAnimal& L=Animals[Gr.Members[K-1]];if(L.bAirborne)Goal=L.Pos-FV3(L.Vel.X,L.Vel.Y,L.Vel.Z)*(.35+.1*(K%3));}
            To=Goal.XY()-P;ZWant=Goal.Z;
        }
        {double Ahead=-1e9;for(double Tl:{.5,1.,1.6})Ahead=FMath::Max(Ahead,AirFloor(P+Vh*Tl,1.5));if(ZWant>.5)ZWant=FMath::Max(ZWant,Ahead+2.);}   // look ahead
        // horizontal: turn at most a_lat / v per second, speed varies smoothly
        const double V0=FMath::Max(2.,Vh.Size());const FVector2D Dd=Unit2(To).SizeSquared()>.5?Unit2(To):Unit2(Vh);
        Vh=TurnTowards(Vh,Dd,Turn/V0*Dt,FMath::Lerp(V0,Sp,FMath::Min(1.,2.*Dt)));
        // vertical: towards the wanted height, never below the floor (ground, water surface, roofs, crowns)
        const FVector2D N2=P+Vh*Dt;const double Floor=FMath::Max(AirFloor(N2,1.),AirFloor(P+Vh*.6,1.5))+(ZWant<1.?.2:.6);
        double Vz=FMath::Clamp((FMath::Max(ZWant,Floor)-A.Pos.Z)*1.2,-3.,3.);
        double Nz=A.Pos.Z+Vz*Dt;FVector2D N3=N2;
        if(Nz<Floor){if(Floor-A.Pos.Z<=5.*Dt)Nz=Floor;else {   // wall: slide along it, else climb in place
            bool Slid=false;const double H0=FMath::Atan2(Vh.Y,Vh.X),Spd=Vh.Size();
            for(double Ang:{.7,-.7,1.4,-1.4,2.1,-2.1}){const FVector2D Vt=Dir2(H0+Ang)*Spd;const FVector2D Q=P+Vt*Dt;const double Fq=AirFloor(Q,1.)+.6;
                if(Fq-A.Pos.Z<=5.*Dt){N3=Q;Nz=FMath::Max(Nz,Fq);Vh=Vt;Slid=true;A.NextDecision=T;break;}}
            if(!Slid){N3=P;Nz=A.Pos.Z+5.*Dt;Vh=Vh*.2;}}}
        A.Pos=FV3(N3.X,N3.Y,Nz);A.Vel=FV3(Vh.X,Vh.Y,(Nz-A.PrevPos.Z)/Dt);
        // flap bursts and glides
        if(A.State==EState::TakeOff){if(T-A.StateT0>.6){SetState(A,EState::Fly,T);A.FlapUntil=T+A.Rng.Range(.3,.8);}continue;}
        if(A.State==EState::Land)continue;
        if(T>=A.FlapUntil){if(A.State==EState::Glide||Vz>1.){SetState(A,EState::Fly,T);A.FlapUntil=T+(High?A.Rng.Range(.4,1.1):A.Rng.Range(.25,.8));}
                           else{SetState(A,EState::Glide,T);A.FlapUntil=T+(High?A.Rng.Range(.5,2.2):A.Rng.Range(.2,.7));}}
    }
}

// ------------------------------------------------------------------------------------------------ geese / cranes: V formations
// Slot k (0 = leader): rank r = (k + 1) / 2, side alternating (echelon: one side); behind by r d cos(a), beside by r d sin(a), d = 1.2
// wingspans; a slow phase drift per bird keeps the V alive. Snap=true places members on their slots (init).
void FSim::FormationAir(int32 G,double T,bool Snap) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];const double Dt=Config.Dt;
    const FVector2D Fw=Unit2(FVector2D(Gr.AnchorVel.X,Gr.AnchorVel.Y)).SizeSquared()>.5?Unit2(FVector2D(Gr.AnchorVel.X,Gr.AnchorVel.Y)):FVector2D(1,0);
    const FVector2D Lf=Left2(Fw);const double Half=Gr.Theta>.1?Gr.Theta:.55;const bool Echelon=Gr.ThermalR>.5;
    for(int32 K=0;K<Gr.Members.Num();++K) {
        FAnimal& A=Animals[Gr.Members[K]];if(!A.bAirborne)continue;
        const double Ws=FMath::Max(.5,double(S.Wingspan)*S.ScaleMean);const double D=1.3*Ws;   // one spacing for the whole skein (per-bird scale would drift the far slots)
        const double Jit=.12*Ws*FMath::Sin(T*.37+A.Id);   // absolute jitter (not x rank)
        const int32 Rank=Echelon?K:(K+1)/2;const double Side=Echelon?1.:(K%2?1.:-1.);
        const FVector2D Off=-Fw*((Rank*D+Jit)*FMath::Cos(Half))+Lf*(Side*(Rank*D+Jit)*FMath::Sin(Half));
        const FV3 Slot=Gr.Anchor+FV3(Off.X,Off.Y,-.15*Rank+.25*FMath::Sin(T*.5+A.Id*.9));
        if(Snap){A.Pos=Slot;A.Vel=Gr.AnchorVel;continue;}
        FV3 Want=Gr.AnchorVel+(Slot-A.Pos)*1.1;
        for(int32 J:Gr.Members){const FAnimal& B=Animals[J];if(&B==&A||!B.bAirborne)continue;const FV3 Dd=A.Pos-B.Pos;const double L=Dd.Size();   // keep a wingspan apart while joining
            if(L<Ws&&L>1e-6)Want=Want+Dd*((Ws-L)/(L*Ws)*S.Fly*.8);}
        const double Hs=FMath::Sqrt(Want.X*Want.X+Want.Y*Want.Y),Hi=S.Fly*1.35,Lo=S.Fly*.55;
        if(Hs>Hi){Want.X*=Hi/Hs;Want.Y*=Hi/Hs;}else if(Hs<Lo&&Hs>1e-6){Want.X*=Lo/Hs;Want.Y*=Lo/Hs;}
        Want.Z=FMath::Clamp(Want.Z,-2.5,2.5);
        if(A.State==EState::TakeOff&&T-A.StateT0<1.){Want.Z=FMath::Min(Want.Z,.6);}   // take-off run (pattering over water / running)
        FV3 Dv=Want-A.Vel;const double Acc=6.*Dt;if(Dv.Size()>Acc)Dv=Dv*(Acc/Dv.Size());FV3 V=A.Vel+Dv;
        FV3 N=A.Pos+V*Dt;const double Fl=AirFloor(N.XY(),.8)+.3;
        if(N.Z<Fl){if(N.Z+5.*Dt>=Fl)N.Z=Fl;else{N=FV3(A.Pos.X,A.Pos.Y,A.Pos.Z+5.*Dt);V=FV3(0,0,5.);}}
        A.Pos=N;A.Vel=V;
        if(A.State==EState::TakeOff){if(T-A.StateT0>1.6){SetState(A,EState::Fly,T);A.FlapUntil=T+A.Rng.Range(2.,6.);}continue;}
        // large birds flap steadily in formation, with short glides (cranes glide more)
        if(T>=A.FlapUntil){if(A.State==EState::Glide||V.Z>.8){SetState(A,EState::Fly,T);A.FlapUntil=T+A.Rng.Range(3.,9.);}else{SetState(A,EState::Glide,T);A.FlapUntil=T+A.Rng.Range(.6,2.);}}
    }
}

void FSim::StepFormation(int32 G,double T) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];const double Dt=Config.Dt;
    if(Gr.Mode==EMode::Transit) {   // skein crossing the scene; after leaving it waits, then comes back on another line
        const double Ext=FMath::Max(Grid.W,Grid.H)*Grid.Cell;const FVector2D Mid(Grid.X0+Grid.W*Grid.Cell*.5,Grid.Y0+Grid.H*Grid.Cell*.5);
        if(Gr.Until<0&&FVector2D::Distance(Gr.Anchor.XY(),Mid)>Ext*.5+250.&&FVector2D::DotProduct(Gr.Anchor.XY()-Mid,FVector2D(Gr.AnchorVel.X,Gr.AnchorVel.Y))>0)
            Gr.Until=T+Gr.Rng.Range(30.,150.);
        if(Gr.Until>=0&&T>Gr.Until) {   // new flight line: enter from the far side of a random chord, keep altitude
            const FVector2D C(Grid.X0+Grid.W*Grid.Cell*Gr.Rng.Range(.2,.8),Grid.Y0+Grid.H*Grid.Cell*Gr.Rng.Range(.2,.8));const FVector2D D=Dir2(Gr.Rng.Range(-PI,PI));
            const FVector2D Shift=(C-D*(Ext*.5+200.))-Gr.Anchor.XY();Gr.Anchor=Gr.Anchor+FV3(Shift.X,Shift.Y,0);Gr.AnchorVel=FV3(D.X*S.Fly,D.Y*S.Fly,0);Gr.Until=-1;
            for(int32 M:Gr.Members){FAnimal& A=Animals[M];A.Pos=A.Pos+FV3(Shift.X,Shift.Y,0);A.PrevPos=A.Pos-A.Vel*Dt;}   // off-scene teleport (> 200 m outside)
            FormationAir(G,T,true);for(int32 M:Gr.Members){FAnimal& A=Animals[M];A.PrevPos=A.Pos-Gr.AnchorVel*Dt;}
        }
        const double Z=AirFloor(Gr.Anchor.XY()+FVector2D(Gr.AnchorVel.X,Gr.AnchorVel.Y)*3.,25.)+Gr.Alt;
        Gr.AnchorVel.Z=FMath::Clamp((Z-Gr.Anchor.Z)*.3,-1.5,1.5);
        const double Yaw=.012*FMath::Sin(T*.11+G);   // gentle meander of the line
        const FVector2D Vh=Dir2(FMath::Atan2(Gr.AnchorVel.Y,Gr.AnchorVel.X)+Yaw*Dt)*S.Fly;Gr.AnchorVel.X=Vh.X;Gr.AnchorVel.Y=Vh.Y;
        Gr.Anchor=Gr.Anchor+Gr.AnchorVel*Dt;
        FormationAir(G,T,false);return;
    }
    if(Gr.Mode!=EMode::Air||Gr.bLanding) {   // grazing / swimming / flushing / landing: the flock machinery
        const EMode Before=Gr.Mode;StepGroundFlock(G,T);
        if(Before!=EMode::Air&&Gr.Mode==EMode::Air)   // just flushed: big birds take off one after another (running / pattering), not all at once
            for(int32 K=0;K<Gr.Members.Num();++K){FAnimal& A=Animals[Gr.Members[K]];if(!A.bAirborne)A.Delay=FMath::Max(A.Delay,T+K*.28+A.Rng.Range(0.,.2));}
        return;
    }
    // V flight along the planned path (the same anchor the ground flock uses), members on their slots
    const FV3 Wp=Gr.Path.IsValidIndex(Gr.PathIdx)?Gr.Path[Gr.PathIdx]:Gr.Anchor;
    FV3 To=Wp-Gr.Anchor;const double Dh=FMath::Sqrt(To.X*To.X+To.Y*To.Y);
    const double Need=To.Z>0&&Dh>1e-3?To.Z/(Dh/(S.Fly*.9)):0.;const double Sp=S.Fly*.9*(Need>2.5?FMath::Max(.25,2.5/Need):1.);
    FV3 Want=Dh>1e-6?FV3(To.X/Dh*Sp,To.Y/Dh*Sp,FMath::Clamp(To.Z*.6,-2.5,2.5)):FV3();
    const double Floor=AirFloor(Gr.Anchor.XY()+FVector2D(Want.X,Want.Y)*2.,8.)+4.;if(Gr.Anchor.Z<Floor)Want.Z=FMath::Max(Want.Z,1.5);
    FV3 Dv=Want-Gr.AnchorVel;const double Acc=3.*Dt;if(Dv.Size()>Acc)Dv=Dv*(Acc/Dv.Size());Gr.AnchorVel=Gr.AnchorVel+Dv;Gr.Anchor=Gr.Anchor+Gr.AnchorVel*Dt;
    if(Dh<FMath::Max(8.,S.Fly*.9)&&Gr.PathIdx<Gr.Path.Num()-1){++Gr.PathIdx;if(Gr.PathIdx==Gr.Path.Num()-1)Gr.bLanding=true;}
    for(int32 M:Gr.Members) {   // take-off after the individual delay (water: pattering run)
        FAnimal& A=Animals[M];
        if(A.FlightPhase==0){if(T>=A.Delay){A.bAirborne=true;A.bLanded=false;A.FlightPhase=1;A.Perch=0;SetState(A,EState::TakeOff,T);A.Vel=FV3(Gr.AnchorVel.X*.4,Gr.AnchorVel.Y*.4,.4);}
                             else{GroundMove(A,S,FVector2D::ZeroVector,0.,A.State==EState::Swim);}}
    }
    FormationAir(G,T,false);
    if(T-Gr.ModeT0>S.FlightHi*2.5+30.&&!Gr.bLanding){Gr.PathIdx=Gr.Path.Num()-1;Gr.bLanding=true;}
}

// ------------------------------------------------------------------------------------------------ starling murmurations
void FSim::StepMurmuration(int32 G,double T) {
    FGroup& Gr=Groups[G];const FSpecies& S=Config.Species[Gr.Species];const double Dt=Config.Dt;const int32 N=Gr.Members.Num();
    // virtual falcon: a pass through the flock every 6-20 s (escape waves)
    if(T>Gr.Until){Gr.Until=T+Gr.Rng.Range(6.,20.);Gr.ModeT0=T;Gr.Threat=Gr.Center+Dir2(Gr.Rng.Range(-PI,PI))*Gr.Radius*1.2;Gr.Path.Reset();
        const FVector2D D=Unit2(Gr.Center-Gr.Threat);Gr.Path.Add(FV3(D.X,D.Y,Gr.Rng.Range(-.2,.2)));}
    const bool Hunt=T-Gr.ModeT0<6.&&Gr.Path.Num();FV3 Falcon;
    if(Hunt){const FV3 D=Gr.Path[0];const double U=(T-Gr.ModeT0)*20.;Falcon=FV3(Gr.Threat.X+D.X*U,Gr.Threat.Y+D.Y*U,AirFloor(Gr.Center,20.)+Gr.Alt+D.Z*U*.3);}
    const double Ws=FMath::Max(.3,double(S.Wingspan));const double SepR=Ws*2.;const double Base=AirFloor(Gr.Center,30.)+Gr.Alt;
    TArray<FV3> Pos,Vel;Pos.SetNum(N);Vel.SetNum(N);for(int32 I=0;I<N;++I){Pos[I]=Animals[Gr.Members[I]].Pos;Vel[I]=Animals[Gr.Members[I]].Vel;}
    constexpr int32 KN=7;
    for(int32 I=0;I<N;++I) {
        FAnimal& A=Animals[Gr.Members[I]];
        int32 Nb[KN];double Nd[KN];int32 Cnt=0;   // 7 nearest neighbours (topological interaction, Ballerini et al. 2008)
        for(int32 J=0;J<N;++J){if(J==I)continue;const double D2=FMath::Square(Pos[J].X-Pos[I].X)+FMath::Square(Pos[J].Y-Pos[I].Y)+FMath::Square(Pos[J].Z-Pos[I].Z);
            if(Cnt<KN){int32 K=Cnt++;while(K>0&&Nd[K-1]>D2){Nd[K]=Nd[K-1];Nb[K]=Nb[K-1];--K;}Nd[K]=D2;Nb[K]=J;}
            else if(D2<Nd[KN-1]){int32 K=KN-1;while(K>0&&Nd[K-1]>D2){Nd[K]=Nd[K-1];Nb[K]=Nb[K-1];--K;}Nd[K]=D2;Nb[K]=J;}}
        FV3 Sep,Ali,Coh;
        for(int32 K=0;K<Cnt;++K){const FV3 D=Pos[I]-Pos[Nb[K]];const double Dd=FMath::Sqrt(Nd[K]);if(Dd<SepR&&Dd>1e-6)Sep=Sep+D*((SepR-Dd)/(Dd*SepR));Ali=Ali+Vel[Nb[K]];Coh=Coh+Pos[Nb[K]];}
        FV3 Acc;
        if(Cnt){Acc=Acc+Sep*(S.Fly*2.5)+(Ali*(1./Cnt)-Vel[I])*1.2+(Coh*(1./Cnt)-Pos[I])*.6;}
        // roost tether (horizontal radius, height band) + gentle rotation around the roost
        const FVector2D Rh=Pos[I].XY()-Gr.Center;const double Rd=Rh.Size();
        if(Rd>Gr.Radius*.7){const FVector2D In=-Unit2(Rh)*((Rd-Gr.Radius*.7)*.12);Acc.X+=In.X;Acc.Y+=In.Y;}
        const FVector2D Swirl=Left2(Unit2(Rh))*.6;Acc.X+=Swirl.X;Acc.Y+=Swirl.Y;
        const double Zr=Pos[I].Z-Base;const double Band=.35*Gr.Alt;   // free inside a height band (3D blob, not a sheet), soft walls outside
        Acc.Z+=(Zr>Band?-(Zr-Band)*.15:Zr<-Band?(-Band-Zr)*.15:0.)+.8*FMath::Sin(T*.7+Pos[I].X*.05+Pos[I].Y*.04);   // + slow vertical undulation of the flock
        if(Hunt){const FV3 D=Pos[I]-Falcon;const double Dd=D.Size();if(Dd<35.&&Dd>1e-3)Acc=Acc+D*(14./(Dd*FMath::Max(4.,Dd)));}
        if(Acc.Size()>15.)Acc=Acc*(15./Acc.Size());   // ~1.5 g manoeuvres
        FV3 V=Vel[I]+Acc*Dt;const double Hs=FMath::Sqrt(V.X*V.X+V.Y*V.Y);
        const double Lo=S.Fly*.75,Hi=S.Fly*1.15;if(Hs<Lo&&Hs>1e-6){V.X*=Lo/Hs;V.Y*=Lo/Hs;}else if(Hs>Hi){V.X*=Hi/Hs;V.Y*=Hi/Hs;}
        V.Z=FMath::Clamp(V.Z,-4.,4.);
        FV3 Nx=Pos[I]+V*Dt;const double Fl=AirFloor(Nx.XY(),1.)+3.;if(Nx.Z<Fl){Nx.Z=FMath::Min(Fl,Pos[I].Z+5.*Dt);V.Z=FMath::Max(V.Z,0.);}
        A.Pos=Nx;A.Vel=V;
        if(T>=A.FlapUntil){if(A.State==EState::Glide){SetState(A,EState::Fly,T);A.FlapUntil=T+A.Rng.Range(.4,1.2);}else{SetState(A,EState::Glide,T);A.FlapUntil=T+A.Rng.Range(.2,.6);}}
    }
}

}
