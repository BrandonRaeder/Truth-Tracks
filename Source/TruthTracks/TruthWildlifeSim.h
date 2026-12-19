#pragma once
// Original MIT. Deterministic wildlife simulation (wildlife_v1; tools/prepare_wildlife_v1.py prepares the habitat raster, species
// priors and groups). Fixed 20 Hz steps from a pre-roll with snapshots, exactly like truthcrowd::FSim: any query time is reproduced
// by replaying from the nearest snapshot, so tracks and every render shutter evaluate identical states.
// Behaviours (data-driven by the prepared file, nothing location-specific):
//   ground flocks (pigeons, sparrows, crows): walk/peck on a patch, flush (staggered take-off) from approaching people/vehicles or
//     spontaneously, boids flight (separation / alignment / cohesion around a moving flock anchor) to another landing spot, landing;
//   coastal birds (gulls): as ground flocks plus long gliding / soaring loops and swimming on water spots;
//   soaring birds (raptors): thermal circles (bank from turn rate), climbs, glides between thermals;
//   water birds (ducks): swim on water cells, move away from people, take off when pressed;
//   wading birds (herons/egrets): stand / stalk slowly in shallow water and wetland, fly off when disturbed;
//   herds (livestock, deer, antelope, ...): leader-led moves between suitable targets, members follow with spacing, grazing,
//     lying, alarm flight (run) from people / vehicles; free-roaming dogs and cats use the same machinery with their own params.
// Leashed dogs are a pure function of their owner's crowd state (LeashPose, used by the runtime): no simulation state.
// Threats (crowd pedestrians, replayed vehicles) come through IWildThreats at every step time; ground animals never enter
// buildings, carriageways, deep water or tree trunks / shrubs (habitat raster); flying birds stay above buildings / crowns.
// No engine/UObject dependency (tests/wildlife_sim.cpp builds it against the crowd CoreMinimal shim).
#include "CoreMinimal.h"

namespace truthwild {

enum class EBehaviour : uint8 {GroundFlock=0,CoastalBird=1,SoaringBird=2,WaterBird=3,WadingBird=4,Herd=5,FreeDog=6,Solitary=7,
    AerialHawker=8,Formation=9,Murmuration=10}; // v2 (TruthWildlifeFlight.cpp): swallows / swifts, geese / cranes in V, starling murmurations
// Animal state (drives the VAT clip choice in the runtime).
enum class EState : uint8 {Stand=0,Walk=1,Trot=2,Run=3,Graze=4,Lie=5,Sit=6,TakeOff=7,Fly=8,Glide=9,Land=10,Swim=11};
// Group mode.
enum class EMode : uint8 {Ground=0,Air=1,Water=2,Graze=3,Move=4,Alarm=5,Soar=6,Transit=7};
constexpr int32 NumHabitats=17;
enum EHab : uint8 {HNone=0,HBuilding,HCarriageway,HPaved,HUrbanGreen,HPasture,HGrassland,HCropland,HShrub,HForest,HWetland,HBare,HBeach,HSnow,HWaterShallow,HWaterDeep,HSea};
enum EFlag : uint8 {FBridge=1,FTrunk=2,FShrub=4,FCanopy=8,FSidewalk=16};

struct FV3 {double X=0,Y=0,Z=0;FV3(){}FV3(double x,double y,double z):X(x),Y(y),Z(z){}
    FV3 operator+(const FV3& o)const{return FV3(X+o.X,Y+o.Y,Z+o.Z);}FV3 operator-(const FV3& o)const{return FV3(X-o.X,Y-o.Y,Z-o.Z);}
    FV3 operator*(double s)const{return FV3(X*s,Y*s,Z*s);}double Size()const{return FMath::Sqrt(X*X+Y*Y+Z*Z);}FVector2D XY()const{return FVector2D(X,Y);}};

struct FRng {
    uint64 State=0x853c49e6748fea9bULL;
    explicit FRng(uint64 Seed=1){State=Seed*0x9E3779B97F4A7C15ULL+0x632BE59BD9B4E019ULL;Next();}
    uint32 Next(){uint64 Old=State;State=Old*6364136223846793005ULL+1442695040888963407ULL;uint32 X=uint32(((Old>>18u)^Old)>>27u);uint32 Rot=uint32(Old>>59u);return (X>>Rot)|(X<<((-int32(Rot))&31));}
    double U(){return (Next()>>8)*(1.0/16777216.0);}
    double Range(double A,double B){return A+(B-A)*U();}
    int32 Int(int32 N){return N<=1?0:int32(Next()%uint32(N));}
};

// 1 m habitat raster (row 0 = south).
struct FGrid {
    double X0=0,Y0=0,Cell=1;int32 W=0,H=0;
    TArray<float> Ground,Level,Top;TArray<uint8> Hab,Flags;
    bool Cell2(const FVector2D& P,int32& I,int32& J) const;
    float GroundAt(const FVector2D& P) const;   // bilinear
    float LevelAt(const FVector2D& P) const;    // nearest; NaN = dry
    float TopAt(const FVector2D& P,double R=0) const; // max obstacle top within R
    uint8 HabAt(const FVector2D& P) const;
    uint8 FlagsAt(const FVector2D& P) const;
    bool Inside(const FVector2D& P,double Margin=0) const {return P.X>X0+Margin&&P.Y>Y0+Margin&&P.X<X0+W*Cell-Margin&&P.Y<Y0+H*Cell-Margin;}
};

struct FSpot {FVector2D XY=FVector2D::ZeroVector;float Z=0;uint8 Kind=0;float Dir=0;}; // Kind 0 ground, 1 water surface, 2 flat roof, 3 tree crown, 4 overhead wire (perch at Z; Dir = wire bearing)
struct FSpecies {
    EBehaviour Behaviour=EBehaviour::Herd;bool bBird=false;
    float Walk=1,Trot=2.5f,Run=5,Fly=10,Glide=9,Swim=.4f;
    float FleePerson=5,FleeVehicle=8;uint8 FleeMode=1; // 0 none, 1 run, 2 fly, 3 swim
    float AltLo=5,AltHi=30,FlightLo=10,FlightHi=40,SpontPerMin=.05f,SoarFraction=0,ThermalRLo=25,ThermalRHi=50;bool bAlwaysAir=false;
    float SpacingLo=2,SpacingHi=6,GrazeLo=30,GrazeHi=120,MoveLo=6,MoveHi=25,LieFraction=0;
    float Length=1,Radius=.4f,Wingspan=0,MaxWade=0;  // body metres at scale 1 (asset dims); deepest water walked in
    float FlapHz=5,GrazeHz=.5f,StandHz=.25f,SwimHz=.6f;bool bHasTrot=true,bHasLie=false,bHasSit=false,bHasSwim=false;
    float Pref[NumHabitats]={};uint32 Allowed=0; // ground locomotion habitats (bit per code)
    TArray<FSpot> Spots;TArray<FV3> Thermals;
    double ScaleMean=1,ScaleSd=.05;TArray<float> VariantW;TArray<float> VariantScale;
    bool bTransit=false,bCircle=false;float TurnG=1.5f; // v2: transit skeins, flights circling a block, lateral acceleration limit (g) of agile flyers
    float GaitStride=1,TurnPerCycle=0;   // v3 turning walk: walk stride (m at scale 1) and pivot per gait cycle (rad; 0 = no turning-walk variants)
};
// Derive the ground-locomotion habitat mask and wading depth from preferences + behaviour (runtime and offline harness).
void FinalizeSpecies(FSpecies& S);
const char* StateName(EState S);
// Flap clip rate (Hz) for a bird in flight: the species' cruise wingbeat, higher in slow flight and climbs (TruthWildlifeFlight.cpp).
struct FAnimal;double WingbeatHz(const FSpecies& S,const FAnimal& A,double Dt);
struct FGroupDef {int32 Species=0;FVector2D Home=FVector2D::ZeroVector;float PatchArea=1000;int32 Size=1;};

struct FAnimal {
    int32 Id=0,Group=0,Species=0,Slot=0;
    FV3 Pos,PrevPos,Vel;double Heading=0,PrevHeading=0,Pitch=0,PrevPitch=0,Bank=0,PrevBank=0;
    EState State=EState::Stand,PrevState=EState::Stand,FromState=EState::Stand;double StateT0=-1e9; // FromState: state before the last switch (clip cross-fades)
    double GaitDist=0,PrevGaitDist=0,ClipT=0,PrevClipT=0,TurnDist=0,PrevTurnDist=0;float Speed=0,PrevSpeed=0,GlideW=0,PrevGlideW=0,YawRate=0,TurnK=0,PrevTurnK=0;   // TurnDist: accumulated |heading change| on the ground (turning-gait phase); YawRate: signed ground yaw rate (rad/s; critically damped for mammals); TurnK: signed turning share of the walk phase advance (turning-walk blend; changes with gait progress only)
    float Scale=1,Pace=1;uint8 Variant=0;float Tint[3]={1,1,1};
    FVector2D Target=FVector2D::ZeroVector;FV3 AirOffset;double NextDecision=0,Delay=0,FlapUntil=0;float AltOffset=0;
    bool bAirborne=false;bool bLanded=true;int8 FlightPhase=0;int32 Thermal=-1;uint8 Perch=0; // Perch: 0 ground / water, 2 roof, 3 tree crown, 4 wire (stays put at its perch height) // FlightPhase in a flock flight: 0 waiting on the ground, 1 airborne, 2 landed
    FRng Rng;
};
struct FGroup {
    int32 Species=0;TArray<int32> Members;EMode Mode=EMode::Ground;double ModeT0=0,Until=0;
    FVector2D Home=FVector2D::ZeroVector,Center=FVector2D::ZeroVector;double Radius=30;int32 Spot=-1,NextSpot=-1;
    FV3 Anchor,AnchorVel;TArray<FV3> Path;int32 PathIdx=0;double Alt=20;int32 Thermal=0;double Theta=0,ThermalR=30;
    FVector2D Threat=FVector2D::ZeroVector;bool bLanding=false;int32 Leader=0;FRng Rng;
};

// Crowd pedestrians and replayed vehicles at a step time (dataset clock).
struct FThreat {FVector2D P=FVector2D::ZeroVector,V=FVector2D::ZeroVector;float R=.3f;uint8 Kind=0;}; // Kind 0 person, 1 vehicle
struct IWildThreats {virtual ~IWildThreats(){}virtual void Get(double TimeS,TArray<FThreat>& Out)=0;};

struct FConfig {
    int32 Seed=7;double Dt=.05,PrerollS=20,SnapshotEveryS=5;double SunElevationDeg=45; // sun: thermal strength for soaring birds
    TArray<FSpecies> Species;TArray<FGroupDef> Groups;
};

class FSim {
public:
    FGrid Grid;FConfig Config;IWildThreats* Threats=nullptr;
    TArray<FAnimal> Animals;TArray<FGroup> Groups;int64 StepIndex=0;
    struct FSnapshot{int64 Step;TArray<FAnimal> Animals;TArray<FGroup> Groups;};
    TArray<FSnapshot> Snapshots;
    void Init(const FConfig& InConfig);
    void EvaluateTo(double TimeS);
    double CurrentTime() const {return StepIndex*Config.Dt-Config.PrerollS;}
    double Alpha(double TimeS) const {return FMath::Clamp((TimeS-(CurrentTime()-Config.Dt))/Config.Dt,0.,1.);}
    int64 Checksum() const;
    // Habitat rules shared with the audit.
    bool GroundOk(const FSpecies& S,const FVector2D& P) const;
    bool WaterOk(const FVector2D& P,double MinDepth=.25) const;
    double FlightFloor(const FVector2D& P,double R) const; // max(ground, obstacle tops) around P
private:
    void Step();
    void BuildThreats(double T);
    bool NearestThreat(const FVector2D& P,double Range,const FSpecies& S,FVector2D& OutDir,double& OutDist) const;
    void StepGroundFlock(int32 G,double T);
    void StepSoaring(int32 G,double T);
    void StepHerd(int32 G,double T);
    void StepSolitary(int32 G,double T);
    void FlyMember(FAnimal& A,const FGroup& Gr,const FSpecies& S,double T);
    void PlanFlight(FGroup& Gr,const FSpecies& S,const FVector2D& From,const FVector2D& Away,double T,bool Long);
    void GroundMove(FAnimal& A,const FSpecies& S,const FVector2D& Desired,double Speed,bool Water=false);
    void SetState(FAnimal& A,EState St,double T);
    void Finish(FAnimal& A,const FSpecies& S,double T);
    FVector2D PickTarget(FRng& R,const FSpecies& S,const FVector2D& Around,double Radius,const FVector2D& From,bool Water=false) const;
    int32 PickSpot(FRng& R,const FSpecies& S,const FVector2D& From,double MinD,double MaxD,int32 Avoid,int32 KindMask) const;
    bool PathClear(const FSpecies& S,const FVector2D& A,const FVector2D& B,bool Water=false) const;
    void Separate();
    // wildlife v2 flight behaviours (TruthWildlifeFlight.cpp)
    void InitFlightGroup(int32 G);void StepHawker(int32 G,double T);void StepFormation(int32 G,double T);void FormationAir(int32 G,double T,bool Snap);
    void StepMurmuration(int32 G,double T);double AirFloor(const FVector2D& P,double R) const;
    TArray<FThreat> Th;TArray<int32> ThHead,ThNext;double ThX0=0,ThY0=0;int32 ThW=0,ThH=0;
    TArray<int32> CellHead,CellNext;
};

// Leashed dog: pure function of the owner's state at time T (no simulation state). Offsets in the owner frame wander with
// analytic (sum-of-sines) functions of T; when the owner stops the dog stands / sits / sniffs around within the leash.
struct FLeashParams {double Length=1.5,Side=.6;double Phase=0,Wander=.07;bool bSitter=false;};
struct FLeashPose {FVector2D Pos=FVector2D::ZeroVector,Vel=FVector2D::ZeroVector;double Heading=0,Gait=0;EState State=EState::Stand;};
FLeashPose LeashPose(const FVector2D& OwnerPos,const FVector2D& OwnerVel,double OwnerHeading,double OwnerGait,bool OwnerStill,double T,const FLeashParams& P);

}
