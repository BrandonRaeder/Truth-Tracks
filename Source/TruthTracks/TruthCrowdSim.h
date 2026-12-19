#pragma once
// Original MIT. Deterministic pedestrian crowd simulation on a prepared footway graph (crowd_navigation_v1).
// Fixed 20 Hz steps from a pre-roll; any query time is reproduced exactly by replaying from the nearest
// snapshot, so recorded tracks and rendered shutter samples see identical states for the same seed.
// Behaviour: weighted destinations (entrances/plazas/exits/transit stops), A* routes, keep-right lanes, groups in
// formation, standing clusters, social-force + time-to-collision avoidance, hard non-overlap and corridor
// constraints, signalised crossing waits (scene-published pedestrian timelines or synthetic two-phase cycles).
// Appearance (v2): body (sex x age class), outfit chosen from a climate/weather clothing model, accessories.
// v3: regional appearance (stature/BMI by country, skin/hair mixtures), sitting on placed benches/cafe chairs, FIFO queues at
// transit stops (boarding on replayed bus dwells), gap acceptance against replayed vehicles at crossings (vehicle conflict
// windows on the dataset clock), pose cross-fade state for the GPU vertex-animation runtime.
// v4: BMI-driven body-shape morph weight (heavy-body VAT), pedestrian yield windows at unsignalised marked crossings (the replayed
// vehicles stop; walkers are recruited so every window is used), cyclists on the prepared cycling network (EMode::Ride agents:
// IDM-like speed control, signals, gap acceptance against replayed vehicles, braking for pedestrians; pedestrians avoid bikes
// and gap-accept approaching cyclists at crossings).
// v5: waiting at crossings on personal spots spread along the kerb and back onto the footway (facing the crossing, glances toward
// traffic, staggered reaction to WALK); locomotion modes (EGait: jog, run, sprint, sneak, crawl, limp) chosen from context (joggers
// on paths at commute/leisure hours, runners catching a WALK phase or a bus dwell, children catching up, rare scenario-driven
// sneaking/crawling) with their own baked stride per body (gait phase accumulated from travelled distance / mode stride).
// No engine/UObject dependency (tests/crowd_sim.cpp builds it against a small CoreMinimal shim).
#include "CoreMinimal.h"

namespace truthcrowd {

enum class EKind : uint8 {Sidewalk=0,Strip=1,Footway=2,Plaza=3,Crossing=4,Link=5,Steps=6};
enum class EMode : uint8 {Walk=0,WaitCross=1,Idle=2,Inside=3,Sit=4,Ride=5};
enum class EGait : uint8 {Walk=0,Jog=1,Run=2,Sprint=3,Sneak=4,Crawl=5,Limp=6};
constexpr int32 NumGaits=7;
constexpr int32 NumTurns=8;
constexpr int32 NumDirs=3; // v7 directional stepping cycles: side step left, side step right, walking backwards // v7 turning-in-place clips: left 60/90/120/180, right 60/90/120/180
extern const char* const GaitNames[NumGaits]; // walk, jog, run, sprint, sneak, crawl, limp
// Published speed ranges (m/s) per mode (walk uses the per-agent preferred speed): jogging ~2.2-3.0, running 3.4-4.6,
// recreational sprint 5.8-7.4, crouched sneaking 0.45-0.8, hands-and-knees crawling 0.3-0.5, antalgic (limping) gait 0.6-0.95.
extern const float GaitSpeed[NumGaits][2];
constexpr int32 NumColorFloats=21; // 7 body roles x RGB: Top, Bottom, Skin, Hair, Shoes, Outer, Eye
constexpr int32 NumAccFloats=6;    // accessory main + trim RGB

struct FEdge {int32 A=0,B=0;EKind Kind=EKind::Footway;float LW=1,RW=1;int32 Signal=-1;int32 Phase=-1;double Length=1;FVector2D Dir=FVector2D(1,0);float Weight=1;};
struct FDest {int32 Edge=0;double T=0;FVector2D XY=FVector2D::ZeroVector;float Z=0;uint8 Kind=0;float Weight=1;float Facing=0;int32 SeatBegin=0,SeatEnd=0;}; // Kind 0 entrance,1 plaza,2 boundary,3 waypoint,4 transit,5 seat
// v3 seat on a placed bench / cafe chair: sitter faces Yaw; Access = walkable point on the corridor edge.
struct FSeat {FVector2D XY=FVector2D::ZeroVector,Access=FVector2D::ZeroVector;float Z=0,Yaw=0;int32 Prop=0,Edge=0;};
struct FIdleSpot {FVector2D XY=FVector2D::ZeroVector;float Z=0,Radius=1,Weight=1;};
// Timeline signals (scene-published): state changes over one cycle, [TlT[i], next) holds TlS[i] (0 don't walk, 1 walk, 2 flashing).
struct FSignal {double Cycle=60,Offset=0;double Start[2]={0,30},Walk[2]={18,18},Flash[2]={7,7};TArray<double> TlT;TArray<uint8> TlS;};
struct FObstacle {FVector2D XY=FVector2D::ZeroVector;float R=.2f;};
// v4 cycling network: directed straight segments (kind 0 cycleway, 1 road bike lane, 2 shared path, 3 connector); Signal = through
// head of the approach at the segment end (-1 none). Signal timelines: 0 red, 1 yellow, 2 green, folded to one cycle.
struct FCycEdge {int32 A=0,B=0;uint8 Kind=0;int32 Signal=-1;double Length=1;FVector2D Dir=FVector2D(1,0);};
struct FCycSignal {double Cycle=90;TArray<double> TlT;TArray<uint8> TlS;};
struct FPedCycle {int32 CycEdge=0;float S=0;};

struct FNav {
    TArray<FVector2D> Nodes;TArray<float> NodeRadius,PreparedNodeRadius;TArray<int32> Component;
    TArray<uint8> CrossNode; // v6: endpoint of a crossing edge (kerb end)
    float FootDisc(int32 N) const {return CrossNode.IsValidIndex(N)&&CrossNode[N]?FMath::Min(NodeRadius[N],1.f):NodeRadius[N];}
    TArray<FEdge> Edges;TArray<TArray<int32>> Adjacent; // edge indices per node
    TArray<FDest> Dests;TArray<FIdleSpot> Idle;TArray<FSignal> Signals;TArray<FObstacle> Obstacles;
    double X0=0,Y0=0,Cell=.5;int32 W=0,H=0;TArray<float> Heights;
    // Spatial hash over edge corridors and obstacles.
    double GX0=0,GY0=0,GCell=8;int32 GW=0,GH=0;TArray<TArray<int32>> EdgeCells,ObstacleCells;
    void Finalize();
    float HeightAt(const FVector2D& P) const;
    bool InCorridor(int32 E,const FVector2D& P,float R) const;
    bool Walkable(const FVector2D& P,float R,int32 Hint=-1,int32* OutEdge=nullptr) const;
    FVector2D Constrain(const FVector2D& P,float R,int32 Hint,int32& OutEdge) const;
    int32 NearestEdge(const FVector2D& P,double& OutT) const;
    void CellRange(const FVector2D& P,double Radius,int32& X0i,int32& Y0i,int32& X1i,int32& Y1i) const;
    // 0 don't walk, 1 walk, 2 flashing (finish only). Remaining = seconds until DON'T WALK.
    int32 SignalState(int32 Signal,int32 Phase,double TimeS,double& Remaining) const;
    // v3 (optional; empty = v2 behaviour).
    TArray<FSeat> Seats;
    TArray<TArray<FVector2D>> Conflicts;  // per edge: [t0,t1] windows a replayed vehicle occupies the crossing zone (dataset clock)
    TArray<TArray<FVector2D>> Dwells;     // per destination: bus dwell windows at a transit stop
    TArray<TArray<FVector2D>> QueueSlots; // per destination: queue slots of a transit stop (front first)
    bool bVehicles=false;double VehicleDurationS=0;
    bool VehicleConflict(int32 Edge,double T0,double T1) const;
    // v4 (optional; empty = v3 behaviour).
    TArray<TArray<FVector2D>> YieldWins;    // per walk edge: windows in which the replayed vehicles yield (dataset clock)
    TArray<FVector2D> CycNodes;TArray<FCycEdge> CycEdges;TArray<TArray<int32>> CycOut;TArray<int32> CycSources;
    TArray<TArray<FVector2D>> CycConflicts; // per cycle edge: replayed vehicle windows
    TArray<FCycSignal> CycSignals;TArray<TArray<FPedCycle>> PedCycle; // per walk edge: cycle segments it cuts
    float CycKindFactor[4]={1,.8f,.5f,0};
    void FinalizeCycling();
    bool CycVehicleConflict(int32 Edge,double T0,double T1) const;
    int32 CycSignalState(int32 Signal,double TimeS) const;
    bool YieldActive(int32 Edge,double TimeS,double Need) const;
    double NextYield(int32 Edge,double TimeS) const;
};

struct FRng {
    uint64 State=0x853c49e6748fea9bULL;
    explicit FRng(uint64 Seed=1){State=Seed*0x9E3779B97F4A7C15ULL+0x632BE59BD9B4E019ULL;Next();}
    uint32 Next(){uint64 Old=State;State=Old*6364136223846793005ULL+1442695040888963407ULL;uint32 X=uint32(((Old>>18u)^Old)>>27u);uint32 Rot=uint32(Old>>59u);return (X>>Rot)|(X<<((-int32(Rot))&31));}
    double U(){return (Next()>>8)*(1.0/16777216.0);}
    double Range(double A,double B){return A+(B-A)*U();}
    int32 Int(int32 N){return N<=1?0:int32(Next()%uint32(N));}
};

struct FAgent {
    int32 Id=0,Group=0,Slot=0;
    FVector2D Pos=FVector2D::ZeroVector,Vel=FVector2D::ZeroVector,PrevPos=FVector2D::ZeroVector;
    double Heading=0,PrevHeading=0,GaitDist=0,PrevGaitDist=0;
    float PrefSpeed=1.3f,Radius=.24f,Scale=1,Girth=1,LaneFrac=.3f,Stride=1.3f,StatureM=1.7f;
    uint8 Outfit=0,Body=0,GaitSet=0,IdlePose=0,PrevIdlePose=0;bool bChild=false;
    // v3: pose cross-fade (FromIdlePose -> IdlePose from IdleSwitchT over IdleFade s), smoothed gait speed, seat/queue state, appearance.
    uint8 FromIdlePose=0,HairClass=0;float IdleFade=.8f,GaitSpeed=0,PrevGaitSpeed=0,SkinIndex=0,Bmi=22.5f;double IdleSwitchT=-1e9;
    int32 Seat=-1,QueueDest=-1;int64 QueueSeq=0;double SitT0=0;int8 SitDir=0;FVector2D Access=FVector2D::ZeroVector,HoldPos=FVector2D::ZeroVector;bool bHold=false;
    double WaitSince=-1e9,ApprovedT=-1e9;float YieldWaitS=0; // crossing wait bookkeeping (metadata); v4: time of the crossing approval
    int8 Hat=-1,Bag=-1;bool bUmbrella=false; // Hat: accessory index (cap/beanie/sun, 3 bike helmet), Bag: 0 backpack, 1 shoulder bag
    // v4: body-shape morph weight (heavy-body VAT), cyclist state (bike centre on cycle edge CycEdge at CycS, speed CycV).
    float MorphW=0;bool bCyclist=false;int32 CycEdge=-1;double CycS=0,PedalPhase=0,PrevPedalPhase=0;float CycV=0,DesiredV=4.5f,Lean=0,PrevLean=0,Accel=0;
    TArray<int32> CycRoute;float BikeColor[3]={.05f,.05f,.05f};
    // v5: crossing wait spot (WaitKey = crossing edge * 2 + side, -1 none), facing offset / glance, reaction delay to WALK.
    FVector2D WaitSpot=FVector2D::ZeroVector,WaitDir=FVector2D(1,0);int32 WaitKey=-1;float WaitFace=0,PersonalGap=.3f,ReactDelay=1;double GlanceT=0,GlanceUntil=0;float Glance=0;
    // v5: locomotion mode, gait phase accumulator (cycles), mode speed, mode end time (episodes), previous mode for the pose cross-fade.
    EGait Gait=EGait::Walk,TripGait=EGait::Walk,FromGait=EGait::Walk,PrevGait=EGait::Walk;double GaitPhase=0,PrevGaitPhase=0,GaitSwitchT=-1e9,GaitUntil=1e18;float ModeV=1.3f;
    bool bLimp=false;int32 RunLeg=-2;double ChildBurstT=0,BurstUntil=-1;double WheelRot=0,PrevWheelRot=0;uint8 FromSet=0;double SetSwitchT=-1e9;
    // v5 foot locking: rendered root = Pos + RootOff; planted contacts (world xy) of the last step.
    FVector2D RootOff=FVector2D::ZeroVector,PrevRootOff=FVector2D::ZeroVector;FVector2D PlantW[4]={FVector2D::ZeroVector,FVector2D::ZeroVector,FVector2D::ZeroVector,FVector2D::ZeroVector};uint8 PlantMask=0;
    // v7.4 per-foot lock (0 left, 1 right): state 0 free / 1 locked (pivot contact pinned to the world anchor) / 2 re-planting (procedural
    // step: the correction fades out with a lift); pivot 0 heel / 1 ball; release time / correction at release; lift height
    uint8 FootLk[2]={0,0},FootPiv[2]={0,0};FVector2D FootAnc[2]={FVector2D::ZeroVector,FVector2D::ZeroVector},FootRelC[2]={FVector2D::ZeroVector,FVector2D::ZeroVector};double FootRelT[2]={-1e9,-1e9},FootLockT[2]={-1e9,-1e9};float FootLift[2]={0,0},FootYaw[2]={0,0},FootRelR[2]={0,0}; // + anchored foot yaw (pivot -> other contact, world), rotation at release
    bool bOnSpot=false;float SpotBest=1e9f,SpotT=0; // v6: settled on the crossing waiting spot (arrive hysteresis; no progress for 1 s within 0.8 m -> settle there)
    // v7 (mocap assets): stop / start at a planted phase (bStood: the walking pose has been left at a stop phase; bStepHold: finishing the
    // step before standing), turning in place (TurnClip >= 0: clip index, phase 0..1 from TurnFrom by FBodyDef::TurnRad).
    bool bStood=true,bStepHold=false;int8 TurnClip=-1;double TurnPhase=0,PrevTurnPhase=0,TurnFrom=0;float TurnSpan=0,TurnDur=1;double StoodT=-1e9,StartT=-1e9; // v7: times the walking pose was left at a stop phase / taken up again (cross-fades)
    // v7 directional stepping (mocap side steps / backwards): DirMode -1 forward cycles, else NumDirs index; phase = displacement along the
    // baked stride vector / stride; LocalV = smoothed velocity in the body frame (forward, left); FromDir / DirSwitchT for the cross-fade.
    int8 DirMode=-1,FromDir=-1,PendingDir=-2; // v7.1 PendingDir: direction change waiting for the current cycle's stop phase (-2 none)
    double DirPhase=0,PrevDirPhase=0,DirSwitchT=-1e9;FVector2D LocalV=FVector2D::ZeroVector;
    float Curv=0,PrevCurv=0; // v7.1: smoothed body turn per gait cycle (rad; + left) -> curved-walk blend
    float Squeeze=0; // v6: 0..1 shoulder-turn squeeze (body radius for constraints eases to 0.22 m while blocked; FSim::BodyR)
    EMode Mode=EMode::Walk,PrevMode=EMode::Walk;
    int32 Edge=0;            // current corridor edge
    TArray<int32> Route;     // signed edges: e+1 = A->B, -(e+1) = B->A
    int32 RouteIdx=0;int32 Dest=-1;FVector2D Goal=FVector2D::ZeroVector;
    int32 ApprovedLeg=-1,PendingLeg=-1,ProgIdx=0;double ProgRemain=1e9,LegRemain=0; // route index of the crossing chain the agent was cleared to start / is approaching
    double Timer=0,NextPoseSwitch=0,ReactAt=0;double Facing=0;double Stuck=0;
    float Color[NumColorFloats]={};float AccColor[NumAccFloats]={};
    FRng Rng;
};

struct FGroup {
    TArray<int32> Members;bool bStanding=false,bBoard=false,bSeated=false,bRising=false;FVector2D Center=FVector2D::ZeroVector;double Until=0;int32 Spot=-1;
};

// Appearance catalogue (from the asset manifest): bodies and their outfits.
struct FBodyDef {uint8 Female=0,AgeClass=1;float StatureM=1.7f;float StrideM[2]={1.15f,1.38f};float BmiAvg=0,BmiHeavy=0,LegScale=1;float LocoStride[NumGaits]={};float WalkStride[4]={};TArray<FVector> Contacts;
    // v7 (mocap assets, optional): natural speed of each baked cycle (stride / clip cycle time; 0 = unknown), walk cycle seconds, the stop /
    // start phase of each walk set (left / right foot planted where the standing pose has it; -1 = none) and turning-in-place clips
    // (signed angle per clip, clip seconds; 0 = not baked / not usable).
    float WalkSpeed[4]={},LocoSpeed[NumGaits]={},WalkCycleS[4]={};float StandPhase[4][2]={{-1,-1},{-1,-1},{-1,-1},{-1,-1}};float TurnRad[NumTurns]={},TurnSec[NumTurns]={};float DirVec[NumDirs][2]={};float DirStand[NumDirs][2]={{-1,-1},{-1,-1},{-1,-1}},DirSec[NumDirs]={};}; // v5 Contacts: per frame 4 ground contact points (left heel, left ball, right heel, right ball; bake frame metres); LocoStride: baked stride per mode, WalkStride: walk sets slow/brisk/stroll/fast (0 = not baked)
// v5: VAT frame layout of one outfit (frame indices) and the per-agent pose blend shared by the renderer and the offline harness:
// vertex = lerp(lerp(frame A, frame B, T), frame C, W) (the foot-slide audit replays exactly this blend on the baked contact points).
struct FPoseLayout {bool bValid=false;int32 WalkPhases=32;int32 WalkSetBase[4]={0,32,-1,-1};int32 IdleBase=64,IdleCount=5,RideBase=-1,RidePhases=0,RideStop=-1;int32 GaitBase[NumGaits]={},GaitPh[NumGaits]={};int32 TurnBase[NumTurns]={-1,-1,-1,-1,-1,-1,-1,-1},TurnPh[NumTurns]={};int32 DirBase[NumDirs]={-1,-1,-1},DirPh[NumDirs]={};float StandV=.2f;int32 CurveBase[4][2]={{-1,-1},{-1,-1},{-1,-1},{-1,-1}},CurvePh=0;float CurveRad=0;}; // v7: StandV = stepping threshold (mocap assets 0.06 m/s: start stepping at 1.6x, stop below 0.8x; v5: standing pose below 0.2 m/s)
struct FPoseBlend {int32 A=0,B=0,C=0;float T=0,W=0,CT=0;}; // v7.1 CT: frame C blends towards frame C+1 by CT (interpolated cross-fades / curved walks) // AgeClass 0 child, 1 adult, 2 elderly; v4 shape calibration (BmiHeavy 0 = no morph)
struct FOutfitDef {int32 Body=0;float Clo=.5f;bool bRain=false,bHold=false,bSkirt=false;float Skin=-1;float Prior=1;}; // v7.1 Prior: avatar prior x region garment prior (1 = none) // v7 Skin: textured avatar's skin tone index (0 light .. 1 dark; -1 = recoloured per agent)

struct FConfig {
    int32 Seed=42,Count=500;double Dt=.05,PrerollS=30,SnapshotEveryS=5;double MinStatureM=1.5,MaxStatureM=1.95;
    double StrideM[2]={1.15,1.38};int32 Outfits=3;int32 IdlePoses=5;
    double Warmth=.5;    // v1 clothing mix (single-body assets): 0 cold .. 1 hot
    // v2 appearance model: empty Bodies -> v1 behaviour.
    TArray<FBodyDef> Bodies;TArray<FOutfitDef> OutfitDefs;
    double AirTempC=20;  // clothing temperature (climate x season x hour)
    double RainAmount=0; // 0 dry .. 1 heavy rain (umbrellas, rain outfits)
    double SunElevationDeg=30;
    int32 NumHats=3;     // cap, beanie, sun hat
    // v3 regional appearance (tools/regional_appearance_v1.py); bRegional false -> v2 global priors.
    bool bRegional=false;
    double StatureCm[3][2][2]={}; // [age class][female][mean,sd]; age class 0 unused (children scaled from adults)
    double BmiP[2][7]={};double BmiBand[7][2]={};  // [female][band] prevalence; band [lo,hi] kg/m2
    struct FSkinComp{double W=1,Skin=.4,Sd=.15;double Hair[5]={.6,.3,.1,0,0};};
    TArray<FSkinComp> SkinComps;
    int32 SitPose=5;      // VAT idle index of the seated pose (after the standing idles)
    // v4 cycling.
    int32 Cyclists=0;double HelmetRate=.2;double WheelR=.35,Gear=2.4; // reference bike (scaled by body leg scale x stature scale)
    // v5 locomotion: per-mode rate multipliers (scenario flags; 0 disables a mode), local solar hour (jogging peaks), jaywalk rate
    // (scenario flag; default 0: nobody crosses on DON'T WALK).
    double LocoRate[NumGaits]={1,1,1,1,1,1,1};double LocalHour=12;double JaywalkRate=0;
    FPoseLayout Layout;
    bool bFootIK=false; // v7.4: per-foot lock / re-plant layer (asset sets with baked leg weights: crowd_v7 'foot_ik')
    bool bHatsFitted=true; // v7.2: false = the asset set has no per-avatar hat fit (v5 hats / helmets float on crowd_v7 heads): no hats
    bool bAvatarVariety=false; // v7.1: one avatar per person -> avoid repeating the avatar inside a group / among the last spawned people
};

// v5: per-frame locomotion label (crowd_tracks.csv 'locomotion'): stand / sit / cycle / walk / jog / run / sprint / sneak / crawl / limp.
inline const char* LocomotionLabel(const FAgent& A,float StandV=.2f,bool bPoseState=false) { // v7: StandV = FPoseLayout::StandV; bPoseState: mocap assets (bStood = standing pose)
    if(A.Mode==EMode::Ride)return "cycle";if(A.Mode==EMode::Sit)return "sit";
    if(A.Mode==EMode::Idle||A.Mode==EMode::Inside||(A.Gait!=EGait::Crawl&&(bPoseState&&A.Gait==EGait::Walk?A.bStood&&!A.bStepHold:A.GaitSpeed<StandV)))return "stand"; // = the pose blend's standing state
    return GaitNames[uint8(A.Gait)];
}

class FSim {
public:
    FNav Nav;FConfig Config;
    TArray<FAgent> Agents;TArray<FGroup> Groups;int64 StepIndex=0;
    struct FSnapshot{int64 Step;TArray<FAgent> Agents;TArray<FGroup> Groups;};
    TArray<FSnapshot> Snapshots;
    void Init(const FConfig& InConfig);
    // Advance so the state brackets TimeS: Prev at step K-1, current at K, K = floor(TimeS/Dt)+1 (after pre-roll).
    void EvaluateTo(double TimeS);
    double CurrentTime() const {return StepIndex*Config.Dt-Config.PrerollS;}
    double Alpha(double TimeS) const;
    int32 VisibleCount() const;
    int64 Checksum() const;
    int32 FirstCyclist=0;int32 YieldRecruits=0,YieldWindowsSeen=0;
private:
    void Step();
    void Spawn(FAgent& A,FRng& R,bool Initial);
    void Dress(FAgent& A,FRng& R,int32 AgeClass,int32 Female);
    bool PlanRoute(FAgent& A,int32 Dest);
    int32 PickDest(FRng& R,const FVector2D& From,int32 Component,bool AllowNear=false) const;
    void EnterStanding(int32 G,int32 Spot,double Dwell,bool Place=false);
    void SetIdlePose(FAgent& A,uint8 Pose,double Fade);
    bool EnterSeats(int32 G,int32 Dest);
    void EnterQueue(int32 G,int32 Dest);
    void CompactQueue(int32 Dest);
    double NextDwell(int32 Dest,double After) const;
    bool CrossingClear(const FAgent& A,int32 FromLeg,double DistToKerb,double Spread) const;
    bool OnCrossingMayGo(const FAgent& A,int32 CrossEdge,double ToEnd) const;
    void LeaveStanding(int32 G);
    void Emerge(int32 G);
    void Separate(int32 Iterations,bool Constrain);
    FVector2D Carrot(FAgent& A,double Lookahead,int32& OutEdge,bool& OutAtCrossingEntry,int32& OutCrossingEdge,double& OutDistToEnd);
    TArray<int32> CellHead,CellNext;double HX0=0,HY0=0;int32 HW=0,HH=0;
    void BuildHash();
    // v4
    void SpawnCyclist(FAgent& A,FRng& R,bool Initial);
    void ExtendCycleRoute(FAgent& A);
    void StepCyclists();
    void RecruitYield();
    bool CyclistsClear(int32 PedEdge,double T0,double T1) const;
    double CycAhead(const FAgent& C,int32 Edge,double S) const;
    FVector2D CycPos(int32 Edge,double S) const;
    // v5
    bool PickWaitSpot(FAgent& A,int32 CrossEdge,int32 Sign);
    void HoldWaitSpot(FAgent& A,FVector2D& Desired,double& Speed);
    bool FootwayAt(const FVector2D& P,float R) const;
    int32 FootwayEdgeAt(const FVector2D& P,float R) const; // v6: non-crossing corridor at P (-1 none)
    bool ProjectFootway(const FVector2D& P,float R,FVector2D& Out) const;
    void ChooseTripGait(FAgent& A);
    void ShareRoute(int32 GI); // v6
public:
    float StrideOf(const FAgent& A) const;
    bool PoseGate(const FAgent& A) const {return Config.Layout.TurnBase[1]>=0&&A.Gait==EGait::Walk&&A.Mode!=EMode::Sit&&!A.bCyclist;} // v7: standing / stepping is a pose state (bStood)
    float BodyR(const FAgent& A) const {return A.bCyclist?A.Radius:A.Radius-(A.Radius-FMath::Min(A.Radius,.22f))*A.Squeeze;}
    double ModeSpeed(const FAgent& A) const;
    bool SetGait(FAgent& A,EGait G,double Until);
    double WheelRadius(const FAgent& A) const;
    FPoseBlend PoseBlend(const FAgent& A,double Alpha,double TimeS) const;
    // v7.4: world ground contacts (heel / ball left, right; xy = east/north incl. the foot-lock root offset, z = height above ground) of the
    // blended pose at the render interpolation Alpha; false when the agent has no pose contacts
    bool ContactsWorld(const FAgent& A,double Alpha,double TimeS,FVector Out[4]) const;
    // v7.4: per-foot correction (pure function of state): a drawn contact Q of that foot is R(Rot) (Q - Pv) + Pv + T (world metres; T.Z = lift),
    // Pv = the pose's pivot contact now; the renderer / tracks / audit apply it to that foot (the leg follows by baked weights)
    struct FFootFix{FVector T=FVector(0.,0.,0.);double Rot=0;FVector2D Pv=FVector2D(0.,0.);};
    FFootFix FootCorr(const FAgent& A,int32 Foot,double Alpha,double TimeS) const;
    void UpdateFootIK(FAgent& A,double TimeS);
    void FootLock(FAgent& A,double TimeS);
};

}
