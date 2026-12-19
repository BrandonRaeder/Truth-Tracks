// Original MIT. Offline driver for the native crowd simulation (Source/TruthTracks/TruthCrowdSim.cpp) built against
// tests/crowd_core/CoreMinimal.h. Input is a plain-text dump written by tools/crowd_sim_harness.py (same fields the runtime
// loader reads from the crowd navigation file and asset manifest). Writes crowd_tracks.csv in the runtime format and a replay
// check: every frame is evaluated forward, then again in a shuffled order (snapshot rewinds), and the checksums must match.
#include "../Source/TruthTracks/TruthCrowdSim.h"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

using namespace truthcrowd;

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: crowd_sim <dump.txt> <heights.bin> <out_dir>\n"; return 2; }
    std::ifstream in(argv[1]); std::string tag; FSim Sim; FConfig C; auto& N = Sim.Nav;
    double Duration = 8, Fps = 30; int ReplaySample = 0; // REPLAY n: check n shuffled frames (0 = all)
    while (in >> tag) {
        int n = 0;
        if (tag == "CONFIG") in >> C.Seed >> C.Count >> C.AirTempC >> C.RainAmount >> C.SunElevationDeg >> C.IdlePoses >> Duration >> Fps;
        else if (tag == "BODIES") { in >> n; for (int i = 0; i < n; ++i) { FBodyDef B; int f, a; in >> f >> a >> B.StatureM >> B.StrideM[0] >> B.StrideM[1] >> B.BmiAvg >> B.BmiHeavy >> B.LegScale; B.Female = uint8(f); B.AgeClass = uint8(a); C.Bodies.Add(B); } }
        else if (tag == "REPLAY") in >> ReplaySample;
        else if (tag == "LAYOUT") { auto& L = C.Layout; L.bValid = true; in >> L.WalkPhases; for (int k = 0; k < 4; ++k) in >> L.WalkSetBase[k];
            in >> L.IdleBase >> L.IdleCount >> L.RideBase >> L.RidePhases >> L.RideStop; for (int k = 0; k < NumGaits; ++k) in >> L.GaitBase[k] >> L.GaitPh[k]; }
        else if (tag == "CONTACTS") { int f; in >> n >> f; for (int i = 0; i < n; ++i) for (int k = 0; k < f * 4; ++k) { double x, y, z; in >> x >> y >> z; if (C.Bodies.IsValidIndex(i)) C.Bodies[i].Contacts.Add(FVector(x, y, z)); } }
        else if (tag == "STANDV") in >> C.Layout.StandV;
        else if (tag == "CURVES") { in >> C.Layout.CurvePh >> C.Layout.CurveRad; for (int k = 0; k < 4; ++k) in >> C.Layout.CurveBase[k][0] >> C.Layout.CurveBase[k][1]; }
        else if (tag == "PRIOR") { in >> n; for (int i = 0; i < n; ++i) { float p; in >> p; if (C.OutfitDefs.IsValidIndex(i)) C.OutfitDefs[i].Prior = p; } }
        else if (tag == "VARIETY") { int v; in >> v; C.bAvatarVariety = v != 0; }
        else if (tag == "NOHATS") { C.bHatsFitted = false; }
        else if (tag == "FOOTIK") { C.bFootIK = true; }
        else if (tag == "SKINTONE") { in >> n; for (int i = 0; i < n; ++i) { float t; in >> t; if (C.OutfitDefs.IsValidIndex(i)) C.OutfitDefs[i].Skin = t; } }
        else if (tag == "DIRS") { for (int k = 0; k < NumDirs; ++k) in >> C.Layout.DirBase[k] >> C.Layout.DirPh[k]; }
        else if (tag == "TURNS") { for (int k = 0; k < NumTurns; ++k) in >> C.Layout.TurnBase[k] >> C.Layout.TurnPh[k]; }
        else if (tag == "V7") { in >> n; for (int i = 0; i < n; ++i) { FBodyDef Tmp; FBodyDef& B = C.Bodies.IsValidIndex(i) ? C.Bodies[i] : Tmp;
            for (int k = 0; k < 4; ++k) in >> B.WalkSpeed[k]; for (int k = 0; k < NumGaits; ++k) in >> B.LocoSpeed[k]; for (int k = 0; k < 4; ++k) in >> B.WalkCycleS[k];
            for (int k = 0; k < 4; ++k) in >> B.StandPhase[k][0] >> B.StandPhase[k][1]; for (int k = 0; k < NumTurns; ++k) in >> B.TurnRad[k]; for (int k = 0; k < NumTurns; ++k) in >> B.TurnSec[k];
            for (int k = 0; k < NumDirs; ++k) in >> B.DirVec[k][0] >> B.DirVec[k][1];
            for (int k = 0; k < NumDirs; ++k) in >> B.DirStand[k][0] >> B.DirStand[k][1]; for (int k = 0; k < NumDirs; ++k) in >> B.DirSec[k]; } }
        else if (tag == "WALKSETS") { in >> n; for (int i = 0; i < n; ++i) for (int k = 0; k < 4; ++k) { float s; in >> s; if (C.Bodies.IsValidIndex(i)) C.Bodies[i].WalkStride[k] = s; } }
        else if (tag == "LOCO") { in >> C.LocalHour >> C.JaywalkRate; for (int k = 0; k < NumGaits; ++k) in >> C.LocoRate[k]; in >> n;
            for (int i = 0; i < n; ++i) for (int k = 0; k < NumGaits; ++k) { float s; in >> s; if (C.Bodies.IsValidIndex(i)) C.Bodies[i].LocoStride[k] = s; } }
        else if (tag == "YIELD") { in >> n; for (int i = 0; i < n; ++i) { int e; double a, b; in >> e >> a >> b; if (N.YieldWins.Num() <= e) N.YieldWins.SetNum(e + 1); N.YieldWins[e].Add(FVector2D(a, b)); } }
        else if (tag == "CYCCONFIG") { in >> C.Cyclists >> C.HelmetRate >> C.WheelR >> C.Gear; for (int k = 0; k < 4; ++k) in >> N.CycKindFactor[k]; }
        else if (tag == "CYCNODES") { in >> n; for (int i = 0; i < n; ++i) { double x, y; in >> x >> y; N.CycNodes.Add(FVector2D(x, y)); } }
        else if (tag == "CYCEDGES") { in >> n; for (int i = 0; i < n; ++i) { FCycEdge E; int k; in >> E.A >> E.B >> k >> E.Signal; E.Kind = uint8(k); N.CycEdges.Add(E); } }
        else if (tag == "CYCSIG") { in >> n; for (int i = 0; i < n; ++i) { FCycSignal S; int t; in >> S.Cycle >> t; for (int k = 0; k < t; ++k) { double tt; int st; in >> tt >> st; S.TlT.Add(tt); S.TlS.Add(uint8(st)); } N.CycSignals.Add(S); } }
        else if (tag == "CYCCONF") { in >> n; for (int i = 0; i < n; ++i) { int e; double a, b; in >> e >> a >> b; if (N.CycConflicts.Num() <= e) N.CycConflicts.SetNum(e + 1); N.CycConflicts[e].Add(FVector2D(a, b)); } }
        else if (tag == "PEDCYC") { in >> n; for (int i = 0; i < n; ++i) { int pe; FPedCycle X; in >> pe >> X.CycEdge >> X.S; if (N.PedCycle.Num() <= pe) N.PedCycle.SetNum(pe + 1); N.PedCycle[pe].Add(X); } }
        else if (tag == "OUTFITS") { in >> n; for (int i = 0; i < n; ++i) { FOutfitDef O; int r, h, s; in >> O.Body >> O.Clo >> r >> h >> s; O.bRain = r; O.bHold = h; O.bSkirt = s; C.OutfitDefs.Add(O); } }
        else if (tag == "GRID") in >> N.X0 >> N.Y0 >> N.Cell >> N.W >> N.H;
        else if (tag == "NODES") { in >> n; for (int i = 0; i < n; ++i) { double x, y; float r; in >> x >> y >> r; N.Nodes.Add(FVector2D(x, y)); N.PreparedNodeRadius.Add(r); } }
        else if (tag == "EDGES") { in >> n; for (int i = 0; i < n; ++i) { FEdge E; int k; in >> E.A >> E.B >> k >> E.LW >> E.RW >> E.Signal >> E.Phase >> E.Weight; E.Kind = EKind(uint8(k)); N.Edges.Add(E); } }
        else if (tag == "DESTS") { in >> n; for (int i = 0; i < n; ++i) { FDest D; int k; in >> D.Edge >> D.T >> D.XY.X >> D.XY.Y >> D.Z >> k >> D.Weight >> D.Facing >> D.SeatBegin >> D.SeatEnd; D.Kind = uint8(k); N.Dests.Add(D); } }
        else if (tag == "APPEAR") { C.bRegional = true; double* st[] = {&C.StatureCm[1][0][0], &C.StatureCm[1][0][1], &C.StatureCm[1][1][0], &C.StatureCm[1][1][1], &C.StatureCm[2][0][0], &C.StatureCm[2][0][1], &C.StatureCm[2][1][0], &C.StatureCm[2][1][1]};
            for (auto* x : st) in >> *x;
            for (int f = 0; f < 2; ++f) for (int b = 0; b < 7; ++b) in >> C.BmiP[f][b];
            for (int b = 0; b < 7; ++b) in >> C.BmiBand[b][0] >> C.BmiBand[b][1];
            in >> n; for (int i = 0; i < n; ++i) { FConfig::FSkinComp K; in >> K.W >> K.Skin >> K.Sd; for (int h = 0; h < 5; ++h) in >> K.Hair[h]; C.SkinComps.Add(K); } }
        else if (tag == "SEATS") { in >> n; for (int i = 0; i < n; ++i) { FSeat S; in >> S.XY.X >> S.XY.Y >> S.Access.X >> S.Access.Y >> S.Z >> S.Yaw >> S.Prop >> S.Edge; N.Seats.Add(S); } }
        else if (tag == "QUEUES") { in >> n; for (int i = 0; i < n; ++i) { int d, m; in >> d >> m; TArray<FVector2D> Sl; for (int k = 0; k < m; ++k) { FVector2D P; in >> P.X >> P.Y; Sl.Add(P); }
            if (N.QueueSlots.Num() <= d) N.QueueSlots.SetNum(d + 1); N.QueueSlots[d] = Sl; } }
        else if (tag == "CONFLICTS") { in >> N.VehicleDurationS >> n; N.bVehicles = true; for (int i = 0; i < n; ++i) { int e; double a, b; in >> e >> a >> b; if (N.Conflicts.Num() <= e) N.Conflicts.SetNum(e + 1); N.Conflicts[e].Add(FVector2D(a, b)); } }
        else if (tag == "DWELLS") { in >> n; for (int i = 0; i < n; ++i) { int d; double a, b; in >> d >> a >> b; if (N.Dwells.Num() <= d) N.Dwells.SetNum(d + 1); N.Dwells[d].Add(FVector2D(a, b)); } }
        else if (tag == "IDLE") { in >> n; for (int i = 0; i < n; ++i) { FIdleSpot S; in >> S.XY.X >> S.XY.Y >> S.Z >> S.Radius >> S.Weight; N.Idle.Add(S); } }
        else if (tag == "SIGNALS") { in >> n; for (int i = 0; i < n; ++i) { FSignal S; int t; in >> S.Cycle >> S.Offset;
            for (int p = 0; p < 2; ++p) in >> S.Start[p] >> S.Walk[p] >> S.Flash[p];
            in >> t; for (int k = 0; k < t; ++k) { double tt; int st; in >> tt >> st; S.TlT.Add(tt); S.TlS.Add(uint8(st)); } N.Signals.Add(S); } }
        else if (tag == "OBST") { in >> n; for (int i = 0; i < n; ++i) { FObstacle O; in >> O.XY.X >> O.XY.Y >> O.R; N.Obstacles.Add(O); } }
    }
    { std::ifstream hb(argv[2], std::ios::binary); N.Heights.SetNum(N.W * N.H); hb.read(reinterpret_cast<char*>(N.Heights.GetData()), std::streamsize(N.W) * N.H * 4); }
    N.Finalize(); N.FinalizeCycling();
    Sim.Init(C);
    const std::string out = argv[3];
    FILE* f = std::fopen((out + "/crowd_tracks.csv").c_str(), "wb");
    std::fprintf(f, "frame,time_s,target_id,group,state,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,heading_rad,stature_m,outfit,child,body,hat,bag,umbrella,sex,age_class,skin_index,hair_class,girth,bmi,seat,queue_stop,yield_wait_s,morph_weight,cyclist,lean_rad,pedal_phase,locomotion,gait_phase,wheel_rot_rad,pose_a,pose_b,pose_t,pose_c,pose_w,render_dx,render_dy,pose_ct,foot_l_dx,foot_l_dy,foot_l_dz,foot_l_rot,foot_l_px,foot_l_py,foot_r_dx,foot_r_dy,foot_r_dz,foot_r_rot,foot_r_px,foot_r_py\n");
    static const char* Modes[] = {"walk", "wait_crossing", "idle", "inside", "sit", "ride"};
    const int Frames = int(Duration * Fps + .5);
    std::vector<long long> Forward(Frames);
    for (int fr = 0; fr < Frames; ++fr) {
        const double T = fr / Fps; Sim.EvaluateTo(T); const double Alpha = Sim.Alpha(T); Forward[fr] = Sim.Checksum();
        if (argc > 4) { const int id = std::atoi(argv[4]); const auto& A = Sim.Agents[id];
            std::fprintf(stderr, "dbg t=%.2f mode=%d cyc=%d cs=%.2f cv=%.2f next=%d slot=%d appr=%d pend=%d idx=%d edge=%d pos=%.2f,%.2f route=%d dest=%d stuck=%.2f legrem=%.2f gait=%d modev=%.2f pref=%.2f gsize=%d vel=%.2f,%.2f\n", T, int(A.Mode), A.CycEdge, A.CycS, double(A.CycV), A.CycRoute.Num() ? A.CycRoute[0] : -1, A.Slot, A.ApprovedLeg, A.PendingLeg, A.RouteIdx, A.Edge, A.Pos.X, A.Pos.Y,
                A.Route.Num(), A.Dest, A.Stuck, A.LegRemain, int(A.Gait), double(A.ModeV), double(A.PrefSpeed), Sim.Groups[A.Group].Members.Num(), A.Vel.X, A.Vel.Y); }
        for (const auto& A : Sim.Agents) {
            if (A.Mode == EMode::Inside) continue;
            const FVector2D P = FMath::Lerp(A.PrevPos, A.Pos, Alpha); const FVector2D V = (A.Pos - A.PrevPos) / C.Dt;
            const double Yaw = A.PrevHeading + FMath::FindDeltaAngleRadians(A.PrevHeading, A.Heading) * Alpha;
            const auto& BD = C.Bodies[A.Body]; const FPoseBlend Pb = C.Layout.bValid ? Sim.PoseBlend(A, Alpha, T) : FPoseBlend{-1, -1, -1, 0.f, 0.f};
            const FSim::FFootFix Fl = Sim.FootCorr(A, 0, Alpha, T), Fr = Sim.FootCorr(A, 1, Alpha, T); // v7.4 per-foot lock
            std::fprintf(f, "%d,%.6f,crowd_%05d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.3f,%d,%d,%d,%d,%d,%d,%s,%d,%.3f,%d,%.3f,%.1f,%d,%d,%.1f,%.3f,%d,%.4f,%.4f,%s,%.4f,%.4f,%d,%d,%.4f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", fr, T, A.Id, A.Group, Modes[int(A.Mode)], P.X, P.Y,
                         N.HeightAt(P), V.X, V.Y, Yaw, A.StatureM, int(A.Outfit), A.bChild ? 1 : 0, int(A.Body), int(A.Hat), int(A.Bag), A.bUmbrella ? 1 : 0,
                         BD.Female ? "female" : "male", int(BD.AgeClass), A.SkinIndex, int(A.HairClass), A.Girth, A.Bmi, A.Seat, A.QueueDest, A.YieldWaitS,
                         A.MorphW, A.bCyclist ? 1 : 0, double(A.PrevLean + (A.Lean - A.PrevLean) * Alpha), A.PrevPedalPhase + (A.PedalPhase - A.PrevPedalPhase) * Alpha,
                         LocomotionLabel(A, Sim.Config.Layout.StandV, Sim.Config.Layout.TurnBase[1] >= 0), A.PrevGaitPhase + (A.GaitPhase - A.PrevGaitPhase) * Alpha, A.PrevWheelRot + (A.WheelRot - A.PrevWheelRot) * Alpha,
                         Pb.A, Pb.B, double(Pb.T), Pb.C, double(Pb.W), A.PrevRootOff.X + (A.RootOff.X - A.PrevRootOff.X) * Alpha, A.PrevRootOff.Y + (A.RootOff.Y - A.PrevRootOff.Y) * Alpha, double(Pb.CT),
                         Fl.T.X, Fl.T.Y, Fl.T.Z, Fl.Rot, Fl.Pv.X, Fl.Pv.Y, Fr.T.X, Fr.T.Y, Fr.T.Z, Fr.Rot, Fr.Pv.X, Fr.Pv.Y);
        }
    }
    std::fclose(f);
    const int ySeen = Sim.YieldWindowsSeen, yRec = Sim.YieldRecruits;
    std::vector<int> order(Frames); for (int i = 0; i < Frames; ++i) order[i] = i;
    std::mt19937 g(7); std::shuffle(order.begin(), order.end(), g);
    if (ReplaySample > 0 && ReplaySample < Frames) order.resize(ReplaySample);
    int mismatched = 0;
    for (int fr : order) { Sim.EvaluateTo(fr / Fps); mismatched += Sim.Checksum() != Forward[fr]; }
    std::printf("{\"agents\": %d, \"cyclists\": %d, \"frames\": %d, \"replay_frames\": %d, \"replay_mismatched\": %d, \"initial_checksum\": \"%lld\", \"yield_windows_seen\": %d, \"yield_recruits\": %d}\n", Sim.Agents.Num(), Sim.Agents.Num() - Sim.FirstCyclist, Frames, int(order.size()), mismatched, Forward.empty() ? 0LL : Forward[0], ySeen, yRec);
    return mismatched ? 1 : 0;
}
