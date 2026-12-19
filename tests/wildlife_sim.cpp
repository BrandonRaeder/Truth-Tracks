// Original MIT. Offline driver for the native wildlife simulation (Source/TruthTracks/TruthWildlifeSim.cpp) built against the crowd
// CoreMinimal shim (tests/crowd_core). Input: plain-text dump written by tools/wildlife_sim_harness.py (the same species/group
// fields the runtime reads from the prepared wildlife file and the asset manifest) + the prepared 1 m grid. Threats (crowd
// pedestrians from the crowd harness tracks, replayed lane-traffic vehicles) come as a 20 Hz timeline. Writes
// wildlife_tracks.csv in the runtime format and a replay check (frames evaluated forward, then shuffled: snapshot rewinds).
#include "../Source/TruthTracks/TruthWildlifeSim.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace truthwild;

struct FTimeline : IWildThreats {
    std::vector<double> Times; std::vector<std::vector<FThreat>> Rows;
    void Get(double TimeS, TArray<FThreat>& Out) override {
        if (Times.empty()) return;
        size_t Best = 0; double Bd = 1e18;
        // nearest sample (timelines are sampled at the 20 Hz step times)
        size_t Lo = 0, Hi = Times.size() - 1;
        while (Lo < Hi) { const size_t M = (Lo + Hi) / 2; if (Times[M] < TimeS) Lo = M + 1; else Hi = M; }
        for (size_t K = (Lo > 0 ? Lo - 1 : 0); K <= Lo && K < Times.size(); ++K) { const double D = std::abs(Times[K] - TimeS); if (D < Bd) { Bd = D; Best = K; } }
        if (Bd > .03) return;
        for (const auto& T : Rows[Best]) Out.Add(T);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: wildlife_sim <dump.txt> <out_dir>\n"; return 2; }
    std::ifstream in(argv[1]); std::string tag; FSim Sim; FConfig C; FTimeline TL;
    double Duration = 10, Fps = 30; std::string GridPath; std::vector<std::string> SpeciesKey, Labels; std::vector<std::string> GroupIds;
    while (in >> tag) {
        int n = 0;
        if (tag == "CONFIG") in >> C.Seed >> C.Dt >> C.PrerollS >> Duration >> Fps;
        else if (tag == "SUN") in >> C.SunElevationDeg;
        else if (tag == "FLIGHT2") { int tr, ci; float tg; in >> tr >> ci >> tg; C.Species.Last().bTransit = tr; C.Species.Last().bCircle = ci; C.Species.Last().TurnG = tg; }
        else if (tag == "GRID") { in >> Sim.Grid.X0 >> Sim.Grid.Y0 >> Sim.Grid.Cell >> Sim.Grid.W >> Sim.Grid.H; std::getline(in, GridPath); GridPath.erase(0, GridPath.find_first_not_of(" ")); }
        else if (tag == "SPECIES") {
            std::string key, label; int beh, bird, fm, aa, ht, hl, hs, hw, nv; FSpecies S;
            in >> key >> label >> beh >> bird >> S.Walk >> S.Trot >> S.Run >> S.Fly >> S.Glide >> S.Swim >> S.FleePerson >> S.FleeVehicle >> fm
               >> S.AltLo >> S.AltHi >> S.FlightLo >> S.FlightHi >> S.SpontPerMin >> S.SoarFraction >> S.ThermalRLo >> S.ThermalRHi >> aa
               >> S.SpacingLo >> S.SpacingHi >> S.GrazeLo >> S.GrazeHi >> S.MoveLo >> S.MoveHi >> S.LieFraction >> S.Length >> S.Radius >> S.Wingspan
               >> S.FlapHz >> S.GrazeHz >> S.StandHz >> S.SwimHz >> ht >> hl >> hs >> hw >> S.ScaleMean >> S.ScaleSd >> nv;
            S.Behaviour = EBehaviour(uint8(beh)); S.bBird = bird; S.FleeMode = uint8(fm); S.bAlwaysAir = aa; S.bHasTrot = ht; S.bHasLie = hl; S.bHasSit = hs; S.bHasSwim = hw;
            for (int v = 0; v < nv; ++v) { float w, sc; in >> w >> sc; S.VariantW.Add(w); S.VariantScale.Add(sc); }
            for (int h = 0; h < NumHabitats; ++h) in >> S.Pref[h];
            FinalizeSpecies(S); C.Species.Add(S); SpeciesKey.push_back(key); Labels.push_back(label);
        }
        else if (tag == "SPOTS") { int s; in >> s >> n; for (int i = 0; i < n; ++i) { FSpot P; int k; in >> P.XY.X >> P.XY.Y >> P.Z >> k >> P.Dir; P.Kind = uint8(k); C.Species[s].Spots.Add(P); } }
        else if (tag == "THERMALS") { int s; in >> s >> n; for (int i = 0; i < n; ++i) { FV3 P; in >> P.X >> P.Y >> P.Z; C.Species[s].Thermals.Add(P); } }
        else if (tag == "GROUPS") { in >> n; for (int i = 0; i < n; ++i) { FGroupDef G; std::string id; in >> id >> G.Species >> G.Home.X >> G.Home.Y >> G.PatchArea >> G.Size; C.Groups.Add(G); GroupIds.push_back(id); } }
        else if (tag == "THREATS") { in >> n; for (int i = 0; i < n; ++i) { double t; int m; in >> t >> m; TL.Times.push_back(t); TL.Rows.emplace_back();
            for (int k = 0; k < m; ++k) { FThreat T; int kind; in >> T.P.X >> T.P.Y >> T.V.X >> T.V.Y >> T.R >> kind; T.Kind = uint8(kind); TL.Rows.back().push_back(T); } } }
    }
    auto& G = Sim.Grid; const size_t N = size_t(G.W) * G.H;
    { std::ifstream gb(GridPath, std::ios::binary); if (!gb) { std::cerr << "grid file\n"; return 2; }
      G.Ground.SetNum(int32(N)); G.Level.SetNum(int32(N)); G.Top.SetNum(int32(N)); G.Hab.SetNum(int32(N)); G.Flags.SetNum(int32(N));
      gb.read(reinterpret_cast<char*>(G.Ground.GetData()), std::streamsize(N) * 4); gb.read(reinterpret_cast<char*>(G.Level.GetData()), std::streamsize(N) * 4);
      gb.read(reinterpret_cast<char*>(G.Top.GetData()), std::streamsize(N) * 4); gb.read(reinterpret_cast<char*>(G.Hab.GetData()), std::streamsize(N));
      gb.read(reinterpret_cast<char*>(G.Flags.GetData()), std::streamsize(N)); if (!gb) { std::cerr << "grid size\n"; return 2; } }
    Sim.Threats = &TL;
    Sim.Init(C);
    const std::string out = argv[2];
    FILE* f = std::fopen((out + "/wildlife_tracks.csv").c_str(), "wb");
    std::fprintf(f, "frame,time_s,target_id,group,state,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,heading_rad,class,species,velocity_up_mps,pitch_rad,bank_rad,speed_mps,scale,variant,airborne,group_key,owner_id\n");
    FILE* fl = std::fopen((out + "/flight_samples.csv").c_str(), "wb");   // wildlife v2: flap clip rate per airborne bird sample
    std::fprintf(fl, "frame,target_id,species,state,speed_mps,vz_mps,flap_hz\n");
    const int Frames = int(Duration * Fps + .5);
    std::vector<long long> Forward(Frames);
    for (int fr = 0; fr < Frames; ++fr) {
        const double T = fr / Fps; Sim.EvaluateTo(T); const double A = Sim.Alpha(T); Forward[fr] = Sim.Checksum();
        for (const auto& X : Sim.Animals) {
            const double Px = X.PrevPos.X + (X.Pos.X - X.PrevPos.X) * A, Py = X.PrevPos.Y + (X.Pos.Y - X.PrevPos.Y) * A, Pz = X.PrevPos.Z + (X.Pos.Z - X.PrevPos.Z) * A;
            const double Yaw = X.PrevHeading + FMath::FindDeltaAngleRadians(X.PrevHeading, X.Heading) * A;
            const auto& S = C.Species[X.Species];
            std::fprintf(f, "%d,%.6f,animal_%05d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%s,%s,%.4f,%.4f,%.4f,%.3f,%.3f,%d,%d,%s,\n", fr, T, X.Id, X.Group, StateName(X.State),
                         Px, Py, Pz, (X.Pos.X - X.PrevPos.X) / C.Dt, (X.Pos.Y - X.PrevPos.Y) / C.Dt, Yaw, Labels[X.Species].c_str(), SpeciesKey[X.Species].c_str(),
                         (X.Pos.Z - X.PrevPos.Z) / C.Dt, X.PrevPitch + (X.Pitch - X.PrevPitch) * A, X.PrevBank + (X.Bank - X.PrevBank) * A, double(X.Speed), double(X.Scale), int(X.Variant),
                         X.bAirborne ? 1 : 0, GroupIds[X.Group].c_str());
            (void)S;
            if (X.bAirborne && Labels[X.Species] == "bird" && (fr % 3) == 0) {
                const double Rate = (X.ClipT - X.PrevClipT) / C.Dt, Vh = std::hypot(X.Pos.X - X.PrevPos.X, X.Pos.Y - X.PrevPos.Y) / C.Dt;
                std::fprintf(fl, "%d,animal_%05d,%s,%s,%.3f,%.3f,%.4f\n", fr, X.Id, SpeciesKey[X.Species].c_str(), StateName(X.State), Vh, (X.Pos.Z - X.PrevPos.Z) / C.Dt, Rate);
            }
        }
    }
    std::fclose(f); std::fclose(fl);
    std::vector<int> order(Frames); for (int i = 0; i < Frames; ++i) order[i] = i;
    std::mt19937 g(7); std::shuffle(order.begin(), order.end(), g);
    int mismatched = 0;
    for (int fr : order) { Sim.EvaluateTo(fr / Fps); mismatched += Sim.Checksum() != Forward[fr]; }
    std::printf("{\"animals\": %d, \"groups\": %d, \"frames\": %d, \"replay_mismatched\": %d, \"initial_checksum\": \"%lld\", \"threat_samples\": %d}\n", Sim.Animals.Num(), Sim.Groups.Num(), Frames, mismatched,
                Forward.empty() ? 0LL : Forward[0], int(TL.Times.size()));
    return mismatched ? 1 : 0;
}
