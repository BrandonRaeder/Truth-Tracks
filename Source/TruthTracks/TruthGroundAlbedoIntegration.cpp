// Original MIT. Optional atmosphere-independent ground appearance provenance.
#include "TruthSimulation.h"
#include "TruthGroundAppearance.h"
bool ATruthSimulation::SaveGroundAlbedoProvenance(){return !GroundAlbedoState? !LoadedScene->HasField(TEXT("ground_albedo")):GroundAlbedoState->Save(RunDirectory,RunManifest);}
