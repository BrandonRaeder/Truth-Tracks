#include "TruthGameMode.h"
#include "TruthSimulation.h"
#include "GameFramework/SpectatorPawn.h"
#include "GameFramework/PlayerController.h"

ATruthGameMode::ATruthGameMode() { DefaultPawnClass = ASpectatorPawn::StaticClass(); }
void ATruthGameMode::BeginPlay() {
    Super::BeginPlay();
    GetWorld()->SpawnActor<ATruthSimulation>();
}
