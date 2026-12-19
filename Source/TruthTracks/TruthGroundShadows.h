#pragma once
// MIT. VSM budget for ground-hugging overlay layers (road surfaces, kerbs / sidewalks / paving, footways, raised snow layer,
// roof snow caps). Such layers lie on terrain or roofs that already cast the same shadow; their own shadow only matters
// near the camera (kerb reveals, snow berms). Km-wide sets of 64 m non-Nanite casters, however, queue one large VSM
// page-marking job per clipmap level each and overflow the non-Nanite marking job queue ("[VSM] Non-Nanite Marking Job
// Queue overflow"). Registered layers therefore never cast directly from far away: within the ground shadow range of the
// camera (default 40 m, -TTGroundShadowRange=<m>, 0 = none) they cast through hidden 16 m partitions
// (truthstructures::AddShadowProxies), refreshed when the camera moves by more than half the range or layers change.
#include "CoreMinimal.h"

class AActor;
class UWorld;
class UProceduralMeshComponent;

// Mark a component as a ground overlay layer (it stops casting until the next update decides).
void TruthRegisterGroundLayer(UProceduralMeshComponent* Component);
// Per-frame: refresh near-camera shadow proxies when needed. Owner hosts the proxies.
void TruthUpdateGroundShadows(AActor* Owner,const FVector& CameraCm);
// Counters for manifests: registered layers, near casters, proxies, range (m).
void TruthGroundShadowStats(const UWorld* World,int32& Layers,int32& Casters,int32& Proxies,double& RangeM);
