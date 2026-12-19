#pragma once
#include "ProceduralMeshComponent.h"
#include "TruthLakeMeshComponent.generated.h"

// The undeformed water plane has zero Z extent. Include the material's 3 m
// WPO envelope explicitly, including when procedural mesh sections are rebuilt.
UCLASS()
class UTruthLakeMeshComponent : public UProceduralMeshComponent {
    GENERATED_BODY()
public:
    double DisplacementEnvelopeCm=300.;
    virtual FBoxSphereBounds CalcBounds(const FTransform& Transform) const override {
        return FBoxSphereBounds(Super::CalcBounds(Transform).GetBox().ExpandBy(DisplacementEnvelopeCm));
    }
};
