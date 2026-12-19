#pragma once

#include "Components/SceneComponent.h"
#include "Math/QuatRotationTranslationMatrix.h"

namespace truthrotor {
// SceneComponent's quaternion setter converts through FQuat::Rotator(), which
// snaps pitch to +/-90 degrees within its singularity threshold. The matrix
// conversion retains the commanded angle. Exact writes the Euler value after
// the movement path; update again so the render transform uses that value too.
inline void SetRotation(USceneComponent& Component, const FQuat& Rotation) {
    const FRotator Exact = FQuatRotationMatrix(Rotation.GetNormalized()).Rotator();
    Component.SetRelativeRotationExact(Exact);
    Component.UpdateComponentToWorld();
}
}
