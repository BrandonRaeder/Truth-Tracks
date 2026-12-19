#include "TruthRotorRotation.h"

#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FTruthRotorRotationTest,
    "TruthTracks.Fleet.RotorSingularity",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FTruthRotorRotationTest::RunTest(const FString&) {
    USceneComponent* Parent = NewObject<USceneComponent>();
    USceneComponent* Rotor = NewObject<USceneComponent>();
    Rotor->SetupAttachment(Parent);
    Rotor->SetRelativeLocation(FVector(125.0, -213.0, 74.0));
    const FVector Pivot = Rotor->GetRelativeLocation();
    const FVector Axes[] = {FVector(1,0,0), FVector(0,1,0), FVector(0,0,1),
        FVector(1,2,3).GetSafeNormal(), FVector(-1,4,-2).GetSafeNormal()};
    const FRotator Parents[] = {FRotator::ZeroRotator, FRotator(13.0, -71.0, 9.0)};
    double MaximumAngleError = 0.0, MaximumPivotError = 0.0;
    for (const FRotator& Pose : Parents) {
        Parent->SetRelativeLocationAndRotation(FVector(12345,-6789,4321), Pose);
        Parent->UpdateComponentToWorld();
        for (const FVector& Axis : Axes) {
            // Include the actual Apache failing phase and both sides of each
            // singularity, plus full revolutions and non-principal axes.
            for (int32 Index = -720; Index <= 720; ++Index) {
                const double Angle = FMath::DegreesToRadians(Index * 0.5 + 0.0732421875);
                const FQuat Expected(Axis, Angle);
                truthrotor::SetRotation(*Rotor, Expected);
                const FQuat Relative = Parent->GetComponentQuat().Inverse() * Rotor->GetComponentQuat();
                const FQuat Difference = Relative.Inverse() * Expected;
                const double Error = 2.0 * FMath::Atan2(FVector(Difference.X,Difference.Y,Difference.Z).Size(), FMath::Abs(Difference.W));
                MaximumAngleError = FMath::Max(MaximumAngleError, Error);
                MaximumPivotError = FMath::Max(MaximumPivotError,
                    (Rotor->GetComponentLocation() - Parent->GetComponentTransform().TransformPosition(Pivot)).Size());
            }
            for (const double Degrees : {-90.000001, -90.0, -89.999999, 89.999999, 90.0, 90.000001}) {
                const FQuat Expected(Axis, FMath::DegreesToRadians(Degrees));
                truthrotor::SetRotation(*Rotor, Expected);
                const FQuat Relative = Parent->GetComponentQuat().Inverse() * Rotor->GetComponentQuat();
                const FQuat Difference = Relative.Inverse() * Expected;
                MaximumAngleError = FMath::Max(MaximumAngleError,
                    2.0 * FMath::Atan2(FVector(Difference.X,Difference.Y,Difference.Z).Size(), FMath::Abs(Difference.W)));
            }
        }
    }
    TestTrue(TEXT("Actual component rotation stays accurate through pitch singularities"), MaximumAngleError < 1e-7);
    TestTrue(TEXT("The rotor pivot stays attached in world space (cm)"), MaximumPivotError < 1e-8);
    AddInfo(FString::Printf(TEXT("14470 component rotations; maximum angle error %.12g rad; pivot error %.12g cm"), MaximumAngleError, MaximumPivotError));
    return true;
}
#endif
