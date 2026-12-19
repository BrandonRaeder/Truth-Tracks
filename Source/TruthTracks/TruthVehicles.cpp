#include "TruthSimulation.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"

// Imported canonical frame: X forward, Y right, Z up, centimetres.
// Scale is explicitly normalized to 4.4 m, not manufacturer calibration.
namespace {
const TCHAR* PartNames[]={TEXT("Body"),TEXT("Glass"),TEXT("Wheel_FL"),TEXT("Caliper_FL"),TEXT("Wheel_FR"),TEXT("Caliper_FR"),TEXT("Wheel_RR"),TEXT("Caliper_RR"),TEXT("Wheel_RL"),TEXT("Caliper_RL")};
const FVector WheelPivots[]={{143.442023,-74.128109,35.388595},{143.442023,74.071437,34.760100},{-124.594069,74.071437,34.760100},{-124.594069,-74.128109,35.388595}};
constexpr double Wheelbase=2.680360913;
std::array<double,4> SteeringAt(const truthtraffic::Path& Path,double Distance) {
    const double A=FMath::Max(0.,Distance-.25),B=FMath::Min(Path.length(),Distance+.25);
    const auto T0=Path.at(A).tangent,T1=Path.at(B).tangent;
    const double Curvature=B>A?FMath::Atan2(T0.x*T1.y-T0.y*T1.x,T0.x*T1.x+T0.y*T1.y)/(B-A):0.;
    std::array<double,4> Angles{};
    for(int32 I=0;I<2;++I) Angles[I]=FMath::Clamp(FMath::Atan2(Wheelbase*Curvature,1-truthcontact::Pivots[I].y*Curvature),-.610865238,.610865238);
    return Angles;
}
}

truthcontact::Pose ATruthSimulation::NativeVehiclePose(const truthtraffic::Vehicle& Vehicle) const {
    const auto& Path=TrafficPaths[Vehicle.path];const auto Pose=Path.at(Vehicle.distance);
    const auto Body=BodyProfiles[Vehicle.path].at(Path,Vehicle.distance);
    return truthcontact::solve(ContactRoad,Pose.position,Pose.tangent,SteeringAt(Path,Vehicle.distance),&Body);
}

void ATruthSimulation::SaveVehicleVisualAudit(const FString& Name) const {
    if(!bVisualTest || RunDirectory.IsEmpty())return;
    auto Vector=[](const FVector& V) {return TArray<TSharedPtr<FJsonValue>>{MakeShared<FJsonValueNumber>(V.X),MakeShared<FJsonValueNumber>(V.Y),MakeShared<FJsonValueNumber>(V.Z)};};
    TSharedRef<FJsonObject> Root=MakeShared<FJsonObject>();
    Root->SetStringField(TEXT("coordinate_frame"),TEXT("Unreal X=east Y=south Z=up centimetres; local X=forward Y=right Z=up"));
    Root->SetNumberField(TEXT("time_s"),WaterTimeS);
    TArray<TSharedPtr<FJsonValue>> Vehicles;
    for(const auto& Target:Targets) {
        auto Vehicle=MakeShared<FJsonObject>();Vehicle->SetStringField(TEXT("id"),Target.Id);
        Vehicle->SetBoolField(TEXT("detailed"),Target.bDetailed);
        if(Target.bGroundAsset) {
            Vehicle->SetStringField(TEXT("model_id"),Target.ModelId);Vehicle->SetStringField(TEXT("vehicle_class"),Target.VehicleClass);
            Vehicle->SetBoolField(TEXT("sampled_road_support_valid"),Target.GroundSupport.valid);
            Vehicle->SetNumberField(TEXT("sampled_plane_residual_m"),Target.GroundSupport.sampleResidualM);
            Vehicle->SetObjectField(TEXT("visual_assignment"),Target.GroundAssignment);
        }
        if(Target.bDetailed) {
            Vehicle->SetBoolField(TEXT("contact_valid"),Target.ContactPose.valid);
            TArray<TSharedPtr<FJsonValue>> Travel,Gaps,Contacts;
            for(int32 I=0;I<4;++I){
                Travel.Add(MakeShared<FJsonValueNumber>(Target.ContactPose.travel[I]));Gaps.Add(MakeShared<FJsonValueNumber>(Target.ContactPose.gap[I]));
                const auto P=Target.ContactPose.contact[I];Contacts.Add(MakeShared<FJsonValueArray>(Vector(FVector(P.x,P.y,P.z))));
            }
            Vehicle->SetArrayField(TEXT("wheel_travel_m"),Travel);Vehicle->SetArrayField(TEXT("wheel_gap_m"),Gaps);Vehicle->SetArrayField(TEXT("wheel_contact_enu_m"),Contacts);
        }
        TArray<TSharedPtr<FJsonValue>> Parts;
        for(const auto* Part:Target.Parts) {
            auto P=MakeShared<FJsonObject>();P->SetStringField(TEXT("mesh"),Part->GetStaticMesh()->GetName());
            P->SetArrayField(TEXT("world_position_cm"),Vector(Part->GetComponentLocation()));
            P->SetArrayField(TEXT("relative_position_cm"),Vector(Part->GetRelativeLocation()));
            const FQuat Q=Part->GetRelativeRotation().Quaternion();
            P->SetArrayField(TEXT("relative_quaternion_xyzw"),{MakeShared<FJsonValueNumber>(Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(Q.Z),MakeShared<FJsonValueNumber>(Q.W)});
            P->SetNumberField(TEXT("stencil"),Part->CustomDepthStencilValue);
            P->SetBoolField(TEXT("visible"),Part->IsVisible());
            Parts.Add(MakeShared<FJsonValueObject>(P));
        }
        Vehicle->SetArrayField(TEXT("parts"),Parts);Vehicles.Add(MakeShared<FJsonValueObject>(Vehicle));
    }
    Root->SetArrayField(TEXT("vehicles"),Vehicles);
    FString Text;FJsonSerializer::Serialize(Root,TJsonWriterFactory<>::Create(&Text));
    if(!FFileHelper::SaveStringToFile(Text,*(RunDirectory/Name))) UE_LOG(LogTemp,Error,TEXT("Vehicle visual audit could not be saved"));
}

bool ATruthSimulation::BuildDetailedCar(FTruthTarget& Target,const FLinearColor& Paint,int32 Stencil) {
    UStaticMesh* Meshes[10]={};
    for(int32 I=0;I<10;++I) {
        Meshes[I]=LoadObject<UStaticMesh>(nullptr,*(FString(TEXT("/Game/Vehicles/CompactCoupe/Meshes/SM_"))+PartNames[I]));
        if(!Meshes[I]) {UE_LOG(LogTemp,Error,TEXT("Detailed vehicle mesh unavailable: %s"),PartNames[I]);return false;}
    }
    for(int32 I=0;I<10;++I) {
        auto* Part=NewObject<UStaticMeshComponent>(this);
        Part->SetMobility(EComponentMobility::Movable);Part->SetStaticMesh(Meshes[I]);
        Part->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Part->SetRenderCustomDepth(true);Part->SetCustomDepthStencilValue(Stencil);
        if(I>0) Part->SetupAttachment(Target.Mesh);
        Part->RegisterComponent();SceneComponents.Add(Part);Target.Parts.Add(Part);
        if(I==0) {
            Target.Mesh=Part;
            for(int32 Slot=0;Slot<Part->GetNumMaterials();++Slot) {
                auto* Material=Part->GetMaterial(Slot);
                if(Material && Material->GetName()==TEXT("M_CarShellNew")) {
                    auto* Dynamic=Part->CreateDynamicMaterialInstance(Slot);
                    Dynamic->SetVectorParameterValue(TEXT("PaintColor"),Paint);
                }
            }
        }
        if(I>=2) {
            const int32 Wheel=(I-2)/2;Part->SetRelativeLocation(WheelPivots[Wheel]);
            if(I%2==0)Target.Wheels[Wheel]=Part;else Target.Calipers[Wheel]=Part;
        }
    }
    Target.bDetailed=true;return true;
}

void ATruthSimulation::UpdateCarWheels(FTruthTarget& Target,const truthtraffic::Path& Path,double Distance) {
    if(!Target.bDetailed)return;
    const auto Angles=SteeringAt(Path,Distance);
    for(int32 I=0;I<4;++I) {
        const double Radius=I==0||I==3?.347604679:.347600977;
        const double Roll=FMath::Fmod((Distance-Target.InitialDistance)/Radius,2*PI);
        // Ackermann visualization only: native path dynamics are not a tyre model.
        const double Steer=-Angles[I];
        const FQuat Steering(FVector::UpVector,Steer);
        const FVector Pivot=WheelPivots[I]+FVector(0,0,Target.ContactPose.travel[I]*100);
        Target.Wheels[I]->SetRelativeLocation(Pivot);Target.Calipers[I]->SetRelativeLocation(Pivot);
        Target.Wheels[I]->SetRelativeRotation(Steering*FQuat(FVector::RightVector,Roll));
        Target.Calipers[I]->SetRelativeRotation(Steering);
    }
}
