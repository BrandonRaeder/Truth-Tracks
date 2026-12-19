#include "TruthSimulation.h"
#include "Components/StaticMeshComponent.h"
#include "Materials/Material.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "WaterBodyOceanComponent.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonSerializer.h"
#include "HAL/FileManager.h"
#include "Engine/Texture2D.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
FString WakeHash(const TArray<uint8>& Bytes) {
    uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return FString();
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}
bool WakePackageMatches(const FString& Relative,const FString& Hash) {
    TArray<uint8> Bytes;const FString Path=FPaths::ProjectDir()/Relative;const int64 Size=IFileManager::Get().FileSize(*Path);
    return Size>0&&Size<1024*1024&&FFileHelper::LoadFileToArray(Bytes,*Path)&&WakeHash(Bytes)==Hash;
}
}

TArray<TPair<FString,UMaterialInstanceDynamic*>> ATruthSimulation::GetVesselWakeMaterials() const {
    TArray<TPair<FString,UMaterialInstanceDynamic*>> Result;
    auto Add=[&](const TCHAR* Id,UMaterialInstanceDynamic* Material){
        if(!Material||!Material->GetMaterial())return;
        const FString Name=Material->GetMaterial()->GetName();
        if(Name==TEXT("M_RuntimeWater_VesselWakes")||Name==TEXT("M_NativeWater_VesselWakes")||Name==TEXT("M_RuntimeWater_Spectral")||Name==TEXT("M_NativeWater_Spectral"))Result.Emplace(Id,Material);
    };
    Add(TEXT("core_runtime"),RuntimeWaterMaterial);Add(TEXT("context_runtime"),ContextWaterMaterial);
    if(NativeOcean)Add(TEXT("core_native"),NativeOcean->GetWaterMaterialInstance());
    return Result;
}

void ATruthSimulation::UpdateVesselWakes(double TimeS) {
    VesselWakeIds.Reset();VesselWakePoses.Reset();VesselWakeShapes.Reset();bVesselWakeStateValid=true;
    for(int32 I=0;I<FleetTargets.Num();++I) {
        const auto& Target=FleetTargets[I];if(Target.Class!=TEXT("ship"))continue;
        truthfleet::Sample State;if(!FleetClip.at(I,TimeS,State))continue;
        const auto Actor=FleetManifest->GetArrayField(TEXT("actors"))[I]->AsObject();
        if(Actor->GetStringField(TEXT("class"))!=Target.Class||Actor->GetStringField(TEXT("id"))!=Target.Id){bVesselWakeStateValid=false;continue;}
        const double Speed=FMath::Sqrt(State.velocity.x*State.velocity.x+State.velocity.y*State.velocity.y);
        if(!Target.Root){bVesselWakeStateValid=false;continue;}
        // The preview can retain its final object pose while an atmosphere or
        // water refresh evaluates time zero. Bind to the actual component,
        // including while stopped; render samples update it before submission.
        const FVector Heading=Target.Root->GetForwardVector().GetSafeNormal2D(),Position=Target.Root->GetComponentLocation()/100;
        if(!FMath::IsFinite(Speed)||Speed>30||Heading.IsNearlyZero()||Position.ContainsNaN()||VesselWakeIds.Num()>=32){bVesselWakeStateValid=false;continue;}
        VesselWakeIds.Add(Target.Id);VesselWakePoses.Emplace(Position.X,Position.Y,Heading.X,Heading.Y);
        VesselWakeShapes.Emplace(Actor->GetNumberField(TEXT("length_m")),Actor->GetNumberField(TEXT("beam_m")),Speed,Actor->GetNumberField(TEXT("draft_m")));
    }
    const int32 Count=bShipWakes&&bVesselWakeStateValid?VesselWakeIds.Num():0;
    // Kelvin ship-wave fields: the first 4 vessels (in wake-source order) that have a field file
    if(!bKelvinLoaded)LoadKelvinFields();
    TArray<int32> KelvinSlots;TArray<FVector> KelvinPort;
    // ship waves are surface physics, bound even when the optical wake prior is switched off (-TTNoShipWakes)
    if(bVesselWakeStateValid)for(int32 I=0;I<VesselWakeIds.Num()&&KelvinSlots.Num()<4;++I)if(KelvinTextures.Contains(VesselWakeIds[I]))KelvinSlots.Add(I);
    for(const auto& Entry:GetVesselWakeMaterials()) {
        auto* Material=Entry.Value;Material->SetScalarParameterValue(TEXT("WakeCount"),float(Count));Material->SetScalarParameterValue(TEXT("SimulationTime"),float(TimeS));
        for(int32 I=0;I<VesselWakeIds.Num();++I){Material->SetVectorParameterValue(FName(*FString::Printf(TEXT("WakePose%d"),I)),VesselWakePoses[I]);Material->SetVectorParameterValue(FName(*FString::Printf(TEXT("WakeShape%d"),I)),VesselWakeShapes[I]);}
        Material->SetScalarParameterValue(TEXT("KelvinCount"),float(KelvinSlots.Num()));
        Material->SetScalarParameterValue(TEXT("WakeKelvinOptical"),KelvinSlots.IsEmpty()?1.f:0.f);
        for(int32 J=0;J<KelvinSlots.Num();++J) {
            const int32 I=KelvinSlots[J];const FLinearColor& Pose=VesselWakePoses[I];const FLinearColor& Grid=KelvinGrids[VesselWakeIds[I]];
            // port = left of forward in Unreal's left-handed horizontal axes (x forward, y right): (fy, -fx)
            Material->SetTextureParameterValue(FName(*FString::Printf(TEXT("KelvinField%d"),J)),KelvinTextures[VesselWakeIds[I]]);
            Material->SetVectorParameterValue(FName(*FString::Printf(TEXT("KelvinFrame%d"),J)),FLinearColor(Pose.R,Pose.G,Pose.B,Pose.A));
            Material->SetVectorParameterValue(FName(*FString::Printf(TEXT("KelvinPort%d"),J)),FLinearColor(Pose.A,-Pose.B,Grid.R,Grid.G));
            Material->SetVectorParameterValue(FName(*FString::Printf(TEXT("KelvinGrid%d"),J)),FLinearColor(Grid.B,0,0,0));
        }
    }
}

bool ATruthSimulation::SaveVesselWakeProvenance() {
    VesselWakeSampleFile.Reset();const auto Materials=GetVesselWakeMaterials();
    auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetBoolField(TEXT("enabled"),bShipWakes);
    Proof->SetNumberField(TEXT("source_count"),VesselWakeIds.Num());Proof->SetNumberField(TEXT("active_source_count"),bShipWakes?VesselWakeIds.Num():0);
    Proof->SetBoolField(TEXT("optical_only"),KelvinTextures.IsEmpty());Proof->SetNumberField(TEXT("kelvin_fields"),KelvinTextures.Num());Proof->SetStringField(TEXT("scope"),TEXT("Steady deep-water Kelvin stationary-phase optical slopes plus uncalibrated propeller-wash foam. Spectral materials combine these pixel optics with the wind-driven ocean; incident-pressure ship forcing excludes the optical wake. No wake displacement, wake-force coupling, turn history, currents, shallow-water transformation or measured hull pressure/propulsor calibration."));
    if(bShipWakes&&(!bVesselWakeStateValid||(!VesselWakeIds.IsEmpty()&&Materials.IsEmpty()))){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_VESSEL_WAKE_INVALID state or material missing"));return false;}
    TArray<TSharedPtr<FJsonValue>> Bound;
    if(!Materials.IsEmpty()) {
        const FString SpecPath=FPaths::ProjectDir()/TEXT("data/assets/water/vessel_wakes.json");TArray<uint8> Bytes;FString Text;TSharedPtr<FJsonObject> Spec;
        const TSharedPtr<FJsonObject>* Specs=nullptr;bool Passed=false;
        if(IFileManager::Get().FileSize(*SpecPath)>131072||!FFileHelper::LoadFileToArray(Bytes,*SpecPath)||!FFileHelper::LoadFileToString(Text,*SpecPath)||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Spec)||!Spec||!Spec->TryGetBoolField(TEXT("passed"),Passed)||!Passed||!Spec->TryGetObjectField(TEXT("materials"),Specs))return false;
        for(const auto& Entry:Materials) {
            const bool Native=Entry.Key==TEXT("core_native"),Spectral=Entry.Value->GetMaterial()->GetName().EndsWith(TEXT("_Spectral"));
            const FString Kind=(Native?FString(TEXT("native")):FString(TEXT("runtime")))+(Spectral?TEXT("_spectral"):TEXT(""));const TSharedPtr<FJsonObject>* Item=nullptr;FString Path,File,Hash;
            const FString Name=(Native?FString(TEXT("M_NativeWater")):FString(TEXT("M_RuntimeWater")))+(Spectral?TEXT("_Spectral"):TEXT("_VesselWakes"));
            const FString Expected=TEXT("Content/Materials/")+Name+TEXT(".uasset"),ExpectedPath=TEXT("/Game/Materials/")+Name+TEXT(".")+Name;
            float Count=0;if(!(*Specs)->TryGetObjectField(Kind,Item)||!(*Item)->TryGetStringField(TEXT("path"),Path)||Path!=ExpectedPath||!(*Item)->TryGetStringField(TEXT("file"),File)||File!=Expected||!(*Item)->TryGetStringField(TEXT("sha256"),Hash)||!WakePackageMatches(File,Hash)||Entry.Value->GetMaterial()->GetPathName()!=Path||!Entry.Value->GetScalarParameterValue(FMaterialParameterInfo(TEXT("WakeCount")),Count)||Count!=(bShipWakes?VesselWakeIds.Num():0)) {
                UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_VESSEL_WAKE_MATERIAL_INVALID id=%s kind=%s expected=%s"),*Entry.Key,*Kind,*ExpectedPath);return false;
            }
            auto Material=MakeShared<FJsonObject>();Material->SetStringField(TEXT("id"),Entry.Key);Material->SetStringField(TEXT("path"),Path);Material->SetStringField(TEXT("kind"),Kind);Material->SetNumberField(TEXT("initial_source_count"),Count);Bound.Add(MakeShared<FJsonValueObject>(Material));
        }
        if(!FFileHelper::SaveArrayToFile(Bytes,*(RunDirectory/TEXT("vessel_wake_spec.json"))))return false;
        Proof->SetStringField(TEXT("spec_file"),TEXT("vessel_wake_spec.json"));Proof->SetStringField(TEXT("spec_sha256"),WakeHash(Bytes));Proof->SetObjectField(TEXT("spec"),Spec);
        if(bExportRgb) {
            VesselWakeSampleFile.Reset(IFileManager::Get().CreateFileWriter(*(RunDirectory/TEXT("vessel_wake_samples.csv"))));if(!VesselWakeSampleFile)return false;
            const FString Header=TEXT("frame,temporal_sample,time_s,material_id,source_count,material_clock_s,slot,target_id,east_m,south_m,heading_east,heading_south,length_m,beam_m,speed_mps,draft_m\n");FTCHARToUTF8 Utf8(*Header);VesselWakeSampleFile->Serialize((void*)Utf8.Get(),Utf8.Length());
            Proof->SetStringField(TEXT("sample_file"),TEXT("vessel_wake_samples.csv"));
        }
    }
    Proof->SetArrayField(TEXT("materials"),Bound);RunManifest->SetObjectField(TEXT("vessel_wakes"),Proof);
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_VESSEL_WAKES enabled=%d sources=%d materials=%d"),bShipWakes?1:0,VesselWakeIds.Num(),Materials.Num());return !VesselWakeSampleFile||!VesselWakeSampleFile->IsError();
}

void ATruthSimulation::RecordVesselWakeSample(int32 ImageFrame,int32 Sample,double TimeS) {
    if(!VesselWakeSampleFile)return;
    FString Lines;
    for(const auto& Entry:GetVesselWakeMaterials()) {
        float Count=0,Clock=0;auto* Material=Entry.Value;
        if(!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("WakeCount")),Count)||!Material->GetScalarParameterValue(FMaterialParameterInfo(TEXT("SimulationTime")),Clock)){bDatasetWriteError=true;return;}
        for(int32 I=0;I<FMath::Max(1,VesselWakeIds.Num());++I) {
            FLinearColor Pose(0,0,0,0),Shape(0,0,0,0);const int32 Slot=VesselWakeIds.IsEmpty()?-1:I;const FString Id=Slot<0?TEXT("none"):VesselWakeIds[I];
            if(Slot>=0&&(!Material->GetVectorParameterValue(FMaterialParameterInfo(FName(*FString::Printf(TEXT("WakePose%d"),I))),Pose)||!Material->GetVectorParameterValue(FMaterialParameterInfo(FName(*FString::Printf(TEXT("WakeShape%d"),I))),Shape))){bDatasetWriteError=true;return;}
            Lines+=FString::Printf(TEXT("%d,%d,%.12f,%s,%.0f,%.12f,%d,%s,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f\n"),ImageFrame,Sample,TimeS,*Entry.Key,Count,Clock,Slot,*Id,Pose.R,Pose.G,Pose.B,Pose.A,Shape.R,Shape.G,Shape.B,Shape.A);
        }
    }
    FTCHARToUTF8 Utf8(*Lines);VesselWakeSampleFile->Serialize((void*)Utf8.Get(),Utf8.Length());bDatasetWriteError|=VesselWakeSampleFile->IsError();
}

void ATruthSimulation::LoadKelvinFields() {
    bKelvinLoaded=true;KelvinTextures.Reset();KelvinGrids.Reset();
    FString Dir;if(!FParse::Value(FCommandLine::Get(),TEXT("TTKelvinDir="),Dir))return;
    Dir=FPaths::ConvertRelativePathToFull(Dir);TArray<FString> Files;IFileManager::Get().FindFiles(Files,*(Dir/TEXT("kelvin_*.json")),true,false);
    for(const FString& Name:Files) {
        FString Text;TSharedPtr<FJsonObject> J;if(!FFileHelper::LoadFileToString(Text,*(Dir/Name))||!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),J)||!J)continue;
        const FString Id=J->GetStringField(TEXT("id")),Bin=J->GetStringField(TEXT("bin"));const int32 W=int32(J->GetNumberField(TEXT("width"))),H=int32(J->GetNumberField(TEXT("height")));
        TArray<uint8> Bytes;if(W<2||H<2||W>4096||H>4096||!FFileHelper::LoadFileToArray(Bytes,*(Dir/Bin))||Bytes.Num()!=W*H*16){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_KELVIN_FIELD_INVALID %s"),*Name);continue;}
        UTexture2D* Tex=UTexture2D::CreateTransient(W,H,PF_A32B32G32R32F);if(!Tex)continue;
        Tex->Filter=TF_Bilinear;Tex->AddressX=TA_Clamp;Tex->AddressY=TA_Clamp;Tex->SRGB=false;Tex->NeverStream=true;
        void* Data=Tex->GetPlatformData()->Mips[0].BulkData.Lock(LOCK_READ_WRITE);FMemory::Memcpy(Data,Bytes.GetData(),Bytes.Num());Tex->GetPlatformData()->Mips[0].BulkData.Unlock();
        Tex->UpdateResource();KelvinTextures.Add(Id,Tex);
        KelvinGrids.Add(Id,FLinearColor(float(J->GetNumberField(TEXT("x0"))),float(J->GetNumberField(TEXT("y0"))),float(J->GetNumberField(TEXT("dx"))),0.f));
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_KELVIN_FIELD id=%s %dx%d dx=%.3f"),*Id,W,H,J->GetNumberField(TEXT("dx")));
    }
}