// Original TruthTracks MRQ atmosphere ownership, MIT.
#include "TruthAtmosphereGameOverrides.h"
#include "TruthSimulation.h"
#include "Dom/JsonObject.h"
#include "HAL/IConsoleManager.h"

namespace {
const FName GuardTag(TEXT("TruthTracksAtmosphereMRQ"));
uint32 Priority(IConsoleVariable* Variable){return uint32(Variable->GetFlags())&uint32(ECVF_SetByMask);}
bool Matches(IConsoleVariable* Variable,const FString& Expected){return Variable&&FMath::IsFinite(Variable->GetFloat())&&FMath::Abs(double(Variable->GetFloat())-FCString::Atod(*Expected))<1e-6;}
void RestoreRefPriority(IConsoleVariable* Variable,const FString& Value,uint32 Prior) {
    // FAutoConsoleVariableRef has no tagged history. Unset is a no-op for it;
    // restore its value and priority through the same public API as the outer
    // atmosphere owner. Normal history-backed variables have already unwound.
    Variable->SetWithCurrentPriority(*Value);
    Variable->SetFlags(EConsoleVariableFlags((uint32(Variable->GetFlags())&~uint32(ECVF_SetByMask))|Prior));
}
}

void UTruthAtmosphereGameOverrides::SetupForPipelineImpl(UMoviePipeline* Pipeline) {
    if(!Simulation)return; // A transient instance must never duplicate engine defaults in unrelated jobs.
    auto Fail=[this](const FString& Reason){Simulation->bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_ATMOSPHERE_MRQ_SETUP_INVALID reason=%s"),*Reason);};
    Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),1);Proof->SetStringField(TEXT("model"),TEXT("truthtracks_owned_mrq_atmosphere_guard_v1"));
    Proof->SetBoolField(TEXT("setup_readback_valid"),false);Proof->SetBoolField(TEXT("teardown_completed"),false);
    Proof->SetStringField(TEXT("scope"),TEXT("A tagged Console-priority job guard protects the outer atmosphere layer from installed MRQ GameOverrides' SetWithCurrentPriority writes. The direct policy is applied once after Super setup, before warmup. Super teardown unwinds first, then the guard, then the outer owner. External changes are preserved; actual values and priorities are read back at each ownership boundary."));
    Simulation->RunManifest->SetObjectField(TEXT("atmosphere_pipeline"),Proof);
    if(!Simulation->bAtmosphereDatasetConfigured){Fail(TEXT("outer_policy_not_configured"));return;}
    TArray<TSharedPtr<FJsonValue>> Rows;
    for(const auto& Pair:Simulation->AtmosphereConsoleOverrides) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(*Pair.Key);const uint32* Owned=Simulation->AtmosphereConsoleOwnedPriorities.Find(Pair.Key);
        if(!Variable||!Owned||Priority(Variable)!=*Owned||!Matches(Variable,Pair.Value)){Fail(TEXT("outer_policy_changed_before_setup ")+Pair.Key);PopGuard({});return;}
        FGuardValue Saved;Saved.Value=Variable->GetString();Saved.Priority=Priority(Variable);Saved.Proof=MakeShared<FJsonObject>();
        Saved.Proof->SetStringField(TEXT("name"),Pair.Key);Saved.Proof->SetStringField(TEXT("outer_value"),Saved.Value);Saved.Proof->SetNumberField(TEXT("outer_priority"),Saved.Priority);
        Saved.Proof->SetNumberField(TEXT("job_owned_priority"),uint32(ECVF_SetByConsole));
        Guard.Add(Pair.Key,Saved);Rows.Add(MakeShared<FJsonValueObject>(Saved.Proof));
        // Console is a non-array priority. MRQ can change this guard's value
        // without creating an unnamed Temp entry over another owner's tag.
        Variable->Set(*Saved.Value,ECVF_SetByConsole,GuardTag);
        if(Priority(Variable)!=uint32(ECVF_SetByConsole)||!Matches(Variable,Saved.Value)){Fail(TEXT("guard_acquisition_failed ")+Pair.Key);PopGuard({});return;}
    }
    Proof->SetArrayField(TEXT("cvars"),Rows);
    Super::SetupForPipelineImpl(Pipeline);bSuperStarted=true;
    for(const auto& Pair:Guard) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(*Pair.Key);
        const FString EngineExpected=Pair.Key==TEXT("r.VolumetricRenderTarget")?TEXT("1"):Pair.Value.Value;
        Pair.Value.Proof->SetStringField(TEXT("after_super_setup_value"),Variable?Variable->GetString():TEXT("<missing>"));
        if(!Variable||Priority(Variable)!=uint32(ECVF_SetByConsole)||!Matches(Variable,EngineExpected)){Fail(TEXT("unexpected_engine_setup_change ")+Pair.Key);return;}
        Variable->Set(*Pair.Value.Value,ECVF_SetByConsole,GuardTag);
        const bool Valid=Priority(Variable)==uint32(ECVF_SetByConsole)&&Matches(Variable,Pair.Value.Value);
        Pair.Value.Proof->SetStringField(TEXT("applied_value"),Variable->GetString());Pair.Value.Proof->SetNumberField(TEXT("applied_priority"),Priority(Variable));
        if(!Valid){Fail(TEXT("direct_policy_reapply_failed ")+Pair.Key);return;}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ATMOSPHERE_MRQ_APPLIED name=%s value=%s priority=%u outer_priority=%u"),*Pair.Key,*Variable->GetString(),Priority(Variable),Pair.Value.Priority);
    }
    Proof->SetBoolField(TEXT("setup_readback_valid"),true);
}

bool UTruthAtmosphereGameOverrides::PopGuard(const TMap<FString,FGuardValue>& External) {
    bool Passed=true;
    for(const auto& Pair:Guard) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(*Pair.Key);if(!Variable){Passed=false;continue;}
        Pair.Value.Proof->SetStringField(TEXT("after_super_teardown_value"),Variable->GetString());Pair.Value.Proof->SetNumberField(TEXT("after_super_teardown_priority"),Priority(Variable));
        const FGuardValue* Changed=External.Find(Pair.Key);
        // The guard created this Console entry only when no Console value was
        // previously active. With a pre-existing Console baseline the outer
        // owner holds the value, so do not delete that user's history entry.
        if(Pair.Value.Priority<uint32(ECVF_SetByConsole))Variable->Unset(ECVF_SetByConsole,GuardTag);
        if(Changed) {
            Variable->Set(*Changed->Value,EConsoleVariableFlags(Changed->Priority));
            if(!Matches(Variable,Changed->Value)||Priority(Variable)!=Changed->Priority)RestoreRefPriority(Variable,Changed->Value,Changed->Priority);
            const bool Preserved=Matches(Variable,Changed->Value)&&Priority(Variable)==Changed->Priority;Passed&=Preserved;
            Pair.Value.Proof->SetBoolField(TEXT("external_change_preserved"),Preserved);Pair.Value.Proof->SetStringField(TEXT("external_value"),Changed->Value);Pair.Value.Proof->SetNumberField(TEXT("external_priority"),Changed->Priority);
            UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_ATMOSPHERE_MRQ_EXTERNAL_PRESERVED name=%s value=%s priority=%u valid=%d"),*Pair.Key,*Variable->GetString(),Priority(Variable),Preserved);
        } else {
            if((!Matches(Variable,Pair.Value.Value)||Priority(Variable)!=Pair.Value.Priority)&&Priority(Variable)==uint32(ECVF_SetByConsole))RestoreRefPriority(Variable,Pair.Value.Value,Pair.Value.Priority);
            const bool Restored=Matches(Variable,Pair.Value.Value)&&Priority(Variable)==Pair.Value.Priority;Passed&=Restored;
            Pair.Value.Proof->SetBoolField(TEXT("restored_to_outer"),Restored);
            UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_ATMOSPHERE_MRQ_RESTORED name=%s value=%s priority=%u expected_value=%s expected_priority=%u valid=%d"),*Pair.Key,*Variable->GetString(),Priority(Variable),*Pair.Value.Value,Pair.Value.Priority,Restored);
        }
        Pair.Value.Proof->SetStringField(TEXT("restored_value"),Variable->GetString());Pair.Value.Proof->SetNumberField(TEXT("restored_priority"),Priority(Variable));
    }
    Guard.Empty();return Passed;
}

void UTruthAtmosphereGameOverrides::TeardownForPipelineImpl(UMoviePipeline* Pipeline) {
    if(!Simulation)return;
    TMap<FString,FGuardValue> External;
    for(const auto& Pair:Guard) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(*Pair.Key);
        if(Variable&&(Priority(Variable)!=uint32(ECVF_SetByConsole)||!Matches(Variable,Pair.Value.Value))){FGuardValue Saved;Saved.Value=Variable->GetString();Saved.Priority=Priority(Variable);External.Add(Pair.Key,Saved);}
    }
    // The engine first restores its pre-job values into our guard. Only then
    // remove our guard and expose the still-owned outer atmosphere policy.
    if(bSuperStarted){Super::TeardownForPipelineImpl(Pipeline);bSuperStarted=false;}
    const bool Restored=PopGuard(External);if(!Restored)Simulation->bDatasetWriteError=true;
    if(Proof){Proof->SetBoolField(TEXT("teardown_completed"),true);Proof->SetBoolField(TEXT("teardown_readback_valid"),Restored);}
}
