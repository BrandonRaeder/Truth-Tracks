#include "TruthDatasetRenderPass.h"
#include "TruthSimulation.h"
#include "SceneView.h"
#include "Engine/World.h"
#include "HAL/IConsoleManager.h"

void UTruthDatasetRenderPass::RenderSample_GameThreadImpl(const FMoviePipelineRenderPassMetrics& State) {
    auto Sample=State;
    if(Simulation){Simulation->PrepareDatasetRenderSample(Sample);Simulation->GetWorld()->SendAllEndOfFrameUpdates();}
    Super::RenderSample_GameThreadImpl(Sample);
}
void UTruthDatasetRenderPass::MoviePipelineRenderShowFlagOverride(FEngineShowFlags& Flags) {
    Super::MoviePipelineRenderShowFlagOverride(Flags);
    // The samples themselves integrate motion; don't add velocity-buffer blur.
    Flags.SetMotionBlur(false);
    if(bLabelPass)Flags.SetDynamicShadows(false);
    if(Simulation&&Simulation->IsRawOptics()) {   // dataset optics v2: no lens / film effects (TruthDatasetOptics.cpp)
        Flags.SetVignette(false);Flags.SetGrain(false);Flags.SetBloom(false);Flags.SetSceneColorFringe(false);
        Flags.SetLensFlares(false);Flags.SetLensDistortion(false);
        // Eye adaptation stays on: with the flag off Unreal skips the exposure stage entirely (physical camera exposure
        // included) and daylight saturates; AEM_Manual (ApplyRawOptics) already keeps exposure fixed.
    }
}

TSharedPtr<FSceneViewFamilyContext> UTruthDatasetRenderPass::CalculateViewFamily(FMoviePipelineRenderPassMetrics& State,IViewCalcPayload* Payload) {
    // Reuse the same independent random shading samples in each shutter. This
    // controls Monte Carlo flicker; sensor noise remains a separate model.
    const bool Stable=bStableSampling;
    const auto OriginalIndex=State.FrameIndex;
    if(Stable)State.FrameIndex=FMath::Max(0,State.TemporalSampleIndex);
    auto Family=Super::CalculateViewFamily(State,Payload);
    State.FrameIndex=OriginalIndex;
    if(Stable&&Family&&!State.bDiscardResult&&!State.OutputState.bDiscardRenderResult)for(const auto* View:Family->Views)
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_RENDER_SAMPLING frame=%d sample=%d shading_index=%u output_index=%u"),State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,View->OverrideFrameIndexValue.GetValue(),View->OverrideOutputFrameIndexValue.GetValue());
    if(Family&&!State.bDiscardResult&&!State.OutputState.bDiscardRenderResult)for(const auto* View:Family->Views) {
        const auto CVarInt=[](const TCHAR* Name){const auto* Value=IConsoleManager::Get().FindConsoleVariable(Name);return Value?Value->GetInt():-1;};
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_WATER_REFLECTION_VIEW frame=%d sample=%d reflection_method=%d gi_method=%d lumen_flag=%d ssr_flag=%d water_mode=%d lumen_allowed=%d lumen_screen_traces=%d ssr_quality=%d"),
            State.OutputState.OutputFrameNumber,State.TemporalSampleIndex,int32(View->FinalPostProcessSettings.ReflectionMethod),int32(View->FinalPostProcessSettings.DynamicGlobalIlluminationMethod),
            Family->EngineShowFlags.LumenReflections?1:0,Family->EngineShowFlags.ScreenSpaceReflections?1:0,CVarInt(TEXT("r.Water.SingleLayer.Reflection")),CVarInt(TEXT("r.Lumen.Reflections.Allow")),CVarInt(TEXT("r.Lumen.Reflections.ScreenTraces")),CVarInt(TEXT("r.SSR.Quality")));
    }
    return Family;
}

FSceneView* UTruthDatasetRenderPass::GetSceneViewForSampleState(FSceneViewFamily* Family,FMoviePipelineRenderPassMetrics& State,IViewCalcPayload* Payload) {
    auto* View=Super::GetSceneViewForSampleState(Family,State,Payload);
    if(View&&Simulation&&!State.bDiscardResult&&!State.OutputState.bDiscardRenderResult)Simulation->RecordDatasetRenderSample(State,*View);
    return View;
}
