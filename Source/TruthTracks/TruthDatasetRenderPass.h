#pragma once
#include "CoreMinimal.h"
#include "MoviePipelineDeferredPasses.h"
#include "TruthDatasetRenderPass.generated.h"

// Keep the built-in MRQ renderer; inspect its actual view immediately before
// submission so metadata describes the samples that produce each output image.
UCLASS()
class TRUTHTRACKS_API UTruthDatasetRenderPass : public UMoviePipelineDeferredPassBase {
    GENERATED_BODY()
public:
    UPROPERTY(Transient) TObjectPtr<class ATruthSimulation> Simulation;
    UPROPERTY(Transient) bool bStableSampling=true;
    UPROPERTY(Transient) bool bLabelPass=false;   // dataset labels: no shadows (labels never read lighting; keeps VSM out of the label pass)
protected:
    virtual void RenderSample_GameThreadImpl(const FMoviePipelineRenderPassMetrics& State) override;
    virtual void MoviePipelineRenderShowFlagOverride(FEngineShowFlags& Flags) override;
    virtual TSharedPtr<FSceneViewFamilyContext> CalculateViewFamily(FMoviePipelineRenderPassMetrics& State,IViewCalcPayload* Payload=nullptr) override;
    virtual FSceneView* GetSceneViewForSampleState(FSceneViewFamily* Family,FMoviePipelineRenderPassMetrics& State,IViewCalcPayload* Payload=nullptr) override;
};
