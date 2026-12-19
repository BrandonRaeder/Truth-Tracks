// Original TruthTracks deterministic crest spray appearance, MIT.
#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "TruthOceanSpectrum.h"
#include <map>
#include "TruthOceanBreakers.generated.h"

class FJsonObject;
class UProceduralMeshComponent;
class UMaterialInterface;

UCLASS()
class TRUTHTRACKS_API ATruthOceanBreakers : public AActor {
    GENERATED_BODY()
public:
    ATruthOceanBreakers();
    bool Configure(const truthocean::Parameters& Parameters,double WaterLocalM,bool bEnabled=true,double Strength=1);
    bool Update(double TimeS,const FVector& CameraWorldCm,const FVector& CameraRight,const FVector& CameraUp,double ShutterBinS=0,
        const TFunction<bool(double,double)>& WaterMask={});
    TSharedPtr<FJsonObject> Describe() const;
    TSharedPtr<FJsonObject> Manifest() const {return Describe();}
    bool IsReady() const {return bReady;}
private:
    UPROPERTY() TObjectPtr<UProceduralMeshComponent> SprayMesh;
    UPROPERTY() TObjectPtr<UMaterialInterface> SprayMaterial;
    truthocean::Parameters Config;
    truthocean::Spectrum Spectrum;
    std::map<int64_t,truthocean::SurfaceFrame> BirthFrames;
    truthocean::SurfaceFrame CurrentFrame;
    TSharedPtr<FJsonObject> AssetsProof;
    bool bReady=false,bEnabled=false,bHaveSpectrum=false,bHaveCurrent=false,bLastWaterMask=false;
    double WaterM=0,Amount=0,LastTimeS=0,LastBinS=0;
    int32 Candidates=0,CrestBirths=0,Submerged=0,Ribbons=0,FrameBuilds=0,WaterRejected=0;
    FVector LastCameraM=FVector::ZeroVector;
};
