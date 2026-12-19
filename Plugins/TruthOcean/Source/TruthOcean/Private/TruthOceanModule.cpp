#include "TruthOceanField.h"
#include "TruthOceanSpectrum.h"
#include "Modules/ModuleManager.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"
#include "Engine/TextureRenderTarget2D.h"
#include "TextureResource.h"
#include "GlobalShader.h"
#include "ShaderParameterStruct.h"
#include "ShaderCore.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RenderUtils.h"
#include "RenderingThread.h"
#include "GenerateMips.h"

class FTruthOceanModule : public IModuleInterface {
    void StartupModule() override {
        const auto Plugin=IPluginManager::Get().FindPlugin(TEXT("TruthOcean"));check(Plugin);
        AddShaderSourceDirectoryMapping(TEXT("/Plugin/TruthOcean"),FPaths::Combine(Plugin->GetBaseDir(),TEXT("Shaders")));
    }
};
IMPLEMENT_MODULE(FTruthOceanModule,TruthOcean)

class FTruthOceanTimeCS : public FGlobalShader {
    DECLARE_GLOBAL_SHADER(FTruthOceanTimeCS);
    SHADER_USE_PARAMETER_STRUCT(FTruthOceanTimeCS,FGlobalShader);
public:
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters,)
        SHADER_PARAMETER(uint32,GridSize)
        SHADER_PARAMETER(uint32,GridLog2)
        SHADER_PARAMETER(float,SimulationClock)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>,InitialModes)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2DArray<float4>,OutputA)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2DArray<float4>,OutputB)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters){return IsFeatureLevelSupported(Parameters.Platform,ERHIFeatureLevel::SM5);}
};
class FTruthOceanButterflyCS : public FGlobalShader {
    DECLARE_GLOBAL_SHADER(FTruthOceanButterflyCS);
    SHADER_USE_PARAMETER_STRUCT(FTruthOceanButterflyCS,FGlobalShader);
public:
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters,)
        SHADER_PARAMETER(uint32,GridSize)
        SHADER_PARAMETER(uint32,ButterflyLength)
        SHADER_PARAMETER(uint32,Axis)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2DArray<float4>,InputA)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2DArray<float4>,InputB)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2DArray<float4>,OutputA)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2DArray<float4>,OutputB)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters){return IsFeatureLevelSupported(Parameters.Platform,ERHIFeatureLevel::SM5);}
};
class FTruthOceanPackCS : public FGlobalShader {
    DECLARE_GLOBAL_SHADER(FTruthOceanPackCS);
    SHADER_USE_PARAMETER_STRUCT(FTruthOceanPackCS,FGlobalShader);
public:
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters,)
        SHADER_PARAMETER(uint32,GridSize)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2DArray<float4>,InputA)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2DArray<float4>,InputB)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2DArray<float4>,PackedField)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters){return IsFeatureLevelSupported(Parameters.Platform,ERHIFeatureLevel::SM5);}
};
IMPLEMENT_GLOBAL_SHADER(FTruthOceanTimeCS,"/Plugin/TruthOcean/TruthOcean.usf","TimeSpectrumCS",SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FTruthOceanButterflyCS,"/Plugin/TruthOcean/TruthOcean.usf","ButterflyCS",SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FTruthOceanPackCS,"/Plugin/TruthOcean/TruthOcean.usf","PackFieldCS",SF_Compute);

class FTruthOceanSampleCS : public FGlobalShader {
    DECLARE_GLOBAL_SHADER(FTruthOceanSampleCS);
    SHADER_USE_PARAMETER_STRUCT(FTruthOceanSampleCS,FGlobalShader);
public:
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters,)
        SHADER_PARAMETER(uint32,GridSize)
        SHADER_PARAMETER(uint32,QueryCount)
        SHADER_PARAMETER(uint32,SamplingVersion)
        SHADER_PARAMETER(FVector4f,CascadeLengths)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float2>,QueryPoints)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>,Field0)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>,Field1)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>,Field2)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>,Field3)
        SHADER_PARAMETER_SAMPLER(SamplerState,FieldSampler)
        SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>,QueryOutput)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters){return IsFeatureLevelSupported(Parameters.Platform,ERHIFeatureLevel::SM5);}
};
IMPLEMENT_GLOBAL_SHADER(FTruthOceanSampleCS,"/Plugin/TruthOcean/TruthOcean.usf","SampleFieldCS",SF_Compute);

struct FTruthOceanRenderState {
    TSharedPtr<const truthocean::Spectrum,ESPMode::ThreadSafe> Spectrum;
    double BlockStart=0;
    TArray<FVector4f> InitialValues;
    TRefCountPtr<FRDGPooledBuffer> InitialBuffer;
};

namespace {
TSharedPtr<FTruthOceanRenderState,ESPMode::ThreadSafe> MakeOceanState(TSharedPtr<const truthocean::Spectrum,ESPMode::ThreadSafe> Spectrum,double BlockStart) {
    auto State=MakeShared<FTruthOceanRenderState,ESPMode::ThreadSafe>();State->Spectrum=Spectrum;State->BlockStart=BlockStart;
    const int Resolution=Spectrum->parameters.grid;State->InitialValues.Reserve(Resolution*Resolution*8);
    for(int c=0;c<truthocean::CascadeCount;++c)for(int y=0;y<Resolution;++y)for(int x=0;x<Resolution;++x) {
        const auto& Mode=Spectrum->modes[c][size_t(y)*Resolution+x];const auto Rotation=std::polar(1.,-Mode.omega*BlockStart);
        const auto Coefficient=Mode.h0*Rotation;
        const auto Opposite=std::conj(Spectrum->modes[c][size_t((Resolution-y)%Resolution)*Resolution+(Resolution-x)%Resolution].h0)*std::conj(Rotation);
        State->InitialValues.Emplace(float(Coefficient.real()),float(Coefficient.imag()),float(Opposite.real()),float(Opposite.imag()));
        State->InitialValues.Emplace(float(Mode.kx),float(Mode.ky),float(Mode.omega),0.f);
    }
    return State;
}
}

bool UTruthOceanField::Initialize(int32 Resolution,double WindSpeedU10,double FetchM,double WindFromDegrees,int32 Seed) {
    check(IsInGameThread());
    truthocean::Parameters Parameters;Parameters.grid=Resolution;Parameters.wind_u10_mps=WindSpeedU10;
    Parameters.fetch_m=FetchM;Parameters.wind_from_deg=WindFromDegrees;Parameters.seed=uint32(Seed);
    // Validate before allocating or replacing any live textures. UE modules do
    // not enable C++ exceptions, so use the same explicit public parameter rules.
    if(Resolution<64||Resolution>512||(Resolution&(Resolution-1))||!FMath::IsFinite(WindSpeedU10)||WindSpeedU10<0||WindSpeedU10>35||
       !FMath::IsFinite(FetchM)||FetchM<100||FetchM>1e6||!FMath::IsFinite(WindFromDegrees)||WindFromDegrees<0||WindFromDegrees>=360||GUsingNullRHI)return false;
    TSharedPtr<const truthocean::Spectrum,ESPMode::ThreadSafe> Spectrum=MakeShared<truthocean::Spectrum,ESPMode::ThreadSafe>(truthocean::generate(Parameters));
    auto State=MakeOceanState(Spectrum,0);
    TArray<TObjectPtr<UTextureRenderTarget2D>> NewFields;
    for(int c=0;c<truthocean::CascadeCount;++c) {
        auto* Texture=NewObject<UTextureRenderTarget2D>(this);
        Texture->ClearColor=FLinearColor::Transparent;Texture->AddressX=TA_Wrap;Texture->AddressY=TA_Wrap;
        Texture->Filter=TF_Trilinear;Texture->bAutoGenerateMips=true;Texture->MipsSamplerFilter=TF_Bilinear;
        Texture->MipsAddressU=TA_Wrap;Texture->MipsAddressV=TA_Wrap;Texture->bSupportsUAV=true;
        Texture->InitCustomFormat(Resolution,Resolution,PF_A32B32G32R32F,true);Texture->UpdateResourceImmediate(true);
        NewFields.Add(Texture);
    }
    Grid=Resolution;Fields=MoveTemp(NewFields);RenderState=State;ExpectedHs=4*std::sqrt(Spectrum->expected_variance);
    RealizedHs=4*std::sqrt(Spectrum->realized_variance);
    Lengths=FVector4(Parameters.lengths_m[0],Parameters.lengths_m[1],Parameters.lengths_m[2],Parameters.lengths_m[3]);
    return Advance(0,true);
}

bool UTruthOceanField::Advance(double SimulationTime,bool WaitForRender) {
    check(IsInGameThread());
    if(!RenderState||Fields.Num()!=truthocean::CascadeCount||!FMath::IsFinite(SimulationTime)||FMath::Abs(SimulationTime)>86400||GUsingNullRHI)return false;
    TArray<FTextureRenderTargetResource*> Targets;
    for(auto Texture:Fields){auto* Resource=Texture->GameThread_GetRenderTargetResource();if(!Resource)return false;Targets.Add(Resource);}
    // Keep GPU phase arguments small. The immutable CPU spectrum rotates into
    // a 32-second block using double precision; GPU time is the small residual.
    // This avoids hours of accumulated float-frequency/large-clock phase error.
    const double BlockStart=FMath::FloorToDouble(SimulationTime/32.)*32;
    if(RenderState->BlockStart!=BlockStart)RenderState=MakeOceanState(RenderState->Spectrum,BlockStart);
    auto State=RenderState;const uint32 Size=uint32(Grid);const float Clock=float(SimulationTime-BlockStart);
    LastRequestedTime=SimulationTime;LastEffectiveTime=BlockStart+double(Clock);
    ENQUEUE_RENDER_COMMAND(TruthOceanAdvance)([State,Targets,Size,Clock](FRHICommandListImmediate& RHICmdList) {
        FRDGBuilder Graph(RHICmdList);
        FRDGBufferRef Initial=nullptr;
        if(State->InitialBuffer)Initial=Graph.RegisterExternalBuffer(State->InitialBuffer);
        else {
            Initial=CreateStructuredBuffer(Graph,TEXT("TruthOcean.Initial"),sizeof(FVector4f),State->InitialValues.Num(),State->InitialValues.GetData(),State->InitialValues.Num()*sizeof(FVector4f));
            Graph.QueueBufferExtraction(Initial,&State->InitialBuffer);
        }
        const auto Desc=FRDGTextureDesc::Create2DArray(FIntPoint(Size,Size),PF_A32B32G32R32F,FClearValueBinding::None,TexCreate_ShaderResource|TexCreate_UAV,4);
        auto A=Graph.CreateTexture(Desc,TEXT("TruthOcean.A0"));auto B=Graph.CreateTexture(Desc,TEXT("TruthOcean.B0"));
        auto SwapA=Graph.CreateTexture(Desc,TEXT("TruthOcean.A1"));auto SwapB=Graph.CreateTexture(Desc,TEXT("TruthOcean.B1"));
        auto Packed=Graph.CreateTexture(Desc,TEXT("TruthOcean.Field"));
        const FIntVector Groups(FMath::DivideAndRoundUp(Size,8u),FMath::DivideAndRoundUp(Size,8u),4);
        auto* Time=Graph.AllocParameters<FTruthOceanTimeCS::FParameters>();Time->GridSize=Size;Time->GridLog2=FMath::FloorLog2(Size);Time->SimulationClock=Clock;
        Time->InitialModes=Graph.CreateSRV(Initial);Time->OutputA=Graph.CreateUAV(A);Time->OutputB=Graph.CreateUAV(B);
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("TruthOcean.Time"),TShaderMapRef<FTruthOceanTimeCS>(GetGlobalShaderMap(GMaxRHIFeatureLevel)),Time,Groups);
        for(uint32 AxisIndex=0;AxisIndex<2;++AxisIndex)for(uint32 Length=2;Length<=Size;Length*=2) {
            auto* Pass=Graph.AllocParameters<FTruthOceanButterflyCS::FParameters>();Pass->GridSize=Size;Pass->ButterflyLength=Length;Pass->Axis=AxisIndex;
            Pass->InputA=A;Pass->InputB=B;Pass->OutputA=Graph.CreateUAV(SwapA);Pass->OutputB=Graph.CreateUAV(SwapB);
            FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("TruthOcean.FFT axis=%u length=%u",AxisIndex,Length),TShaderMapRef<FTruthOceanButterflyCS>(GetGlobalShaderMap(GMaxRHIFeatureLevel)),Pass,Groups);
            Swap(A,SwapA);Swap(B,SwapB);
        }
        auto* Pack=Graph.AllocParameters<FTruthOceanPackCS::FParameters>();Pack->GridSize=Size;Pack->InputA=A;Pack->InputB=B;Pack->PackedField=Graph.CreateUAV(Packed);
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("TruthOcean.Pack"),TShaderMapRef<FTruthOceanPackCS>(GetGlobalShaderMap(GMaxRHIFeatureLevel)),Pack,Groups);
        for(int c=0;c<4;++c) {
            auto Output=Graph.RegisterExternalTexture(CreateRenderTarget(Targets[c]->GetRenderTargetTexture(),TEXT("TruthOcean.Output")));
            FRHICopyTextureInfo Copy;Copy.SourceSliceIndex=c;Copy.NumSlices=1;Copy.NumMips=1;Copy.Size=FIntVector(Size,Size,1);AddCopyTexturePass(Graph,Packed,Output,Copy);
            FGenerateMipsParams Mips;Mips.Filter=SF_Bilinear;Mips.AddressU=AM_Wrap;Mips.AddressV=AM_Wrap;
            FGenerateMips::Execute(Graph,GMaxRHIFeatureLevel,Output,Mips,EGenerateMipsPass::Compute);
            Graph.SetTextureAccessFinal(Output,ERHIAccess::SRVMask);
        }
        Graph.Execute();
    });
    if(WaitForRender)FlushRenderingCommands();return true;
}

UTextureRenderTarget2D* UTruthOceanField::GetCascadeTexture(int32 Cascade) const {return Fields.IsValidIndex(Cascade)?Fields[Cascade].Get():nullptr;}
FVector4 UTruthOceanField::GetCascadeLengths() const {return Lengths;}

bool UTruthOceanField::SaveGpuReferenceDump(const FString& Filename,double SimulationTime,bool IncludeMips) {
    FString Path=FPaths::ConvertRelativePathToFull(Filename);FPaths::NormalizeFilename(Path);
    FString Allowed=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir());FPaths::NormalizeDirectoryName(Allowed);
    if(!Path.StartsWith(Allowed+TEXT("/"),ESearchCase::IgnoreCase)||Path.Contains(TEXT("/../"))||!Advance(SimulationTime,true))return false;
    TArray<uint8> Bytes;Bytes.Reserve(80+4*Grid*Grid*24);Bytes.Append(reinterpret_cast<const uint8*>(IncludeMips?"TTOSMIP1":"TTOSGPU1"),8);
    auto Append=[&](const auto& Value){Bytes.Append(reinterpret_cast<const uint8*>(&Value),sizeof(Value));};
    const uint32 N=uint32(Grid),Count=4;Append(N);Append(Count);Append(SimulationTime);const double NativeClock=RenderState->BlockStart+double(float(SimulationTime-RenderState->BlockStart));Append(NativeClock);
    for(double Length:{Lengths.X,Lengths.Y,Lengths.Z,Lengths.W})Append(Length);
    TArray<uint32> MipCounts;MipCounts.SetNumZeroed(4);TArray<FTextureRenderTargetResource*> Targets;
    for(auto Texture:Fields)Targets.Add(Texture->GameThread_GetRenderTargetResource());
    ENQUEUE_RENDER_COMMAND(TruthOceanReadMips)([Targets,&MipCounts](FRHICommandListImmediate&){for(int c=0;c<4;++c)MipCounts[c]=Targets[c]->GetRenderTargetTexture()->GetNumMips();});
    FlushRenderingCommands();for(uint32 Mips:MipCounts)Append(Mips);
    for(int c=0;c<4;++c)for(uint32 Level=0;Level<(IncludeMips?MipCounts[c]:1u);++Level) {
        const int32 Size=Grid>>Level;TArray<FLinearColor> Colors;FReadSurfaceDataFlags Flags(RCM_MinMax);Flags.SetLinearToGamma(false);Flags.SetMip(uint8(Level));
        if(!Targets[c]->ReadLinearColorPixels(Colors,Flags,FIntRect(0,0,Size,Size))||Colors.Num()!=Size*Size)return false;
        static_assert(sizeof(FLinearColor)==16);Bytes.Append(reinterpret_cast<const uint8*>(Colors.GetData()),Colors.Num()*sizeof(FLinearColor));
    }
    if(!IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true))return false;
    return FFileHelper::SaveArrayToFile(Bytes,*Path);
}

bool UTruthOceanField::SaveGpuSpatialReference(const FString& Filename,double SimulationTime,const TArray<FVector2D>& EastNorthPoints,int32 SamplingVersion) {
    FString Path=FPaths::ConvertRelativePathToFull(Filename);FPaths::NormalizeFilename(Path);
    FString Allowed=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir());FPaths::NormalizeDirectoryName(Allowed);
    if(!Path.StartsWith(Allowed+TEXT("/"),ESearchCase::IgnoreCase)||Path.Contains(TEXT("/../"))||EastNorthPoints.IsEmpty()||EastNorthPoints.Num()>4096||(SamplingVersion!=1&&SamplingVersion!=2))return false;
    TArray<FVector2f> Points;Points.Reserve(EastNorthPoints.Num());
    for(const auto& Point:EastNorthPoints){if(!FMath::IsFinite(Point.X)||!FMath::IsFinite(Point.Y)||FMath::Max(FMath::Abs(Point.X),FMath::Abs(Point.Y))>50000)return false;Points.Emplace(Point);}
    if(!Advance(SimulationTime,true))return false;
    auto* Output=NewObject<UTextureRenderTarget2D>(this);Output->bSupportsUAV=true;
    Output->InitCustomFormat(Points.Num(),1,PF_A32B32G32R32F,true);Output->UpdateResourceImmediate(true);
    auto* OutputResource=Output->GameThread_GetRenderTargetResource();if(!OutputResource)return false;
    TArray<FTextureRenderTargetResource*> Targets;for(auto Texture:Fields)Targets.Add(Texture->GameThread_GetRenderTargetResource());
    const uint32 Size=uint32(Grid);const FVector4f Periods(Lengths);const uint32 Version=uint32(SamplingVersion);
    ENQUEUE_RENDER_COMMAND(TruthOceanSpatialQuery)([Points,Targets,OutputResource,Size,Periods,Version](FRHICommandListImmediate& RHICmdList) {
        FRDGBuilder Graph(RHICmdList);auto* Params=Graph.AllocParameters<FTruthOceanSampleCS::FParameters>();
        Params->GridSize=Size;Params->QueryCount=Points.Num();Params->SamplingVersion=Version;Params->CascadeLengths=Periods;
        Params->QueryPoints=Graph.CreateSRV(CreateStructuredBuffer(Graph,TEXT("TruthOcean.QueryPoints"),sizeof(FVector2f),Points.Num(),Points.GetData(),Points.Num()*sizeof(FVector2f)));
        Params->Field0=Graph.RegisterExternalTexture(CreateRenderTarget(Targets[0]->GetRenderTargetTexture(),TEXT("TruthOcean.QueryField0")));
        Params->Field1=Graph.RegisterExternalTexture(CreateRenderTarget(Targets[1]->GetRenderTargetTexture(),TEXT("TruthOcean.QueryField1")));
        Params->Field2=Graph.RegisterExternalTexture(CreateRenderTarget(Targets[2]->GetRenderTargetTexture(),TEXT("TruthOcean.QueryField2")));
        Params->Field3=Graph.RegisterExternalTexture(CreateRenderTarget(Targets[3]->GetRenderTargetTexture(),TEXT("TruthOcean.QueryField3")));
        Params->FieldSampler=TStaticSamplerState<SF_Bilinear,AM_Wrap,AM_Wrap,AM_Wrap>::GetRHI();
        auto Target=Graph.RegisterExternalTexture(CreateRenderTarget(OutputResource->GetRenderTargetTexture(),TEXT("TruthOcean.QueryOutput")));Params->QueryOutput=Graph.CreateUAV(Target);
        FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("TruthOcean.SpatialQuery"),TShaderMapRef<FTruthOceanSampleCS>(GetGlobalShaderMap(GMaxRHIFeatureLevel)),Params,FIntVector(FMath::DivideAndRoundUp(Points.Num(),64),1,1));
        Graph.SetTextureAccessFinal(Target,ERHIAccess::SRVMask);Graph.Execute();
    });
    FlushRenderingCommands();TArray<FLinearColor> Values;FReadSurfaceDataFlags Flags(RCM_MinMax);Flags.SetLinearToGamma(false);
    if(!OutputResource->ReadLinearColorPixels(Values,Flags,FIntRect(0,0,Points.Num(),1))||Values.Num()!=Points.Num())return false;
    TArray<uint8> Bytes;Bytes.Append(reinterpret_cast<const uint8*>("TTOSPNT2"),8);
    auto Append=[&](const auto& Value){Bytes.Append(reinterpret_cast<const uint8*>(&Value),sizeof(Value));};
    const uint32 Count=uint32(Points.Num());Append(Size);Append(Count);Append(SimulationTime);Append(LastEffectiveTime);
    for(double Length:{Lengths.X,Lengths.Y,Lengths.Z,Lengths.W})Append(Length);Append(Version);const uint32 Reserved=0;Append(Reserved);
    for(int i=0;i<Points.Num();++i){Append(EastNorthPoints[i].X);Append(EastNorthPoints[i].Y);Append(Points[i].X);Append(Points[i].Y);Append(Values[i]);}
    return IFileManager::Get().MakeDirectory(*FPaths::GetPath(Path),true)&&FFileHelper::SaveArrayToFile(Bytes,*Path);
}
