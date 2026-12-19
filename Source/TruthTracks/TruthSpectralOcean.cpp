#include "TruthSimulation.h"
#include "TruthOceanField.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/Material.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "HAL/IConsoleManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
double OceanMicroWavelength(int32 I,int32 J) {
    const double R0=double(4*I+J+1)*.4142135623730951+.29;
    const double R=R0-FMath::FloorToDouble(R0);
    const double Exponent=double(I)+.25*(double(J)-1.5)+.12*(R-.5);
    return .045*FMath::Pow(1.52,Exponent);
}
void OceanMicroPhases(double TimeS,FLinearColor (&Phases)[8]) {
    for(int32 I=0;I<8;++I) {
        float Values[4];for(int32 J=0;J<4;++J) {
            const double K=2*UE_DOUBLE_PI/OceanMicroWavelength(I,J);
            const double Omega=FMath::Sqrt(9.80665*K+.000074*K*K*K);
            Values[J]=float(FMath::Fmod(Omega*TimeS,2*UE_DOUBLE_PI));
        }
        Phases[I]=FLinearColor(Values[0],Values[1],Values[2],Values[3]);
    }
}
constexpr const TCHAR* OceanRendererNames[]={TEXT("r.Water.SingleLayer.Reflection"),TEXT("r.Water.SingleLayer.DistanceFieldShadow"),
    TEXT("r.Water.SingleLayer.VSMFiltering"),TEXT("r.Water.SingleLayerWater.SupportCloudShadow"),TEXT("r.VolumetricCloud.ShadowMap")};
bool OceanRendererReadback(TArray<int32>& Values) {
    Values.Empty();for(const TCHAR* Name:OceanRendererNames) {
        auto* Variable=IConsoleManager::Get().FindConsoleVariable(Name);if(!Variable)return false;
        Values.Add(Variable->GetInt());
    }return true;
}
FString OceanMicroPhaseText(const FLinearColor (&Phases)[8]) {
    FString Text;for(const auto& Phase:Phases)for(float Value:{Phase.R,Phase.G,Phase.B,Phase.A}) {
        if(!Text.IsEmpty())Text+=TEXT(",");Text+=FString::Printf(TEXT("%.9g"),double(Value));
    }return Text;
}
}

bool ATruthSimulation::HasSpectralCoast() const {
    const TSharedPtr<FJsonObject>* Coast=nullptr;FString Status;
    return bSpectralOcean&&LoadedScene&&LoadedScene->TryGetObjectField(TEXT("coast"),Coast)&&(*Coast)->TryGetStringField(TEXT("status"),Status)&&Status==TEXT("resolved");
}

void ATruthSimulation::UpdateSpectralOcean(double TimeS) {
    if(!HasSpectralCoast()||bSpectralOceanInvalid){UpdateOceanBreakers(TimeS);return;}
    const auto Materials=GetCoastalWaterMaterials();if(Materials.IsEmpty()){UpdateOceanBreakers(TimeS);return;}
    if(!SpectralOceanField) {
        SpectralOceanField=NewObject<UTruthOceanField>(this);
        if(!SpectralOceanField->Initialize(OceanGrid,OceanWindU10,OceanFetchM,OceanWindFromDeg,OceanSeed)) {
            bSpectralOceanInvalid=true;SpectralOceanField=nullptr;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_INITIALIZATION_FAILED"));return;
        }
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_READY grid=%d wind_u10=%.6f fetch=%.6f from=%.6f seed=%d expected_hs=%.9f realized_hs=%.9f"),OceanGrid,OceanWindU10,OceanFetchM,OceanWindFromDeg,OceanSeed,SpectralOceanField->GetExpectedSignificantHeight(),SpectralOceanField->GetRealizedSignificantHeight());
    }
    if(!SpectralOceanField->Advance(TimeS)){bSpectralOceanInvalid=true;return;}
    const FVector4 Lengths=SpectralOceanField->GetCascadeLengths();
    FLinearColor Phases[8];OceanMicroPhases(TimeS,Phases);
    for(const auto& Entry:Materials) {
        Entry.Value->SetVectorParameterValue(TEXT("OceanLengths"),FLinearColor(float(Lengths.X),float(Lengths.Y),float(Lengths.Z),float(Lengths.W)));
        for(int c=0;c<4;++c)Entry.Value->SetTextureParameterValue(FName(*FString::Printf(TEXT("OceanField%d"),c)),SpectralOceanField->GetCascadeTexture(c));
        Entry.Value->SetScalarParameterValue(TEXT("OceanWindU10"),float(OceanWindU10));
        Entry.Value->SetScalarParameterValue(TEXT("OceanWindFromDeg"),float(OceanWindFromDeg));
        Entry.Value->SetScalarParameterValue(TEXT("OceanFetchM"),float(OceanFetchM));
        Entry.Value->SetScalarParameterValue(TEXT("OceanHs"),float(SpectralOceanField->GetRealizedSignificantHeight()));
        Entry.Value->SetScalarParameterValue(TEXT("OceanFoamStrength"),float(OceanFoamStrength));
        Entry.Value->SetScalarParameterValue(TEXT("OceanFoamThreshold"),float(OceanFoamThreshold));
        Entry.Value->SetScalarParameterValue(TEXT("OceanMicroDetail"),float(OceanMicroDetail));
        Entry.Value->SetScalarParameterValue(TEXT("OceanWaterDarkening"),float(OceanWaterDarkening));
        const bool GeometryLod=IsCoastalSpacingReady(Entry.Key)&&!FParse::Param(FCommandLine::Get(),TEXT("TTOceanGeometryLodOff"));
        Entry.Value->SetScalarParameterValue(TEXT("OceanGeometryLod"),GeometryLod?1.f:0.f);
        for(int32 I=0;I<8;++I)Entry.Value->SetVectorParameterValue(FName(*FString::Printf(TEXT("OceanMicroPhase%d"),I)),Phases[I]);
    }
    UpdateOceanBreakers(TimeS);
}

bool ATruthSimulation::SaveSpectralOceanProvenance() {
    if(!bSpectralOcean)return true;
    auto Proof=MakeShared<FJsonObject>();Proof->SetNumberField(TEXT("version"),2);Proof->SetBoolField(TEXT("requested"),true);Proof->SetBoolField(TEXT("applied"),HasSpectralCoast());
    if(!HasSpectralCoast()){Proof->SetStringField(TEXT("reason"),TEXT("No resolved coastal surface; core inland/wetland water retains its own model."));RunManifest->SetObjectField(TEXT("spectral_ocean"),Proof);return true;}
    if(bSpectralOceanInvalid||!SpectralOceanField||bCoastalDetailInvalid)return false;
    if(!SaveCoastalGeometry())return false;
    Proof->SetStringField(TEXT("model"),TEXT("truthtracks_deep_water_jonswap_fft_v2"));Proof->SetNumberField(TEXT("grid"),OceanGrid);
    Proof->SetStringField(TEXT("spatial_sampling"),TEXT("fft_nodes_iL_over_N_bilinear_periodic"));
    Proof->SetBoolField(TEXT("uv_half_texel_correction"),true);
    Proof->SetNumberField(TEXT("wind_u10_mps"),OceanWindU10);Proof->SetNumberField(TEXT("fetch_m"),OceanFetchM);Proof->SetNumberField(TEXT("wind_from_deg"),OceanWindFromDeg);Proof->SetNumberField(TEXT("seed"),OceanSeed);
    Proof->SetNumberField(TEXT("expected_represented_hs_m"),SpectralOceanField->GetExpectedSignificantHeight());Proof->SetNumberField(TEXT("realized_mode_energy_hs_m"),SpectralOceanField->GetRealizedSignificantHeight());
    const bool Ships=ShipCount+LargeShipCount>0;
    FString ResponseMode;if(FleetManifest)FleetManifest->TryGetStringField(TEXT("seakeeping_mode"),ResponseMode);
    if(Ships&&(ResponseMode!=TEXT("spectral_pressure")||!FleetMatches()))return false;
    Proof->SetNumberField(TEXT("phase_block_s"),32);Proof->SetBoolField(TEXT("ship_forcing_integrated"),Ships);Proof->SetBoolField(TEXT("photorealism_accepted"),false);
    if(Ships)Proof->SetObjectField(TEXT("ship_forcing"),FleetManifest->GetObjectField(TEXT("ocean_forcing")));
    Proof->SetStringField(TEXT("scope"),TEXT("Original deterministic four-scale linear deep-water JONSWAP. Shared generated height/slopes and mip slope moments; explicit simulation time with double-precision block rotation. Matched offline incident-pressure instantaneous-wetted-hull heave/roll/pitch clips use the same generated field; generic planar manoeuvring remains constrained. Scenario added mass/loading/damping are priors, not measured vessel identification. No diffraction, frequency-dependent radiation memory, breaking/slamming forces, shallow-water transformation or currents. Mesh tessellation and finite spatial/depth/time interpolation approximate the field; optical calibration and photorealism acceptance remain pending."));
    auto Appearance=MakeShared<FJsonObject>();Appearance->SetStringField(TEXT("model"),TEXT("truthtracks_crest_foam_frozen_band_history_v1"));
    Appearance->SetNumberField(TEXT("foam_strength"),OceanFoamStrength);Appearance->SetNumberField(TEXT("foam_threshold"),OceanFoamThreshold);Appearance->SetNumberField(TEXT("micro_detail"),OceanMicroDetail);
    Appearance->SetNumberField(TEXT("water_darkening"),OceanWaterDarkening);
    Appearance->SetStringField(TEXT("fresh_crest_coverage"),TEXT("dense_crest_plus_aged_bubble_film_v2"));
    Appearance->SetStringField(TEXT("water_darkening_scope"),TEXT("Optical scenario prior: scattering divided by darkening, absorption multiplied by its square root; no measured water chemistry or reflection multiplier."));
    Appearance->SetNumberField(TEXT("bubble_cell_m"),.012);Appearance->SetNumberField(TEXT("foam_birth_onset_threshold_multiplier"),1.);Appearance->SetNumberField(TEXT("foam_birth_full_threshold_multiplier"),1.6);
    Appearance->SetStringField(TEXT("micro_phase_clock"),TEXT("Double-precision absolute-time capillary-gravity phases at 32 distinct stratified radial wave numbers; eight float4 vectors, wrapped to 2pi before upload. Optical modes only; no FFT/pressure forcing change."));
    Appearance->SetStringField(TEXT("micro_direction_bank"),TEXT("wind_spread_stratified_radial32_v2"));
    Appearance->SetNumberField(TEXT("micro_phase_version"),2);Appearance->SetNumberField(TEXT("micro_phase_vector_count"),8);Appearance->SetNumberField(TEXT("micro_mode_count"),32);
    TArray<TSharedPtr<FJsonValue>> MicroWavelengths;
    for(int32 I=0;I<8;++I)for(int32 J=0;J<4;++J)MicroWavelengths.Add(MakeShared<FJsonValueNumber>(OceanMicroWavelength(I,J)));
    Appearance->SetArrayField(TEXT("micro_wavelengths_m"),MicroWavelengths);
    Appearance->SetNumberField(TEXT("micro_frequency_bands"),8);Appearance->SetNumberField(TEXT("micro_directions_per_band"),4);
    Appearance->SetStringField(TEXT("normal_variance_filter"),TEXT("mip_node_intrinsic_variance_v1"));
    Appearance->SetStringField(TEXT("micro_pixel_filter"),TEXT("phase_pixel_nyquist_guard_v1"));
    Appearance->SetStringField(TEXT("scope"),TEXT("Deterministic optical reconstruction: normalized crest/steepness births; finite 0/.65/1.8/4s frozen-band translation using peak-clamped deep-water phase speed minus .02 U10 surface wind drift; decaying coverage, world-coordinate breakup and pixel-filtered 12mm cellular surface bubble films. No evolving foam population, spray, submerged 3D bubbles, breaking-wave forces or measured coverage calibration."));
    Proof->SetObjectField(TEXT("appearance"),Appearance);
    auto Geometry=MakeShared<FJsonObject>();
    Geometry->SetStringField(TEXT("model"),TEXT("vertex_incident_edge_lowpass_v1"));
    Geometry->SetStringField(TEXT("spacing"),TEXT("UV1.x conservative FP16-representable maximum incident edge metres; UV1.y valid. Only verified custom runtime meshes enable filtering."));
    Geometry->SetStringField(TEXT("filter"),TEXT("Per cascade mip=clamp(log2(max(1,2*edge*N/L)),0,log2(N)); box height mip chain, fixed base-node half-texel anchor."));
    Geometry->SetBoolField(TEXT("diagnostic_disabled"),FParse::Param(FCommandLine::Get(),TEXT("TTOceanGeometryLodOff")));
    Geometry->SetBoolField(TEXT("full_source_field_unchanged"),true);
    Geometry->SetStringField(TEXT("native_water_tile_scope"),TEXT("Native Water tile spacing is not yet exposed by this adapter; core_native keeps full-field displacement. Runtime core/context use verified actual submitted spacing."));
    Geometry->SetStringField(TEXT("scope"),TEXT("Rendered mesh footprint filtering, not a change to physical FFT or incident-pressure forcing. Ship-contact tessellation quality and surface approximation error require separate validation."));
    Proof->SetObjectField(TEXT("geometry_lod"),Geometry);
    TArray<TSharedPtr<FJsonValue>> LengthValues;const FVector4 Lengths=SpectralOceanField->GetCascadeLengths();for(double Length:{Lengths.X,Lengths.Y,Lengths.Z,Lengths.W})LengthValues.Add(MakeShared<FJsonValueNumber>(Length));Proof->SetArrayField(TEXT("lengths_m"),LengthValues);
    const double MicroTime=SpectralOceanField->GetLastRequestedTime();FLinearColor InitialMicroPhases[8];OceanMicroPhases(MicroTime,InitialMicroPhases);
    Appearance->SetNumberField(TEXT("micro_phase_time_s"),MicroTime);
    TArray<int32> RendererValues;if(!OceanRendererReadback(RendererValues))return false;
    auto Renderer=MakeShared<FJsonObject>();Renderer->SetNumberField(TEXT("version"),1);auto RendererValuesJson=MakeShared<FJsonObject>();
    for(int32 I=0;I<RendererValues.Num();++I)RendererValuesJson->SetNumberField(OceanRendererNames[I],RendererValues[I]);
    Renderer->SetObjectField(TEXT("values"),RendererValuesJson);Renderer->SetStringField(TEXT("scope"),TEXT("Actual console readbacks, checked unchanged at every shutter sample. Not independent GPU pass selection or calibrated radiometry."));Proof->SetObjectField(TEXT("renderer_controls"),Renderer);
    TArray<TSharedPtr<FJsonValue>> Materials;
    for(const auto& Entry:GetCoastalWaterMaterials()) {
        if(!Entry.Value->GetMaterial()->GetName().EndsWith(TEXT("_Spectral")))return false;
        auto Item=MakeShared<FJsonObject>();Item->SetStringField(TEXT("id"),Entry.Key);Item->SetStringField(TEXT("path"),Entry.Value->GetMaterial()->GetPathName());
        FLinearColor ActualLengths;
        if(!Entry.Value->GetVectorParameterValue(FMaterialParameterInfo(TEXT("OceanLengths")),ActualLengths)||
           ActualLengths!=FLinearColor(float(Lengths.X),float(Lengths.Y),float(Lengths.Z),float(Lengths.W)))return false;
        Item->SetArrayField(TEXT("shader_lengths_m"),{MakeShared<FJsonValueNumber>(ActualLengths.R),MakeShared<FJsonValueNumber>(ActualLengths.G),MakeShared<FJsonValueNumber>(ActualLengths.B),MakeShared<FJsonValueNumber>(ActualLengths.A)});
        TArray<TSharedPtr<FJsonValue>> Fields;
        for(int c=0;c<4;++c) {
            UTexture* Bound=nullptr;auto* Expected=SpectralOceanField->GetCascadeTexture(c);
            if(!Expected||!Entry.Value->GetTextureParameterValue(FMaterialParameterInfo(FName(*FString::Printf(TEXT("OceanField%d"),c))),Bound)||Bound!=Expected||Expected->SizeX!=OceanGrid||Expected->SizeY!=OceanGrid||Expected->IsSRGB()||Expected->Filter!=TF_Trilinear||!Expected->bAutoGenerateMips||Expected->AddressX!=TA_Wrap||Expected->AddressY!=TA_Wrap||Expected->MipsSamplerFilter!=TF_Bilinear)return false;
            auto Field=MakeShared<FJsonObject>();Field->SetNumberField(TEXT("cascade"),c);Field->SetStringField(TEXT("texture"),Expected->GetPathName());Field->SetNumberField(TEXT("size"),Expected->SizeX);
            Field->SetStringField(TEXT("filter_readback"),TEXT("trilinear"));Field->SetBoolField(TEXT("mips_enabled_readback"),true);Field->SetStringField(TEXT("mip_generation_filter_readback"),TEXT("bilinear"));Field->SetStringField(TEXT("address_readback"),TEXT("wrap"));Fields.Add(MakeShared<FJsonValueObject>(Field));
        }
        Item->SetArrayField(TEXT("fields"),Fields);
        const float ExpectedGeometry=IsCoastalSpacingReady(Entry.Key)&&!FParse::Param(FCommandLine::Get(),TEXT("TTOceanGeometryLodOff"))?1.f:0.f;
        float ActualGeometry=-1;
        if(!Entry.Value->GetScalarParameterValue(FMaterialParameterInfo(TEXT("OceanGeometryLod")),ActualGeometry)||ActualGeometry!=ExpectedGeometry)return false;
        Item->SetNumberField(TEXT("geometry_lod_enabled"),ActualGeometry);
        Item->SetBoolField(TEXT("geometry_spacing_ready"),IsCoastalSpacingReady(Entry.Key));
        auto Scalars=MakeShared<FJsonObject>();
        for(const auto& Expected:TArray<TPair<const TCHAR*,float>>{{TEXT("OceanWindU10"),float(OceanWindU10)},{TEXT("OceanWindFromDeg"),float(OceanWindFromDeg)},{TEXT("OceanFetchM"),float(OceanFetchM)},{TEXT("OceanHs"),float(SpectralOceanField->GetRealizedSignificantHeight())},{TEXT("OceanFoamStrength"),float(OceanFoamStrength)},{TEXT("OceanFoamThreshold"),float(OceanFoamThreshold)},{TEXT("OceanMicroDetail"),float(OceanMicroDetail)},{TEXT("OceanWaterDarkening"),float(OceanWaterDarkening)}}) {
            float Actual=0;if(!Entry.Value->GetScalarParameterValue(FMaterialParameterInfo(FName(Expected.Key)),Actual)||!FMath::IsFinite(Actual)||Actual!=Expected.Value)return false;
            Scalars->SetNumberField(Expected.Key,Actual);
        }
        Item->SetObjectField(TEXT("appearance_scalars"),Scalars);
        TArray<TSharedPtr<FJsonValue>> MicroValues;
        for(int32 I=0;I<8;++I) {
            FLinearColor Actual;if(!Entry.Value->GetVectorParameterValue(FMaterialParameterInfo(FName(*FString::Printf(TEXT("OceanMicroPhase%d"),I))),Actual)||Actual!=InitialMicroPhases[I])return false;
            for(float Value:{Actual.R,Actual.G,Actual.B,Actual.A})MicroValues.Add(MakeShared<FJsonValueNumber>(Value));
        }
        Item->SetArrayField(TEXT("micro_phase_values"),MicroValues);
        Materials.Add(MakeShared<FJsonValueObject>(Item));
    }
    Proof->SetArrayField(TEXT("materials"),Materials);
    auto Hashes=MakeShared<FJsonObject>();
    for(const TCHAR* Relative:{TEXT("Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h"),TEXT("Plugins/TruthOcean/Source/TruthOcean/Private/TruthOceanModule.cpp"),TEXT("Plugins/TruthOcean/Shaders/TruthOcean.usf"),TEXT("Plugins/TruthOcean/Shaders/TruthOceanSampling.ush"),TEXT("Plugins/TruthOcean/Shaders/TruthOceanAppearance.ush"),TEXT("tools/ocean_material.py"),TEXT("tools/author_runtime_water.py"),TEXT("Source/TruthTracks/AdaptiveLakeMesh.h"),TEXT("Source/TruthTracks/TruthCoastalDetail.cpp"),TEXT("Source/TruthTracks/TruthWater.cpp"),TEXT("Source/TruthTracks/TruthSpectralOcean.cpp")}) {
        TArray<uint8> Bytes;if(!FFileHelper::LoadFileToArray(Bytes,*(FPaths::ProjectDir()/Relative))||Bytes.Num()>131072)return false;
        uint8 Hash[SHA256_DIGEST_LENGTH];if(!SHA256(Bytes.GetData(),Bytes.Num(),Hash))return false;Hashes->SetStringField(Relative,BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower());
    }
    Proof->SetObjectField(TEXT("source_sha256"),Hashes);
    if(!SaveOceanBreakerProvenance(Proof))return false;
    RunManifest->SetObjectField(TEXT("spectral_ocean"),Proof);return true;
}

void ATruthSimulation::RecordSpectralOceanSample(int32 ImageFrame,int32 Sample,double TimeS) {
    if(!HasSpectralCoast())return;
    if(bSpectralOceanInvalid||!SpectralOceanField||SpectralOceanField->GetLastRequestedTime()!=TimeS){bDatasetWriteError=true;return;}
    FLinearColor Phases[8];OceanMicroPhases(TimeS,Phases);
    TArray<int32> RendererValues;const TSharedPtr<FJsonObject>* Spectral=nullptr;const TSharedPtr<FJsonObject>* Renderer=nullptr;const TSharedPtr<FJsonObject>* SavedValues=nullptr;
    if(!OceanRendererReadback(RendererValues)||!RunManifest||!RunManifest->TryGetObjectField(TEXT("spectral_ocean"),Spectral)||!(*Spectral)->TryGetObjectField(TEXT("renderer_controls"),Renderer)||!(*Renderer)->TryGetObjectField(TEXT("values"),SavedValues)){bDatasetWriteError=true;return;}
    for(int32 I=0;I<RendererValues.Num();++I)if((*SavedValues)->GetIntegerField(OceanRendererNames[I])!=RendererValues[I]){bDatasetWriteError=true;UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_OCEAN_RENDERER_CHANGED cvar=%s actual=%d"),OceanRendererNames[I],RendererValues[I]);return;}
    for(const auto& Entry:GetCoastalWaterMaterials()) {
        for(int c=0;c<4;++c){UTexture* Bound=nullptr;if(!Entry.Value->GetTextureParameterValue(FMaterialParameterInfo(FName(*FString::Printf(TEXT("OceanField%d"),c))),Bound)||Bound!=SpectralOceanField->GetCascadeTexture(c)){bDatasetWriteError=true;return;}}
        FLinearColor ActualPhases[8];for(int32 I=0;I<8;++I) {
            if(!Entry.Value->GetVectorParameterValue(FMaterialParameterInfo(FName(*FString::Printf(TEXT("OceanMicroPhase%d"),I))),ActualPhases[I])||ActualPhases[I]!=Phases[I]){bDatasetWriteError=true;return;}
        }
        const float ExpectedGeometry=IsCoastalSpacingReady(Entry.Key)&&!FParse::Param(FCommandLine::Get(),TEXT("TTOceanGeometryLodOff"))?1.f:0.f;
        float ActualGeometry=-1;
        if(!Entry.Value->GetScalarParameterValue(FMaterialParameterInfo(TEXT("OceanGeometryLod")),ActualGeometry)||ActualGeometry!=ExpectedGeometry){bDatasetWriteError=true;return;}
        UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_SPECTRAL_OCEAN_SAMPLE frame=%d sample=%d time=%.12f material=%s effective_time=%.12f textures=4 micro_phases=8 geometry_lod=%d micro_phase_values=%s renderer_controls=%d,%d,%d,%d,%d"),ImageFrame,Sample,TimeS,*Entry.Key,SpectralOceanField->GetLastEffectiveTime(),int32(ActualGeometry),*OceanMicroPhaseText(ActualPhases),RendererValues[0],RendererValues[1],RendererValues[2],RendererValues[3],RendererValues[4]);
    }
    RecordOceanBreakerSample(ImageFrame,Sample,TimeS);
}
