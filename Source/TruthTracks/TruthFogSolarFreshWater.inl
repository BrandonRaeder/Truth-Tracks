// ORIGINAL MIT STAGING FRAGMENT. Insert inside RunFogSolarProbe immediately
// after all five audited materials are loaded, before receiver assignment.
// Required additional includes:
//   ShaderCompiler.h, MaterialShaderPrecompileMode.h, UObject/StrongObjectPtr.h
// This uses the existing SolarHash, FSolarProbeCvar, Proof, Finish, Materials,
// MaterialRecords and Directory locals. Nothing is saved to an asset package.
// Root launcher independently watches ONLY its new shader-debug filesystem
// delta, with a256MiB hard process-stop bound. No startup/global dump flag.

TStrongObjectPtr<UMaterial> FreshWaterDiagnostic;
if(FParse::Param(FCommandLine::Get(),TEXT("TTFogSolarFreshWater"))) {
#if WITH_EDITOR
    auto FreshProof=MakeShared<FJsonObject>();Proof->SetObjectField(TEXT("fresh_water_shader_diagnostic"),FreshProof);
    FreshProof->SetBoolField(TEXT("requested"),true);FreshProof->SetBoolField(TEXT("complete"),false);
    FreshProof->SetBoolField(TEXT("asset_saved"),false);FreshProof->SetBoolField(TEXT("gpu_path_verified"),false);
    if(!GShaderCompilingManager||GShaderCompilingManager->GetNumRemainingJobs()!=0)
        return Finish(false,TEXT("Fresh-water diagnostic requires zero outstanding shader jobs."));
    auto* OriginalWater=Materials[TEXT("water_receiver")]->GetMaterial();
    if(!OriginalWater)return Finish(false,TEXT("Missing original water UMaterial."));
    const FGuid OriginalState=OriginalWater->StateId;
    const auto OriginalRecord=MaterialRecords->GetObjectField(TEXT("water_receiver"));
    const FString OriginalRelative=OriginalRecord->GetStringField(TEXT("file"));
    TArray<uint8> OriginalPackage;
    if(!FFileHelper::LoadFileToArray(OriginalPackage,*(FPaths::ProjectDir()/OriginalRelative)))
        return Finish(false,TEXT("Cannot fingerprint original water package."));
    const FString OriginalSha=SolarHash(OriginalPackage);
    if(OriginalSha!=OriginalRecord->GetStringField(TEXT("sha256")))
        return Finish(false,TEXT("Original water package changed before fresh diagnostic."));
    FreshProof->SetStringField(TEXT("original_material"),OriginalWater->GetPathName());
    FreshProof->SetStringField(TEXT("original_package_file"),OriginalRelative);
    FreshProof->SetStringField(TEXT("original_package_sha256"),OriginalSha);
    FreshProof->SetStringField(TEXT("original_state_guid"),OriginalState.ToString(EGuidFormats::Digits));
    FreshProof->SetStringField(TEXT("debug_root"),GShaderCompilingManager->GetAbsoluteShaderDebugInfoDirectory());
    FreshProof->SetNumberField(TEXT("jobs_before"),GShaderCompilingManager->GetNumRemainingJobs());
    if(const auto* JobDDC=IConsoleManager::Get().FindConsoleVariable(TEXT("r.ShaderCompiler.JobCacheDDC")))FreshProof->SetNumberField(TEXT("actual_job_cache_ddc"),JobDDC->GetInt());
    FString ProfileCache;
    if(FParse::Value(FCommandLine::Get(),TEXT("TTFogSolarShaderCache="),ProfileCache)) {
        if(FPaths::IsRelative(ProfileCache))ProfileCache=FPaths::ProjectDir()/ProfileCache;
        TArray<uint8> ProfileBytes;
        if(!FFileHelper::LoadFileToArray(ProfileBytes,*(ProfileCache/TEXT("manifest.json")))||ProfileBytes.Num()>4*1024*1024)
            return Finish(false,TEXT("Cannot fingerprint fresh diagnostic shader profile."));
        FreshProof->SetStringField(TEXT("profile_manifest_sha256"),SolarHash(ProfileBytes));
    } else FreshProof->SetStringField(TEXT("profile_manifest_sha256"),TEXT("inactive"));
    const FString FreshName=TEXT("TruthFogSolarFreshWater_")+FGuid::NewGuid().ToString(EGuidFormats::Digits);
    FreshWaterDiagnostic.Reset(DuplicateObject<UMaterial>(OriginalWater,GetTransientPackage(),FName(*FreshName)));
    UMaterial* FreshWater=FreshWaterDiagnostic.Get();
    if(!FreshWater)return Finish(false,TEXT("Cannot duplicate transient fresh water diagnostic."));
    FreshWater->SetFlags(RF_Transient);FreshWater->ClearFlags(RF_Public|RF_Standalone);
    FreshProof->SetStringField(TEXT("transient_material"),FreshWater->GetPathName());
    FreshProof->SetStringField(TEXT("transient_state_before_edit"),FreshWater->StateId.ToString(EGuidFormats::Digits));
    bool FreshCompiled=false,Restored=false;
    {
        // PostEditChange publicly reaches the PRIVATE regenerate-ID path
        // (Material.cpp5417); ForceRecompile alone preserves cached identity.
        FSolarProbeCvar DumpWater(TEXT("r.DumpShaderDebugInfo"),1);
        FSolarProbeCvar ShortNames(TEXT("r.DumpShaderDebugShortNames"),1);
        if(!DumpWater.Active()||!ShortNames.Active()) {
            DumpWater.Restore();ShortNames.Restore();
            return Finish(false,TEXT("Cannot scope fresh-water compiler diagnostics."));
        }
        {
            FMaterialUpdateContext Update;
            Update.AddMaterial(FreshWater);
            FreshWater->PostEditChange();
            FreshProof->SetStringField(TEXT("transient_state_after_edit"),FreshWater->StateId.ToString(EGuidFormats::Digits));
            FreshWater->ForceRecompileForRendering(EMaterialShaderPrecompileMode::Synchronous);
            FreshWater->EnsureIsComplete();
            auto* FreshResource=FreshWater->GetMaterialResource(GMaxRHIShaderPlatform);
            if(FreshResource) {
                FreshResource->FinishCompilation();
                FreshProof->SetStringField(TEXT("debug_group"),FreshResource->GetDebugGroupName());
                FreshProof->SetNumberField(TEXT("compile_error_count"),FreshResource->GetCompileErrors().Num());
                FreshCompiled=FreshResource->GetCompileErrors().IsEmpty()&&FreshWater->IsComplete();
            }
        }
        DumpWater.Restore();ShortNames.Restore();Restored=DumpWater.Matches()&&ShortNames.Matches();
    }
    FlushRenderingCommands();
    FreshProof->SetBoolField(TEXT("compiler_cvars_restored"),Restored);
    FreshProof->SetNumberField(TEXT("jobs_after"),GShaderCompilingManager->GetNumRemainingJobs());
    FreshProof->SetStringField(TEXT("transient_state_after_compile"),FreshWater->StateId.ToString(EGuidFormats::Digits));
    const bool IdentityChanged=FreshWater->StateId!=OriginalState;
    FreshProof->SetBoolField(TEXT("unique_material_identity"),IdentityChanged);
    TArray<uint8> OriginalAfter;
    const bool OriginalUnchanged=OriginalWater->StateId==OriginalState&&
        FFileHelper::LoadFileToArray(OriginalAfter,*(FPaths::ProjectDir()/OriginalRelative))&&SolarHash(OriginalAfter)==OriginalSha;
    FreshProof->SetBoolField(TEXT("original_asset_unchanged"),OriginalUnchanged);
    const bool Complete=FreshCompiled&&IdentityChanged&&Restored&&OriginalUnchanged&&GShaderCompilingManager->GetNumRemainingJobs()==0;
    FreshProof->SetBoolField(TEXT("complete"),Complete);
    // Persist diagnostic identity/dump location before HDR cases can fail.
    FString FreshJson;
    if(!FJsonSerializer::Serialize(FreshProof,TJsonWriterFactory<>::Create(&FreshJson))||
        !FFileHelper::SaveStringToFile(FreshJson,*(Directory/TEXT("fresh_water_shader.json")),FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
        return Finish(false,TEXT("Cannot preserve fresh-water compilation identity."));
    if(!Complete)return Finish(false,TEXT("Fresh transient water shader compilation/restoration failed."));
    Materials[TEXT("water_receiver")]=FreshWater;
#else
    return Finish(false,TEXT("Fresh-water shader diagnostic requires an editor-capable host."));
#endif
}
