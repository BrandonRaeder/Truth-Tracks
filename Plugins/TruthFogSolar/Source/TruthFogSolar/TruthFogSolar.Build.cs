// Original MIT implementation. Unreal Engine remains an external dependency.
using UnrealBuildTool;

public class TruthFogSolar : ModuleRules {
    public TruthFogSolar(ReadOnlyTargetRules Target) : base(Target) {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new string[] { "Core", "Json", "Projects", "RenderCore" });
        AddEngineThirdPartyPrivateStaticDependencies(Target, "OpenSSL");
    }
}
