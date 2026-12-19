using UnrealBuildTool;
public class TruthAstronomy : ModuleRules {
    public TruthAstronomy(ReadOnlyTargetRules Target) : base(Target) {
        PCHUsage = PCHUsageMode.NoPCHs;
        bUseUnity = false;
        PrivateDependencyModuleNames.Add("Core");
    }
}
