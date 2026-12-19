using UnrealBuildTool;
public class TruthTracksTarget : TargetRules {
    public TruthTracksTarget(TargetInfo Target) : base(Target) {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.V7;
        IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_8;
        if (Target.Platform == UnrealTargetPlatform.Win64) {
            WindowsPlatform.Compiler = WindowsCompiler.VisualStudio2026;
            WindowsPlatform.CompilerVersion = "14.50.35717";
        }
        ExtraModuleNames.Add("TruthTracks");
    }
}
