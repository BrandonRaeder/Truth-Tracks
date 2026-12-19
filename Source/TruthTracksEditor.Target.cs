using UnrealBuildTool;
public class TruthTracksEditorTarget : TargetRules {
    public TruthTracksEditorTarget(TargetInfo Target) : base(Target) {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.V7;
        IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_8;
        if (Target.Platform == UnrealTargetPlatform.Win64) {
            WindowsPlatform.Compiler = WindowsCompiler.VisualStudio2026;
            WindowsPlatform.CompilerVersion = "14.50.35717";
        }
        ExtraModuleNames.Add("TruthTracks");
        ExtraModuleNames.Add("TruthTracksEditorTools");
    }
}
