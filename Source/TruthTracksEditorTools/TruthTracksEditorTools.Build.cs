using UnrealBuildTool;
public class TruthTracksEditorTools : ModuleRules {
    public TruthTracksEditorTools(ReadOnlyTargetRules Target) : base(Target) {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] {"Core", "CoreUObject", "Engine", "Landscape", "UnrealEd", "Json", "Water"});
        PrivateDependencyModuleNames.AddRange(new string[] {"TruthTracks", "MeshDescription", "StaticMeshDescription", "AssetRegistry", "ImageCore", "TextureUtilitiesCommon", "RenderCore"});
    }
}
