using UnrealBuildTool;
public class TruthTracks : ModuleRules {
    public TruthTracks(ReadOnlyTargetRules Target) : base(Target) {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        bUseUnity = false; // Several files share anonymous helper names (e.g. Sha); unity grouping must not merge them.
        PublicIncludePaths.Add(ModuleDirectory);
        AddEngineThirdPartyPrivateStaticDependencies(Target, "OpenSSL");
        PrivateDependencyModuleNames.Add("TruthAstronomy");
        PrivateDependencyModuleNames.Add("Landscape");
        PrivateDependencyModuleNames.Add("Water");
        PrivateDependencyModuleNames.Add("ImageCore");
        PrivateDependencyModuleNames.Add("RHI");
        PrivateDependencyModuleNames.Add("DynamicWind");
        // Optional plugins: Plugins/TruthDynamicWind (Epic-derived source, not part of the MIT release) and Cesium for Unreal
        // (demo-only Google 3D Tiles comparison). Without them the project builds; native skeletal tree wind / the comparison are off.
        string Plugins = System.IO.Path.Combine(ModuleDirectory, "..", "..", "Plugins");
        bool bWind = System.IO.Directory.Exists(System.IO.Path.Combine(Plugins, "TruthDynamicWind"));
        bool bCesium = System.IO.Directory.Exists(System.IO.Path.Combine(Plugins, "CesiumForUnreal"))
            || System.IO.Directory.Exists(System.IO.Path.Combine(EngineDirectory, "Plugins", "Marketplace", "CesiumForUnreal"));
        if (bWind) PrivateDependencyModuleNames.Add("TruthDynamicWind");
        if (bCesium) PrivateDependencyModuleNames.Add("CesiumRuntime"); // demo-only Google 3D Tiles comparison (TruthGoogleTiles.cpp)
        PublicDefinitions.Add("TT_WITH_TRUTH_DYNAMIC_WIND=" + (bWind ? "1" : "0"));
        PublicDefinitions.Add("TT_WITH_CESIUM=" + (bCesium ? "1" : "0"));
        PrivateDependencyModuleNames.Add("TruthOcean");
        PrivateDependencyModuleNames.Add("TruthAtmosphere");
        PublicDependencyModuleNames.AddRange(new string[] {"MovieRenderPipelineCore", "MovieRenderPipelineRenderPasses", "LevelSequence", "MovieScene", "MovieSceneTracks"});
        PublicDependencyModuleNames.AddRange(new string[] {"Core", "CoreUObject", "Engine", "InputCore", "Json", "JsonUtilities", "HTTP", "ProceduralMeshComponent", "Slate", "SlateCore", "UMG", "ImageWrapper", "RenderCore", "CinematicCamera", "AccumulationDOF", "SunPosition"});
    }
}
