// SPDX-License-Identifier: MIT
#include "Modules/ModuleManager.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "ShaderCore.h"

class FTruthAtmosphereModule : public IModuleInterface {
    void StartupModule() override {
        const auto Plugin=IPluginManager::Get().FindPlugin(TEXT("TruthAtmosphere"));
        check(Plugin);
        AddShaderSourceDirectoryMapping(TEXT("/Plugin/TruthAtmosphere"),FPaths::Combine(Plugin->GetBaseDir(),TEXT("Shaders")));
    }
};
IMPLEMENT_MODULE(FTruthAtmosphereModule,TruthAtmosphere)
