// Original MIT implementation; generated copied shaders retain Epic's license.
#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Misc/EngineVersion.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "HAL/PlatformProperties.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Dom/JsonObject.h"
#include "ShaderCore.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

namespace {
constexpr int64 MiB=1024*1024;
int32 ActiveProfile=0;
FAutoConsoleVariableRef ProfileCVar(TEXT("r.TruthFogSolar.Profile"),ActiveProfile,
    TEXT("Actual verified TruthFogSolar mapping:0 inactive,1 matched-scale local shader profile. Readonly."),ECVF_ReadOnly);

void Require(bool Condition,const FString& Reason) {
    if(!Condition)UE_LOG(LogTemp,Fatal,TEXT("TruthFogSolar profile rejected: %s"),*Reason);
}

FString Sha(const TArray<uint8>& Data) {
    uint8 Hash[SHA256_DIGEST_LENGTH];Require(SHA256(Data.GetData(),Data.Num(),Hash)!=nullptr,TEXT("SHA256 failure"));
    return BytesToHex(Hash,SHA256_DIGEST_LENGTH).ToLower();
}

bool ValidSha(const FString& Value) {
    if(Value.Len()!=64)return false;
    for(TCHAR C:Value)if(!((C>='0'&&C<='9')||(C>='a'&&C<='f')))return false;
    return true;
}

FString String(const TSharedPtr<FJsonObject>& Object,const TCHAR* Key) {
    FString Value;Require(Object&&Object->TryGetStringField(Key,Value),FString(TEXT("Missing string: "))+Key);return Value;
}

TSharedPtr<FJsonObject> Object(const TSharedPtr<FJsonObject>& Parent,const TCHAR* Key) {
    const TSharedPtr<FJsonObject>* Value=nullptr;Require(Parent&&Parent->TryGetObjectField(Key,Value)&&Value&&Value->IsValid(),FString(TEXT("Missing object: "))+Key);
    return *Value;
}

double Number(const TSharedPtr<FJsonObject>& Value,const TCHAR* Key) {
    double Result=0;Require(Value&&Value->TryGetNumberField(Key,Result)&&FMath::IsFinite(Result),FString(TEXT("Missing finite number: "))+Key);return Result;
}

TArray<uint8> Read(const FString& File,int64 Limit) {
    const int64 Size=IFileManager::Get().FileSize(*File);Require(Size>=0&&Size<=Limit,FString(TEXT("Missing/oversized file: "))+File);
    TArray<uint8> Bytes;Require(FFileHelper::LoadFileToArray(Bytes,*File)&&Bytes.Num()==Size,FString(TEXT("Could not read complete file: "))+File);return Bytes;
}

TSharedPtr<FJsonObject> Json(const TArray<uint8>& Data) {
    FString Text;FFileHelper::BufferToString(Text,Data.GetData(),Data.Num());
    TSharedPtr<FJsonObject> Value;Require(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Value)&&Value.IsValid(),TEXT("Invalid profile JSON"));return Value;
}

FString SafeRelative(const FString& Relative) {
    Require(!Relative.IsEmpty()&&!Relative.StartsWith(TEXT("/"))&&!Relative.Contains(TEXT("\\"))&&!Relative.Contains(TEXT(":")),TEXT("Invalid relative shader path"));
    TArray<FString> Parts;Relative.ParseIntoArray(Parts,TEXT("/"),false);
    for(const FString& Part:Parts)Require(!Part.IsEmpty()&&Part!=TEXT(".")&&Part!=TEXT(".."),TEXT("Shader traversal rejected"));
    return Relative;
}

void ValidateRecord(const FString& Root,const FString& Relative,const TSharedPtr<FJsonObject>& Record,int64& Aggregate) {
    const double Requested=Number(Record,TEXT("bytes"));Require(Requested>=0&&Requested<=4*MiB&&FMath::FloorToDouble(Requested)==Requested,TEXT("Invalid shader byte count"));
    const FString Expected=String(Record,TEXT("sha256"));Require(ValidSha(Expected),TEXT("Invalid shader SHA256"));
    const auto Bytes=Read(FPaths::Combine(Root,SafeRelative(Relative)),4*MiB);
    Aggregate+=Bytes.Num();Require(Aggregate<=64*MiB&&Bytes.Num()==Requested&&Sha(Bytes)==Expected,FString(TEXT("Shader hash/size mismatch: "))+Relative);
}

void ValidateTree(const FString& Root,const TSharedPtr<FJsonObject>& Records) {
    Require(Records&&Records->Values.Num()>0&&Records->Values.Num()<=8192,TEXT("Invalid shader tree size"));
    int64 Aggregate=0;
    for(const auto& Pair:Records->Values) {
        Require(Pair.Value.IsValid()&&Pair.Value->Type==EJson::Object,TEXT("Invalid shader record"));
        ValidateRecord(Root,FString(*Pair.Key),Pair.Value->AsObject(),Aggregate);
    }
    TArray<FString> Files;IFileManager::Get().FindFilesRecursive(Files,*Root,TEXT("*"),true,false);
    Require(Files.Num()==Records->Values.Num(),TEXT("Shader tree has missing or unmanifested files"));
    FString Prefix=FPaths::ConvertRelativePathToFull(Root);FPaths::NormalizeDirectoryName(Prefix);Prefix+=TEXT("/");
    for(FString File:Files) {
        File=FPaths::ConvertRelativePathToFull(File);FPaths::NormalizeFilename(File);
        Require(File.StartsWith(Prefix)&&Records->HasField(File.RightChop(Prefix.Len())),TEXT("Unmanifested shader path"));
    }
}
}

class FTruthFogSolarModule:public IModuleInterface {
    void StartupModule() override {
        ActiveProfile=0;
        FString Requested;
        if(!FParse::Value(FCommandLine::Get(),TEXT("TTFogSolarShaderCache="),Requested)) {
            Require(!FString(FCommandLine::Get()).Contains(TEXT("-TTFogSolarShaderCache")),TEXT("Malformed opt-in cache argument"));
            return;
        }
        Require(!Requested.IsEmpty()&&!FPlatformProperties::RequiresCookedData(),TEXT("Opt-in requires nonempty cache and an uncooked shader-compiling host"));
        FString Cache=FPaths::IsRelative(Requested)?FPaths::Combine(FPaths::ProjectDir(),Requested):Requested;
        Cache=FPaths::ConvertRelativePathToFull(Cache);FPaths::NormalizeDirectoryName(Cache);
        Require(FPaths::IsUnderDirectory(Cache,FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir())),TEXT("Cache must remain under this project's Saved directory"));
        Require(!AllShaderSourceDirectoryMappings().Contains(TEXT("/Engine/Private"))&&!AllShaderSourceDirectoryMappings().Contains(TEXT("/Plugin/TruthFogSolar")),TEXT("Conflicting shader mapping already registered"));
        const FString ManifestFile=FPaths::Combine(Cache,TEXT("manifest.json"));const auto ManifestBytes=Read(ManifestFile,4*MiB);
        const auto Manifest=Json(ManifestBytes);
        Require(String(Manifest,TEXT("version"))==TEXT("truthtracks_local_fog_solar_shader_mirror_v1"),TEXT("Unknown cache profile"));
        bool Generated=false,Mapped=true,Activated=true;
        Require(Manifest->TryGetBoolField(TEXT("generation_passed"),Generated)&&Generated&&Manifest->TryGetBoolField(TEXT("mapped"),Mapped)&&!Mapped&&
            Manifest->TryGetBoolField(TEXT("activated"),Activated)&&!Activated,TEXT("Manifest must describe an unactivated generated profile"));
        const auto Build=Object(Manifest,TEXT("engine_build"));const auto& Running=FEngineVersion::Current();
        Require(Number(Build,TEXT("MajorVersion"))==5&&Number(Build,TEXT("MinorVersion"))==8&&Number(Build,TEXT("PatchVersion"))==3&&Number(Build,TEXT("Changelist"))==58210709&&
            Running.GetMajor()==5&&Running.GetMinor()==8&&Running.GetPatch()==3&&Running.GetChangelist()==58210709,TEXT("Unreviewed installed/running engine version"));
        const FString InstalledPrivate=FPaths::ConvertRelativePathToFull(FPaths::Combine(FPaths::EngineDir(),TEXT("Shaders/Private")));
        const FString Mirror=FPaths::Combine(Cache,TEXT("Private"));
        Require(FPaths::IsSamePath(String(Manifest,TEXT("installed_private_directory")),InstalledPrivate)&&FPaths::IsSamePath(String(Manifest,TEXT("generated_private_directory")),Mirror),TEXT("Profile directory identity mismatch"));
        Require(Sha(Read(FPaths::Combine(FPaths::EngineDir(),TEXT("Build/Build.version")),MiB))==String(Manifest,TEXT("engine_build_sha256")),TEXT("Installed Build.version changed"));
        const auto Installed=Object(Manifest,TEXT("installed_files"));const auto GeneratedFiles=Object(Manifest,TEXT("generated_files"));
        Require(GeneratedFiles->Values.Num()==Installed->Values.Num()+1,TEXT("Generated tree must add exactly one original helper"));
        ValidateTree(InstalledPrivate,Installed);ValidateTree(Mirror,GeneratedFiles);
        for(const auto& Pair:Installed->Values) {
            const bool Patched=Pair.Key==TEXT("ForwardLightingCommon.ush")||Pair.Key==TEXT("VolumetricFog.usf")||Pair.Key==TEXT("BasePassPixelShader.usf");
            const auto New=Object(GeneratedFiles,*Pair.Key);bool Changed=false,Helper=true;
            Require(New->TryGetBoolField(TEXT("changed_from_installed"),Changed)&&Changed==Patched&&New->TryGetBoolField(TEXT("original_mit_helper"),Helper)&&!Helper,TEXT("Unexpected patch classification"));
            if(!Patched)Require(String(New,TEXT("sha256"))==String(Pair.Value->AsObject(),TEXT("sha256")),TEXT("Unreviewed additional shader modification"));
        }
        Require(String(Object(Installed,TEXT("ForwardLightingCommon.ush")),TEXT("sha256"))==TEXT("9ae165e2faba7a5988e572caf9bdc5162231e7541f603b0ac40aadaf042c8a98")&&
            String(Object(Installed,TEXT("BasePassPixelShader.usf")),TEXT("sha256"))==TEXT("52f4a945608cad8ba0ebc90e414072c49474546041695ec0eae3ad7a23dc7448")&&
            String(Object(Installed,TEXT("VolumetricFog.usf")),TEXT("sha256"))==TEXT("e81073e5f622d73a08af916789df0fabd992cfa9fb9407df585c449dedf2dda9"),TEXT("Reviewed patch bases differ"));
        Require(String(Object(GeneratedFiles,TEXT("ForwardLightingCommon.ush")),TEXT("sha256"))==TEXT("af448274e3ae92219eb41271ac88a3efa77c520f225268581e7dfbc5d714c84a")&&
            String(Object(GeneratedFiles,TEXT("BasePassPixelShader.usf")),TEXT("sha256"))==TEXT("283745007d8dae1faee1f1e9440858cd0c0ff9cce00e6c5c6b6e3e6321a51f49")&&
            String(Object(GeneratedFiles,TEXT("VolumetricFog.usf")),TEXT("sha256"))==TEXT("d91eaf99ebddaa3f8da06fc1a7b5868a2c4cf89e800d0357ff4b024d8a32fd13"),TEXT("Reviewed generated patches differ"));
        const auto Plugin=IPluginManager::Get().FindPlugin(TEXT("TruthFogSolar"));Require(Plugin.IsValid(),TEXT("Plugin identity missing"));
        const FString ShaderDirectory=FPaths::Combine(Plugin->GetBaseDir(),TEXT("Shaders"));const FString HelperSha=String(Manifest,TEXT("original_helper_sha256"));
        Require(HelperSha==TEXT("3415163dfa508018f30544acbdbbc23de383d029205ad51ba2b15e362edb42f1")&&String(Object(GeneratedFiles,TEXT("TruthFogSolar.ush")),TEXT("sha256"))==HelperSha&&
            Sha(Read(FPaths::Combine(ShaderDirectory,TEXT("TruthFogSolar.ush")),MiB))==HelperSha,TEXT("Original helper identity mismatch"));
        Require(Sha(Read(ManifestFile,4*MiB))==Sha(ManifestBytes),TEXT("Manifest changed while validating"));
        // Every check precedes either mapping. This module does not write files.
        AddShaderSourceDirectoryMapping(TEXT("/Plugin/TruthFogSolar"),ShaderDirectory);
        AddShaderSourceDirectoryMapping(TEXT("/Engine/Private"),Mirror);
        Require(AllShaderSourceDirectoryMappings().Contains(TEXT("/Engine/Private")),TEXT("Shader mapping was not accepted"));
        FlushShaderFileCache();
        auto* ActualProfile=IConsoleManager::Get().FindConsoleVariable(TEXT("r.TruthFogSolar.Profile"));
        Require(ActualProfile!=nullptr,TEXT("Profile console readback unavailable"));
        ActualProfile->Set(1,ECVF_SetByCode);
        Require(ActualProfile->GetInt()==1&&ActiveProfile==1,TEXT("Profile console value was not accepted"));
        UE_LOG(LogTemp,Display,TEXT("TruthFogSolar profile=1 manifest_sha256=%s cache=%s matched_extinction_scale=0.9609060278364028; radiometric acceptance pending"),*Sha(ManifestBytes),*Cache);
    }
};
IMPLEMENT_MODULE(FTruthFogSolarModule,TruthFogSolar)
