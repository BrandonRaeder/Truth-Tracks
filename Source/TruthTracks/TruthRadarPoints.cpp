// Radar scatterer layer (see TruthRadarPoints.h). Points file format: the radar prototype's dump_points.py.
#include "TruthRadarPoints.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/StaticMeshComponent.h"
#include "Camera/PlayerCameraManager.h"
#include "Camera/CameraActor.h"
#include "CollisionQueryParams.h"
#include "Engine/TextureRenderTarget2D.h"
#include "UObject/UObjectIterator.h"
#include "Dom/JsonObject.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "HAL/FileManager.h"
#include "InputCoreTypes.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/Colors/SColorBlock.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/SNullWidget.h"
#include "Widgets/Text/STextBlock.h"

namespace {
FString RadarPointsPath() { FString P; FParse::Value(FCommandLine::Get(), TEXT("TTRadarPoints="), P); return P; }
FString RadarRoot() {
    FString R; if (!FParse::Value(FCommandLine::Get(), TEXT("TTRadarRoot="), R)) R = FPaths::ProjectSavedDir() / TEXT("Runs/radar");
    return FPaths::ConvertRelativePathToFull(R);
}
FString PointsFor(const FString& ScenePath) { return RadarRoot() / TEXT("results/points") / (FPaths::GetBaseFilename(ScenePath) + TEXT(".ttrp")); }
constexpr int32 NumKinds = 9, KindLevels = 4, HeatBins = 14;   // heat bins: 5 dB each over the file's -40..+30 dB
const FLinearColor KindColours[NumKinds] = {{.30f,.80f,.90f}, {1.f,.55f,.10f}, {1.f,.10f,.10f}, {.50f,.50f,.50f}, {.90f,.20f,.90f},
                                            {1.f,.95f,.10f}, {.35f,.45f,1.f}, {.70f,1.f,.95f}, {.55f,.75f,1.f}};
const float KindSizeM[NumKinds] = {.20f, .20f, .60f, .50f, .25f, .50f, .40f, .30f, .30f};
const TCHAR* KindNames[NumKinds] = {TEXT("ground / water surface"), TEXT("wall"), TEXT("wall-ground corner"), TEXT("outer ring"),
                                    TEXT("crane / steel lattice"), TEXT("hard point"), TEXT("facade grid"),
                                    TEXT("water double bounce"), TEXT("water triple bounce")};
FLinearColor Ramp(float T) {  // dark violet -> blue -> green -> yellow -> red (perceptual-ish, like turbo)
    static const FLinearColor S[] = {{.19f,.07f,.23f}, {.27f,.51f,.99f}, {.10f,.90f,.70f}, {.64f,.99f,.24f}, {.98f,.73f,.22f}, {.90f,.27f,.04f}, {.60f,.03f,.01f}};
    const float X = FMath::Clamp(T, 0.f, 1.f) * 6.f; const int32 I = FMath::Min(5, int32(X));
    return FLinearColor::LerpUsingHSV(S[I], S[I + 1], X - I);
}
TSharedPtr<FJsonObject> ParseJson(const FString& Text) {
    TSharedPtr<FJsonObject> O; TSharedRef<TJsonReader<>> R = TJsonReaderFactory<>::Create(Text);
    return FJsonSerializer::Deserialize(R, O) ? O : nullptr;
}
// A short window of scene JSON text starting at the first occurrence of Key, searched over the whole file (large scenes
// put small top-level fields such as "origin" and "radius_m" anywhere, often far past the first megabyte); empty if absent.
FString SceneField(const FString& ScenePath, const ANSICHAR* Key, int32 Window) {
    TArray<uint8> Buf;
    if (!FFileHelper::LoadFileToArray(Buf, *ScenePath)) return FString();
    const int32 KL = FCStringAnsi::Strlen(Key);
    for (int32 I = 0; I + KL <= Buf.Num(); ++I)
        if (Buf[I] == uint8(Key[0]) && FMemory::Memcmp(Buf.GetData() + I, Key, KL) == 0)
            return FString(FUTF8ToTCHAR(reinterpret_cast<const ANSICHAR*>(Buf.GetData() + I), FMath::Min(Window, Buf.Num() - I)));
    return FString();
}
// Scene origin: "origin" is a flat object.
bool SceneOrigin(const FString& ScenePath, double& Lat, double& Lon) {
    const FString Head = SceneField(ScenePath, "\"origin\"", 4096);
    if (Head.IsEmpty()) return false;
    const int32 A = Head.Find(TEXT("{")), B = A < 0 ? -1 : Head.Find(TEXT("}"), ESearchCase::CaseSensitive, ESearchDir::FromStart, A);
    const TSharedPtr<FJsonObject> O = B > A ? ParseJson(Head.Mid(A, B - A + 1)) : nullptr;
    return O && O->TryGetNumberField(TEXT("latitude"), Lat) && O->TryGetNumberField(TEXT("longitude"), Lon);
}
// Scene radius (m); 600 if absent.
double SceneRadius(const FString& ScenePath) {
    const FString Head = SceneField(ScenePath, "\"radius_m\"", 64);
    const int32 C = Head.Find(TEXT(":"));
    return C < 0 ? 600 : FMath::Clamp(FCString::Atod(*Head.Mid(C + 1, 32)), 100.0, 1200.0);
}
// Capture groups for the Unreal-scene pack, from class / owner / component / mesh / material names and tags.
// -1 = not part of the scene surface (sky, clouds, fog, helpers). Keyword order decides ties.
const TCHAR* GroupNames[] = {TEXT("terrain"), TEXT("building"), TEXT("vegetation"), TEXT("water"), TEXT("road"), TEXT("vehicle"), TEXT("structure"), TEXT("other")};
constexpr int32 NumGroups = 8;
int32 ClassifyComponent(const UPrimitiveComponent* C, FString& Key) {
    Key = C->GetClass()->GetName() + TEXT(" ") + C->GetName();
    if (const AActor* O = C->GetOwner()) Key += TEXT(" ") + O->GetClass()->GetName() + TEXT(" ") + O->GetName();
    if (const UStaticMeshComponent* M = Cast<UStaticMeshComponent>(C)) if (M->GetStaticMesh()) Key += TEXT(" ") + M->GetStaticMesh()->GetName();
    if (const UMaterialInterface* Mat = C->GetMaterial(0)) Key += TEXT(" ") + Mat->GetName();
    for (const FName& T : C->ComponentTags) Key += TEXT(" ") + T.ToString();
    for (const FName& T : C->ComponentTags) {   // Truth Tracks semantic labels decide when present
        const FString Tag = T.ToString().ToLower();
        if (!Tag.StartsWith(TEXT("tt_label:"))) continue;
        const FString V = Tag.Mid(9);
        if (V == TEXT("terrain")) return 0;
        if (V.Contains(TEXT("road")) || V == TEXT("paved_area") || V.Contains(TEXT("runway")) || V.Contains(TEXT("taxiway")) || V.Contains(TEXT("footway"))) return 4;
        if (V == TEXT("car") || V == TEXT("van") || V == TEXT("truck") || V == TEXT("bus") || V == TEXT("boat") || V == TEXT("ship") || V == TEXT("train") ||
            V == TEXT("rider") || V == TEXT("bicycle") || V == TEXT("motorcycle") || V == TEXT("aircraft") || V == TEXT("trailer")) return 5;
        if (V.Contains(TEXT("crane")) || V == TEXT("shipping_container")) return 6;   // port v1 cranes / containers: steel structure
        if (V.Contains(TEXT("pole")) || V.Contains(TEXT("wire")) || V.Contains(TEXT("light")) || V.Contains(TEXT("signal")) || V.Contains(TEXT("barrier")) || V.Contains(TEXT("guard_rail"))) return 6;
        if (V.Contains(TEXT("building")) || V.Contains(TEXT("roof")) || V.Contains(TEXT("facade"))) return 1;
        if (V.Contains(TEXT("tree")) || V.Contains(TEXT("vegetation")) || V.Contains(TEXT("shrub")) || V.Contains(TEXT("grass"))) return 2;
        if (V.Contains(TEXT("water"))) return 3;
    }
    const FString L = Key.ToLower().Replace(TEXT("street"), TEXT("strt"));   // "street" must not read as "tree"
    auto Any = [&L](std::initializer_list<const TCHAR*> W) { for (const TCHAR* X : W) if (L.Contains(X)) return true; return false; };
    if (Any({TEXT("sky"), TEXT("cloud"), TEXT("atmospher"), TEXT("fog"), TEXT("moon"), TEXT("starfield"), TEXT("postprocess"), TEXT("billboard"),
             TEXT("arrowcomponent"), TEXT("radarpoints"), TEXT("decal"), TEXT("camera"), TEXT("sunposition")})) return -1;
    if (Any({TEXT("water"), TEXT("lake"), TEXT("ocean"), TEXT("sea_"), TEXT("river"), TEXT("stream"), TEXT("wave"), TEXT("tide")})) return 3;
    if (Any({TEXT("vehicle"), TEXT("car_"), TEXT("truck"), TEXT("bus_"), TEXT("aircraft"), TEXT("airplane"), TEXT("ship"), TEXT("boat"), TEXT("vessel"),
             TEXT("train"), TEXT("rider"), TEXT("bicycle"), TEXT("fleet"), TEXT("traffic"), TEXT("number_plate"), TEXT("landing_gear")})) return 5;
    if (Any({TEXT("outcrop"), TEXT("rock"), TEXT("boulder"), TEXT("cliff")})) return 0;
    if (Any({TEXT("tree"), TEXT("canopy"), TEXT("conifer"), TEXT("foliage"), TEXT("grass"), TEXT("shrub"), TEXT("bush"), TEXT("leaf"), TEXT("leaves"),
             TEXT("veg"), TEXT("wetland"), TEXT("moss"), TEXT("fern"), TEXT("forest"), TEXT("palm"), TEXT("understory"), TEXT("deadwood"), TEXT("hedge"),
             TEXT("fir"), TEXT("pine"), TEXT("spruce"), TEXT("birch"), TEXT("oak"), TEXT("maple"), TEXT("aspen"), TEXT("cedar"), TEXT("larch"),
             TEXT("willow"), TEXT("poplar"), TEXT("juniper"), TEXT("cypress"), TEXT("hemlock"), TEXT("alder"), TEXT("sapling"), TEXT("bark"),
             TEXT("branch"), TEXT("trunk"), TEXT("deciduous"), TEXT("broadleaf")})) return 2;
    if (Any({TEXT("building"), TEXT("facade"), TEXT("roof"), TEXT("house"), TEXT("massing"), TEXT("wall"), TEXT("sm_fac_"), TEXT("m_fac_"),
             TEXT("door"), TEXT("window"), TEXT("chimney"), TEXT("parapet"), TEXT("balcony")})) return 1;
    if (Any({TEXT("road"), TEXT("lane"), TEXT("paved"), TEXT("pavement"), TEXT("footway"), TEXT("sidewalk"), TEXT("aeroway"), TEXT("runway"),
             TEXT("taxiway"), TEXT("parking"), TEXT("trail")})) return 4;
    if (Any({TEXT("industrial"), TEXT("crane"), TEXT("pole"), TEXT("wire"), TEXT("light"), TEXT("signal"), TEXT("barrier"), TEXT("bridge"),
             TEXT("fence"), TEXT("utility"), TEXT("tower"), TEXT("container")})) return 6;
    if (Any({TEXT("terrain"), TEXT("ground"), TEXT("landscape"), TEXT("context"), TEXT("elevation"), TEXT("collar"), TEXT("beach"), TEXT("shore")})) return 0;
    return 7;
}
// Same local frame as the radar tools (tools/radar/export_scene_pack_v3.py local_from_lonlat).
void LocalMetres(double Lat, double Lon, double Lat0, double Lon0, double& E, double& N) {
    const double A = 6378137.0, E2 = 6.69437999014e-3, S = FMath::Sin(FMath::DegreesToRadians(Lat0));
    const double Rn = A / FMath::Sqrt(1 - E2 * S * S), Rm = A * (1 - E2) / FMath::Pow(1 - E2 * S * S, 1.5);
    E = FMath::DegreesToRadians(Lon - Lon0) * Rn * FMath::Cos(FMath::DegreesToRadians(Lat0)); N = FMath::DegreesToRadians(Lat - Lat0) * Rm;
}
}

void UTruthRadarPointsSubsystem::OnWorldBeginPlay(UWorld& InWorld) {
    Super::OnWorldBeginPlay(InWorld);
    const FString P = RadarPointsPath();
    if (InWorld.IsGameWorld() && !P.IsEmpty()) Show(P);   // explicit file: not tied to a scene
}

FString UTruthRadarPointsSubsystem::FindPack(const FString& ScenePath) {
    static TMap<FString, double> CheckedAt;   // re-scan "none" answers every 15 s (a pack may finish building)
    if (const FString* Hit = PackCache.Find(ScenePath)) if (!Hit->IsEmpty() || FPlatformTime::Seconds() - CheckedAt.FindRef(ScenePath) < 15) return *Hit;
    CheckedAt.Add(ScenePath, FPlatformTime::Seconds());
    FString Best; double BestD = 1e30, Lat, Lon;
    if (SceneOrigin(ScenePath, Lat, Lon)) {
        TArray<FString> Dirs; const FString Root = RadarRoot();
        for (const TCHAR* Base : {TEXT("results/sites"), TEXT("results/simonly")})
            IFileManager::Get().IterateDirectory(*(Root / Base), [&](const TCHAR* D, bool bDir) { if (bDir) Dirs.Add(FString(D) / TEXT("scene")); return true; });
        IFileManager::Get().IterateDirectory(*(Root / TEXT("scenes")), [&](const TCHAR* D, bool bDir) { if (bDir) Dirs.Add(D); return true; });
        for (const FString& D : Dirs) {
            FString Text; if (!FFileHelper::LoadFileToString(Text, *(D / TEXT("scene.json")))) continue;
            const TSharedPtr<FJsonObject> J = ParseJson(Text); double PLat, PLon, X0, Y0, Res; const TArray<TSharedPtr<FJsonValue>>* Shape;
            if (!J || !J->TryGetNumberField(TEXT("origin_lat"), PLat) || !J->TryGetNumberField(TEXT("origin_lon"), PLon) || !J->TryGetNumberField(TEXT("x0"), X0) ||
                !J->TryGetNumberField(TEXT("y0"), Y0) || !J->TryGetNumberField(TEXT("res_m"), Res) || !J->TryGetArrayField(TEXT("shape"), Shape) || Shape->Num() < 2) continue;
            double E, N; LocalMetres(Lat, Lon, PLat, PLon, E, N);   // the scene origin in the pack frame
            const double H = (*Shape)[0]->AsNumber() * Res, W = (*Shape)[1]->AsNumber() * Res;
            if (E < X0 || E > X0 + W || N > Y0 || N < Y0 - H) continue;
            if (E * E + N * N < BestD) { BestD = E * E + N * N; Best = D; }
        }
    }
    PackCache.Add(ScenePath, Best);
    return Best;
}

void UTruthRadarPointsSubsystem::Toggle() {
    if (Computing()) return;
    if (bActive) { Hide(); Status.Reset(); GeometryText.Reset(); return; }
    ComputeFromCamera();
}

void UTruthRadarPointsSubsystem::Show(const FString& Path) {
    if (!Load(Path)) { Status = TEXT("Could not read the scatterer file."); return; }
    UWorld* W = GetWorld();
    if (!Holder && W) {
        Holder = W->SpawnActor<AActor>();
        USceneComponent* Root = NewObject<USceneComponent>(Holder, TEXT("RadarPointsRoot"));
        Holder->SetRootComponent(Root); Root->RegisterComponent();
    }
    bActive = true; bVisible = true;
    Rebuild(); SetPointsOnly(!FParse::Param(FCommandLine::Get(), TEXT("TTRadarShowScene"))); ShowHelp();   // points only by default (Y brings the scene back)
    Status = FString::Printf(TEXT("%d scatterers shown, scene hidden. Y shows the scene, T colours, R hides the points."), Points.Num());
}

void UTruthRadarPointsSubsystem::Hide() {
    for (UHierarchicalInstancedStaticMeshComponent* C : Bins) if (C) C->DestroyComponent();
    Bins.Reset(); Points.Empty();
    SetPointsOnly(false); RemoveLegend();
    bActive = false; ActiveScene.Reset();
}

bool UTruthRadarPointsSubsystem::Load(const FString& Path) {
    TArray<uint8> B;
    if (!FFileHelper::LoadFileToArray(B, *Path) || B.Num() < 20 || FMemory::Memcmp(B.GetData(), "TTRP", 4) != 0) {
        UE_LOG(LogTemp, Error, TEXT("TRUTHTRACKS_RADAR_POINTS_LOAD_FAILED %s"), *Path); return false;
    }
    uint32 Version, N; FMemory::Memcpy(&Version, &B[4], 4); FMemory::Memcpy(&N, &B[8], 4);
    FMemory::Memcpy(&LoDb, &B[12], 4); FMemory::Memcpy(&HiDb, &B[16], 4);
    if (Version != 1 || B.Num() != 20 + int64(N) * 16) { UE_LOG(LogTemp, Error, TEXT("TRUTHTRACKS_RADAR_POINTS_BAD_FILE %s"), *Path); return false; }
    Points.SetNumUninitialized(N);
    for (uint32 I = 0; I < N; ++I) {
        const uint8* R = &B[20 + int64(I) * 16];
        FMemory::Memcpy(&Points[I].P, R, 12); Points[I].Kind = FMath::Min<uint8>(R[12], NumKinds - 1); Points[I].Strength = R[13];
    }
    UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_RADAR_POINTS loaded=%u file=%s"), N, *Path);
    return true;
}

void UTruthRadarPointsSubsystem::Rebuild() {
    for (UHierarchicalInstancedStaticMeshComponent* C : Bins) if (C) C->DestroyComponent();
    Bins.Reset();
    UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
    UMaterialInterface* Mat = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
    if (!Cube || !Mat || !Holder) return;
    const int32 NB = ColourMode == 1 ? NumKinds * KindLevels : HeatBins;
    TArray<TArray<FTransform>> T; T.SetNum(NB);
    for (const FPoint& P : Points) {
        const float S = P.Strength / 255.f;
        const int32 Bin = ColourMode == 1 ? P.Kind * KindLevels + FMath::Min(KindLevels - 1, int32(S * KindLevels))
                                          : FMath::Min(HeatBins - 1, int32(S * HeatBins));
        T[Bin].Emplace(FQuat::Identity, FVector(P.P), FVector(KindSizeM[P.Kind]));  // engine cube is 1 m
    }
    for (int32 I = 0; I < NB; ++I) {
        if (T[I].IsEmpty()) continue;
        FLinearColor C = ColourMode == 1 ? KindColours[I / KindLevels] * (.35f + .25f * (I % KindLevels)) : Ramp((I + .5f) / HeatBins);
        UMaterialInstanceDynamic* MID = UMaterialInstanceDynamic::Create(Mat, Holder);
        MID->SetVectorParameterValue(TEXT("Color"), C);
        auto* H = NewObject<UHierarchicalInstancedStaticMeshComponent>(Holder);
        H->SetMobility(EComponentMobility::Movable); H->SetStaticMesh(Cube); H->SetMaterial(0, MID);
        H->SetCastShadow(false); H->SetCollisionEnabled(ECollisionEnabled::NoCollision); H->SetCanEverAffectNavigation(false);
        H->SetupAttachment(Holder->GetRootComponent()); H->RegisterComponent();
        H->AddInstances(T[I], false, true);
        H->SetVisibility(bVisible);
        Bins.Add(H);
    }
}

void UTruthRadarPointsSubsystem::RemoveLegend() {
    if (GEngine && GEngine->GameViewport && Legend.IsValid()) GEngine->GameViewport->RemoveViewportWidgetContent(Legend.ToSharedRef());
    Legend.Reset();
}

void UTruthRadarPointsSubsystem::ShowHelp() {
    // Legend panel (right edge): sigma0 heat-map scale or the type colours, plus the controls.
    const FSlateFontInfo Font = FCoreStyle::GetDefaultFontStyle("Regular", 10), Bold = FCoreStyle::GetDefaultFontStyle("Bold", 11);
    TSharedRef<SVerticalBox> Box = SNew(SVerticalBox);
    auto Row = [&](const FLinearColor& C, const FString& Label) {
        Box->AddSlot().AutoHeight().Padding(0, 1)[SNew(SHorizontalBox)
            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)[SNew(SColorBlock).Color(C).Size(FVector2D(26, 14))]
            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(6, 0, 0, 0)[SNew(STextBlock).Font(Font).Text(FText::FromString(Label))]];
    };
    auto Text = [&](const FString& T, const FSlateFontInfo& F, float Top) {
        Box->AddSlot().AutoHeight().Padding(0, Top, 0, 0)[SNew(STextBlock).Font(F).AutoWrapText(true).Text(FText::FromString(T))];
    };
    if (ColourMode == 0) {
        Text(TEXT("Truth Tracks Radar: sigma0 (dB)"), Bold, 0);
        Text(TEXT("X-band 9.8 GHz VV (Umbra), Unreal scene"), Font, 0);
        if (!GeometryText.IsEmpty()) Text(GeometryText, Font, 2);
        const float Step = (HiDb - LoDb) / HeatBins;
        for (int32 I = HeatBins - 1; I >= 0; --I)
            Row(Ramp((I + .5f) / HeatBins), FString::Printf(TEXT("%s%+.0f to %+.0f"), I == HeatBins - 1 ? TEXT(">= ") : I == 0 ? TEXT("<= ") : TEXT(""),
                                                              LoDb + I * Step, LoDb + (I + 1) * Step));
        Text(TEXT("Ground, walls: sigma0 in m2/m2, 1 m average.\nCorners, hard points, facades, crane lattice, water bounces: RCS in dBsm."), Font, 6);
    } else {
        Text(TEXT("Scatterer type"), Bold, 0);
        for (int32 K = 0; K < NumKinds; ++K) Row(KindColours[K] * .85f, KindNames[K]);
        Text(TEXT("Brighter = stronger return."), Font, 6);
    }
    Text(FString::Printf(TEXT("%d points%s\nY %s   T %s   R show/hide   U recompute from camera"), Points.Num(), bVisible ? TEXT("") : TEXT(" (hidden)"),
                         bPointsOnly ? TEXT("show scene") : TEXT("points only"), ColourMode == 0 ? TEXT("type colours") : TEXT("sigma0 heat map")), Font, 8);
    RemoveLegend();
    Legend = SNew(SBox).HAlign(HAlign_Right).VAlign(VAlign_Center).Padding(FMargin(0, 0, 16, 0))
        [SNew(SBorder).Padding(10).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(0, 0, 0, .6f))
            .ForegroundColor(FLinearColor::White)[SNew(SBox).WidthOverride(250)[Box]]];
    if (GEngine && GEngine->GameViewport) GEngine->GameViewport->AddViewportWidgetContent(Legend.ToSharedRef(), 50);
    UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_RADAR_POINTS points=%d visible=%d colour=%s points_only=%d"), Points.Num(), bVisible,
           ColourMode == 0 ? TEXT("sigma0") : TEXT("type"), bPointsOnly);
}

void UTruthRadarPointsSubsystem::Deinitialize() {
    RemoveLegend();
    if (Proc.IsValid()) { FPlatformProcess::CloseProc(Proc); Proc.Reset(); }   // let a running computation finish on its own
    Super::Deinitialize();
}

void UTruthRadarPointsSubsystem::Tick(float DeltaTime) {
    Super::Tick(DeltaTime);
    // Test hooks. -TTRadarPointsPress: press the button once a scene is loaded. -TTRadarTestCam: first move the view to
    // a fixed camera 110 m south-west of and 110 m above the scene centre, looking at it (same geometry in every scene).
    // -TTRadarFlipAfter=S: S seconds after the points appear, switch between scene-visible and points-only (two shots).
    static const bool bCamOnly = FParse::Param(FCommandLine::Get(), TEXT("TTRadarTestCamOnly"));   // test camera, no button press
    static bool bPressed = !FParse::Param(FCommandLine::Get(), TEXT("TTRadarPointsPress")) && !bCamOnly;
    static TWeakObjectPtr<AActor> TestCamActor;
    static double PressAt = 0;
    // The scene builds its terrain, buildings and vegetation over many frames after the path is set: wait until the
    // world's primitive count has been stable for 10 s and a centre ground trace hits (or 60 s without a hit, for
    // scenes without collision; at most 180 s) before moving the test camera or pressing.
    static bool bSettled = false;
    static double NextCheck = 0, StableSince = 0, FirstSeen = 0;
    static int32 LastCount = -1;
    if (!bPressed && !bSettled && ScenePathFn && !ScenePathFn().IsEmpty() && GetWorld() && FPlatformTime::Seconds() > NextCheck) {
        const double Now = FPlatformTime::Seconds();
        NextCheck = Now + 1;
        if (FirstSeen == 0) FirstSeen = Now;
        int32 Count = 0;
        for (TObjectIterator<UPrimitiveComponent> It; It; ++It) if (It->GetWorld() == GetWorld() && It->IsRegistered()) ++Count;
        FHitResult H; FCollisionQueryParams Q(SCENE_QUERY_STAT(TruthRadarSettle), true);
        const bool bHit = GetWorld()->LineTraceSingleByChannel(H, FVector(0, 0, 5e5), FVector(0, 0, -5e5), ECC_Visibility, Q);
        if (Count != LastCount) { LastCount = Count; StableSince = Now; }
        else if ((Now - StableSince > 10 && (bHit || Now - FirstSeen > 60)) || Now - FirstSeen > 180) {   // 180 s cap: scenes that keep spawning
            bSettled = true;
            UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_RADAR_SCENE_SETTLED components=%d ground_hit=%d after_s=%.0f"), Count, bHit ? 1 : 0, Now - FirstSeen);
        }
    }
    if (!bPressed && bSettled && ScenePathFn && !ScenePathFn().IsEmpty()) {
        APlayerController* TPC = GetWorld() ? GetWorld()->GetFirstPlayerController() : nullptr;
        if (PressAt == 0) {
            PressAt = FPlatformTime::Seconds() + 3;
            if (TPC && (FParse::Param(FCommandLine::Get(), TEXT("TTRadarTestCam")) || bCamOnly)) {
                FHitResult Hit; FCollisionQueryParams Q(SCENE_QUERY_STAT(TruthRadarTestCam), true);
                const double Gz = GetWorld()->LineTraceSingleByChannel(Hit, FVector(0, 0, 5e5), FVector(0, 0, -5e5), ECC_Visibility, Q) ? Hit.ImpactPoint.Z : 0;
                FVector Eye(-11000, 11000, Gz + 11000), Target(0, 0, Gz);   // 110 m west, 110 m south (UE +Y is south), 110 m up
                FString At; TArray<FString> V;   // -TTRadarTestCamAt=E,N,H,TE,TN: eye at E,N (m), H m above the ground there, looking at TE,TN
                if (FParse::Value(FCommandLine::Get(), TEXT("TTRadarTestCamAt="), At) && At.ParseIntoArray(V, TEXT(",")) == 5) {
                    auto GroundAt = [&](double E, double N) { FHitResult H2; return GetWorld()->LineTraceSingleByChannel(H2, FVector(E * 100, -N * 100, 5e5), FVector(E * 100, -N * 100, -5e5), ECC_Visibility, Q) ? H2.ImpactPoint.Z : Gz; };
                    const double E = FCString::Atod(*V[0]), N = FCString::Atod(*V[1]), TE = FCString::Atod(*V[3]), TN = FCString::Atod(*V[4]);
                    Eye = FVector(E * 100, -N * 100, GroundAt(E, N) + FCString::Atod(*V[2]) * 100); Target = FVector(TE * 100, -TN * 100, GroundAt(TE, TN));
                }
                ACameraActor* TestCam = GetWorld()->SpawnActor<ACameraActor>(Eye, (Target - Eye).Rotation());
                if (TestCam) { TPC->SetViewTarget(TestCam); TestCamActor = TestCam; }
            }
        } else if (FPlatformTime::Seconds() > PressAt) { bPressed = true; if (!bCamOnly) Toggle(); else UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_RADAR_TESTCAM ready")); }
    }
    if (TestCamActor.IsValid()) if (APlayerController* TPC = GetWorld()->GetFirstPlayerController()) if (TPC->GetViewTarget() != TestCamActor.Get()) TPC->SetViewTarget(TestCamActor.Get());
    static double FlipAfter = -1, FlipAt = 0;
    if (FlipAfter < 0) { FlipAfter = 0; FParse::Value(FCommandLine::Get(), TEXT("TTRadarFlipAfter="), FlipAfter); }
    if (FlipAfter > 0 && bActive && FlipAt == 0) FlipAt = FPlatformTime::Seconds() + FlipAfter;
    if (FlipAt > 0 && FPlatformTime::Seconds() > FlipAt) { FlipAt = -1; SetPointsOnly(!bPointsOnly); ShowHelp(); }
    if (Proc.IsValid() && !FPlatformProcess::IsProcRunning(Proc)) {
        int32 Code = -1; FPlatformProcess::GetProcReturnCode(Proc, &Code); FPlatformProcess::CloseProc(Proc); Proc.Reset();
        const FString Scene = ActiveScene;
        if (Code == 0 && FPaths::FileExists(PendingPoints) && ScenePathFn && ScenePathFn() == Scene) { Show(PendingPoints); if (bActive) ActiveScene = Scene; }
        else if (Code == 0) { ActiveScene.Reset(); Status = TEXT("Scatterers computed for a previous scene; press again for this one."); }
        else { ActiveScene.Reset(); Status = FString::Printf(TEXT("Scatterer computation failed (code %d). Log: %s"), Code, *PendingLog); }
        UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_RADAR_POINTS compute_done code=%d file=%s"), Code, *PendingPoints);
    }
    if (bActive && !ActiveScene.IsEmpty() && ScenePathFn && ScenePathFn() != ActiveScene) {
        Hide(); Status = TEXT("Scene changed: press the button again for this scene's scatterers.");
    }
    APlayerController* PC = GetWorld() ? GetWorld()->GetFirstPlayerController() : nullptr;
    if (!bActive || !Holder || !PC) return;
    if (PC->WasInputKeyJustPressed(EKeys::R)) { bVisible = !bVisible; for (UHierarchicalInstancedStaticMeshComponent* C : Bins) if (C) C->SetVisibility(bVisible); ShowHelp(); }
    if (PC->WasInputKeyJustPressed(EKeys::T)) { ColourMode = 1 - ColourMode; Rebuild(); ShowHelp(); }
    if (PC->WasInputKeyJustPressed(EKeys::Y)) { SetPointsOnly(!bPointsOnly); ShowHelp(); }
    if (PC->WasInputKeyJustPressed(EKeys::U) && !Computing()) { ComputeFromCamera(); ShowHelp(); }
    static double NextSweep = 0;   // points only: also hide actors spawned since (traffic, rebuilt tiles)
    if (bPointsOnly && FPlatformTime::Seconds() > NextSweep) {
        NextSweep = FPlatformTime::Seconds() + 2;
        for (TActorIterator<AActor> It(GetWorld()); It; ++It)
            if (*It != Holder && !PC->HiddenActors.Contains(*It)) { PC->HiddenActors.Add(*It); HiddenByUs.Add(*It); }
    }
}

void UTruthRadarPointsSubsystem::SetPointsOnly(bool bOn) {
    APlayerController* PC = GetWorld() ? GetWorld()->GetFirstPlayerController() : nullptr;
    if (PC) for (const TWeakObjectPtr<AActor>& A : HiddenByUs) if (A.IsValid()) PC->HiddenActors.Remove(A.Get());
    HiddenByUs.Reset();
    bPointsOnly = bOn && PC;
    if (!bPointsOnly) return;
    for (TActorIterator<AActor> It(GetWorld()); It; ++It)   // lights are not primitives, so lighting stays
        if (*It != Holder && !PC->HiddenActors.Contains(*It)) { PC->HiddenActors.Add(*It); HiddenByUs.Add(*It); }
}

TSharedRef<SWidget> UTruthRadarPointsSubsystem::BuildPanelControls(UWorld* World, TFunction<FString()> ScenePath) {
    UTruthRadarPointsSubsystem* Sub = World ? World->GetSubsystem<UTruthRadarPointsSubsystem>() : nullptr;
    if (!Sub) return SNullWidget::NullWidget;
    Sub->ScenePathFn = MoveTemp(ScenePath);
    TWeakObjectPtr<UTruthRadarPointsSubsystem> W(Sub);
    auto Blocked = [W]() -> FString {   // why the button is unavailable ("" = available)
        if (!W.IsValid()) return TEXT("Not available.");
        if (W->bActive) return FString();
        if (W->Computing()) return TEXT("Computing scatterers...");
        const FString Scene = W->ScenePathFn ? W->ScenePathFn() : FString();
        if (Scene.IsEmpty()) return TEXT("Load a scene first.");
        return FString();
    };
    return SNew(SVerticalBox)
        + SVerticalBox::Slot().AutoHeight()[SNew(SButton)
            .Text_Lambda([W]() { return FText::FromString(!W.IsValid() ? FString() : W->Computing() ? TEXT("Truth Tracks Radar scatterers: computing...")
                                                          : W->bActive ? TEXT("Truth Tracks Radar scatterers: on") : TEXT("Truth Tracks Radar scatterers (Umbra-like)")); })
            .IsEnabled_Lambda([W, Blocked]() { return W.IsValid() && !W->Computing() && Blocked().IsEmpty(); })
            .ToolTipText_Lambda([W, Blocked]() {
                const FString Why = Blocked();
                return FText::FromString(!Why.IsEmpty() ? Why : W.IsValid() && W->bActive ? FString(TEXT("Hide the radar scatterers."))
                    : FString(TEXT("Show every scatterer Truth Tracks Radar models for this Unreal scene, coloured by sigma zero (Umbra X-band VV). "
                                   "The radar geometry follows the camera: it looks the way the camera looks (grazing clamped to 10-80 deg). "
                                   "The scene is captured top-down the first time (a few seconds' pause), then the points take about a minute. "
                                   "Shows the points only (scene hidden). Keys while shown: Y show the scene too, T type colours, R show/hide points."))); })
            .OnClicked_Lambda([W]() { if (W.IsValid()) W->Toggle(); return FReply::Handled(); })]
        + SVerticalBox::Slot().AutoHeight().Padding(0, 2, 0, 0)[SNew(STextBlock).AutoWrapText(true).Font(FCoreStyle::GetDefaultFontStyle("Regular", 9))
            .Visibility_Lambda([W]() { return W.IsValid() && !W->Status.IsEmpty() ? EVisibility::Visible : EVisibility::Collapsed; })
            .Text_Lambda([W]() { return FText::FromString(W.IsValid() ? W->Status : FString()); })];
}

// ---- Unreal-scene capture -> rfecho scene pack (make_ue_points.py) -------------------------------------------------
// Tiled top-down orthographic captures at 0.5 m over the scene box (2 x scene radius), so view-distance culling of
// instanced foliage stays as near the camera as in the demo: scene depth of everything (first surface, DSM), scene
// depth of each component group alone (terrain only -> DTM; the topmost group per cell -> material class) and base
// colour (ground cover). Rasters are float32 heights in metres above the scene origin (NaN = nothing), row 0 north,
// column 0 west, cell centres on the same 0.5 m grid as the rfecho packs: E = -R + (c + .5) * .5, N = R - (r + .5) * .5.
bool UTruthRadarPointsSubsystem::CaptureScene(const FString& Dir, FString& Err) {
    UWorld* W = GetWorld();
    if (!W) { Err = TEXT("no world"); return false; }
    if (!Holder) {
        Holder = W->SpawnActor<AActor>();
        USceneComponent* Root = NewObject<USceneComponent>(Holder, TEXT("RadarPointsRoot"));
        Holder->SetRootComponent(Root); Root->RegisterComponent();
    }
    const FString Scene = ScenePathFn ? ScenePathFn() : FString();
    const double Res = 0.5, Half = SceneRadius(Scene), Tile = 200.0;
    const int32 N = FMath::RoundToInt(2 * Half / Res), TN = FMath::RoundToInt(Tile / Res), NT = FMath::DivideAndRoundUp(N, TN);
    TArray<TArray<TWeakObjectPtr<UPrimitiveComponent>>> Groups; Groups.SetNum(NumGroups);
    TArray<TWeakObjectPtr<UPrimitiveComponent>> Excluded;
    TMap<FString, int32> Inventory;
    double ZMax = -1e30;
    for (TObjectIterator<UPrimitiveComponent> It; It; ++It) {
        UPrimitiveComponent* C = *It;
        if (!IsValid(C) || C->GetWorld() != W || !C->IsRegistered() || C->GetOwner() == Holder) continue;
        FString Key; int32 G = ClassifyComponent(C, Key);
        const FBoxSphereBounds& B = C->Bounds;
        if (G >= 0 && B.BoxExtent.GetMax() > 2e6) G = -1;   // > 20 km across: sky domes and similar
        const bool bIn = FMath::Abs(B.Origin.X) < Half * 100 + B.BoxExtent.X && FMath::Abs(B.Origin.Y) < Half * 100 + B.BoxExtent.Y;
        if (G < 0) Excluded.Add(C);
        else { Groups[G].Add(C); if (bIn && C->IsVisible()) ZMax = FMath::Max(ZMax, B.Origin.Z + B.BoxExtent.Z); }
        if (bIn || G < 0) {
            const FString Owner = C->GetOwner() ? C->GetOwner()->GetClass()->GetName() : FString(TEXT("-"));
            FString Name = C->GetName(); int32 Cut = Name.Len();
            while (Cut > 0 && (FChar::IsDigit(Name[Cut - 1]) || Name[Cut - 1] == TCHAR('_'))) --Cut;
            Inventory.FindOrAdd(FString::Printf(TEXT("%s\t%s\t%s\t%s\t%s"), G < 0 ? TEXT("excluded") : GroupNames[G], *C->GetClass()->GetName(), *Owner,
                                                *Name.Left(Cut), *Key.Right(80).Replace(TEXT("\t"), TEXT(" "))))++;
        }
    }
    const double CamZ = FMath::Min(ZMax < -1e29 ? 0.0 : ZMax, 150000.0) + 5000.0;   // cm, above everything in the box (cap 1.5 km)
    UTextureRenderTarget2D* RT = NewObject<UTextureRenderTarget2D>(Holder);
    RT->RenderTargetFormat = RTF_RGBA32f; RT->InitAutoFormat(TN, TN); RT->UpdateResourceImmediate(true);
    USceneCaptureComponent2D* Cap = NewObject<USceneCaptureComponent2D>(Holder);
    Cap->SetupAttachment(Holder->GetRootComponent()); Cap->RegisterComponent();
    Cap->ProjectionType = ECameraProjectionMode::Orthographic; Cap->OrthoWidth = Tile * 100;
    Cap->bAutoCalculateOrthoPlanes = false; Cap->bUpdateOrthoPlanes = false;   // auto planes clipped everything (constant far-plane depth)
    Cap->bOverride_CustomNearClippingPlane = true; Cap->CustomNearClippingPlane = 1.f;
    Cap->bCaptureEveryFrame = false; Cap->bCaptureOnMovement = false; Cap->TextureTarget = RT; Cap->LODDistanceFactor = .01f;
    Cap->HiddenActors.Add(Holder);
    Cap->SetWorldRotation(FRotator(-90.f, -90.f, 0.f));   // looking straight down; image axes taken from the component below
    const FVector Right = Cap->GetRightVector(), Up = Cap->GetUpVector();
    const int64 NN = int64(N) * N;
    TArray<TArray<float>> H; H.SetNum(NumGroups + 1);
    for (TArray<float>& A : H) A.Init(NAN, NN);
    TArray<uint8> Rgb; Rgb.SetNumZeroed(NN * 3);
    auto Pass = [&](ESceneCaptureSource Src, int32 G, TFunctionRef<void(int64, const FLinearColor&)> Store) {
        Cap->CaptureSource = Src;
        Cap->ShowOnlyComponents.Reset(); Cap->HiddenComponents.Reset();
        if (G < 0) { Cap->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_RenderScenePrimitives; Cap->HiddenComponents = Excluded; }
        else { Cap->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList; Cap->ShowOnlyComponents = Groups[G]; }
        TArray<FLinearColor> Px;
        for (int32 TY = 0; TY < NT; ++TY) for (int32 TX = 0; TX < NT; ++TX) {
            const FVector Loc((-Half + (TX + .5) * Tile) * 100, -(Half - (TY + .5) * Tile) * 100, CamZ);
            Cap->SetWorldLocation(Loc); Cap->CaptureScene();
            RT->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Px);
            if (Px.Num() != TN * TN) continue;
            for (int32 I = 0; I < TN; ++I) for (int32 J = 0; J < TN; ++J) {
                const FVector P = Loc + Right * ((J + .5 - TN / 2.0) * Res * 100) + Up * ((TN / 2.0 - (I + .5)) * Res * 100);
                const int32 Col = FMath::FloorToInt32((P.X / 100 + Half) / Res), Row = FMath::FloorToInt32((Half + P.Y / 100) / Res);
                if (Col >= 0 && Col < N && Row >= 0 && Row < N) Store(int64(Row) * N + Col, Px[I * TN + J]);
            }
        }
    };
    auto DepthPass = [&](int32 G, int32 Slot) {
        Pass(SCS_SceneDepth, G, [&](int64 K, const FLinearColor& C) {
            const double Hm = (CamZ - C.R) / 100;
            if (C.R > 0 && C.R < 262000.f && Hm > -3000) H[Slot][K] = float(Hm); });   // 2^18 cm = far plane: nothing in this pixel
    };
    Pass(SCS_SceneDepth, -1, [](int64, const FLinearColor&) {});   // warm-up: streaming / LOD
    DepthPass(-1, NumGroups);
    for (int32 G = 0; G < NumGroups; ++G) if (Groups[G].Num()) DepthPass(G, G);
    Pass(SCS_BaseColor, -1, [&](int64 K, const FLinearColor& C) {
        const FColor S = C.ToFColor(true); Rgb[K * 3] = S.R; Rgb[K * 3 + 1] = S.G; Rgb[K * 3 + 2] = S.B; });
    Cap->DestroyComponent();
    // Validation: trace ~200 random columns and compare the hit height with the captured height of the hit
    // component's group (the group layer shows that geometry alone, so foliage without collision does not count).
    TMap<const UPrimitiveComponent*, int32> GroupOf;
    for (int32 G = 0; G < NumGroups; ++G) for (const TWeakObjectPtr<UPrimitiveComponent>& P : Groups[G]) if (P.IsValid()) GroupOf.Add(P.Get(), G);
    FRandomStream Rnd(12345);
    TArray<double> Errs; int32 Tried = 0;
    FCollisionQueryParams Q(SCENE_QUERY_STAT(TruthRadarCaptureCheck), true); Q.AddIgnoredActor(Holder);
    for (int32 K = 0; K < 2000 && Errs.Num() < 200; ++K) {
        const int32 Row = Rnd.RandRange(0, N - 1), Col = Rnd.RandRange(0, N - 1);
        const double E = -Half + (Col + .5) * Res, Nn = Half - (Row + .5) * Res;
        FHitResult Hit; ++Tried;
        if (!W->LineTraceSingleByChannel(Hit, FVector(E * 100, -Nn * 100, CamZ), FVector(E * 100, -Nn * 100, -300000.0), ECC_Visibility, Q)) continue;
        const int32* G = GroupOf.Find(Hit.GetComponent());
        if (!G) continue;
        const float Hg = H[*G][int64(Row) * N + Col];
        if (FMath::IsFinite(Hg)) Errs.Add(FMath::Abs(Hit.ImpactPoint.Z / 100 - Hg));
    }
    Errs.Sort();
    const double Med = Errs.Num() ? Errs[Errs.Num() / 2] : -1, P95 = Errs.Num() ? Errs[FMath::Min(Errs.Num() - 1, int32(Errs.Num() * .95))] : -1;
    double BSum = 0, BSq = 0; int64 BN = 0;
    for (int64 K = 0; K < NN; ++K) if (FMath::IsFinite(H[1][K]) && FMath::IsFinite(H[NumGroups][K]) && FMath::Abs(H[1][K] - H[NumGroups][K]) < .3f) {   /* cells whose top is a building */ BSum += H[NumGroups][K]; BSq += FMath::Square(H[NumGroups][K]); ++BN; }
    const double BStd = BN > 100 ? FMath::Sqrt(FMath::Max(0.0, BSq / BN - FMath::Square(BSum / BN))) : -1;
    const bool bInconclusive = Errs.Num() < 30;   // too few collision hits: make_ue_points.py checks the ground against the scene's terrain grid instead
    const bool bValid = !bInconclusive && Med < .5 && P95 < 2.0 && (BN < 100 || BStd > 1.0);
    const FString Validation = FString::Printf(TEXT("{\"traces\": %d, \"hits_compared\": %d, \"median_abs_err_m\": %.3f, \"p95_abs_err_m\": %.3f, ")
        TEXT("\"building_cells\": %lld, \"building_dsm_std_m\": %.2f, \"ok\": %s, \"inconclusive\": %s}"), Tried, Errs.Num(), Med, P95, BN, BStd, bValid ? TEXT("true") : TEXT("false"), bInconclusive ? TEXT("true") : TEXT("false"));
    UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_RADAR_CAPTURE_CHECK %s"), *Validation);
    IFileManager::Get().MakeDirectory(*Dir, true);
    auto Save = [&](const FString& Name, const TArray<float>& A) {
        return FFileHelper::SaveArrayToFile(TArrayView<const uint8>(reinterpret_cast<const uint8*>(A.GetData()), int64(A.Num()) * 4), *(Dir / Name)); };
    bool bOk = Save(TEXT("height_all.f32"), H[NumGroups]);
    for (int32 G = 0; G < NumGroups; ++G) bOk &= Save(FString::Printf(TEXT("height_%s.f32"), GroupNames[G]), H[G]);
    bOk &= FFileHelper::SaveArrayToFile(Rgb, *(Dir / TEXT("basecolor.rgb8")));
    TArray<FString> Lines; for (const auto& KV : Inventory) Lines.Add(FString::Printf(TEXT("%d\t%s"), KV.Value, *KV.Key));
    Lines.Sort([](const FString& A, const FString& B) { return A.Compare(B) < 0; });
    bOk &= FFileHelper::SaveStringArrayToFile(Lines, *(Dir / TEXT("components.tsv")));
    FString GroupCounts;
    for (int32 G = 0; G < NumGroups; ++G) GroupCounts += FString::Printf(TEXT("%s\"%s\": %d"), G ? TEXT(", ") : TEXT(""), GroupNames[G], Groups[G].Num());
    bOk &= FFileHelper::SaveStringToFile(FString::Printf(TEXT("{\"n\": %d, \"res_m\": %.3f, \"half_m\": %.3f, \"tile_m\": %.1f, \"cam_z_cm\": %.1f, \"scene\": \"%s\", ")
        TEXT("\"right\": [%.4f, %.4f, %.4f], \"up\": [%.4f, %.4f, %.4f], \"groups\": {%s}, \"excluded\": %d, ")
        TEXT("\"validation\": %s, \"frame\": \"heights m above the scene origin; row 0 north, col 0 west\"}"), N, Res, Half, Tile, CamZ, *Scene.Replace(TEXT("\\"), TEXT("/")),
        Right.X, Right.Y, Right.Z, Up.X, Up.Y, Up.Z, *GroupCounts, Excluded.Num(), *Validation), *(Dir / TEXT("meta.json")));
    if (!bOk) Err = TEXT("could not write ") + Dir;
    else if (!bValid && !bInconclusive) {
        bOk = false;
        Err = Errs.Num() < 30 ? FString::Printf(TEXT("validation inconclusive: only %d trace hits to compare"), Errs.Num())
                              : FString::Printf(TEXT("captured heights disagree with line traces (median %.2f m, 95%% %.2f m; building relief %.1f m)"), Med, P95, BStd);
        IFileManager::Get().Move(*(Dir / TEXT("meta_failed.json")), *(Dir / TEXT("meta.json")));   // never reused
    }
    UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_RADAR_CAPTURE n=%d half=%.0f tiles=%d cam_z=%.0f groups={%s} ok=%d dir=%s"), N, Half, NT * NT, CamZ, *GroupCounts, bOk, *Dir);
    return bOk;
}

// Radar geometry from the demo camera: aim = where the camera's forward ray hits the scene (else the scene centre);
// azimuth (from the scene towards the sensor) and grazing from camera minus aim; far field, grazing clamped 10..80.
bool UTruthRadarPointsSubsystem::CameraGeometry(double& LookAzDeg, double& GrazeDeg, bool& bClamped, FVector& Aim) const {
    UWorld* W = GetWorld();
    APlayerController* PC = W ? W->GetFirstPlayerController() : nullptr;
    if (!PC || !PC->PlayerCameraManager) return false;
    const FVector Cam = PC->PlayerCameraManager->GetCameraLocation(), Fwd = PC->PlayerCameraManager->GetCameraRotation().Vector();
    FCollisionQueryParams Q(SCENE_QUERY_STAT(TruthRadarAim), true);
    if (Holder) Q.AddIgnoredActor(Holder);
    FHitResult Hit;
    if (W->LineTraceSingleByChannel(Hit, Cam, Cam + Fwd * 5e6, ECC_Visibility, Q)) Aim = Hit.ImpactPoint;
    else Aim = W->LineTraceSingleByChannel(Hit, FVector(0, 0, 5e5), FVector(0, 0, -5e5), ECC_Visibility, Q) ? Hit.ImpactPoint : FVector::ZeroVector;
    const FVector D = Cam - Aim;
    const double E = D.X / 100, Nn = -D.Y / 100, U = D.Z / 100;
    LookAzDeg = FMath::Fmod(FMath::RadiansToDegrees(FMath::Atan2(E, Nn)) + 360.0, 360.0);
    const double G = FMath::RadiansToDegrees(FMath::Atan2(U, FMath::Sqrt(E * E + Nn * Nn)));
    GrazeDeg = FMath::Clamp(G, 10.0, 80.0); bClamped = GrazeDeg != G;
    return true;
}

void UTruthRadarPointsSubsystem::ComputeFromCamera() {
    if (Computing()) return;
    const FString Scene = ScenePathFn ? ScenePathFn() : FString();
    if (Scene.IsEmpty()) { Status = TEXT("Load a scene first."); return; }
    double Az, Gz; bool bClamp; FVector Aim;
    if (!CameraGeometry(Az, Gz, bClamp, Aim)) { Status = TEXT("No camera to take the radar geometry from."); return; }
    const FString Root = RadarRoot(), Name = FPaths::GetBaseFilename(Scene), Pack = Root / TEXT("results/ue_packs") / Name, CapDir = Pack / TEXT("capture");
    const FDateTime CapT = IFileManager::Get().GetTimeStamp(*(CapDir / TEXT("meta.json")));
    if (CapT == FDateTime::MinValue() || CapT < IFileManager::Get().GetTimeStamp(*Scene)) {
        FString Err;
        if (!CaptureScene(CapDir, Err)) { Status = TEXT("Scene capture failed: ") + Err; return; }
    }
    static const TCHAR* Dirs[] = {TEXT("north"), TEXT("north-east"), TEXT("east"), TEXT("south-east"), TEXT("south"), TEXT("south-west"), TEXT("west"), TEXT("north-west")};
    GeometryText = FString::Printf(TEXT("From camera: radar looks toward %03.0f deg (sensor to the %s), grazing %.0f deg%s"),
                                   FMath::Fmod(Az + 180.0, 360.0), Dirs[int32(FMath::Fmod(Az + 22.5, 360.0) / 45.0) % 8], Gz,
                                   bClamp ? TEXT(" (clamped to 10-80)") : TEXT(""));
    PendingPoints = Root / TEXT("results/points") / (Name + TEXT(".ttrp"));
    PendingLog = Root / TEXT("logs") / (TEXT("points_") + Name + TEXT(".log"));
    const FString Args = FString::Printf(TEXT("\"%s\" --tt-scene \"%s\" --capture \"%s\" --pack \"%s\" --out \"%s\" --look-az %.3f --graze %.3f --aim %.2f %.2f %.2f --log \"%s\""),
        *(Root / TEXT("code/make_ue_points.py")), *FPaths::ConvertRelativePathToFull(Scene), *CapDir, *Pack, *PendingPoints, Az, Gz,
        Aim.X / 100, -Aim.Y / 100, Aim.Z / 100, *PendingLog);
    Proc = FPlatformProcess::CreateProc(*(Root / TEXT("venv/Scripts/python.exe")), *Args, false, true, true, nullptr, 0, *(Root / TEXT("code")), nullptr);
    ActiveScene = Scene;
    Status = Proc.IsValid() ? TEXT("Computing scatterers from the Unreal scene...") : TEXT("Could not start the radar simulator (Python venv missing?).");
    UE_LOG(LogTemp, Display, TEXT("TRUTHTRACKS_RADAR_POINTS compute scene=%s az=%.1f graze=%.1f clamped=%d started=%d"), *Scene, Az, Gz, bClamp, Proc.IsValid());
}
