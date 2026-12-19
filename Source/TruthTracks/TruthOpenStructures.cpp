// MIT. See TruthOpenStructures.h.
#include "TruthOpenStructures.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "Materials/Material.h"
#include "Engine/Engine.h"

namespace truthstructures {
namespace {
struct FBuf {
    TArray<FVector> V, N; TArray<FVector2D> UV; TArray<int32> Tri; TArray<FLinearColor> C; TArray<FProcMeshTangent> T;
    // Front faces in this project's procedural meshes satisfy cross(B-A, C-A) . Normal < 0 (see the facade Quad).
    void Face(const TArray<FVector>& P, const FVector& Normal, const FVector& Along) {
        const int32 S = V.Num();
        for (const FVector& Q : P) {
            V.Add(Q); N.Add(Normal); T.Add(FProcMeshTangent(Along, false));
            UV.Add(FVector2D(FVector::DotProduct(Q, Along) / 100, FVector::DotProduct(Q, FVector::CrossProduct(Normal, Along)) / 100));
        }
        for (int32 I = 1; I + 1 < P.Num(); ++I) {
            const bool Flip = FVector::DotProduct(FVector::CrossProduct(P[I] - P[0], P[I + 1] - P[0]), Normal) > 0;
            Tri.Append({S, Flip ? S + I + 1 : S + I, Flip ? S + I : S + I + 1});
        }
    }
    void Box(const FVector& Lo, const FVector& Hi) {
        const FVector X(1, 0, 0), Y(0, 1, 0), Z(0, 0, 1);
        auto P = [&](double x, double y, double z) { return FVector(x ? Hi.X : Lo.X, y ? Hi.Y : Lo.Y, z ? Hi.Z : Lo.Z); };
        Face({P(1, 0, 0), P(1, 1, 0), P(1, 1, 1), P(1, 0, 1)}, X, Y);
        Face({P(0, 1, 0), P(0, 0, 0), P(0, 0, 1), P(0, 1, 1)}, -X, -Y);
        Face({P(1, 1, 0), P(0, 1, 0), P(0, 1, 1), P(1, 1, 1)}, Y, -X);
        Face({P(0, 0, 0), P(1, 0, 0), P(1, 0, 1), P(0, 0, 1)}, -Y, X);
        Face({P(0, 0, 1), P(1, 0, 1), P(1, 1, 1), P(0, 1, 1)}, Z, X);
    }
};

UMaterialInterface* Tinted(UObject* Outer, const TCHAR* Name, const FLinearColor& Tint) {
    UMaterialInterface* Base = LoadObject<UMaterialInterface>(nullptr, *FString::Printf(TEXT("/Game/Buildings/Materials/M_%s"), Name));
    if (!Base) return nullptr;
    auto* M = UMaterialInstanceDynamic::Create(Base, Outer);
    M->SetVectorParameterValue(TEXT("Tint"), Tint);
    return M;
}

bool Finite(double X) { return FMath::IsFinite(X); }
}

bool ReadOpen(const TSharedPtr<FJsonObject>& Building, FOpenSpec& Out) {
    const TSharedPtr<FJsonObject>* O = nullptr;
    Out = FOpenSpec();
    if (!Building.IsValid() || !Building->TryGetObjectField(TEXT("open_structure_v1"), O)) return false;
    const TArray<TSharedPtr<FJsonValue>>* Posts = nullptr;
    if ((*O)->TryGetArrayField(TEXT("posts"), Posts))
        for (const auto& P : *Posts) {
            const TArray<TSharedPtr<FJsonValue>>* A = nullptr;
            if (P->TryGetArray(A) && A->Num() >= 2) {
                const double E = (*A)[0]->AsNumber(), Nn = (*A)[1]->AsNumber();
                if (Finite(E) && Finite(Nn)) Out.PostsCm.Add(FVector2D(E * 100, -Nn * 100));
            }
        }
    double PostM = .16, SlabM = .2;
    (*O)->TryGetNumberField(TEXT("post_m"), PostM); (*O)->TryGetNumberField(TEXT("slab_m"), SlabM);
    Out.PostCm = FMath::Clamp(Finite(PostM) ? PostM : .16, .05, 1.) * 100;
    Out.SlabCm = FMath::Clamp(Finite(SlabM) ? SlabM : .2, .05, 2.) * 100;
    (*O)->TryGetStringField(TEXT("material"), Out.Material);
    Out.bValid = true;
    return true;
}

bool ReadFloating(const TSharedPtr<FJsonObject>& Building, FFloatSpec& Out) {
    const TSharedPtr<FJsonObject>* O = nullptr;
    Out = FFloatSpec();
    if (!Building.IsValid() || !Building->TryGetObjectField(TEXT("floating_v1"), O)) return false;
    const TArray<TSharedPtr<FJsonValue>>* Ring = nullptr; const TArray<TSharedPtr<FJsonValue>>* Tris = nullptr;
    double Bottom = 0, Thick = .25;
    if (!(*O)->TryGetArrayField(TEXT("deck_ring"), Ring) || !(*O)->TryGetArrayField(TEXT("deck_triangles"), Tris) ||
        !(*O)->TryGetNumberField(TEXT("hull_bottom_m"), Bottom) || !Finite(Bottom)) return false;
    (*O)->TryGetNumberField(TEXT("deck_thickness_m"), Thick);
    for (const auto& P : *Ring) {
        const TArray<TSharedPtr<FJsonValue>>* A = nullptr;
        if (!P->TryGetArray(A) || A->Num() < 2) return false;
        Out.DeckCm.Add(FVector2D((*A)[0]->AsNumber() * 100, -(*A)[1]->AsNumber() * 100));
    }
    for (const auto& I : *Tris) {
        const int32 K = int32(I->AsNumber());
        if (K < 0 || K >= Out.DeckCm.Num()) return false;
        Out.Triangles.Add(K);
    }
    if (Out.DeckCm.Num() < 3 || Out.Triangles.Num() < 3 || Out.Triangles.Num() % 3) return false;
    Out.HullBottomCm = Bottom * 100;
    Out.DeckThicknessCm = FMath::Clamp(Finite(Thick) ? Thick : .25, .05, 1.) * 100;
    Out.bValid = true;
    return true;
}

void BuildPosts(UObject* Outer, UProceduralMeshComponent* Mesh, int32 Section, const FOpenSpec& Spec, double UnderZ,
                TFunctionRef<double(double, double)> Ground) {
    if (!Mesh || !Spec.bValid || Spec.PostsCm.IsEmpty()) return;
    FBuf B; const double H = Spec.PostCm * .5;
    for (const FVector2D& P : Spec.PostsCm) {
        const double G = Ground(P.X, P.Y) - 5;
        if (UnderZ - G < 30) continue;
        B.Box(FVector(P.X - H, P.Y - H, G), FVector(P.X + H, P.Y + H, UnderZ + 1));
    }
    if (B.Tri.IsEmpty()) return;
    Mesh->CreateMeshSection_LinearColor(Section, B.V, B.Tri, B.N, B.UV, B.C, B.T, false);
    const bool Timber = Spec.Material == TEXT("timber");
    if (auto* M = Timber ? Tinted(Outer, TEXT("timber"), FLinearColor(.42, .3, .2)) : Tinted(Outer, TEXT("metal"), FLinearColor(.32, .33, .34)))
        Mesh->SetMaterial(Section, M);
}

void BuildFloating(UObject* Outer, UProceduralMeshComponent* Mesh, int32 Section, const FFloatSpec& Spec, double DeckTopZ) {
    if (!Mesh || !Spec.bValid) return;
    const double DeckLo = DeckTopZ - Spec.DeckThicknessCm, HullLo = FMath::Min(Spec.HullBottomCm, DeckLo - 20);
    const int32 N = Spec.DeckCm.Num();
    double Area = 0; for (int32 I = 0; I < N; ++I) { const auto& A = Spec.DeckCm[I]; const auto& C = Spec.DeckCm[(I + 1) % N]; Area += A.X * C.Y - C.X * A.Y; }
    const double Side = Area >= 0 ? 1 : -1; // outward normal sign in UE XY
    FBuf Deck, Hull;
    // deck top (triangle fan from the prepared constrained triangulation) + fascia
    for (int32 I = 0; I + 2 < Spec.Triangles.Num(); I += 3) {
        TArray<FVector> P;
        for (int32 J = 0; J < 3; ++J) { const FVector2D& Q = Spec.DeckCm[Spec.Triangles[I + J]]; P.Add(FVector(Q.X, Q.Y, DeckTopZ)); }
        Deck.Face(P, FVector::UpVector, FVector::ForwardVector);
    }
    for (int32 I = 0; I < N; ++I) {
        const FVector2D A2 = Spec.DeckCm[I], C2 = Spec.DeckCm[(I + 1) % N];
        const FVector2D D = (C2 - A2).GetSafeNormal(); if (D.IsNearlyZero()) continue;
        const FVector Along(D.X, D.Y, 0), Out = FVector(D.Y, -D.X, 0) * Side;
        const FVector A(A2.X, A2.Y, 0), C(C2.X, C2.Y, 0);
        Deck.Face({A + FVector(0, 0, DeckLo), C + FVector(0, 0, DeckLo), C + FVector(0, 0, DeckTopZ), A + FVector(0, 0, DeckTopZ)}, Out, Along);
        // pontoon: 12 cm inside the deck edge, from under the deck to the draft
        const FVector Ai = A - Out * 12, Ci = C - Out * 12;
        Hull.Face({Ai + FVector(0, 0, HullLo), Ci + FVector(0, 0, HullLo), Ci + FVector(0, 0, DeckLo), Ai + FVector(0, 0, DeckLo)}, Out, Along);
    }
    // deck underside (visible over the water between deck edge and hull)
    for (int32 I = 0; I + 2 < Spec.Triangles.Num(); I += 3) {
        TArray<FVector> P;
        for (int32 J = 0; J < 3; ++J) { const FVector2D& Q = Spec.DeckCm[Spec.Triangles[I + J]]; P.Add(FVector(Q.X, Q.Y, DeckLo)); }
        Deck.Face(P, -FVector::UpVector, FVector::ForwardVector);
    }
    Mesh->CreateMeshSection_LinearColor(Section, Deck.V, Deck.Tri, Deck.N, Deck.UV, Deck.C, Deck.T, false);
    Mesh->CreateMeshSection_LinearColor(Section + 1, Hull.V, Hull.Tri, Hull.N, Hull.UV, Hull.C, Hull.T, false);
    if (auto* M = Tinted(Outer, TEXT("timber"), FLinearColor(.5, .38, .26))) Mesh->SetMaterial(Section, M);
    if (auto* M = Tinted(Outer, TEXT("metal"), FLinearColor(.12, .13, .14))) Mesh->SetMaterial(Section + 1, M);
}

int32 AddShadowProxies(UObject* Outer, USceneComponent* Root, UProceduralMeshComponent* Mesh, TArray<TObjectPtr<UActorComponent>>& Owned,
                       double CellCm, double MinExtentCm) {
    if (!Mesh || !Mesh->CastShadow) return 0;
    const FBox Box = Mesh->CalcBounds(Mesh->GetComponentTransform()).GetBox();
    if (!Box.IsValid || FMath::Max(Box.Max.X - Box.Min.X, Box.Max.Y - Box.Min.Y) <= MinExtentCm) return 0;
    TMap<FIntPoint, FBuf> Cells;
    for (int32 S = 0; S < Mesh->GetNumSections(); ++S) {
        const FProcMeshSection* Sec = Mesh->GetProcMeshSection(S);
        if (!Sec || !Sec->bSectionVisible || Sec->ProcIndexBuffer.Num() < 3) continue;
        const auto& Vb = Sec->ProcVertexBuffer; const auto& Ib = Sec->ProcIndexBuffer;
        for (int32 I = 0; I + 2 < Ib.Num(); I += 3) {
            const FVector A = Vb[Ib[I]].Position, B = Vb[Ib[I + 1]].Position, C = Vb[Ib[I + 2]].Position, M = (A + B + C) / 3;
            FBuf& Buf = Cells.FindOrAdd(FIntPoint(FMath::FloorToInt(M.X / CellCm), FMath::FloorToInt(M.Y / CellCm)));
            const int32 Base = Buf.V.Num();
            for (int32 J = 0; J < 3; ++J) { const auto& Vx = Vb[Ib[I + J]]; Buf.V.Add(Vx.Position); Buf.N.Add(Vx.Normal); Buf.UV.Add(Vx.UV0); Buf.T.Add(Vx.Tangent); }
            Buf.Tri.Append({Base, Base + 1, Base + 2});
        }
    }
    if (Cells.Num() < 2) return 0;
    UMaterialInterface* Proxy = UMaterial::GetDefaultMaterial(MD_Surface);
    for (auto& Pair : Cells) {
        auto* C = NewObject<UProceduralMeshComponent>(Outer);
        C->SetupAttachment(Root);
        C->SetMobility(EComponentMobility::Movable);
        C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        C->SetVisibility(false); C->bCastHiddenShadow = true; C->SetCastShadow(true);
        C->bAffectDistanceFieldLighting = false; C->bAffectDynamicIndirectLighting = false;
        C->RegisterComponent();
        C->CreateMeshSection_LinearColor(0, Pair.Value.V, Pair.Value.Tri, Pair.Value.N, Pair.Value.UV, Pair.Value.C, Pair.Value.T, false);
        C->SetMaterial(0, Proxy);
        Owned.Add(C);
    }
    Mesh->SetCastShadow(false);
    return Cells.Num();
}
}
