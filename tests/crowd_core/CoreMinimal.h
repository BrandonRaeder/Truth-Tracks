#pragma once
// Original MIT. Minimal stand-in for the few Unreal core types used by Source/TruthTracks/TruthCrowdSim.* so the crowd
// simulation can be built and audited offline (tests/crowd_sim.cpp, tools/crowd_sim_harness.py). Not an engine replacement.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <type_traits>
#include <utility>
#include <vector>

using int8 = std::int8_t; using uint8 = std::uint8_t; using int32 = std::int32_t; using uint32 = std::uint32_t;
using int64 = std::int64_t; using uint64 = std::uint64_t;
#ifndef PI
#define PI (3.1415926535897932f)
#endif
enum class EAllowShrinking { No, Yes };
template<typename T> inline typename std::remove_reference<T>::type&& MoveTemp(T&& v) { return static_cast<typename std::remove_reference<T>::type&&>(v); }

// v5: minimal 3D vector (UE FVector is double precision) for the crowd foot-lock contact tables.
struct FVector {
    double X = 0, Y = 0, Z = 0;
    FVector() {}
    FVector(double x, double y, double z) : X(x), Y(y), Z(z) {}
    FVector operator+(const FVector& o) const { return FVector(X + o.X, Y + o.Y, Z + o.Z); }
    FVector operator-(const FVector& o) const { return FVector(X - o.X, Y - o.Y, Z - o.Z); }
    FVector operator*(double s) const { return FVector(X * s, Y * s, Z * s); }
};

struct FVector2D {
    double X = 0, Y = 0;
    FVector2D() = default; FVector2D(double x, double y) : X(x), Y(y) {}
    static const FVector2D ZeroVector;
    FVector2D operator+(const FVector2D& o) const { return {X + o.X, Y + o.Y}; }
    FVector2D operator-(const FVector2D& o) const { return {X - o.X, Y - o.Y}; }
    FVector2D operator-() const { return {-X, -Y}; }
    FVector2D operator*(double s) const { return {X * s, Y * s}; }
    FVector2D operator/(double s) const { return {X / s, Y / s}; }
    FVector2D& operator+=(const FVector2D& o) { X += o.X; Y += o.Y; return *this; }
    FVector2D& operator-=(const FVector2D& o) { X -= o.X; Y -= o.Y; return *this; }
    FVector2D& operator*=(double s) { X *= s; Y *= s; return *this; }
    double Size() const { return std::sqrt(X * X + Y * Y); }
    double SizeSquared() const { return X * X + Y * Y; }
    FVector2D GetSafeNormal(double Tol = 1e-8) const { const double S = SizeSquared(); if (S == 1) return *this; if (S < Tol) return {}; const double I = 1 / std::sqrt(S); return {X * I, Y * I}; }
    static double DotProduct(const FVector2D& a, const FVector2D& b) { return a.X * b.X + a.Y * b.Y; }
    static double Distance(const FVector2D& a, const FVector2D& b) { return (a - b).Size(); }
    static double DistSquared(const FVector2D& a, const FVector2D& b) { return (a - b).SizeSquared(); }
};
inline const FVector2D FVector2D::ZeroVector{0, 0};
inline FVector2D operator*(double s, const FVector2D& v) { return v * s; }

template<typename T> class TArray {
public:
    // std::vector<bool> is not a container of bools; store bools as bytes so element references work.
    using S = typename std::conditional<std::is_same<T, bool>::value, unsigned char, T>::type;
    std::vector<S> V;
    TArray() = default; TArray(std::initializer_list<T> l) : V(l) {}
    TArray(const T* p, int32 n) : V(p, p + n) {}
    int32 Num() const { return int32(V.size()); }
    int32 Add(const T& x) { V.push_back(x); return Num() - 1; }
    int32 Add(T&& x) { V.push_back(std::move(x)); return Num() - 1; }
    void SetNum(int32 n) { V.resize(n); }
    void SetNumZeroed(int32 n) { V.assign(n, T()); }
    void SetNumUninitialized(int32 n) { V.resize(n); }
    void Init(const T& x, int32 n) { V.assign(n, x); }
    void Reset() { V.clear(); }
    void Empty(int32 = 0) { V.clear(); }
    void Reserve(int32 n) { V.reserve(n); }
    bool IsEmpty() const { return V.empty(); }
    bool IsValidIndex(int32 i) const { return i >= 0 && i < Num(); }
    T& Last() { return reinterpret_cast<T&>(V.back()); } const T& Last() const { return reinterpret_cast<const T&>(V.back()); }
    T Pop(EAllowShrinking = EAllowShrinking::Yes) { T x = std::move(reinterpret_cast<T&>(V.back())); V.pop_back(); return x; }
    void RemoveAt(int32 i) { V.erase(V.begin() + i); }
    void Append(const TArray& o) { V.insert(V.end(), o.V.begin(), o.V.end()); }
    T* GetData() { return reinterpret_cast<T*>(V.data()); } const T* GetData() const { return reinterpret_cast<const T*>(V.data()); }
    T& operator[](int32 i) { return reinterpret_cast<T&>(V[i]); } const T& operator[](int32 i) const { return reinterpret_cast<const T&>(V[i]); }
    T* begin() { return GetData(); } T* end() { return GetData() + V.size(); }
    const T* begin() const { return GetData(); } const T* end() const { return GetData() + V.size(); }
    // Unreal heaps are min-heaps under operator<.
    void HeapPush(const T& x) { V.push_back(x); std::push_heap(V.begin(), V.end(), [](const T& a, const T& b) { return b < a; }); }
    void HeapPop(T& out, EAllowShrinking = EAllowShrinking::Yes) { std::pop_heap(V.begin(), V.end(), [](const T& a, const T& b) { return b < a; }); out = std::move(V.back()); V.pop_back(); }
};

template<typename K, typename T> class TMap {
public:
    std::map<K, T> M;
    T& FindOrAdd(const K& k) { return M[k]; }
    T* Find(const K& k) { auto it = M.find(k); return it == M.end() ? nullptr : &it->second; }
    const T* Find(const K& k) const { auto it = M.find(k); return it == M.end() ? nullptr : &it->second; }
};

struct FMath {
    template<typename T> static T Clamp(T x, T a, T b) { return x < a ? a : (x > b ? b : x); }
    template<typename T> static T Min(T a, T b) { return a < b ? a : b; }
    template<typename T> static T Max(T a, T b) { return a > b ? a : b; }
    template<typename T> static T Abs(T a) { return a < 0 ? -a : a; }
    template<typename T> static T Square(T a) { return a * a; }
    template<typename T, typename U> static T Lerp(const T& a, const T& b, const U& t) { return a + (b - a) * t; }
    static double Exp(double x) { return std::exp(x); } static float Exp(float x) { return std::exp(x); }
    static double Cos(double x) { return std::cos(x); } static double Sin(double x) { return std::sin(x); }
    static double Sqrt(double x) { return std::sqrt(x); } static double Loge(double x) { return std::log(x); }
    static double Atan2(double y, double x) { return std::atan2(y, x); }
    static double Acos(double x) { return std::acos(x); }
    static double Tan(double x) { return std::tan(x); }
    static double Fmod(double a, double b) { return std::fmod(a, b); }
    static double Frac(double a) { return a - std::floor(a); }
    static double CeilToDouble(double a) { return std::ceil(a); }
    static int64 RoundToInt64(double a) { return int64(std::floor(a + .5)); }
    static int32 RoundToInt(double a) { return int32(std::floor(a + .5)); }
    static int64 FloorToInt64(double a) { return int64(std::floor(a)); }
    static double UnwindRadians(double a) { while (a > PI) a -= 2 * double(PI); while (a < -PI) a += 2 * double(PI); return a; }
    static double FindDeltaAngleRadians(double a, double b) { return UnwindRadians(b - a); }
};
