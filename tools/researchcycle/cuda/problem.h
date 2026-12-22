#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define DEVICE __device__
// Keep each model's design buffer out of the caller's live register set.
#define MODEL_STAGE __device__ __noinline__
#else
#define DEVICE
#define MODEL_STAGE inline
#endif

namespace cycles {
using Byte = uint8_t;
using Seed = uint64_t;
using Short = int16_t;
constexpr int Goals = 128, Groups = 4 * 8, Rows = Groups * Goals, Width = 729;
constexpr int MaxAlphabet = 10;
constexpr int MaxPolicies = 16384, MaxPathPolicies = 400;
constexpr Byte Missing = 255;

struct Case {
    Seed seed;
    int size, alphabet;
    Byte table[32][Width], truth[4][Goals][Width], label[Goals], priority[Goals];
    Short initial[Goals][32], held[Goals][8];
    Byte randomRank[Rows];
};

template<int N> struct Model {
    double center[N], scale[N], coef[N], bias;
    DEVICE double score(const double *v) const {
        double z = 0;
#ifdef __CUDACC__
// Full unrolling keeps hundreds of double intermediates live in complete.
#pragma unroll 1
#endif
        for (int i = 0; i < N; ++i) z += (v[i] - center[i]) / scale[i] * coef[i];
        return 1 / (1 + exp(-fmin(40., fmax(-40., z + bias))));
    }
};

struct Models {
    Model<121> hidden, other;
    Model<160> joint;
};

enum Route { Repeat, Simple, Local, Uniform, Explore, Routes };
struct Policy {
    int depth, margin, route, replan, robust, joint, cut;
};

// Three input boundaries. Only the environment samples latent answers.
// A policy sees public tables, admissible inputs and observed evidence.
// The evaluator alone uses target identities and random quota rankings.
struct Menu {
    const Byte (*table)[Width];
    const Short *initial, *held;
    int n, m;
    Seed seed;
    DEVICE int predict(int id, int x) const { return table[id][x]; }
};

DEVICE inline Seed mix(Seed x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Random {
    Seed seed;
    DEVICE int pick(int n) {
        seed += 0x9e3779b97f4a7c15ULL;
        return int(((mix(seed) >> 32) * n) >> 32);
    }
};

struct Source {
    const Byte *truth;
    Seed seed;
    int m, env;
    struct Reading { Byte value; bool disclosed; };
    DEVICE Reading read(int point, int age, int prior = -1) const {
        const int copies[] = {0, 50, 80, 0, 50, 80, 80, 80};
        const int rate[] = {4, 8, 12, 16, 10, 16, 22, 28};
        const Seed offset = seed + Seed(point) * 4096;
        Random g{mix(offset + 1000003 + age)};
        const int duplicate = g.pick(100), visible = g.pick(100);
        g.pick(4);
        const int noise = g.pick(100), delta = 1 + g.pick(m - 1);
        const int show = env == 6 ? 0 : (env == 7 ? 100 : 50);
        if (prior >= 0 && duplicate < copies[env])
            return {Byte(prior), visible < show};
        const int provider = int((mix(offset + 2903001) + age) % 4);
        const int error = rate[(env >= 3) * 4 + provider] / (age >= 2 ? 2 : 1);
        return {Byte((truth[point] + (noise < error ? delta : 0)) % m), false};
    }
};

DEVICE inline Menu menu(const Case &c, int i) {
    const int t = i % Goals;
    return {c.table, c.initial[t], c.held[t], c.size, c.alphabet, mix(c.seed * Goals + t)};
}
DEVICE inline Source source(const Case &c, const Menu &m, int i) {
    return {c.truth[i / (Goals * 8)][i % Goals], m.seed, m.m, i / Goals % 8};
}

struct Event {
    Short point, y, origin, a, b, pa, pb, split, tip;
};
static_assert(sizeof(Event) == 18);

struct Start {
    // In menu order for the oracle. The planning code sees only disclosed copies.
    Byte first[32], second[32], known[32], pool[8];
    Byte id[8], loss[8], order[32];
    int distinct, skipped, clashes;
    uint32_t excluded[23];
    DEVICE bool blocked(int x) const { return excluded[x / 32] & (1u << (x % 32)); }
};

struct Context { double clash, known, error; };

struct Prediction {
    int leader, runner, gap;
    double oldRisk, risk;
};
struct End {
    Event first, second;
    Prediction normal, robust;
};
struct Counts { int right, wrong, silent; };

DEVICE inline int smaller(int a, int b) { return a < b ? a : b; }
DEVICE inline int larger(int a, int b) { return a > b ? a : b; }
DEVICE inline int pop(Seed n) {
#ifdef __CUDA_ARCH__
    return __popcll(n);
#else
    return __builtin_popcountll(n);
#endif
}
} // namespace cycles
