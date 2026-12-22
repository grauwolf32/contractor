#pragma once
#include "problem.h"

namespace cycles {
DEVICE inline void observeStart(const Menu &m, const Source &src, Start &s) {
    for (auto &v : s.excluded) v = 0;
    for (int i = 0; i < 40; ++i) {
        const int x = i < 32 ? m.initial[i] : m.held[i - 32];
        s.excluded[x / 32] |= 1u << (x % 32);
    }
    s.skipped = s.clashes = 0;
    for (int j = 0; j < 32; ++j) {
        const int x = m.initial[j];
        s.first[j] = src.read(x, 0).value;
        const auto answer = src.read(x, 1, s.first[j]);
        s.second[j] = answer.value;
        s.known[j] = answer.disclosed;
        s.skipped += answer.disclosed;
        s.clashes += s.first[j] != s.second[j];
        int pos = j;
        while (pos && m.initial[s.order[pos-1]] > x) {
            s.order[pos] = s.order[pos-1];
            --pos;
        }
        s.order[pos] = j;
    }
}

DEVICE inline void draft(const Menu &m, Start &s) {
    // All four readers draw from the same sorted visible evidence. Preserve the
    // order of random draws even for rejected proposals and absent aliases.
    Short point[64];
    Byte obs[64];
    int n = 0;
    for (int j : s.order) {
        point[n] = m.initial[j];
        obs[n++] = s.first[j];
        if (!s.known[j]) {
            point[n] = m.initial[j];
            obs[n++] = s.second[j];
        }
    }
    Seed errors[32] = {};
    for (int id = 0; id < 32; ++id)
        for (int j = 0; j < n; ++j)
            errors[id] |= Seed(m.predict(id, point[j]) != obs[j]) << j;

    for (int reader = 0; reader < 4; ++reader) {
        Random g{m.seed + 1723 * reader};
        Byte perm[64];
        for (int i = 0; i < n; ++i) perm[i] = i;
        Seed attention = 0, sample = 0;
        for (int k = 0; k < 32; ++k) {
            const int pos = k + g.pick(n - k);
            const int j = perm[pos];
            perm[pos] = perm[k];
            attention |= Seed(1) << j;
            if (k < 24) sample = attention;
        }
        int best = 100000, top = -1;
        for (int id = 0; id < 32; ++id) {
            int v = pop(errors[id] & sample) * 1024 + g.pick(1024);
            if (v < best) { top = id; best = v; }
        }
        s.pool[reader] = top;
        uint32_t choices = 1u << (top ^ 1);
        g.seed = m.seed + 97213 + 247 * reader;
        for (int i = 0; i < 32; ++i) perm[i] = i;
        for (int k = 0; k < 12; ++k) {
            const int pos = k + g.pick(32 - k);
            choices |= 1u << perm[pos];
            perm[pos] = perm[k];
        }
        best = 100000;
        for (int id = 0; id < 32; ++id) {
            const int v = pop(errors[id] & attention) * 1024 + g.pick(1024);
            if (id != top && (choices & (1u << id)) && v < best) {
                s.pool[4 + reader] = id;
                best = v;
            }
        }
    }
    uint32_t seen = 0;
    s.distinct = 0;
    for (int id : s.pool) {
        if (seen & (1u << id)) continue;
        seen |= 1u << id;
        s.id[s.distinct] = id;
        s.loss[s.distinct++] = pop(errors[id]);
    }
}

DEVICE inline Event ask(const Menu &m, int x, int a, int b, int tip) {
    if (x < 0 || x >= m.n) return {-1, -1, -1, 0, 0, 0, 0, 0, 0};
    int u = m.predict(a, x), v = m.predict(b, x);
    return {Short(x), -1, -1, Short(a), Short(b), Short(u), Short(v), Short(u != v), Short(tip)};
}

DEVICE inline bool answer(const Source &src, Event *h, int t, bool independent) {
    auto &ev = h[t];
    if (ev.point < 0 || ev.y != -1) return false;
    int prev = -1, origin = -1;
    if (!independent)
        for (int j = 0; j < t; ++j) if (h[j].point == ev.point) {
            prev = h[j].y;
            origin = j;
            break;
        }
    const auto obs = src.read(ev.point, t + 2, prev);
    ev.y = obs.value;
    ev.origin = obs.disclosed ? origin : t;
    return true;
}

DEVICE inline int packet(const Event *h, int t, Seed seed) {
    if (t < 4) return 0;
    const int stop = t / 4 * 4;
    int options[3], n = 0;
    for (int u = stop-4; u < stop; ++u) {
        if (u % 4 == t % 4) continue;
        bool repeat = false;
        for (int v = stop-4; v < stop; ++v)
            if ((v % 4 == t % 4 || v < u) && h[u].origin == h[v].origin && h[u].point == h[v].point)
                repeat = true;
        if (!repeat) options[n++] = u % 4;
    }
    Random rnd{seed + 77303911 + 1313 * t};
    return n ? (1 << options[rnd.pick(n)]) : 0;
}

DEVICE inline int neighbour(int n, int p, int j) {
    int b = n == 512 ? 2 : 3, power = 1;
    for (int t = j / (b - 1); t; --t) power *= b;
    const int d = p / power % b;
    return p + (((d + 1 + j % (b - 1)) % b) - d) * power;
}

DEVICE inline int pickPoint(const Menu &m, const Start &s, int a, int b, int anchor,
                            const uint32_t *seen, bool split, Random &g) {
    if (!split && anchor >= 0) {
        const int count = m.n == 512 ? 9 : 12, offset = g.pick(count);
        for (int j = 0; j < count; ++j) {
            const int x = neighbour(m.n, anchor, (j + offset) % count);
            if (!s.blocked(x) && !(seen[x/32] & (1u << (x%32))) && m.predict(a,x) == m.predict(b,x))
                return x;
        }
    }
    int x = g.pick(m.n), alt = -1;
    int stride = m.n == 512 ? 2*g.pick(256)+1 : 3*g.pick(243)+1;
    for (int j = 0; j < m.n; ++j, x = (x + stride) % m.n) {
        if (s.blocked(x) || ((m.predict(a,x) != m.predict(b,x)) != split)) continue;
        if (!(seen[x/32] & (1u << (x%32)))) return x;
        if (alt < 0) alt = x;
    }
    return alt;
}

DEVICE inline Event next(const Menu &m, const Start &s, const Event *h, int t, int margin, bool simple) {
    int mask = 0, reader = t % 4, stop = t - reader;
    const int bits = packet(h, t, m.seed);
    for (int u = 0; u < stop; u += 4)
        mask |= ((u == stop-4 ? bits : h[u+4+reader].tip) | (1 << reader)) << u;
    if (simple) mask = (1 << t) - 1;
    int loss[8] = {};
    uint32_t seen[23] = {};
    for (int i = 0; i < s.distinct; ++i) loss[i] = s.loss[i];
    int origins = 0;
    for (int j = 0; j < t; ++j) if (mask & (1 << j)) {
        const Event &r = h[j];
        if (origins & (1 << r.origin)) { mask &= ~(1 << j); continue; }
        origins |= 1 << r.origin;
        seen[r.point/32] |= 1u << (r.point%32);
        for (int i = 0; i < s.distinct; ++i) loss[i] += m.predict(s.id[i], r.point) != r.y;
    }
    Random g{m.seed + 679027 + 147*t};
    int one = -1, two = -1, best = 1000000, runner = 1000000;
    for (int j = 0; j < s.distinct; ++j) {
        int value = loss[j]*4096 + g.pick(1024);
        if (value < best) { two = one; runner = best; one = j; best = value; }
        else if (value < runner) { two = j; runner = value; }
    }
    int a = s.id[one], b = s.id[two];
    if (simple) {
        int total = m.n - 40;
        for (uint32_t word : seen) total -= pop(word);
        int rank = g.pick(total);
        for (int x = 0; x < m.n; ++x)
            if (!s.blocked(x) && !(seen[x/32] & (1u << (x%32))) && rank-- == 0)
                return ask(m,x,a,b,6);
        return ask(m,-1,a,b,6);
    }
    int anchor = -1;
    for (int j : s.order) {
        int x = m.initial[j], y = s.first[j];
        if (!s.known[j] && y == s.second[j] && y != m.predict(a,x) && y != m.predict(b,x)) {
            anchor = x;
            break;
        }
    }
    for (int j = 0; j < t; ++j) if (mask & (1 << j)) {
        const Event &r = h[j];
        if (r.y != m.predict(a,r.point) && r.y != m.predict(b,r.point)) anchor = r.point;
    }
    const bool split = loss[two] - loss[one] <= margin;
    int x = pickPoint(m,s,a,b,anchor,seen,split,g);
    if (x < 0) x = pickPoint(m,s,a,b,anchor,seen,!split,g);
    return ask(m,x,a,b,bits);
}
} // namespace cycles
