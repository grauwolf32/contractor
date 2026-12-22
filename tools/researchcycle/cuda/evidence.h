#pragma once
#include "planning.h"

namespace cycles {
// Up to 32 paired initial points plus 13 more. Each nibble holds at most 13
// readings of one value. Final certified observations are on distinct points.
struct Point {
    Seed later;
    Short x;
    Byte first, second, fresh;
    DEVICE int initial(int v) const { return (first == v) + (second == v); }
    DEVICE int probes(int v) const { return int((later >> (4*v)) & 15); }
    DEVICE int count(int v) const { return initial(v) + probes(v) + (fresh == v); }
    DEVICE int weight(int v) const {
        int n = initial(v) + probes(v);
        return (n ? smaller(n+3,6) : 0) + 4*(fresh == v);
    }
};
struct Cells {
    Point data[45];
    int n;
    DEVICE void add(const Event &r, bool independent) {
        int j = 0;
        while (j < n && data[j].x != r.point) ++j;
        if (j == n) data[n++] = {0, r.point, Missing, Missing, Missing};
        if (independent) data[j].fresh = Byte(r.y);
        else data[j].later += Seed(1) << (4*r.y);
    }
    DEVICE void build(const Menu &m, const Start &s, const Event *h, int t) {
        n = 0;
        for (int j : s.order)
            data[n++] = {0, m.initial[j], s.first[j], s.known[j] ? Missing : s.second[j], Missing};
        for (int i = 0; i < t; ++i) if (h[i].origin == i) add(h[i],false);
    }
};

struct Leaders { int a, b, gap, rawGap; };
struct Pair { Leaders normal, robust; };

struct Votes {
    int raw[8], weighted[8];
    DEVICE void build(const Menu &m, const Start &s, const Cells &c) {
        for (int i = 0; i < s.distinct; ++i) {
            int votes=0, weight=0;
            for (int j = 0; j < c.n; ++j) {
                const Point &p = c.data[j];
                int v = m.predict(s.id[i], p.x);
                votes += p.count(v);
                weight += p.weight(v);
            }
            raw[i]=votes;
            weighted[i]=weight;
        }
    }
    // The two certified measurements are independent, on distinct points.
    // Their votes are outside the ordinary per-value cap even on a reread.
    DEVICE void certify(const Menu &m, const Start &s, const Event &e) {
        for (int i = 0; i < s.distinct; ++i) {
            int hit = m.predict(s.id[i], e.point) == e.y;
            raw[i] += hit;
            weighted[i] += 4*hit;
        }
    }
};

DEVICE inline Pair leaders(const Start &s, const Votes &votes) {
    Pair result{};
    for (int mode = 0; mode < 2; ++mode) {
        const int *scores = mode ? votes.weighted : votes.raw;
        int a = 0, b = 1;
        if (scores[b] > scores[a]) { a = 1; b = 0; }
        for (int j = 2; j < s.distinct; ++j) {
            if (scores[j] > scores[a]) { b = a; a = j; }
            else if (scores[j] > scores[b]) b = j;
        }
        int gap = scores[a]-scores[b];
        (mode ? result.robust : result.normal) = {s.id[a], s.id[b], gap, mode ? 0 : gap};
    }
    if (result.robust.a == result.normal.a) result.robust.rawGap = result.normal.gap;
    return result;
}

DEVICE inline int layer(int x, int n) {
    const int base = n == 512 ? 2 : 3;
    int sum = 0;
    for (; x; x /= base) sum += x % base;
    return sum;
}

struct Snapshot { int single, repeated, target, covered; };
DEVICE inline Snapshot snapshot(const Menu &m, const Cells &c, Leaders lead) {
    Random r{m.seed+2030031};
    r.pick(c.n);
    int best = -1;
    Snapshot out{0,0,-1,0};
    for (int j = 0; j < c.n; ++j) {
        const Point &p = c.data[j];
        int y = m.predict(lead.a,p.x), z = m.predict(lead.b,p.x), miss = 0, peak = 0;
        for (int v = 0; v < m.m; ++v) if (v != y) {
            int k = p.count(v);
            miss += k;
            peak = larger(peak,k);
        }
        out.repeated += peak >= 2;
        out.covered += miss + p.count(y) >= 2;
        if (miss != 1) continue;
        int total = miss + p.count(y);
        out.single += total == 1;
        int grade = 10000*(total==1) + 1000*(y==z) + 100*(5-total) + r.pick(100);
        if (grade > best) { best = grade; out.target = p.x; }
    }
    return out;
}

DEVICE inline int pivot(const Menu &m, const Cells &c, Leaders lead, bool repeat, int exclude, int t) {
    Random r{m.seed + 173917 + Seed(t)*941};
    int best = -1000000, x = -1;
    for (int j = 0; j < c.n; ++j) {
        const Point &p = c.data[j];
        int a = m.predict(lead.a,p.x), b = m.predict(lead.b,p.x), total = 0, other = 0;
        for (int v = 0; v < m.m; ++v) {
            int k = p.count(v);
            total += k;
            if (v != a && v != b) other = larger(other,k);
        }
        const int tie = r.pick(100);
        if (p.x == exclude) continue;
        int grade = (repeat ? 10000 : 1000)*(total > p.count(a)) - 200*total + tie;
        if (!repeat) grade += 10000*other;
        if (grade > best) { best = grade; x = p.x; }
    }
    return x;
}

// Choose an unused input where the leaders agree. Consume the fallback draw
// even when a local neighbour is available, as in the paired comparison.
DEVICE inline Event explore(const Menu &m, const Start &s, const Cells &c, Leaders lead, int t, bool local) {
    uint32_t used[23];
    for (int j = 0; j < 23; ++j) used[j] = s.excluded[j];
    for (int j = 32; j < c.n; ++j) {
        int x = c.data[j].x;
        used[x/32] |= 1u << (x%32);
    }
    int a = lead.a, b = lead.b;
    auto free = [&](int x) { return !(used[x/32] & (1u << (x%32))); };
    auto ok = [&](int x) { return free(x) && m.predict(a,x) == m.predict(b,x); };
    int agree = 0, unseen = 0;
    for (int x = 0; x < m.n; ++x) { agree += ok(x); unseen += free(x); }
    Random r{m.seed+140003+Seed(t)*715573};
    int rank = r.pick(agree ? agree : unseen);
    if (local) {
        int anchor = pivot(m,c,lead,false,-1,t);
        int possible[12], size = 0;
        for (int j = 0; j < (m.n == 512 ? 9 : 12); ++j) {
            int x = neighbour(m.n,anchor,j);
            if (ok(x)) possible[size++] = x;
        }
        if (size) return ask(m,possible[r.pick(size)],a,b,1);
    }
    for (int x = 0; x < m.n; ++x)
        if ((agree ? ok(x) : free(x)) && rank-- == 0) return ask(m,x,a,b,local ? 4 : 5);
    return ask(m,-1,a,b,4);
}

DEVICE inline Event follow(const Menu &m, const Start &s, const Cells &c, const Event *h,
                           int t, int step, Leaders lead, const Policy &policy) {
    if (policy.route == Simple) return next(m,s,h,t,policy.margin,true);
    if (policy.route == Explore || (step && policy.route != Repeat))
        return explore(m,s,c,lead,t,policy.route != Uniform);
    const auto state = snapshot(m,c,lead);
    int x = state.single ? state.target : pivot(m,c,lead,true,step ? h[t-1].point : -1,t);
    return ask(m,x,lead.a,lead.b,0);
}

struct Summary {
    int r[35];
    float extra[42];
};

// Keep the summation order for every alphabet, including absent values.
struct Ratios { double values[3]; };
DEVICE inline Ratios copyRatios(const Point &p, int y, int m) {
    Ratios result;
    for (int l = 0; l < 3; ++l) {
        const double rho = l == 0 ? 0 : (l == 1 ? .45 : .85);
        const double e = p.first != Missing ? .16 : .08;
        double own = 0, alt = 0;
        for (int v = 0; v < m; ++v) {
            double prob = 1;
            for (int u = 0; u < m; ++u) {
                int count = p.initial(u) + p.probes(u);
                if (count) {
                    const double q = v == u ? 1-e : e/(m-1);
                    prob *= q;
                    for (int k = 1; k < count; ++k) prob *= rho + (1-rho)*q;
                }
                if (p.fresh == u) prob *= v == u ? .92 : .08/(m-1);
            }
            if (v == y) own = prob;
            else alt += prob;
        }
        result.values[l] = log(.95 + .05 * (alt / ((m-1)*own)));
    }
    return result;
}

// For fixed alphabet m the two exponents depend only on the differences
// of counts at one point. There are two initial readings and at most
// thirteen later readings. Preserve the original double operations.
struct Likelihood {
    static constexpr int Initial=2, Later=13, Width=2*Later+1;
    static constexpr int Size=(2*Initial+1)*Width;
    double terms[Size];

    // The prefix never probes an initial point. Each can get at most one
    // certified reread, so first, second, fresh and the prediction suffice.
    // Code missing values as m. A missing first denotes a later point
    // with at most one ordinary probe (stored in the second slot).
    Ratios table[(MaxAlphabet+1)*(MaxAlphabet+1)*(MaxAlphabet+1)*MaxAlphabet];
    DEVICE Ratios lookup(const Point &p, int y, int m, int probe) const {
        const int first = p.first == Missing ? m : p.first;
        const int second = p.first == Missing ? probe : (p.second == Missing ? m : p.second);
        const int fresh = p.fresh == Missing ? m : p.fresh;
        return table[((first*(m+1)+second)*(m+1)+fresh)*m+y];
    }
    DEVICE void buildRatios(int i, int m) {
        for (; i < (m+1)*(m+1)*(m+1)*m; i+=Rows) {
            int a=i/m;
            Byte fresh=Byte(a%(m+1)), second=Byte(a/(m+1)%(m+1));
            Byte first=Byte(a/(m+1)/(m+1));
            Point p{0,0,first,second == m ? Missing : second,fresh == m ? Missing : fresh};
            if (first == m) {
                p.first=p.second=Missing;
                if (second != m) p.later = Seed(1) << (4*second);
            }
            table[i]=copyRatios(p,i%m,m);
        }
    }

    DEVICE void build(int i, int m) {
        int a=i/Width-Initial, b=i%Width-Later;
        terms[i]=pow(.85*(m-1)/.15,double(a))*pow(.94*(m-1)/.06,double(b))/(m-1);
    }
    DEVICE double term(int a, int b) const {
        return terms[(a+Initial)*Width+b+Later];
    }
};

// Likelihood ratios for three assumed rates of concealed copying. Only the
// observed multiset enters this calculation. No true labels or noise rates.
DEVICE inline void evidence(const Point &p, int y, int z, int m, const Likelihood &likelihood,
                            Summary &s, double *sum, double *peak, double *tail) {
    int first = 0, follow = 0, miss = 0, dominant = 0, ny = 0, supported = 0;
    int probe = m;
    const int last = p.fresh != Missing;
    for (int v = 0; v < m; ++v) {
        first += p.initial(v);
        if (p.probes(v)) probe = v;
        follow += p.probes(v);
        int k = p.count(v);
        ny += k > 0;
        if (v != y) {
            miss += k;
            dominant = larger(dominant,k);
            supported += p.fresh == v && k > 1;
        }
    }
    int hit = p.count(y), fc = p.fresh == y, prior = hit - fc;
    const int values[] = {
        miss>0, dominant>hit, hit==0, ny>1, miss&&y==z, dominant>=2&&y==z,
        miss&&follow, miss&&follow&&!hit, miss&&first==1, miss&&first>1&&!hit,
        first>1&&ny>1, miss&&follow&&!last, follow&&ny>1, miss&&first&&!last,
        miss&&last, last-fc, supported, last>fc&&prior==0, last>fc&&y==z, fc&&prior==0,
        last&&prior==0, last&&first, last&&ny>=3, last&&follow&&last>fc, miss&&last&&ny==1,
        first>1&&ny>1&&!last, ny>=3, miss&&!hit&&!last, miss&&follow>1,
        miss&&first==1&&!last, miss&&first>1&&ny==1&&!last, miss&&first>1&&last&&ny>1,
        miss&&first==1&&last>fc
    };
    for (int i = 0; i < 33; ++i) s.extra[i] += values[i];
    if (!miss) return;
    const Ratios ratios = follow > 1 ? copyRatios(p,y,m) : likelihood.lookup(p,y,m,probe);
    for (int l = 0; l < 3; ++l) {
        const double value = ratios.values[l];
        sum[l] += value;
        peak[l] = fmax(peak[l],value);
        tail[l] += last ? value : 0;
    }
}

DEVICE inline void summarize(const Menu &m, const Start &s, const Cells &c, const Event *h,
                             int t, Leaders lead, const Likelihood &likelihood, Summary &out) {
    int *r = out.r;
    r[0] = lead.a; r[1] = lead.b; r[2] = lead.rawGap;
    r[5] = c.n - 32;
    r[7] = s.distinct;
    for (int j = 0; j < s.distinct; ++j) {
        r[8] |= s.id[j] == (lead.a ^ 1);
        if (s.id[j] == lead.a) r[9] = s.loss[j];
    }
    // Count distinct probes, including certified rereadings on initial inputs.
    int freq[MaxAlphabet] = {};
    for (int j = 0; j < t; ++j) {
        const Event &e = h[j];
        bool seen = false;
        for (int k = 0; k < j; ++k) seen |= h[k].point == e.point;
        r[5] += !seen && s.blocked(e.point);
        r[11] += e.split;
        if (e.origin != j) continue;
        r[6]++;
        r[4] += m.predict(lead.a,e.point) != e.y;
        r[12] += e.split;
        r[13] += e.y != e.pa && e.y != e.pb;
        ++freq[e.y];
    }
    r[3] = r[9] + r[4];
    r[23] = c.n;
    unsigned layers = 0;
    double logp = 0, high = -100, sums[3] = {}, peaks[3] = {}, tails[3] = {};
    for (int j = 0; j < c.n; ++j) {
        const Point &p = c.data[j];
        int y = m.predict(lead.a,p.x), z = m.predict(lead.b,p.x);
        layers |= 1u << layer(p.x,m.n);
        if (j < 32) {
            ++freq[p.first];
            if (p.second != Missing) ++freq[p.second];
            int total = 1 + (p.second != Missing), good = p.initial(y);
            int miss = p.first == p.second && p.first != y ? 2 : (total > good);
            r[15] += miss >= 2;
            r[17] += total == good;
            r[18] += miss == 2 && p.first != z;
            r[19] += total - good - miss;
            r[20] += total == 1 && !good;
            r[21] += total > 1 && !good;
            r[22] += miss > good;
        }
        double lr = 0;
        int total = 0, miss = 0, biggest = 0;
        for (int v = 0; v < m.m; ++v) {
            total += p.count(v);
            if (v == y) continue;
            biggest = larger(biggest,p.count(v));
            miss += p.count(v);
            int a = p.initial(v)-p.initial(y);
            int b = p.probes(v)+(p.fresh==v)-p.probes(y)-(p.fresh==y);
            lr += likelihood.term(a,b);
        }
        logp += log(.95+.05*lr);
        high = fmax(high,log(lr));
        r[24] += miss == 1 && total == 1;
        r[25] += miss == 1;
        r[26] += biggest >= 2;
        r[27] += total >= 2;
        r[28] += y == z && miss;
        r[30] += miss > 0;
        r[33] = larger(r[33],biggest);
        r[34] += y != z;
        evidence(p,y,z,m.m,likelihood,out,sums,peaks,tails);
    }
    int maxfreq = 0;
    for (int v : freq) { r[10] += v > 0; maxfreq = larger(maxfreq,v); }
    r[14] = 64 - s.skipped + r[6] - maxfreq;
    r[29] = pop(layers);
    r[31] = int(lround(high*100));
    r[32] = int(lround(logp*100));
    for (int l = 0; l < 3; ++l) {
        out.extra[33+l] = float(sums[l]);
        out.extra[36+l] = float(peaks[l]);
        out.extra[39+l] = float(tails[l]);
    }
}
} // namespace cycles
