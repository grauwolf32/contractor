#pragma once
#include "risk.h"

namespace cycles {
// Immutable after the prefix kernel. Each route continues from its own copy.
struct Prefix {
    Event log[11];
    int length;
    double initialError;
    Cells cells;
    Votes votes;
    Pair rank;
    Snapshot observations;
};

DEVICE inline bool makePrefix(const Menu &m, const Source &src, const Start &s, int length, int margin,
                              Prefix &out) {
    out.length = length;
    for (int j = 0; j < length; ++j) {
        auto &e = out.log[j];
        e = next(m,s,out.log,j,margin,false);
        if (!answer(src,out.log,j,false) || s.blocked(e.point)) return false;
    }
    out.cells.build(m,s,out.log,length);
    out.votes={};
    out.votes.build(m,s,out.cells);
    out.rank=leaders(s,out.votes);
    out.observations=snapshot(m,out.cells,out.rank.normal);
    auto top=out.rank.normal.a;
    for (int k = 0; k < s.distinct; ++k)
        if (s.id[k] == top) {
            out.initialError = double(s.loss[k]) / (64-s.skipped);
            return true;
        }
    return false;
}

DEVICE inline Context context(const Start *s, const Prefix *p) {
    Context ctx{};
    for (int k = 0; k < Goals; ++k) {
        ctx.clash += s[k].clashes;
        ctx.known += s[k].skipped;
        ctx.error += p[k].initialError;
    }
    ctx.clash /= Goals*32;
    ctx.known /= Goals*32;
    ctx.error /= Goals;
    return ctx;
}

DEVICE inline bool finish(const Menu &m, const Source &src, const Start &s, const Prefix &p,
                          const Policy &path, const Context &ctx, const Models &models,
                          const Likelihood &likelihood, Cells &cells, End &out) {
    Event history[13];
    const int n = p.length;
    for (int j = 0; j < n; ++j) history[j] = p.log[j];
    Prior prior{p.rank.normal,p.observations,{}};
    Votes votes=p.votes;
    Pair rank=p.rank;
    cells.n=p.cells.n;
    for (int j=0; j<cells.n; ++j) cells.data[j]=p.cells.data[j];
    for (int step = 0; step < 2; ++step) {
        int t = n + step;
        history[t] = follow(m,s,cells,history,t,step,path.replan ? rank.robust : rank.normal,path);
        if (!answer(src,history,t,true)) return false;
        for (int k = 0; k < 8; ++k) if (history[t].point == m.held[k]) return false;
        if (step && history[t].point == history[n].point) return false;
        cells.add(history[t],true);
        votes.certify(m,s,history[t]);
        rank=leaders(s,votes);
        if (!step) prior.middle=rank.normal;
    }
    out.first = history[n];
    out.second = history[n+1];
    out.normal = score(models,likelihood,m,s,ctx,cells,history,n+2,rank.normal,prior);
    if (rank.normal.a == rank.robust.a && rank.normal.b == rank.robust.b) {
        out.robust = out.normal;
        out.robust.gap = rank.robust.gap;
    } else {
        out.robust = score(models,likelihood,m,s,ctx,cells,history,n+2,rank.robust,prior);
    }
    return out.normal.oldRisk >= 0 && out.normal.oldRisk <= 1 && out.normal.risk >= 0 &&
           out.normal.risk <= 1 && out.robust.oldRisk >= 0 && out.robust.oldRisk <= 1 &&
           out.robust.risk >= 0 && out.robust.risk <= 1;
}

DEVICE inline int publish(const Prediction &v, bool joint, int cut) {
    return v.gap > 0 && (joint ? v.risk : v.oldRisk) <= cut/100. ? v.leader : -1;
}

DEVICE inline Counts count(const Byte *label, const End *end, const Policy &policy) {
    Counts result{};
    for (int j = 0; j < Goals; ++j) {
        const auto &v = policy.robust ? end[j].robust : end[j].normal;
        const int id = publish(v,policy.joint,policy.cut);
        if (id < 0) ++result.silent;
        else if (id == label[j]) ++result.right;
        else ++result.wrong;
    }
    return result;
}

// Diagnostic material is never consumed by a policy. It is returned only for
// explicit parity checks against an independently recorded X39 run.
struct Check {
    Short readings[32][3], pool[8];
    Event prefix[11], post[3][2];
    Short rank[3][3], decision[12];
    double scores[5];
};
static_assert(sizeof(Check)==600);

DEVICE inline void trace(const Start &s, const Prefix &p, const End *paths, const Byte *shuffle,
                         int i, Check &out) {
    for (int k = 0; k < 32; ++k) {
        out.readings[k][0] = s.first[k];
        out.readings[k][1] = s.second[k];
        out.readings[k][2] = s.known[k];
    }
    for (int k = 0; k < 8; ++k) out.pool[k] = s.pool[k];
    for (int k = 0; k < 11; ++k) out.prefix[k] = k < p.length ? p.log[k] : Event{};
    const auto &base = paths[i];
    for (int k = 0; k < 3; ++k) {
        const auto &end = paths[k*Rows+i];
        out.post[k][0] = end.first;
        out.post[k][1] = end.second;
        const auto &pred = k == 0 ? base.normal : (k == 1 ? base.robust : paths[Rows+i].robust);
        out.rank[k][0] = pred.leader;
        out.rank[k][1] = pred.runner;
        out.rank[k][2] = pred.gap;
        out.scores[2+k] = pred.risk;
        out.decision[2+k] = publish(pred,true,20);
    }
    out.scores[0] = base.normal.oldRisk;
    out.scores[1] = base.robust.oldRisk;
    out.decision[0] = publish(base.normal,false,31);
    out.decision[1] = publish(base.robust,false,31);
    out.decision[5] = publish(paths[2*Rows+i].normal,false,31);
    // Compare rankings at matched publication counts, preserving stable ties.
    for (int k = 0; k < 6; ++k) {
        const auto &cur = k%2 ? base.robust : base.normal;
        out.decision[6+k] = -1;
        if (!cur.gap) continue;
        int order = 0, quota = 0;
        const double key = k < 2 ? cur.risk : (k < 4 ? shuffle[i] : cur.oldRisk);
        for (int j = i/Goals*Goals; j < i/Goals*Goals+Goals; ++j) {
            const auto &v = k%2 ? paths[j].robust : paths[j].normal;
            if (!v.gap) continue;
            const double b = k < 2 ? v.risk : (k < 4 ? shuffle[j] : v.oldRisk);
            order += b < key || (b == key && j < i);
            quota += publish(v,k >= 4,k >= 4 ? 20 : 31) >= 0;
        }
        if (order < quota) out.decision[6+k] = cur.leader;
    }
}
} // namespace cycles
