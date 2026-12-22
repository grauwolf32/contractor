#pragma once
#include "problem.h"

namespace cycles {
// For development, validate before narrowing any field, then send just
// (right,wrong) per world. At EOF return the accumulated rows once. Each
// component is bounded by 4096 projects x 4 worlds x 128 goals.
struct Development {
    static constexpr int Environments = 8;
    struct Total { int right, wrong, silent, passing; };
    static_assert(sizeof(Total) == 16);
    Byte minRight[Goals+1]; // Supplied by the policy owner, indexed by wrong.
    Byte packed[MaxPolicies*Groups*2];
    Total totals[MaxPolicies*Environments];

    bool collect(const Counts *counts, int n) {
        for (int i=0; i<n*Groups; ++i) {
            const auto &c=counts[i];
            if (unsigned(c.right)>96 || unsigned(c.wrong)>Goals ||
                c.silent!=Goals-c.right-c.wrong || c.silent<0) return false;
            packed[2*i]=Byte(c.right);
            packed[2*i+1]=Byte(c.wrong);
            auto &t=totals[i/Groups*Environments+i%Environments];
            t.right+=c.right;
            t.wrong+=c.wrong;
            t.silent+=c.silent;
            t.passing+=c.right>=minRight[c.wrong];
        }
        return true;
    }
};
} // namespace cycles
