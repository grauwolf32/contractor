#include "aggregation.h"
#include "evidence.h"
#include <climits>
#include <cstdio>
#include <memory>

using namespace cycles;

// Check every populated slot against the direct calculation, including
// both missing-value positions and the largest supported alphabet.
static bool ratios() {
    auto cache=std::make_unique<Likelihood>();
    for (int m=2; m<=MaxAlphabet; ++m) {
        for (int i=0; i<Rows; ++i) cache->buildRatios(i,m);
        for (int a=0; a<=m; ++a)
            for (int b=0; b<=m; ++b)
                for (int f=0; f<=m; ++f)
                    for (int y=0; y<m; ++y) {
                        Point p{0,0,Missing,Missing,Missing};
                        if (a<m) {
                            p.first=Byte(a);
                            if (b<m) p.second=Byte(b);
                        } else if (b<m) p.later=Seed(1) << (4*b);
                        if (f<m) p.fresh=Byte(f);
                        auto ref=copyRatios(p,y,m);
                        auto found=cache->lookup(p,y,m,a==m ? b : m);
                        for (int j=0; j<3; ++j)
                            if (ref.values[j]!=found.values[j]) return false;
                    }
    }
    return true;
}

static bool counts() {
    auto dev=std::make_unique<Development>();
    dev->minRight[0]=77;
    auto batch=std::make_unique<Counts[]>(MaxPolicies*Groups);
    for (int i=0; i<MaxPolicies*Groups; ++i) batch[i]={96,0,32};
    auto &last=batch[MaxPolicies*Groups-1];
    last={76,0,52};
    if (!dev->collect(batch.get(),MaxPolicies)) return false;
    const auto &total=dev->totals[MaxPolicies*Development::Environments-1];
    if (total.right!=364 || total.wrong || total.silent!=148 || total.passing!=3 ||
        dev->packed[MaxPolicies*Groups*2-2]!=76) return false;
    Counts invalid[]={{97,0,31},{-1,0,129},{96,-1,33},{0,129,-1},{96,33,-1},
                      {95,1,33},{INT_MAX,INT_MAX,INT_MAX},{0,0,INT_MIN}};
    for (auto value:invalid) {
        batch[0]=value;
        if (dev->collect(batch.get(),1)) return false;
    }
    return true;
}

int main() {
    if (!ratios()) { std::fputs("likelihood table mismatch\n",stderr); return 1; }
    if (!counts()) { std::fputs("invalid development counts\n",stderr); return 1; }
    return 0;
}
