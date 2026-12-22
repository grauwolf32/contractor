#ifdef __CUDACC__
#include <cuda_runtime.h>
#define KERNEL __global__
#define ROWS(i, n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x)
#else
#define KERNEL
#define ROWS(i, n) for (int i = 0; i < (n); ++i)
#endif
#include "aggregation.h"
#include "simulation.h"
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>

namespace cycles {
static_assert(sizeof(Case) == 411184 && sizeof(Models) == 9672 && sizeof(Policy) == 28);
static_assert(sizeof(Counts) == 12);

// Simple has no replan variant. A sorted search has at most nine paths
// sharing a prefix, regardless of how many admission cuts are requested.
constexpr int Paths = 2*Routes-1;
struct Batch {
    int size;
    int begin[Paths+1]; // half-open policy intervals per path
};

struct Input {
    Case problem;
    Models models;
    Policy policies[MaxPolicies];
};
struct Workspace {
    Input in;
    Likelihood likelihood;
    Start start[Rows];
    Prefix prefix[Rows];
    Context ctx[Groups];
    Cells cells[Paths*Rows];
    End result[Paths*Rows];
    Counts counts[MaxPolicies*Groups];
    Check checks[Rows];
    // Keep prefix and completion errors separate, with one writer per entry.
    int failure[(Paths+1)*Rows];
};

KERNEL void init(Workspace *w) {
    static_assert(Likelihood::Size<=Rows);
    ROWS(i, Rows) {
        const auto &c=w->in.problem;
        w->likelihood.buildRatios(i,c.alphabet);
        if (i<Likelihood::Size) w->likelihood.build(i,c.alphabet);
        const auto m=menu(c,i);
        auto &s=w->start[i];
        observeStart(m,source(c,m,i),s);
        draft(m,s);
        w->failure[i] = s.distinct < 2;
        for (int j=1;j<=Paths;++j) w->failure[j*Rows+i]=0;
    }
}

KERNEL void prefix(Workspace *w, Policy policy) {
    ROWS(i, Rows) {
        if (w->failure[i]) continue;
        const auto &c=w->in.problem;
        const auto m=menu(c,i);
        int n=policy.depth ? policy.depth : 10 + (c.priority[i%Goals] < 100);
        if (!makePrefix(m,source(c,m,i),w->start[i],n,policy.margin,w->prefix[i]))
            w->failure[i] = 2;
    }
}

KERNEL void contexts(Workspace *w) {
    ROWS(i, Groups) {
        w->ctx[i]=context(w->start+i*Goals,w->prefix+i*Goals);
    }
}

KERNEL void complete(Workspace *w, Batch batch) {
    ROWS(slot, batch.size*Rows) {
        const int i=slot%Rows;
        if (w->failure[i]) { w->result[slot]={}; continue; }
        const Policy path=w->in.policies[batch.begin[slot/Rows]];
        const auto &c=w->in.problem;
        const auto m=menu(c,i);
        if (!finish(m,source(c,m,i),w->start[i],w->prefix[i],path,w->ctx[i/Goals],
                    w->in.models,w->likelihood,w->cells[slot],w->result[slot])) {
            w->failure[Rows+slot]=3;
            w->result[slot]={};
        }
    }
}

KERNEL void reduce(Workspace *w, Batch batch) {
    ROWS(i, (batch.begin[batch.size]-batch.begin[0])*Groups) {
        const int index=batch.begin[0]+i/Groups;
        int path=0;
        while (index>=batch.begin[path+1]) ++path;
        w->counts[index*Groups+i%Groups] = count(w->in.problem.label,
            w->result+path*Rows+(i%Groups)*Goals,w->in.policies[index]);
    }
}

KERNEL void inspect(Workspace *w) {
    ROWS(i, Rows) {
        if (!w->failure[i])
            trace(w->start[i],w->prefix[i],w->result,w->in.problem.randomRank,i,w->checks[i]);
    }
}

static bool valid(const Case &c) {
    if ((c.size!=512 && c.size!=729) || c.alphabet<2 || c.alphabet>MaxAlphabet) return false;
    bool priorities[Goals]={};
    int solvable=0;
    for (const auto &row:c.table)
        for (int x=0;x<c.size;++x) if (row[x]>=c.alphabet) return false;
    for (int i=0;i<Goals;++i) {
        if (c.label[i]>48 || c.priority[i]>=Goals || priorities[c.priority[i]]) return false;
        priorities[c.priority[i]]=true;
        solvable+=c.label[i]<32;
        bool seen[Width]={};
        for (int j=0;j<40;++j) {
            int x=j<32 ? c.initial[i][j] : c.held[i][j-32];
            if (x<0 || x>=c.size || seen[x]) return false;
            seen[x]=true;
        }
        for (const auto &world:c.truth)
            for (int x=0;x<c.size;++x) {
                int y=world[i][x];
                if (y>=c.alphabet || (c.label[i]<32 && y!=c.table[c.label[i]][x])) return false;
            }
    }
    for (int k=0;k<Groups;++k) {
        bool seen[Goals]={};
        for (int j=0;j<Goals;++j) {
            int x=c.randomRank[k*Goals+j];
            if (x>=Goals || seen[x]) return false;
            seen[x]=true;
        }
    }
    return solvable==96;
}

template<int N> static bool valid(const Model<N> &m) {
    for (int i=0;i<N;++i)
        if (!std::isfinite(m.center[i]) || !std::isfinite(m.coef[i]) ||
            !std::isfinite(m.scale[i]) || m.scale[i]<=0) return false;
    return std::isfinite(m.bias);
}

#ifdef __CUDACC__
struct Session {
    cudaStream_t stream{};
    Workspace *w=nullptr;
    ~Session() {
        if (stream) cudaStreamSynchronize(stream);
        if (w) cudaFree(w);
        if (stream) cudaStreamDestroy(stream);
    }
};
#define REQUIRE_CUDA(op) do { cudaError_t code=(op); if (code!=cudaSuccess) { \
    fprintf(stderr,"%s: %s\n",#op,cudaGetErrorString(code)); return 2; } } while (0)
#define LAUNCH(n, op, ...) do { \
    op<<<((n)+127)/128,128,0,session.stream>>>(__VA_ARGS__); \
    REQUIRE_CUDA(cudaGetLastError()); } while (0)
#else
struct Session {};
#define LAUNCH(n, op, ...) op(__VA_ARGS__)
#endif

static bool samePrefix(Policy a,Policy b) { return a.depth==b.depth && a.margin==b.margin; }
static bool samePath(Policy a,Policy b) {
    return samePrefix(a,b) && a.route==b.route && a.replan==b.replan;
}

static int evaluate(const Input &in,int n,bool replay,Workspace &host,Session &session) {
    const auto &models=in.models;
    if (!valid(in.problem) || !valid(models.hidden) || !valid(models.other) || !valid(models.joint)) return 1;
    if (replay && (n!=3 || !samePath(in.policies[0],{0,2,Repeat,0,0,0,31}) ||
        !samePath(in.policies[1],{0,2,Repeat,1,1,1,20}) ||
        !samePath(in.policies[2],{0,2,Simple,0,0,0,31}))) return 1;
    for (int i=0;i<n;++i) {
        auto p=in.policies[i];
        if ((p.depth && (p.depth<4 || p.depth>10)) || p.margin < -1 || p.margin>16 ||
            p.route<0 || p.route>=Routes || unsigned(p.replan)>1 || unsigned(p.robust)>1 ||
            unsigned(p.joint)>1 || p.cut<1 || p.cut>99 || (p.route==Simple && p.replan)) return 1;
    }
#ifdef __CUDACC__
    size_t bytes = sizeof(Case);
    if (!session.w) {
        int low,high;
        REQUIRE_CUDA(cudaDeviceGetStreamPriorityRange(&low,&high));
        REQUIRE_CUDA(cudaStreamCreateWithPriority(&session.stream,cudaStreamNonBlocking,low));
        REQUIRE_CUDA(cudaMalloc(&session.w,sizeof(Workspace)));
        bytes = offsetof(Input,policies)+n*sizeof(Policy);
    }
    Workspace *w=session.w;
    REQUIRE_CUDA(cudaMemcpyAsync(&w->in,&in,bytes,cudaMemcpyHostToDevice,session.stream));
#else
    (void)session;
    Workspace *w=&host;
#endif
    LAUNCH(Rows,init,w);
    for (int i=0;i<n;) {
        const Policy path=in.policies[i];
        if (!i || !samePrefix(path,in.policies[i-1])) {
            LAUNCH(Rows,prefix,w,path);
            LAUNCH(Groups,contexts,w);
        }
        Batch batch{};
        batch.begin[0]=i;
        do {
            int j=i+1;
            while (j<n && samePath(in.policies[i],in.policies[j])) ++j;
            if (j-i>MaxPathPolicies) return 1;
            batch.begin[++batch.size]=j;
            i=j;
        } while (i<n && batch.size<Paths && samePrefix(path,in.policies[i]));
        LAUNCH(batch.size*Rows,complete,w,batch);
        LAUNCH((i-batch.begin[0])*Groups,reduce,w,batch);
    }
    if (replay) { LAUNCH(Rows,inspect,w); }
#ifdef __CUDACC__
    REQUIRE_CUDA(cudaMemcpyAsync(host.counts,w->counts,n*Groups*sizeof(Counts),cudaMemcpyDeviceToHost,session.stream));
    REQUIRE_CUDA(cudaMemcpyAsync(host.failure,w->failure,sizeof(host.failure),cudaMemcpyDeviceToHost,session.stream));
    if (replay) REQUIRE_CUDA(cudaMemcpyAsync(host.checks,w->checks,sizeof(host.checks),cudaMemcpyDeviceToHost,session.stream));
    REQUIRE_CUDA(cudaStreamSynchronize(session.stream));
#endif
    for (int i=0;i<(Paths+1)*Rows;++i) if (host.failure[i]) {
        fprintf(stderr,"trajectory %d failed at stage %d\n",i%Rows,host.failure[i]);
        return 3;
    }
    return 0;
}
} // namespace cycles

// One bounded project per request. Keep the CUDA context for the next request.
int main(int argc, char **argv) {
    using namespace cycles;
    if (argc == 2 && !strcmp(argv[1],"--backend")) {
#ifdef __CUDACC__
        puts("cuda");
#else
        puts("cpu");
#endif
        return 0;
    }
    if (argc != 1) return 1;
    auto host=std::make_unique<Workspace>();
    auto &in=host->in;
    int header[2];
    if (fread(header,sizeof(int),2,stdin)!=2) return 1;
    int n=header[0];
    if (n<1 || n>MaxPolicies || unsigned(header[1])>2 ||
        fread(&in.models,sizeof(Models),1,stdin)!=1 ||
        fread(in.policies,sizeof(Policy),n,stdin)!=size_t(n)) return 1;
    const bool replay=header[1]==1;
    std::unique_ptr<Development> dev;
    if (header[1]==2) {
        dev=std::make_unique<Development>();
        if (fread(dev->minRight,sizeof(dev->minRight),1,stdin)!=1) return 1;
        for (auto minimum:dev->minRight) if (minimum>97) return 1;
    }
    Session session;
    int projects=0;
    while (true) {
        auto got=fread(&in.problem,1,sizeof(Case),stdin);
        if (!got && feof(stdin) && !ferror(stdin) && projects) {
            if (dev) {
                size_t rows=n*Development::Environments;
                if (fwrite(dev->totals,sizeof(Development::Total),rows,stdout)!=rows ||
                    fflush(stdout)!=0) return 4;
            }
            return 0;
        }
        if (got!=sizeof(Case) || ++projects>4096) return 1;
        int code=evaluate(in,n,replay,*host,session);
        if (code) return code;
        if (dev) {
            if (!dev->collect(host->counts,n)) return 3;
            if (fwrite(dev->packed,2*Groups,n,stdout)!=size_t(n)) return 4;
        } else {
            if (fwrite(host->counts,sizeof(Counts),n*Groups,stdout)!=size_t(n*Groups)) return 4;
            if (replay && fwrite(host->checks,sizeof(Check),Rows,stdout)!=Rows) return 4;
        }
        if (fflush(stdout)!=0) return 4;
    }
}
