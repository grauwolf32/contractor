#pragma once
#include "evidence.h"

namespace cycles {
struct Prior {
    Leaders lead;
    Snapshot observations;
    Leaders middle;
};

struct Design {
    double x[160];
    int n = 0;
    template<class... T> DEVICE void add(T... v) {
        ((x[n++] = double(v)), ...);
    }
};

// The 121-column risk model combines hidden and otherwise incorrect leaders.
// Encode in the exact fitted order. No hidden data enter either design.
DEVICE inline double splitRisk(const Models &models, const Start &s, const Summary &summary,
                               const Prior &prior, const Event &e, const Event &f, int length) {
    const auto *r = summary.r;
    const int gap=r[2], u=r[4], n=r[6], diff=r[14], twice=r[15], full=r[21];
    Design d;
    d.add(smaller(gap,6),gap==1,gap==2,log1p(double(gap)),smaller(r[3],24),r[9],r[9]>9,
          double(u)/larger(n,1),u==0,u==1,u>=3,r[7],r[8],r[5],r[10],diff==0,diff<=2,
          smaller(diff,12),r[12],r[13],r[13]>=2,gap<=2&&u>0,r[8]*(gap<2),n);
    for (int j=15; j<23; ++j) d.add(r[j]);
    d.add(twice>0,twice>=2,r[16]>0,r[18]>0,r[22]>=1,full>0,
          twice*(u>0),twice*(r[20]>0),full*(u>0),u*(diff>2));
    for (int j=23; j<35; ++j) d.add(r[j]);
    const int cells=r[23],single=r[24],loose=r[25],rep=r[26],covered=r[27],peak=r[31],ev=r[32];
    d.add(cells-covered,loose-single,single==0,single==1,rep>0,rep>1,
          smaller(peak,400),smaller(ev,300),smaller(ev,0),ev>0,larger(ev-peak,0),ev-peak,
          (rep>0)*single,(rep>0)*covered,(rep>0)*loose,(r[12]>0)*single,r[30]/(cells+.01));
    const int copies=s.skipped, paired=32-copies, dispute=s.clashes, tip=f.tip==0 || f.tip==9;
    d.add(32,64-copies,copies,paired,dispute,length-n,length,tip,copies>0,paired==0,
          paired>20,double(dispute)/(paired+1),dispute==0,copies/33.,double(single)/(1+copies),
          single*(paired==0),single*(paired>20),rep*(paired>20),tip*rep,tip*single,copies*rep,
          copies*single,rep>1,(diff<=5)*paired,u*(paired==0),u*(paired>20));
    const bool repeat=e.tip==0, hit=e.y==e.pa, opp=e.y!=e.pa && e.y!=e.pb;
    const bool late=f.y==f.pa, deny=f.y!=f.pa && f.y!=f.pb;
    const auto p=prior.lead, mid=prior.middle;
    const auto a=prior.observations;
    d.add(repeat,hit,opp,p.a==r[0],mid.a==r[0],a.single>0,repeat&&a.single&&hit,
          repeat&&a.single&&opp,true,late,deny,!late,repeat&&hit&&deny,repeat&&opp&&deny,
          opp&&late,tip&&deny,tip&&late,mid.gap-p.gap,gap-mid.gap,rep-a.repeated,
          single-a.single,a.repeated,a.covered,p.gap);
    if (d.n != 121) return -1;
    const double h = models.hidden.score(d.x);
    return h + (1-h)*models.other.score(d.x);
}

DEVICE inline double jointRisk(const Models &models, const Summary &summary, const Prior &prior,
                               const Event &e, const Event &f, const Context &ctx) {
    const auto *r=summary.r;
    const auto *x=summary.extra;
    const int gap=r[2],loss=r[3],g=smaller(gap,5);
    const bool c=e.y==e.pa, b=f.y==f.pa, deny=!c&&e.y!=e.pb, last=!b&&f.y!=f.pb;
    const bool fresh=x[15]>0, supported=x[16]>0;
    const auto p=prior.lead, mid=prior.middle;
    const auto a=prior.observations;
    Design d;
    // The historical joint design took log1p of an int16 column in float32.
    d.add(gap==0,gap==1,gap==2,gap>=3,gap>5,g,float(log1p(double(gap))),
          smaller(24,loss),loss>=7,loss>=10,loss>=13,loss>=16,r[4],r[4]==0,r[4]==1,
          r[5],r[7],r[8],r[9],r[10],r[11],r[12],r[13],r[14],r[14]==0,r[14]<=3,
          r[23],r[24],r[26],larger(-400,smaller(600,r[31])),p.gap,a.single,a.repeated,
          mid.gap,p.a==r[0],mid.a==r[0],c,b,deny,last,gap<=1&&loss>8,fresh,x[15]>1,
          supported,a.single>0&&c,a.single>0&&deny,r[25]>0,r[26]>0,r[26]>1,r[24]>0&&supported);
    for (int k = 0; k < 42; ++k) d.add(x[k]);
    const double u=ctx.clash,v=ctx.known,w=ctx.error;
    d.add(u,v,w,u*w,u*v,v*w,w*w,u/(1.01-v));
    const double signals[] = {double(g),double(gap<=1),double(loss),double(r[4]),double(r[9]),
        double(r[14]<=3),double(r[24]),x[1],x[5],x[9],x[15],x[16],x[27],x[30],x[33],x[35],
        x[37],x[41],double(fresh),double(supported)};
    for (double signal : signals) d.add(signal*u,signal*v,signal*w);
    return d.n == 160 ? models.joint.score(d.x) : -1;
}

DEVICE inline Prediction score(const Models &models, const Likelihood &likelihood,
                               const Menu &m, const Start &s, const Context &ctx,
                               const Cells &c, const Event *h, int t, Leaders lead, const Prior &prior) {
    Summary summary{};
    summarize(m,s,c,h,t,lead,likelihood,summary);
    double old = splitRisk(models,s,summary,prior,h[t-2],h[t-1],t);
    double risk = jointRisk(models,summary,prior,h[t-2],h[t-1],ctx);
    return {lead.a,lead.b,lead.gap,old,risk};
}
} // namespace cycles
