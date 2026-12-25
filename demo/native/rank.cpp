// Search + re-ranker features, same definitions as retrieval.py / rr.py
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <omp.h>
#include "rapidfuzz.hpp"
extern "C" void dens(int,const float*,const float*,const float*,float*,float*,int*);
typedef int64_t i64; typedef int32_t i32;
static inline double dist2(double a,double b){ return std::sqrt(a*a+b*b); }
extern "C" void topk(i64 nq,const i64*qp,const i32*qi,const float*qv,const i64*tp,const i32*ti,const float*tv,i64 N,const i32*bid,const i32*cell,const uint8_t*ismap,
   const i32*qb,const i32*qc,const uint8_t*cold,int K,float mins,i32*oi,float*ov,i32*on){
 #pragma omp parallel
 { std::vector<float> acc(N,0.f); std::vector<i32> hit; hit.reserve(N); std::vector<std::pair<float,i32>> c;
  #pragma omp for schedule(dynamic,64)
  for(i64 q=0;q<nq;q++){ hit.clear(); c.clear();
   for(i64 a=qp[q];a<qp[q+1];a++){ float w=qv[a]; i32 f=qi[a]; for(i64 b=tp[f];b<tp[f+1];b++){ i32 d=ti[b]; if(acc[d]==0.f) hit.push_back(d); acc[d]+=w*tv[b]; } }
   for(i32 d:hit){ float s=acc[d]; acc[d]=0.f; if(s<mins) continue; if(bid[d]==qb[q]) continue; if(cold[q]&&cell[d]==qc[q]&&!ismap[d]) continue; c.push_back({s,d}); }
   int m=std::min<i64>(K,c.size()); auto cmp=[](const std::pair<float,i32>&x,const std::pair<float,i32>&y){return x.first>y.first||(x.first==y.first&&x.second<y.second);};
   if((i64)c.size()>m) std::nth_element(c.begin(),c.begin()+m,c.end(),cmp); std::sort(c.begin(),c.begin()+m,cmp);
   for(int k=0;k<m;k++){oi[q*K+k]=c[k].second; ov[q*K+k]=c[k].first;} on[q]=m; } } }
struct T{ const i64*wp; const i32*w; const i64*sp; const char*s; const i32*h0; const i32*h1; const i32*rd; const i32*pin; const double*la; const double*lo; };
extern "C" void feats(i64 nq,int K,const i32*oi,const float*ov,const i32*on,const i64*off,
   const i64*wp,const i32*w,const i64*sp,const char*s,const i32*h0,const i32*h1,const i32*rd,const i32*pin,const double*la,const double*lo,const uint8_t*src,
   const i64*qwp,const i32*qw,const i64*qsp,const char*qs,const i32*qh0,const i32*qh1,const i32*qrd,const i32*qpin,const double*pla,const double*plo,
   const i32*pn,const double*pll,int KP,const float*idf,const uint8_t*alpha,const float*ctot,float*X){
 const float NANF=std::nanf(""); const int NF=23;
 #pragma omp parallel
 { std::vector<float> xx(K),yy(K),s2(K),c1(K),c5(K); std::vector<int> n1(K);
 #pragma omp for schedule(dynamic,64)
 for(i64 q=0;q<nq;q++){ int n=on[q]; if(!n) continue; const i32*ix=oi+q*K; const float*sv=ov+q*K; float*O=X+off[q]*NF;
  std::string_view Q(qs+qsp[q],qsp[q+1]-qsp[q]); rapidfuzz::fuzz::CachedTokenSetRatio<char> TS(Q); rapidfuzz::fuzz::CachedPartialRatio<char> PR(Q);
  float tot=0; i64 a0=qwp[q],a1=qwp[q+1]; for(i64 a=a0;a<a1;a++) tot+=idf[qw[a]]; if(tot==0) tot=1;
  double la0=la[ix[0]],lo0=lo[ix[0]];
  for(int k=0;k<n;k++){ xx[k]=(la[ix[k]]-la0)*111195; yy[k]=(lo[ix[k]]-lo0)*106100; s2[k]=sv[k]*sv[k]; }
  dens(n,xx.data(),yy.data(),s2.data(),c1.data(),c5.data(),n1.data());
  bool hp=qpin[q]>=0&&!std::isnan(pla[q]);
  for(int k=0;k<n;k++){ i32 j=ix[k]; float*o=O+k*NF; float ovl=0,mx=0; i64 a=a0,b=wp[j],b1=wp[j+1];
   while(a<a1&&b<b1){ if(qw[a]==w[b]){ float t=idf[qw[a]]; ovl+=t; if(alpha[qw[a]]) mx=std::max(mx,t); a++;b++; } else if(qw[a]<w[b]) a++; else b++; }
   std::string_view C(s+sp[j],sp[j+1]-sp[j]); float dp=hp?dist2((la[j]-pla[q])*111195,(lo[j]-plo[q])*106100):NANF;
   o[0]=k;o[1]=sv[k];o[2]=sv[k]/sv[0];o[3]=ovl/tot;o[4]=ovl/(ctot[j]>0?ctot[j]:1);o[5]=TS.similarity(C);o[6]=PR.similarity(C);
   o[7]=(qh0[q]>=0&&h0[j]>=0)?qh0[q]==h0[j]:NANF;o[8]=(qh0[q]>=0&&h0[j]>=0)?qh1[q]==h1[j]:NANF;o[9]=(qrd[q]>=0&&rd[j]>=0)?qrd[q]==rd[j]:NANF;o[10]=(qpin[q]>=0&&pin[j]>=0)?qpin[q]==pin[j]:NANF;
   o[11]=qpin[q]>=0?(dp>4000?1.f:0.f):NANF;o[12]=c1[k];o[13]=c5[k];o[14]=n1[k];o[15]=dp;
   float d1=NANF,dm=NANF; int np=0; for(int p=0;p<pn[q];p++){ float d=dist2((la[j]-pll[(q*KP+p)*2])*111195,(lo[j]-pll[(q*KP+p)*2+1])*106100); if(p==0) d1=d; dm=p==0?d:std::min(dm,d); np+=d<=500; }
   o[16]=d1;o[17]=dm;o[18]=np;o[19]=src[j]==1;o[20]=src[j]==2;o[21]=a1-a0;o[22]=mx; } } } }
// order by score, drop anything within 100 m of a kept one, keep 10
extern "C" void spread(i64 nq,int K,const i32*oi,const i32*on,const i64*off,const double*sc,const double*la,const double*lo,int keepn,double gap,i32*out){
 #pragma omp parallel for schedule(dynamic,256)
 for(i64 q=0;q<nq;q++){ int n=on[q]; const double*z=sc+off[q]; std::vector<int> o(n); for(int k=0;k<n;k++) o[k]=k; std::stable_sort(o.begin(),o.end(),[&](int a,int b){return z[a]>z[b];});
  int m=0; for(int k:o){ i32 j=oi[q*K+k]; bool ok=true; for(int r=0;r<m;r++){ i32 v=oi[q*K+out[q*keepn+r]]; if(dist2((la[j]-la[v])*111195,(lo[j]-lo[v])*106100)<=gap){ok=false;break;} } if(ok) out[q*keepn+m++]=k; if(m==keepn) break; }
  for(;m<keepn;m++) out[q*keepn+m]=-1; } }

// merge letter candidates (K1) with word candidates (K2): letters first, then words not already there. bm = score / best, bmr = rank, NaN when absent
extern "C" void merge(i64 nq,int K1,int K2,const i32*ai,const float*av,const i32*an,const i32*bi,const float*bv,const i32*bn,i32*oi,float*ov,i32*on,float*bm,float*bmr){
 int K=K1+K2; const float N=std::nanf("");
 #pragma omp parallel for schedule(static)
 for(i64 q=0;q<nq;q++){ int m=an[q]; i32*o=oi+q*K; for(int k=0;k<m;k++){o[k]=ai[q*K1+k]; ov[q*K+k]=av[q*K1+k]; bm[q*K+k]=N; bmr[q*K+k]=N;} int m0=m;
  for(int k=0;k<bn[q];k++){ i32 j=bi[q*K2+k]; int p=-1; for(int r=0;r<m0;r++) if(o[r]==j){p=r;break;} if(p<0){p=m++; o[p]=j; ov[q*K+p]=0;} bm[q*K+p]=bv[q*K2+k]/bv[q*K2]; bmr[q*K+p]=k; } on[q]=m; } }
// vote: p = softmax(score/T); winner = largest sum p*exp(-(d/R)^2). also the share of p within 300 m of the winner, and p of each candidate
extern "C" void vote(i64 nq,int K,const i32*oi,const i32*on,const i64*off,const double*sc,const double*la,const double*lo,double T,double R,i32*win,float*mass,float*p){
 #pragma omp parallel
 { std::vector<float> x(K),y(K),w(K);
 #pragma omp for schedule(dynamic,256)
 for(i64 q=0;q<nq;q++){ int n=on[q]; win[q]=-1; mass[q]=0; if(!n) continue; const double*s=sc+off[q]; double mx=-1e18,t=0; for(int k=0;k<n;k++) mx=std::max(mx,s[k]); for(int k=0;k<n;k++){ w[k]=std::exp((s[k]-mx)/T); t+=w[k]; }
  for(int k=0;k<n;k++){ w[k]/=t; p[off[q]+k]=w[k]; i32 j=oi[q*K+k]; x[k]=(la[j]-la[oi[q*K]])*111195; y[k]=(lo[j]-lo[oi[q*K]])*106100; }
  float best=-1; int bk=0; float ir=1/(R*R); for(int k=0;k<n;k++){ float a=0; float xk=x[k],yk=y[k];
    #pragma omp simd reduction(+:a)
    for(int j=0;j<n;j++) a+=w[j]*std::exp(-((x[j]-xk)*(x[j]-xk)+(y[j]-yk)*(y[j]-yk))*ir);
    if(a>best){best=a;bk=k;} }
  float ms=0; for(int j=0;j<n;j++) if((x[j]-x[bk])*(x[j]-x[bk])+(y[j]-y[bk])*(y[j]-y[bk])<=90000.f) ms+=w[j]; win[q]=bk; mass[q]=ms; } } }
