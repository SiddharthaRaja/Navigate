#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
typedef int64_t i64; typedef int32_t i32;
// same result as topk, but documents are scored in blocks that fit the cache, and anything below the running K-th best is skipped
extern "C" void topk(i64 nq,const i64*qp,const i32*qi,const float*qv,const i64*tp,const i32*ti,const float*tv,i64 N,const i32*bid,const i32*cell,const uint8_t*ismap,
   const i32*qb,const i32*qc,const uint8_t*cold,int K,float mins,i32*oi,float*ov,i32*on){
 const i64 B=32768; typedef std::pair<float,i32> P; auto cmp=[](const P&x,const P&y){return x.first>y.first||(x.first==y.first&&x.second<y.second);};
 #pragma omp parallel
 { std::vector<float> acc(B+16,0.f); std::vector<P> c; std::vector<i64> pt; size_t cap=(size_t)K*4+64;
  #pragma omp for schedule(dynamic,64)
  for(i64 q=0;q<nq;q++){ c.clear(); int nt=qp[q+1]-qp[q]; pt.resize(nt); for(int t=0;t<nt;t++) pt[t]=tp[qi[qp[q]+t]]; float thr=mins;
   for(i64 b0=0;b0<N;b0+=B){ i64 b1=std::min(N,b0+B); float*A=acc.data()-b0; bool any=false;
    for(int t=0;t<nt;t++){ i64 a=pt[t],e=tp[qi[qp[q]+t]+1]; float w=qv[qp[q]+t]; if(a<e&&ti[a]<b1){ any=true; while(a<e&&ti[a]<b1){ A[ti[a]]+=w*tv[a]; a++; } pt[t]=a; } }
    if(!any) continue; i64 n=b1-b0; float*z=acc.data();
    for(i64 i=0;i<n;i+=16){ float m=0; for(int j=0;j<16;j++) m=m>z[i+j]?m:z[i+j]; if(m>=thr) for(int j=0;j<16&&i+j<n;j++){ float s=z[i+j]; if(s<thr) continue; i32 d=b0+i+j; if(bid[d]==qb[q]||(cold[q]&&cell[d]==qc[q]&&!ismap[d])) continue; c.push_back({s,d}); } }
    std::memset(z,0,sizeof(float)*(n+16)); if(c.size()>cap){ std::nth_element(c.begin(),c.begin()+K-1,c.end(),cmp); thr=std::max(thr,c[K-1].first); c.resize(K); } }
   int m=std::min<size_t>(K,c.size()); if((int)c.size()>m) std::nth_element(c.begin(),c.begin()+m,c.end(),cmp); std::sort(c.begin(),c.begin()+m,cmp); for(int k=0;k<m;k++){oi[q*K+k]=c[k].second; ov[q*K+k]=c[k].first;} on[q]=m; } } }
