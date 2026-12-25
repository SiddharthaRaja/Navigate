#include <cstdint>
#include <cmath>
#include <vector>
#include <omp.h>
// QuickScorer for trees of up to 32 leaves. Nodes of a feature sorted by threshold; a node is "false" when x > threshold
extern "C" void qs(int64_t n,int nf,const float*X,int nt,const int*fp,const double*thr,const int*tree,const uint32_t*mask,const int*np_,const int*ntree,const uint32_t*nmask,const double*leaf,double*out){
 #pragma omp parallel
 { std::vector<uint32_t> v(nt);
  #pragma omp for schedule(static)
  for(int64_t i=0;i<n;i++){ for(auto&z:v) z=0xffffffffu; const float*x=X+i*nf;
   for(int f=0;f<nf;f++){ float u=x[f]; if(u!=u){ for(int a=np_[f];a<np_[f+1];a++) v[ntree[a]]&=nmask[a]; } else { double w=u; for(int a=fp[f];a<fp[f+1]&&thr[a]<w;a++) v[tree[a]]&=mask[a]; } }
   double s=0; for(int t=0;t<nt;t++) s+=leaf[t*32+__builtin_ctz(v[t])]; out[i]=s; } } }
