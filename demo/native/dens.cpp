#include <cmath>
extern "C" void dens(int n,const float*xx,const float*yy,const float*s2,float*c1,float*c5,int*n1){
 for(int k=0;k<n;k++){ float a=0,b=0; int m=0; float x=xx[k],y=yy[k];
  #pragma omp simd reduction(+:a,b,m)
  for(int j=0;j<n;j++){ float d=std::sqrt((xx[j]-x)*(xx[j]-x)+(yy[j]-y)*(yy[j]-y)); a+=std::exp(-d/150.f)*s2[j]; b+=std::exp(-d/500.f)*s2[j]; m+=d<=150.f; }
  c1[k]=a-s2[k]; c5[k]=b-s2[k]; n1[k]=m-1; } }
