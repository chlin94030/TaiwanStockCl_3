/* KOSTO 3.49.6 — QS 核 fixed-b t 統計量臨界值正式校準（取代 r349.calibrate 的小樣本試算）
 *   gcc -O3 -march=native -ffast-math -fopenmp qs_calibrate.c -o qs_calibrate -lm
 *   ./qs_calibrate <mode: cal|ver> <n_per_cell> <seed> [c1 c2 c3]
 * 統計量與 kosto/r349.py 的 qs_t 相同：mean / sqrt(LRV/T)，LRV = g0 + 2*sum_{j>=1} w_j g_j，w = QS(j/(bT))，b=0.2，T=735。
 * 12 種零假說情境與 r349.calibrate 相同：重疊 k∈{1,5,20,40,60} × {常態, t(4)/√2}，另加 k=20 與 k=1 的波動叢聚。
 * cal：每格輸出 1-0.9α 分位數（α=1/60,1/40,1/20），臨界值＝12 格最大；ver：以另一組亂數量每格在既定臨界值下的實際拒絕率。 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#define T 735
#define KMAX 60
typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nxt(rng_t*r){uint64_t*s=r->s,res=rotl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return res;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void seed(rng_t*r,uint64_t a,uint64_t b,uint64_t c){uint64_t x=a*1000003ULL+b*7919ULL+c*104729ULL+12345;for(int i=0;i<4;i++)r->s[i]=sm(&x);}
static inline double unif(rng_t*r){return ((nxt(r)>>11)+0.5)*(1.0/9007199254740992.0);}
static void normals(rng_t*r,double*o,int n){for(int i=0;i<n;i+=2){double a=sqrt(-2*log(unif(r))),p=6.283185307179586*unif(r);o[i]=a*cos(p);if(i+1<n)o[i+1]=a*sin(p);}}
static float W[T];
static double stat(const double*x){
  double m=0;for(int i=0;i<T;i++)m+=x[i];m/=T;
  float u[T] __attribute__((aligned(64)));for(int i=0;i<T;i++)u[i]=(float)(x[i]-m);
  double g0=0;for(int i=0;i<T;i++)g0+=(double)u[i]*u[i];
  double acc=0;
  for(int j=1;j<T;j++){float s=0;const float*a=u,*b=u+j;int n=T-j;
    #pragma omp simd reduction(+:s)
    for(int i=0;i<n;i++)s+=a[i]*b[i];
    acc+=(double)W[j]*s;}
  double lrv=(g0+2*acc)/T;return lrv>0?m/sqrt(lrv/T):0;}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(int c,char**v){
  if(c<4){fprintf(stderr,"usage\n");return 1;}
  int ver=!strcmp(v[1],"ver");long N=atol(v[2]);uint64_t sd=strtoull(v[3],0,10);
  double crit[3]={0,0,0};if(ver)for(int i=0;i<3;i++)crit[i]=atof(v[4+i]);
  double M=0.2*T;for(int j=1;j<T;j++){double x=j/M,z=6*M_PI*x/5;W[j]=(float)(25/(12*M_PI*M_PI*x*x)*(sin(z)/z-cos(z)));}
  int K[12]={1,1,5,5,20,20,40,40,60,60,20,1},TL[12]={0,1,0,1,0,1,0,1,0,1,0,0},VL[12]={0,0,0,0,0,0,0,0,0,0,1,1};
  double al[3]={1./60,1./40,1./20},best[3]={0,0,0};
  double*S=malloc(sizeof(double)*N);
  printf("{\"mode\":\"%s\",\"n_per_cell\":%ld,\"seed\":%llu,\"T\":%d,\"b\":0.2,\"cells\":[\n",v[1],N,(unsigned long long)sd,T);
  for(int q=0;q<12;q++){int k=K[q];double t0=omp_get_wtime();
    #pragma omp parallel
    {int id=omp_get_thread_num();
     #pragma omp for schedule(static,1000)
     for(long s=0;s<N;s++){rng_t r;seed(&r,sd,q+1,s+1);double e[T+KMAX+2],x[T];int n=T+k-1;normals(&r,e,n);
       if(TL[q])for(int i=0;i<n;i++){double g=-0.5*log(unif(&r)*unif(&r));e[i]=e[i]/sqrt(g)/M_SQRT2;}
       double run=0;for(int i=0;i<k;i++)run+=e[i];double sk=1/sqrt((double)k);x[0]=run*sk;
       for(int t=1;t<T;t++){run+=e[t+k-1]-e[t-1];x[t]=run*sk;}
       if(VL[q]){double z[T+1],h=0,sg=0.2*sqrt(1-0.98*0.98);normals(&r,z,T);for(int t=1;t<T;t++){h=0.98*h+z[t]*sg;x[t]*=exp(2.5*h);}}
       S[s]=stat(x);}
     (void)id;}
    printf(" {\"k\":%d,\"t4\":%d,\"vol\":%d",k,TL[q],VL[q]);
    if(ver){long h[3]={0,0,0};for(long s=0;s<N;s++)for(int i=0;i<3;i++)h[i]+=S[s]>crit[i];
      printf(",\"reject\":[%.6f,%.6f,%.6f]",(double)h[0]/N,(double)h[1]/N,(double)h[2]/N);for(int i=0;i<3;i++)if((double)h[i]/N>best[i])best[i]=(double)h[i]/N;}
    else{qsort(S,N,sizeof(double),cmp);printf(",\"q\":[");for(int i=0;i<3;i++){double p=(1-0.9*al[i])*(N-1);long a=(long)p;double qv=S[a]+(p-a)*(S[a+1<N?a+1:a]-S[a]);
        double fx=S[(long)fmin(N-1,p+0.002*N)]-S[(long)fmax(0,p-0.002*N)];double se=sqrt(0.9*al[i]*(1-0.9*al[i])/N)*fx/0.004;
        printf("%s[%.4f,%.4f]",i?",":"",qv,se);if(qv>best[i])best[i]=qv;}printf("]");}
    printf(",\"sec\":%.1f}%s\n",omp_get_wtime()-t0,q<11?",":"");fflush(stdout);}
  printf("],\"%s\":[%.4f,%.4f,%.4f]}\n",ver?"max_reject":"crit",best[0],best[1],best[2]);return 0;}
