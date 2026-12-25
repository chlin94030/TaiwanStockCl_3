/* KOSTO 3.49.7 — 確認池檢定力（RC14 第 12 頁：不用常態近似，改用實際 QS 統計量＋Holm＋三線相關＋缺日，在「真的有訊號」時重算）
 *   gcc -O3 -march=native -ffast-math -fopenmp qs_power.c -o qs_power -lm
 *   ./qs_power <每格次數> <亂數種子> <c1> <c2> <c3>
 * 三條確認線的每日費後對數差：x_l(t)＝IR_l·σ_LR/√245＋雜訊；雜訊＝重疊 k 日的移動平均（k＝1、20），常態、t(4)、波動叢聚三種；三線兩兩相關 ρ。
 * IR＝年化平均 ÷ 用長期變異數算的年化波動。缺日＝隨機整天沒有資料，直接刪掉後計算（與正式程式相同）。
 * 判定＝Holm：最大 t 比 c1、次大比 c2、最小比 c3，遇到第一個沒過就停。臨界值沿用凍結值（T＝735、b＝0.2 校準），不因 T 不同另調。
 * 輸出：只有 H1 有訊號時 H1 過關率、三條都有同樣訊號時 H1 過關率與至少一條過關率、只比單一臨界值（1.645 級，僅供對照，不得在看到結果後改用）。 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>
#define TM 1470
#define KM 20
typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nxt(rng_t*r){uint64_t*s=r->s,res=rotl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return res;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void seed(rng_t*r,uint64_t a,uint64_t b,uint64_t c){uint64_t x=a*1000003ULL+b*7919ULL+c*104729ULL+777;for(int i=0;i<4;i++)r->s[i]=sm(&x);}
static inline double unif(rng_t*r){return ((nxt(r)>>11)+0.5)*(1.0/9007199254740992.0);}
static void normals(rng_t*r,double*o,int n){for(int i=0;i<n;i+=2){double a=sqrt(-2*log(unif(r))),p=6.283185307179586*unif(r);o[i]=a*cos(p);if(i+1<n)o[i+1]=a*sin(p);}}
static float WT[TM+1][TM];static char have[TM+1];
static void mkw(int T){if(have[T])return;double M=0.2*T;for(int j=1;j<T;j++){double x=j/M,z=6*M_PI*x/5;WT[T][j]=(float)(25/(12*M_PI*M_PI*x*x)*(sin(z)/z-cos(z)));}have[T]=1;}
static double stat(const double*x,int T){
  double m=0;for(int i=0;i<T;i++)m+=x[i];m/=T;
  float u[TM] __attribute__((aligned(64)));for(int i=0;i<T;i++)u[i]=(float)(x[i]-m);
  double g0=0;for(int i=0;i<T;i++)g0+=(double)u[i]*u[i];
  double acc=0;const float*W=WT[T];
  for(int j=1;j<T;j++){float s=0;const float*a=u,*b=u+j;int n=T-j;
    #pragma omp simd reduction(+:s)
    for(int i=0;i<n;i++)s+=a[i]*b[i];
    acc+=(double)W[j]*s;}
  double l=(g0+2*acc)/T;return l>0?m/sqrt(l/T):0;}
int main(int c,char**v){
  if(c<6)return 1;long N0=atol(v[1]);uint64_t sd=strtoull(v[2],0,10);double C[3]={atof(v[3]),atof(v[4]),atof(v[5])};
  int Ts[4]={245,490,735,1470};double IR[4]={0.5,1.0,1.5,2.0},RH[3]={0.0,0.5,0.8},MS[2]={0.0,0.05};
  for(int a=0;a<4;a++)for(int d=(int)(Ts[a]*0.85);d<=Ts[a];d++)mkw(d);
  printf("{\"n\":%ld,\"seed\":%llu,\"crit\":[%.3f,%.3f,%.3f],\"cells\":[\n",N0,(unsigned long long)sd,C[0],C[1],C[2]);int first=1,cell=0;
  for(int noise=0;noise<4;noise++)for(int a=0;a<4;a++)for(int r=0;r<3;r++)for(int ms=0;ms<2;ms++){
    if(noise>0&&(Ts[a]!=735||r!=1||ms!=1))continue;            /* 主表：常態、k=1；其餘雜訊型態只看基準格（735 日、相關 0.5、缺 5%） */
    if(noise==0&&ms==1&&r!=1)continue;
    int T0=Ts[a],k=(noise==1)?20:1,t4=(noise==2),vol=(noise==3);cell++;
    long N=T0==1470?N0/4:N0,h1[4]={0},a1[4]={0},any[4]={0},sg[4]={0},fw=0;
    #pragma omp parallel for schedule(dynamic,200) reduction(+:h1[:4],a1[:4],any[:4],sg[:4],fw)
    for(long s=0;s<N;s++){rng_t R;seed(&R,sd,cell,s+1);double e[4][TM+KM+2],x[3][TM];int n=T0+k-1;
      for(int q=0;q<4;q++)normals(&R,e[q],n);
      if(t4)for(int i=0;i<n;i++){double g=-0.5*log(unif(&R)*unif(&R)),f=1/sqrt(g)/M_SQRT2;for(int q=0;q<4;q++)e[q][i]*=f;}
      double cr=sqrt(RH[r]),ci=sqrt(1-RH[r]);char keep[TM];int T=0;for(int t=0;t<T0;t++){keep[t]=unif(&R)>=MS[ms];T+=keep[t];}
      if(T<(int)(T0*0.85))T=0;
      double hv[TM];if(vol){double z[TM+1],h=0,g=0.2*sqrt(1-0.98*0.98);normals(&R,z,T0);for(int t=0;t<T0;t++){h=0.98*h+z[t]*g;hv[t]=exp(2.5*h);}}
      double lr=sqrt((double)k);                                /* 重疊 k 日、單位日變異 → 長期標準差 √k */
      double vv=1;if(vol){double q=0;for(int t=0;t<T0;t++)q+=hv[t]*hv[t];vv=sqrt(q/T0);}
      double st0[3];double mu1=lr*vv/sqrt(245.0);
      for(int l=0;l<3;l++){double run=0,y[TM+KM+2];for(int i=0;i<n;i++)y[i]=cr*e[3][i]+ci*e[l][i];for(int i=0;i<k;i++)run+=y[i];double sk=1/sqrt((double)k);int o=0;
        for(int t=0;t<T0;t++){if(t)run+=y[t+k-1]-y[t-1];double z=run*sk*(vol?hv[t]:1);if(keep[t])x[l][o++]=z;}}
      if(T==0)continue;
      /* 平均平移不改變 LRV：先算沒有訊號的 t 與每單位平均對應的 t 增量 */
      double inc[3];for(int l=0;l<3;l++){double m=0;for(int i=0;i<T;i++)m+=x[l][i];m/=T;double t=stat(x[l],T);st0[l]=t;inc[l]=m!=0?t/m:0;}
      double z0[3]={st0[0],st0[1],st0[2]};int b0=0;double w=fmax(z0[0],fmax(z0[1],z0[2]));if(w>C[0])b0=1;fw+=b0;
      for(int q=0;q<4;q++){double d=IR[q]*mu1;
        double A[3]={st0[0]+d*inc[0],st0[1],st0[2]},B[3]={st0[0]+d*inc[0],st0[1]+d*inc[1],st0[2]+d*inc[2]};
        for(int u=0;u<2;u++){double*Z=u?B:A;int rk=0;for(int l=1;l<3;l++)rk+=Z[l]>Z[0];int ok=1;double so[3]={Z[0],Z[1],Z[2]};
          for(int i=0;i<2;i++)for(int j=i+1;j<3;j++)if(so[j]>so[i]){double t=so[i];so[i]=so[j];so[j]=t;}
          for(int i=0;i<=rk;i++)ok&=so[i]>C[i];
          if(u){a1[q]+=ok;any[q]+=so[0]>C[0];}else h1[q]+=ok;}
        sg[q]+=A[0]>C[2];}}
    printf("%s {\"T\":%d,\"rho\":%.1f,\"missing\":%.2f,\"noise\":\"%s\",\"n\":%ld,\"familywise_null\":%.4f",first?"":",\n",T0,RH[r],MS[ms],noise==0?"normal":noise==1?"overlap20":noise==2?"t4":"volcluster",N,(double)fw/N);first=0;
    for(int q=0;q<4;q++)printf(",\"ir%.1f\":{\"h1_only\":%.4f,\"h1_all\":%.4f,\"any_all\":%.4f,\"single\":%.4f}",IR[q],(double)h1[q]/N,(double)a1[q]/N,(double)any[q]/N,(double)sg[q]/N);
    printf("}");fflush(stdout);}
  printf("\n]}\n");return 0;}
