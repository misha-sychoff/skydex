// N343 ast.cpp : vse izvestnye asteroidy, kotorye v kazhduyu noch' pochti stoyali na meste. RK8 (Dormand-Prince), DE440, Ceres-Pallas-Vesta, popravka OTO
// g++ -O3 -march=native -ffast-math -fno-finite-math-only -shared -fPIC ast.cpp -o ast.so -lpthread
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
using namespace std; typedef double D; typedef float F;
static const int B=256, NP=13; // NP: vozmushchayushchie tela krome Solnca: 10 planet i Luna + 3 asteroida
struct Str{int32_t n; int32_t id; int32_t ra,de; F vra,vde,ara,ade,dist,V;};
struct Par{const D*A;const D*Bk;const D*pl;const D*sv;const D*gm;D h;int N;};
// uskorenie bloka: x[3][B], v[3][B] barycentricheskie; p - mesta tel (Solnce pervoe) na etoj stadii
static inline void usk(const D x[3][B],const D v[3][B],const D*p,const D*sv,const D*gm,D a[3][B]){
    const D C2=29979063823.897617; // (c v a.e./sut)^2
    const D g0=gm[0],q=g0/C2; D sx=p[0],sy=p[1],sz=p[2];
    #pragma GCC ivdep
    for(int i=0;i<B;i++){ D X=x[0][i]-sx,Y=x[1][i]-sy,Z=x[2][i]-sz,u=v[0][i]-sv[0],w=v[1][i]-sv[1],t=v[2][i]-sv[2]; D r2=X*X+Y*Y+Z*Z,r=sqrt(r2),i3=1/(r2*r),c=4*g0/r-(u*u+w*w+t*t),d=4*(X*u+Y*w+Z*t),k=-g0*i3+q*i3*c,m=q*i3*d; a[0][i]=k*X+m*u; a[1][i]=k*Y+m*w; a[2][i]=k*Z+m*t; }
    F S[3][B]; memset(S,0,sizeof S);
    for(int j=1;j<=NP;j++){ D X=p[3*j],Y=p[3*j+1],Z=p[3*j+2]; F g=(F)gm[j];
        #pragma GCC ivdep
        for(int i=0;i<B;i++){ F e=(F)(X-x[0][i]),f=(F)(Y-x[1][i]),h=(F)(Z-x[2][i]); F r2=e*e+f*f+h*h+1e-10f; F k=g/(r2*sqrtf(r2)); S[0][i]+=k*e; S[1][i]+=k*f; S[2][i]+=k*h; } }
    for(int c=0;c<3;c++) for(int i=0;i<B;i++) a[c][i]+=S[c][i];
}
static void shag(const Par&P,int n,D X[3][B],D V[3][B],D a0[3][B],D X1[3][B],D V1[3][B],D a1[3][B]){
    static thread_local D kx[12][3][B],kv[12][3][B]; D x[3][B],v[3][B]; memcpy(kx[0],V,sizeof x); memcpy(kv[0],a0,sizeof x);
    for(int q=1;q<12;q++){ for(int c=0;c<3;c++){ for(int i=0;i<B;i++) x[c][i]=v[c][i]=0; for(int j=0;j<q;j++){ D a=P.A[q*12+j]; if(a==0) continue; for(int i=0;i<B;i++){ x[c][i]+=a*kx[j][c][i]; v[c][i]+=a*kv[j][c][i]; } } for(int i=0;i<B;i++){ x[c][i]=X[c][i]+P.h*x[c][i]; v[c][i]=V[c][i]+P.h*v[c][i]; } }
        memcpy(kx[q],v,sizeof x); usk(x,v,P.pl+(size_t(n)*13+q)*3*(NP+1),P.sv+(size_t(n)*13+q)*3,P.gm,kv[q]); }
    for(int c=0;c<3;c++){ for(int i=0;i<B;i++) x[c][i]=v[c][i]=0; for(int j=0;j<12;j++){ D b=P.Bk[j]; if(b==0) continue; for(int i=0;i<B;i++){ x[c][i]+=b*kx[j][c][i]; v[c][i]+=b*kv[j][c][i]; } } for(int i=0;i<B;i++){ X1[c][i]=X[c][i]+P.h*x[c][i]; V1[c][i]=V[c][i]+P.h*v[c][i]; } }
    usk(X1,V1,P.pl+(size_t(n)*13+12)*3*(NP+1),P.sv+(size_t(n)*13+12)*3,P.gm,a1);
}
extern "C" {
// traektorii neskol'kih krupnyh asteroidov na vseh stadiyah: out [N*13*3*k]; pl bez nih (ih stroki nuli, massy nul')
void krupnye(int k,const D*x0,const D*v0,int N,D h,const D*A,const D*Bk,const D*C,const D*pl,const D*sv,const D*gm,D*out){
    Par P{A,Bk,pl,sv,gm,h,N}; static D X[3][B],V[3][B],a0[3][B],X1[3][B],V1[3][B],a1[3][B]; for(int i=0;i<B;i++) for(int c=0;c<3;c++){ int j=i<k?i:0; X[c][i]=x0[3*j+c]; V[c][i]=v0[3*j+c]; }
    usk(X,V,pl,sv,gm,a0);
    for(int n=0;n<N;n++){ shag(P,n,X,V,a0,X1,V1,a1); for(int q=0;q<13;q++){ D s=q<12?C[q]:1,s2=s*s,s3=s2*s,s4=s3*s,s5=s4*s; for(int i=0;i<k;i++) for(int c=0;c<3;c++) out[((size_t(n)*13+q)*k+i)*3+c]=(1-10*s3+15*s4-6*s5)*X[c][i]+h*(s-6*s3+8*s4-3*s5)*V[c][i]+h*h*(.5*s2-1.5*s3+1.5*s4-.5*s5)*a0[c][i]+(10*s3-15*s4+6*s5)*X1[c][i]+h*(-4*s3+7*s4-3*s5)*V1[c][i]+h*h*(.5*s3-s4+.5*s5)*a1[c][i]; }
        memcpy(X,X1,sizeof X); memcpy(V,V1,sizeof V); memcpy(a0,a1,sizeof a0); } }
// osnovnoj schet. nochi: tn - vremya (sut ot epohi, ubyvaet, otricatel'noe), zem[m][3][3] - Zemlya v tri momenta (-0.2,0,+0.2 sut), sol[m][3] - Solnce. Vozvrashchaet chislo strok, sami stroki berutsya vzyat'()
static vector<vector<Str>> RZ;
int64_t schet(int64_t na,const D*x0,const D*v0,const F*H,const F*G,const int32_t*id,int N,D h,const D*A,const D*Bk,const D*pl,const D*sv,const D*gm,int M,const D*tn,const D*zem,const D*sol,F Vmx,F vmx,F demin,int pot){
    Par P{A,Bk,pl,sv,gm,h,N}; int64_t nb=(na+B-1)/B; atomic<int64_t> oc(0); RZ.assign(pot,{}); vector<thread> T; const D CL=173.14463267424034;
    auto rab=[&](int w){ vector<Str>&R=RZ[w]; static thread_local D X[3][B],V[3][B],a0[3][B],X1[3][B],V1[3][B],a1[3][B];
        for(int64_t b;(b=oc++)<nb;){ int64_t o=b*B; for(int i=0;i<B;i++){ int64_t j=min(o+i,na-1); for(int c=0;c<3;c++){ X[c][i]=x0[3*j+c]; V[c][i]=v0[3*j+c]; } }
            usk(X,V,pl,sv,gm,a0); int m=0; while(m<M&&tn[m]>0) m++;
            for(int n=0;n<N&&m<M;n++){ shag(P,n,X,V,a0,X1,V1,a1); D ta=h*n;
                for(;m<M&&tn[m]>=ta+h;m++){ static thread_local F r0[B],dl[B],ks[B]; static thread_local D U[3][3][B]; 
                    for(int k=0;k<3;k++){ D s=(tn[m]+(k-1)*.2-ta)/h,s2=s*s,s3=s2*s,s4=s3*s,s5=s4*s,c0=1-10*s3+15*s4-6*s5,c1=h*(s-6*s3+8*s4-3*s5),c2=h*h*(.5*s2-1.5*s3+1.5*s4-.5*s5),c3=10*s3-15*s4+6*s5,c4=h*(-4*s3+7*s4-3*s5),c5=h*h*(.5*s3-s4+.5*s5); const D*E=zem+(size_t(m)*3+k)*3,*So=sol+3*m;
                        #pragma GCC ivdep
                        for(int i=0;i<B;i++){ D p[3]; D x=c0*X[0][i]+c1*V[0][i]+c2*a0[0][i]+c3*X1[0][i]+c4*V1[0][i]+c5*a1[0][i],y=c0*X[1][i]+c1*V[1][i]+c2*a0[1][i]+c3*X1[1][i]+c4*V1[1][i]+c5*a1[1][i],z=c0*X[2][i]+c1*V[2][i]+c2*a0[2][i]+c3*X1[2][i]+c4*V1[2][i]+c5*a1[2][i];
                            D u=V[0][i]+(V1[0][i]-V[0][i])*s,v=V[1][i]+(V1[1][i]-V[1][i])*s,w_=V[2][i]+(V1[2][i]-V[2][i])*s; D ex=x-E[0],ey=y-E[1],ez=z-E[2],t=sqrt(ex*ex+ey*ey+ez*ez)/CL; ex-=u*t; ey-=v*t; ez-=w_*t; D d=sqrt(ex*ex+ey*ey+ez*ez); U[k][0][i]=ex/d; U[k][1][i]=ey/d; U[k][2][i]=ez/d;
                            if(k==1){ D hx=x-So[0],hy=y-So[1],hz=z-So[2],r=sqrt(hx*hx+hy*hy+hz*hz); r0[i]=(F)r; dl[i]=(F)d; ks[i]=(F)((hx*ex+hy*ey+hz*ez)/(r*d)); } } }
                    for(int i=0;i<B;i++){ if(o+i>=na) break; if(U[1][2][i]<demin) continue; D ux=U[2][0][i]-U[0][0][i],uy=U[2][1][i]-U[0][1][i],uz=U[2][2][i]-U[0][2][i]; D sk=sqrt(ux*ux+uy*uy+uz*uz)*206264.806/9.6; if(sk>vmx) continue; // "/chas za 9.6 chasa
                        int64_t j=o+i; F c=min(1.f,max(-1.f,ks[i])),tp=sqrtf(max(0.f,(1-c)/(1+c+1e-9f))); F f1=expf(-3.33f*powf(tp,.63f)),f2=expf(-1.87f*powf(tp,1.22f)); F Vm=H[j]+5*log10f(r0[i]*dl[i])-2.5f*log10f((1-G[j])*f1+G[j]*f2); if(!(Vm<Vmx)) continue;
                        Str q; q.n=m; q.id=id[j]; D ra[3],de[3]; for(int k=0;k<3;k++){ ra[k]=atan2(U[k][1][i],U[k][0][i])*57.29577951308232; de[k]=asin(U[k][2][i])*57.29577951308232; } D cd=cos(de[1]/57.29577951308232); auto w1=[](D x){ return x-360*floor(x/360+.5); }; D a=w1(ra[0]-ra[1])*cd*3600,c_=w1(ra[2]-ra[1])*cd*3600,e=(de[0]-de[1])*3600,g=(de[2]-de[1])*3600; if(ra[1]<0) ra[1]+=360;
                        q.ra=(int32_t)llround((ra[1]-180)*1e7); q.de=(int32_t)llround(de[1]*1e7); q.vra=(F)((c_-a)/.4); q.vde=(F)((g-e)/.4); q.ara=(F)((c_+a)/.04); q.ade=(F)((g+e)/.04); q.dist=dl[i]; q.V=Vm; R.push_back(q); } }
                memcpy(X,X1,sizeof X); memcpy(V,V1,sizeof V); memcpy(a0,a1,sizeof a0); } } };
    for(int w=0;w<pot;w++) T.emplace_back(rab,w); for(auto&t:T) t.join(); int64_t s=0; for(auto&r:RZ) s+=r.size(); return s; }
void vzyat(Str*o){ for(auto&r:RZ){ if(!r.empty()) memcpy(o,r.data(),r.size()*sizeof(Str)); o+=r.size(); } RZ.clear(); }
}
