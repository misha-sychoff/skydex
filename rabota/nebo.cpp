// N343 nebo.cpp : vsya tyazhelaya rabota karty neba na obychnyh yadrah (bez videokarty)
// g++ -O3 -march=native -ffast-math -fno-finite-math-only -shared -fPIC nebo.cpp -o nebo.so -ldeflate (ili -lz)
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <immintrin.h>
#ifdef DEFLATE
#include <libdeflate.h>
#else
#include <zlib.h>
#endif
typedef float f32;
static const f32 BAD=-1e30f;
#define BADT -9e29f
static inline uint64_t ld(const uint8_t*p){uint64_t v;memcpy(&v,p,8);return __builtin_bswap64(v);}
static inline uint32_t be32(const uint8_t*p){uint32_t v;memcpy(&v,p,4);return __builtin_bswap32(v);}
// ---------- RICE_1, 16 bit, blok 32
static int rice(const uint8_t*b,int64_t len,int nx,int16_t*o){
    uint32_t last=((uint32_t)b[0]<<8)|b[1]; uint64_t pos=16; const uint64_t mx=(uint64_t)len*8+64; int i=0;
    while(i<nx){
        int k=nx-i<32?nx-i:32; uint64_t w=ld(b+(pos>>3))<<(pos&7); int fs=(int)(w>>60)-1; pos+=4;
        if(fs<0){int16_t v=(int16_t)last; for(int j=0;j<k;j++)o[i+j]=v;}
        else if(fs==14){for(int j=0;j<k;j++){w=ld(b+(pos>>3))<<(pos&7); uint32_t d=(uint32_t)(w>>48); pos+=16; last+=(d>>1)^(0u-(d&1)); o[i+j]=(int16_t)last;}}
        else for(int j=0;j<k;j++){
            w=ld(b+(pos>>3))<<(pos&7); uint32_t z;
            if(__builtin_expect(w!=0,1)){z=__builtin_clzll(w);}
            else{z=0; uint64_t p=pos; for(;;){if(p>mx)return -1; w=ld(b+(p>>3))<<(p&7); if(w){z+=__builtin_clzll(w);break;} int v=64-(int)(p&7); z+=v; p+=v;}}
            pos+=z+1; uint32_t d;
            if(z+1+fs<=57) d=fs?(uint32_t)((w<<(z+1))>>(64-fs)):0; else {w=ld(b+(pos>>3))<<(pos&7); d=fs?(uint32_t)(w>>(64-fs)):0;}
            pos+=fs; d|=z<<fs; last+=(d>>1)^(0u-(d&1)); o[i+j]=(int16_t)last;
        }
        if(pos>mx)return -1; i+=k;
    }
    return 0;
}
extern "C" {
// kadr -> krupnye pikseli. X summa (BAD gde malo), V skol'ko godnyh iz g*g, F skol'ko s myagkim flagom
int dekod(const uint8_t*ri,int64_t nri,int64_t rtab,int64_t rheap,int rw,const uint8_t*rm,int64_t nrm,int64_t mtab,int64_t mheap,int mw,int mbyt,int mbz,int ny,int nx,int blank,f32 bs,f32 bz,int g,int plo,int mya,f32*X,uint8_t*V,uint8_t*F){
    int gy=ny/g,gx=nx/g,nn=g*g; std::vector<int16_t> r(nx+64); std::vector<uint8_t> mb((nx+64)*2); std::vector<uint16_t> m(nx+64); std::vector<int32_t> acc(nx+64); std::vector<uint8_t> c(nx+64),s(nx+64); const int16_t bl=(int16_t)blank; const uint16_t pl=(uint16_t)plo,my=(uint16_t)mya;
#ifdef DEFLATE
    struct libdeflate_decompressor*D=libdeflate_alloc_decompressor();
#endif
    int ret=0;
    for(int j=0;j<gy&&!ret;j++){
        std::fill(acc.begin(),acc.end(),0); std::fill(c.begin(),c.end(),0); std::fill(s.begin(),s.end(),0);
        for(int q=0;q<g;q++){
            int y=j*g+q; int64_t l=be32(ri+rtab+(int64_t)y*rw),o=be32(ri+rtab+(int64_t)y*rw+4)+rheap; if(o+l>nri){ret=-2;break;}
            if(rice(ri+o,l,nx,r.data())<0){ret=-1;break;}
            l=be32(rm+mtab+(int64_t)y*mw); o=be32(rm+mtab+(int64_t)y*mw+4)+mheap; if(o+l>nrm){ret=-3;break;}
#ifdef DEFLATE
            size_t act; if(libdeflate_gzip_decompress(D,rm+o,l,mb.data(),(size_t)nx*mbyt,&act)!=LIBDEFLATE_SUCCESS){ret=-4;break;}
#else
            z_stream z; memset(&z,0,sizeof z); if(inflateInit2(&z,47)!=Z_OK){ret=-4;break;} z.next_in=(Bytef*)(rm+o); z.avail_in=l; z.next_out=mb.data(); z.avail_out=nx*mbyt; int e=inflate(&z,Z_FINISH); inflateEnd(&z); if(e!=Z_STREAM_END&&e!=Z_OK&&e!=Z_BUF_ERROR){ret=-4;break;}
#endif
            if(mbyt==2){const uint16_t*p=(const uint16_t*)mb.data(); for(int x=0;x<nx;x++)m[x]=(uint16_t)(__builtin_bswap16(p[x])+(uint16_t)mbz);}
            else for(int x=0;x<nx;x++)m[x]=(uint16_t)(mb[x]+mbz);
            int16_t*R=r.data(); uint16_t*M=m.data(); int32_t*A=acc.data(); uint8_t*C=c.data(),*S=s.data();
            for(int x=0;x<nx;x++){int16_t gd=-(int16_t)(((M[x]&pl)==0)&(R[x]!=bl)); R[x]&=gd; M[x]=(uint16_t)((gd&1)|(((M[x]&my)!=0&&gd)?2:0));}
            for(int x=0;x<nx;x++)A[x]+=R[x];
            for(int x=0;x<nx;x++)C[x]+=(uint8_t)(M[x]&1);
            for(int x=0;x<nx;x++)S[x]+=(uint8_t)(M[x]>>1);
        }
        if(ret)break;
        for(int i=0;i<gx;i++){int32_t a=0;int n=0,f=0; for(int q=0;q<g;q++){a+=acc[i*g+q];n+=c[i*g+q];f+=s[i*g+q];} X[(int64_t)j*gx+i]=2*n>=nn?((f32)a/n*bs+bz)*nn:BAD; V[(int64_t)j*gx+i]=n; F[(int64_t)j*gx+i]=f;}
    }
#ifdef DEFLATE
    libdeflate_free_decompressor(D);
#endif
    return ret;
}
// ---------- fon i shum po kletkam
void kletki(const f32*X,int H,int W,int ky,int kx,int shag,f32*gm,f32*gs){
    std::vector<f32> b; b.reserve(8192);
    for(int j=0;j<ky;j++)for(int i=0;i<kx;i++){
        int y0=(int64_t)j*H/ky,y1=(int64_t)(j+1)*H/ky,x0=(int64_t)i*W/kx,x1=(int64_t)(i+1)*W/kx; b.clear();
        for(int y=y0;y<y1;y++)for(int x=x0+(shag>1?(y%shag):0);x<x1;x+=shag){f32 v=X[(int64_t)y*W+x]; if(v>BADT)b.push_back(v);}
        int n=b.size(); if(n<(y1-y0)*(x1-x0)/shag/6||n<30){gm[j*kx+i]=BAD;gs[j*kx+i]=BAD;continue;}
        std::sort(b.begin(),b.end()); int lo=0,hi=n; f32 q=0,d=0;
        for(int t=0;t<4;t++){int k=hi-lo; q=b[lo+k/2]; f32 a=b[lo+(int)(k*.1587)]; d=(b[lo+(int)(k*.8413)]-a)/2; d=std::min(d,q-a); int l2=std::lower_bound(b.begin(),b.end(),q-3*d)-b.begin(),h2=std::lower_bound(b.begin(),b.end(),q+3*d)-b.begin(); if(l2==lo&&h2==hi)break; if(h2-l2<10)break; lo=l2;hi=h2;}
        gm[j*kx+i]=q; gs[j*kx+i]=d*1.01f;
    }
}
static inline void strok(const f32*g,int ky,int kx,int H,int W,int y,f32*o,f32*tmp){ // bilinejnaya stroka iz grida
    f32 v=std::min(std::max((y+.5f)*ky/H-.5f,0.f),(f32)(ky-1)); int j=std::min((int)v,std::max(ky-2,0)); f32 fy=v-j; int j1=std::min(j+1,ky-1);
    for(int i=0;i<kx;i++)tmp[i]=g[j*kx+i]*(1-fy)+g[j1*kx+i]*fy; f32 sx=(f32)kx/W;
    for(int i=-1;i<kx;i++){ // kusok mezhdu centrami i i i+1
        int a=i<0?0:(int)std::ceil((i+.5f)/sx-.5f),b=i>=kx-1?W:(int)std::ceil((i+1.5f)/sx-.5f); a=std::max(0,std::min(a,W)); b=std::max(a,std::min(b,W)); f32 p=tmp[i<0?0:i],q=tmp[i>=kx-1?kx-1:i+1];
        for(int x=a;x<b;x++){f32 u=(x+.5f)*sx-.5f-i; u=u<0?0:(u>1?1:u); o[x]=p+(q-p)*(i<0?0.f:u);}
    }
}
void vychest(f32*X,int H,int W,const f32*gm,int ky,int kx,f32 k){
    std::vector<f32> o(W+16),t(kx+16);
    for(int y=0;y<H;y++){strok(gm,ky,kx,H,W,y,o.data(),t.data()); f32*p=X+(int64_t)y*W; for(int x=0;x<W;x++)p[x]=p[x]>BADT?(p[x]-o[x])*k:BAD;}
}
// ---------- mediana po kadram odnoj polosy (set' sortirovki, mnogo pikselej srazu)
static void set_batchera(int n,std::vector<std::pair<int,int>>&s){int p2=1;while(p2<n)p2*=2; for(int p=1;p<p2;p*=2)for(int k=p;k>=1;k/=2)for(int j=k%p;j<=p2-1-k;j+=2*k)for(int i=0;i<=std::min(k-1,p2-j-k-1);i++)if((i+j)/(p*2)==(i+j+k)/(p*2)){if(i+j+k<n)s.push_back({i+j,i+j+k});}}
void mediany(const f32*Y,int N,int H,int W,const int*idx,int nb,f32*med){
    std::vector<std::pair<int,int>> S; set_batchera(nb,S); const int L=64; std::vector<f32> v((size_t)nb*L); int64_t HW=(int64_t)H*W;
    for(int y=0;y<H;y++)for(int x0=0;x0<W;x0+=L){
        int m=std::min(L,W-x0); int cnt[L]; for(int x=0;x<m;x++)cnt[x]=0;
        for(int k=0;k<nb;k++){const f32*p=Y+idx[k]*HW+(int64_t)y*W+x0; f32*q=&v[(size_t)k*L]; for(int x=0;x<m;x++){int g=p[x]>BADT; cnt[x]+=g; q[x]=g?p[x]:1e30f;}}
        for(auto&c:S){f32*a=&v[(size_t)c.first*L],*b=&v[(size_t)c.second*L]; for(int x=0;x<L;x++){f32 p=a[x],q=b[x]; a[x]=p<q?p:q; b[x]=p<q?q:p;}}
        f32*o=med+(int64_t)y*W+x0; for(int x=0;x<m;x++)o[x]=cnt[x]?v[(size_t)((cnt[x]-1)/2)*L+x]:0.f;
    }
}
// summy vesov i znachenij s otbrasyvaniem vybrosov otnositel'no mediany
void stopka(const f32*Y,int H,int W,const int*idx,int nb,const f32*gs,int ky,int kx,const f32*c,const f32*med,f32*S0,f32*S1){
    int64_t HW=(int64_t)H*W; std::vector<f32> g(W+16),t(kx+16); memset(S0,0,HW*4); memset(S1,0,HW*4);
    for(int k=0;k<nb;k++){int i=idx[k]; const f32*G=gs+(int64_t)i*ky*kx; for(int y=0;y<H;y++){strok(G,ky,kx,H,W,y,g.data(),t.data()); const f32*p=Y+i*HW+(int64_t)y*W,*m=med+(int64_t)y*W; f32*a=S0+(int64_t)y*W,*b=S1+(int64_t)y*W; f32 ci=c[i];
        for(int x=0;x<W;x++){f32 s=g[x]*ci,v=s*s,mm=m[x]>0?m[x]:0,d=p[x]*ci-m[x]; int ok=(p[x]>BADT)&(d*d<36*(v+.0225f*mm*mm)); f32 w=ok?1/v:0.f; a[x]+=w; b[x]+=ok?w*p[x]*ci:0.f;}}}
}
// ---------- "sid mesta" dlya yarkih pikselej. po 16 pikselej srazu
#define L_ 16
typedef f32 vl[L_] __attribute__((aligned(64)));
struct Nak{ // nakopitel' normal'nyh uravnenij
    int K,KK; std::vector<f32> m; f32*H,*C,*g,*D,*R; Nak(int K):K(K),KK(K*(K+1)/2),m((size_t)(KK+5*K+K+10)*L_+32){f32*p=(f32*)(((uintptr_t)m.data()+63)&~(uintptr_t)63); H=p;C=H+KK*L_;g=C+5*K*L_;D=g+K*L_;R=D+5*L_;}
    void nul(){memset(H,0,(size_t)(KK+5*K+K+10)*L_*4);}
};
static inline void dobav(Nak&n,int b,const f32*A,const f32*AA,const f32*cb,const f32*w,const f32*y){
    const int K=n.K,KK=n.KK; vl wc,wcc,wcy; f32*D=n.D+b*L_,*R=n.R+b*L_; for(int l=0;l<L_;l++){wc[l]=w[l]*cb[l]; wcc[l]=wc[l]*cb[l]; wcy[l]=wc[l]*y[l]; D[l]+=w[l]; R[l]+=w[l]*y[l];}
    f32*C=n.C+b*K*L_; for(int a=0;a<K;a++){f32 A_=A[a]; f32*c=C+a*L_,*g=n.g+a*L_; for(int l=0;l<L_;l++){c[l]+=A_*wc[l]; g[l]+=A_*wcy[l];}}
    f32*H=n.H; for(int q=0;q<KK;q++){f32 a=AA[q]; f32*h=H+q*L_; for(int l=0;l<L_;l++)h[l]+=a*wcc[l];}
}
struct Resh{int K,KK; std::vector<f32> m; f32*L,*r,*be,*iD; Resh(int K):K(K),KK(K*(K+1)/2),m((size_t)(KK+K+10)*L_+32){f32*p=(f32*)(((uintptr_t)m.data()+63)&~(uintptr_t)63); L=p; r=L+KK*L_; be=r+K*L_; iD=be+5*L_;}};
#define IX(a,c) ((a)*((a)+1)/2+(c))
static void reshit(const Nak&n,const f32*pr,f32 eps,Resh&s){ // isklyuchaem 5 cvetov, potom Holeckij
    const int K=n.K; vl t; for(int b=0;b<5;b++)for(int l=0;l<L_;l++)s.iD[b*L_+l]=1/(n.D[b*L_+l]+eps);
    memcpy(s.L,n.H,(size_t)n.KK*L_*4); memcpy(s.r,n.g,(size_t)K*L_*4);
    for(int a=0;a<K;a++)for(int l=0;l<L_;l++)s.L[IX(a,a)*L_+l]+=pr[a*L_+l];
    for(int b=0;b<5;b++){const f32*C=n.C+b*K*L_,*iD=s.iD+b*L_,*R=n.R+b*L_; for(int a=0;a<K;a++){const f32*ca=C+a*L_; for(int l=0;l<L_;l++)t[l]=ca[l]*iD[l]; for(int c=0;c<=a;c++){const f32*cc=C+c*L_; f32*h=s.L+IX(a,c)*L_; for(int l=0;l<L_;l++)h[l]-=t[l]*cc[l];} f32*r=s.r+a*L_; for(int l=0;l<L_;l++)r[l]-=t[l]*R[l];}}
    for(int a=0;a<K;a++){f32*d=s.L+IX(a,a)*L_; for(int c=0;c<a;c++){f32*h=s.L+IX(a,c)*L_; for(int q=0;q<c;q++){const f32*u=s.L+IX(a,q)*L_,*v=s.L+IX(c,q)*L_; for(int l=0;l<L_;l++)h[l]-=u[l]*v[l];} const f32*e=s.L+IX(c,c)*L_; for(int l=0;l<L_;l++)h[l]*=e[l]; for(int l=0;l<L_;l++)d[l]-=h[l]*h[l];} const f32*p0=pr+a*L_; for(int l=0;l<L_;l++){f32 v=d[l]; v=v>1e-4f*p0[l]?v:1e-4f*p0[l]; d[l]=1/std::sqrt(v);}} // na diagonali 1/L
    for(int a=0;a<K;a++){f32*r=s.r+a*L_; for(int c=0;c<a;c++){const f32*h=s.L+IX(a,c)*L_,*q=s.r+c*L_; for(int l=0;l<L_;l++)r[l]-=h[l]*q[l];} const f32*d=s.L+IX(a,a)*L_; for(int l=0;l<L_;l++)r[l]*=d[l];}
    for(int a=K-1;a>=0;a--){f32*r=s.r+a*L_; for(int c=a+1;c<K;c++){const f32*h=s.L+IX(c,a)*L_,*q=s.r+c*L_; for(int l=0;l<L_;l++)r[l]-=h[l]*q[l];} const f32*d=s.L+IX(a,a)*L_; for(int l=0;l<L_;l++)r[l]*=d[l];}
    for(int b=0;b<5;b++){f32*o=s.be+b*L_; const f32*C=n.C+b*K*L_,*iD=s.iD+b*L_,*R=n.R+b*L_; for(int l=0;l<L_;l++)o[l]=R[l]; for(int a=0;a<K;a++){const f32*c=C+a*L_,*r=s.r+a*L_; for(int l=0;l<L_;l++)o[l]-=c[l]*r[l];} for(int l=0;l<L_;l++)o[l]*=iD[l];}
}
static inline void predsk(const Resh&s,int b,const f32*A,const f32*cb,f32*M){const int K=s.K; vl t; for(int l=0;l<L_;l++)t[l]=0; for(int a=0;a<K;a++){f32 A_=A[a]; const f32*r=s.r+a*L_; for(int l=0;l<L_;l++)t[l]+=A_*r[l];} const f32*be=s.be+b*L_; for(int l=0;l<L_;l++)M[l]=be[l]+cb[l]*t[l];}
static inline void oshib(const Nak&n,const Resh&s,int b,const f32*A,const f32*cb,f32*q){const int K=s.K; vl x[32]; const f32*C=n.C+b*K*L_,*iD=s.iD+b*L_; for(int l=0;l<L_;l++)q[l]=iD[l];
    for(int a=0;a<K;a++){f32 A_=A[a]; const f32*c=C+a*L_; f32*u=x[a]; for(int l=0;l<L_;l++)u[l]=cb[l]*A_-c[l]*iD[l]; for(int e=0;e<a;e++){const f32*h=s.L+IX(a,e)*L_,*v=x[e]; for(int l=0;l<L_;l++)u[l]-=h[l]*v[l];} const f32*d=s.L+IX(a,a)*L_; for(int l=0;l<L_;l++){u[l]*=d[l]; q[l]+=u[l]*u[l];}}}
// yarkie pikseli: idx - nomera pikselej (y*W+x), P shtuk. Y perezapisyvaetsya ostatkom "bez svoego sezona", S - oshibka (half)
// T[5], med[5] stopki, cb[5] mestnye cveta, tm i Tr; tau[K]; gk[N] foton. shum; sez[N]
void sid_yark(f32*Y,uint16_t*S,int N,int H,int W,const int*idx,int P,const int*b,const int*sez,int ns,const f32*A,int K,const f32*gs,int ky,int kx,const f32*c,const f32*gk,const f32*T,const f32*med,const f32*cb,const f32*tm,const f32*Tr,const f32*tau,f32 gmed,f32 eps){
    int64_t HW=(int64_t)H*W; int KK=K*(K+1)/2; std::vector<f32> AA((size_t)N*KK); for(int j=0;j<N;j++)for(int a=0;a<K;a++)for(int e=0;e<=a;e++)AA[(size_t)j*KK+IX(a,e)]=A[j*K+a]*A[j*K+e];
    std::vector<f32> buf((size_t)N*L_*6+64); f32*p=(f32*)(((uintptr_t)buf.data()+63)&~(uintptr_t)63); f32*y=p,*v=y+(size_t)N*L_,*w=v+(size_t)N*L_,*w0=w+(size_t)N*L_,*M=w0+(size_t)N*L_,*q=M+(size_t)N*L_;
    Nak tot(K); std::vector<Nak> ns_; for(int s=0;s<ns;s++)ns_.emplace_back(K); Nak bez(K); Resh R(K); std::vector<f32> prm((size_t)K*L_+32),cbm(5*L_+32); f32*pr=(f32*)(((uintptr_t)prm.data()+63)&~(uintptr_t)63),*cbl=(f32*)(((uintptr_t)cbm.data()+63)&~(uintptr_t)63); int ii[L_];
    for(int p0=0;p0<P;p0+=L_){
        int m=std::min(L_,P-p0); for(int l=0;l<L_;l++)ii[l]=idx[p0+std::min(l,m-1)];
        for(int bb=0;bb<5;bb++)for(int l=0;l<L_;l++)cbl[bb*L_+l]=cb[bb*HW+ii[l]];
        for(int a=0;a<K;a++)for(int l=0;l<L_;l++){f32 t=tau[a]*(tm[ii[l]]*.6f+.2f*std::max(Tr[ii[l]],0.f)),e=1e-3f*gmed; pr[a*L_+l]=1/(t*t+e*e);}
        for(int j=0;j<N;j++){const f32*Yj=Y+j*HW,*G=gs+(int64_t)j*ky*kx,*Tb=T+b[j]*HW,*mb=med+b[j]*HW; f32 cj=c[j],gj=gk[j];
            for(int l=0;l<L_;l++){int i=ii[l],yy=i/W,xx=i%W; f32 fy=std::min(std::max((yy+.5f)*ky/H-.5f,0.f),(f32)(ky-1)),fx=std::min(std::max((xx+.5f)*kx/W-.5f,0.f),(f32)(kx-1)); int j0=std::min((int)fy,std::max(ky-2,0)),i0=std::min((int)fx,std::max(kx-2,0)),j1=std::min(j0+1,ky-1),i1=std::min(i0+1,kx-1); fy-=j0;fx-=i0; f32 s=((G[j0*kx+i0]*(1-fx)+G[j0*kx+i1]*fx)*(1-fy)+(G[j1*kx+i0]*(1-fx)+G[j1*kx+i1]*fx)*fy)*cj;
                f32 t=std::max(Tb[i],0.f),vv=s*s+t*gj+6.4e-5f*t*t,yv=Yj[i]; int ok=yv>BADT; yv=ok?yv*cj:0.f; f32 d=yv-mb[i]; int net=d*d<49*(vv+.0625f*t*t); y[j*L_+l]=yv; v[j*L_+l]=vv; w0[j*L_+l]=ok?1/vv:0.f; w[j*L_+l]=ok&&net?1/vv:0.f;}}
        for(int it=0;it<3;it++){
            tot.nul(); if(it<2){for(int j=0;j<N;j++)dobav(tot,b[j],A+j*K,&AA[(size_t)j*KK],cbl+b[j]*L_,w+j*L_,y+j*L_);}
            else{for(int s=0;s<ns;s++)ns_[s].nul(); for(int j=0;j<N;j++)dobav(ns_[sez[j]],b[j],A+j*K,&AA[(size_t)j*KK],cbl+b[j]*L_,w+j*L_,y+j*L_); size_t nn=(size_t)(KK+6*K+10)*L_; for(int s=0;s<ns;s++)for(size_t z=0;z<nn;z++)tot.H[z]+=ns_[s].H[z]; break;}
            reshit(tot,pr,eps,R); f32 por=it==0?64.f:25.f;
            for(int j=0;j<N;j++){predsk(R,b[j],A+j*K,cbl+b[j]*L_,M+j*L_); for(int l=0;l<L_;l++){f32 d=y[j*L_+l]-M[j*L_+l]; w[j*L_+l]=(d*d*w0[j*L_+l]<por*.72f)&&w[j*L_+l]>0?w0[j*L_+l]:0.f;}}
        }
        for(int s=0;s<ns;s++){size_t nn=(size_t)(KK+6*K+10)*L_; for(size_t z=0;z<nn;z++)bez.H[z]=tot.H[z]-ns_[s].H[z]; for(int z=0;z<5*L_;z++)bez.D[z]=bez.D[z]>0?bez.D[z]:0.f; reshit(bez,pr,eps,R); for(int j=0;j<N;j++)if(sez[j]==s){predsk(R,b[j],A+j*K,cbl+b[j]*L_,M+j*L_); oshib(bez,R,b[j],A+j*K,cbl+b[j]*L_,q+j*L_);}}
        for(int j=0;j<N;j++){f32*Yj=Y+j*HW; uint16_t*Sj=S+j*HW; for(int l=0;l<m;l++){f32 vp=v[j*L_+l]+q[j*L_+l]; int ok=w0[j*L_+l]>0&&vp<400*v[j*L_+l]&&std::isfinite(M[j*L_+l]); Yj[ii[l]]=ok?y[j*L_+l]-M[j*L_+l]:BAD; Sj[ii[l]]=_cvtss_sh(std::min(std::sqrt(vp),6e4f),0);}}
    }
}
// blednye pikseli (yark[p]==0): tol'ko cveta, srednee po drugim sezonam
void sid_bled(f32*Y,uint16_t*S,int N,int H,int W,const uint8_t*yark,const int*b,const int*sez,int ns,const f32*gs,int ky,int kx,const f32*c,const f32*gk,const f32*T,const f32*med){
    int64_t HW=(int64_t)H*W; int W2=(W+15)&~15; std::vector<f32> buf((size_t)W2*(5*ns*2+10+N)+64),tmp(kx+16); f32*p=(f32*)(((uintptr_t)buf.data()+63)&~(uintptr_t)63); f32*a0=p,*a1=a0+(size_t)W2*5*ns,*t0=a1+(size_t)W2*5*ns,*t1=t0+(size_t)W2*5,*vv=t1+(size_t)W2*5;
    for(int y=0;y<H;y++){
        memset(a0,0,(size_t)W2*(10*ns+10)*4); int64_t o=(int64_t)y*W; const uint8_t*yk=yark+o;
        for(int j=0;j<N;j++){const f32*Yj=Y+j*HW+o,*Tb=T+b[j]*HW+o,*mb=med+b[j]*HW+o; f32*g=vv+(size_t)j*W2; strok(gs+(int64_t)j*ky*kx,ky,kx,H,W,y,g,tmp.data()); f32 cj=c[j],gj=gk[j]; f32*s0=a0+(size_t)W2*(sez[j]*5+b[j]),*s1=a1+(size_t)W2*(sez[j]*5+b[j]);
            for(int x=0;x<W;x++){f32 s=g[x]*cj,t=Tb[x]>0?Tb[x]:0.f,v=s*s+t*gj; g[x]=v; f32 d=Yj[x]*cj-mb[x]; int ok=(Yj[x]>BADT)&(d*d<49*(v+.0625f*t*t)); f32 w=ok?1/v:0.f; s0[x]+=w; s1[x]+=ok?w*Yj[x]*cj:0.f;}}
        for(int s=0;s<ns;s++)for(int q=0;q<5;q++){f32*s0=a0+(size_t)W2*(s*5+q),*s1=a1+(size_t)W2*(s*5+q),*z0=t0+(size_t)W2*q,*z1=t1+(size_t)W2*q; for(int x=0;x<W;x++){z0[x]+=s0[x];z1[x]+=s1[x];}}
        for(int j=0;j<N;j++){f32*Yj=Y+j*HW+o,*g=vv+(size_t)j*W2; uint16_t*Sj=S+j*HW+o; const f32*s0=a0+(size_t)W2*(sez[j]*5+b[j]),*s1=a1+(size_t)W2*(sez[j]*5+b[j]),*z0=t0+(size_t)W2*b[j],*z1=t1+(size_t)W2*b[j]; f32 cj=c[j];
            int x=0; for(;x+8<=W;x+=8){ __m256 d0=_mm256_sub_ps(_mm256_loadu_ps(z0+x),_mm256_loadu_ps(s0+x)),d1=_mm256_sub_ps(_mm256_loadu_ps(z1+x),_mm256_loadu_ps(s1+x)),v=_mm256_loadu_ps(g+x),Y_=_mm256_loadu_ps(Yj+x); __m256 ver=_mm256_cmp_ps(_mm256_mul_ps(d0,v),_mm256_set1_ps(1.f/300),_CMP_GT_OQ); __m256 id=_mm256_div_ps(_mm256_set1_ps(1.f),_mm256_blendv_ps(_mm256_set1_ps(1.f),d0,ver)); __m256 m=_mm256_mul_ps(d1,id),vp=_mm256_add_ps(v,id); __m256 ok=_mm256_and_ps(ver,_mm256_cmp_ps(Y_,_mm256_set1_ps(BADT),_CMP_GT_OQ)); __m256 r=_mm256_sub_ps(_mm256_mul_ps(Y_,_mm256_set1_ps(cj)),m);
                __m256 yk8=_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(yk+x))),_mm256_setzero_si256())); // 1 gde bledno
                __m256 nov=_mm256_blendv_ps(_mm256_set1_ps(BAD),r,ok); _mm256_storeu_ps(Yj+x,_mm256_blendv_ps(Y_,nov,yk8)); __m128i h=_mm256_cvtps_ph(_mm256_min_ps(_mm256_sqrt_ps(vp),_mm256_set1_ps(6e4f)),0); _mm_storeu_si128((__m128i*)(Sj+x),_mm_blendv_epi8(_mm_loadu_si128((const __m128i*)(Sj+x)),h,_mm_cmpeq_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(yk+x))),_mm_setzero_si128())));}
            for(;x<W;x++)if(!yk[x]){f32 d0=z0[x]-s0[x],d1=z1[x]-s1[x],v=g[x]; int ver=d0*v>1.f/300; f32 id=ver?1/d0:1.f; int ok=ver&&Yj[x]>BADT; Yj[x]=ok?Yj[x]*cj-d1*id:BAD; Sj[x]=_cvtss_sh(std::min(std::sqrt(v+id),6e4f),0);}}
    }
}
// ---------- tochka + postoyannyj fon v okne 9x9. yadra ranga 2. vyhod: potok a, obratnaya oshibka iw (0 gde nel'zya); stroki y0..y1
void psfkadr(const f32*R,const uint16_t*S,int H,int W,const f32*kv,const f32*kh,const f32*kv2,const f32*kh2,int y0,int y1,f32*a,f32*iw){
    const int r=3,B=4; int W2=(W+31)&~15; const int NR=16; std::vector<f32> buf((size_t)W2*(NR*2+16)+64); f32*p=(f32*)(((uintptr_t)buf.data()+63)&~(uintptr_t)63); f32*wr[NR],*wy[NR]; for(int i=0;i<NR;i++){wr[i]=p+(size_t)W2*i+8; wy[i]=p+(size_t)W2*(NR+i)+8;} f32*t[16]; for(int i=0;i<16;i++)t[i]=p+(size_t)W2*(2*NR+i)+8; std::vector<uint8_t> ob((size_t)W2*NR+64),s9(W2+64),s3(W2+64); uint8_t*ok[NR]; for(int i=0;i<NR;i++)ok[i]=ob.data()+(size_t)W2*i+8;
    auto zagr=[&](int y){int i=((y%NR)+NR)%NR; f32*w=wr[i],*q=wy[i]; uint8_t*o=ok[i]; if(y<0||y>=H){for(int x=-8;x<W+8;x++){w[x]=0;q[x]=0;o[x]=0;}return;} const f32*Rr=R+(int64_t)y*W; const uint16_t*Ss=S+(int64_t)y*W; int kr=(y<4||y>=H-4); int x=0;
        for(;x+8<=W;x+=8){__m256 s=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(Ss+x))),y_=_mm256_loadu_ps(Rr+x),g=_mm256_cmp_ps(y_,_mm256_set1_ps(BADT),_CMP_GT_OQ),iv=_mm256_and_ps(g,_mm256_div_ps(_mm256_set1_ps(1.f),_mm256_mul_ps(s,s))); _mm256_storeu_ps(w+x,iv); _mm256_storeu_ps(q+x,_mm256_mul_ps(iv,_mm256_and_ps(g,y_))); int mk=_mm256_movemask_ps(g); for(int k=0;k<8;k++)o[x+k]=(mk>>k)&1;}
        for(;x<W;x++){int g=Rr[x]>BADT; f32 s=_cvtsh_ss(Ss[x]); w[x]=g?1/(s*s):0.f; q[x]=g?w[x]*Rr[x]:0.f; o[x]=g;}
        if(kr)for(x=0;x<W;x++){w[x]=0;q[x]=0;o[x]=0;} for(x=0;x<4;x++){w[x]=q[x]=0;o[x]=0;w[W-1-x]=q[W-1-x]=0;o[W-1-x]=0;} for(x=1;x<=8;x++){w[-x]=q[-x]=0;o[-x]=0;w[W-1+x]=q[W-1+x]=0;o[W-1+x]=0;}};
    for(int y=y0-B;y<y0+B;y++)zagr(y);
    for(int y=y0;y<y1;y++){
        zagr(y+B); auto I=[&](int d){return (((y+d)%NR)+NR)%NR;}; f32*sw=t[0],*sr=t[1]; const f32*w9[9],*q9[9]; const uint8_t*o9[9]; for(int d=-4;d<=4;d++){int i=I(d); w9[d+4]=wr[i]; q9[d+4]=wy[i]; o9[d+4]=ok[i];}
        for(int x=-8;x<W+8;x++){sw[x]=w9[0][x]+w9[1][x]+w9[2][x]+w9[3][x]+w9[4][x]+w9[5][x]+w9[6][x]+w9[7][x]+w9[8][x]; sr[x]=q9[0][x]+q9[1][x]+q9[2][x]+q9[3][x]+q9[4][x]+q9[5][x]+q9[6][x]+q9[7][x]+q9[8][x];}
        uint8_t*n9=s9.data()+8,*n3=s3.data()+8; for(int x=-8;x<W+8;x++){n9[x]=o9[0][x]+o9[1][x]+o9[2][x]+o9[3][x]+o9[4][x]+o9[5][x]+o9[6][x]+o9[7][x]+o9[8][x]; n3[x]=o9[3][x]+o9[4][x]+o9[5][x];}
        for(int k=0;k<2;k++){const f32*v=kv+7*k,*v2=kv2+7*k; f32*a1=t[2+k],*a2=t[4+k],*a3=t[6+k]; for(int x=-8;x<W+8;x++){a1[x]=v[0]*w9[1][x]+v[1]*w9[2][x]+v[2]*w9[3][x]+v[3]*w9[4][x]+v[4]*w9[5][x]+v[5]*w9[6][x]+v[6]*w9[7][x]; a2[x]=v[0]*q9[1][x]+v[1]*q9[2][x]+v[2]*q9[3][x]+v[3]*q9[4][x]+v[4]*q9[5][x]+v[5]*q9[6][x]+v[6]*q9[7][x]; a3[x]=v2[0]*w9[1][x]+v2[1]*w9[2][x]+v2[2]*w9[3][x]+v2[3]*w9[4][x]+v2[4]*w9[5][x]+v2[5]*w9[6][x]+v2[6]*w9[7][x];}}
        f32*wP=t[8],*wq=t[9],*wPP=t[10]; for(int x=0;x<W;x++){wP[x]=0;wq[x]=0;wPP[x]=0;}
        for(int k=0;k<2;k++){const f32*h=kh+7*k,*h2=kh2+7*k,*a1=t[2+k],*a2=t[4+k],*a3=t[6+k]; for(int x=0;x<W;x++){wP[x]+=h[0]*a1[x-3]+h[1]*a1[x-2]+h[2]*a1[x-1]+h[3]*a1[x]+h[4]*a1[x+1]+h[5]*a1[x+2]+h[6]*a1[x+3]; wq[x]+=h[0]*a2[x-3]+h[1]*a2[x-2]+h[2]*a2[x-1]+h[3]*a2[x]+h[4]*a2[x+1]+h[5]*a2[x+2]+h[6]*a2[x+3]; wPP[x]+=h2[0]*a3[x-3]+h2[1]*a3[x-2]+h2[2]*a3[x-1]+h2[3]*a3[x]+h2[4]*a3[x+1]+h2[5]*a3[x+2]+h2[6]*a3[x+3];}}
        f32*Sw=t[11],*Sr=t[12]; for(int x=0;x<W;x++){Sw[x]=sw[x-4]+sw[x-3]+sw[x-2]+sw[x-1]+sw[x]+sw[x+1]+sw[x+2]+sw[x+3]+sw[x+4]; Sr[x]=sr[x-4]+sr[x-3]+sr[x-2]+sr[x-1]+sr[x]+sr[x+1]+sr[x+2]+sr[x+3]+sr[x+4];}
        f32*oa=a+(int64_t)(y-y0)*W,*oi=iw+(int64_t)(y-y0)*W;
        for(int x=0;x<W;x++){int n=n9[x-4]+n9[x-3]+n9[x-2]+n9[x-1]+n9[x]+n9[x+1]+n9[x+2]+n9[x+3]+n9[x+4],c=n3[x-1]+n3[x]+n3[x+1]; f32 det=Sw[x]*wPP[x]-wP[x]*wP[x]; int g=(n>56)&(c>=8)&(det>1e-30f); f32 dd=g?det:1.f; oa[x]=g?(Sw[x]*wq[x]-wP[x]*Sr[x])/dd:0.f; oi[x]=g?std::sqrt(dd/std::max(Sw[x],1e-30f)):0.f;}
    }
}
// dobavit' kadr v summy epohi: A - s obrezkoj 6, U - s obrezkoj 90, Bv - vesa, M - schet
void v_epohu(const f32*a,const f32*iw,f32 ic,int64_t n,f32*A,f32*U,f32*Bv,f32*M){
    for(int64_t i=0;i<n;i++){f32 w=iw[i]*ic,z=a[i]*w; z=z!=z?0.f:z; f32 z6=z>6?6.f:(z<-6?-6.f:z),z9=z>90?90.f:(z<-90?-90.f:z); A[i]+=z6*w; U[i]+=z9*w; Bv[i]+=w*w; M[i]+=w>0?1.f:0.f;}
}
// odna noch': summa, vesa, hudshij kadr, schet
void v_noch(const f32*a,const f32*iw,f32 ic,int64_t n,f32*A,f32*Bv,f32*M,f32*C){
    for(int64_t i=0;i<n;i++){f32 w=iw[i]*ic,z=a[i]*w; z=z!=z?0.f:z; int g=w>0; A[i]+=z*w; Bv[i]+=w*w; f32 zz=g?z:1e9f; M[i]=zz<M[i]?zz:M[i]; C[i]+=g?1.f:0.f;}
}
int piki_noch(const f32*A,const f32*Bv,const f32*M,const f32*C,int H,int W,const f32*Tr7,f32 por,f32 mnz,f32 dol,int kraj,int mx,int*py,int*px,f32*ps,f32*pm){
    std::vector<f32> S((size_t)H*W); std::vector<std::pair<f32,int64_t>> L; for(int64_t i=0;i<(int64_t)H*W;i++)S[i]=C[i]>1.5f&&Bv[i]>1e-20f?A[i]/std::sqrt(Bv[i]>1e-20f?Bv[i]:1e-20f):0.f;
    for(int y=std::max(kraj,2);y<H-std::max(kraj,2);y++)for(int x=std::max(kraj,2);x<W-std::max(kraj,2);x++){int64_t i=(int64_t)y*W+x; f32 v=S[i]; if(!(v>por)||!(M[i]>mnz)||!(A[i]>dol*Tr7[i]*Bv[i]))continue; int k=1; for(int dy=-2;dy<=2&&k;dy++)for(int dx=-2;dx<=2;dx++)if(S[i+dy*W+dx]>v){k=0;break;} if(k)L.push_back({-v,i});}
    std::sort(L.begin(),L.end()); int n=0; for(auto&l:L){if(n>=mx)break; py[n]=l.second/W; px[n]=l.second%W; ps[n]=-l.first; pm[n]=M[l.second]; n++;} return (int)L.size();
}
// poisk po vsem oknam epoh: A,U,B,M [G][HW] - NE nakoplennye. okna (p,q) spiskom. vyhod: luchshee S i nomer okna dlya + i -; zatem piki
int okna(const f32*A,const f32*U,const f32*Bv,const f32*M,int G,int H,int W,const int*wp,const int*wq,int nw,const f32*Tr7,f32 por,f32 dol,int kraj,int mx,int*py,int*px,int*pz,int*pw,f32*ps,f32*pu){
    int64_t HW=(int64_t)H*W; int W2=(W+15)&~15; std::vector<f32> cb((size_t)W2*(G+1)*4+64),S2[2]; std::vector<uint8_t> ok[2]; f32*p=(f32*)(((uintptr_t)cb.data()+63)&~(uintptr_t)63); for(int s=0;s<2;s++){S2[s].assign(HW,-9.f); ok[s].assign(HW,0);}
    auto C=[&](int m,int g){return p+(size_t)W2*(m*(G+1)+g);}; std::vector<f32> bs((size_t)W2*6+64); f32*q=(f32*)(((uintptr_t)bs.data()+63)&~(uintptr_t)63),*b0=q,*b1=q+W2; int32_t*i0=(int32_t*)(q+2*(size_t)W2),*i1=(int32_t*)(q+3*(size_t)W2);
    const f32*src[4]={A,U,Bv,M}; int np=0;
    for(int y=0;y<H;y++){int64_t o=(int64_t)y*W; for(int m=0;m<4;m++){memset(C(m,0),0,W2*4); for(int g=0;g<G;g++){const f32*s=src[m]+g*HW+o,*a=C(m,g); f32*b=C(m,g+1); for(int x=0;x<W;x++)b[x]=a[x]+s[x];}}
        for(int x=0;x<W;x++){b0[x]=-9;b1[x]=-9;i0[x]=0;i1[x]=0;}
        for(int w=0;w<nw;w++){const f32*ap=C(0,wp[w]),*aq=C(0,wq[w]),*bp=C(2,wp[w]),*bq=C(2,wq[w]),*mp=C(3,wp[w]),*mq=C(3,wq[w]); for(int x=0;x<W;x++){f32 b=bq[x]-bp[x]; f32 s=(mq[x]-mp[x])>=3.5f&&b>1e-20f?(aq[x]-ap[x])/std::sqrt(b>1e-20f?b:1e-20f):0.f; int k=s>b0[x]; b0[x]=k?s:b0[x]; i0[x]=k?w:i0[x]; k=-s>b1[x]; b1[x]=k?-s:b1[x]; i1[x]=k?w:i1[x];}}
        for(int z=0;z<2;z++){const f32*b=z?b1:b0; const int32_t*ii=z?i1:i0; f32 zn=z?-1.f:1.f; f32*o2=&S2[z][o]; uint8_t*oo=&ok[z][o]; for(int x=0;x<W;x++){if(b[x]>por){int w=ii[x]; f32 B_=std::max(C(2,wq[w])[x]-C(2,wp[w])[x],1e-20f),un=zn*(C(1,wq[w])[x]-C(1,wp[w])[x]); o2[x]=b[x]+1e-3f*std::min(std::max(un/std::sqrt(B_),0.f),2000.f); oo[x]=(un/B_>dol*Tr7[o+x])?1:2;} else o2[x]=b[x];}}
    }
    for(int z=0;z<2;z++){std::vector<std::pair<f32,int64_t>> L; const f32*s=S2[z].data(); const uint8_t*oo=ok[z].data();
        for(int y=std::max(kraj,2);y<H-std::max(kraj,2);y++)for(int x=std::max(kraj,2);x<W-std::max(kraj,2);x++){int64_t i=(int64_t)y*W+x; if(oo[i]!=1)continue; f32 v=s[i]; int mx_=1; for(int dy=-2;dy<=2&&mx_;dy++)for(int dx=-2;dx<=2;dx++)if(s[i+dy*W+dx]>v){mx_=0;break;} if(mx_)L.push_back({-v,i});}
        std::sort(L.begin(),L.end()); if((int)L.size()>mx)L.resize(mx);
        for(auto&l:L){int64_t i=l.second; int y=i/W,x=i%W; // okno zanovo
            f32 best=-9; int bw=0; f32 bu=0; for(int w=0;w<nw;w++){f32 a=0,b=0,m=0,u=0; for(int g=wp[w];g<wq[w];g++){a+=A[g*HW+i];b+=Bv[g*HW+i];m+=M[g*HW+i];u+=U[g*HW+i];} if(m<3.5f||b<=1e-20f)continue; f32 sg=(z?-a:a)/std::sqrt(b); if(sg>best){best=sg;bw=w;bu=u/b;}} py[np]=y;px[np]=x;pz[np]=z?-1:1;pw[np]=bw;ps[np]=best;pu[np]=bu;np++;}}
    return np;
}
}
