#!/usr/bin/env python3
"""orbitpulse: blind search for X-ray pulsars that move on a circular orbit.

    python3 orbitpulse.py xmm   P0679380301PNS001TIEVLI0000.FTZ --ra 264.07258 --dec -44.73499
    python3 orbitpulse.py nicer ni*_0mpu7_cl.evt.gz --orb ni*.orb.gz --ra 290.65415 --dec -17.28363
    python3 orbitpulse.py times barycentred_times.npy

A pulsar in a tight orbit is smeared over many frequencies, so a plain Fourier transform misses it.
This program
  1. moves the photon times to the solar-system barycentre (Earth and spacecraft motion),
  2. cuts out bursts and flares,
  3. takes power spectra of short pieces (512, 256, 128 s) and adds them along circular orbits,
     for every frequency between 60 and 1200 Hz at once,
  4. follows the best places with a longer and longer coherent length, up to the whole observation,
  5. tests the best one: orbit from one half of the data, power in the other half, nothing refitted.
The power is Z2 = 2/N |sum exp(2 pi i phase)|^2. Noise gives 2 for one trial; after this search the best
of all trials usually reaches 35-60. Look at everything above 70, believe nothing below 100 without the halves test.

Needs numpy, scipy, numba, astropy, requests. Uses a graphics card if cupy is installed (minutes instead of tens of minutes).
Misha Sychoff, 2027. Licence: CC BY 4.0. Written with Claude (Anthropic).
"""
import argparse, glob, json, sys, time
import numpy as np
from numba import njit, prange
from scipy.optimize import minimize
from scipy.ndimage import median_filter
from scipy.stats import gamma

FS = 4096            # samples per second of the binned light curve
FLO, FHI = 60., 1200.  # searched frequencies, Hz
VMAX = 1e-4          # largest orbital velocity of the neutron star, in units of c
C = 299792.458       # km/s
MJDREF = dict(xmm=50814.0, nicer=56658.000777592592593)   # TT


# ---------------------------------------------------------------- photon times
def unit(ra, dec):
    a, d = np.radians([ra, dec])
    return np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])


def earth(ref, t0, t1):
    """barycentric position of the Earth's centre, km, as a spline of mission seconds (TT)"""
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    from scipy.interpolate import CubicSpline
    g = np.arange(t0 - 7200., t1 + 7201., 1800.)
    return CubicSpline(g, get_body_barycentric('earth', Time(ref + g / 86400., format='mjd', scale='tt')).xyz.to_value('km').T)


def xmm_position(t0, t1):
    """barycentric position of XMM-Newton from JPL Horizons, km"""
    import requests
    from astropy.time import Time
    from scipy.interpolate import CubicSpline
    a, b = [Time(MJDREF['xmm'] + x / 86400., format='mjd', scale='tt').tdb.strftime('%Y-%m-%d %H:%M') for x in (t0 - 1200, t1 + 1200)]
    q = dict(format='text', COMMAND="'-125989'", CENTER="'500@0'", MAKE_EPHEM='YES', EPHEM_TYPE='VECTORS', START_TIME=f"'{a}'",
             STOP_TIME=f"'{b}'", STEP_SIZE="'5 m'", REF_PLANE='FRAME', OUT_UNITS='KM-S', CSV_FORMAT='YES', VEC_TABLE='1')
    r = requests.get('https://ssd.jpl.nasa.gov/api/horizons.api', params=q, timeout=120).text
    w = [x.split(',') for x in r[r.index('$$SOE') + 5:r.index('$$EOE')].strip().splitlines()]
    m = np.array([[float(v) for v in (x[0], x[2], x[3], x[4])] for x in w])
    return CubicSpline((m[:, 0] - 2400000.5 - MJDREF['xmm']) * 86400., m[:, 1:4])


def without_bursts(t, gti, k=1.6, n=8.):
    """mask of photons outside bursts and flares; t sorted, mission seconds"""
    ok = np.zeros(len(t), bool)
    gti = gti[np.argsort(gti[:, 0])]
    joined = [list(gti[0])]
    for x in gti[1:]:
        if x[0] - joined[-1][1] < 2: joined[-1][1] = max(x[1], joined[-1][1])
        else: joined.append(list(x))
    for g0, g1 in joined:
        for j in range(max(1, int(np.ceil((g1 - g0) / 512)))):
            a = g0 + j * 512; b = min(a + 512, g1); i0, i1 = np.searchsorted(t, [a, b])
            if i1 - i0 < 20: continue
            m = int(np.ceil(b - a)); s = np.minimum((t[i0:i1] - a).astype(int), m - 1); c = np.bincount(s, minlength=m); med = np.median(c)
            bad = c > max(k * med, med + n * np.sqrt(med + 2)); good = np.ones(i1 - i0, bool)
            if 0 < bad.sum() < .4 * len(c): good = ~(np.convolve(bad, np.ones(7), 'same') > 0)[s]
            ok[i0:i1] = good
    return ok


def read_xmm(path, ra, dec, emin, emax):
    from astropy.io import fits
    with fits.open(path) as h:
        e = h['EVENTS'].data; t = np.asarray(e['TIME'], float); pi = np.asarray(e['PI'], float)
        gti = [x for x in h if 'GTI' in x.name.upper()]
        g = np.concatenate([np.c_[np.asarray(x.data['START'], float), np.asarray(x.data['STOP'], float)] for x in gti]) if gti else np.array([[t.min(), t.max()]])
    k = (pi >= emin * 1000) & (pi <= emax * 1000); t = np.sort(t[k]); t = t[without_bursts(t, g)]
    w = np.arange(t[0] - 20, t[-1] + 21, 10.); delay = xmm_position(t[0], t[-1])(w) @ unit(ra, dec) / C
    return t + np.interp(t, w, delay), MJDREF['xmm']


def read_nicer(paths, orbits, ra, dec, emin, emax):
    from astropy.io import fits
    from scipy.interpolate import CubicSpline
    n = unit(ra, dec); out = []
    for p in paths:
        with fits.open(p) as h:
            e = h['EVENTS'].data; z = float(h['EVENTS'].header.get('TIMEZERO', -1.)); t = np.asarray(e['TIME'], float) + z; pi = np.asarray(e['PI'], float)
            g = h['GTI'].data; g = np.c_[np.asarray(g['START'], float), np.asarray(g['STOP'], float)] + z; obs = str(h['EVENTS'].header.get('OBS_ID', ''))
        k = (pi >= emin * 100) & (pi <= emax * 100); t = np.sort(t[k])
        if len(t) < 200: continue
        t = t[without_bursts(t, g, 1.8)]; o = [x for x in orbits if obs in x] or orbits
        with fits.open(o[0]) as h:
            d = [x for x in h if getattr(x, 'columns', None) is not None and 'TIME' in x.columns.names][0].data
            to = np.asarray(d['TIME'], float); X = np.c_[d['X'], d['Y'], d['Z']].astype(float) if 'X' in d.names else np.asarray(d['POSITION'], float)
        if np.median(np.linalg.norm(X, axis=1)) > 1e6: X = X / 1000.
        u, i = np.unique(to, return_index=True); t = t[(t > u[0]) & (t < u[-1])]
        out.append(t + CubicSpline(u, X[i] @ n / C)(t) + earth(MJDREF['nicer'], t[0], t[-1])(t) @ n / C)
    return np.sort(np.concatenate(out)), MJDREF['nicer']


MASKS = dict(
    xmm=lambda f: (np.abs(f - 167.644 * np.round(f / 167.644)) < .35) | (np.abs(f - 41.914 * np.round(f / 41.914)) < .03) | ((f > 1134) & (f < 1143)) | ((f > 966) & (f < 975)),
    nicer=lambda f: ((f > 999.5) & (f < 1000.3)) | (np.abs(f - 393.75) < .1) | (np.abs(f - 787.5) < .1) | ((f > 60) & (f < 72.5)) | ((f > 109) & (f < 112)) | ((f > 164.8) & (f < 166.7)),
    times=None)


# ---------------------------------------------------------------- power spectra of pieces
def pieces(t, T, share=.5, least=100):
    """pieces of length T from the start of every uninterrupted stretch: (first photon, last photon, start)"""
    L = []; g = np.flatnonzero(np.diff(t) > min(T * .25, 30.)); b = np.r_[t[0], t[g + 1]]; e = np.r_[t[g], t[-1]]
    for x, y in zip(b, e):
        for j in range(max(1, int(np.floor((y - x) / T + 1 - share)))):
            a = x + j * T; i0, i1 = np.searchsorted(t, [a, min(a + T, y + 1e-6)])
            if i1 - i0 >= least and t[i1 - 1] - t[i0] > share * T * .8: L.append((i0, i1, a))
    return L


def spectra(t, T, mask=None):
    """flattened power of every piece at steps of 1/(2T), weighted by the number of photons"""
    from scipy.fft import rfft
    L = pieces(t, T); M = len(L)
    if M < 3: return None
    N = int(FS * T * 2); df = 1. / (2 * T); lo = int(FLO / df); hi = int(FHI / df); pad = 32
    P = np.zeros((M, hi - lo + 2 * pad), np.float32); n = np.array([b - a for a, b, _ in L], float); w = n / n.mean(); mid = np.array([a + T / 2. for _, _, a in L])
    for k, (i0, i1, a) in enumerate(L):
        v = np.bincount(((t[i0:i1] - a) * FS).astype(np.int64), minlength=N)[:N].astype(np.float32); A = rfft(v, workers=-1)[lo - pad:hi + pad]; P[k] = (A.real**2 + A.imag**2) * (2. / (i1 - i0))
    m = (P * w[:, None]).sum(0) / w.sum(); b = max(1, int(.25 / df)); q = m[:len(m) // b * b].reshape(-1, b).mean(1)
    P /= np.interp(np.arange(len(m)), (np.arange(len(q)) + .5) * b, median_filter(q, 13, mode='nearest'))[None]; P -= 1.; P *= 2.
    if mask is not None: P[:, mask((np.arange(lo - pad, hi + pad)) * df)] = 0
    np.minimum(P, 60., out=P); P *= w[:, None].astype(np.float32)
    return P, w, mid, lo * df, df, pad


@njit(parallel=True, fastmath=True, cache=True)
def add_cpu(P, sh, j0, nj, t0, best, arg):
    """for every frequency: best sum of powers over the orbits (rows of sh hold the shift of every piece)"""
    nt, M = sh.shape; B = 2048
    for b in prange((nj + B - 1) // B):
        a = j0 + b * B; e = min(a + B, j0 + nj); s = np.empty(e - a, np.float32)
        for k in range(nt):
            s[:] = 0
            for m in range(M):
                d = sh[k, m]; p = P[m]
                for i in range(e - a): s[i] += p[a + i + d]
            for i in range(e - a):
                if s[i] > best[a + i]: best[a + i] = s[i]; arg[a + i] = t0 + k


CUDA = r'''
#define WG 256
#define PD 14
#define WD (WG+2*PD)
#define RR 40
extern "C" __global__ void addrows(const float* __restrict__ P,const int* __restrict__ sh,const int NF,const int nt,const int j0,const int nj,float* __restrict__ acc){
 __shared__ float L[RR*WD]; const int b=blockIdx.x*WG,x=threadIdx.x;
 for(int e=x;e<RR*WD;e+=WG){ const int r=e/WD,c=e-r*WD; L[e]=P[(size_t)r*NF+j0+b-PD+c]; }
 __syncthreads();
 const int i=b+x; if(i>=nj) return; const float* p0=L+PD+x; const int* s=sh; float* a=acc+i;
 for(int t=0;t<nt;t++){ float q=0.f; const float* p=p0;
#pragma unroll
  for(int k=0;k<RR/4;k++){ const int w=s[k]; q+=p[(int)(signed char)(w)]; q+=p[WD+(int)(signed char)(w>>8)]; q+=p[2*WD+(int)(signed char)(w>>16)]; q+=p[3*WD+(w>>24)]; p+=4*WD; }
  *a+=q; a+=nj; s+=RR/4; }
}
extern "C" __global__ void keepbest(const float* __restrict__ acc,const int nt,const int nj,const int j0,const int t0,float* best,int* arg){
 const int i=blockIdx.x*WG+threadIdx.x; if(i>=nj) return; float b=best[j0+i]; int a=arg[j0+i]; const float* c=acc+i;
 for(int t=0;t<nt;t++){ const float q=*c; c+=nj; if(q>b){b=q;a=t0+t;} }
 best[j0+i]=b; arg[j0+i]=a; }
'''


class Adder:
    """adds powers along orbits on a graphics card (cupy) or on all processor cores (numba)"""
    def __init__(s, P, gpu, nt=256):
        s.gpu = gpu; s.NF = P.shape[1]; s.M = len(P); s.nt = nt
        if gpu:
            import cupy as cp
            s.cp = cp; m = cp.RawModule(code=CUDA, options=('-use_fast_math',)); s.k1, s.k2 = m.get_function('addrows'), m.get_function('keepbest')
            s.MR = -(-s.M // 40) * 40; s.P = cp.zeros((s.MR, s.NF), cp.float32); s.P[:s.M] = cp.asarray(P); s.best = cp.full(s.NF, -1e9, cp.float32); s.arg = cp.full(s.NF, -1, cp.int32); s.acc = cp.zeros(nt * s.NF, cp.float32)
        else: s.P = P; s.best = np.full(s.NF, -1e9, np.float32); s.arg = np.full(s.NF, -1, np.int32)

    def add(s, sh, j0, nj, t0):
        if not s.gpu: return add_cpu(s.P, sh.astype(np.int64), j0, nj, t0, s.best, s.arg)
        cp = s.cp; nt = len(sh); S = cp.zeros((nt, s.MR), cp.int8); S[:, :s.M] = cp.asarray(sh.astype(np.int8)); A = s.acc[:nt * nj]; A[:] = 0; g = ((nj + 255) // 256,)
        for c in range(0, s.MR, 40): s.k1(g, (256,), (s.P[c:], cp.ascontiguousarray(S[:, c:c + 40]).view(cp.int32).ravel(), s.NF, nt, j0, nj, A))
        s.k2(g, (256,), (A, nt, nj, j0, t0, s.best, s.arg))

    def result(s): return (s.cp.asnumpy(s.best), s.cp.asnumpy(s.arg)) if s.gpu else (s.best, s.arg)


def orbits(T, mid, JT, Pmin=600., Pmax=86400., curve=1.5):
    """grid of circular orbits: [(K in Hz, [angular frequency], number of phases)]"""
    span = max(mid[-1] - mid[0] + T, T * 3.); O = []
    for j in range(1, JT + 1):
        K = j * .5 / T; w1 = min(2 * np.pi / Pmin, curve / (K * T * T)); w0 = 2 * np.pi / min(Pmax, max(4 * span, 3600.)); dw = 1. / (T * K * span)
        O.append((K, np.arange(w0, max(w1, w0 + dw * .5), dw), max(8, int(np.ceil(2 * np.pi * K * T / .5)))))
    return O


def search(t, T, JT, mask, gpu, top=40, apart=.25):
    """best places of one observation for pieces of length T"""
    R = spectra(t, T, mask)
    if R is None: return []
    P, w, mid, f0, df, pad = R; nj = P.shape[1] - 2 * pad; A = Adder(P, gpu); u = mid - mid.mean(); table = [(0., 0., 0.)]; n = 1
    A.add(np.zeros((1, len(mid)), int), pad, nj, 0)
    for K, W, nph in orbits(T, mid, JT):
        j1 = max(0, int((K / VMAX - f0) / df))
        if j1 >= nj: break
        G = np.stack(np.meshgrid(W, np.arange(nph) * 2 * np.pi / nph, indexing='ij'), -1).reshape(-1, 2)
        for a in range(0, len(G), A.nt):
            g = G[a:a + A.nt]; A.add(np.rint(2 * T * K * np.cos(g[:, :1] * u[None] + g[:, 1:])).astype(int), pad + j1, nj - j1, n); table += [(K, x, y) for x, y in g]; n += len(g)
    best, arg = A.result(); z = best[pad:pad + nj] / (2 * np.sqrt((w**2).sum())); arg = arg[pad:pad + nj]; r = int(apart / df); D = []; m = len(mid) / ((w**2).sum() / w.sum()**2 * len(mid))
    for _ in range(top):
        i = int(z.argmax())
        if z[i] <= 0: break
        K, W, ph = table[arg[i]]; D.append(dict(T=T, z=float(z[i]), f=f0 + i * df, K=K, W=W, ph=ph, tm=float(mid.mean()), lg=float(gamma.logsf(m + z[i] * np.sqrt(m), m) / np.log(10) + np.log10(n * nj * .3)))); z[max(0, i - r):i + r + 1] = -9
    return D


# ---------------------------------------------------------------- longer and longer coherent length
def compress(t, fr, dt):
    k = ((t - t[0]) / dt).astype(np.int64); _, i = np.unique(k, return_inverse=True); x = fr * t; x -= np.floor(x); x *= 2 * np.pi
    n = np.bincount(i).astype(float); return np.bincount(i, np.cos(x)), np.bincount(i, np.sin(x)), n, np.bincount(i, t) / n


@njit(fastmath=True, cache=True)
def coherent(c, s, n, t, gr, ng, fr, f, A, W, Ta, tc):
    """sum over groups of (Z2 - 2); phase = f (t - A sin W(t - Ta) - tc)"""
    X = np.zeros(ng); Y = np.zeros(ng); N = np.zeros(ng)
    for i in range(len(t)):
        g = f * (t[i] - A * np.sin(W * (t[i] - Ta)) - tc) - fr * t[i]; g = (g - np.floor(g)) * 2 * np.pi; x = np.cos(g); y = np.sin(g); k = gr[i]
        X[k] += c[i] * x - s[i] * y; Y[k] += s[i] * x + c[i] * y; N[k] += n[i]
    o = 0.; m = 0
    for k in range(ng):
        if N[k] > 30: o += 2 * (X[k]**2 + Y[k]**2) / N[k] - 2; m += 1
    return o, m


def grow(t, d, steps=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512)):
    """start from a place of the grid, fit, double the coherent length, repeat -> Z2 and (f, A, P, Tasc)"""
    T = d['T']; span = t[-1] - t[0]; tc = (t[0] + t[-1]) / 2; f = d['f']; W = d['W'] or 2 * np.pi / 20000.; K = max(d['K'], .1 / T); p = np.array([f, K / (f * W), W, d['tm'] - (d['ph'] + np.pi) / W])
    c, s, n, tt = compress(t, f, min(8., .06 / (K + .5 / T))); path = []
    for m in steps:
        L = min(T * m, span * 1.01); _, gr = np.unique(((tt - t[0]) / L).astype(np.int64), return_inverse=True); ng = gr.max() + 1; Le = min(L, np.pi / p[2]); Kt = max(p[0] * p[1] * p[2], .05 / L)
        st = np.array([.3 / L, .2 / (Le * p[0] * p[2]), .3 / (Le * Kt * span), .15 / (Le * Kt * p[2])]); best = None
        fun = lambda q: -coherent(c, s, n, tt, gr, ng, f, p[0] + q[0] * st[0], abs(p[1] + q[1] * st[1]), p[2] + q[2] * st[2], p[3] + q[3] * st[3], tc)[0]
        for a in (0, .7, -.7):
            x = np.array([a, 0, 0, 0.]); r = minimize(fun, x, method='Nelder-Mead', options=dict(maxiter=220, xatol=2e-3, fatol=2e-3, initial_simplex=np.vstack([x] + [x + .8 * np.eye(4)[i] for i in range(4)])))
            if best is None or r.fun < best.fun: best = r
        p = p + best.x * st; p[1] = abs(p[1]); o, mm = coherent(c, s, n, tt, gr, ng, f, *p, tc); path.append((round(L), round(o / (2 * np.sqrt(max(mm, 1))), 2)))
        if L >= span: break
    return float(o + 2), dict(f=float(p[0]), A=float(p[1]), P=float(2 * np.pi / p[2]), Ta=float(p[3]), tc=float(tc)), path


def z2(t, p):
    """power of the fundamental for a full solution, nothing fitted"""
    x = p['f'] * (t - p['A'] * np.sin(2 * np.pi / p['P'] * (t - p['Ta'])) - p['tc']); return 2 * abs(np.exp(2j * np.pi * (x - np.floor(x))).sum())**2 / len(t)


def halves(t, p):
    """orbit refitted in one half, power in the other half with nothing fitted (the best of 9 steps of frequency inside the error)"""
    O = []; cut = (t[0] + t[-1]) / 2
    for a, b in ((t[t < cut], t[t >= cut]), (t[t >= cut], t[t < cut])):
        span = a[-1] - a[0]; W = 2 * np.pi / p['P']; d = dict(T=min(span, 2048.), f=p['f'], W=W, K=p['A'] * p['f'] * W, tm=p['Ta'], ph=-np.pi); z, q, _ = grow(a, d)
        O.append((round(z, 1), round(max(z2(b, dict(q, f=q['f'] + k * .15 / span)) for k in range(-4, 5)), 1)))
    return O


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('mission', choices=('xmm', 'nicer', 'times')); ap.add_argument('files', nargs='+'); ap.add_argument('--orb', nargs='*', default=[])
    ap.add_argument('--ra', type=float); ap.add_argument('--dec', type=float); ap.add_argument('--emin', type=float, default=.5); ap.add_argument('--emax', type=float); ap.add_argument('--cpu', action='store_true', help='do not use a graphics card'); ap.add_argument('--out', help='write everything to this JSON file'); a = ap.parse_args()
    F = sorted(sum([glob.glob(f) for f in a.files], [])); t0 = time.time()
    if a.mission != 'times' and (a.ra is None or a.dec is None): ap.error('--ra and --dec are needed for the barycentre')
    if a.mission == 'xmm': t, ref = read_xmm(F[0], a.ra, a.dec, a.emin, a.emax or 8.)
    elif a.mission == 'nicer': t, ref = read_nicer(F, sorted(sum([glob.glob(f) for f in a.orb], [])), a.ra, a.dec, a.emin, a.emax or 10.)
    else: t, ref = np.sort(np.load(F[0]).astype(float)), None
    start = t[0]; t = t - start; gpu = False
    if not a.cpu:
        try: import cupy; gpu = cupy.cuda.runtime.getDeviceCount() > 0
        except Exception: pass
    print(f'{len(t)} photons, {t[-1]:.0f} s, {"graphics card" if gpu else "processor"}; reading took {time.time() - t0:.0f} s', flush=True); D = []
    for T, J in ((512, 10), (256, 12), (128, 12)) if t[-1] < 7e4 else ((512, 10), (256, 8), (128, 6)):
        t1 = time.time(); d = search(t, T, J, MASKS[a.mission], gpu); D += d; print(f'pieces of {T} s: {len(d)} places, best z {d[0]["z"] if d else 0:.1f} at {d[0]["f"] if d else 0:.3f} Hz, {time.time() - t1:.0f} s', flush=True)
    D.sort(key=lambda d: d['lg']); U = []
    for d in D:
        if all(abs(d['f'] - u['f']) > .1 for u in U): U.append(d)
    for d in U[:12]: d['Z2'], d['sol'], d['path'] = grow(t, d)
    V = sorted(U[:12], key=lambda d: -d['Z2']); print('\n   Z2      f (Hz)        P (s)   a sin i (light-ms)   z of the pieces')
    for d in V: print(f"{d['Z2']:7.1f}  {d['sol']['f']:12.6f}  {d['sol']['P']:9.1f}  {d['sol']['A'] * 1e3:9.2f}  {d['z']:12.1f} ({d['T']} s)")
    b = V[0]; p = b['sol']; h = halves(t, p); print(f"\nbest: orbit from the first half {h[0][0]}, second half with nothing fitted {h[0][1]}; the other way round {h[1][0]} and {h[1][1]} (noise: about 2-8)")
    if ref is not None:
        from astropy.time import Time
        k = round((p['tc'] - p['Ta']) / p['P']); print('ascending node MJD %.6f TDB, reference time MJD %.6f TDB' % tuple(Time(ref + (start + x) / 86400., format='mjd', scale='tt').tdb.mjd for x in (p['Ta'] + k * p['P'], p['tc'])))
    if a.out: json.dump(dict(files=F, photons=len(t), span=float(t[-1]), start=float(start), mjdref=ref, halves=h, candidates=V), open(a.out, 'w'), default=float, indent=1)
    print(f'all done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__': main()
