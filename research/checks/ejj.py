"""EJJ associativity (3.5) at order lam hbar^{3/2}: tests j^(1) (sign relative to tree level, tensor). Everything multiplied by beta(t)."""
import sys
from itertools import product
from assoc.algebra import sl
from assoc.fcoeff import *
from assoc.coeffs import *

def residual(g,t,r,s,sgn=1):
    bad=tot=0
    def bj_terms(T,R,x):   # beta(T) j^(1)_{(T,R)}[k1,k2]^{d1 d2}_x
        for ks in compositions(sub(add(T,R),(2,2)),2):
            v=sgn*bj_scalar(1,T,R,ks)
            if v==0: continue
            for D,tv in g.jtensor(2).get(x,()):
                yield ks,D,v*tv
    for b,c in product(range(g.dim),repeat=2):
        P={}
        def put(letters,coef):
            if coef==0 or not all(nonneg(k) for _,k in letters): return
            key=tuple(sorted(letters)); P[key]=P.get(key,0)+coef
        # LHS: E_(0) X_bc
        for d,fv in g.fnz[b][c]:
            for ks,D,v in bj_terms(t,add(r,s),d): put([(D[0],ks[0]),(D[1],ks[1])],fv*v)
        for Kt in compositions(sub(add(r,s),(1,1)),2):
            fv=f(1,r,s,Kt)
            if fv==0: continue
            for D,cv in g.chain(2).get((b,c),()):
                for p in (0,1):
                    k1=Kt[p]
                    put([(D[p],sub(add(t,k1),(1,1))),(D[1-p],Kt[1-p])], fv*cv*(t[0]*k1[1]-t[1]*k1[0]))
        # RHS: J_b(0) O_c - J_c(0) O_b ; subtract
        for sign,x,lx,y,ly in ((1,b,r,c,s),(-1,c,s,b,r)):
            tau=t[0]*ly[1]-t[1]*ly[0]
            K0=sub(add(t,ly),(1,1))
            if tau and nonneg(K0):
                for L in compositions(sub(add(K0,lx),(1,1)),2):
                    gv=f(1,K0,lx,L)
                    if gv==0: continue
                    for G,chv in g.chain(2).get((y,x),()):
                        put([(G[0],L[0]),(G[1],L[1])], -sign*tau*(-1)*gv*chv)
            for ks,D,v in bj_terms(t,ly,y):
                for slot in (0,1):
                    for e,fv in g.fnz[D[slot]][x]:
                        letters=[(D[0],ks[0]),(D[1],ks[1])]; letters[slot]=(e,add(ks[slot],lx))
                        put(letters, -sign*v*(-1)*fv)
        tot+=len(P); bad+=sum(v!=0 for v in P.values())
    return bad,tot
for N in (2,3):
    g=sl(N)
    for t,r,s in [((1,1),(1,1),(0,1)),((1,2),(1,1),(1,0)),((2,1),(1,1),(1,1)),((0,2),(2,1),(1,1)),((2,2),(1,2),(2,1))]:
        print(g.name,t,r,s,'paper j:',residual(g,t,r,s),' j -> -j:',residual(g,t,r,s,-1))
