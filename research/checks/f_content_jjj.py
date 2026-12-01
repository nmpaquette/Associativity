"""F-content of JJJ associativity (3.4) at order lam*hbar^{3/2}, general s  (paper B.4.1)."""
import sys
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl
from assoc.fcoeff import *
from assoc.coeffs import *

def residual(g, t, r, s, ifun=None):
    ifun = ifun or (lambda T,R,ks: i_scalar(1,T,R,ks))
    bad=tot=0
    def i_terms(T,R,A,B):
        # yields (k1,k2,d,val) for i^(1)_{(T,R)}[k1,k2]^{d}_{AB}
        for ks in compositions(sub(add(T,R),(2,2)),2):
            v=ifun(T,R,ks)
            if v==0: continue
            for D,cv in g.chain(1).get((A,B),()):
                yield ks[0],ks[1],D[0],v*cv
    def a_terms(T,R,A,B):
        # yields (kJ,dJ,kT,dT,val): a^(1)_{(T,R)} :J_{dJ}[kJ] Jt_{dT}[kT]:
        for Kt in compositions(sub(add(T,R),(1,1)),2):
            fv=f(1,T,R,Kt)
            if fv==0: continue
            for D,cv in g.chain(2).get((A,B),()):
                for p in (0,1):
                    yield Kt[p],D[p],Kt[1-p],D[1-p],fv*cv
    for a,b,c in product(range(g.dim),repeat=3):
        P={}
        def put(kF,d,k,coef):
            if coef==0 or not nonneg(kF,k): return
            key=(kF,d,k); P[key]=P.get(key,0)+coef
        # LHS = -(L1+L2+L3)
        for d,fv in g.fnz[a][b]:
            for k1,k2,e,v in i_terms(s,add(t,r),c,d): put(k1,e,k2,-fv*v)
        for kJ,dJ,kT,dT,v in a_terms(t,r,a,b):
            put(sub(add(s,kJ),(1,1)),dT,kT,-v*g.Kdn[c][dJ]*(kJ[0]*s[1]-kJ[1]*s[0]))
        for k1,k2,d2,v in i_terms(t,r,a,b):
            for e,fv in g.fnz[d2][c]: put(k1,e,add(k2,s),+v*fv)
        # RHS = R(a,t;b,r) - R(b,r;a,t); residual = LHS - RHS
        for sign,A,T,B,R in ((1,a,t,b,r),(-1,b,r,a,t)):
            for e,fv in g.fnz[B][c]:
                for k1,k2,d,v in i_terms(T,add(R,s),A,e): put(k1,d,k2,-sign*fv*v)
            for kJ,dJ,kT,dT,v in a_terms(R,s,B,c):
                put(sub(add(T,kJ),(1,1)),dT,kT,-sign*v*g.Kdn[A][dJ]*(kJ[0]*T[1]-kJ[1]*T[0]))
            for k1,k2,d2,v in i_terms(R,s,B,c):
                for e,fv in g.fnz[d2][A]: put(k1,e,add(k2,T),+sign*v*fv)
        tot+=len(P); bad+=sum(v!=0 for v in P.values())
    return bad,tot

if __name__=='__main__':
    for N in (2,3):
        g=sl(N)
        for t,r,s in [((1,1),(1,1),(0,0)),((1,1),(1,0),(0,1)),((1,1),(1,1),(0,1)),((1,1),(1,1),(1,1)),((1,2),(1,1),(1,0)),((2,1),(1,1),(1,1)),((0,2),(2,1),(1,1)),((2,2),(1,2),(2,1))]:
            print(g.name,t,r,s,'paper i:',residual(g,t,r,s),' | i -> -i:',residual(g,t,r,s,lambda T,R,ks:-i_scalar(1,T,R,ks)))
