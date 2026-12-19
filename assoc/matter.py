"""Matter extension of assoc/paper.py: generators ('M', i, t) and ('Mt', i, t) (fermionic),
with R a direct sum of flavours: N_f copies of (fundamental + anti-fundamental) of sl(N) (or of the
defining representation of so(N), sp(N)) and, for sl(N), copies of wedge^2 F + wedge^2 F* (class Rep).

Conventions (paper sections 2.2, 3.2)
-------------------------------------
t_a e_i = rho_a^j_i e_j.  The structure constants of g_R are f_ab^c and
    g_{ia}^j = -rho_a^j_i ,   g^i_{aj} = +rho_a^i_j   (antisymmetric in the lower pair),
    g_{ij}^d = g^k_{ai} R_{kj} K^{ad}                 (the R x R -> g* constant of (2.18); see SX),
with R_{ij} the symmetric invariant pairing.  The tensors G are the chains

    G^{A_1..A_n}_{XY} = F^{A_1}_{X E_1} eta^{E_1 E_1'} F^{A_2}_{E_1' E_2} ... F^{A_n}_{Y E'}

(eta = K or R; index types follow from the types of the A's), which reduce to
K^{d_1..d_n}_{ab} of paper eq. (3.14) when every index is in g, and reproduce the four examples
given below paper eq. (3.15).  The matter coefficients a*, d*, e*, h* are reference eqs. (3.11)-(3.14).

Tree level:  M_i[t] J_a[r] ~ g_{ia}^j M_j[t+r]/z,  Mt likewise,  Mt_i[t] M_j[r] ~ g_{ij}^d Jt_d[t+r]/z
are the m = 0 members of d_*, e_*, h_* with f^(0) = -1.
Engine weights: M, Mt -> 1 (hbar weight 1/2 each).
"""

from fractions import Fraction

from . import paper
from .fcoeff import add, compositions, f, nonneg, sub
from .paper import Paper, slot_insert

paper.RANK.update({'M': 3, 'Mt': 4})
paper.WEIGHT.update({'M': 1, 'Mt': 1})


# Sign conventions, kept as named constants so the convention is visible in one place.  They are
# fixed by associativity: of the 32 choices only this one satisfies the one-loop identities
# (Mt M J), (M J J), (Mt J J), (M Mt J).  They do not depend on the representation: the same identities
# hold with them for wedge^2 F + wedge^2 F* (tests/test_asym.py).
# SX = -1 means  g_{ij}^d = g^k_{a i} R_{kj} K^{ad} = +rho_a^k_i R_{kj} K^{ad}
# (lower pair of g in the order (a, i)); with the other order a_* would change sign.
SX = -1     # overall sign of g_{ij}^d relative to  g_{ia}^k R_{kj} K^{ad}
SA = 1      # overall sign of a_*
SO = 1      # relative sign of the a_* terms with j placed before i in the chain
SD = 1      # sign of the loop (n >= 1) terms of d_*, e_*
SH = 1      # sign of the loop (n >= 1) terms of h_*


class Rep:
    """Matter representation R as a direct sum of flavours, built from the defining matrices g.gens:

        nf   flavours  F + F*                  (real=True: nf copies of the real defining representation)
        asym flavours  wedge^2 F + wedge^2 F*  (sl(N) only; real=False)

    Indices run flavour by flavour, the nf defining flavours first.  Inside a flavour V + V* the
    components of V come first, then those of V* in the same order, and the invariant pairing is
    R(e_s, e*_s') = R(e*_s', e_s) = delta_{s s'}  (symmetric).  wedge^2 F has the basis
    e_i ^ e_j (i < j, in lexicographic order) with  t_a (e_i ^ e_j) = t_a e_i ^ e_j + e_i ^ t_a e_j;
    for N = 2 it is the trivial representation and for N = 3 it is F* (e_i ^ e_j = eps_ijk e*_k).
    ``blocks`` lists the flavours as (offset, kind, dim V) with kind 'F' or 'A', and ``labels`` names
    every index (see ``label``)."""

    def __init__(self, g, nf, real=False, asym=0):
        if asym and real:
            raise ValueError("the antisymmetric square is set up for sl(N) only (real=False)")
        self.g, self.nf, self.asym = g, nf, asym
        N = len(g.gens[0])
        self.real = real          # real=True: nf copies of the (real) defining representation itself
        self.block = N if real else 2 * N               # size of one defining flavour
        self.pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]       # basis of wedge^2 F
        self.blocks = [(fl * self.block, 'F', N) for fl in range(nf)]
        for c in range(asym):
            self.blocks.append((nf * self.block + c * 2 * len(self.pairs), 'A', len(self.pairs)))
        self.dim = nf * self.block + asym * 2 * len(self.pairs)
        self._flavour = [fl for fl, (o, kind, d) in enumerate(self.blocks) for _ in range(d if real else 2 * d)]
        # the action on V, one sparse matrix per generator and kind:  act[kind][a][s] = [(j, (t_a)^j_s)]
        # and its negative transpose, the action on V*
        act = {'F': [[[(j, T[j][s]) for j in range(N) if T[j][s] != 0] for s in range(N)] for T in g.gens]}
        if asym:
            pos = {p: s for s, p in enumerate(self.pairs)}
            act['A'] = []
            for T in g.gens:
                cols = []
                for i, j in self.pairs:
                    acc = {}
                    for k in range(N):
                        if T[k][i] != 0 and k != j:           # (t e_i) ^ e_j
                            q, sg = (pos[(k, j)], 1) if k < j else (pos[(j, k)], -1)
                            acc[q] = acc.get(q, 0) + sg * T[k][i]
                        if T[k][j] != 0 and k != i:           # e_i ^ (t e_j)
                            q, sg = (pos[(i, k)], 1) if i < k else (pos[(k, i)], -1)
                            acc[q] = acc.get(q, 0) + sg * T[k][j]
                    cols.append([(q, v) for q, v in sorted(acc.items()) if v != 0])
                act['A'].append(cols)
        dual = {}
        for kind, mats in act.items():
            dual[kind] = []
            for cols in mats:
                tr = [[] for _ in cols]
                for s, col in enumerate(cols):
                    for j, v in col:
                        tr[j].append((s, -v))
                dual[kind].append(tr)
        # rho[a][i] = [(j, rho_a^j_i)]
        self.rho = []
        for a in range(g.dim):
            col = {}
            for o, kind, d in self.blocks:
                for s in range(d):
                    col[o + s] = [(o + j, v) for j, v in act[kind][a][s]]
                    if not real:
                        col[o + d + s] = [(o + d + j, v) for j, v in dual[kind][a][s]]
            self.rho.append(col)
        self.Rup = {}
        for o, kind, d in self.blocks:
            for s in range(d):
                if real:
                    self.Rup[o + s] = [(o + s, Fraction(1))]
                else:
                    self.Rup[o + s] = [(o + d + s, Fraction(1))]
                    self.Rup[o + d + s] = [(o + s, Fraction(1))]
        self.Rdn = self.Rup
        # index T(R):  Tr_R(rho_a rho_b) = T(R) K_ab
        a, b = next((a, b) for a in range(g.dim) for b in range(g.dim) if g.Kdn[a][b] != 0)
        tr = sum(v * w for i in range(self.dim) for j, v in self.rho[b][i] for k, w in self.rho[a][j] if k == i)
        self.TR = tr / g.Kdn[a][b]
        self._F, self._step, self._G = {}, {}, {}

    def flavour(self, i):
        return self._flavour[i]

    def index(self, flavour, component, bar=False):
        """Index of a component of a flavour (0-based): for a defining flavour component = 0..N-1 of F
        (bar=False) or F* (bar=True); for an antisymmetric flavour component = (i, j), i < j, or its
        position in ``pairs``, of wedge^2 F (bar=False) or its dual (bar=True)."""
        o, kind, d = self.blocks[flavour]
        if kind == 'A' and not isinstance(component, int):
            component = self.pairs.index(tuple(component))
        if not 0 <= component < d:
            raise ValueError("matter component out of range")
        return o + (d if (bar and not self.real) else 0) + component

    def label(self, i):
        """Name of the matter index i, flavours and components counted from 1:  F3_2 and Fb3_2 are
        the components e_2 of F and e*_2 of F* in flavour 3;  A9_1_2 and Ab9_1_2 are e_1 ^ e_2 of
        wedge^2 F and its dual basis vector in flavour 9."""
        fl = self._flavour[i]
        o, kind, d = self.blocks[fl]
        s = i - o
        bar, s = ('b', s - d) if s >= d else ('', s)
        comp = f"{s + 1}" if kind == 'F' else "%d_%d" % tuple(x + 1 for x in self.pairs[s])
        return f"{kind}{bar}{fl + 1}_{comp}"

    @property
    def labels(self):
        return [self.label(i) for i in range(self.dim)]

    def quartic(self, x):
        """Tr_R X^4 for X = sum_a x[a] t_a."""
        tot = 0
        seen = {}
        for o, kind, d in self.blocks:
            if kind not in seen:
                X = [[0] * d for _ in range(d)]
                for a, xa in enumerate(x):
                    if xa:
                        for s in range(d):
                            for j, v in self.rho[a][o + s]:
                                X[j - o][s] += xa * v
                X2 = [[sum(X[i][k] * X[k][j] for k in range(d)) for j in range(d)] for i in range(d)]
                seen[kind] = sum(X2[i][k] * X2[k][i] for i in range(d) for k in range(d))
            tot += seen[kind] * (1 if self.real else 2)
        return tot

    # F[(Atype, curtype)][cur] = [(A, E, F^A_{cur E})]
    def F(self, At, ct):
        key = (At, ct)
        if key not in self._F:
            g, out = self.g, {}
            if key == ('g', 'g'):
                for a in range(g.dim):
                    out[a] = [(d, e, g.f[a][e][d]) for e in range(g.dim) for d in range(g.dim) if g.f[a][e][d] != 0]
            elif key == ('R', 'g'):                 # g^i_{a j} = rho_a^i_j
                for a in range(g.dim):
                    out[a] = [(i, j, v) for j in range(self.dim) for i, v in self.rho[a][j]]
            elif key == ('R', 'R'):                 # g^j_{i e} = -rho_e^j_i
                for i in range(self.dim):
                    out[i] = [(j, e, -v) for e in range(g.dim) for j, v in self.rho[e][i]]
            else:                                   # g_{ij}^d = -rho_a^k_i R_{kj} K^{ad}
                for i in range(self.dim):
                    acc = {}
                    for a in range(g.dim):
                        for k, v in self.rho[a][i]:
                            for j, rv in self.Rdn[k]:
                                for d in range(g.dim):
                                    kv = g.Kup[a][d]
                                    if kv != 0:
                                        acc[(d, j)] = acc.get((d, j), 0) - SX * v * rv * kv
                    out[i] = [(d, j, v) for (d, j), v in acc.items() if v != 0]
            self._F[key] = out
        return self._F[key]

    @staticmethod
    def etype(At, ct):
        return 'g' if At == ct else 'R'

    def step(self, At, ct):
        """[cur] -> [(A, E', sum_E F^A_{cur E} eta^{E E'})]"""
        key = (At, ct)
        if key not in self._step:
            et = self.etype(At, ct)
            out = {}
            for cur, lst in self.F(At, ct).items():
                acc = {}
                for A, E, v in lst:
                    if et == 'g':
                        for E2 in range(self.g.dim):
                            kv = self.g.Kup[E][E2]
                            if kv != 0:
                                acc[(A, E2)] = acc.get((A, E2), 0) + v * kv
                    else:
                        for E2, rv in self.Rup[E]:
                            acc[(A, E2)] = acc.get((A, E2), 0) + v * rv
                out[cur] = [(A, E2, v) for (A, E2), v in acc.items() if v != 0]
            self._step[key] = out
        return self._step[key]

    def G(self, types, Xt, X, Yt, Y):
        """[(A_1..A_n), value] for G^{A_1..A_n}_{XY}; types = tuple of 'g'/'R' for the A's."""
        key = (types, Xt, X, Yt, Y)
        if key not in self._G:
            states = {((), X): Fraction(1)}
            ct = Xt
            for At in types[:-1]:
                st = self.step(At, ct)
                new = {}
                for (As, cur), v in states.items():
                    for A, E2, w in st.get(cur, ()):
                        k = (As + (A,), E2)
                        new[k] = new.get(k, 0) + v * w
                states = new
                ct = self.etype(At, ct)
            out = {}
            if self.etype(types[-1], Yt) == ct:
                last = self.F(types[-1], Yt).get(Y, ())
                for (As, cur), v in states.items():
                    for A, E, w in last:
                        if E == cur:
                            k = As + (A,)
                            out[k] = out.get(k, 0) + v * w
            self._G[key] = [(k, v) for k, v in out.items() if v != 0]
        return self._G[key]


class PaperMatter(Paper):
    def __init__(self, g, order, nf, real=False, asym=0, **kw):
        super().__init__(g, order, **kw)
        self.rep = Rep(g, nf, real=real, asym=asym)
        self.colour = g.CA - self.rep.TR
        self.alg.parity = lambda x: 1 if x[0] in ('M', 'Mt') else 0

    def table(self, g1, g2):
        pair = (g1[0], g2[0])
        if pair == ('J', 'J'):
            t = super().table(g1, g2)
            self._astar(t[1], g1[1], g1[2], g2[1], g2[2])
            return t
        if pair in (('M', 'J'), ('Mt', 'J')):
            return self._MJ(g1[0], g1[1], g1[2], g2[1], g2[2])
        if pair == ('Mt', 'M'):
            return self._MtM(g1[1], g1[2], g2[1], g2[2])
        return super().table(g1, g2)

    def _astar(self, p1, a, t, b, r):
        """J J -> hbar^n a_* : M_i[k1] Mt_j[k2] Jt^(n-1) :"""
        K = add(t, r)
        for n in range(1, self.N + 1):
            pn = sub(K, (n, n))
            if not nonneg(pn):
                break
            for pi in range(n + 1):
                for pj in range(n + 1):
                    if pi == pj:
                        continue
                    types = tuple('R' if s in (pi, pj) else 'g' for s in range(n + 1))
                    Gs = self.rep.G(types, 'g', a, 'g', b)
                    if not Gs:
                        continue
                    others = [s for s in range(n + 1) if s not in (pi, pj)]
                    for ks in compositions(pn, n + 1):
                        args = [None] * (n + 1)
                        args[pi], args[pj] = ks[0], ks[1]
                        for q, s in enumerate(others):
                            args[s] = ks[2 + q]
                        fv = f(n, t, r, tuple(args))
                        if fv == 0:
                            continue
                        for A, gv in Gs:
                            letters = [(('M', A[pi], ks[0]), 0), (('Mt', A[pj], ks[1]), 0)] + \
                                      [self.Jt(A[s], args[s]) for s in others]
                            self._put_ordered(p1, letters, SA * (SO if pj < pi else 1) * fv * gv)

    def _put_ordered(self, el, letters, coef):
        """letters = [M, Mt, Jt...]: already in canonical type order; sort only the Jt's."""
        head = [l for l in letters if l[0][0] != 'Jt']
        tail = sorted((l for l in letters if l[0][0] == 'Jt'), key=self.alg.lkey)
        key = (tuple(head + tail), None)
        nv = el.get(key, 0) + coef
        if nv == 0:
            el.pop(key, None)
        else:
            el[key] = nv

    def _MJ(self, typ, i, t, b, r):
        """M_i[t] J_b[r] -> hbar^n d_* : M_j[k1] Jt^n :   (same for Mt: e_* = d_*)"""
        p1 = {}
        K = add(t, r)
        for n in range(0, self.N + 1):
            pn = sub(K, (n, n))
            if not nonneg(pn):
                break
            for p in range(n + 1):
                types = tuple('R' if s == p else 'g' for s in range(n + 1))
                Gs = self.rep.G(types, 'R', i, 'g', b)
                if not Gs:
                    continue
                for ks in compositions(pn, n + 1):
                    args = slot_insert(ks[1:], p, ks[0])
                    fv = f(n, t, r, args)
                    if fv == 0:
                        continue
                    for A, gv in Gs:
                        letters = [((typ, A[p], ks[0]), 0)] + [self.Jt(A[s], args[s]) for s in range(n + 1) if s != p]
                        self._put_ordered(p1, letters, (SD if n else 1) * fv * gv)
        return {1: p1}

    def _MtM(self, i, t, j, r):
        """Mt_i[t] M_j[r] -> hbar^n h_* : Jt^(n+1) :"""
        p1 = {}
        K = add(t, r)
        for n in range(0, self.N + 1):
            pn = sub(K, (n, n))
            if not nonneg(pn):
                break
            Gs = self.rep.G(('g',) * (n + 1), 'R', i, 'R', j)
            for ks in compositions(pn, n + 1):
                fv = f(n, t, r, ks)
                if fv == 0:
                    continue
                for A, gv in Gs:
                    self._put_ordered(p1, [self.Jt(A[s], ks[s]) for s in range(n + 1)], (SH if n else 1) * fv * gv)
        return {1: p1}

    def gens(self, typ, labels, flavours=(0,)):
        if typ in ('M', 'Mt'):
            return [(typ, i, t) for t in labels for i in range(self.rep.dim) if self.rep.flavour(i) in flavours]
        return super().gens(typ, labels)
