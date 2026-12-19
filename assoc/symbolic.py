"""OPEs with open colour indices: every term of X(z) Y(0) at a given loop order, as
(evaluated rational coefficient) x (named colour tensor) x (normal-ordered operator).

    from assoc.symbolic import ope_terms, show
    terms = ope_terms(3, ('J', (3, 0)), ('J', (0, 4)))        # three loops
    print(show(3, ('J', (3, 0)), ('J', (0, 4))))              # the same, as text

    python -m assoc terms 3 "J[3,0]" "J[0,4]"                 # command line

No gauge algebra is chosen: the answer is valid for every theory, with the two theory-dependent
numbers left as symbols,  nu = C_A - T(R)  and  lam^2 = lambda_{g,R}^2 of the anomaly condition, paper eq. (2.10)
(pass nu=..., lam_sq=... or a Theory to have them multiplied in).  Supported pairs:
J J, Jt J, E J, F J (first operator at z, second at 0; colour indices a, b).

A term is a dict
    pole       1 or 2
    prefactor  'hbar^m' or 'lam-hat hbar^(m+1/2)'              (times u^m, u = 1/(16 pi^2))
    factor     None, 'nu' or 'lam^2'                            symbolic theory factor
    coeff      Fraction                                         the evaluated scalar
    family     which coefficient of the paper it is ('a', 'b_K', 'c_P', 'i', 'g', 'h1', 'h2', ...)
    tensor     (name, parameters, slots): name in 'K', 'P', 'Q', 'J', 'G';
               slots = for each index of the tensor, the position in `fields` it is contracted with
    fields     tuple of (type, label, derivatives, colour): type 'J', 'Jt', 'E', 'F', 'M', 'Mt';
               colour is 'd' (adjoint index), 'i' (matter index) or None

Tensors:  K^{d_1..d_n}_{ab} = the chain of paper eq. (3.14);  J^{d_1..d_n}_b = K^{d_1 e} K^{d_2..d_n}_{eb};
P_p, Q_p = the chain products of assoc/kpq.py;  G = the mixed gauge/matter chain given below paper eq. (3.15).
Sums over output labels are over ORDERED label lists: every term returned is to be added as it
stands, with no symmetry factor.
"""
from fractions import Fraction

from . import kpq
from .coeffs import beta_j_coefficient, i_coefficient
from .fcoeff import compositions, f

HB = 'hbar^%d'
AX = 'lam-hat hbar^(%d/2)'      # filled with 2m + 1


def _beta(k):
    return k[0] + k[1]


def _ins(seq, p, x):
    return seq[:p] + (x,) + seq[p:]


def _term(pole, prefactor, factor, coeff, family, tensor, fields):
    return {'pole': pole, 'prefactor': prefactor, 'factor': factor, 'coeff': coeff, 'family': family,
            'tensor': tensor, 'fields': tuple(fields)}


def _jj(m, t, r, matter):
    out = []
    tot = (t[0] + r[0] - m, t[1] + r[1] - m)
    if min(tot) < 0:
        return out
    hb, ax = HB % m, AX % (2 * m + 1)
    ident = tuple(range(m + 1))
    # a: one J and m Jt on the chain K^{d_1..d_{m+1}}
    for ks in compositions(tot, m + 1):
        fv = f(m, t, r, ks)
        if fv:
            for p in range(m + 1):
                fields = [('J' if s == p else 'Jt', ks[s], 0, 'd') for s in range(m + 1)]
                out.append(_term(1, hb, None, fv, 'a', ('K', (), ident), fields))
    # b, c (complete: b + lam-hat^2 d, c + lam-hat^2 e) on K, P_p, Q_p
    idm = tuple(range(m))
    for ks in compositions(tot, m):
        s = kpq.coefficients(m, t, r, ks)
        fields = [('Jt', k, 0, 'd') for k in ks]
        dfields = [('Jt', ks[0], 1, 'd')] + fields[1:]
        fams = [('K', None, 'nu')] + [('P', p, 'lam^2') for p in range(1, m)] + [('Q', p, 'lam^2') for p in range(m - 1)]
        for name, p, factor in fams:
            par = () if p is None else (p,)
            v = s['B'][name] if p is None else s['B'][name][p]
            if v:
                out.append(_term(2, hb, factor, v, 'b_' + name, (name, par, idm), fields))
            cs = s['C'][name] if p is None else s['C'][name][p]
            for i in range(1, m + 1):
                if cs[i]:                                # tensor indices (d_2..d_i, d_1, d_{i+1}..d_m)
                    slots = tuple(range(1, i)) + (0,) + tuple(range(i, m))
                    out.append(_term(1, hb, factor, cs[i], 'c_' + name, (name, par, slots), dfields))
    # i: F[k_1] Jt^m on K^{d_1..d_m}
    tot1 = (tot[0] - 1, tot[1] - 1)
    if min(tot1) >= 0:
        for ks in compositions(tot1, m + 1):
            v = i_coefficient(m, t, r, ks)
            if v:
                fields = [('F', ks[0], 0, None)] + [('Jt', k, 0, 'd') for k in ks[1:]]
                out.append(_term(1, ax, None, v, 'i', ('K', (), tuple(range(1, m + 1))), fields))
    # g, h_1, h_2: E[k_1] Jt^m on K^{d_1..d_m}
    slots = tuple(range(1, m + 1))
    for ks in compositions(tot, m + 1):
        k1, rest = ks[0], ks[1:]
        if _beta(k1) == 0:
            continue
        gv = h1v = Fraction(0)
        part = 0
        for p in range(m + 1):
            fv = f(m, t, r, _ins(rest, p, k1))
            gv += -_beta(k1) * fv
            h1v += (part - _beta(t)) * fv
            if p < m:
                part += _beta(rest[p]) + 2
        jts = [('Jt', k, 0, 'd') for k in rest]
        if gv:
            out.append(_term(2, ax, None, gv, 'g', ('K', (), slots), [('E', k1, 0, None)] + jts))
        if h1v:
            out.append(_term(1, ax, None, h1v, 'h1', ('K', (), slots), [('E', k1, 1, None)] + jts))
        for q in range(m):
            seq = rest[1:q + 1] + (rest[0],) + rest[q + 1:]
            v = sum(-_beta(k1) * f(m, t, r, _ins(seq, p, k1)) for p in range(q + 1, m + 1))
            if v:
                fields = [('E', k1, 0, None)] + [('Jt', seq[x], 1 if x == q else 0, 'd') for x in range(m)]
                out.append(_term(1, ax, None, v, 'h2', ('K', (), slots), fields))
    # a_*: M Mt Jt^(m-1) on the mixed chain G (only in theories with matter)
    if matter:
        for pi in range(m + 1):
            for pj in range(m + 1):
                if pi == pj:
                    continue
                others = [s for s in range(m + 1) if s not in (pi, pj)]
                types = tuple('R' if s in (pi, pj) else 'g' for s in range(m + 1))
                for ks in compositions(tot, m + 1):
                    args = [None] * (m + 1)
                    args[pi], args[pj] = ks[0], ks[1]
                    for q, s in enumerate(others):
                        args[s] = ks[2 + q]
                    fv = f(m, t, r, tuple(args))
                    if not fv:
                        continue
                    fields = [('M', ks[0], 0, 'i'), ('Mt', ks[1], 0, 'i')] + [('Jt', args[s], 0, 'd') for s in others]
                    pos = {pi: 0, pj: 1}
                    pos.update({s: 2 + q for q, s in enumerate(others)})
                    out.append(_term(1, hb, None, fv, 'a_*', ('G', types, tuple(pos[s] for s in range(m + 1))), fields))
    return out


def _jtj(m, t, r):
    tot = (t[0] + r[0] - m, t[1] + r[1] - m)
    out = []
    if min(tot) < 0:
        return out
    for ks in compositions(tot, m + 1):
        fv = f(m, t, r, ks)
        if fv:
            out.append(_term(1, HB % m, None, fv, 'f', ('K', (), tuple(range(m + 1))), [('Jt', k, 0, 'd') for k in ks]))
    return out


def _ej(m, t, r):
    if _beta(t) == 0:
        raise ValueError("E[0,0] does not exist")
    tot = (t[0] + r[0] - m - 1, t[1] + r[1] - m - 1)
    out = []
    if min(tot) < 0:
        return out
    for ks in compositions(tot, m + 1):
        v = beta_j_coefficient(m, t, r, ks) / _beta(t)
        if v:
            out.append(_term(1, AX % (2 * m + 1), None, v, 'j', ('J', (), tuple(range(m + 1))), [('Jt', k, 0, 'd') for k in ks]))
    return out


def _fj(m, t, r):
    tot = (t[0] + r[0] - m, t[1] + r[1] - m)
    out = []
    if min(tot) < 0:
        return out
    slots = tuple(range(m + 1))
    for ks in compositions(tot, m + 1):
        fv = f(m, t, r, ks)
        if fv:
            jts = [('Jt', k, 0, 'd') for k in ks]
            out.append(_term(2, AX % (2 * m + 1), None, -Fraction(_beta(ks[0]) + 2, _beta(t) + 2) * fv, 'k', ('J', (), slots), jts))
            out.append(_term(1, AX % (2 * m + 1), None, -fv, 'l', ('J', (), slots), [('Jt', ks[0], 1, 'd')] + jts[1:]))
    return out


def ope_terms(m, X, Y, matter=True):
    """Every m-loop term of X(z) Y(0); X, Y = (type, label), e.g. ('J', (3, 0)).  m >= 1 for J J
    (m >= 0 otherwise).  matter=False drops the terms that exist only in theories with matter."""
    (tx, t), (ty, r) = (X[0], tuple(X[1])), (Y[0], tuple(Y[1]))
    if min(t + r) < 0:
        raise ValueError("labels are pairs of non-negative integers")
    if ty != 'J' or tx not in ('J', 'Jt', 'E', 'F'):
        raise ValueError("supported pairs: J J, Jt J, E J, F J")
    if tx == 'J':
        if m < 1:
            raise ValueError("J J: loop order m >= 1 (tree level is paper eq. (2.12))")
        return _jj(m, t, r, matter)
    if m < 0:
        raise ValueError("m >= 0")
    return {'Jt': _jtj, 'E': _ej, 'F': _fj}[tx](m, t, r)


# ------------------------------------------------------------------------- text
_HEAD = {'a': 'a: one J on the chain', 'b_K': 'b on the chain K', 'b_P': 'b on P_p', 'b_Q': 'b on Q_p',
         'c_K': 'c on the chain K', 'c_P': 'c on P_p', 'c_Q': 'c on Q_p', 'i': 'i: axion F', 'g': 'g: axion E',
         'h1': 'h_1: axion dE', 'h2': 'h_2: axion E, one dJt', 'a_*': 'a_*: matter bilinear M Mt',
         'f': 'f', 'j': 'j', 'k': 'k', 'l': 'l'}


def _names(fields):
    """index name of each field: d1, d2, .. for adjoint, i, j for matter, None for E, F"""
    out, nd, nm = [], 0, 0
    for typ, k, n, col in fields:
        if col == 'd':
            nd += 1
            out.append(f"d{nd}")
        elif col == 'i':
            out.append("ij"[nm])
            nm += 1
        else:
            out.append(None)
    return out


def format_term(term, lower='ab'):
    names = _names(term['fields'])
    name, par, slots = term['tensor']
    head = name + (f"_{par[0]}" if name in ('P', 'Q') else '')
    ten = f"{head}^{{{' '.join(names[s] for s in slots)}}}_{{{lower}}}"
    ops = ' '.join(('d' * n) + typ + (f"_{nm}" if nm else '') + f"[{k[0]},{k[1]}]"
                   for (typ, k, n, col), nm in zip(term['fields'], names))
    return ten, ops


def show(m, X, Y, nu=None, lam_sq=None, matter=False):
    """The OPE as text.  With nu and lam_sq given (numbers) the theory factors are multiplied in.
    matter=True adds the M Mt terms of J J, which exist only in theories with matter.  The m + 1
    a-terms that differ only in which field is the J are printed as one line.  With lam_sq = 0
    (no axion) the terms proportional to lam-hat are left out."""
    terms = ope_terms(m, X, Y, matter=matter)
    no_axion = lam_sq is not None and Fraction(lam_sq) == 0
    dropped = [x for x in terms if no_axion and 'lam-hat' in x['prefactor']]
    terms = [x for x in terms if not (no_axion and 'lam-hat' in x['prefactor'])]
    lower = 'ab' if X[0] in ('J', 'Jt') else 'b'
    lab = lambda Z, idx: f"{Z[0]}{'_' + idx if Z[0] in ('J', 'Jt') else ''}[{Z[1][0]},{Z[1][1]}]"
    lines = [f"{lab(X, 'a')}(z) {lab(Y, 'b')}(0)  at {m} loop{'s' if m != 1 else ''}",
             f"each line:  coefficient  x  colour tensor  x  :operator:   (times u^{m}, u = 1/(16 pi^2); "
             "repeated indices summed)"]
    if any(x['factor'] for x in terms):
        if nu is None or lam_sq is None:
            lines.append("nu = C_A - T(R),  lam^2 = lambda_{g,R}^2 of paper eq. (2.10)")
        else:
            lines.append(f"evaluated with nu = {nu}, lam^2 = {lam_sq}")
    if dropped:
        lines.append("lam^2 = 0: the axion decouples, so the terms with E, F (overall factor lam-hat) are left out")
    if not terms and not dropped:
        lines.append("no terms: the labels do not support this loop order")
    groups = {}
    for x in terms:
        groups.setdefault((x['prefactor'], -x['pole'], x['family']), []).append(x)
    last = None
    order = list(_HEAD)
    for key in sorted(groups, key=lambda k: (k[0] != HB % m, k[1], order.index(k[2]))):
        pref, npole, fam = key
        rows = []
        if fam == 'a':                                   # one line per label list: any one field is the J
            seen = set()
            for x in groups[key]:
                ks = tuple(fl[1] for fl in x['fields'])
                if ks in seen:
                    continue
                seen.add(ks)
                y = dict(x, fields=tuple(('Jt', k, 0, 'd') for k in ks))
                ten, ops = format_term(y, lower)
                rows.append((f"({x['coeff']})", ten, ops + ":   (one Jt -> J, summed over which"))
            groups[key] = []
        for x in groups[key]:
            c, fac = x['coeff'], x['factor']
            if fac and nu is not None and lam_sq is not None:
                c, fac = c * (Fraction(nu) if fac == 'nu' else Fraction(lam_sq)), None
            if c == 0:
                continue
            ten, ops = format_term(x, lower)
            rows.append(((f"{fac} * " if fac else '') + f"({c})", ten, ops))
        if not rows:                                     # every coefficient vanishes in this theory
            continue
        if (pref, npole) != last:
            lines.append("")
            lines.append(f"{pref} / z{'^2' if npole == -2 else ''}")
            last = (pref, npole)
        lines.append(f"  [{_HEAD[fam]}]")
        w0 = max((len(r_[0]) for r_ in rows), default=0)
        w1 = max((len(r_[1]) for r_ in rows), default=0)
        lines += [f"    {c:>{w0}}  {ten:<{w1}}  :{ops}" + (")" if "summed over which" in ops else ":") for c, ten, ops in rows]
    return '\n'.join(lines)


def parse_operator(text):
    """'J[3,0]' -> ('J', (3, 0));  types J, Jt (also written J~), E, F."""
    import re
    mt = re.fullmatch(r"\s*(Jt|J~|J|E|F)\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*", text)
    if not mt:
        raise ValueError(f"cannot read operator {text!r}: write e.g. J[3,0], Jt[1,2], E[2,1], F[0,1]")
    return ('Jt' if mt.group(1) == 'J~' else mt.group(1), (int(mt.group(2)), int(mt.group(3))))


def parse_pair(text):
    """'J[3,0] J[0,4]' or 'J[3,0]J[0,4]' -> (('J', (3, 0)), ('J', (0, 4)))"""
    import re
    parts = re.findall(r"(?:Jt|J~|J|E|F)\s*\[[^\]]*\]", text)
    if len(parts) != 2 or re.sub(r"\s+", "", "".join(parts)) != re.sub(r"\s+", "", text):
        raise ValueError(f"cannot read {text!r}: write e.g. 'J[3,0] J[0,4]'")
    return parse_operator(parts[0]), parse_operator(parts[1])


# ------------------------------------------------- contraction with a chosen theory
def contract(terms, T, a, b):
    """Evaluate symbolic terms in the Theory T for colour indices a, b (b only, for E J and F J):
    {pole: {monomial: Fraction}} with monomial = tuple of (type, index or None, label, derivatives),
    in the conventions of Theory.ope (fermions first, the rest sorted).  In a theory without the
    axion (lam^2 = 0) the terms proportional to lam-hat are dropped, as in Theory.ope."""
    g = T.g
    out = {}
    rep = None
    for x in terms:
        if T.lam_sq == 0 and 'lam-hat' in x['prefactor']:
            continue
        name, par, slots = x['tensor']
        coef = x['coeff']
        if x['factor'] == 'nu':
            coef = coef * T.nu
        elif x['factor'] == 'lam^2':
            coef = coef * T.lam_sq
        if coef == 0:
            continue
        n = len(slots)
        if name == 'K':
            ten = dict(g.chain(n).get((a, b), ()))
        elif name == 'P':
            ten = g.ptensor(n, par[0]).get((a, b), {})
        elif name == 'Q':
            ten = g.qtensor(n, par[0]).get((a, b), {})
        elif name == 'J':
            ten = dict(g.jtensor(n).get(b, ()))
        else:
            if not T.has_matter:
                continue
            rep = rep or T._det.P(1).rep
            ten = dict(rep.G(par, 'g', a, 'g', b))
        fields = x['fields']
        col = [s for s, fl in enumerate(fields) if fl[3]]           # coloured field positions, in order
        where = {s: slots.index(s) for s in col}                    # field position -> tensor index position
        dst = out.setdefault(x['pole'], {})
        for D, v in ten.items():
            letters = [(typ, D[where[s]] if col_ else None, k, nd) for s, (typ, k, nd, col_) in enumerate(fields)]
            head = [l for l in letters if l[0] in ('M', 'Mt')]
            tail = sorted((l for l in letters if l[0] not in ('M', 'Mt')), key=_lkey)
            key = tuple(head + tail)
            dst[key] = dst.get(key, 0) + coef * v
    return {pole: {k: v for k, v in el.items() if v != 0} for pole, el in out.items() if any(el.values())}


def _lkey(l):
    return (l[0], -1 if l[1] is None else l[1], l[2], l[3])


def canonical(poles):
    """Theory.ope(...)['poles'] in the monomial order used by `contract`, for comparison."""
    out = {}
    for pole, el in poles.items():
        d = {}
        for k, v in el.items():
            head = [l for l in k if l[0] in ('M', 'Mt')]
            d[tuple(head + sorted((l for l in k if l[0] not in ('M', 'Mt')), key=_lkey))] = v
        if d:
            out[pole] = d
    return out
