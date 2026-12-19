"""Command line access to the OPE coefficients.

    python -m assoc f 2 1,1 1,1 0,0 0,0 0,0        one value (labels as t1,t2)
    python -m assoc list i 1 1,1 1,1               all non-zero entries at (m, t, r)
    python -m assoc poles su2 2 1,1 1,1 0 1        full J_a[t] J_e[r] poles at loop order m:
                                                   algebra m t r a e  [--nf N]
    python -m assoc ope 3 0 2 J:E12:1,1 J:E21:1,1  every m-loop term of X(z) Y(0) in a chosen theory:
                                                   N nf m X Y; generators J:a:t, Jt:a:t, E:t, F:t, M:i:t, Mt:i:t
    python -m assoc ope --theory sl:4:asym 2 J:E12:2,1 J:E21:1,2
                                                   the same in another theory: m X Y with --theory so:8, sp:2,
                                                   sl:N:nf, or sl:N:asym (SU(N) with 8 flavours and one
                                                   antisymmetric flavour; matter indices by name, M:A9_1_2:1,0)
    python -m assoc terms 3 "J[3,0] J[0,4]"        every 3-loop term of J_a[3,0](z) J_b[0,4](0) with open colour
                                                   indices: coefficient x named tensor x operator.  Pairs J J,
                                                   Jt J, E J, F J.  Options: --theory sl:3 (or sl:2:3, so:10,
                                                   sp:2, sl:6:asym) or --nu X --lam2 Y to put the theory numbers in;
                                                   --matter to include the M Mt terms; --json
    python -m assoc kpq 2 1,1 1,1 0,0 0,0          all-order named-tensor scalars of the J J poles: m t r k_1..k_m
                                                   (K x nu, P and Q x lambda^2; see assoc/kpq.py)
    python -m assoc status                         where each formula is and how it has been checked

Values are exact rationals in units of (16 pi^2)^(-m); add --float for the numerical value.
"""
import argparse
import json
import sys

from . import api


def _pair(s):
    x, y = s.split(",")
    return (int(x), int(y))


def _theory(spec):
    from .theory import from_spec
    return from_spec(spec)


def _show(v):
    return [str(x) for x in v] if isinstance(v, list) else str(v)


def main(argv=None):
    names = [n for n in api.__all__ if n in api._NARGS and n != "kpq"]       # the f-linear scalars
    p = argparse.ArgumentParser(prog="python -m assoc", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--float", action="store_true", help="also print the value times (16 pi^2)^(-m)")
    p.add_argument("--nf", type=int, default=0, help="for poles: number of matter flavours (F + Fbar)")
    p.add_argument("--theory", help="for terms and ope: family:N[:nf], e.g. sl:3, sl:2:8, so:10, sp:2; sl:N:asym for SU(N) with 8 flavours and one antisymmetric flavour")
    p.add_argument("--nu", help="for terms: value of nu = C_A - T(R)")
    p.add_argument("--lam2", help="for terms: value of lambda_{g,R}^2")
    p.add_argument("--matter", action="store_true", help="for terms: include the matter-bilinear terms of J J")
    p.add_argument("--json", action="store_true", help="for terms: machine-readable output")
    p.add_argument("command", help="a coefficient name (%s), 'list' or 'status'" % ", ".join(names))
    p.add_argument("args", nargs="*")
    ns = p.parse_args(argv)

    if ns.command == "status":
        for n, s in api.STATUS.items():
            print(f"{n:5s} {s}")
        return 0
    if ns.command == "ope":
        from .theory import Theory
        if ns.theory:
            if len(ns.args) != 3:
                p.error("with --theory need: m X Y")
            try:
                T = _theory(ns.theory)
            except (ValueError, IndexError) as e:
                p.error(str(e) or "cannot read --theory")
            m, sx, sy = ns.args
        else:
            if len(ns.args) != 5:
                p.error("need: N nf m X Y   (or --theory family:N[:nf|asym] m X Y)")
            T = Theory(int(ns.args[0]), int(ns.args[1]))
            m, sx, sy = ns.args[2:]
        named = T.matter == 'asym'                     # matter indices by name (Theory.matter_labels)
        def gen(spec):
            parts = spec.split(":")
            if parts[0] in ("E", "F"):
                return (parts[0], _pair(parts[1]))
            idx = int(parts[1]) if parts[1].isdigit() else parts[1]
            return (parts[0], idx, _pair(parts[2]))
        try:
            res = T.ope(gen(sx), gen(sy), int(m))
        except ValueError as e:
            p.error(str(e))
        labels = T.matter_labels if named else None
        def fmt(mono):
            out = []
            for typ, idx, k, n in mono:
                name = T.generators[idx] if typ in ("J", "Jt") else labels[idx] if named and idx is not None else idx
                out.append("d" * n + typ + ("" if idx is None else f"_{name}") + f"[{k[0]},{k[1]}]")
            return " ".join(out)
        print(json.dumps({"theory": repr(T), "tested": T.tested, "X": sx, "Y": sy, "loops": int(m),
                          "term": res["prefactor"] + " * value * (16 pi^2)^-m * monomial / z^pole",
                          "poles": {str(q): {fmt(k): str(v) for k, v in sorted(d.items(), key=repr)}
                                    for q, d in sorted(res["poles"].items())}}, indent=1))
        return 0
    if ns.command == "terms":
        from fractions import Fraction
        from . import symbolic
        if len(ns.args) < 2:
            p.error('need: m "X[t1,t2] Y[r1,r2]"')
        try:
            X, Y = symbolic.parse_pair(" ".join(ns.args[1:]))
        except ValueError as e:
            p.error(str(e))
        m = int(ns.args[0])
        nu = Fraction(ns.nu) if ns.nu is not None else None
        lam = Fraction(ns.lam2) if ns.lam2 is not None else None
        matter = ns.matter
        header = None
        if ns.theory:
            parts = ns.theory.split(":")
            if len(parts) == 3 and parts[0] == 'sl' and parts[2] == 'asym':
                # SU(N) with R = 8 (F + F*) + wedge^2 F + wedge^2 F*: the quartic anomaly cancels for every N
                # without the axion, and C_A - T(R) = 2N - 16 - 2(N - 2) = -12.  The open-index output
                # needs only these two numbers, the same as Theory(N, matter='asym') computes
                # (tests/test_asym.py), so the Lie algebra is not built here.
                if int(parts[1]) < 2:
                    p.error("sl:N:asym needs N >= 2")
                nu, lam = Fraction(-12), Fraction(0)
                header = f"SU({int(parts[1])}) with 8 flavours and one antisymmetric flavour; no axion; C_A - T(R) = -12"
            else:
                T = _theory(ns.theory)
                nu, lam, header = T.nu, T.lam_sq, repr(T)
                matter = matter and bool(T.nf)
        try:
            if ns.json:
                terms = symbolic.ope_terms(m, X, Y, matter=matter)
                if lam is not None and lam == 0:           # no axion: leave out the terms proportional to lam-hat
                    terms = [x for x in terms if 'lam-hat' not in x['prefactor']]
                rows = []
                for x in terms:
                    ten, ops = symbolic.format_term(x, 'ab' if X[0] in ('J', 'Jt') else 'b')
                    rows.append({"pole": x["pole"], "prefactor": x["prefactor"], "factor": x["factor"],
                                 "coefficient": str(x["coeff"]), "family": x["family"], "tensor": ten, "operator": ops})
                print(json.dumps({"X": X, "Y": Y, "loops": m, "units": f"(16 pi^2)^-{m}", "theory": header,
                                  "nu": None if nu is None else str(nu), "lam^2": None if lam is None else str(lam),
                                  "terms": rows}, indent=1))
            else:
                if header:
                    print(header)
                print(symbolic.show(m, X, Y, nu=nu, lam_sq=lam, matter=matter))
        except ValueError as e:
            p.error(str(e))
        return 0
    if ns.command == "kpq":
        if len(ns.args) < 4:
            p.error("need: m t r k_1 ... k_m")
        m, t, r = int(ns.args[0]), _pair(ns.args[1]), _pair(ns.args[2])
        res = api.kpq(m, t, r, tuple(_pair(x) for x in ns.args[3:]))
        strs = lambda x: {str(k): strs(v) for k, v in x.items()} if isinstance(x, dict) else str(x)
        print(json.dumps({"m": m, "t": t, "r": r, "units": f"(16 pi^2)^-{m}",
                          "multiply": {"K": "nu = C_A - T(R)", "P": "lambda^2", "Q": "lambda^2"},
                          "double_pole": strs(res["B"]), "simple_pole_dJt_first": strs(res["C"])}, indent=1))
        return 0
    if ns.command == "poles":
        if len(ns.args) != 6:
            p.error("need: algebra m t r a e")
        alg, m, t, r, a, e = ns.args[0], int(ns.args[1]), _pair(ns.args[2]), _pair(ns.args[3]), int(ns.args[4]), int(ns.args[5])
        res = api.poles(alg, m, t, r, a, e, nf=ns.nf)
        fmt = lambda mono: " ".join(("d" * n) + f"Jt_{d}[{k[0]},{k[1]}]" for d, k, n in mono)
        print(json.dumps({"algebra": alg, "nf": ns.nf, "m": m, "t": t, "r": r, "a": a, "e": e, "units": f"(16 pi^2)^-{m}",
                          "simple_pole": {fmt(k): str(v) for k, v in sorted(res[1].items())},
                          "double_pole": {fmt(k): str(v) for k, v in sorted(res[2].items())}}, indent=1))
        return 0
    listing = ns.command == "list"
    rest = ns.args
    name = rest.pop(0) if listing else ns.command
    if name not in names:
        p.error(f"unknown coefficient {name!r}")
    if len(rest) < 3:
        p.error("need: m t r [k_1 k_2 ...]")
    m, t, r = int(rest[0]), _pair(rest[1]), _pair(rest[2])
    fn = getattr(api, name)
    if listing:
        out = {}
        for ks in api.support(name, m, t, r):
            v = fn(m, t, r, ks)
            if (any(v) if isinstance(v, list) else v != 0):
                out[" ".join(f"{a},{b}" for a, b in ks)] = _show(v)
        print(json.dumps({"coefficient": name, "m": m, "t": t, "r": r, "units": f"(16 pi^2)^-{m}", "values": out}, indent=1))
        return 0
    ks = tuple(_pair(s) for s in rest[3:])
    v = fn(m, t, r, ks)
    print(_show(v) if isinstance(v, list) else v)
    if ns.float:
        print(api.to_float(v, m))
    return 0


if __name__ == "__main__":
    sys.exit(main())
