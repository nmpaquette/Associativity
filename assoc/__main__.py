"""Command line access to the OPE coefficients.

    python -m assoc f 2 1,1 1,1 0,0 0,0 0,0        one value (labels as t1,t2)
    python -m assoc list i 1 1,1 1,1               all non-zero entries at (m, t, r)
    python -m assoc poles su2 2 1,1 1,1 0 1        full J_a[t] J_e[r] poles at loop order m:
                                                   algebra m t r a e  [--nf N]
    python -m assoc ope 3 0 2 J:E12:1,1 J:E21:1,1  every m-loop term of X(z) Y(0) in a chosen theory:
                                                   N nf m X Y; generators J:a:t, Jt:a:t, E:t, F:t, M:i:t, Mt:i:t
    python -m assoc kpq 2 1,1 1,1 0,0 0,0          all-order named-tensor scalars of the J J poles: m t r k_1..k_m
                                                   (K x nu, P and Q x lambda^2; see assoc/kpq.py)
    python -m assoc status                         how far each formula has been checked

Values are exact rationals in units of (16 pi^2)^(-m); add --float for the numerical value.
"""
import argparse
import json
import sys

from . import api


def _pair(s):
    x, y = s.split(",")
    return (int(x), int(y))


def _show(v):
    return [str(x) for x in v] if isinstance(v, list) else str(v)


def main(argv=None):
    names = [n for n in api.__all__ if n in api._NARGS]       # scalar coefficients only
    p = argparse.ArgumentParser(prog="python -m assoc", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--float", action="store_true", help="also print the value times (16 pi^2)^(-m)")
    p.add_argument("--printed", action="store_true", help="for i and j: use the printed (B.13)-(B.15), (B.12)")
    p.add_argument("--nf", type=int, default=0, help="for poles: number of matter flavours (F + Fbar)")
    p.add_argument("command", help="a coefficient name (%s), 'list' or 'status'" % ", ".join(names))
    p.add_argument("args", nargs="*")
    ns = p.parse_args(argv)

    if ns.command == "status":
        for n, s in api.STATUS.items():
            print(f"{n:3s} {s}")
        return 0
    if ns.command == "ope":
        from .theory import Theory
        if len(ns.args) != 5:
            p.error("need: N nf m X Y")
        T = Theory(int(ns.args[0]), int(ns.args[1]))
        def gen(spec):
            parts = spec.split(":")
            if parts[0] in ("E", "F"):
                return (parts[0], _pair(parts[1]))
            idx = parts[1] if (parts[0] in ("J", "Jt") and not parts[1].isdigit()) else int(parts[1])
            return (parts[0], idx, _pair(parts[2]))
        res = T.ope(gen(ns.args[3]), gen(ns.args[4]), int(ns.args[2]))
        def fmt(mono):
            out = []
            for typ, idx, k, n in mono:
                name = T.generators[idx] if typ in ("J", "Jt") else idx
                out.append("d" * n + typ + ("" if idx is None else f"_{name}") + f"[{k[0]},{k[1]}]")
            return " ".join(out)
        print(json.dumps({"theory": repr(T), "tested": T.tested, "X": ns.args[3], "Y": ns.args[4], "loops": int(ns.args[2]),
                          "term": res["prefactor"] + " * value * (16 pi^2)^-m * monomial / z^pole",
                          "poles": {str(q): {fmt(k): str(v) for k, v in sorted(d.items(), key=repr)}
                                    for q, d in sorted(res["poles"].items())}}, indent=1))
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
    kw = {"printed": True} if (ns.printed and name in ("i", "j")) else {}
    if listing:
        out = {}
        for ks in api.support(name, m, t, r):
            v = fn(m, t, r, ks, **kw)
            if (any(v) if isinstance(v, list) else v != 0):
                out[" ".join(f"{a},{b}" for a, b in ks)] = _show(v)
        print(json.dumps({"coefficient": name, "m": m, "t": t, "r": r, "units": f"(16 pi^2)^-{m}", "values": out}, indent=1))
        return 0
    ks = tuple(_pair(s) for s in rest[3:])
    v = fn(m, t, r, ks, **kw)
    print(_show(v) if isinstance(v, list) else v)
    if ns.float:
        print(api.to_float(v, m))
    if name == "b":
        print(f"note: {api.STATUS[name]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
