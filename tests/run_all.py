"""Run every test:   python3 tests/run_all.py     (from the project root; no dependencies)"""
import importlib, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
failed = 0
t00 = time.time()
for mod in ("test_fcoeff", "test_ope", "test_api", "test_kpq", "test_symbolic", "test_asym", "test_physics"):
    m = importlib.import_module(mod)
    for name in sorted(n for n in dir(m) if n.startswith("test_")):
        t0 = time.time()
        try:
            getattr(m, name)()
        except Exception as e:                       # report and keep going
            failed += 1
            print(f"FAILED {mod}.{name}: {type(e).__name__}: {e}")
        print(f"     [{mod}.{name}: {time.time()-t0:.1f}s]")
print(f"\n{'ALL TESTS PASSED' if not failed else str(failed) + ' TEST(S) FAILED'}  [{time.time()-t00:.0f}s]")
sys.exit(1 if failed else 0)
