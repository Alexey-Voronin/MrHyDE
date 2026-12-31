#!/usr/bin/env python3

import sys
sys.path.append("../../../../scripts")
sys.path.append("../../../../../scripts/data_processing")
from mrhyde_test_support import *
from trilinos_env import enable_trilinos_debug
from parse_log import iterations, stats, check, Results, inner_krylov, inner_krylov_sweeps, timer_calls

its = mrhyde_test_support('''AMG pivot and RefMaxwell Schur blocks wrapped in inner Belos solves. input_cg and
input_cg_native wrap them in Block CG, run by Belos and by MrHyDE ('inner krylov native: true'): the same
counts, residuals and energies, with one preconditioner apply fewer per inner solve.''')
its.opts.verbose = True

#TESTING active
#TESTING -n 4
#TESTING -k regression,maxwell,HCURL,HDIV,blocktriangular,schur,schur_hcurl,refmaxwell,crossrun,routing

WRAP = "wrapping block preconditioner in inner Belos"

res = Results()
status = enable_trilinos_debug()
status += its.call('mpiexec -n 4 ../../../../mrhyde input.yaml >& mrhyde.log')
status += its.call('mpiexec -n 4 ../../../../mrhyde input_nowrap.yaml >& mrhyde_nowrap.log')

built = [l.split("[", 1)[-1].split("]", 1)[0] for l in open("mrhyde.log") if WRAP in l]
res.add(len(built) == 2, "both blocks wrapped",
        "wrapped " + ", ".join(built) if built else "wrapper never ran")
plain_built = [l for l in open("mrhyde_nowrap.log") if WRAP in l]
res.add(not plain_built, "control is unwrapped",
        "control built one too" if plain_built else "no inner solve, as intended")

wrapped = iterations(open("mrhyde.log").read().splitlines())
plain = iterations(open("mrhyde_nowrap.log").read().splitlines())
if wrapped and plain:
    mw, mp = sum(wrapped) / len(wrapped), sum(plain) / len(plain)
    res.add(mw < 0.8 * mp, "wrapping cuts outer iterations by >20%",
            "wrapped %.2f vs unwrapped %.2f (%.0f%% of control)" % (mw, mp, 100.0 * mw / mp))
else:
    res.add(False, "both runs solved", "no Belos solves in one of the logs")

# One [InnerKrylov] line per outer solve, with Belos's outer count; the sweep table sums the lines.
log_lines = open("mrhyde.log").read().splitlines()
rows = inner_krylov(log_lines)
res.add(bool(rows) and [r["outer"] for r in rows] == wrapped, "[InnerKrylov] line per solve",
        "%d lines, %d outer solves" % (len(rows), len(wrapped)))
tables = inner_krylov_sweeps(log_lines)
table = tables[0]["splits"] if len(tables) == 1 else {}
col = lambda n, k: [r["splits"].get(n, {}).get(k, 0) for r in rows]
res.add(bool(table and rows) and all(sum(col(n, "solves")) == t["solves"] and max(col(n, "max")) == t["max"]
                                     for n, t in table.items()),
        "[InnerKrylov] sweep table", "%d tables, splits %s" % (len(tables), ", ".join(sorted(table)) or "none"))

GUARD = "'inner krylov solver' requires Block GMRES"
its.call('mpiexec -n 4 ../../../../mrhyde input_noflex.yaml >& mrhyde_noflex.log',
         ignore_status=True)
lines = open("mrhyde_noflex.log").read().splitlines()
fired = [i for i, l in enumerate(lines) if GUARD in l]
res.add(bool(fired), "non-flexible outer refused",
        "guard fired, run aborted as intended" if fired
        else "ran anyway without 'Flexible Gmres: true'")
if fired:
    open("mrhyde_noflex.log", "w").write("\n".join(lines[:fired[0] + 1]) + "\n")

status += its.call('mpiexec -n 4 ../../../../mrhyde input_cg.yaml >& mrhyde_cg.log')
status += its.call('mpiexec -n 4 ../../../../mrhyde input_cg_native.yaml >& mrhyde_cg_native.log')
belos, native = [open(f).read().splitlines() for f in ("mrhyde_cg.log", "mrhyde_cg_native.log")]
same = lambda parse: parse(belos) == parse(native)
res.add(bool(iterations(belos)) and same(iterations) and same(inner_krylov), "native inner CG: Belos's counts",
        "outer %s, inner rows %d" % (iterations(native), len(inner_krylov(native))))
printed = lambda lines: [l for l in lines if l.startswith("Iter ") or "Integrated quantities" in l]
res.add(bool(printed(belos)) and same(printed), "native inner CG: Belos's residuals and energies",
        "%d printed lines" % len(printed(belos)))
splits = (inner_krylov_sweeps(belos) or [{"splits": {}}])[0]["splits"]
for k, name in enumerate(("B", "E")):
    label = "BlockTri split %d (%s) inner: Operation Prec*x" % (k, name)
    b, n = timer_calls(belos, label), timer_calls(native, label)
    solves = splits.get(name, {}).get("solves")
    res.add(None not in (b, n, solves) and b - n == solves, "native inner CG: one apply fewer per %s solve" % name,
            "%s preconditioner applies %s by Belos, %s native, %s inner solves" % (name, b, n, solves))

GUARD_NATIVE = "'inner krylov native: true' runs Belos's Block CG in MrHyDE"
its.call('mpiexec -n 4 ../../../../mrhyde input_cg_native_guard.yaml >& mrhyde_cg_native_guard.log',
         ignore_status=True)
lines = open("mrhyde_cg_native_guard.log").read().splitlines()
fired = [i for i, l in enumerate(lines) if GUARD_NATIVE in l]
res.add(bool(fired), "native inner solve refuses GMRES",
        "guard fired, run aborted as intended" if fired else "ran a GMRES inner solve with 'inner krylov native: true'")
if fired:
    open("mrhyde_cg_native_guard.log", "w").write("\n".join(lines[:fired[0] + 1]) + "\n")

check(solves=10, mean=7.6, imax=8, res=res)

sys.exit(status + res.write())
