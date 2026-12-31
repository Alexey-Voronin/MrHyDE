#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, re
sys.path.append("../../scripts")
from mrhyde_test_support import *
import subprocess as sp

# ==============================================================================

desc = ''' The order-2 explicit split on affine hexes with and without the basis database
(input.yaml, input_nodb.yaml, 4 ranks). On a GPU build the basis database turns on the
sum-factorized E residual, which every change to the weak form must follow; without it
the E residual comes from the team kernel. The values of the operator check that depend
on the state alone (the forward E and B steps, the objective gradient, the tangent test's
dJ) must agree between the two runs to 1e-10. The two runs draw the same seeded direction,
so ROL's gradient check must print the same grad'*dir on every row and the same FD value
at h = 1 (exact for this quadratic objective) to 1e-10; the regularization makes up most
of that directional derivative, so it sees the E residual far less than the operator
check does. Each run's own gradient check must pass to 1e-11. With MRHYDE_TEST_GPU=1 the
first run must also report the sum-factorization data built on rank 0's blocks, and the
second on none. '''

its = mrhyde_test_support(desc)

root = 'mrhyde'

#TESTING active
#TESTING -n 4
#TESTING -k maxwell,transient,explicit,adjoint,optimization

# ==============================================================================
status = 0

if its.opts.preprocess:
  status += its.call('echo "  No preprocessing, yet."')

RTOL = 1.0e-10
GRAD_TOL = 1.0e-11
TENSOR = '**** Tensor E residual data built on block'
NUM = r'([-+]?[0-9.]+(?:e[-+]?[0-9]+)?|nan|-?inf)'
# ROL's gradient-check rows: step size, grad'*dir, FD approx, abs error
ROW = re.compile(r'^\s+(\d\.\d+e[-+]\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$')
GRAD_CHECK = re.compile(r'\[GRAD-CHECK\] best rel_err = (\S+)')
STATE = re.compile(r'\[EXPLICIT-ADJOINT-CHECK\] (?:forward E step .*\|dE\| = |forward B step .*\|dB\| = |'
                   r'objective grad : |tangent test: dJ = )' + NUM)
STEP_RESIDUAL = re.compile(r'\[EXPLICIT-ADJOINT-CHECK\] forward E step : \|dE - dt M\^-1 r_E\| = ' + NUM)

def fl(s):
  try:
    return float(s)
  except ValueError:
    return float('nan')

def report(ok, what):
  print('%s  %s' % ('pass' if ok else 'FAIL', what))
  return 0 if ok else 1

def gradient_rows(text):
  lines = text.splitlines()
  start = next((i for i, l in enumerate(lines) if "grad'*dir" in l and 'FD approx' in l), None)
  rows = []
  if start is not None:
    for line in lines[start + 2:]:
      m = ROW.match(line)
      if m:
        rows.append(tuple(fl(v) for v in m.groups()[:3]))
      elif line.startswith('****'):
        continue                       # the debugger's lines (debug level 1) come between the rows
      elif rows:
        break
  return rows

logs = {}
for deck in ('', '_nodb'):
  log = 'mrhyde%s.log' % deck
  rc = sp.call('mpiexec -n 4 ../../mrhyde input%s.yaml > %s 2>&1' % (deck, log), shell=True)
  status += report(rc == 0, 'input%s: exit %d' % (deck, rc))
  logs[deck] = open(log, errors='replace').read()

rel = lambda a, b: abs(a - b) / max(abs(a), 1.0e-300)
# a NaN compares false, so it fails a gate
sa, sb = [fl(v) for v in STATE.findall(logs[''])], [fl(v) for v in STATE.findall(logs['_nodb'])]
worst = max([rel(a, b) for a, b in zip(sa, sb)] + [0.0])
status += report(len(sa) > 0 and len(sa) == len(sb) and all(rel(a, b) <= RTOL for a, b in zip(sa, sb)),
                 '%d state values of the operator check within %.0e of the run without the basis database, max %.2e'
                 % (len(sa), RTOL, worst))
db, nodb = gradient_rows(logs['']), gradient_rows(logs['_nodb'])
worst = max([rel(a[1], b[1]) for a, b in zip(db, nodb)] + [0.0])
fd1 = rel(db[0][2], nodb[0][2]) if db and nodb else float('nan')
status += report(len(db) > 1 and len(db) == len(nodb) and all(a[0] == b[0] for a, b in zip(db, nodb))
                 and all(rel(a[1], b[1]) <= RTOL for a, b in zip(db, nodb)) and fd1 <= RTOL,
                 "%d gradient-check rows, grad'*dir on each and FD approx at h = 1 within %.0e of the run without the "
                 "basis database, max %.2e and %.2e" % (len(db), RTOL, worst, fd1))
# Not gates: at the smaller steps FD is round-off over h, and the step residual is round-off itself, so both differ
# between the runs when the two E residual kernels round differently
small = max([rel(a[2], b[2]) for a, b in zip(db[1:], nodb[1:])] + [0.0])
first = [(STEP_RESIDUAL.findall(logs[d]) or ['none'])[0] for d in ('', '_nodb')]
print('info  FD approx below h = 1 differs by up to %.2e; |dE - dt M^-1 r_E| = %s with the basis database, %s without'
      % (small, first[0], first[1]))
for deck in ('', '_nodb'):
  m = GRAD_CHECK.search(logs[deck])
  best = float(m.group(1)) if m else float('nan')
  status += report(best <= GRAD_TOL, 'input%s: [GRAD-CHECK] best rel_err %.2e (at most %.0e)' % (deck, best, GRAD_TOL))

if os.environ.get('MRHYDE_TEST_GPU') == '1':
  built = [logs[deck].count(TENSOR) for deck in ('', '_nodb')]
  # the debugger prints on rank 0, for the blocks with elements there
  status += report(built[0] > 0 and built[1] == 0, 'sum-factorization data built on %d blocks of rank 0 with the basis '
                   'database, %d without' % tuple(built))

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde*.log')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
