#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, re, glob
sys.path.append("../../scripts")
from mrhyde_test_support import *
import subprocess as sp

# ==============================================================================

desc = ''' 'Solver: AD-free adjoint: true' on the implicit one-stage adjoint (3D Maxwell, E and B
in one physics set, DIRK-1,2): the state derivative of the EM-energy objective and the
parameter derivative of l2reg and curlreg come from hand-written kernels instead of AD.
Each AD-free run must match its AD twin to round-off, without matching it bitwise:
  ad, adfree                ../checkpointing's 20-step gradient deck on 2 ranks: every
                            gradient slab within 1e-12 of the AD one
  window_ad, window_adfree  the same with the objective inside a time window (t > 100 fs)
  hv_ad, hv_adfree          ../../optimization/hess_vec_check_lq_exact on 3 ranks: ROL's
                            directional derivative, Hessian-vector norm and symmetry pair
                            within 1e-10 of the AD run
Seven guard decks are input_adfree.yaml with one input the AD-free adjoint refuses, and
guard_hvdeg is input_hv_adfree.yaml with one (it shows the flag reaches the ROL runs); each
must stop with its message:
  guard_stages     a two-stage DIRK tableau
  guard_objdeg     the EM energy plus a quartic term in E[x]
  guard_objective  an added integrated-response objective
  guard_eps        a permittivity that is an expression on one block
  guard_reg        a regularization that is neither l2reg nor curlreg
  guard_wfreq      'write frequency: 2' (stops after the forward run)
  guard_objtime    the EM energy times 1 + t/(100 fs) (stops after the forward run)
  guard_hvdeg      the EM energy plus a quartic term in E[x], on 3 ranks '''

its = mrhyde_test_support(desc)

root = 'mrhyde'

#TESTING active
#TESTING -n 3
#TESTING -k maxwell,transient,adjoint,optimization,hessvec

# ==============================================================================
status = 0

if its.opts.preprocess:
  status += its.call('echo "  No preprocessing, yet."')

RUN_TIMEOUT = -999
GRAD_RTOL = 1.0e-12
ROL_RTOL = 1.0e-10

def run(cmd, timeout):
  """Run a shell command and return its exit status, or RUN_TIMEOUT (its.call exits the script on failure)."""
  print('---> ' + cmd)
  sys.stdout.flush()
  try:
    return sp.call(cmd, shell=True, timeout=timeout)
  except sp.TimeoutExpired:
    return RUN_TIMEOUT

def report(ok, what):
  print('%s  %s' % ('pass' if ok else 'FAIL', what))
  return 0 if ok else 1

def field_files(prefix):
  files = glob.glob(prefix + '.field.*.mm')
  return sorted(files, key=lambda f: int(f.split('.')[-2]))

def numbers(path):
  return [float(v) for v in open(path).read().split('\n', 2)[2].split()]

# Outputs of an earlier failed run must not stand in for a run that writes none.
for f in glob.glob('grad_*.field.*.mm'):
  os.remove(f)

def gradient_pair(prefix):
  """input_<prefix>ad.yaml and input_<prefix>adfree.yaml on 2 ranks, gradient files grad_<prefix>ad[free]."""
  for deck in (prefix + 'ad', prefix + 'adfree'):
    rc = run('mpiexec -n 2 ../../mrhyde input_%s.yaml > mrhyde_%s.log 2>&1' % (deck, deck), 600)
    if rc != 0:
      return report(False, '%s: exit %d' % (deck, rc))
  ref, got = field_files('grad_%sad' % prefix), field_files('grad_%sadfree' % prefix)
  name = prefix + 'adfree'
  # a NaN compares false, so it fails the gate
  ok, worst, same = len(ref) == len(got) and len(ref) > 0, 0.0, 0
  for fa, fb in zip(ref, got):
    x, y = numbers(fa), numbers(fb)
    scale = max([abs(v) for v in x] + [0.0])
    d = [abs(u - v) / scale for u, v in zip(x, y)] if scale > 0.0 else [float('nan')]
    ok = ok and len(x) == len(y) and all(e <= GRAD_RTOL for e in d)
    worst = max([worst] + [e for e in d if e == e])
    same += open(fa, 'rb').read() == open(fb, 'rb').read()
  fails = report(ok, '%s: %d gradient slabs within %.0e of the AD ones, max %.2e' % (name, len(got), GRAD_RTOL, worst))
  # Every slab bitwise equal would mean the AD-free kernels did not run
  return fails + report(same < len(ref), '%s: %d of %d slabs bitwise equal to the AD ones' % (name, same, len(ref)))

status += gradient_pair('')
status += gradient_pair('window_')
# Records k = 11, ..., 20 evaluate their integrand at (k - 1/2) dt > 100 fs
WINDOW_LINE = ("[ADFREE-WINDOW] objective 'EM Energy': E part energy at 10 of 20 records, zero at the rest; "
               "B part energy at 10 of 20 records, zero at the rest")
status += report(WINDOW_LINE in open('mrhyde_window_adfree.log', errors='replace').read(),
                 'window_adfree: the window factor 1 at records 11-20 and 0 at 1-10')

# ROL's exact values: grad'*dir and norm(Hess*vec) of the first step size, and the symmetry pair
ROL_ROWS = [('grad\'*dir', r"grad'\*dir.*?\n.*?\n\s*\S+\s+(\S+)"),
            ('norm(Hess*vec)', r'norm\(Hess\*vec\).*?\n.*?\n\s*\S+\s+(\S+)'),
            ('<w, H(x)v>', r'<w, H\(x\)v>.*?\n\s*(\S+)'),
            ('<v, H(x)w>', r'<v, H\(x\)w>.*?\n\s*\S+\s+(\S+)')]

def rol_values(log):
  text = open(log, errors='replace').read()
  vals = []
  for label, rx in ROL_ROWS:
    m = re.search(rx, text)
    vals.append(float(m.group(1)) if m else float('nan'))
  return vals

hv = {}
for deck in ('hv_ad', 'hv_adfree'):
  rc = run('mpiexec -n 3 ../../mrhyde input_%s.yaml > mrhyde_%s.log 2>&1' % (deck, deck), 600)
  status += report(rc == 0, '%s: exit %d' % (deck, rc))
  hv[deck] = rol_values('mrhyde_%s.log' % deck)
for (label, rx), a, b in zip(ROL_ROWS, hv['hv_ad'], hv['hv_adfree']):
  rel = abs(a - b) / max(abs(a), 1.0e-300)
  status += report(rel <= ROL_RTOL, 'hv_adfree: %s = %.11e, AD %.11e, rel diff %.1e' % (label, b, a, rel))

GUARDS = [
  ('guard_stages', "a one-stage time stepper (the implicit adjoint skips the steps of a multistage one), but the "
                   "transient Butcher tableau has 2 stages"),
  ('guard_objdeg', "objectives at most quadratic in E and in B with no product of E and B, but 'EM Energy' has "
                   "degree 4 in E"),
  ('guard_objective', "'integrated control' objectives, but 'Ex response' is 'integrated response'"),
  ('guard_eps', "'permittivity' a positive number on each block, but it is '8.854187817e-12*(1.0+0.0*x)' on "
                "eblock-0_0_4"),
  ('guard_reg', "the volume regularizations 'l2reg' (0.5*|p|^2) and 'curlreg' (0.5*|curl p|^2), but 'RegObj/myreg' "
                "is neither"),
  ('guard_wfreq', "'Solver: AD-free adjoint: true' weighs the objective record of every time step, but the forward "
                  "run recorded 11 for 20 steps"),
  ('guard_objtime', "an objective that reads t to be, at every recorded step, the EM energy or zero (a time window), "
                    "but at t = 5e-15, where the record of t = 1e-14 evaluates its integrand, the E part of 'EM Energy'"),
  ('guard_hvdeg', "objectives at most quadratic in E and in B with no product of E and B, but 'EM Energy' has "
                  "degree 4 in E", 3),
]

def expect_error(log, msg):
  text = open(log, errors='replace').read()
  return msg in text

for guard in GUARDS:
  name, msg, nranks = (guard + (2,))[:3]
  log = 'mrhyde_%s.log' % name
  rc = run('mpiexec -n %d ../../mrhyde input_%s.yaml > %s 2>&1' % (nranks, name, log), 300)
  found = expect_error(log, msg)
  ok = rc not in (0, RUN_TIMEOUT) and found
  print('%s  %s: exit %d, message %s' % ('pass' if ok else 'FAIL', name, rc, 'found' if found else 'missing'))
  if not ok:
    status += 1

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde_*.log grad_*.field.*.mm')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
