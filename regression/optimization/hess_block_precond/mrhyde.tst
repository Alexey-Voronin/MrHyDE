#!/usr/bin/env python3
#-------------------------------------------------------------------------------
# Questions? Contact Alexey Voronin

import sys, os
sys.path.append("../../scripts")
from mrhyde_test_support import *

# ==============================================================================
# Parsing input

desc = ''' Time-window block preconditioner for ROL2 truncated CG: the first run builds the
block and writes block.bin, the second reads it and must take the same step, and a deck
with another window length must refuse the file. Where Trilinos has Adelus, a fourth run
spreads the block over the ranks and must reproduce the first run's exact check. '''

its = mrhyde_test_support(desc)

its.opts.verbose = True

root = 'mrhyde'

#TESTING active
#TESTING -n 3
#TESTING -k maxwell,optimization,preconditioner

# ==============================================================================
status = 0

if its.opts.preprocess:
  status += its.call('echo "  No preprocessing, yet."')

status += its.call('rm -f block.bin')
status += its.call('mpiexec -n 3 ../../mrhyde >& mrhyde.log')
status += its.call('mpiexec -n 3 ../../mrhyde >& mrhyde_read.log')
status += its.call('mpiexec -n 3 ../../mrhyde input_k2.yaml >& mrhyde_k2.log', ignore_status=True)

# Objective value of ROL iteration it.
def _value(it):
  def _e(text):
    m = re.search(r'^\s+%d\s+([0-9]\.[0-9]+e[-+][0-9]+)\s' % it, text, re.MULTILINE)
    return float(m.group(1)) if m else None
  return _e

def _ratio(text):
  j0, j1 = _value(0)(text), _value(1)(text)
  if j0 is None or j1 is None or j0 == 0.0:
    return None
  return j1 / j0

def _refit(text):
  m = re.search(r'scale refit\s+([-+0-9.eE]+)', text)
  return float(m.group(1)) if m else None

def _check_err(text):
  m = re.search(r'exact check on window 0: relative Frobenius error\s+([-+0-9.eE]+)', text)
  return float(m.group(1)) if m else None

def _step_row(path):
  try:
    with open(path) as f:
      m = re.search(r'^\s+1\s+[0-9]\.[0-9]+e[-+][0-9]+\s.*$', f.read(), re.MULTILINE)
    return m.group(0).split() if m else None
  except (OSError, IOError):
    return None

build_checks = [
  ('block built and written', pred_contains('wrote block.bin')),
  ('exact check error < 1', pred_scalar_lt('exact check', 1.0, extractor=_check_err)),
  ('J1 / J0 < 1e-2 after one step', pred_scalar_lt('J1/J0', 1.0e-2, extractor=_ratio)),
  ('ROL terminates at Iteration Limit', pred_contains('Iteration Limit Exceeded')),
]
status += check_predicates('mrhyde.log', build_checks, verbose=True)

row_build, row_read = _step_row('mrhyde.log'), _step_row('mrhyde_read.log')
read_checks = [
  ('block read from file', pred_contains('read from block.bin')),
  ('scale refit in [0.99, 1.01]', pred_scalar_in('scale refit', 0.99, 1.01, extractor=_refit)),
  ('same step as the run that built the block',
   lambda text: (row_build is not None and row_build == row_read, 'build %s, read %s' % (row_build, row_read))),
]
status += check_predicates('mrhyde_read.log', read_checks, verbose=True)

k2_checks = [
  ('file for another window length is refused', pred_contains('Delete the file to rebuild it.')),
  ('no ROL iterations after the refusal',
   lambda text: ('Iteration Limit Exceeded' not in text, 'stopped before ROL iterated')),
]
status += check_predicates('mrhyde_k2.log', k2_checks, verbose=True)

# Same probes and lags as the first run, so the same block and exact check; only the solve is distributed.
its.call('mpiexec -n 3 ../../mrhyde input_dist.yaml >& mrhyde_dist.log', ignore_status=True)
with open('mrhyde_dist.log') as f:
  dist_text = f.read()
if 'needs Trilinos built with Adelus' in dist_text:
  print('  distributed block: skipped, this build has no Adelus')
else:
  with open('mrhyde.log') as f:
    check_build = _check_err(f.read())
  dist_checks = [
    ('block spread over 3 ranks', pred_contains('block over 3 ranks')),
    ('exact check error matches the rank-0 block',
     pred_scalar_rel('exact check', check_build if check_build is not None else -1.0, 1.0e-8, extractor=_check_err)),
    ('J1 / J0 < 1e-2 after one step', pred_scalar_lt('J1/J0', 1.0e-2, extractor=_ratio)),
    ('ROL terminates at Iteration Limit', pred_contains('Iteration Limit Exceeded')),
  ]
  status += check_predicates('mrhyde_dist.log', dist_checks, verbose=True)

status += its.call('rm -f block.bin')
if its.opts.clean and not status:
  status += its.call('rm -f mrhyde.log mrhyde_read.log mrhyde_k2.log mrhyde_dist.log')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
