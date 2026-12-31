/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Alexey Voronin
************************************************************************/

// ========================================================================================
// 'Solver: AD-free adjoint: true': the implicit one-stage adjoint takes the EM-energy and l2reg/curlreg derivatives
// from the explicit split's kernels instead of AD (the Jacobians still come from AD)
// ========================================================================================

template<class Node>
bool SolverManager<Node>::adFreeAdjointActive() const {
  return adfree_adjoint && !fully_explicit && solver_type == "transient" && !postproc.is_null() &&
         this->adjointRequested();
}

// u_over = 0 on the DOFs of variable var of a physics set (every overlapped DOF sits on a local element)
template<class Node>
void SolverManager<Node>::zeroSetVariable(vector_RCP & u_over, const size_t & set, const size_t & var) {
  typedef typename Node::device_type LA_device;
  auto kv = u_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  Kokkos::View<ScalarT*,AssemblyDevice> u = Kokkos::subview(kv, Kokkos::ALL(), 0);
  for (size_t block = 0; block < assembler->groups.size(); ++block) {
    if (assembler->groups[block].size() == 0) { // an empty workset on this rank
      continue;
    }
    auto off = Kokkos::subview(assembler->wkset[block]->set_offsets[set], var, Kokkos::ALL());
    const size_type numdof = assembler->wkset[block]->numDOF[set][var];
    for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {
      auto LIDs = assembler->groups[block][grp]->LIDs[set];
      parallel_for("AD-free adjoint probe mask", RangePolicy<AssemblyExec>(0,LIDs.extent(0)),
                   MRHYDE_LAMBDA (const int elem) {
        for (size_type j=0; j<numdof; ++j) {
          u(LIDs(elem,off(j))) = 0.0;
        }
      });
    }
  }
}

// The random probe states of physics set 0 (overlapped): only the E part, then only the B part
template<class Node>
void SolverManager<Node>::adFreeProbeStates(vector_RCP & UE, vector_RCP & UB) {
  vector_RCP U = linalg->getNewVector(0);
  hashFill(U, 1);
  UE = linalg->getNewOverlappedVector(0);
  UB = linalg->getNewOverlappedVector(0);
  if (linalg->getHaveOverlapped()) {
    linalg->importVectorToOverlapped(0, UE, U);
  }
  else {
    UE->assign(*U);
  }
  UB->assign(*UE);
  this->zeroSetVariable(UE, 0, postproc->energy_var[1]);
  this->zeroSetVariable(UB, 0, postproc->energy_var[0]);
}

// ========================================================================================
// Once, before the first forward step of a run whose adjoint takes no AD derivatives: the deck and the functions
// the adjoint differentiates by hand, or throw
// ========================================================================================

template<class Node>
void SolverManager<Node>::checkAdFreeAdjoint() {
  const bool print = Comm->getRank() == 0 && verbosity >= 5;
  const string head = "Error: with 'Solver: AD-free adjoint: true', a gradient or Hessian-vector product "
                      "differentiates the objectives and regularizations without AD, which requires:";
  string fail;
  if (setnames.size() != 1) {
    fail += "\n  one physics set, but the deck has " + std::to_string(setnames.size());
  }
  else if (numstages[0] != 1) {
    fail += "\n  a one-stage time stepper (the implicit adjoint skips the steps of a multistage one), but the "
            "transient Butcher tableau has " + std::to_string(numstages[0]) + " stages";
  }
  if (assembler->groupData[0]->multiscale) {
    fail += "\n  no subgrid models";
  }
  if (postproc->response_type == "discrete") {
    fail += "\n  'Postprocess: response type' other than 'discrete'";
  }
  if (!postproc->objective_file.empty()) {
    fail += "\n  no 'Postprocess: objective output file' (the AD parameter gradient writes it)";
  }
  // E (H(curl)) and B (H(div)) at the same place of the physics set on every block; a rank looks at the blocks it
  // holds (the others have empty worksets), and the ranks then agree on the places
  int var[2] = {-1, -1}, bad = 0;
  string where;
  for (size_t block = 0; fail.empty() && !bad && block < blocknames.size(); ++block) {
    if (assembler->groups[block].size() == 0) {
      continue;
    }
    auto wset = assembler->wkset[block];
    const vector<string> & vars = wset->set_varlist[0];
    const string names[2] = {"E", "B"}, types[2] = {"HCURL", "HDIV"};
    for (size_t s = 0; s < 2; ++s) {
      const int v = std::find(vars.begin(), vars.end(), names[s]) - vars.begin();
      const bool found = v < (int)vars.size() &&
                         wset->basis_types[wset->set_usebasis[0][v]].substr(0, types[s].size()) == types[s];
      if (!found || (var[s] >= 0 && v != var[s])) {
        where = ", but block " + blocknames[block] + " has " + (found ? "them elsewhere" : "no " + types[s] + " " + names[s]);
        bad = 1;
        break;
      }
      var[s] = v;
    }
  }
  const int big = std::numeric_limits<int>::max();
  int lo[2] = {var[0] < 0 ? big : var[0], var[1] < 0 ? big : var[1]}, hi[3] = {var[0], var[1], bad};
  int glo[2] = {big, big}, ghi[3] = {-1, -1, 0};
  Teuchos::reduceAll(*Comm, Teuchos::REDUCE_MIN, 2, lo, glo);
  Teuchos::reduceAll(*Comm, Teuchos::REDUCE_MAX, 3, hi, ghi);
  if (fail.empty() && (ghi[2] || ghi[0] < 0 || ghi[1] < 0 || glo[0] != ghi[0] || glo[1] != ghi[1])) {
    fail += "\n  the maxwell module's E (H(curl)) and B (H(div)) in the physics set, at the same place on every block" +
            (where.empty() ? string(" (another rank found a block that differs)") : where);
  }
  var[0] = ghi[0];
  var[1] = ghi[1];
  // eps and mu: a number on each block (they may differ between blocks); the probe compares the objectives with them
  vector<ScalarT> coef[2] = {vector<ScalarT>(blocknames.size(), 1.0), vector<ScalarT>(blocknames.size(), 1.0)};
  for (size_t block = 0; block < blocknames.size(); ++block) {
    Teuchos::ParameterList fs = blockFunctions(settings->sublist("Functions"), blocknames[block]);
    const string names[2] = {"permittivity", "permeability"};
    for (size_t s = 0; s < 2; ++s) {
      const string sval = fs.get<string>(names[s], "1.0");
      size_t pos = 0;
      ScalarT val = 1.0;
      try {
        val = std::stod(sval, &pos);
      }
      catch (...) {
        pos = 0;
      }
      if (pos == 0 || sval.find_first_not_of(" ", pos) != string::npos || !(val > 0.0)) {
        fail += "\n  '" + names[s] + "' a positive number on each block, but it is '" + sval + "' on " + blocknames[block];
      }
      coef[s][block] = (s == 0) ? val : 1.0/val;
    }
  }
  // An objective on several blocks is one entry per block: each line once
  auto add = [&fail](const string & line) {
    if (fail.find(line) == string::npos) {
      fail += line;
    }
  };
  for (size_t r = 0; r < postproc->objectives.size(); ++r) {
    const objective & obj = postproc->objectives[r];
    if (obj.weight != 0.0 && obj.type != "integrated control") {
      add("\n  'integrated control' objectives, but '" + obj.name + "' is '" + obj.type + "'");
    }
    for (size_t g = 0; g < obj.regularizations.size(); ++g) {
      const regularization & reg = obj.regularizations[g];
      if (reg.weight != 0.0 && (reg.type != "integrated" || reg.location != "volume" ||
                                (reg.name != "l2reg" && reg.name != "curlreg"))) {
        const bool named = (reg.name == "l2reg" || reg.name == "curlreg");
        add("\n  the volume regularizations 'l2reg' (0.5*|p|^2) and 'curlreg' (0.5*|curl p|^2), but '" + obj.name +
            "/" + reg.name + "' is " + (named ? "type '" + reg.type + "' on the " + reg.location : string("neither")));
      }
    }
  }
  TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error, head + fail);

  postproc->energy_set[0] = 0;
  postproc->energy_set[1] = 0;
  postproc->energy_var[0] = var[0];
  postproc->energy_var[1] = var[1];
  postproc->energy_coef[0] = coef[0];
  postproc->energy_coef[1] = coef[1];
  postproc->energy_tag = "ADFREE";
  postproc->adfree_adjoint = true;

  vector_RCP UE, UB, d_over;
  this->adFreeProbeStates(UE, UB);
  if (params->num_discretized_params > 0) {
    vector_RCP d = linalg->getNewParamVector();
    d_over = linalg->getNewOverlappedParamVector();
    hashFill(d, 3);
    d_over->putScalar(0.0);
    d_over->doImport(*d, *(linalg->param_importer), Tpetra::INSERT);
  }
  fail = postproc->checkExplicitForms(UE, UB, d_over, true, print, initial_time);
  TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error, head + fail);
}

// ========================================================================================
// After a forward run of the given steps that recorded the objectives: one record per step, and the time window of
// an objective that reads t at the record times (PostprocessManager::explicitTimeFactors), or throw
// ========================================================================================

template<class Node>
void SolverManager<Node>::checkAdFreeTimeFactors(const size_t & steps) {
  const bool print = Comm->getRank() == 0 && verbosity >= 5;
  for (size_t r = 0; r < postproc->objectives.size(); ++r) {
    const size_t nrec = postproc->objectives[r].objective_times.size();
    TEUCHOS_TEST_FOR_EXCEPTION(postproc->objectives[r].weight != 0.0 && nrec != steps + 1, std::runtime_error,
      "Error: 'Solver: AD-free adjoint: true' weighs the objective record of every time step, but the forward run "
      "recorded " + std::to_string(nrec) + " for " + std::to_string(steps) + " steps (records at t0 and after every "
      "step need 'Postprocess: write frequency: 1' and no record start or stop time).");
  }
  if (postproc->explicit_time_window &&
      (!postproc->explicit_factors_ready || postproc->explicitWindowTimesChanged(deltat))) {
    vector_RCP UE, UB;
    this->adFreeProbeStates(UE, UB);
    string fail = postproc->explicitTimeFactors(UE, UB, true, print, steps);
    TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error,
      "Error: with 'Solver: AD-free adjoint: true', a gradient or Hessian-vector product differentiates the objectives "
      "and regularizations without AD, which requires:" + fail);
  }
}
