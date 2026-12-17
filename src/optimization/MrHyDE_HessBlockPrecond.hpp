/***********************************************************************
 MrHyDE - Time-window block-Jacobi preconditioner for the reduced Hessian
 of a dynamic control, built from noise-driven adjoint sweeps.

 Questions? Contact Alexey Voronin
 ************************************************************************/

#ifndef MRHYDE_HESS_BLOCK_PRECOND_HPP
#define MRHYDE_HESS_BLOCK_PRECOND_HPP

#include "trilinos.hpp"
#include "preferences.hpp"
#include "solverManager.hpp"
#include "postprocessManager.hpp"
#include "parameterManager.hpp"
#include "MrHyDE_OptVector.hpp"
#include "ROL_Objective.hpp"
#include "Teuchos_BLAS.hpp"
#include "Teuchos_LAPACK.hpp"
#include "Tpetra_ComputeGatherMap.hpp"
#include "Teuchos_DefaultMpiComm.hpp"
#ifdef MrHyDE_HAVE_ADELUS
#include "Adelus.hpp"
#endif

#include <algorithm>
#include <fstream>
#include <map>
#include <random>

namespace MrHyDE {

  // ========================================================================================
  // P_W = dt R + B on each window of k steps, averaged over two partitions shifted by k/2;
  // B is one window's misfit block.
  // ========================================================================================

  class HessBlockPrecond {

    typedef Tpetra::MultiVector<ScalarT,LO,GO,SolverNode> LA_MultiVector;
    typedef Tpetra::Map<LO,GO,SolverNode>                 LA_Map;
    typedef Tpetra::Import<LO,GO,SolverNode>              LA_Import;
    typedef Tpetra::CrsMatrix<ScalarT,LO,GO,SolverNode>   LA_CrsMatrix;
    typedef Teuchos::RCP<LA_MultiVector>                  vector_RCP;
    typedef Kokkos::View<ScalarT**,Kokkos::LayoutLeft,Kokkos::HostSpace> HostMatrix;
#ifdef MrHyDE_HAVE_ADELUS
    typedef Adelus::AdelusHandle<ScalarT,Kokkos::DefaultHostExecutionSpace,Kokkos::HostSpace> DenseHandle;
#endif

    // Window rows (or columns) a tile holds inside one step: control rows i0 to i1-1 from tile index off.
    struct Seg { size_t step, i0, i1, off; };

  public:

    HessBlockPrecond(const Teuchos::RCP<SolverManager<SolverNode> > & solver_,
                     const Teuchos::RCP<PostprocessManager<SolverNode> > & postproc_,
                     const Teuchos::RCP<ParameterManager<SolverNode> > & params_) :
    solver(solver_), postproc(postproc_), params(params_) {}

    ////////////////////////////////////////////////////////////////////////////////
    ////////////////////////////////////////////////////////////////////////////////

    void setup(ROL::Objective<ScalarT> & obj, const MrHyDE_OptVector & x, Teuchos::ParameterList & opts,
               const int verbosity) {

      Teuchos::Time timer("hess block setup", true);
      rank = solver->Comm->getRank();
      k = opts.get<int>("window steps", 20);
      const int ncalib = opts.get<int>("calibration products", 4);
      const int seed = opts.get<int>("seed", 1);
      const int nchecks = opts.get<int>("exact check", 0);
      const ScalarT probe_tol = opts.get<double>("probe linear TOL", 1.0e-4);
      const string bfile = opts.get<string>("block file", "");
      distributed = opts.get<bool>("distributed block", false);
#ifndef MrHyDE_HAVE_ADELUS
      TEUCHOS_TEST_FOR_EXCEPTION(distributed, std::runtime_error,
        "Hessian block preconditioner: 'distributed block' needs Trilinos built with Adelus (Trilinos_ENABLE_Adelus "
        "and Adelus_ENABLE_DREAL).");
#endif
      TEUCHOS_TEST_FOR_EXCEPTION(distributed && !bfile.empty(), std::runtime_error,
        "Hessian block preconditioner: 'block file' keeps the block on rank 0 and does not work with 'distributed "
        "block' yet.");

      riesz = x.getParamRiesz();
      TEUCHOS_TEST_FOR_EXCEPTION(riesz == Teuchos::null, std::runtime_error,
        "Hessian block preconditioner: the block is added to the Riesz map's R, so Solver needs a "
        "'Parameter Riesz map' sublist.");

      ScalarT tol = 1.0e-12;
      obj.value(x, tol);
      int sweeps = 1;
      const vector<ScalarT> times = postproc->soln[0]->extractAllTimes()[0];
      dt = (times.back() - times.front())/static_cast<ScalarT>(times.size() - 1);

      nslabs = x.getField().size();
      TEUCHOS_TEST_FOR_EXCEPTION(k < 1 || static_cast<size_t>(k) > nslabs/2, std::runtime_error,
        "Hessian block preconditioner: 'window steps' (" << k << ") must be between 1 and half of the " << nslabs
        << " time steps.");

      ctrl_map = x.getField()[0]->getVector()->getMap();
      n = ctrl_map->getGlobalNumElements();
      root_map = Tpetra::Details::computeGatherMap<LA_Map>(ctrl_map, Teuchos::null);
      importer = Teuchos::rcp(new LA_Import(ctrl_map, root_map));
      nk = n*static_cast<size_t>(k);
      // Every step up to N_t - k is a sample: late steps carry less energy but still help, and the fit sets the scale.
      ts = nslabs - static_cast<size_t>(k);

      if (distributed) {
        this->setupDistribution();
      }
      const vector<ScalarT> R1 = distributed ? vector<ScalarT>() : this->rieszMatrix();

      // Owned state dofs of each variable, as local indices of the state vector.
      const vector<string> vars = solver->varlist[0][0];
      const size_t nvars = vars.size();
      vector<vector<LO> > vlids(nvars);
      {
        auto vmaps = solver->linalg->buildBlockMaps(0);
        auto owned_map = solver->linalg->owned_map[0];
        for (size_t v = 0; v < nvars; ++v) {
          for (size_t i = 0; i < vmaps[v]->getLocalNumElements(); ++i) {
            vlids[v].push_back(owned_map->getLocalElement(vmaps[v]->getGlobalElement(i)));
          }
        }
      }

      // Fields that get probes: those 'probe fields' names, else all; the others get weight 0.
      const string pfields = opts.get<string>("probe fields", "");
      vector<int> keep(nvars, pfields.empty() ? 1 : 0);
      {
        std::stringstream fs(pfields), vs;
        for (size_t v = 0; v < nvars; ++v) {
          vs << (v > 0 ? ", " : "") << vars[v];
        }
        string name;
        while (std::getline(fs, name, ',')) {
          name.erase(0, name.find_first_not_of(' '));
          name.erase(name.find_last_not_of(' ') + 1);
          if (name.empty()) continue;
          const size_t v = static_cast<size_t>(std::find(vars.begin(), vars.end(), name) - vars.begin());
          TEUCHOS_TEST_FOR_EXCEPTION(v == nvars, std::runtime_error,
            "Hessian block preconditioner: 'probe fields' lists '" << name << "', which is not one of the variables ("
            << vs.str() << ").");
          keep[v] = 1;
        }
      }

      // b_j = z_j^T H z_j - dt z_j^T R z_j for z_j = +-1 on every control row of window 0.
      vector<vector<ScalarT> > zc(ncalib);
      vector<ScalarT> b(ncalib, 0.0);
      for (int j = 0; j < ncalib; ++j) {
        Teuchos::RCP<ROL::Vector<ScalarT> > z, hz;
        this->windowHessVec(obj, x, seed + 1000 + j, z, hz);
        const ScalarT zhz = z->apply(*hz);
        const MrHyDE_OptVector & zo = Teuchos::dyn_cast<MrHyDE_OptVector>(*z);
        if (distributed) {
          // Each rank keeps its own control rows of z; z^T R z comes from a product with R.
          zc[j] = this->localSlabs(zo, static_cast<size_t>(k));
          b[j] = zhz - dt*this->quadRiesz(zo);
        }
        else {
          zc[j] = this->gatherSlabs(zo, static_cast<size_t>(k));
          if (rank == 0) {
            b[j] = zhz - dt*this->quadR(R1, zc[j]);
          }
        }
        sweeps += 2;
      }

      // The block does not depend on the source, so one file serves every source on this mesh; four products refit
      // its scale.
      vector<ScalarT> Xc, c(nvars, 0.0);
      vector<int> count(nvars, 0);
      ScalarT misfit = 0.0, gamma = 1.0;
      bool wrote = false;
      const bool loaded = !bfile.empty() && this->readBlock(bfile, Xc);
      if (loaded) {
        if (rank == 0) {
          ScalarT ab = 0.0, aa = 0.0, bb = 0.0;
          vector<ScalarT> a(ncalib);
          for (int j = 0; j < ncalib; ++j) {
            a[j] = this->blockForm(Xc, zc[j]);
            ab += a[j]*b[j];
            aa += a[j]*a[j];
            bb += b[j]*b[j];
          }
          gamma = aa > 0.0 ? std::max<ScalarT>(ab/aa, 0.0) : 0.0;
          for (int j = 0; j < ncalib; ++j) {
            misfit += (b[j] - gamma*a[j])*(b[j] - gamma*a[j]);
          }
          misfit = bb > 0.0 ? std::sqrt(misfit/bb) : 0.0;
          for (ScalarT & xv : Xc) {
            xv *= gamma;
          }
        }
        Teuchos::broadcast(*ctrl_map->getComm(), 0, 1, &gamma);
        active = gamma > 0.0;
      }
      else {
        const ScalarT tol0 = solver->linalg->linearTOL;
        this->setLinearTol(std::max<ScalarT>(tol0, probe_tol));

        // Probes put noise on one field at a time; a nonnegative fit of the calibration products weights their blocks.
        const int probes = opts.isParameter("probes") ? opts.get<int>("probes")
                           : std::max<int>(8, static_cast<int>(std::ceil(3.0*static_cast<double>(nk)
                                                                         /static_cast<double>(ts))));
        int pid = 0;
        vector<vector<ScalarT> > X(nvars), A(ncalib, vector<ScalarT>(nvars, 0.0));
        vector<HostMatrix> tiles(nvars);
        for (size_t v = 0; v < nvars; ++v) {
          if (!keep[v]) continue;
          vector<ScalarT> amp(nvars, 0.0);
          amp[v] = 1.0;
          if (distributed) {
            tiles[v] = HostMatrix("probe tile", my_rows, my_cols);
          }
          else if (rank == 0) {
            X[v].assign(static_cast<size_t>(k)*n*n, 0.0);
          }
          for (int p = 0; p < probes; ++p) {
            auto yv = this->probe(x, vlids, amp, seed, pid++, times);
            const MrHyDE_OptVector & yo = Teuchos::dyn_cast<MrHyDE_OptVector>(*yv);
            ++sweeps;
            if (distributed) {
              this->addProbe(yo, zc, tiles[v], A, v);
              continue;
            }
            const vector<ScalarT> Y = this->gatherSlabs(yo, ts);
            if (rank == 0) {
              this->addLags(Y, X[v]);
              for (int j = 0; j < ncalib; ++j) {
                A[j][v] += this->windowForm(zc[j], Y);
              }
            }
          }
          count[v] = probes;
        }
        this->setLinearTol(tol0);
        if (rank == 0) {
          vector<vector<ScalarT> > An = this->normalized(A, count);
          for (int j = 0; j < ncalib; ++j) {
            for (size_t v = 0; v < nvars; ++v) {
              if (!keep[v]) An[j][v] = 0.0;
            }
          }
          c = this->nonnegativeFit(An, b);
          ScalarT bb = 0.0;
          for (int j = 0; j < ncalib; ++j) {
            ScalarT r = b[j];
            for (size_t v = 0; v < nvars; ++v) {
              r -= An[j][v]*c[v];
            }
            misfit += r*r;
            bb += b[j]*b[j];
          }
          misfit = bb > 0.0 ? std::sqrt(misfit/bb) : 0.0;
          for (size_t v = 0; v < nvars; ++v) {
            const ScalarT sv = 1.0/static_cast<ScalarT>(count[v]*ts);
            for (ScalarT & xv : X[v]) {
              xv *= sv;
            }
          }
        }
        Teuchos::broadcast(*ctrl_map->getComm(), 0, static_cast<int>(nvars), c.data());
        active = false;
        for (size_t v = 0; v < nvars; ++v) {
          if (c[v] > 0.0) active = true;
        }
        if (distributed && active) {
          this->combineTiles(tiles, c, count);
        }
        if (rank == 0 && active && !distributed) {
          Xc.assign(static_cast<size_t>(k)*n*n, 0.0);
          for (size_t v = 0; v < nvars; ++v) {
            if (c[v] <= 0.0) continue;
            for (size_t i = 0; i < Xc.size(); ++i) {
              Xc[i] += c[v]*X[v][i];
            }
          }
        }
        if (!bfile.empty() && active) {
          this->writeBlock(bfile, Xc);
          wrote = true;
        }
      }

      ScalarT check_err = -1.0, solve_err = -1.0;
      if (active && distributed) {
        this->addRiesz();
        if (nchecks > 0) {
          check_err = this->exactCheckTiles(obj, x, seed + 2000, nchecks);
          sweeps += 2*nchecks;
        }
        solve_err = this->factorTile(seed + 3000, verbosity >= 10);
      }
      else if (active) {
        if (rank == 0) {
          this->buildBlock(R1, Xc);
        }
        Xc.clear();

        if (nchecks > 0) {
          check_err = this->exactCheck(obj, x, seed + 2000, nchecks);
          sweeps += 2*nchecks;
        }
        vector<ScalarT> Pcopy;
        int info = 0;
        if (rank == 0) {
          // dt R is below the block's rounding level; a floor at 1e-10 of its largest diagonal keeps it positive definite.
          ScalarT dmax = 0.0;
          for (size_t i = 0; i < nk; ++i) {
            dmax = std::max(dmax, block[i + i*nk]);
          }
          for (size_t i = 0; i < nk; ++i) {
            block[i + i*nk] += 1.0e-10*dmax;
          }
          if (verbosity >= 10) {
            Pcopy = block;
          }
          Teuchos::LAPACK<int,ScalarT> lapack;
          lapack.POTRF('L', static_cast<int>(nk), block.data(), static_cast<int>(nk), &info);
        }
        Teuchos::broadcast(*ctrl_map->getComm(), 0, 1, &info);
        TEUCHOS_TEST_FOR_EXCEPTION(info != 0, std::runtime_error,
          "Hessian block preconditioner: the Cholesky factorization of the window block failed (LAPACK info " << info
          << ").");
        if (rank == 0 && verbosity >= 10) {
          solve_err = this->solveCheck(Pcopy, seed + 3000);
        }
      }

      const double setup_time = timer.stop();
      if (rank == 0 && verbosity >= 5) {
        std::stringstream cs;
        for (size_t v = 0; v < nvars; ++v) {
          cs << (v > 0 ? ", " : "") << vars[v] << " " << c[v];
        }
        std::stringstream ps;
        for (size_t v = 0; v < nvars; ++v) {
          ps << (v > 0 ? ", " : "") << vars[v] << " " << count[v];
        }
        std::cout << "[HESS-BLOCK] window " << k << " steps x " << n << " control rows = " << nk << ", ";
        if (loaded) {
          std::cout << "read from " << bfile << ", scale refit " << gamma;
        }
        else {
          std::cout << ts << " of " << nslabs << " steps sampled, probes per field (" << ps.str() << ") at linear TOL "
                    << std::max<ScalarT>(probe_tol, solver->linalg->linearTOL) << ", scales c = (" << cs.str() << ")"
                    << (wrote ? ", wrote " + bfile : string(""));
        }
        std::cout << ", calibration misfit " << misfit << ", setup " << sweeps << " sweeps in " << setup_time << " s, ";
        if (distributed) {
          std::cout << "block over " << nprocs << " ranks (" << nprocs/nprow << " x " << nprow << " grid, "
                    << wstarts.size() << " windows): " << 8.0e-6*static_cast<double>(my_rows)*static_cast<double>(my_cols)
                    << " MB on rank 0" << std::endl;
        }
        else {
          std::cout << "block on rank 0: " << (active ? 8.0e-6*static_cast<double>(nk)*static_cast<double>(nk) : 0.0)
                    << " MB" << std::endl;
        }
        if (!active) {
          std::cout << "[HESS-BLOCK] the calibration found no misfit block; CG uses R alone" << std::endl;
        }
        if (check_err >= 0.0) {
          std::cout << "[HESS-BLOCK] exact check on window 0: relative Frobenius error " << check_err << " (" << nchecks
                    << " products)" << std::endl;
        }
        if (solve_err >= 0.0) {
          std::cout << "[HESS-BLOCK] solve check on window 0: relative residual " << solve_err << std::endl;
        }
      }
    }

    ////////////////////////////////////////////////////////////////////////////////
    ////////////////////////////////////////////////////////////////////////////////

    void apply(MrHyDE_OptVector & Pv, const MrHyDE_OptVector & v) const {
      Teuchos::TimeMonitor localtimer(*applytimer);
      if (!active || v.getParameter().size() > 0) {
        Pv.set(v.dual());
      }
      if (!active) return;
      if (distributed) {
        this->applyTiles(Pv, v);
        return;
      }
      auto vf = v.getField();
      auto pf = Pv.getField();
      LA_MultiVector vm(ctrl_map, nslabs), root(root_map, nslabs);
      for (size_t t = 0; t < nslabs; ++t) {
        vm.getVectorNonConst(t)->update(1.0, *(vf[t]->getVector()->getVector(0)), 0.0);
      }
      root.doImport(vm, *importer, Tpetra::INSERT);
      if (rank == 0) {
        vector<ScalarT> u(n*nslabs), out(n*nslabs, 0.0);
        {
          auto rv = root.getLocalViewHost(Tpetra::Access::ReadOnly);
          for (size_t t = 0; t < nslabs; ++t) {
            for (size_t i = 0; i < n; ++i) {
              u[i + t*n] = rv(i,t);
            }
          }
        }
        for (size_t shift : {static_cast<size_t>(0), static_cast<size_t>(k)/2}) {
          this->solvePartition(u, out, shift);
        }
        auto rv = root.getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t t = 0; t < nslabs; ++t) {
          for (size_t i = 0; i < n; ++i) {
            rv(i,t) = 0.5*out[i + t*n];
          }
        }
      }
      vm.doExport(root, *importer, Tpetra::INSERT);
      for (size_t t = 0; t < nslabs; ++t) {
        pf[t]->getVector()->getVectorNonConst(0)->update(1.0, *(vm.getVector(t)), 0.0);
      }
    }

  private:

    ////////////////////////////////////////////////////////////////////////////////
    // out += P_W^{-1} u on every window of the partition whose first window has length shift (0 = k).
    ////////////////////////////////////////////////////////////////////////////////

    void solvePartition(const vector<ScalarT> & u, vector<ScalarT> & out, const size_t shift) const {
      const size_t kk = static_cast<size_t>(k);
      vector<size_t> starts(1, 0);
      for (size_t s = (shift > 0 ? shift : kk); s < nslabs; s += kk) {
        starts.push_back(s);
      }
      starts.push_back(nslabs);
      Teuchos::LAPACK<int,ScalarT> lapack;
      vector<size_t> full;
      for (size_t w = 0; w + 1 < starts.size(); ++w) {
        const size_t m = starts[w+1] - starts[w];
        if (m == kk) {
          full.push_back(starts[w]);
          continue;
        }
        // A partial window solves with the leading part of the full window's Cholesky factor.
        vector<ScalarT> r(u.begin() + starts[w]*n, u.begin() + starts[w+1]*n);
        int info = 0;
        lapack.POTRS('L', static_cast<int>(m*n), 1, block.data(), static_cast<int>(nk), r.data(), static_cast<int>(m*n), &info);
        for (size_t i = 0; i < m*n; ++i) {
          out[starts[w]*n + i] += r[i];
        }
      }
      if (full.empty()) return;
      vector<ScalarT> r(nk*full.size());
      for (size_t w = 0; w < full.size(); ++w) {
        std::copy(u.begin() + full[w]*n, u.begin() + (full[w] + kk)*n, r.begin() + w*nk);
      }
      int info = 0;
      lapack.POTRS('L', static_cast<int>(nk), static_cast<int>(full.size()), block.data(), static_cast<int>(nk), r.data(),
                   static_cast<int>(nk), &info);
      for (size_t w = 0; w < full.size(); ++w) {
        for (size_t i = 0; i < nk; ++i) {
          out[full[w]*n + i] += r[w*nk + i];
        }
      }
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Probe sweeps only feed a sampled covariance, so they solve to a looser tolerance than the Hessian products.
    ////////////////////////////////////////////////////////////////////////////////

    void setLinearTol(const ScalarT tol) {
      solver->linalg->linearTOL = tol;
      for (auto & cntxt : solver->linalg->context) {
        if (cntxt.is_null() || cntxt->belos_solver_mgr.is_null()) continue;
        Teuchos::RCP<Teuchos::ParameterList> p = Teuchos::rcp(new Teuchos::ParameterList());
        p->set("Convergence Tolerance", tol);
        cntxt->belos_solver_mgr->setParameters(p);
      }
    }

    ////////////////////////////////////////////////////////////////////////////////
    // The first count slabs of a control vector as an n x count column-major array on rank 0.
    ////////////////////////////////////////////////////////////////////////////////

    vector<ScalarT> gatherSlabs(const MrHyDE_OptVector & y, const size_t count) const {
      auto yf = y.getField();
      LA_MultiVector ym(ctrl_map, count), root(root_map, count);
      for (size_t t = 0; t < count; ++t) {
        ym.getVectorNonConst(t)->update(1.0, *(yf[t]->getVector()->getVector(0)), 0.0);
      }
      root.doImport(ym, *importer, Tpetra::INSERT);
      vector<ScalarT> out;
      if (rank == 0) {
        out.resize(n*count);
        auto rv = root.getLocalViewHost(Tpetra::Access::ReadOnly);
        for (size_t t = 0; t < count; ++t) {
          for (size_t i = 0; i < n; ++i) {
            out[i + t*n] = rv(i,t);
          }
        }
      }
      return out;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // The Riesz map R on the control rows, n x n column-major on rank 0 in the gather map's order.
    ////////////////////////////////////////////////////////////////////////////////

    vector<ScalarT> rieszMatrix() const {
      LA_MultiVector root(root_map, n);
      if (rank == 0) {
        auto rv = root.getLocalViewHost(Tpetra::Access::ReadWrite);
        for (size_t i = 0; i < n; ++i) {
          rv(i,i) = 1.0;
        }
      }
      vector_RCP I = Teuchos::rcp(new LA_MultiVector(ctrl_map, n));
      vector_RCP RI = Teuchos::rcp(new LA_MultiVector(ctrl_map, n));
      I->doExport(root, *importer, Tpetra::INSERT);
      riesz->apply({I}, {RI});
      root.doImport(*RI, *importer, Tpetra::INSERT);
      vector<ScalarT> R1;
      if (rank == 0) {
        R1.resize(n*n);
        auto rv = root.getLocalViewHost(Tpetra::Access::ReadOnly);
        for (size_t j = 0; j < n; ++j) {
          for (size_t i = 0; i < n; ++i) {
            R1[i + j*n] = 0.5*(rv(i,j) + rv(j,i));
          }
        }
      }
      return R1;
    }

    ScalarT quadR(const vector<ScalarT> & R1, const vector<ScalarT> & z) const {
      Teuchos::BLAS<int,ScalarT> blas;
      const int nn = static_cast<int>(n);
      vector<ScalarT> rz(n);
      ScalarT out = 0.0;
      for (int a = 0; a < k; ++a) {
        blas.GEMV(Teuchos::NO_TRANS, nn, nn, 1.0, R1.data(), nn, z.data() + a*n, 1, 0.0, rz.data(), 1);
        out += blas.DOT(nn, z.data() + a*n, 1, rz.data(), 1);
      }
      return out;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // z^T Toeplitz(X) z for z on one window (n x k column-major).
    ////////////////////////////////////////////////////////////////////////////////

    ScalarT blockForm(const vector<ScalarT> & X, const vector<ScalarT> & z) const {
      Teuchos::BLAS<int,ScalarT> blas;
      const int nn = static_cast<int>(n);
      vector<ScalarT> w(n);
      ScalarT out = 0.0;
      for (int d = 0; d < k; ++d) {
        for (int bs = 0; bs + d < k; ++bs) {
          blas.GEMV(Teuchos::NO_TRANS, nn, nn, 1.0, X.data() + static_cast<size_t>(d)*n*n, nn, z.data() + bs*n, 1, 0.0,
                    w.data(), 1);
          out += (d == 0 ? 1.0 : 2.0)*blas.DOT(nn, z.data() + (bs + d)*n, 1, w.data(), 1);
        }
      }
      return out;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Block file: a header (window steps, control rows, ranks, dt), the control rows' global ids in the gather order,
    // and the k lags of the misfit block. Written and read by rank 0.
    ////////////////////////////////////////////////////////////////////////////////

    void writeBlock(const string & file, const vector<ScalarT> & X) const {
      int ok = 1;
      if (rank == 0) {
        std::ofstream f(file, std::ios::binary);
        const long long hdr[3] = {static_cast<long long>(n), static_cast<long long>(k),
                                  static_cast<long long>(ctrl_map->getComm()->getSize())};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(&dt), sizeof(ScalarT));
        const vector<long long> gids = this->rootGids();
        f.write(reinterpret_cast<const char*>(gids.data()),
                static_cast<std::streamsize>(gids.size()*sizeof(long long)));
        f.write(reinterpret_cast<const char*>(X.data()), static_cast<std::streamsize>(X.size()*sizeof(ScalarT)));
        ok = f.good() ? 1 : 0;
      }
      Teuchos::broadcast(*ctrl_map->getComm(), 0, 1, &ok);
      TEUCHOS_TEST_FOR_EXCEPTION(!ok, std::runtime_error,
        "Hessian block preconditioner: cannot write '" << file << "'.");
    }

    // Returns false when the file does not exist; throws when it does not match this run.
    bool readBlock(const string & file, vector<ScalarT> & X) const {
      int status = 0;
      long long hdr[3] = {0, 0, 0};
      ScalarT dt0 = 0.0;
      if (rank == 0) {
        std::ifstream f(file, std::ios::binary);
        if (f.good()) {
          f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
          f.read(reinterpret_cast<char*>(&dt0), sizeof(ScalarT));
          status = f.good() ? 1 : 4;
          if (status == 1 && (hdr[0] != static_cast<long long>(n) || hdr[1] != k
                              || hdr[2] != ctrl_map->getComm()->getSize()
                              || std::abs(dt0 - dt) > 1.0e-12*std::abs(dt))) {
            status = 2;
          }
          if (status == 1) {
            vector<long long> gids(n);
            f.read(reinterpret_cast<char*>(gids.data()), static_cast<std::streamsize>(n*sizeof(long long)));
            X.resize(static_cast<size_t>(k)*n*n);
            f.read(reinterpret_cast<char*>(X.data()), static_cast<std::streamsize>(X.size()*sizeof(ScalarT)));
            status = !f.good() ? 4 : (gids != this->rootGids() ? 3 : 1);
          }
        }
      }
      Teuchos::broadcast(*ctrl_map->getComm(), 0, 1, &status);
      Teuchos::broadcast(*ctrl_map->getComm(), 0, 3, hdr);
      Teuchos::broadcast(*ctrl_map->getComm(), 0, 1, &dt0);
      TEUCHOS_TEST_FOR_EXCEPTION(status == 2, std::runtime_error,
        "Hessian block preconditioner: '" << file << "' was built for " << hdr[0] << " control rows, " << hdr[1]
        << "-step windows, " << hdr[2] << " ranks and dt " << dt0 << "; this run has " << n << ", " << k << ", "
        << ctrl_map->getComm()->getSize() << " and " << dt << ". Delete the file to rebuild it.");
      TEUCHOS_TEST_FOR_EXCEPTION(status == 3, std::runtime_error,
        "Hessian block preconditioner: '" << file << "' lists other control rows than this run. Delete the file to "
        "rebuild it.");
      TEUCHOS_TEST_FOR_EXCEPTION(status == 4, std::runtime_error,
        "Hessian block preconditioner: cannot read '" << file << "'.");
      return status == 1;
    }

    vector<long long> rootGids() const {
      vector<long long> gids(root_map->getLocalNumElements());
      for (size_t i = 0; i < gids.size(); ++i) {
        gids[i] = static_cast<long long>(root_map->getGlobalElement(i));
      }
      return gids;
    }

    vector<vector<ScalarT> > normalized(const vector<vector<ScalarT> > & A, const vector<int> & count) const {
      vector<vector<ScalarT> > An = A;
      for (size_t j = 0; j < An.size(); ++j) {
        for (size_t v = 0; v < count.size(); ++v) {
          An[j][v] = count[v] > 0 ? An[j][v]/static_cast<ScalarT>(count[v]*ts) : 0.0;
        }
      }
      return An;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // z^T B_Y z for z on one window, with B_Y the zero-padded sliding-window Gram of the probe history Y.
    ////////////////////////////////////////////////////////////////////////////////

    ScalarT windowForm(const vector<ScalarT> & z, const vector<ScalarT> & Y) const {
      Teuchos::BLAS<int,ScalarT> blas;
      vector<ScalarT> M(static_cast<size_t>(k)*ts);
      blas.GEMM(Teuchos::TRANS, Teuchos::NO_TRANS, k, static_cast<int>(ts), static_cast<int>(n), 1.0, z.data(),
                static_cast<int>(n), Y.data(), static_cast<int>(n), 0.0, M.data(), k);
      return this->slidingSquares(M);
    }

    // sum over window positions t of (sum_a M[a, t+a])^2 with M = z^T Y, k x ts.
    ScalarT slidingSquares(const vector<ScalarT> & M) const {
      ScalarT out = 0.0;
      for (long t = -(k - 1); t < static_cast<long>(ts); ++t) {
        ScalarT s = 0.0;
        for (int a = 0; a < k; ++a) {
          const long tt = t + a;
          if (tt >= 0 && tt < static_cast<long>(ts)) s += M[a + tt*k];
        }
        out += s*s;
      }
      return out;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // A probe's output over time is a stationary signal; its lagged covariances give the window block, so every step
    // is a sample. X[d] += sum_t y_{t+d} y_t^T over the first half, each lag n x n column-major.
    ////////////////////////////////////////////////////////////////////////////////

    void addLags(const vector<ScalarT> & Y, vector<ScalarT> & X) const {
      Teuchos::BLAS<int,ScalarT> blas;
      const int nn = static_cast<int>(n);
      for (int d = 0; d < k; ++d) {
        blas.GEMM(Teuchos::NO_TRANS, Teuchos::TRANS, nn, nn, static_cast<int>(ts) - d, 1.0, Y.data() + d*n, nn,
                  Y.data(), nn, 1.0, X.data() + static_cast<size_t>(d)*n*n, nn);
      }
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Lags are summed over the first half and divided by its length, which keeps the block positive semidefinite.
    // block = dt I (x) R + Toeplitz(X), nk x nk column-major, slab-major within the window.
    ////////////////////////////////////////////////////////////////////////////////

    void buildBlock(const vector<ScalarT> & R1, const vector<ScalarT> & X) {
      block.assign(nk*nk, 0.0);
      for (int bs = 0; bs < k; ++bs) {
        for (int as = bs; as < k; ++as) {
          const size_t off = static_cast<size_t>(as - bs)*n*n;
          for (size_t j = 0; j < n; ++j) {
            for (size_t i = 0; i < n; ++i) {
              const ScalarT val = X[off + i + j*n];
              block[(as*n + i) + (bs*n + j)*nk] = val;
              block[(bs*n + j) + (as*n + i)*nk] = val;
            }
          }
        }
        for (size_t j = 0; j < n; ++j) {
          for (size_t i = 0; i < n; ++i) {
            block[(bs*n + i) + (bs*n + j)*nk] += dt*R1[i + j*n];
          }
        }
      }
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Noise in the stored tangent states makes the incremental adjoint return w S^T Q xi; its lagged outer products
    // average to the misfit block. amp[v] scales the noise on variable v (0 = none).
    ////////////////////////////////////////////////////////////////////////////////

    Teuchos::RCP<ROL::Vector<ScalarT> > probe(const MrHyDE_OptVector & x, const vector<vector<LO> > & vlids,
                                              const vector<ScalarT> & amp, const int seed, const int pid,
                                              const vector<ScalarT> & times) {
      auto owned = solver->linalg->getNewVector(0);
      auto over = solver->linalg->getNewOverlappedVector(0);
      std::seed_seq seq{seed, pid, solver->Comm->getRank()};
      std::mt19937_64 gen(seq);
      postproc->incr_soln[0]->reset();
      for (size_t s = 0; s < times.size(); ++s) {
        owned->putScalar(0.0);
        {
          auto ov = owned->getLocalViewHost(Tpetra::Access::ReadWrite);
          for (size_t v = 0; v < vlids.size(); ++v) {
            if (amp[v] == 0.0) continue;
            for (size_t i = 0; i < vlids[v].size(); ++i) {
              ov(vlids[v][i],0) = (gen() & 1) ? amp[v] : -amp[v];
            }
          }
        }
        solver->linalg->importVectorToOverlapped(0, over, owned);
        postproc->incr_soln[0]->store(over, times[s], 0);
      }
      Teuchos::RCP<ROL::Vector<ScalarT> > zero = x.clone();
      zero->zero();
      params->updateParams(Teuchos::dyn_cast<MrHyDE_OptVector>(*zero));
      Teuchos::RCP<ROL::Vector<ScalarT> > yv = x.dualClone();
      yv->zero();
      solver->incrementalAdjointModel(Teuchos::dyn_cast<MrHyDE_OptVector>(*yv));
      Teuchos::RCP<ROL::Vector<ScalarT> > xc = x.clone();
      xc->set(x);
      params->updateParams(Teuchos::dyn_cast<MrHyDE_OptVector>(*xc));
      return yv;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // H z for a random +-1 control z on every control row of window 0.
    ////////////////////////////////////////////////////////////////////////////////

    void windowHessVec(ROL::Objective<ScalarT> & obj, const MrHyDE_OptVector & x, const int seed,
                       Teuchos::RCP<ROL::Vector<ScalarT> > & z, Teuchos::RCP<ROL::Vector<ScalarT> > & hz) {
      z = x.clone();
      z->zero();
      auto zf = Teuchos::dyn_cast<MrHyDE_OptVector>(*z).getField();
      std::seed_seq seq{seed, solver->Comm->getRank()};
      std::mt19937_64 gen(seq);
      for (int a = 0; a < k; ++a) {
        auto za = zf[a]->getVector();
        auto zv = za->getLocalViewHost(Tpetra::Access::ReadWrite);
        for (size_t i = 0; i < zv.extent(0); ++i) {
          zv(i,0) = (gen() & 1) ? 1.0 : -1.0;
        }
      }
      hz = x.dualClone();
      hz->zero();
      ScalarT tol = 1.0e-12;
      obj.hessVec(*hz, *z, x, tol);
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Least squares with c >= 0 over every subset of the columns (a handful of variables).
    ////////////////////////////////////////////////////////////////////////////////

    vector<ScalarT> nonnegativeFit(const vector<vector<ScalarT> > & A, const vector<ScalarT> & b) const {
      const size_t m = b.size(), nc = A.empty() ? 0 : A[0].size();
      vector<ScalarT> best(nc, 0.0);
      ScalarT best_res = 0.0;
      for (size_t j = 0; j < m; ++j) best_res += b[j]*b[j];
      for (size_t bits = 1; bits < (static_cast<size_t>(1) << nc); ++bits) {
        vector<size_t> cols;
        for (size_t v = 0; v < nc; ++v) {
          if (bits & (static_cast<size_t>(1) << v)) cols.push_back(v);
        }
        const int p = static_cast<int>(cols.size());
        vector<ScalarT> N(p*p, 0.0), rhs(p, 0.0);
        for (size_t j = 0; j < m; ++j) {
          for (int i = 0; i < p; ++i) {
            rhs[i] += A[j][cols[i]]*b[j];
            for (int l = 0; l < p; ++l) {
              N[i + l*p] += A[j][cols[i]]*A[j][cols[l]];
            }
          }
        }
        Teuchos::LAPACK<int,ScalarT> lapack;
        int info = 0;
        lapack.POSV('U', p, 1, N.data(), p, rhs.data(), p, &info);
        if (info != 0) continue;
        bool feasible = true;
        for (int i = 0; i < p; ++i) {
          if (rhs[i] < 0.0) feasible = false;
        }
        if (!feasible) continue;
        vector<ScalarT> cand(nc, 0.0);
        for (int i = 0; i < p; ++i) cand[cols[i]] = rhs[i];
        ScalarT res = 0.0;
        for (size_t j = 0; j < m; ++j) {
          ScalarT rj = b[j];
          for (size_t v = 0; v < nc; ++v) rj -= A[j][v]*cand[v];
          res += rj*rj;
        }
        if (res < best_res) {
          best_res = res;
          best = cand;
        }
      }
      return best;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Unbiased Frobenius estimate of |P_W - H_WW| / |H_WW| on window 0 from products H z.
    ////////////////////////////////////////////////////////////////////////////////

    ScalarT exactCheck(ROL::Objective<ScalarT> & obj, const MrHyDE_OptVector & x, const int seed, const int nchecks) {
      ScalarT err2 = 0.0, ref2 = 0.0;
      Teuchos::BLAS<int,ScalarT> blas;
      for (int j = 0; j < nchecks; ++j) {
        Teuchos::RCP<ROL::Vector<ScalarT> > z, hz;
        this->windowHessVec(obj, x, seed + j, z, hz);
        const vector<ScalarT> zw = this->gatherSlabs(Teuchos::dyn_cast<MrHyDE_OptVector>(*z), static_cast<size_t>(k));
        const vector<ScalarT> hw = this->gatherSlabs(Teuchos::dyn_cast<MrHyDE_OptVector>(*hz), static_cast<size_t>(k));
        if (rank == 0) {
          vector<ScalarT> bz(nk);
          blas.GEMV(Teuchos::NO_TRANS, static_cast<int>(nk), static_cast<int>(nk), 1.0, block.data(), static_cast<int>(nk),
                    zw.data(), 1, 0.0, bz.data(), 1);
          for (size_t i = 0; i < nk; ++i) {
            err2 += (bz[i] - hw[i])*(bz[i] - hw[i]);
            ref2 += hw[i]*hw[i];
          }
        }
      }
      return ref2 > 0.0 ? std::sqrt(err2/ref2) : 0.0;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // |P_W (P_W^{-1} r) - r| / |r| for a random r, P_W given unfactored.
    ////////////////////////////////////////////////////////////////////////////////

    ScalarT solveCheck(const vector<ScalarT> & P, const int seed) const {
      std::mt19937_64 gen(static_cast<std::mt19937_64::result_type>(seed));
      vector<ScalarT> r(nk), y(nk), res(nk);
      for (size_t i = 0; i < nk; ++i) {
        r[i] = (gen() & 1) ? 1.0 : -1.0;
      }
      y = r;
      Teuchos::LAPACK<int,ScalarT> lapack;
      int info = 0;
      lapack.POTRS('L', static_cast<int>(nk), 1, block.data(), static_cast<int>(nk), y.data(), static_cast<int>(nk), &info);
      Teuchos::BLAS<int,ScalarT> blas;
      res = r;
      blas.GEMV(Teuchos::NO_TRANS, static_cast<int>(nk), static_cast<int>(nk), 1.0, P.data(), static_cast<int>(nk), y.data(),
                1, -1.0, res.data(), 1);
      return blas.NRM2(static_cast<int>(nk), res.data(), 1)/blas.NRM2(static_cast<int>(nk), r.data(), 1);
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Distributed block: Adelus keeps one tile of P_W on every rank and solves the windows of both partitions as
    // right-hand sides of one factorization, so every window is full and a partition's last one ends at the last step.
    ////////////////////////////////////////////////////////////////////////////////

    void setupDistribution() {
      const Teuchos::RCP<const Teuchos::Comm<int> > comm = ctrl_map->getComm();
      nprocs = comm->getSize();
      gids.assign(n, 0);
      if (rank == 0) {
        for (size_t i = 0; i < n; ++i) {
          gids[i] = root_map->getGlobalElement(static_cast<LO>(i));
        }
      }
      Teuchos::broadcast<int,GO>(*comm, 0, static_cast<int>(n), gids.data());
      std::map<GO,size_t> index;
      for (size_t i = 0; i < n; ++i) {
        index[gids[i]] = i;
      }

      const size_t kk = static_cast<size_t>(k);
      wstarts.clear();
      for (size_t shift : {static_cast<size_t>(0), kk/2}) {
        vector<size_t> bounds(1, 0);
        for (size_t s = (shift > 0 ? shift : kk); s < nslabs; s += kk) {
          bounds.push_back(s);
        }
        bounds.push_back(nslabs);
        for (size_t w = 0; w + 1 < bounds.size(); ++w) {
          const bool full = bounds[w+1] - bounds[w] == kk;
          wstarts.push_back(full ? bounds[w] : (bounds[w] == 0 ? 0 : nslabs - kk));
        }
      }
      const int nwin = static_cast<int>(wstarts.size());
      nprow = 1;
      for (int p = 1; p*p <= nprocs; ++p) {
        if (nprocs % p == 0) nprow = p;
      }
      int first_row = 1, first_col = 1, my_row = 0, my_col = 0;
#ifdef MrHyDE_HAVE_ADELUS
      Adelus::GetDistribution(this->rawComm(), nprow, static_cast<int>(nk), nwin, my_rows, my_cols, first_row, first_col,
                              my_rhs, my_row, my_col);
#endif
      row0 = static_cast<size_t>(first_row - 1);
      col0 = static_cast<size_t>(first_col - 1);
      rhs0 = static_cast<size_t>(my_col*(nwin/nprow) + std::min(my_col, nwin%nprow));
      rowsegs = this->segments(row0, my_rows);
      colsegs = this->segments(col0, my_cols);

      // The probe rows the tile needs, ascending, so that every segment is one contiguous run.
      vector<char> need(n, 0);
      for (const vector<Seg> * segs : {&rowsegs, &colsegs}) {
        for (const Seg & s : *segs) {
          std::fill(need.begin() + s.i0, need.begin() + s.i1, 1);
        }
      }
      ypos.assign(n, -1);
      vector<GO> ygids;
      for (size_t i = 0; i < n; ++i) {
        if (!need[i]) continue;
        ypos[i] = static_cast<LO>(ygids.size());
        ygids.push_back(gids[i]);
      }
      const Tpetra::global_size_t inv = Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();
      y_map = Teuchos::rcp(new LA_Map(inv, Teuchos::ArrayView<const GO>(ygids.data(), ygids.size()), 0, comm));
      y_import = Teuchos::rcp(new LA_Import(ctrl_map, y_map));

      // Space-time ids t n + i: the owned ones hold the control vector, the others this rank's right-hand sides.
      const size_t nl = ctrl_map->getLocalNumElements();
      vector<GO> stgids(nslabs*nl);
      for (size_t l = 0; l < nl; ++l) {
        const size_t i = index[ctrl_map->getGlobalElement(static_cast<LO>(l))];
        for (size_t t = 0; t < nslabs; ++t) {
          stgids[t*nl + l] = static_cast<GO>(t*n + i);
        }
      }
      st_map = Teuchos::rcp(new LA_Map(inv, Teuchos::ArrayView<const GO>(stgids.data(), stgids.size()), 0, comm));
      std::map<GO,LO> lid;
      vector<GO> rgids;
      rhs_lid.assign(static_cast<size_t>(my_rows)*static_cast<size_t>(my_rhs), 0);
      for (int c = 0; c < my_rhs; ++c) {
        for (int r = 0; r < my_rows; ++r) {
          const size_t a = row0 + static_cast<size_t>(r);
          const GO g = static_cast<GO>((wstarts[rhs0 + static_cast<size_t>(c)] + a/n)*n + a%n);
          auto it = lid.find(g);
          if (it == lid.end()) {
            it = lid.emplace(g, static_cast<LO>(rgids.size())).first;
            rgids.push_back(g);
          }
          rhs_lid[static_cast<size_t>(r) + static_cast<size_t>(c)*static_cast<size_t>(my_rows)] = it->second;
        }
      }
      rhs_map = Teuchos::rcp(new LA_Map(inv, Teuchos::ArrayView<const GO>(rgids.data(), rgids.size()), 0, comm));
      st_import = Teuchos::rcp(new LA_Import(st_map, rhs_map));

      // R's rows for the probe rows, for dt R on the tile's diagonal blocks.
      const Teuchos::RCP<LA_CrsMatrix> & P = riesz->getMatrix();
      const size_t maxnnz = P->getGlobalMaxNumRowEntries();
      LA_CrsMatrix Ry(y_map, maxnnz);
      Ry.doImport(*P, LA_Import(P->getRowMap(), y_map), Tpetra::INSERT);
      typename LA_CrsMatrix::nonconst_global_inds_host_view_type inds("inds", maxnnz);
      typename LA_CrsMatrix::nonconst_values_host_view_type vals("vals", maxnnz);
      rrows.assign(ygids.size(), vector<std::pair<size_t,ScalarT> >());
      for (size_t l = 0; l < ygids.size(); ++l) {
        size_t nnz = 0;
        Ry.getGlobalRowCopy(ygids[l], inds, vals, nnz);
        for (size_t e = 0; e < nnz; ++e) {
          rrows[l].push_back(std::make_pair(index[inds(e)], static_cast<ScalarT>(vals(e))));
        }
      }
    }

    // Window rows first to first + count - 1, split at step boundaries.
    vector<Seg> segments(const size_t first, const int count) const {
      vector<Seg> out;
      const size_t end = first + static_cast<size_t>(count);
      for (size_t a = first; a < end; ) {
        const size_t i0 = a % n, i1 = std::min(n, i0 + (end - a));
        out.push_back(Seg{a/n, i0, i1, a - first});
        a += i1 - i0;
      }
      return out;
    }

    MPI_Comm rawComm() const {
      return (*Teuchos::rcp_dynamic_cast<const Teuchos::MpiComm<int> >(ctrl_map->getComm(), true)->getRawMpiComm())();
    }

    // The first count slabs of a control vector as a count-column vector on the control map.
    vector_RCP slabsMV(const MrHyDE_OptVector & y, const size_t count) const {
      auto yf = y.getField();
      vector_RCP ym = Teuchos::rcp(new LA_MultiVector(ctrl_map, count));
      for (size_t t = 0; t < count; ++t) {
        ym->getVectorNonConst(t)->update(1.0, *(yf[t]->getVector()->getVector(0)), 0.0);
      }
      return ym;
    }

    // This rank's control rows of the first count slabs, column-major.
    vector<ScalarT> localSlabs(const MrHyDE_OptVector & y, const size_t count) const {
      const vector_RCP ym = this->slabsMV(y, count);
      const size_t nl = ctrl_map->getLocalNumElements();
      vector<ScalarT> out(nl*count);
      auto yv = ym->getLocalViewHost(Tpetra::Access::ReadOnly);
      for (size_t t = 0; t < count; ++t) {
        for (size_t l = 0; l < nl; ++l) {
          out[l + t*nl] = yv(l,t);
        }
      }
      return out;
    }

    // z^T R z over window 0.
    ScalarT quadRiesz(const MrHyDE_OptVector & z) const {
      const vector_RCP zk = this->slabsMV(z, static_cast<size_t>(k));
      const vector_RCP rz = Teuchos::rcp(new LA_MultiVector(ctrl_map, static_cast<size_t>(k)));
      riesz->apply({zk}, {rz});
      vector<ScalarT> dots(static_cast<size_t>(k));
      zk->dot(*rz, Teuchos::ArrayView<ScalarT>(dots.data(), dots.size()));
      ScalarT out = 0.0;
      for (const ScalarT d : dots) {
        out += d;
      }
      return out;
    }

    // windowForm with z and Y on this rank's control rows; z^T Y is summed over ranks.
    ScalarT windowFormLocal(const vector<ScalarT> & z, const LA_MultiVector & ym) const {
      const int nl = static_cast<int>(ctrl_map->getLocalNumElements());
      vector<ScalarT> Ml(static_cast<size_t>(k)*ts, 0.0), M(Ml.size(), 0.0);
      if (nl > 0) {
        Teuchos::BLAS<int,ScalarT> blas;
        auto yv = ym.getLocalViewHost(Tpetra::Access::ReadOnly);
        blas.GEMM(Teuchos::TRANS, Teuchos::NO_TRANS, k, static_cast<int>(ts), nl, 1.0, z.data(), nl, yv.data(),
                  static_cast<int>(yv.stride(1)), 0.0, Ml.data(), k);
      }
      Teuchos::reduceAll<int,ScalarT>(*ctrl_map->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(Ml.size()), Ml.data(),
                                      M.data());
      return this->slidingSquares(M);
    }

    ////////////////////////////////////////////////////////////////////////////////
    // A probe's window forms, and its lagged products added into this rank's tile: steps (a, b) get
    // sum_t y_{t+a-b} y_t^T for a >= b and the transpose of the (b, a) block otherwise.
    ////////////////////////////////////////////////////////////////////////////////

    void addProbe(const MrHyDE_OptVector & y, const vector<vector<ScalarT> > & zc, HostMatrix & T,
                  vector<vector<ScalarT> > & A, const size_t v) const {
      const vector_RCP ym = this->slabsMV(y, ts);
      for (size_t j = 0; j < zc.size(); ++j) {
        A[j][v] += this->windowFormLocal(zc[j], *ym);
      }
      LA_MultiVector yn(y_map, ts);
      yn.doImport(*ym, *y_import, Tpetra::INSERT);
      auto yv = yn.getLocalViewHost(Tpetra::Access::ReadOnly);
      const int ldy = static_cast<int>(yv.stride(1)), ldt = static_cast<int>(T.stride(1));
      Teuchos::BLAS<int,ScalarT> blas;
      for (const Seg & rs : rowsegs) {
        for (const Seg & cs : colsegs) {
          const long d = static_cast<long>(rs.step) - static_cast<long>(cs.step);
          const int len = static_cast<int>(ts) - static_cast<int>(std::abs(d));
          const ScalarT * yi = yv.data() + ypos[rs.i0] + (d > 0 ? d : 0)*ldy;
          const ScalarT * yj = yv.data() + ypos[cs.i0] + (d < 0 ? -d : 0)*ldy;
          blas.GEMM(Teuchos::NO_TRANS, Teuchos::TRANS, static_cast<int>(rs.i1 - rs.i0), static_cast<int>(cs.i1 - cs.i0),
                    len, 1.0, yi, ldy, yj, ldy, 1.0, T.data() + rs.off + cs.off*static_cast<size_t>(ldt), ldt);
        }
      }
    }

    // The misfit part sum_v c_v B_v, each field's tile divided by its probe count and sampled length.
    void combineTiles(vector<HostMatrix> & tiles, const vector<ScalarT> & c, const vector<int> & count) {
      tile = HostMatrix("window block tile", my_rows, my_cols);
      for (size_t v = 0; v < tiles.size(); ++v) {
        if (c[v] > 0.0 && tiles[v].extent(0) > 0) {
          const ScalarT s = c[v]/static_cast<ScalarT>(static_cast<size_t>(count[v])*ts);
          for (int j = 0; j < my_cols; ++j) {
            for (int i = 0; i < my_rows; ++i) {
              tile(i,j) += s*tiles[v](i,j);
            }
          }
        }
        tiles[v] = HostMatrix();
      }
    }

    // dt (R + R^T)/2 on the tile's diagonal blocks.
    void addRiesz() {
      for (const Seg & rs : rowsegs) {
        for (const Seg & cs : colsegs) {
          if (rs.step != cs.step) continue;
          for (size_t i = rs.i0; i < rs.i1; ++i) {
            for (const auto & e : rrows[static_cast<size_t>(ypos[i])]) {
              if (e.first >= cs.i0 && e.first < cs.i1) {
                tile(rs.off + i - rs.i0, cs.off + e.first - cs.i0) += 0.5*dt*e.second;
              }
            }
          }
          for (size_t j = cs.i0; j < cs.i1; ++j) {
            for (const auto & e : rrows[static_cast<size_t>(ypos[j])]) {
              if (e.first >= rs.i0 && e.first < rs.i1) {
                tile(rs.off + e.first - rs.i0, cs.off + j - cs.i0) += 0.5*dt*e.second;
              }
            }
          }
        }
      }
    }

    // T u for u given on every rank, T one tile of an nk x nk matrix, summed over ranks.
    vector<ScalarT> tileMatVec(const HostMatrix & T, const vector<ScalarT> & u) const {
      vector<ScalarT> part(nk, 0.0), out(nk, 0.0);
      if (my_rows > 0 && my_cols > 0) {
        Teuchos::BLAS<int,ScalarT> blas;
        blas.GEMV(Teuchos::NO_TRANS, my_rows, my_cols, 1.0, T.data(), static_cast<int>(T.stride(1)), u.data() + col0, 1,
                  0.0, part.data() + row0, 1);
      }
      Teuchos::reduceAll<int,ScalarT>(*ctrl_map->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(nk), part.data(),
                                      out.data());
      return out;
    }

    // exactCheck with the tiles.
    ScalarT exactCheckTiles(ROL::Objective<ScalarT> & obj, const MrHyDE_OptVector & x, const int seed, const int nchecks) {
      ScalarT err2 = 0.0, ref2 = 0.0;
      for (int j = 0; j < nchecks; ++j) {
        Teuchos::RCP<ROL::Vector<ScalarT> > z, hz;
        this->windowHessVec(obj, x, seed + j, z, hz);
        vector<ScalarT> zw = this->gatherSlabs(Teuchos::dyn_cast<MrHyDE_OptVector>(*z), static_cast<size_t>(k));
        const vector<ScalarT> hw = this->gatherSlabs(Teuchos::dyn_cast<MrHyDE_OptVector>(*hz), static_cast<size_t>(k));
        zw.resize(nk);
        Teuchos::broadcast<int,ScalarT>(*ctrl_map->getComm(), 0, static_cast<int>(nk), zw.data());
        const vector<ScalarT> bz = this->tileMatVec(tile, zw);
        if (rank == 0) {
          for (size_t i = 0; i < nk; ++i) {
            err2 += (bz[i] - hw[i])*(bz[i] - hw[i]);
            ref2 += hw[i]*hw[i];
          }
        }
      }
      return ref2 > 0.0 ? std::sqrt(err2/ref2) : 0.0;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // The floor of the rank-0 path, then Adelus' LU of the tiles. With check, returns solveCheck's residual.
    ////////////////////////////////////////////////////////////////////////////////

    ScalarT factorTile(const int seed, const bool check) {
      const size_t d0 = std::max(row0, col0);
      const size_t d1 = std::min(row0 + static_cast<size_t>(my_rows), col0 + static_cast<size_t>(my_cols));
      ScalarT dl = 0.0, dmax = 0.0;
      for (size_t a = d0; a < d1; ++a) {
        dl = std::max(dl, tile(a - row0, a - col0));
      }
      Teuchos::reduceAll<int,ScalarT>(*ctrl_map->getComm(), Teuchos::REDUCE_MAX, 1, &dl, &dmax);
      for (size_t a = d0; a < d1; ++a) {
        tile(a - row0, a - col0) += 1.0e-10*dmax;
      }
      HostMatrix P;
      if (check) {
        P = HostMatrix("window block copy", my_rows, my_cols);
        Kokkos::deep_copy(P, tile);
      }
#ifdef MrHyDE_HAVE_ADELUS
      dense = Teuchos::rcp(new DenseHandle(0, this->rawComm(), static_cast<int>(nk), nprow,
                                           static_cast<int>(wstarts.size())));
      permute = Kokkos::View<int*,Kokkos::LayoutLeft,Kokkos::HostSpace>("window block permutation", nk);
      double secs = 0.0;
      Adelus::Factor(*dense, tile, permute, &secs);
#endif
      if (!check) return -1.0;
      std::mt19937_64 gen(static_cast<std::mt19937_64::result_type>(seed));
      vector<ScalarT> r(nk), yl(nk, 0.0), y(nk, 0.0);
      for (size_t i = 0; i < nk; ++i) {
        r[i] = (gen() & 1) ? 1.0 : -1.0;
      }
      HostMatrix B("solve check right-hand sides", my_rows, my_rhs);
      for (int c = 0; c < my_rhs; ++c) {
        for (int i = 0; i < my_rows; ++i) {
          B(i,c) = r[row0 + static_cast<size_t>(i)];
        }
      }
      this->solveTiles(B);
      if (my_rhs > 0 && rhs0 == 0) {
        for (int i = 0; i < my_rows; ++i) {
          yl[row0 + static_cast<size_t>(i)] = B(i,0);
        }
      }
      Teuchos::reduceAll<int,ScalarT>(*ctrl_map->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(nk), yl.data(), y.data());
      const vector<ScalarT> py = this->tileMatVec(P, y);
      ScalarT res2 = 0.0, r2 = 0.0;
      for (size_t i = 0; i < nk; ++i) {
        res2 += (py[i] - r[i])*(py[i] - r[i]);
        r2 += r[i]*r[i];
      }
      return std::sqrt(res2/r2);
    }

    // B <- P_W^{-1} B, B this rank's rows of its right-hand sides.
    void solveTiles(HostMatrix & B) const {
#ifdef MrHyDE_HAVE_ADELUS
      HostMatrix A = tile;
      Kokkos::View<int*,Kokkos::LayoutLeft,Kokkos::HostSpace> p = permute;
      double secs = 0.0;
      Adelus::Solve(*dense, A, B, p, &secs);
#endif
    }

    ////////////////////////////////////////////////////////////////////////////////
    // apply() with the tiles: each rank gathers the entries of its right-hand sides, one Adelus solve covers every
    // window, and each window's solution is added back with weight 1/2.
    ////////////////////////////////////////////////////////////////////////////////

    void applyTiles(MrHyDE_OptVector & Pv, const MrHyDE_OptVector & v) const {
      const vector_RCP vm = this->slabsMV(v, nslabs);
      const size_t nl = ctrl_map->getLocalNumElements();
      LA_MultiVector sv(st_map, 1), rv(rhs_map, 1);
      {
        auto s = sv.getLocalViewHost(Tpetra::Access::OverwriteAll);
        auto u = vm->getLocalViewHost(Tpetra::Access::ReadOnly);
        for (size_t t = 0; t < nslabs; ++t) {
          for (size_t l = 0; l < nl; ++l) {
            s(t*nl + l,0) = u(l,t);
          }
        }
      }
      rv.doImport(sv, *st_import, Tpetra::INSERT);
      HostMatrix B("window right-hand sides", my_rows, my_rhs);
      {
        auto r = rv.getLocalViewHost(Tpetra::Access::ReadOnly);
        for (int c = 0; c < my_rhs; ++c) {
          for (int i = 0; i < my_rows; ++i) {
            B(i,c) = r(rhs_lid[static_cast<size_t>(i) + static_cast<size_t>(c)*static_cast<size_t>(my_rows)],0);
          }
        }
      }
      this->solveTiles(B);
      rv.putScalar(0.0);
      {
        auto r = rv.getLocalViewHost(Tpetra::Access::ReadWrite);
        for (int c = 0; c < my_rhs; ++c) {
          for (int i = 0; i < my_rows; ++i) {
            r(rhs_lid[static_cast<size_t>(i) + static_cast<size_t>(c)*static_cast<size_t>(my_rows)],0) += 0.5*B(i,c);
          }
        }
      }
      sv.putScalar(0.0);
      sv.doExport(rv, *st_import, Tpetra::ADD);
      auto pf = Pv.getField();
      auto s = sv.getLocalViewHost(Tpetra::Access::ReadOnly);
      for (size_t t = 0; t < nslabs; ++t) {
        auto pt = pf[t]->getVector()->getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t l = 0; l < nl; ++l) {
          pt(l,0) = s(t*nl + l,0);
        }
      }
    }

    Teuchos::RCP<SolverManager<SolverNode> > solver;
    Teuchos::RCP<PostprocessManager<SolverNode> > postproc;
    Teuchos::RCP<ParameterManager<SolverNode> > params;
    Teuchos::RCP<MrHyDE_ParamRiesz> riesz;
    Teuchos::RCP<const LA_Map> ctrl_map, root_map;
    Teuchos::RCP<const LA_Import> importer;
    vector<ScalarT> block;
    ScalarT dt = 1.0;
    size_t n = 0, nk = 0, nslabs = 0, ts = 0;
    int k = 20, rank = 0;
    bool active = false;
    Teuchos::RCP<Teuchos::Time> applytimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::HessBlockPrecond::apply()");

    bool distributed = false;
    int nprocs = 1, nprow = 1, my_rows = 0, my_cols = 0, my_rhs = 0;
    size_t row0 = 0, col0 = 0, rhs0 = 0;
    vector<size_t> wstarts;
    vector<GO> gids;
    vector<LO> ypos, rhs_lid;
    vector<Seg> rowsegs, colsegs;
    vector<vector<std::pair<size_t,ScalarT> > > rrows;
    Teuchos::RCP<const LA_Map> y_map, st_map, rhs_map;
    Teuchos::RCP<const LA_Import> y_import, st_import;
    HostMatrix tile;
    Kokkos::View<int*,Kokkos::LayoutLeft,Kokkos::HostSpace> permute;
#ifdef MrHyDE_HAVE_ADELUS
    Teuchos::RCP<DenseHandle> dense;
#endif

  };

}

#endif
