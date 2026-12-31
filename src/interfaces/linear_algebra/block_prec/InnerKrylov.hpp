/***********************************************************************
 MrHyDE - Iteration counts, and optionally residual histories, of the
 inner Krylov solves that 'inner krylov solver' wraps around a split.

 Questions? Contact Alexey Voronin
 ************************************************************************/

#ifndef MRHYDE_BLOCK_PREC_INNER_KRYLOV_HPP
#define MRHYDE_BLOCK_PREC_INNER_KRYLOV_HPP

#include "block_prec/BlockTypes.hpp"

#include <BelosThyraAdapter.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_FancyOStream.hpp>
#include <Teuchos_TimeMonitor.hpp>
#include <Teuchos_oblackholestream.hpp>
#include <Thyra_LinearOpWithSolveBase.hpp>
#include <Thyra_MultiVectorStdOps.hpp>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <map>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace MrHyDE {
namespace block_prec {

// Inner-solve counts of one context's wrapped splits, for the current outer solve and sweep.
struct InnerKrylovLog {
  struct Tally {
    int solves = 0;
    long iters = 0;
    int max = 0;
    int unconverged = 0;

    void add(const int n, const bool converged) {
      ++solves;
      iters += n;
      max = std::max(max, n);
      if (!converged) ++unconverged;
    }
    double mean() const { return solves > 0 ? static_cast<double>(iters) / solves : 0.0; }
  };

  struct Split {
    std::string name;
    int cap = 0;          // inner krylov max iters
    Tally solve, sweep;
  };

  std::map<size_t, Split> splits;   // wrapped splits only, by split index
  int sweep_kind = 0;               // 0 forward, 1 adjoint
  int sweeps[2] = {0, 0};
  int solve_index = 0;              // outer solves so far in this sweep
  std::map<std::string, Teuchos::RCP<Teuchos::FancyOStream> > history_files;

  void registerSplit(const size_t r, const std::string & name, const int cap) {
    splits[r].name = name;
    splits[r].cap = cap;
  }

  void beginSweep(const bool adjoint) {
    sweep_kind = adjoint ? 1 : 0;
    ++sweeps[sweep_kind];
    solve_index = 0;
    for (auto & entry : splits) entry.second.sweep = Tally();
  }

  void beginSolve() {
    ++solve_index;
    for (auto & entry : splits) entry.second.solve = Tally();
  }

  void record(const size_t r, const int iters, const bool converged) {
    Split & s = splits.at(r);
    s.solve.add(iters, converged);
    s.sweep.add(iters, converged);
  }

  std::string sweepLabel() const {
    return std::string(sweep_kind == 1 ? "adjoint" : "forward") + " sweep "
           + std::to_string(sweeps[sweep_kind]);
  }

  void printHistoryHeader(std::ostream & os, const size_t r) const {
    const Split & s = splits.at(r);
    os << "[InnerKrylov] " << sweepLabel() << ", solve " << solve_index << ", split " << s.name
       << ", inner solve " << s.solve.solves + 1 << std::endl;
  }

  void printSolve(std::ostream & os, const int outerIters) const {
    if (splits.empty()) return;
    std::ostringstream line;
    line << std::fixed << std::setprecision(2)
         << "[InnerKrylov] " << sweepLabel() << ", solve " << solve_index << ": outer " << outerIters;
    for (const auto & entry : splits) {
      const Tally & t = entry.second.solve;
      line << " | " << entry.second.name << " " << t.solves << " solves";
      if (t.solves > 0) line << ", " << t.mean() << " its/solve, max " << t.max;
      if (t.unconverged > 0) line << ", " << t.unconverged << " unconverged";
    }
    os << line.str() << std::endl;
  }

  void printSweep(std::ostream & os) const {
    if (splits.empty() || solve_index == 0) return;
    static const char * head[] = {"solves", "its/solve", "max", "unconverged", "cap"};
    static const int w[] = {8, 12, 8, 13, 8};
    size_t name_width = std::string("split").size();
    for (const auto & entry : splits) name_width = std::max(name_width, entry.second.name.size());
    const int nw = static_cast<int>(name_width) + 2;
    std::ostringstream out;
    out << "[InnerKrylov] " << sweepLabel() << ": " << solve_index << " solves\n  "
        << std::left << std::setw(nw) << "split" << std::right;
    for (int c = 0; c < 5; ++c) out << std::setw(w[c]) << head[c];
    out << "\n" << std::fixed << std::setprecision(2);
    for (const auto & entry : splits) {
      const Tally & t = entry.second.sweep;
      out << "  " << std::left << std::setw(nw) << entry.second.name << std::right
          << std::setw(w[0]) << t.solves << std::setw(w[1]) << t.mean() << std::setw(w[2]) << t.max
          << std::setw(w[3]) << t.unconverged << std::setw(w[4]) << entry.second.cap << "\n";
    }
    os << out.str() << std::flush;
  }

  // One stream per file for the whole run, written on rank 0. Thyra's own 'Output File'
  // reopens, and so truncates, the file on every preconditioner rebuild.
  Teuchos::RCP<Teuchos::FancyOStream> history(const std::string & file, const Teuchos::Comm<int> & comm) {
    Teuchos::RCP<Teuchos::FancyOStream> & os = history_files[file];
    if (!os.is_null()) return os;
    int opened = 1;
    if (comm.getRank() == 0) {
      Teuchos::RCP<std::ofstream> f = Teuchos::rcp(new std::ofstream(file.c_str()));
      opened = f->good() ? 1 : 0;
      os = Teuchos::fancyOStream(Teuchos::rcp_implicit_cast<std::ostream>(f));
    }
    else {
      os = Teuchos::fancyOStream(Teuchos::rcp(new Teuchos::oblackholestream()));
    }
    int openedAll = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, opened, Teuchos::outArg(openedAll));
    TEUCHOS_TEST_FOR_EXCEPTION(openedAll == 0, std::runtime_error,
      "inner krylov history file: cannot open '" << file << "' for writing.");
    return os;
  }
};

// Belos's Block CG on one right-hand side (BelosCGIter.hpp) through the same Thyra calls in the same order, so its
// iterates are Belos's bit for bit, without the preconditioner apply that Belos makes after the last iterate.
class InnerCG {
public:
  using MV = Thyra::MultiVectorBase<ScalarT>;
  using OP = Thyra::LinearOpBase<ScalarT>;

  InnerCG(const Teuchos::RCP<const OP> & A, const Teuchos::RCP<const OP> & M, const double tol,
          const int maxIters, const std::string & timerLabel)
    : A_(A), M_(M), tol_(tol), max_iters_(maxIters),
      op_timer_(Teuchos::TimeMonitor::getNewCounter(timerLabel + ": Operation Op*x")),
      prec_timer_(Teuchos::TimeMonitor::getNewCounter(timerLabel + ": Operation Prec*x")) {}

  const OP & op() const { return *A_; }

  // X starts at zero; returns the iteration count and whether the residual test passed.
  std::pair<int, bool> solve(const MV & B, MV & X) const {
    using MVT = Belos::MultiVecTraits<ScalarT, MV>;
    using OPT = Belos::OperatorTraits<ScalarT, MV, OP>;
    TEUCHOS_TEST_FOR_EXCEPTION(MVT::GetNumberVecs(B) != 1, std::runtime_error,
      "inner krylov native: one right-hand side per solve, got " << MVT::GetNumberVecs(B) << ".");
    // Kept across applies: on a GPU each allocation and free synchronizes the device
    if (R_.is_null() || !R_->range()->isCompatible(*B.range())) {
      R_ = MVT::Clone(B, 1);
      Z_ = MVT::Clone(B, 1);
      P_ = MVT::Clone(B, 1);
      AP_ = MVT::Clone(B, 1);
    }
    const ScalarT one = 1.0;
    std::vector<ScalarT> rz(1), pAp(1), res(1), scale(1);
    // Belos's initial residual B - A*0 is B bit for bit
    MVT::Assign(B, *R_);
    MVT::MvNorm(*R_, scale);
    res = scale;
    precondition(*R_, *Z_);
    MVT::Assign(*Z_, *P_);
    MVT::MvDot(*R_, *Z_, rz);
    int iter = 0;
    while (true) {
      // Belos's implicit residual test, scaled by the initial residual's norm
      const ScalarT test = scale[0] != 0.0 ? res[0] / scale[0] : res[0];
      if (test <= tol_) return std::make_pair(iter, true);
      if (!(test > tol_)) {
        // A NaN: Belos zeroes the solution and reports no convergence
        MVT::MvInit(X, 0.0);
        return std::make_pair(iter, false);
      }
      if (iter >= max_iters_) return std::make_pair(iter, false);
      if (iter > 0) {
        // Belos makes these at the end of every iteration, the last one included
        const ScalarT rz_old = rz[0];
        precondition(*R_, *Z_);
        MVT::MvDot(*R_, *Z_, rz);
        MVT::MvAddMv(one, *Z_, rz[0] / rz_old, *P_, *P_);
      }
      ++iter;
      {
        Teuchos::TimeMonitor timer(*op_timer_);
        OPT::Apply(*A_, *P_, *AP_);
      }
      MVT::MvDot(*P_, *AP_, pAp);
      const ScalarT alpha = rz[0] / pAp[0];
      TEUCHOS_TEST_FOR_EXCEPTION(alpha <= 0.0, std::runtime_error,
        "inner krylov native: non-positive p^T A p at iteration " << iter
        << "; CG needs a symmetric positive definite split and preconditioner.");
      MVT::MvAddMv(one, X, alpha, *P_, X);
      MVT::MvAddMv(one, *R_, -alpha, *AP_, *R_);
      MVT::MvNorm(*R_, res);
    }
  }

private:
  void precondition(const MV & x, MV & y) const {
    Teuchos::TimeMonitor timer(*prec_timer_);
    Belos::OperatorTraits<ScalarT, MV, OP>::Apply(*M_, x, y);
  }

  Teuchos::RCP<const OP> A_, M_;
  double tol_;
  int max_iters_;
  Teuchos::RCP<Teuchos::Time> op_timer_, prec_timer_;
  mutable Teuchos::RCP<MV> R_, Z_, P_, AP_;
};

// Applies inv(op(lows)) as Thyra::DefaultInverseLinearOp does, but keeps the Belos iteration
// count that Thyra drops; with an InnerCG instead of lows, the solve is MrHyDE's.
class InnerKrylovOp : public Thyra::LinearOpBase<ScalarT> {
public:
  InnerKrylovOp(const Teuchos::RCP<const Thyra::LinearOpWithSolveBase<ScalarT> > & lows,
                const Teuchos::RCP<InnerKrylovLog> & log, const size_t split,
                const Teuchos::RCP<Teuchos::FancyOStream> & history)
    : lows_(lows), log_(log), split_(split), history_(history) {}

  InnerKrylovOp(const Teuchos::RCP<const InnerCG> & cg, const Teuchos::RCP<InnerKrylovLog> & log, const size_t split)
    : cg_(cg), log_(log), split_(split) {}

  Teuchos::RCP<const Thyra::VectorSpaceBase<ScalarT> > range() const override {
    return cg_.is_null() ? lows_->range() : cg_->op().range();
  }
  Teuchos::RCP<const Thyra::VectorSpaceBase<ScalarT> > domain() const override {
    return cg_.is_null() ? lows_->domain() : cg_->op().domain();
  }

protected:
  bool opSupportedImpl(Thyra::EOpTransp M_trans) const override {
    // Belos's Thyra solve supports the forward solve only, and so does the CG that follows it
    return cg_.is_null() ? Thyra::solveSupports(*lows_, M_trans) : Thyra::real_trans(M_trans) == Thyra::NOTRANS;
  }

  void applyImpl(const Thyra::EOpTransp M_trans, const Thyra::MultiVectorBase<ScalarT> & X,
                 const Teuchos::Ptr<Thyra::MultiVectorBase<ScalarT> > & Y,
                 const ScalarT alpha, const ScalarT beta) const override {
    Teuchos::RCP<Thyra::MultiVectorBase<ScalarT> > T;
    if (beta == 0.0) {
      T = Teuchos::rcpFromPtr(Y);
    }
    else {
      // Kept across applies: on a GPU each allocation and free synchronizes the device
      if (T_.is_null() || !T_->range()->isCompatible(*Y->range()) || T_->domain()->dim() != Y->domain()->dim()) {
        T_ = Thyra::createMembers(Y->range(), Y->domain()->dim());
      }
      T = T_;
      Thyra::scale(beta, Y);
    }
    Thyra::assign(T.ptr(), 0.0);
    if (!cg_.is_null()) {
      const std::pair<int, bool> done = cg_->solve(X, *T);
      log_->record(split_, done.first, done.second);
    }
    else {
      if (!history_.is_null()) log_->printHistoryHeader(*history_, split_);
      const Thyra::SolveStatus<ScalarT> status = Thyra::solve<ScalarT>(*lows_, M_trans, X, T.ptr());
      log_->record(split_, status.extraParameters.is_null()
                     ? 0 : status.extraParameters->get<int>("Belos/Iteration Count", 0),
                   status.solveStatus == Thyra::SOLVE_STATUS_CONVERGED);
    }
    if (beta == 0.0) {
      Thyra::scale(alpha, Y);
    }
    else {
      Thyra::update(alpha, *T, Y);
    }
  }

private:
  Teuchos::RCP<const Thyra::LinearOpWithSolveBase<ScalarT> > lows_;
  Teuchos::RCP<const InnerCG> cg_;
  Teuchos::RCP<InnerKrylovLog> log_;
  size_t split_;
  Teuchos::RCP<Teuchos::FancyOStream> history_;
  mutable Teuchos::RCP<Thyra::MultiVectorBase<ScalarT> > T_;
};

} // namespace block_prec
} // namespace MrHyDE

#endif
