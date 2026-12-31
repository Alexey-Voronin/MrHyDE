/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov) 
************************************************************************/

#include "maxwell.hpp"
using namespace MrHyDE;

template<class EvalT>
maxwell<EvalT>::maxwell(Teuchos::ParameterList & settings, const int & dimension_)
: PhysicsBase<EvalT>(settings, dimension_)
{
  
  label = "maxwell";
  
  spaceDim = dimension_;
  include_Beqn = false;
  include_Eeqn = false;
    
  if (settings.isParameter("active variables")) {
    string active = settings.get<string>("active variables");
    std::size_t foundE = active.find("E");
    if (foundE!=std::string::npos) {
      include_Eeqn = true;
    }
    std::size_t foundB = active.find("B");
    if (foundB!=std::string::npos) {
      include_Beqn = true;
    }
  }
  else {
    include_Beqn = true;
    include_Eeqn = true;
  }
  
  if (include_Eeqn) {
    myvars.push_back("E");
    mybasistypes.push_back("HCURL");
  }
  if (include_Beqn) {
    myvars.push_back("B");
    if (spaceDim == 2) {
      mybasistypes.push_back("HVOL");
    }
    else if (spaceDim == 3) {
      mybasistypes.push_back("HDIV");
    }
  }
    
  useLeapFrog = settings.get<bool>("use leap frog",false);
}

// ========================================================================================
// ========================================================================================

template<class EvalT>
void maxwell<EvalT>::defineFunctions(Teuchos::ParameterList & fs,
                              Teuchos::RCP<FunctionManager<EvalT> > & functionManager_) {
  
  functionManager = functionManager_;
  
  functionManager->addFunction("current x",fs.get<string>("current x","0.0"),"ip");
  functionManager->addFunction("current y",fs.get<string>("current y","0.0"),"ip");
  functionManager->addFunction("current z",fs.get<string>("current z","0.0"),"ip");
  functionManager->addFunction("mu",fs.get<string>("permeability","1.0"),"ip");
  functionManager->addFunction("refractive index",fs.get<string>("refractive index","1.0"),"ip");
  functionManager->addFunction("epsilon",fs.get<string>("permittivity","1.0"),"ip");
  functionManager->addFunction("sigma",fs.get<string>("conductivity","0.0"),"ip");
  functionManager->addFunction("mu",fs.get<string>("permeability","1.0"),"side ip");
  functionManager->addFunction("epsilon",fs.get<string>("permittivity","1.0"),"side ip");
  functionManager->addFunction("refractive index",fs.get<string>("refractive index","1.0"),"side ip");
  
}

// ========================================================================================
// ========================================================================================

template<class EvalT>
void maxwell<EvalT>::volumeResidual() {
  
  Teuchos::TimeMonitor resideval(*volumeResidualFill);
  
  int stage = wkset->current_stage;
  
  if (include_Beqn) {
    int B_basis = wkset->usebasis[Bnum];
    
    if (spaceDim == 2) {
      // (dB/dt + curl E,V) = 0
      
      auto basis = wkset->basis[B_basis];
      auto dB_dt = wkset->getSolutionField("B_t");
      
      auto off = subview(wkset->offsets, Bnum, ALL());
      auto wts = wkset->wts;
      auto res = wkset->res;
      
      if (useLeapFrog) {
        if (stage == 0) {
          auto curlE = wkset->getSolutionField("curl(E)");
          parallel_for("Maxwells B volume resid",
                       RangePolicy<AssemblyExec>(0,wkset->numElem),
                       MRHYDE_LAMBDA (const int elem ) {
            for (size_type pt=0; pt<basis.extent(2); pt++ ) {
              EvalT f0 = (dB_dt(elem,pt) + curlE(elem,pt))*wts(elem,pt);
              for (size_type dof=0; dof<basis.extent(1); dof++ ) {
                res(elem,off(dof)) += f0*basis(elem,dof,pt,0);
              }
            }
          });
        }
        else {
          parallel_for("Maxwells B volume resid",
                       RangePolicy<AssemblyExec>(0,wkset->numElem),
                       MRHYDE_LAMBDA (const int elem ) {
            for (size_type pt=0; pt<basis.extent(2); pt++ ) {
              EvalT f0 = dB_dt(elem,pt)*wts(elem,pt);
              for (size_type dof=0; dof<basis.extent(1); dof++ ) {
                res(elem,off(dof)) += f0*basis(elem,dof,pt,0);
              }
            }
          });
        }
      }
      else {
        
        auto curlE = wkset->getSolutionField("curl(E)");
        parallel_for("Maxwells B volume resid",
                     RangePolicy<AssemblyExec>(0,wkset->numElem),
                     MRHYDE_LAMBDA (const int elem ) {
          for (size_type pt=0; pt<basis.extent(2); pt++ ) {
            EvalT f0 = (dB_dt(elem,pt) + curlE(elem,pt))*wts(elem,pt);
            for (size_type dof=0; dof<basis.extent(1); dof++ ) {
              res(elem,off(dof)) += f0*basis(elem,dof,pt,0);
            }
          }
        });
        
      }
    }
    else if (spaceDim == 3) {
      
      // (dB/dt + curl E,V) = 0
      
      auto off = subview(wkset->offsets, Bnum, ALL());
      auto wts = wkset->wts;
      auto res = wkset->res;
      auto basis = wkset->basis[B_basis];
      auto dBx_dt = wkset->getSolutionField("B_t[x]");
      auto dBy_dt = wkset->getSolutionField("B_t[y]");
      auto dBz_dt = wkset->getSolutionField("B_t[z]");
      
      if (useLeapFrog) {
        if (stage == 0) {
          auto curlE_x = wkset->getSolutionField("curl(E)[x]");
          auto curlE_y = wkset->getSolutionField("curl(E)[y]");
          auto curlE_z = wkset->getSolutionField("curl(E)[z]");
          
          parallel_for("Maxwells B volume resid",
                       RangePolicy<AssemblyExec>(0,wkset->numElem),
                       MRHYDE_LAMBDA (const int elem ) {
            for (size_type pt=0; pt<basis.extent(2); pt++ ) {
              EvalT f0 = (dBx_dt(elem,pt) + curlE_x(elem,pt))*wts(elem,pt);
              EvalT f1 = (dBy_dt(elem,pt) + curlE_y(elem,pt))*wts(elem,pt);
              EvalT f2 = (dBz_dt(elem,pt) + curlE_z(elem,pt))*wts(elem,pt);
              for (size_type dof=0; dof<basis.extent(1); dof++ ) {
                res(elem,off(dof)) += f0*basis(elem,dof,pt,0);
                res(elem,off(dof)) += f1*basis(elem,dof,pt,1);
                res(elem,off(dof)) += f2*basis(elem,dof,pt,2);
              }
            }
          });
        }
        else {
          
          parallel_for("Maxwells B volume resid",
                       RangePolicy<AssemblyExec>(0,wkset->numElem),
                       MRHYDE_LAMBDA (const int elem ) {
            for (size_type pt=0; pt<basis.extent(2); pt++ ) {
              EvalT f0 = dBx_dt(elem,pt)*wts(elem,pt);
              EvalT f1 = dBy_dt(elem,pt)*wts(elem,pt);
              EvalT f2 = dBz_dt(elem,pt)*wts(elem,pt);
              for (size_type dof=0; dof<basis.extent(1); dof++ ) {
                res(elem,off(dof)) += f0*basis(elem,dof,pt,0);
                res(elem,off(dof)) += f1*basis(elem,dof,pt,1);
                res(elem,off(dof)) += f2*basis(elem,dof,pt,2);
              }
            }
          });
          
        }
      }
      else {
        auto curlE_x = wkset->getSolutionField("curl(E)[x]");
        auto curlE_y = wkset->getSolutionField("curl(E)[y]");
        auto curlE_z = wkset->getSolutionField("curl(E)[z]");
        
        parallel_for("Maxwells B volume resid",
                     RangePolicy<AssemblyExec>(0,wkset->numElem),
                     MRHYDE_LAMBDA (const int elem ) {
          for (size_type pt=0; pt<basis.extent(2); pt++ ) {
            EvalT f0 = (dBx_dt(elem,pt) + curlE_x(elem,pt))*wts(elem,pt);
            EvalT f1 = (dBy_dt(elem,pt) + curlE_y(elem,pt))*wts(elem,pt);
            EvalT f2 = (dBz_dt(elem,pt) + curlE_z(elem,pt))*wts(elem,pt);
            for (size_type dof=0; dof<basis.extent(1); dof++ ) {
              res(elem,off(dof)) += f0*basis(elem,dof,pt,0);
              res(elem,off(dof)) += f1*basis(elem,dof,pt,1);
              res(elem,off(dof)) += f2*basis(elem,dof,pt,2);
            }
          }
        });
        
      }
    }
  }
  
  if (include_Eeqn) {
    // (eps*dE/dt,V) - (1/mu B, curl V) + (sigma E,V) = -(current,V)
    // Rewritten as: (eps*dEdt + sigma E + current, V) - (1/mu B, curl V) = 0
    
    int E_basis = wkset->usebasis[Enum];
    
    Vista<EvalT> mu, epsilon, sigma, rindex;
    Vista<EvalT> current_x, current_y, current_z;
    
    {
      Teuchos::TimeMonitor funceval(*volumeResidualFunc);
      current_x = functionManager->evaluate("current x","ip");
      current_y = functionManager->evaluate("current y","ip");
      if (spaceDim > 2) {
        current_z = functionManager->evaluate("current z","ip");
      }
      mu = functionManager->evaluate("mu","ip");
      epsilon = functionManager->evaluate("epsilon","ip");
      rindex = functionManager->evaluate("refractive index","ip");
      sigma = functionManager->evaluate("sigma","ip");
    }
    
    if (spaceDim == 2) {
      if (!useLeapFrog || stage == 1) {
        auto basis = wkset->basis[E_basis];
        auto basis_curl = wkset->basis_curl[E_basis];
        
        auto dEx_dt = wkset->getSolutionField("E_t[x]");
        auto dEy_dt = wkset->getSolutionField("E_t[y]");
        auto B = wkset->getSolutionField("B");
        auto Ex = wkset->getSolutionField("E[x]");
        auto Ey = wkset->getSolutionField("E[y]");
        auto off = subview(wkset->offsets, Enum, ALL());
        auto wts = wkset->wts;
        auto res = wkset->res;
        
        parallel_for("Maxwells E volume resid",
                     RangePolicy<AssemblyExec>(0,wkset->numElem),
                     MRHYDE_LAMBDA (const int elem ) {
          for (size_type pt=0; pt<basis.extent(2); pt++ ) {
            EvalT f0 = (epsilon(elem,pt)*rindex(elem,pt)*rindex(elem,pt)*dEx_dt(elem,pt) + (sigma(elem,pt)*Ex(elem,pt) + current_x(elem,pt)))*wts(elem,pt);
            EvalT f1 = (epsilon(elem,pt)*rindex(elem,pt)*rindex(elem,pt)*dEy_dt(elem,pt) + (sigma(elem,pt)*Ey(elem,pt) + current_y(elem,pt)))*wts(elem,pt);
            EvalT c0 = -1.0/mu(elem,pt)*B(elem,pt)*wts(elem,pt);
            for (size_type dof=0; dof<basis.extent(1); dof++ ) {
              res(elem,off(dof)) += f0*basis(elem,dof,pt,0) + c0*basis_curl(elem,dof,pt,0) + f1*basis(elem,dof,pt,1);
            }
          }
        });
      }
    }
    else if (spaceDim == 3) {
      
      if (!useLeapFrog || stage == 1) {
        auto basis = wkset->basis[E_basis];
        auto basis_curl = wkset->basis_curl[E_basis];
        auto off = subview(wkset->offsets, Enum, ALL());
        auto wts = wkset->wts;
        auto res = wkset->res;
        
        // Fused path: E, dE/dt and B are summed at each point inside the residual kernel, in the order
        // evaluateSolutionField uses, so 9 field kernels and their point arrays drop out
        View_EvalT2 uE, uEt, uB;
        CompressedView<View_Sc4> bE, bEt, bB;
        bool fused = true;
        const string xyz[3] = {"[x]", "[y]", "[z]"};
        for (int d=0; d<3; ++d) {
          View_EvalT2 u0, u1, u2;
          CompressedView<View_Sc4> b0, b1, b2;
          int c0 = -1, c1 = -1, c2 = -1;
          fused = fused && wkset->getVolumeFieldSource("E"+xyz[d], u0, b0, c0) &&
                  wkset->getVolumeFieldSource("E_t"+xyz[d], u1, b1, c1) &&
                  wkset->getVolumeFieldSource("B"+xyz[d], u2, b2, c2) && c0 == d && c1 == d && c2 == d;
          if (fused && d == 0) {
            uE = u0; uEt = u1; uB = u2; bE = b0; bEt = b1; bB = b2;
          }
          fused = fused && u0.data() == uE.data() && u1.data() == uEt.data() && u2.data() == uB.data();
        }
        
        bool fused_fast = false;
        // GPU only: CPU builds keep the general kernel below, since a compiler may contract a restructured kernel's sums differently
        if constexpr (std::is_same<EvalT,ScalarT>::value && !on_host<AssemblyMem>) {
          bool order1 = bE.extent(1) == 12 && bEt.extent(1) == 12 && bB.extent(1) == 6 &&
                        basis.extent(1) == 12 && basis.extent(2) == 8;
          // Raw database tables with the key read once per element: the compressed accessors reload the key at every access
          const bool hk = basis.getHaveKey();
          bool onekey = bE.getHaveKey() == hk && bEt.getHaveKey() == hk && bB.getHaveKey() == hk &&
                        basis_curl.getHaveKey() == hk && wts.getHaveKey() == hk;
          if (hk) {
            auto kd = basis.getKey().data();
            onekey = onekey && bE.getKey().data() == kd && bEt.getKey().data() == kd && bB.getKey().data() == kd &&
                     basis_curl.getKey().data() == kd && wts.getKey().data() == kd;
          }
          if (fused && onekey) {
            auto key = basis.getKey();
            auto tE = bE.getView();
            auto tEt = bEt.getView();
            auto tB = bB.getView();
            auto tbasis = basis.getView();
            auto tcurl = basis_curl.getView();
            auto twts = wts.getView();
            if (order1) {
              const DirectScatter ds = wkset->direct_scatter;
              // Order-1 hexes at 8 points: the kernel below with its values and 12 residual entries held locally, same sums in the same order
              parallel_for("Maxwells E volume resid fused p1",
                           RangePolicy<AssemblyExec>(0,wkset->numElem),
                           MRHYDE_LAMBDA (const int elem ) {
                const int k = hk ? key(elem) : elem;
                EvalT ue[12], uet[12], ub[6], r[12];
                for (int dof=0; dof<12; dof++ ) {
                  ue[dof] = uE(elem,dof);
                  uet[dof] = uEt(elem,dof);
                  r[dof] = res(elem,off(dof));
                }
                for (int dof=0; dof<6; dof++ ) {
                  ub[dof] = uB(elem,dof);
                }
                for (int pt=0; pt<8; pt++ ) {
                  EvalT Ex = ue[0]*tE(k,0,pt,0), Ey = ue[0]*tE(k,0,pt,1), Ez = ue[0]*tE(k,0,pt,2);
                  for (int dof=1; dof<12; dof++ ) {
                    Ex += ue[dof]*tE(k,dof,pt,0);
                    Ey += ue[dof]*tE(k,dof,pt,1);
                    Ez += ue[dof]*tE(k,dof,pt,2);
                  }
                  EvalT dEx_dt = uet[0]*tEt(k,0,pt,0), dEy_dt = uet[0]*tEt(k,0,pt,1), dEz_dt = uet[0]*tEt(k,0,pt,2);
                  for (int dof=1; dof<12; dof++ ) {
                    dEx_dt += uet[dof]*tEt(k,dof,pt,0);
                    dEy_dt += uet[dof]*tEt(k,dof,pt,1);
                    dEz_dt += uet[dof]*tEt(k,dof,pt,2);
                  }
                  EvalT Bx = ub[0]*tB(k,0,pt,0), By = ub[0]*tB(k,0,pt,1), Bz = ub[0]*tB(k,0,pt,2);
                  for (int dof=1; dof<6; dof++ ) {
                    Bx += ub[dof]*tB(k,dof,pt,0);
                    By += ub[dof]*tB(k,dof,pt,1);
                    Bz += ub[dof]*tB(k,dof,pt,2);
                  }
                  const EvalT w = twts(k,pt);
                  EvalT eps = epsilon(elem,pt);
                  EvalT f0 = (rindex(elem,pt)*rindex(elem,pt)*dEx_dt + 1.0/eps*(sigma(elem,pt)*Ex + current_x(elem,pt)))*w;
                  EvalT f1 = (rindex(elem,pt)*rindex(elem,pt)*dEy_dt + 1.0/eps*(sigma(elem,pt)*Ey + current_y(elem,pt)))*w;
                  EvalT f2 = (rindex(elem,pt)*rindex(elem,pt)*dEz_dt + 1.0/eps*(sigma(elem,pt)*Ez + current_z(elem,pt)))*w;

                  EvalT c0 = -1.0/mu(elem,pt)*1.0/eps*Bx*w;
                  EvalT c1 = -1.0/mu(elem,pt)*1.0/eps*By*w;
                  EvalT c2 = -1.0/mu(elem,pt)*1.0/eps*Bz*w;
                  for (int dof=0; dof<12; dof++ ) {
                    r[dof] += f0*tbasis(k,dof,pt,0) + c0*tcurl(k,dof,pt,0);
                    r[dof] += f1*tbasis(k,dof,pt,1) + c1*tcurl(k,dof,pt,1);
                    r[dof] += f2*tbasis(k,dof,pt,2) + c2*tcurl(k,dof,pt,2);
                  }
                }
                if (ds.allowed) {
                  for (int dof=0; dof<12; dof++ ) {
                    ds.add(elem, off(dof), r[dof]);
                  }
                }
                else {
                  for (int dof=0; dof<12; dof++ ) {
                    res(elem,off(dof)) = r[dof];
                  }
                }
              });
              fused_fast = true;
              wkset->direct_scatter.done = ds.allowed;
            }
            else {
              // Order 2 on affine hexes, from tensor data checked against these very tables: sum factorization
              const TensorHexData & th = wkset->tensor_hex;
              if (th.ok && tE.data() == th.tableE.data() && tEt.data() == th.tableE.data() && tbasis.data() == th.tableE.data() &&
                  tcurl.data() == th.tableCurlE.data() && tB.data() == th.tableB.data()) {
                fused_fast = this->volumeResidualETensor(uE, uEt, uB, twts, key, hk, res, off,
                                                         mu, epsilon, sigma, rindex, current_x, current_y, current_z);
              }
              // Other sizes run the team kernel
              if (!fused_fast) {
                fused_fast = this->volumeResidualETeam(uE, uEt, uB, tE, tEt, tB, tbasis, tcurl, twts, key, hk, res, off,
                                                       mu, epsilon, sigma, rindex, current_x, current_y, current_z);
              }
            }
          }
        }
        if (fused && !fused_fast) {
          parallel_for("Maxwells E volume resid fused",
                       RangePolicy<AssemblyExec>(0,wkset->numElem),
                       MRHYDE_LAMBDA (const int elem ) {
            for (size_type pt=0; pt<basis.extent(2); pt++ ) {
              EvalT Ex = uE(elem,0)*bE(elem,0,pt,0), Ey = uE(elem,0)*bE(elem,0,pt,1), Ez = uE(elem,0)*bE(elem,0,pt,2);
              for (size_type dof=1; dof<bE.extent(1); dof++ ) {
                Ex += uE(elem,dof)*bE(elem,dof,pt,0);
                Ey += uE(elem,dof)*bE(elem,dof,pt,1);
                Ez += uE(elem,dof)*bE(elem,dof,pt,2);
              }
              EvalT dEx_dt = uEt(elem,0)*bEt(elem,0,pt,0), dEy_dt = uEt(elem,0)*bEt(elem,0,pt,1), dEz_dt = uEt(elem,0)*bEt(elem,0,pt,2);
              for (size_type dof=1; dof<bEt.extent(1); dof++ ) {
                dEx_dt += uEt(elem,dof)*bEt(elem,dof,pt,0);
                dEy_dt += uEt(elem,dof)*bEt(elem,dof,pt,1);
                dEz_dt += uEt(elem,dof)*bEt(elem,dof,pt,2);
              }
              EvalT Bx = uB(elem,0)*bB(elem,0,pt,0), By = uB(elem,0)*bB(elem,0,pt,1), Bz = uB(elem,0)*bB(elem,0,pt,2);
              for (size_type dof=1; dof<bB.extent(1); dof++ ) {
                Bx += uB(elem,dof)*bB(elem,dof,pt,0);
                By += uB(elem,dof)*bB(elem,dof,pt,1);
                Bz += uB(elem,dof)*bB(elem,dof,pt,2);
              }
              EvalT eps = epsilon(elem,pt);
              EvalT f0 = (rindex(elem,pt)*rindex(elem,pt)*dEx_dt + 1.0/eps*(sigma(elem,pt)*Ex + current_x(elem,pt)))*wts(elem,pt);
              EvalT f1 = (rindex(elem,pt)*rindex(elem,pt)*dEy_dt + 1.0/eps*(sigma(elem,pt)*Ey + current_y(elem,pt)))*wts(elem,pt);
              EvalT f2 = (rindex(elem,pt)*rindex(elem,pt)*dEz_dt + 1.0/eps*(sigma(elem,pt)*Ez + current_z(elem,pt)))*wts(elem,pt);
              
              EvalT c0 = -1.0/mu(elem,pt)*1.0/eps*Bx*wts(elem,pt);
              EvalT c1 = -1.0/mu(elem,pt)*1.0/eps*By*wts(elem,pt);
              EvalT c2 = -1.0/mu(elem,pt)*1.0/eps*Bz*wts(elem,pt);
              for (size_type dof=0; dof<basis.extent(1); dof++ ) {
                res(elem,off(dof)) += f0*basis(elem,dof,pt,0) + c0*basis_curl(elem,dof,pt,0);
                res(elem,off(dof)) += f1*basis(elem,dof,pt,1) + c1*basis_curl(elem,dof,pt,1);
                res(elem,off(dof)) += f2*basis(elem,dof,pt,2) + c2*basis_curl(elem,dof,pt,2);
              }
            }
          });
        }
        else if (!fused) {
          auto dEx_dt = wkset->getSolutionField("E_t[x]");
          auto dEy_dt = wkset->getSolutionField("E_t[y]");
          auto dEz_dt = wkset->getSolutionField("E_t[z]");
          auto Bx = wkset->getSolutionField("B[x]");
          auto By = wkset->getSolutionField("B[y]");
          auto Bz = wkset->getSolutionField("B[z]");
          auto Ex = wkset->getSolutionField("E[x]");
          auto Ey = wkset->getSolutionField("E[y]");
          auto Ez = wkset->getSolutionField("E[z]");
      
          parallel_for("Maxwells E volume resid",
                       RangePolicy<AssemblyExec>(0,wkset->numElem),
                       MRHYDE_LAMBDA (const int elem ) {
            for (size_type pt=0; pt<basis.extent(2); pt++ ) {
              EvalT eps = epsilon(elem,pt);
              EvalT f0 = (rindex(elem,pt)*rindex(elem,pt)*dEx_dt(elem,pt) + 1.0/eps*(sigma(elem,pt)*Ex(elem,pt) + current_x(elem,pt)))*wts(elem,pt);
              EvalT f1 = (rindex(elem,pt)*rindex(elem,pt)*dEy_dt(elem,pt) + 1.0/eps*(sigma(elem,pt)*Ey(elem,pt) + current_y(elem,pt)))*wts(elem,pt);
              EvalT f2 = (rindex(elem,pt)*rindex(elem,pt)*dEz_dt(elem,pt) + 1.0/eps*(sigma(elem,pt)*Ez(elem,pt) + current_z(elem,pt)))*wts(elem,pt);
            
              EvalT c0 = -1.0/mu(elem,pt)*1.0/eps*Bx(elem,pt)*wts(elem,pt);
              EvalT c1 = -1.0/mu(elem,pt)*1.0/eps*By(elem,pt)*wts(elem,pt);
              EvalT c2 = -1.0/mu(elem,pt)*1.0/eps*Bz(elem,pt)*wts(elem,pt);
              for (size_type dof=0; dof<basis.extent(1); dof++ ) {
                res(elem,off(dof)) += f0*basis(elem,dof,pt,0) + c0*basis_curl(elem,dof,pt,0);
                res(elem,off(dof)) += f1*basis(elem,dof,pt,1) + c1*basis_curl(elem,dof,pt,1);
                res(elem,off(dof)) += f2*basis(elem,dof,pt,2) + c2*basis_curl(elem,dof,pt,2);
              }
            }
          });
        }
      }
    }
  }
}

// ========================================================================================
// ========================================================================================

template<class EvalT>
void maxwell<EvalT>::boundaryResidual() {
  
  int spaceDim = wkset->dimension;
  auto bcs = wkset->var_bcs;
  
  int cside = wkset->currentside;
  
  auto wts = wkset->wts_side;
  auto res = wkset->res;
  
  if (spaceDim == 2) {
    
    //double gamma = 0.0;
    if (bcs(Bnum,cside) == "Neumann") { // Really ABC
      // Computes -nxnxE in B equation
      View_Sc2 nx, ny;
      nx = wkset->getScalarField("n[x]");
      ny = wkset->getScalarField("n[y]");
      
      parallel_for("maxwell bndry resid ABC",
                   RangePolicy<AssemblyExec>(0,wkset->numElem),
                   MRHYDE_LAMBDA (const int elem ) {
    
      });
    }
    
  }
  else if (spaceDim == 3) {
    
    if (include_Eeqn && bcs(Enum,cside) == "Neumann") { // Really ABC
      // Contributes -<nxnxE,V> along boundary in E equation
    
      Vista<EvalT> mu, epsilon, rindex;
      View_Sc2 nx, ny, nz;
      nx = wkset->getScalarField("n[x]");
      ny = wkset->getScalarField("n[y]");
      nz = wkset->getScalarField("n[z]");
      auto Ex = wkset->getSolutionField("E[x]");
      auto Ey = wkset->getSolutionField("E[y]");
      auto Ez = wkset->getSolutionField("E[z]");
      {
        Teuchos::TimeMonitor funceval(*boundaryResidualFunc);
        mu = functionManager->evaluate("mu","side ip");
        epsilon = functionManager->evaluate("epsilon","side ip");
        rindex = functionManager->evaluate("refractive index","side ip");
      }
      
      auto off = subview(wkset->offsets, Enum, ALL());
      auto basis = wkset->basis_side[wkset->usebasis[Enum]];
      
      parallel_for("maxwell bndry resid ABC",
                   RangePolicy<AssemblyExec>(0,wkset->numElem),
                   MRHYDE_LAMBDA (const int elem ) {
    	
        for (size_type pt=0; pt<basis.extent(2); pt++ ) {
          EvalT kappa = rindex(elem,pt)/std::sqrt(epsilon(elem,pt)*mu(elem,pt));
          EvalT nce_x = ny(elem,pt)*Ez(elem,pt) - nz(elem,pt)*Ey(elem,pt);
          EvalT nce_y = nz(elem,pt)*Ex(elem,pt) - nx(elem,pt)*Ez(elem,pt);
          EvalT nce_z = nx(elem,pt)*Ey(elem,pt) - ny(elem,pt)*Ex(elem,pt);
          EvalT c0 = -kappa*(ny(elem,pt)*nce_z - nz(elem,pt)*nce_y)*wts(elem,pt);
          EvalT c1 = -kappa*(nz(elem,pt)*nce_x - nx(elem,pt)*nce_z)*wts(elem,pt);
          EvalT c2 = -kappa*(nx(elem,pt)*nce_y - ny(elem,pt)*nce_x)*wts(elem,pt);
          for (size_type dof=0; dof<basis.extent(1); dof++ ) {
            res(elem,off(dof)) += c0*basis(elem,dof,pt,0) + c1*basis(elem,dof,pt,1) + c2*basis(elem,dof,pt,2);
          }
        }
      });
      
      
      /*
      auto Bx = wkset->getSolutionField("B[x]");
      auto By = wkset->getSolutionField("B[y]");
      auto Bz = wkset->getSolutionField("B[z]");
      parallel_for("maxwell bndry resid ABC",
                   RangePolicy<AssemblyExec>(0,wkset->numElem),
                   MRHYDE_LAMBDA (const int elem ) {
    
        for (size_type pt=0; pt<basis.extent(2); pt++ ) {
          
          EvalT nce_x = ny(elem,pt)*Bz(elem,pt) - nz(elem,pt)*By(elem,pt);
          EvalT nce_y = nz(elem,pt)*Bx(elem,pt) - nx(elem,pt)*Bz(elem,pt);
          EvalT nce_z = nx(elem,pt)*By(elem,pt) - ny(elem,pt)*Bx(elem,pt);
          EvalT c0 = nce_x*wts(elem,pt);
          EvalT c1 = nce_y*wts(elem,pt);
          EvalT c2 = nce_z*wts(elem,pt);
          for (size_type dof=0; dof<basis.extent(1); dof++ ) {
            res(elem,off(dof)) += c0*basis(elem,dof,pt,0) + c1*basis(elem,dof,pt,1) + c2*basis(elem,dof,pt,2);
          }
        }
      });
       */
       
    }
    
  }
  
}

// ========================================================================================
// ========================================================================================

template<class EvalT>
void maxwell<EvalT>::setWorkset(Teuchos::RCP<Workset<EvalT> > & wkset_) {
  
  wkset = wkset_;
  
  vector<string> varlist = wkset->varlist;
  
  for (size_t i=0; i<varlist.size(); i++) {
    if (varlist[i] == "E")
      Enum = i;
    if (varlist[i] == "B")
      Bnum = i;
    //if (varlist[i] == "E2")
    //  E2num = i;
    //if (varlist[i] == "B2")
    //  B2num = i;
  }
}


// ========================================================================================
// ========================================================================================

template<class EvalT>
template<class OffT>
bool maxwell<EvalT>::volumeResidualETeam(View_EvalT2 uE, View_EvalT2 uEt, View_EvalT2 uB,
                                         View_Sc4 tE, View_Sc4 tEt, View_Sc4 tB, View_Sc4 tbasis, View_Sc4 tcurl, View_Sc2 twts,
                                         Kokkos::View<LO*,AssemblyDevice> key, const bool hk, View_EvalT2 res, OffT off,
                                         Vista<EvalT> mu, Vista<EvalT> epsilon, Vista<EvalT> sigma, Vista<EvalT> rindex,
                                         Vista<EvalT> current_x, Vista<EvalT> current_y, Vista<EvalT> current_z) {
  
  typedef Kokkos::TeamPolicy<AssemblyExec> TeamPol;
  typedef typename TeamPol::member_type Member;
  typedef Kokkos::View<ScalarT***,Kokkos::LayoutRight,typename AssemblyExec::scratch_memory_space,Kokkos::MemoryTraits<Kokkos::Unmanaged> > Scratch;
  const int numElem = wkset->numElem;
  const int npts = tbasis.extent(2);
  const int nE = tbasis.extent(1);
  const int nEb = tE.extent(1);
  const int nEtb = tEt.extent(1);
  const int nBb = tB.extent(1);
  if (numElem == 0 || npts == 0 || nE == 0) {
    return false;
  }
  
  // Fewer elements per team when the point terms would not fit in 48 KB of scratch
  int ept = std::min(32, (int)TeamPol::vector_length_max());
  while (ept > 1 && Scratch::shmem_size(6, npts, ept) > 48*1024) {
    ept /= 2;
  }
  const size_t bytes = Scratch::shmem_size(6, npts, ept);
  const int nteams = (numElem + ept - 1)/ept;
  const DirectScatter ds = wkset->direct_scatter;
  
  // Team size divides the point and row counts when it can, so no thread idles in either phase
  const int g = std::gcd(npts, nE);
  int tsize = 1;
  for (int t=16; t>1; --t) {
    if (g % t == 0) {
      tsize = t;
      break;
    }
  }
  if (tsize < 4) {
    tsize = std::min(16, npts);
  }
  // Each thread keeps up to 8 residual rows in registers, so one read of a point term feeds all of them
  const int rpg = std::min(8, (nE + tsize - 1)/tsize);
  const int ngroups = (nE + rpg - 1)/rpg;
  const bool same = tE.data() == tEt.data() && nEb == nEtb;
  
  // One element per vector lane: threads form the point terms in scratch, then a group of residual rows each, same sums in the same order
  auto kernel = MRHYDE_LAMBDA (const Member & team ) {
    const int e0 = team.league_rank()*ept;
    Scratch pf(team.team_scratch(0), 6, npts, ept);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, npts), [&] (const int pt) {
      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, ept), [&] (const int e) {
        const int elem = e0 + e;
        if (elem < numElem) {
          const int k = hk ? key(elem) : elem;
          EvalT Ex = uE(elem,0)*tE(k,0,pt,0), Ey = uE(elem,0)*tE(k,0,pt,1), Ez = uE(elem,0)*tE(k,0,pt,2);
          EvalT dEx_dt = uEt(elem,0)*tEt(k,0,pt,0), dEy_dt = uEt(elem,0)*tEt(k,0,pt,1), dEz_dt = uEt(elem,0)*tEt(k,0,pt,2);
          if (same) {
            // E and dE/dt share one table, so each basis value is loaded once for both sums
            for (int dof=1; dof<nEb; dof++ ) {
              const ScalarT b0 = tE(k,dof,pt,0), b1 = tE(k,dof,pt,1), b2 = tE(k,dof,pt,2);
              Ex += uE(elem,dof)*b0;
              Ey += uE(elem,dof)*b1;
              Ez += uE(elem,dof)*b2;
              dEx_dt += uEt(elem,dof)*b0;
              dEy_dt += uEt(elem,dof)*b1;
              dEz_dt += uEt(elem,dof)*b2;
            }
          }
          else {
            for (int dof=1; dof<nEb; dof++ ) {
              Ex += uE(elem,dof)*tE(k,dof,pt,0);
              Ey += uE(elem,dof)*tE(k,dof,pt,1);
              Ez += uE(elem,dof)*tE(k,dof,pt,2);
            }
            for (int dof=1; dof<nEtb; dof++ ) {
              dEx_dt += uEt(elem,dof)*tEt(k,dof,pt,0);
              dEy_dt += uEt(elem,dof)*tEt(k,dof,pt,1);
              dEz_dt += uEt(elem,dof)*tEt(k,dof,pt,2);
            }
          }
          EvalT Bx = uB(elem,0)*tB(k,0,pt,0), By = uB(elem,0)*tB(k,0,pt,1), Bz = uB(elem,0)*tB(k,0,pt,2);
          for (int dof=1; dof<nBb; dof++ ) {
            Bx += uB(elem,dof)*tB(k,dof,pt,0);
            By += uB(elem,dof)*tB(k,dof,pt,1);
            Bz += uB(elem,dof)*tB(k,dof,pt,2);
          }
          const EvalT w = twts(k,pt);
          EvalT eps = epsilon(elem,pt);
          pf(0,pt,e) = (rindex(elem,pt)*rindex(elem,pt)*dEx_dt + 1.0/eps*(sigma(elem,pt)*Ex + current_x(elem,pt)))*w;
          pf(1,pt,e) = (rindex(elem,pt)*rindex(elem,pt)*dEy_dt + 1.0/eps*(sigma(elem,pt)*Ey + current_y(elem,pt)))*w;
          pf(2,pt,e) = (rindex(elem,pt)*rindex(elem,pt)*dEz_dt + 1.0/eps*(sigma(elem,pt)*Ez + current_z(elem,pt)))*w;
          pf(3,pt,e) = -1.0/mu(elem,pt)*1.0/eps*Bx*w;
          pf(4,pt,e) = -1.0/mu(elem,pt)*1.0/eps*By*w;
          pf(5,pt,e) = -1.0/mu(elem,pt)*1.0/eps*Bz*w;
        }
      });
    });
    team.team_barrier();
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ngroups), [&] (const int grp) {
      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, ept), [&] (const int e) {
        const int elem = e0 + e;
        if (elem < numElem) {
          const int k = hk ? key(elem) : elem;
          const int d0 = grp*rpg;
          EvalT r[8];
#pragma unroll
          for (int j=0; j<8; j++ ) {
            if (j < rpg && d0+j < nE) {
              r[j] = res(elem,off(d0+j));
            }
          }
          for (int pt=0; pt<npts; pt++ ) {
            const EvalT f0 = pf(0,pt,e), f1 = pf(1,pt,e), f2 = pf(2,pt,e);
            const EvalT c0 = pf(3,pt,e), c1 = pf(4,pt,e), c2 = pf(5,pt,e);
#pragma unroll
            for (int j=0; j<8; j++ ) {
              if (j < rpg && d0+j < nE) {
                const int dof = d0+j;
                r[j] += f0*tbasis(k,dof,pt,0) + c0*tcurl(k,dof,pt,0);
                r[j] += f1*tbasis(k,dof,pt,1) + c1*tcurl(k,dof,pt,1);
                r[j] += f2*tbasis(k,dof,pt,2) + c2*tcurl(k,dof,pt,2);
              }
            }
          }
#pragma unroll
          for (int j=0; j<8; j++ ) {
            if (j < rpg && d0+j < nE) {
              if (ds.allowed) {
                ds.add(elem, off(d0+j), r[j]);
              }
              else {
                res(elem,off(d0+j)) = r[j];
              }
            }
          }
        }
      });
    });
  };
  const int tmax = TeamPol(nteams, 1, ept).set_scratch_size(0, Kokkos::PerTeam(bytes)).team_size_max(kernel, Kokkos::ParallelForTag());
  if (tmax < 1) {
    return false;
  }
  auto policy = TeamPol(nteams, std::min(tsize, tmax), ept).set_scratch_size(0, Kokkos::PerTeam(bytes));
  parallel_for("Maxwells E volume resid team", policy, kernel);
  wkset->direct_scatter.done = ds.allowed;
  return true;
}

template<class EvalT>
template<class OffT>
bool maxwell<EvalT>::volumeResidualETensor(View_EvalT2 uE, View_EvalT2 uEt, View_EvalT2 uB, View_Sc2 twts,
                                           Kokkos::View<LO*,AssemblyDevice> key, const bool hk, View_EvalT2 res, OffT off,
                                           Vista<EvalT> mu, Vista<EvalT> epsilon, Vista<EvalT> sigma, Vista<EvalT> rindex,
                                           Vista<EvalT> current_x, Vista<EvalT> current_y, Vista<EvalT> current_z) {
  
  constexpr int NO = 2, NC = 3, NQ = 3, NP = 27, NE = 54, NB = 36;
  const TensorHexData & th = wkset->tensor_hex;
  auto L = th.line;
  auto D = th.dline;
  auto O = th.bubble;
  auto srcE = th.srcE;
  auto srcB = th.srcB;
  auto sgnE = th.sgnE;
  auto sgnB = th.sgnB;
  auto Ji = th.jinv;
  auto Jd = th.jdj;
  const int numElem = wkset->numElem;
  if (numElem == 0 || twts.extent(1) != (size_t)NP) {
    return false;
  }
  const DirectScatter ds = wkset->direct_scatter;
  
  // One thread per element: gather through the orientation, interpolate by 1D contractions, test with their transposes
  parallel_for("Maxwells E volume resid tensor",
               RangePolicy<AssemblyExec>(0,numElem),
               MRHYDE_LAMBDA (const int elem ) {
    const int k = hk ? key(elem) : elem;
    ScalarT l[NC][NQ], dl[NC][NQ], o[NO][NQ];
    for (int q=0; q<NQ; q++) {
      for (int a=0; a<NC; a++) {
        l[a][q] = L(a,q);
        dl[a][q] = D(a,q);
      }
      for (int a=0; a<NO; a++) {
        o[a][q] = O(a,q);
      }
    }
    EvalT ue[NE], uet[NE], ub[NB];
    for (int s=0; s<NE; s++) {
      ue[s] = sgnE(k,s)*uE(elem,srcE(k,s));
      uet[s] = sgnE(k,s)*uEt(elem,srcE(k,s));
    }
    for (int s=0; s<NB; s++) {
      ub[s] = sgnB(k,s)*uB(elem,srcB(k,s));
    }
    
    // F(q1,q2,q3) = sum over (i,j,kk) of u(i + nx(j + ny kk)) ax(i,q1) ay(j,q2) az(kk,q3), z first
    auto interp = [&](const EvalT * u, const int nx, const int ny, const int nz,
                      const ScalarT (*ax)[NQ], const ScalarT (*ay)[NQ], const ScalarT (*az)[NQ], EvalT * F) {
      EvalT t1[NC][NC][NQ], t2[NC][NQ][NQ];
      for (int i=0; i<nx; i++) {
        for (int j=0; j<ny; j++) {
          for (int q3=0; q3<NQ; q3++) {
            EvalT v = 0.0;
            for (int kk=0; kk<nz; kk++) {
              v += u[i + nx*(j + ny*kk)]*az[kk][q3];
            }
            t1[i][j][q3] = v;
          }
        }
      }
      for (int i=0; i<nx; i++) {
        for (int q2=0; q2<NQ; q2++) {
          for (int q3=0; q3<NQ; q3++) {
            EvalT v = 0.0;
            for (int j=0; j<ny; j++) {
              v += t1[i][j][q3]*ay[j][q2];
            }
            t2[i][q2][q3] = v;
          }
        }
      }
      for (int q3=0; q3<NQ; q3++) {
        for (int q2=0; q2<NQ; q2++) {
          for (int q1=0; q1<NQ; q1++) {
            EvalT v = 0.0;
            for (int i=0; i<nx; i++) {
              v += t2[i][q2][q3]*ax[i][q1];
            }
            F[q1 + NQ*(q2 + NQ*q3)] = v;
          }
        }
      }
    };
    // r(i + nx(j + ny kk)) += sgn * sum over the points of F(q) ax(i,q1) ay(j,q2) az(kk,q3), x first
    auto test = [&](const EvalT * F, const ScalarT sgn, const int nx, const int ny, const int nz,
                    const ScalarT (*ax)[NQ], const ScalarT (*ay)[NQ], const ScalarT (*az)[NQ], EvalT * r) {
      EvalT s1[NC][NQ][NQ], s2[NC][NC][NQ];
      for (int i=0; i<nx; i++) {
        for (int q2=0; q2<NQ; q2++) {
          for (int q3=0; q3<NQ; q3++) {
            EvalT v = 0.0;
            for (int q1=0; q1<NQ; q1++) {
              v += F[q1 + NQ*(q2 + NQ*q3)]*ax[i][q1];
            }
            s1[i][q2][q3] = v;
          }
        }
      }
      for (int i=0; i<nx; i++) {
        for (int j=0; j<ny; j++) {
          for (int q3=0; q3<NQ; q3++) {
            EvalT v = 0.0;
            for (int q2=0; q2<NQ; q2++) {
              v += s1[i][q2][q3]*ay[j][q2];
            }
            s2[i][j][q3] = v;
          }
        }
      }
      for (int kk=0; kk<nz; kk++) {
        for (int j=0; j<ny; j++) {
          for (int i=0; i<nx; i++) {
            EvalT v = 0.0;
            for (int q3=0; q3<NQ; q3++) {
              v += s2[i][j][q3]*az[kk][q3];
            }
            r[i + nx*(j + ny*kk)] += sgn*v;
          }
        }
      }
    };
    
    // Reference E, dE/dt and B at the points; each family fills one component
    EvalT eh[3][NP], eth[3][NP], bh[3][NP];
    interp(ue, NO, NC, NC, o, l, l, eh[0]);
    interp(ue+18, NC, NO, NC, l, o, l, eh[1]);
    interp(ue+36, NC, NC, NO, l, l, o, eh[2]);
    interp(uet, NO, NC, NC, o, l, l, eth[0]);
    interp(uet+18, NC, NO, NC, l, o, l, eth[1]);
    interp(uet+36, NC, NC, NO, l, l, o, eth[2]);
    interp(ub, NC, NO, NO, l, o, o, bh[0]);
    interp(ub+12, NO, NC, NO, o, l, o, bh[1]);
    interp(ub+24, NO, NO, NC, o, o, l, bh[2]);
    
    // Point terms as in the team kernel, from E = J^{-T} Eh and B = (J/det J) Bh; then g = J^{-1} f and h = (J/det J)^T c
    for (int pt=0; pt<NP; pt++) {
      EvalT E[3], Et[3], B[3];
      for (int d=0; d<3; d++) {
        E[d] = Ji(k,0,d)*eh[0][pt] + Ji(k,1,d)*eh[1][pt] + Ji(k,2,d)*eh[2][pt];
        Et[d] = Ji(k,0,d)*eth[0][pt] + Ji(k,1,d)*eth[1][pt] + Ji(k,2,d)*eth[2][pt];
        B[d] = Jd(k,d,0)*bh[0][pt] + Jd(k,d,1)*bh[1][pt] + Jd(k,d,2)*bh[2][pt];
      }
      const EvalT w = twts(k,pt);
      EvalT eps = epsilon(elem,pt);
      EvalT f0 = (rindex(elem,pt)*rindex(elem,pt)*Et[0] + 1.0/eps*(sigma(elem,pt)*E[0] + current_x(elem,pt)))*w;
      EvalT f1 = (rindex(elem,pt)*rindex(elem,pt)*Et[1] + 1.0/eps*(sigma(elem,pt)*E[1] + current_y(elem,pt)))*w;
      EvalT f2 = (rindex(elem,pt)*rindex(elem,pt)*Et[2] + 1.0/eps*(sigma(elem,pt)*E[2] + current_z(elem,pt)))*w;
      EvalT c0 = -1.0/mu(elem,pt)*1.0/eps*B[0]*w;
      EvalT c1 = -1.0/mu(elem,pt)*1.0/eps*B[1]*w;
      EvalT c2 = -1.0/mu(elem,pt)*1.0/eps*B[2]*w;
      for (int m=0; m<3; m++) {
        eh[m][pt] = Ji(k,m,0)*f0 + Ji(k,m,1)*f1 + Ji(k,m,2)*f2;
        bh[m][pt] = Jd(k,0,m)*c0 + Jd(k,1,m)*c1 + Jd(k,2,m)*c2;
      }
    }
    
    // Test against the reference values and curls; eh now holds g and bh holds h
    EvalT rh[NE];
    for (int s=0; s<NE; s++) {
      rh[s] = 0.0;
    }
    test(eh[0], 1.0, NO, NC, NC, o, l, l, rh);
    test(bh[1], 1.0, NO, NC, NC, o, l, dl, rh);
    test(bh[2], -1.0, NO, NC, NC, o, dl, l, rh);
    test(eh[1], 1.0, NC, NO, NC, l, o, l, rh+18);
    test(bh[0], -1.0, NC, NO, NC, l, o, dl, rh+18);
    test(bh[2], 1.0, NC, NO, NC, dl, o, l, rh+18);
    test(eh[2], 1.0, NC, NC, NO, l, l, o, rh+36);
    test(bh[0], 1.0, NC, NC, NO, l, dl, o, rh+36);
    test(bh[1], -1.0, NC, NC, NO, dl, l, o, rh+36);
    if (ds.allowed) {
      // The row's value is what the scatter would add: the current entry (zero after the reset) plus this term
      for (int s=0; s<NE; s++) {
        const int row = off(srcE(k,s));
        ds.add(elem, row, res(elem,row) + sgnE(k,s)*rh[s]);
      }
    }
    else {
      for (int s=0; s<NE; s++) {
        res(elem,off(srcE(k,s))) += sgnE(k,s)*rh[s];
      }
    }
  });
  wkset->direct_scatter.done = ds.allowed;
  return true;
}

//////////////////////////////////////////////////////////////
// Explicit template instantiations
//////////////////////////////////////////////////////////////

template class MrHyDE::maxwell<ScalarT>;

#ifndef MrHyDE_NO_AD
// Custom AD type
template class MrHyDE::maxwell<AD>;

// Standard built-in types
template class MrHyDE::maxwell<AD2>;
template class MrHyDE::maxwell<AD4>;
template class MrHyDE::maxwell<AD8>;
template class MrHyDE::maxwell<AD16>;
template class MrHyDE::maxwell<AD18>;
template class MrHyDE::maxwell<AD24>;
template class MrHyDE::maxwell<AD32>;
#endif
