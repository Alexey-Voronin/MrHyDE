/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov) 
************************************************************************/

// ========================================================================================
// ========================================================================================
template<class Node>
void ParameterManager<Node>::updateParams(const vector_RCP & newparams) {
  const int index = have_dynamic_discretized ? dynamic_timeindex : 0;
  this->separateSlabs();
  this->toControl(*newparams, *control_params[index], false);
  param_slab_index = -1;
}
// ========================================================================================
// ========================================================================================

template<class Node>
void ParameterManager<Node>::updateParams(MrHyDE_OptVector & newparams) {
  
  Teuchos::TimeMonitor localtimer(*updatetimer);

  if (newparams.haveScalar()) {
    auto scalar_params = newparams.getParameter();
    
    for (size_t i=0; i<paramvals.size(); i++) {
      size_t pprog = 0;
      for (size_t k=0; k<paramvals[i].size(); k++) {
        if (paramtypes[k] == 1) {
          auto cparams = scalar_params[i];
          for (size_t j=0; j<paramvals[i][k].size(); j++) {
            if (Comm->getRank() == 0 && verbosity > 0) {
              cout << "Updated Params: " << paramvals[i][k][j] << " (old value)   " << (*cparams)[pprog] << " (new value)" << endl;
            }
            paramvals[i][k][j] = (*cparams)[pprog];
            pprog++;
          }
        }
      }
    }
    
  }
  
  if (newparams.haveField()) {
    auto disc_params = newparams.getField();
    
    this->separateSlabs();
    for (size_t i=0; i<disc_params.size(); ++i) {
      control_params[i]->assign(*disc_params[i]->getVector());
    }
    param_slab_index = -1;
    
  }

}


// ========================================================================================
// ========================================================================================

template<class Node>
void ParameterManager<Node>::updateParams(const vector<ScalarT> & newparams, const int & type) {
  size_t pprog = 0;
  // perhaps add a check that the size of newparams equals the number of parameters of the
  // requested type
  
  for (size_t i=0; i<paramvals[0].size(); i++) {
    if (paramtypes[i] == type) {
      for (size_t j=0; j<paramvals[0][i].size(); j++) {
        if (Comm->getRank() == 0 && verbosity > 0) {
          cout << "Updated Params: " << paramvals[0][i][j] << " (old value)   " << newparams[pprog] << " (new value)" << endl;
        }
        paramvals[0][i][j] = newparams[pprog];
        pprog++;
      }
    }
  }
  
  /*
  if ((type == 4) && (globalParamUnknowns > 0)) {
    int numClassicParams = this->getNumParams(1); // offset for ROL param vector
    for (size_t i = 0; i < paramOwnedAndShared.size(); i++) {
      int gid = paramOwnedAndShared[i];
      Psol->replaceGlobalValue(gid,0,newparams[gid+numClassicParams]);
    }
  }
  if ((type == 2) && (globalParamUnknowns > 0)) {
    int numClassicParams = this->getNumParams(2); // offset for ROL param vector
    for (size_t i=0; i<paramOwnedAndShared.size(); i++) {
      int gid = paramOwnedAndShared[i];
      Psol->replaceGlobalValue(gid,0,newparams[i+numClassicParams]);
    }
  }
  */
}

// ========================================================================================
// ========================================================================================

template<class Node>
void ParameterManager<Node>::updateDynamicParams(const int & timestep) {
  
  dynamic_timeindex = timestep;
  size_t index = 0;
  if (have_dynamic_scalar) {
    index = dynamic_timeindex;
  }
  
  // Copies on the assembly space instead of fencing the device: only kernels on that space read these views
  auto pslice = subview(paramvals_KV_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KV, pslice);
  
#ifndef MrHyDE_NO_AD
  auto pslice_AD = subview(paramvals_KVAD_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KVAD, pslice_AD);
  auto pslice_AD2 = subview(paramvals_KVAD2_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KVAD2, pslice_AD2);
  auto pslice_AD4 = subview(paramvals_KVAD4_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KVAD4, pslice_AD4);
  auto pslice_AD8 = subview(paramvals_KVAD8_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KVAD8, pslice_AD8);
  auto pslice_AD16 = subview(paramvals_KVAD16_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KVAD16, pslice_AD16);
  auto pslice_AD18 = subview(paramvals_KVAD18_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KVAD18, pslice_AD18);
  auto pslice_AD24 = subview(paramvals_KVAD24_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KVAD24, pslice_AD24);
  auto pslice_AD32 = subview(paramvals_KVAD32_ALL, index, ALL(), ALL());
  deep_copy(AssemblyExec(), paramvals_KVAD32, pslice_AD32);
#endif
  
  auto paramdot_KV_ = paramdot_KV;
  auto paramvals_KV_ALL_ = paramvals_KV_ALL;
  ScalarT dynamic_dt_ = dynamic_dt;
#ifndef MrHyDE_NO_AD
  auto paramdot_KVAD_ = paramdot_KVAD;
  auto paramdot_KVAD2_ = paramdot_KVAD2;
  auto paramdot_KVAD4_ = paramdot_KVAD4;
  auto paramdot_KVAD8_ = paramdot_KVAD8;
  auto paramdot_KVAD16_ = paramdot_KVAD16;
  auto paramdot_KVAD18_ = paramdot_KVAD18;
  auto paramdot_KVAD24_ = paramdot_KVAD24;
  auto paramdot_KVAD32_ = paramdot_KVAD32;
  auto paramvals_KVAD_ALL_ = paramvals_KVAD_ALL;
  auto paramvals_KVAD2_ALL_ = paramvals_KVAD2_ALL;
  auto paramvals_KVAD4_ALL_ = paramvals_KVAD4_ALL;
  auto paramvals_KVAD8_ALL_ = paramvals_KVAD8_ALL;
  auto paramvals_KVAD16_ALL_ = paramvals_KVAD16_ALL;
  auto paramvals_KVAD18_ALL_ = paramvals_KVAD18_ALL;
  auto paramvals_KVAD24_ALL_ = paramvals_KVAD24_ALL;
  auto paramvals_KVAD32_ALL_ = paramvals_KVAD32_ALL;
#endif
  
  if (index == 0) {
    parallel_for("paramman copy zero",
                 RangePolicy<AssemblyExec>(0,paramdot_KV.extent(0)),
                 MRHYDE_LAMBDA (const int c ) {
      for (size_type j=0; j<paramdot_KV_.extent(1); j++) {
        paramdot_KV_(c,j) = 0.0;
#ifndef MrHyDE_NO_AD
        paramdot_KVAD_(c,j) = 0.0;
        paramdot_KVAD2_(c,j) = 0.0;
        paramdot_KVAD4_(c,j) = 0.0;
        paramdot_KVAD8_(c,j) = 0.0;
        paramdot_KVAD16_(c,j) = 0.0;
        paramdot_KVAD18_(c,j) = 0.0;
        paramdot_KVAD24_(c,j) = 0.0;
        paramdot_KVAD32_(c,j) = 0.0;
#endif
      }
    });
  }
  else {
    parallel_for("paramman copy zero",
                 RangePolicy<AssemblyExec>(0,paramdot_KV.extent(0)),
                 MRHYDE_LAMBDA (const int c ) {
      for (size_type j=0; j<paramdot_KV_.extent(1); j++) {
        paramdot_KV_(c,j) = (paramvals_KV_ALL_(index,c,j) - paramvals_KV_ALL_(index-1,c,j))/dynamic_dt_;
#ifndef MrHyDE_NO_AD
        paramdot_KVAD_(c,j) = (paramvals_KVAD_ALL_(index,c,j) - paramvals_KVAD_ALL_(index-1,c,j).val())/dynamic_dt_;
        paramdot_KVAD2_(c,j) = (paramvals_KVAD2_ALL_(index,c,j) - paramvals_KVAD2_ALL_(index-1,c,j).val())/dynamic_dt_;
        paramdot_KVAD4_(c,j) = (paramvals_KVAD4_ALL_(index,c,j) - paramvals_KVAD4_ALL_(index-1,c,j).val())/dynamic_dt_;
        paramdot_KVAD8_(c,j) = (paramvals_KVAD8_ALL_(index,c,j) - paramvals_KVAD8_ALL_(index-1,c,j).val())/dynamic_dt_;
        paramdot_KVAD16_(c,j) = (paramvals_KVAD16_ALL_(index,c,j) - paramvals_KVAD16_ALL_(index-1,c,j).val())/dynamic_dt_;
        paramdot_KVAD18_(c,j) = (paramvals_KVAD18_ALL_(index,c,j) - paramvals_KVAD18_ALL_(index-1,c,j).val())/dynamic_dt_;
        paramdot_KVAD24_(c,j) = (paramvals_KVAD24_ALL_(index,c,j) - paramvals_KVAD24_ALL_(index-1,c,j).val())/dynamic_dt_;
        paramdot_KVAD32_(c,j) = (paramvals_KVAD32_ALL_(index,c,j) - paramvals_KVAD32_ALL_(index-1,c,j).val())/dynamic_dt_;
#endif
      }
    });
  }
}

// ========================================================================================
// ========================================================================================

template<class Node>
void ParameterManager<Node>::updateParams(const vector<ScalarT> & newparams, const std::string & stype) {
  size_t pprog = 0;
  int type = -1;
  // perhaps add a check that the size of newparams equals the number of parameters of the
  // requested type
  if (stype == "inactive") { type = 0;}
  else if (stype == "active") { type = 1;}
  else if (stype == "stochastic") { type = 2;}
  else if (stype == "discrete") { type = 3;}
  else {
    //complain
  }
  
  int index = 0;
  if (have_dynamic_scalar) {
    index = dynamic_timeindex;
  }
  
  if (paramvals.size() > index) {
    for (size_t i=0; i<paramvals[index].size(); i++) {
      if (paramtypes[i] == type) {
        for (size_t j=0; j<paramvals[index][i].size(); j++) {
          paramvals[index][i][j] = newparams[pprog];
          pprog++;
        }
      }
    }
  }
}
