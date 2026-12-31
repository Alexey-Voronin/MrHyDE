/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

// ========================================================================================
// Constructor
// ========================================================================================

template<class Node>
LinearAlgebraInterface<Node>::LinearAlgebraInterface(const Teuchos::RCP<MpiComm> & comm_,
                                                     Teuchos::RCP<Teuchos::ParameterList> & settings_,
                                                     Teuchos::RCP<DiscretizationInterface> & disc_,
                                                     Teuchos::RCP<ParameterManager<Node> > & params_) :
comm(comm_), settings(settings_), disc(disc_), params(params_) {
  
  RCP<Teuchos::Time> constructortime = Teuchos::TimeMonitor::getNewCounter("MrHyDE::LinearAlgebraInterface - constructor");
  Teuchos::TimeMonitor constructortimer(*constructortime);
  
  debugger = Teuchos::rcp(new MrHyDE_Debugger(settings->get<int>("debug level",0), comm));
  
  debugger->print("**** Starting linear algebra interface constructor ...");
  
  verbosity = settings->get<int>("verbosity",0);
  
  setnames = disc->physics->set_names;
  
  // Generic Belos Settings - can be overridden by defining Belos sublists
  linearTOL = settings->sublist("Solver").get<double>("linear TOL",1.0E-7);
  doCondEst = settings->sublist("Solver").get<bool>("Estimate Condition Number",false);
  maxLinearIters = settings->sublist("Solver").get<int>("max linear iters",100);
  belos_residual_scaling = settings->sublist("Solver").get<string>("Belos implicit residual scaling","None");
  // Also: "Norm of Preconditioned Initial Residual" or "Norm of Initial Residual"

  // Dump to file settings (false by default)
  do_dump_jacobian = settings->sublist("Solver").get<bool>("dump jacobian",false);
  do_dump_residual = settings->sublist("Solver").get<bool>("dump residual",false);
  do_dump_solution = settings->sublist("Solver").get<bool>("dump solution",false);
  
  // Create the solver Context for the state Jacobians
  for (size_t set=0; set<setnames.size(); ++set) {
    Teuchos::ParameterList solvesettings;
    if (settings->sublist("Solver").isSublist("State linear solver")) { // for detailed control
      solvesettings = settings->sublist("Solver").sublist("State linear solver");
    }
    else { // use generic Context
      solvesettings = settings->sublist("Solver");
    }
    context.push_back(Teuchos::rcp( new LinearSolverContext<Node>(solvesettings) ));
  }
  
  // Create the solver Context for the state L2-projections
  for (size_t set=0; set<setnames.size(); ++set) {
    Teuchos::ParameterList solvesettings;
    if (settings->sublist("Solver").isSublist("State L2 linear solver")) { // for detailed control
      solvesettings = settings->sublist("Solver").sublist("State L2 linear solver");
    }
    else { // use generic Context
      solvesettings = settings->sublist("Solver");
    }
    context_L2.push_back(Teuchos::rcp( new LinearSolverContext<Node>(solvesettings) ));
  }
  
  // Create the solver Context for the state boundary L2-projections
  for (size_t set=0; set<setnames.size(); ++set) {
    Teuchos::ParameterList solvesettings;
    if (settings->sublist("Solver").isSublist("State boundary L2 linear solver")) { // for detailed control
      solvesettings = settings->sublist("Solver").sublist("State boundary L2 linear solver");
    }
    else { // use generic Context
      solvesettings = settings->sublist("Solver");
    }
    solvesettings.set("use preconditioner",false);
    context_BndryL2.push_back(Teuchos::rcp( new LinearSolverContext<Node>(solvesettings) ));
  }
  
  // Create the solver Context for the discretized parameter Jacobians
  {
    Teuchos::ParameterList solvesettings;
    if (settings->sublist("Solver").isSublist("Parameter linear solver")) { // for detailed control
      solvesettings = settings->sublist("Solver").sublist("Parameter linear solver");
    }
    else { // use generic Context
      solvesettings = settings->sublist("Solver");
    }
    context_param = Teuchos::rcp( new LinearSolverContext<Node>(solvesettings) );
  }
  
  // Create the solver Context for the discretized parameter L2-projections
  {
    Teuchos::ParameterList solvesettings;
    if (settings->sublist("Solver").isSublist("Parameter L2 linear solver")) { // for detailed control
      solvesettings = settings->sublist("Solver").sublist("Parameter L2 linear solver");
    }
    else { // use generic Context
      solvesettings = settings->sublist("Solver");
    }
    context_param_L2 = Teuchos::rcp( new LinearSolverContext<Node>(solvesettings) );
  }
  
  // Create the solver Context for the discretized parameter boundary L2-projections
  {
    Teuchos::ParameterList solvesettings;
    if (settings->sublist("Solver").isSublist("Parameter boundary L2 linear solver")) { // for detailed control
      solvesettings = settings->sublist("Solver").sublist("Parameter boundary L2 linear solver");
    }
    else { // use generic Context
      solvesettings = settings->sublist("Solver");
    }
    context_param_BndryL2 = Teuchos::rcp( new LinearSolverContext<Node>(solvesettings) );
  }
  
  // Create the solver Context for the param-state Jacobians
  for (size_t set=0; set<setnames.size(); ++set) {
    Teuchos::ParameterList solvesettings;
    if (settings->sublist("Solver").isSublist("Parameter state linear solver")) { // for detailed control
      solvesettings = settings->sublist("Solver").sublist("Parameter state linear solver");
    }
    else { // use generic Context
      solvesettings = settings->sublist("Solver");
      // The generic flag says nothing about dR/dp, which a stochastic or nonlinear control changes between sweeps
      solvesettings.set("reuse Jacobian across sweeps", false);
    }
    context_param_state.push_back(Teuchos::rcp( new LinearSolverContext<Node>(solvesettings) ));
  }
  this->setupLinearAlgebra();
  
  debugger->print("**** Finished linear algebra interface constructor");
  
}

// ========================================================================================
// Set up the Tpetra objects (maps, importers, exporters and graphs)
// This is a separate function call in case it needs to be recomputed
// ========================================================================================

template<class Node>
void LinearAlgebraInterface<Node>::setupLinearAlgebra() {
  
  Teuchos::TimeMonitor localtimer(*setupLAtimer);
  
  debugger->print("**** Starting solver::setupLinearAlgebraInterface...");
  
  std::vector<string> blocknames = disc->block_names;
  
  // --------------------------------------------------
  // primary variable LA objects
  // --------------------------------------------------
  max_entries = 0;
  
  for (size_t set=0; set<setnames.size(); ++set) {
    
    //auto owned = disc->dof_owned[set];
    //auto ownedAndShared = disc->dof_owned_and_shared[set];
    
    // These are just the spatial unknowns
    Kokkos::View<GO*,HostDevice> dof_owned = disc->dof_owned[set];
    LO numUnknowns = (LO)dof_owned.extent(0);
    
    // Need to multiply by the phase dofs
    LO num_phase_dof = disc->getNumPhaseDOFs(set); // this function returns 1 if no phase space
    Kokkos::View<GO*,HostDevice> total_local_dof("all dofs", numUnknowns*num_phase_dof);
    int prog = 0;
    for (size_t dof=0; dof<numUnknowns; dof++) {
      for (size_t pdof=0; pdof<num_phase_dof; ++pdof) {
        total_local_dof[prog] = dof_owned(dof)*num_phase_dof + pdof;
        ++prog;
      }
    }
    GO localNumUnknowns = numUnknowns*num_phase_dof;
    GO globalNumUnknowns = 0;
    
    Teuchos::reduceAll<LO,GO>(*comm,Teuchos::REDUCE_SUM,1,&localNumUnknowns,&globalNumUnknowns);
    
    //owned_map.push_back(Teuchos::rcp(new LA_Map(globalNumUnknowns, disc->dof_owned[set], 0, comm)));
    owned_map.push_back(Teuchos::rcp(new LA_Map(globalNumUnknowns, total_local_dof.data(), (LO)total_local_dof.extent(0), 0, comm)));
    
    bool allocate_matrices = true;
    if (settings->sublist("Solver").get<bool>("fully explicit",false) && settings->sublist("Solver").get<bool>("matrix free",false) ) {
      allocate_matrices = false;
    }
    have_overlapped = true;
    if (!allocate_matrices && comm->getSize() == 1) {
      have_overlapped = false;
    }
    if (have_overlapped) {
      Kokkos::View<GO*,HostDevice> dof_os = disc->dof_owned_and_shared[set];
      LO numOSUnknowns = (LO)dof_os.extent(0);
      
      Kokkos::View<GO*,HostDevice> total_os_dof("all odofs", numOSUnknowns*num_phase_dof);
      
      int prog = 0;
      for (size_t dof=0; dof<numOSUnknowns; dof++) {
        for (size_t pdof=0; pdof<num_phase_dof; ++pdof) {
          total_os_dof[prog] = dof_os(dof)*num_phase_dof + pdof;
          ++prog;
        }
      }
      // Let Tpetra compute the global size because shared DOFs appear on multiple ranks.
      overlapped_map.push_back(Teuchos::rcp(new LA_Map(
        Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(),
        total_os_dof.data(), (LO)total_os_dof.extent(0), 0, comm)));
      if (!allocate_matrices) {
        disc->dof_owned_and_shared[set] = Kokkos::View<GO*,HostDevice>("empty dof",1);
      }
      exporter.push_back(Teuchos::rcp(new LA_Export(overlapped_map[set], owned_map[set])));
      importer.push_back(Teuchos::rcp(new LA_Import(owned_map[set], overlapped_map[set])));
    }
    if (!allocate_matrices) {
      disc->dof_owned[set] = Kokkos::View<GO*,HostDevice>("empty dof",1);
    }
    if (allocate_matrices) {
      size_t curr_max_entries = 0;
      if (disc->mesh->getPhaseDimension() == 0) {
        overlapped_graph.push_back(this->buildElementGraph(set, curr_max_entries));
        max_entries = std::max(max_entries,curr_max_entries);
      }
      else {
      vector<size_t> max_entriesPerRow(overlapped_map[set]->getLocalNumElements(), 0);
      for (size_t b=0; b<blocknames.size(); b++) {
        auto EIDs = disc->my_elements[b];
        for (size_t e=0; e<EIDs.extent(0); e++) { // loop over owned spatial elements
          size_t elemID = EIDs(e);
          vector<GO> gids = disc->getGIDs(set,b,elemID);
          for (size_t i=0; i<gids.size(); i++) {
            if (disc->mesh->getPhaseDimension() > 0) {
              int num_phase_elem = disc->mesh->getNumPhaseElements(); // returns 1 if no phase
              for (size_t pelem=0; pelem<num_phase_elem; pelem++) {
                vector<LO> plids = disc->getPhaseLIDs(set,pelem);
                for (size_t j=0; j<plids.size(); j++) {
                  LO ind1 = overlapped_map[set]->getLocalElement(num_phase_dof*gids[i]+plids[j]);
                  max_entriesPerRow[ind1] += gids.size()*plids.size();
                }
              }
            }
            else {
              LO ind1 = overlapped_map[set]->getLocalElement(gids[i]);
              max_entriesPerRow[ind1] += gids.size();
            }
          }
        }
      }
      
      // This might need to adjusted for phase dofs
      for (size_t m=0; m<max_entriesPerRow.size(); ++m) {
        curr_max_entries = std::max(curr_max_entries, max_entriesPerRow[m]);
      }
      //curr_max_entries = 1048;
      //cout << "max entries = " << curr_max_entries << endl;
      //curr_max_entries = static_cast<size_t>(settings->sublist("Solver").get<int>("max entries per row",
      //                                                                      static_cast<int>(curr_max_entries)));
      max_entries = std::max(max_entries,curr_max_entries);
      
      overlapped_graph.push_back(Teuchos::rcp(new LA_CrsGraph(overlapped_map[set],
                                                              curr_max_entries)));
    
      for (size_t b=0; b<blocknames.size(); b++) {
        auto EIDs = disc->my_elements[b];
        for (size_t e=0; e<EIDs.extent(0); e++) {
          size_t elemID = EIDs(e);
          vector<GO> gids = disc->getGIDs(set,b,elemID);
          //disc->DOF[set]->getElementGIDs(elemID, gids, blocknames[b]);
          for (size_t i=0; i<gids.size(); i++) {
            int num_phase_elem = disc->mesh->getNumPhaseElements(); // returns 1 if no phase
            for (size_t pelem=0; pelem<num_phase_elem; pelem++) {
              vector<GO> pgids = disc->getPhaseGIDs(set,pelem);
              vector<GO> tgids;
              for (size_t ii=0; ii<gids.size(); ii++) {
                for (size_t j=0; j<pgids.size(); j++) {
                  GO ind1 = num_phase_dof*gids[ii]+pgids[j];
                  tgids.push_back(ind1);
                }
              }
              
              for (size_t j=0; j<pgids.size(); j++) {
                GO ind1 = num_phase_dof*gids[i]+pgids[j];
                overlapped_graph[set]->insertGlobalIndices(ind1,tgids);
              }
            }
          }
        }
      }
      
      overlapped_graph[set]->fillComplete();
      }
      
      // Owned matrices share this graph, so an export into one copies values instead of inserting entries on the host
      if (comm->getSize() == 1) {
        // On one rank the owned and overlapped maps hold the same rows in the same order, so the two graphs would be equal
        owned_graph.push_back(overlapped_graph[set]);
      }
      else {
        Teuchos::RCP<LA_CrsGraph> og = Teuchos::rcp(new LA_CrsGraph(owned_map[set], curr_max_entries));
        og->doExport(*(overlapped_graph[set]), *(exporter[set]), Tpetra::INSERT);
        og->fillComplete();
        owned_graph.push_back(og);
      }
      
      //matrix.push_back(Teuchos::rcp(new LA_CrsMatrix(owned_map[set], curr_max_entries)));
      
      //overlapped_matrix.push_back(Teuchos::rcp(new LA_CrsMatrix(overlapped_graph[set])));
      
      //this->fillComplete(matrix[set]);
      //this->fillComplete(overlapped_matrix[set]);
    }
  }
  
  // --------------------------------------------------
  // discretized parameter/state LA objects
  // --------------------------------------------------
  
  if (params->num_discretized_params > 0) {
    
    // Maps, importers, and exporters
    vector<GO> param_owned, param_ownedAndShared;
    
    params->paramDOF->getOwnedIndices(param_owned);
    LO numUnknowns = (LO)param_owned.size();
    params->paramDOF->getOwnedAndGhostedIndices(param_ownedAndShared);
    GO localNumUnknowns = numUnknowns;
    
    GO globalNumUnknowns = 0;
    Teuchos::reduceAll<LO,GO>(*comm,Teuchos::REDUCE_SUM,1,&localNumUnknowns,&globalNumUnknowns);
    
    param_owned_map = Teuchos::rcp(new LA_Map(globalNumUnknowns, param_owned, 0, comm));
    // Let Tpetra compute the global size because shared DOFs appear on multiple ranks.
    param_overlapped_map = Teuchos::rcp(new LA_Map(
      Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(),
      param_ownedAndShared, 0, comm));
    
    param_exporter = Teuchos::rcp(new LA_Export(param_overlapped_map, param_owned_map));
    param_importer = Teuchos::rcp(new LA_Import(param_owned_map, param_overlapped_map));
    
    // Param/state LA objects
    // TMW: warning - this is hard coded to one physics set
    // Not needed (and the overlapped state maps may be missing or emptied) in fully explicit
    // matrix-free mode, which never assembles param/state Jacobians
    bool allocate_paramstate = true;
    if (settings->sublist("Solver").get<bool>("fully explicit",false) && settings->sublist("Solver").get<bool>("matrix free",false) ) {
      allocate_paramstate = false;
    }
    for (size_t set=0; set<setnames.size() && allocate_paramstate; ++set) {
      vector<size_t> max_entriesPerRow(param_overlapped_map->getLocalNumElements(), 0);
      for (size_t b=0; b<blocknames.size(); b++) {
        auto EIDs = disc->my_elements[b];
        for (size_t e=0; e<EIDs.extent(0); e++) {
          size_t elemID = EIDs(e);
          vector<GO> gids;
          params->paramDOF->getElementGIDs(elemID, gids, blocknames[b]);
          vector<GO> stategids = disc->getGIDs(set,b,elemID);
          for (size_t i=0; i<gids.size(); i++) {
            LO ind1 = param_overlapped_map->getLocalElement(gids[i]);
            max_entriesPerRow[ind1] += stategids.size();
          }
        }
      }
      
      for (size_t m=0; m<max_entriesPerRow.size(); ++m) {
        max_entries = std::max(max_entries, max_entriesPerRow[m]);
      }
      
      paramstate_overlapped_graph.push_back(Teuchos::rcp( new LA_CrsGraph(param_overlapped_map, overlapped_map[set], max_entries)));
      for (size_t b=0; b<blocknames.size(); b++) {
        auto EIDs = disc->my_elements[b];
        for (size_t e=0; e<EIDs.extent(0); e++) {
          vector<GO> gids;
          size_t elemID = EIDs(e);
          params->paramDOF->getElementGIDs(elemID, gids, blocknames[b]);
          vector<GO> stategids = disc->getGIDs(set,b,elemID);
          for (size_t i=0; i<gids.size(); i++) {
            GO ind1 = gids[i];
            paramstate_overlapped_graph[set]->insertGlobalIndices(ind1,stategids);
          }
        }
      }
      
      paramstate_overlapped_graph[set]->fillComplete(owned_map[set], param_owned_map); // hard coded
    }

    // --------------------------------------------------
    // discretized parameter LA objects
    // --------------------------------------------------
    
    vector<size_t> max_entriesPerRow(param_overlapped_map->getLocalNumElements(), 0);
    for (size_t b=0; b<blocknames.size(); b++) {
      auto EIDs = disc->my_elements[b];
      for (size_t e=0; e<EIDs.extent(0); e++) {
        size_t elemID = EIDs(e);
        vector<GO> gids;
        params->paramDOF->getElementGIDs(elemID, gids, blocknames[b]);
        for (size_t i=0; i<gids.size(); i++) {
          LO ind1 = param_overlapped_map->getLocalElement(gids[i]);
          max_entriesPerRow[ind1] += gids.size();
        }
      }
    }
      
    for (size_t m=0; m<max_entriesPerRow.size(); ++m) {
      max_entries = std::max(max_entries, max_entriesPerRow[m]);
    }
    
    param_overlapped_graph = Teuchos::rcp( new LA_CrsGraph(param_overlapped_map, max_entries));
    for (size_t b=0; b<blocknames.size(); b++) {
      auto EIDs = disc->my_elements[b];
      for (size_t e=0; e<EIDs.extent(0); e++) {
        vector<GO> gids;
        size_t elemID = EIDs(e);
        params->paramDOF->getElementGIDs(elemID, gids, blocknames[b]);
        for (size_t i=0; i<gids.size(); i++) {
          GO ind1 = gids[i];
          param_overlapped_graph->insertGlobalIndices(ind1,gids);
        }
      }
    }
    
    param_overlapped_graph->fillComplete(); // hard coded
    
  }

  debugger->print("**** Finished solver::setupLinearAlgebraInterface");
  
}

// ========================================================================================
// Row r holds every DOF of every owned element that holds DOF r, as overlapped LIDs (dof_lids), sorted and unique;
// fillComplete's makeColMap would give the overlapped Map as the column Map, so the graph equals the host-built one
// ========================================================================================

template<class Node>
Teuchos::RCP<typename LinearAlgebraInterface<Node>::LA_CrsGraph>
LinearAlgebraInterface<Node>::buildElementGraph(const size_t & set, size_t & max_row) {
  using exec = typename LA_device::execution_space;
  using rowptr_t = typename LA_CrsGraph::local_graph_device_type::row_map_type::non_const_type;
  using colind_t = typename LA_CrsGraph::local_graph_device_type::entries_type::non_const_type;
  const size_t nrows = overlapped_map[set]->getLocalNumElements();
  using mem = typename LA_device::memory_space;
  const auto lids = Kokkos::create_mirror_view_and_copy(mem(), disc->dof_lids[set]);
  std::vector<Kokkos::View<LO*,LA_device> > elems;
  for (size_t b=0; b<disc->block_names.size(); ++b) {
    elems.push_back(Kokkos::create_mirror_view_and_copy(mem(), disc->my_elements[b]));
  }

  // Duplicate-counted row lengths, as the host loop counts them for max_entries; then their offsets
  rowptr_t start("element graph starts", nrows+1);
  for (size_t b=0; b<elems.size(); ++b) {
    const auto el = elems[b];
    const LO nd = static_cast<LO>(disc->num_dof[set][b]);
    Kokkos::parallel_for("element graph count", Kokkos::RangePolicy<exec>(0, el.extent(0)), KOKKOS_LAMBDA (const size_t e) {
      for (LO i=0; i<nd; ++i) {
        Kokkos::atomic_add(&start(lids(el(e),i)), static_cast<size_t>(nd));
      }
    });
  }
  size_t longest = 0;
  Kokkos::parallel_reduce("element graph longest row", Kokkos::RangePolicy<exec>(0, nrows), KOKKOS_LAMBDA (const size_t r, size_t & m) {
    m = (start(r) > m) ? start(r) : m;
  }, Kokkos::Max<size_t>(longest));
  max_row = longest;
  Kokkos::parallel_scan("element graph offsets", Kokkos::RangePolicy<exec>(0, nrows+1), KOKKOS_LAMBDA (const size_t r, size_t & sum, const bool final) {
    const size_t len = (r < nrows) ? start(r) : 0;
    if (final) {
      start(r) = sum;
    }
    sum += len;
  });
  size_t total = 0;
  Kokkos::deep_copy(total, Kokkos::subview(start, nrows));

  // Each element writes its DOF list into each of its rows, then rows are sorted and duplicates dropped
  colind_t all(Kokkos::ViewAllocateWithoutInitializing("element graph candidates"), total);
  rowptr_t cursor(Kokkos::ViewAllocateWithoutInitializing("element graph cursor"), nrows);
  Kokkos::deep_copy(cursor, Kokkos::subview(start, Kokkos::make_pair(size_t(0), nrows)));
  for (size_t b=0; b<elems.size(); ++b) {
    const auto el = elems[b];
    const LO nd = static_cast<LO>(disc->num_dof[set][b]);
    Kokkos::parallel_for("element graph fill", Kokkos::RangePolicy<exec>(0, el.extent(0)), KOKKOS_LAMBDA (const size_t e) {
      for (LO i=0; i<nd; ++i) {
        const size_t pos = Kokkos::atomic_fetch_add(&cursor(lids(el(e),i)), static_cast<size_t>(nd));
        for (LO j=0; j<nd; ++j) {
          all(pos+j) = lids(el(e),j);
        }
      }
    });
  }
  rowptr_t rowptr;
  colind_t colind;
  KokkosSparse::sort_and_merge_graph<exec, rowptr_t, colind_t>(start, all, rowptr, colind);

  Teuchos::RCP<LA_CrsGraph> graph = Teuchos::rcp(new LA_CrsGraph(overlapped_map[set], overlapped_map[set], rowptr, colind));
  graph->fillComplete();
  return graph;
}

