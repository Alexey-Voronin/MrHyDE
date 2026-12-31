/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

/////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::buildDatabase(const size_t & block) {
  
  vector<std::pair<size_t,size_t> > first_users, first_users_x, first_users_y, first_users_z; // stores <grpID,elemID>
  vector<std::pair<size_t,size_t> > first_boundary_users; // stores <grpID,elemID>
  vector<std::pair<size_t,size_t> > first_phase_users; // stores <grpID,elemID>
  
  /////////////////////////////////////////////////////////////////////////////
  // Step 1: identify the duplicate information
  /////////////////////////////////////////////////////////////////////////////
  
  this->identifyVolumetricDatabase(block, first_users);
  
  this->identifyBoundaryDatabase(block, first_boundary_users);
  
  if (groupData[block]->use_ip_database) {
    this->identifyVolumetricIPDatabase(block, first_users_x, first_users_y, first_users_z);
  }

  if (groupData[block]->use_phase_database && groupData[block]->phase_dimension > 0) {
    this->identifyPhaseVolumetricDatabase(block, first_phase_users);
  }
  
  /////////////////////////////////////////////////////////////////////////////
  // Step 2: inform the user about the savings
  /////////////////////////////////////////////////////////////////////////////
  
  size_t totalelem = 0, boundaryelem = 0;
  for (size_t grp=0; grp<groups[block].size(); ++grp) {
    totalelem += groups[block][grp]->numElem;
  }
  for (size_t grp=0; grp<boundary_groups[block].size(); ++grp) {
    boundaryelem += boundary_groups[block][grp]->numElem;
  }
  
  if (verbosity > 5) {
    cout << " - Processor " << comm->getRank() << ": Number of elements on block " << blocknames[block] << ": " << totalelem << endl;
    cout << " - Processor " << comm->getRank() << ": Number of unique elements on block " << blocknames[block] << ": " << first_users.size() << endl;
    cout << " - Processor " << comm->getRank() << ": Database memory savings on " << blocknames[block] << ": "
    << (100.0 - 100.0*((double)first_users.size()/(double)totalelem)) << "%" << endl;
    cout << " - Processor " << comm->getRank() << ": Number of boundary elements on block " << blocknames[block] << ": " << boundaryelem << endl;
    cout << " - Processor " << comm->getRank() << ": Number of unique boundary elements on block " << blocknames[block] << ": " << first_boundary_users.size() << endl;
    cout << " - Processor " << comm->getRank() << ": Database boundary memory savings on " << blocknames[block] << ": "
    << (100.0 - 100.0*((double)first_boundary_users.size()/(double)boundaryelem)) << "%" << endl;
    if (groupData[block]->use_ip_database) {
      int totalip = totalelem*groupData[block]->ref_ip.extent(0);
      cout << " - Processor " << comm->getRank() << ": Number of quadrature points on block " << blocknames[block] << ": " << totalip << endl;
      size_t total_ip_stored = first_users_x.size() + first_users_y.size() + first_users_z.size();
      cout << " - Processor " << comm->getRank() << ": Number of unique quadrature points on block " << blocknames[block] << ": " << total_ip_stored << endl;
      cout << " - Processor " << comm->getRank() << ": Database quadrature memory savings on " << blocknames[block] << ": "
      << (100.0 - 100.0*((double)total_ip_stored/(double)totalip)) << "%" << endl;
    }
    if (groupData[block]->use_phase_database && groupData[block]->phase_dimension > 0) {
      size_t totalphaseelem = mesh->getNumPhaseElements();
      cout << " - Processor " << comm->getRank() << ": Number of phase elements on block " << blocknames[block] << ": " << totalphaseelem << endl;
      cout << " - Processor " << comm->getRank() << ": Number of unique phase elements on block " << blocknames[block] << ": " << first_phase_users.size() << endl;
      cout << " - Processor " << comm->getRank() << ": Database memory savings for phase on " << blocknames[block] << ": "
      << (100.0 - 100.0*((double)first_phase_users.size()/(double)totalphaseelem)) << "%" << endl;
      
    }
  }
  
  /////////////////////////////////////////////////////////////////////////////
  // Step 3: build the database
  /////////////////////////////////////////////////////////////////////////////
  
  this->buildVolumetricDatabase(block, first_users);
  
  this->buildBoundaryDatabase(block, first_boundary_users);
  if (groupData[block]->use_ip_database) {
    this->buildVolumetricIPDatabase(block, first_users_x, first_users_y, first_users_z);
  }
  if (groupData[block]->use_phase_database && groupData[block]->phase_dimension > 0) {
    this->buildPhaseVolumetricDatabase(block, first_phase_users);
  }
}

/////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::identifyVolumetricDatabase(const size_t & block, vector<std::pair<size_t,size_t> > & first_users) {
  Teuchos::TimeMonitor localtimer(*group_database_create_timer);
  
  double database_TOL = settings->sublist("Solver").get<double>("database TOL",1.0e-10);
  
  int dimension = groupData[block]->dimension;
  size_type numip = groupData[block]->ref_ip.extent(0);
  bool ignore_orientations = false;//true;
  for (size_t i=0; i<groupData[block]->basis_pointers.size(); ++i) {
    if (groupData[block]->basis_pointers[i]->requireOrientation()) {
      ignore_orientations = false;
    }
  }
  
  vector<Kokkos::View<ScalarT***,HostDevice>> db_jacobians;
  vector<ScalarT> db_measures;
  
  // There are only so many unique orientation
  // Creating a short list of the unique ones and the index for each element
  
  vector<string> unique_orients;
  vector<vector<size_t> > all_orients;
  for (size_t grp=0; grp<groups[block].size(); ++grp) {
    Kokkos::DynRankView<Intrepid2::Orientation,PHX::Device> orientation("tmp orients",groups[block][grp]->numElem);
    disc->getPhysicalOrientations(groupData[block], groups[block][grp]->localElemID, orientation, true);
    auto orient_host = create_mirror_view(orientation);
    deep_copy(orient_host, orientation);
    vector<size_t> grp_orient(groups[block][grp]->numElem);
    for (size_t e=0; e<groups[block][grp]->numElem; ++e) {
      string orient = orient_host(e).to_string();
      bool found = false;
      size_t oprog = 0;
      while (!found && oprog<unique_orients.size()) {
        if (orient == unique_orients[oprog]) {
          found = true;
        }
        else {
          ++oprog;
        }
      }
      if (found) {
        grp_orient[e] = oprog;
      }
      else {
        unique_orients.push_back(orient);
        grp_orient[e] = unique_orients.size()-1;
      }
    }
    all_orients.push_back(grp_orient);
  }
  
  // Write data to file (for clustering)
  
  bool write_volumetric_data = settings->sublist("Solver").get<bool>("write volumetric data",false);
  if (write_volumetric_data) {
    this->writeVolumetricData(block, all_orients);
  }
  
  for (size_t grp=0; grp<groups[block].size(); ++grp) {
    groups[block][grp]->storeAll = false;
    Kokkos::View<LO*,AssemblyDevice> index("basis database index",groups[block][grp]->numElem);
    auto index_host = create_mirror_view(index);
    
    // Get the Jacobian for this group
    DRV jacobian("jacobian", groups[block][grp]->numElem, numip, dimension, dimension);
    disc->getJacobian(groupData[block], groups[block][grp]->localElemID, jacobian);
    auto jacobian_host = create_mirror_view(jacobian);
    deep_copy(jacobian_host,jacobian);
    
    // Get the measures for this group
    DRV measure("measure", groups[block][grp]->numElem);
    disc->getMeasure(groupData[block], jacobian, measure);
    auto measure_host = create_mirror_view(measure);
    deep_copy(measure_host,measure);
    auto numElem = groups[block][grp]->numElem;
    bool store_anyway = false;
    if (numElem < 10) {
      store_anyway = true;
    }
    for (size_t e=0; e<groups[block][grp]->numElem; ++e) {
      bool found = false;
      size_t prog = 0;

      //ScalarT refmeas = std::pow(measure_host(e),1.0/dimension);
            
      while (!found && prog<first_users.size()) {
        size_t refgrp = first_users[prog].first;
        size_t refelem = first_users[prog].second;
        
        // Check #1: element orientations
        size_t orient = all_orients[grp][e];
        size_t reforient = all_orients[refgrp][refelem];
        if (ignore_orientations || orient == reforient) {
          
          // Check #2: element measures
          ScalarT diff = std::abs(measure_host(e)-db_measures[prog]);
          
          if (std::abs(diff/db_measures[prog])<database_TOL) { // abs(measure) is probably unnecessary here
            
            // Check #3: element Jacobians
            size_type pt = 0;
            bool ruled_out = false;
            while (pt<numip && !ruled_out) {
              ScalarT fronorm = 0.0;
              ScalarT frodiff = 0.0;
              ScalarT diff = 0.0;
              for (size_type d0=0; d0<jacobian_host.extent(2); ++d0) {
                for (size_type d1=0; d1<jacobian_host.extent(3); ++d1) {
                  diff = jacobian_host(e,pt,d0,d1)-db_jacobians[prog](pt,d0,d1);
                  frodiff += diff*diff;
                  fronorm += jacobian_host(e,pt,d0,d1)*jacobian_host(e,pt,d0,d1);
                }
              }
              if (std::sqrt(frodiff)/std::sqrt(fronorm) > database_TOL) {
                ruled_out = true;
              }
              pt++;
            }
            
            if (!ruled_out) {
              found = true;
              index_host(e) = prog;
            }
            else {
              ++prog;
            }
            
          }
          else {
            ++prog;
          }
        }
        else {
          ++prog;
        }
      }
      if (!found || store_anyway) {
        index_host(e) = first_users.size();
        std::pair<size_t,size_t> newuj{grp,e};
        first_users.push_back(newuj);
        
        Kokkos::View<ScalarT***,HostDevice> new_jac("new db jac",numip, dimension, dimension);
        for (size_type pt=0; pt<new_jac.extent(0); ++pt) {
          for (size_type d0=0; d0<new_jac.extent(1); ++d0) {
            for (size_type d1=0; d1<new_jac.extent(2); ++d1) {
              new_jac(pt,d0,d1) = jacobian_host(e,pt,d0,d1);
            }
          }
        }
        db_jacobians.push_back(new_jac);
        db_measures.push_back(measure_host(e));
        
      }
    }
    deep_copy(index,index_host);
    groups[block][grp]->basis_index = index;
  }
}

/////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::identifyBoundaryDatabase(const size_t & block, vector<std::pair<size_t,size_t> > & first_boundary_users) {
  
  Teuchos::TimeMonitor localtimer(*group_database_create_timer);

  double database_TOL = settings->sublist("Solver").get<double>("database TOL",1.0e-10);
  
  int dimension = groupData[block]->dimension;
  size_type numip = groupData[block]->ref_ip.extent(0);
  
  vector<Kokkos::View<ScalarT***,HostDevice>> db_jacobians;
  vector<ScalarT> db_measures, db_jacobian_norms;
  
  // There are only so many unique orientation
  // Creating a short list of the unique ones and the index for each element
  vector<string> unique_orients;
  vector<vector<size_t> > all_orients;
  for (size_t grp=0; grp<boundary_groups[block].size(); ++grp) {
    vector<size_t> grp_orient(boundary_groups[block][grp]->numElem);
    // Kokkos::DynRankView<Intrepid2::Orientation,PHX::Device> orientation("tmp orients",boundary_groups[block][grp]->numElem);
    // disc->getPhysicalOrientations(groupData[block], boundary_groups[block][grp]->localElemID, orientation, true);
    // auto orient_host = create_mirror_view(orientation);
    // deep_copy(orient_host, orientation);

    // Boundary group localElemIDs are process-local (not block-local), so use the
    // orientations computed in the BoundaryGroup constructor
    auto orient_host = create_mirror_view(boundary_groups[block][grp]->orientation);
    deep_copy(orient_host,boundary_groups[block][grp]->orientation);

    for (size_t e=0; e<boundary_groups[block][grp]->numElem; ++e) {
      string orient = orient_host(e).to_string();
      bool found = false;
      size_t oprog = 0;
      while (!found && oprog<unique_orients.size()) {
        if (orient == unique_orients[oprog]) {
          found = true;
        }
        else {
          ++oprog;
        }
      }
      if (found) {
        grp_orient[e] = oprog;
      }
      else {
        unique_orients.push_back(orient);
        grp_orient[e] = unique_orients.size()-1;
      }
    }
    all_orients.push_back(grp_orient);
  }
  
  for (size_t grp=0; grp<boundary_groups[block].size(); ++grp) {
    boundary_groups[block][grp]->storeAll = false;
    Kokkos::View<LO*,AssemblyDevice> index("basis database index",boundary_groups[block][grp]->numElem);
    auto index_host = create_mirror_view(index);
    
    // Get the Jacobian for this group
    DRV jacobian("jacobian", boundary_groups[block][grp]->numElem, numip, dimension, dimension);
    disc->getJacobian(groupData[block], boundary_groups[block][grp]->nodes, jacobian);
    auto jacobian_host = create_mirror_view(jacobian);
    deep_copy(jacobian_host,jacobian);
    
    // Get the measures for this group
    DRV measure("measure", boundary_groups[block][grp]->numElem);
    disc->getMeasure(groupData[block], jacobian, measure);
    auto measure_host = create_mirror_view(measure);
    deep_copy(measure_host,measure);
    
    for (size_t e=0; e<boundary_groups[block][grp]->numElem; ++e) {
      LO localSideID = boundary_groups[block][grp]->localSideID;
      LO sidenum = boundary_groups[block][grp]->sidenum;
      bool found = false;
      size_t prog = 0;
      while (!found && prog<first_boundary_users.size()) {
        size_t refgrp = first_boundary_users[prog].first;
        size_t refelem = first_boundary_users[prog].second;
        
        // Check #0: side IDs must match
        if (localSideID == boundary_groups[block][refgrp]->localSideID &&
            sidenum == boundary_groups[block][refgrp]->sidenum) {
          
          // Check #1: element orientations
          
          size_t orient = all_orients[grp][e];
          size_t reforient = all_orients[refgrp][refelem];
          if (orient == reforient) { // if all 3 checks have passed
            
            // Check #2: element measures
            ScalarT diff = std::abs(measure_host(e)-db_measures[prog]);
            //ScalarT refmeas = std::pow(db_measures[prog],1.0/dimension);
            ScalarT refnorm = db_jacobian_norms[prog];

            if (std::abs(diff/db_measures[prog])<database_TOL) {
              
              // Check #3: element Jacobians
              
              ScalarT diff2 = 0.0;
              for (size_type pt=0; pt<jacobian_host.extent(1); ++pt) {
                for (size_type d0=0; d0<jacobian_host.extent(2); ++d0) {
                  for (size_type d1=0; d1<jacobian_host.extent(3); ++d1) {
                    diff2 += std::abs(jacobian_host(e,pt,d0,d1) - db_jacobians[prog](pt,d0,d1));
                  }
                }
              }
              
              if (std::abs(diff2/refnorm)<database_TOL) {
                found = true;
                index_host(e) = prog;
              }
              else {
                ++prog;
              }
              
            }
            else {
              ++prog;
            }
          }
          else {
            ++prog;
          }
        }
        else {
          ++prog;
        }
      }
      if (!found) {
        index_host(e) = first_boundary_users.size();
        std::pair<size_t,size_t> newuj{grp,e};
        first_boundary_users.push_back(newuj);
        
        ScalarT jnorm = 0.0;
        Kokkos::View<ScalarT***,HostDevice> new_jac("new db jac",numip, dimension, dimension);
        for (size_type pt=0; pt<new_jac.extent(0); ++pt) {
          for (size_type d0=0; d0<new_jac.extent(1); ++d0) {
            for (size_type d1=0; d1<new_jac.extent(2); ++d1) {
              new_jac(pt,d0,d1) = jacobian_host(e,pt,d0,d1);
              jnorm += std::abs(jacobian_host(e,pt,d0,d1));
            }
          }
        }
        db_jacobians.push_back(new_jac);
        db_measures.push_back(measure_host(e));
        db_jacobian_norms.push_back(jnorm);
        
      }
    }
    deep_copy(index,index_host);
    boundary_groups[block][grp]->basis_index = index;
  }
}

/////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::identifyPhaseVolumetricDatabase(const size_t & block, vector<std::pair<size_t,size_t> > & first_users) {
  Teuchos::TimeMonitor localtimer(*group_database_create_timer);
  
  double database_TOL = settings->sublist("Solver").get<double>("database TOL",1.0e-10);
  
  int dimension = groupData[block]->phase_dimension;
  int num_phase_elem = mesh->getNumPhaseElements();
  
  size_type numip = groupData[block]->phase_ref_ip.extent(0);
  bool ignore_orientations = false;//true;
  for (size_t i=0; i<groupData[block]->phase_basis_pointers.size(); ++i) {
    if (groupData[block]->phase_basis_pointers[i]->requireOrientation()) {
      ignore_orientations = false;
    }
  }
  
  vector<Kokkos::View<ScalarT***,HostDevice>> db_jacobians;
  vector<ScalarT> db_measures;
  
  // There are only so many unique orientation
  // Creating a short list of the unique ones and the index for each element
  
  vector<string> unique_orients;
  vector<size_t> all_orients;
    
  Kokkos::DynRankView<Intrepid2::Orientation,PHX::Device> orientation("tmp orients", num_phase_elem);
  disc->getPhaseOrientations(orientation);
  auto orient_host = create_mirror_view(orientation);
  deep_copy(orient_host, orientation);
  for (size_t e=0; e<num_phase_elem; ++e) {
    string orient = orient_host(e).to_string();
    bool found = false;
    size_t oprog = 0;
    while (!found && oprog<unique_orients.size()) {
      if (orient == unique_orients[oprog]) {
        found = true;
      }
      else {
        ++oprog;
      }
    }
    if (found) {
      all_orients[e] = oprog;
    }
    else {
      unique_orients.push_back(orient);
      all_orients[e] = unique_orients.size()-1;
    }
  }
  
  //for (size_t grp=0; grp<groups[block].size(); ++grp) {
  //groups[block][grp]->storeAll = false;
  Kokkos::View<LO*,AssemblyDevice> index("basis database index",num_phase_elem);
  auto index_host = create_mirror_view(index);
  
  // Get the Jacobian for this group
  DRV jacobian("jacobian", num_phase_elem, numip, dimension, dimension);
  Kokkos::View<LO*,AssemblyDevice> elemIDs("element ids",num_phase_elem);
  auto elemIDs_host = create_mirror_view(elemIDs);
  for (size_type e=0; e<num_phase_elem; ++e) {
    elemIDs_host(e) = e;
  }
  deep_copy(elemIDs, elemIDs_host);
  
  disc->getPhaseJacobian(groupData[block], elemIDs, jacobian);
  auto jacobian_host = create_mirror_view(jacobian);
  deep_copy(jacobian_host,jacobian);
  
  // Get the measures for this group
  DRV measure("measure", num_phase_elem);
  disc->getPhaseMeasure(groupData[block], jacobian, measure);
  auto measure_host = create_mirror_view(measure);
  deep_copy(measure_host,measure);
  bool store_anyway = false;
  if (num_phase_elem < 10) {
    store_anyway = true;
  }
  for (size_t e=0; e<num_phase_elem; ++e) {
    bool found = false;
    size_t prog = 0;
    
    //ScalarT refmeas = std::pow(measure_host(e),1.0/dimension);
    
    while (!found && prog<first_users.size()) {
      //size_t refgrp = first_users[prog].first;
      size_t refelem = first_users[prog].second;
      
      // Check #1: element orientations
      size_t orient = all_orients[e];
      size_t reforient = all_orients[refelem];
      if (ignore_orientations || orient == reforient) {
        
        // Check #2: element measures
        ScalarT diff = std::abs(measure_host(e)-db_measures[prog]);
        
        if (std::abs(diff/db_measures[prog])<database_TOL) { // abs(measure) is probably unnecessary here
          
          // Check #3: element Jacobians
          size_type pt = 0;
          bool ruled_out = false;
          while (pt<numip && !ruled_out) {
            ScalarT fronorm = 0.0;
            ScalarT frodiff = 0.0;
            ScalarT diff = 0.0;
            for (size_type d0=0; d0<jacobian_host.extent(2); ++d0) {
              for (size_type d1=0; d1<jacobian_host.extent(3); ++d1) {
                diff = jacobian_host(e,pt,d0,d1)-db_jacobians[prog](pt,d0,d1);
                frodiff += diff*diff;
                fronorm += jacobian_host(e,pt,d0,d1)*jacobian_host(e,pt,d0,d1);
              }
            }
            if (std::sqrt(frodiff)/std::sqrt(fronorm) > database_TOL) {
              ruled_out = true;
            }
            pt++;
          }
          
          if (!ruled_out) {
            found = true;
            index_host(e) = prog;
          }
          else {
            ++prog;
          }
          
        }
        else {
          ++prog;
        }
      }
      else {
        ++prog;
      }
    }
    if (!found || store_anyway) {
      index_host(e) = first_users.size();
      std::pair<size_t,size_t> newuj{0,e};
      first_users.push_back(newuj);
      
      Kokkos::View<ScalarT***,HostDevice> new_jac("new db jac",numip, dimension, dimension);
      for (size_type pt=0; pt<new_jac.extent(0); ++pt) {
        for (size_type d0=0; d0<new_jac.extent(1); ++d0) {
          for (size_type d1=0; d1<new_jac.extent(2); ++d1) {
            new_jac(pt,d0,d1) = jacobian_host(e,pt,d0,d1);
          }
        }
      }
      db_jacobians.push_back(new_jac);
      db_measures.push_back(measure_host(e));
      
    }
  }
  deep_copy(index,index_host);
  
  for (size_t grp=0; grp<groups[block].size(); ++grp) {
    groups[block][grp]->phase_basis_index = index;
  }
}


/////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::identifyVolumetricIPDatabase(const size_t & block, vector<std::pair<size_t,size_t> > & first_users_x,
                                                         vector<std::pair<size_t,size_t> > & first_users_y,
                                                         vector<std::pair<size_t,size_t> > & first_users_z) {

  Teuchos::TimeMonitor localtimer(*group_database_create_timer);
  
  double database_TOL = settings->sublist("Solver").get<double>("database TOL",1.0e-10);
  
  int dimension = groupData[block]->dimension;
  size_type numip = groupData[block]->ref_ip.extent(0);
  
  vector<vector<ScalarT> > db_x, db_y, db_z;

  bool use_simple_mesh = settings->sublist("Mesh").get<bool>("use simple mesh",false);
  if (use_simple_mesh) {
    if (dimension == 2) {
      int NX = settings->sublist("Mesh").get("NX",20);
      int prog = 0;
      size_t grp = 0;
      while (prog<NX && grp<groups[block].size()) {
        auto elems = groups[block][grp]->localElemID;
        for (size_type e=0; e<elems.size(); ++e) {
          auto el = elems(e);
          if (el<NX) {
            std::pair<size_t,size_t> newuj{grp,e};
            first_users_x.push_back(newuj);
            ++prog;
          }
        }
        ++grp;
      }
      

      int NY = settings->sublist("Mesh").get("NY",20);
      prog = 0;
      grp = 0;
      while (prog<NY && grp<groups[block].size()) {
        auto elems = groups[block][grp]->localElemID;
        if (prog*NX >= elems(0) && elems(elems.extent(0)-1) >= (prog)*NX) {
          for (size_type e=0; e<elems.size(); ++e) {
            auto el = elems(e);
            if (el == prog*NX) {
              std::pair<size_t,size_t> newuj{grp,e};
              first_users_y.push_back(newuj);
              ++prog;
            }
          }
        }
        else {
          ++grp;
        }
      }
      

      for (size_t grp=0; grp<groups[block].size(); ++grp) {
        size_t numElem = groups[block][grp]->numElem;
        auto elemindex = groups[block][grp]->localElemID;
          
        {
          Kokkos::View<LO*,AssemblyDevice> index("ip x database index",numElem);
          for (size_type e=0; e<elemindex.extent(0); ++e) {
            index(e) = elemindex(e) % NX;
          }
          groups[block][grp]->ip_x_index = index;
        }
        {
          Kokkos::View<LO*,AssemblyDevice> index("ip y database index",numElem);
          for (size_type e=0; e<elemindex.extent(0); ++e) {
            index(e) = std::floor(elemindex(e)/NX);
          }
          groups[block][grp]->ip_y_index = index;
        }
      }
    }
  }
  else {
  for (size_t grp=0; grp<groups[block].size(); ++grp) {
    size_t numElem = groups[block][grp]->numElem;
    
    vector<View_Sc2> newip;
    if (groups[block][grp]->have_nodes) {
      disc->getPhysicalIntegrationPts(groupData[block], groups[block][grp]->nodes, newip);
    }
    else {
      disc->getPhysicalIntegrationPts(groupData[block], groups[block][grp]->localElemID, newip);
    }
    
    // Identify database for x
    {
      auto newip_host = create_mirror_view(newip[0]);
      deep_copy(newip_host, newip[0]);
      Kokkos::View<LO*,AssemblyDevice> index("ip x database index",numElem);
      auto index_host = create_mirror_view(index);

      for (size_t e=0; e<groups[block][grp]->numElem; ++e) {
        bool found = false;
        size_t prog = 0;
        
        while (!found && prog<first_users_x.size()) {
          
          // Check #1: x pts
          size_type pt = 0;
          bool ruled_out = false;
          while (pt<numip && !ruled_out) {
            ScalarT frodiff = 0.0;
            ScalarT diff = 0.0;
            diff = newip_host(e,pt)-db_x[prog][pt];
            frodiff += diff*diff;
            if (std::sqrt(frodiff) > database_TOL) {
              ruled_out = true;
            }
            pt++;
          }
            
          if (!ruled_out) {
            found = true;
            index_host(e) = prog;
          }
          else {
            ++prog;
          }
        }
      
        if (!found) {
          index_host(e) = first_users_x.size();
          std::pair<size_t,size_t> newuj{grp,e};
          first_users_x.push_back(newuj);
        
          vector<ScalarT> newpts(numip);
          for (size_t pt=0; pt<numip; ++pt) {
            newpts[pt] = newip_host(e,pt);
          }
          db_x.push_back(newpts);
        }
      }
    
      deep_copy(index,index_host);
      groups[block][grp]->ip_x_index = index;
    }
    
    // Identify database for y
    if (dimension > 1) {
      auto newip_host = create_mirror_view(newip[1]);
      deep_copy(newip_host, newip[1]);
      Kokkos::View<LO*,AssemblyDevice> index("ip y database index",numElem);
      auto index_host = create_mirror_view(index);

      for (size_t e=0; e<groups[block][grp]->numElem; ++e) {
        bool found = false;
        size_t prog = 0;
        
        while (!found && prog<first_users_y.size()) {
          
          // Check #1: y pts
          size_type pt = 0;
          bool ruled_out = false;
          while (pt<numip && !ruled_out) {
            ScalarT frodiff = 0.0;
            ScalarT diff = 0.0;
            diff = newip_host(e,pt)-db_y[prog][pt];
            frodiff += diff*diff;
            if (std::sqrt(frodiff) > database_TOL) {
              ruled_out = true;
            }
            pt++;
          }
            
          if (!ruled_out) {
            found = true;
            index_host(e) = prog;
          }
          else {
            ++prog;
          }
        }
      
        if (!found) {
          index_host(e) = first_users_y.size();
          std::pair<size_t,size_t> newuj{grp,e};
          first_users_y.push_back(newuj);
        
          vector<ScalarT> newpts(numip);
          for (size_t pt=0; pt<numip; ++pt) {
            newpts[pt] = newip_host(e,pt);
          }
          db_y.push_back(newpts);
        }
      }
    
      deep_copy(index,index_host);
      groups[block][grp]->ip_y_index = index;
    }

    // Identify database for z
    if (dimension > 2) {
      auto newip_host = create_mirror_view(newip[2]);
      deep_copy(newip_host, newip[2]);
      Kokkos::View<LO*,AssemblyDevice> index("ip z database index",numElem);
      auto index_host = create_mirror_view(index);

      for (size_t e=0; e<groups[block][grp]->numElem; ++e) {
        bool found = false;
        size_t prog = 0;
        
        while (!found && prog<first_users_z.size()) {
          
          // Check #1: y pts
          size_type pt = 0;
          bool ruled_out = false;
          while (pt<numip && !ruled_out) {
            ScalarT frodiff = 0.0;
            ScalarT diff = 0.0;
            diff = newip_host(e,pt)-db_z[prog][pt];
            frodiff += diff*diff;
            if (std::sqrt(frodiff) > database_TOL) {
              ruled_out = true;
            }
            pt++;
          }
            
          if (!ruled_out) {
            found = true;
            index_host(e) = prog;
          }
          else {
            ++prog;
          }
        }
      
        if (!found) {
          index_host(e) = first_users_z.size();
          std::pair<size_t,size_t> newuj{grp,e};
          first_users_z.push_back(newuj);
        
          vector<ScalarT> newpts(numip);
          for (size_t pt=0; pt<numip; ++pt) {
            newpts[pt] = newip_host(e,pt);
          }
          db_z.push_back(newpts);
        }
      }
    
      deep_copy(index,index_host);
      groups[block][grp]->ip_z_index = index;
    }


  }
  }
}

/////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::buildVolumetricDatabase(const size_t & block, vector<std::pair<size_t,size_t> > & first_users) {
  
  Teuchos::TimeMonitor localtimer(*group_database_basis_timer);
  
  using namespace std;

  int dimension = groupData[block]->dimension;
  
  size_t database_numElem = first_users.size();
  DRV database_nodes("nodes for the database",database_numElem, mesh->num_nodes_per_elem, dimension);
  //Kokkos::DynRankView<Intrepid2::Orientation,PHX::Device> database_orientation("database orientations",database_numElem);
  View_Sc2 database_wts("physical wts",database_numElem, groupData[block]->ref_ip.extent(0));
  Kokkos::View<LO*,AssemblyDevice> database_ids("database local elem ids", database_numElem);
  //auto database_nodes_host = create_mirror_view(database_nodes);
  auto database_ids_host = create_mirror_view(database_ids);
  //auto database_orientation_host = create_mirror_view(database_orientation);
  auto database_wts_host = create_mirror_view(database_wts);
  
  vector<View_Sc2::host_mirror_type> grp_wts_host(groups[block].size());
  vector<Kokkos::View<LO*,AssemblyDevice>::host_mirror_type> grp_ids_host(groups[block].size());
  for (size_t e=0; e<first_users.size(); ++e) {
    size_t refgrp = first_users[e].first;
    size_t refelem = first_users[e].second;
    
    // Get the nodes on the host
    //DRV nodes = mesh->getMyNodes(block, groups[block][refgrp]->localElemID);
    //auto nodes_host = create_mirror_view(nodes);
    //deep_copy(nodes_host, nodes);
    
    //for (size_type node=0; node<database_nodes.extent(1); ++node) {
    //  for (size_type dim=0; dim<database_nodes.extent(2); ++dim) {
    //    database_nodes_host(e,node,dim) = nodes_host(refelem,node,dim);
    //  }
    //}
    
    // Get the orientations on the host
    //auto orientations_host = create_mirror_view(groups[block][refgrp]->orientation);
    //deep_copy(orientations_host, groups[block][refgrp]->orientation);
    //database_orientation_host(e) = orientations_host(refelem);
    
    // Get the wts on the host, once per reference group
    if (grp_ids_host[refgrp].extent(0) == 0) {
      grp_ids_host[refgrp] = create_mirror_view_and_copy(HostMem(), groups[block][refgrp]->localElemID);
      View_Sc2 twts("temp physical wts",groups[block][refgrp]->numElem, database_wts.extent(1));
      vector<View_Sc2> tmpip;
      disc->getPhysicalIntegrationData(groupData[block], groups[block][refgrp]->localElemID, tmpip, twts);
      grp_wts_host[refgrp] = create_mirror_view_and_copy(HostMem(), twts);
    }
    database_ids_host(e) = grp_ids_host[refgrp](refelem);
    
    for (size_type pt=0; pt<database_wts_host.extent(1); ++pt) {
      database_wts_host(e,pt) = grp_wts_host[refgrp](refelem,pt);
    }
    
  }
  
  //deep_copy(database_nodes, database_nodes_host);
  deep_copy(database_ids, database_ids_host);
  //deep_copy(database_orientation, database_orientation_host);
  deep_copy(database_wts, database_wts_host);
  groupData[block]->database_wts = database_wts;
  
  vector<View_Sc4> tbasis, tbasis_grad, tbasis_curl, tbasis_nodes;
  vector<View_Sc3> tbasis_div;
  
  disc->getPhysicalVolumetricBasis(groupData[block], database_ids,
                                   tbasis, tbasis_grad, tbasis_curl,
                                   tbasis_div, tbasis_nodes, true);
  groupData[block]->database_basis = tbasis;
  groupData[block]->database_basis_grad = tbasis_grad;
  groupData[block]->database_basis_div = tbasis_div;
  groupData[block]->database_basis_curl = tbasis_curl;
  if constexpr (!on_host<AssemblyMem>) {
    this->buildTensorResidualData(block, database_ids);
  }
  
  if (groupData[block]->build_face_terms) {
    for (size_type side=0; side<groupData[block]->num_sides; side++) {
      vector<View_Sc4> face_basis, face_basis_grad;
      
      disc->getPhysicalFaceBasis(groupData[block], side, database_ids,
                                 face_basis, face_basis_grad);
      
      groupData[block]->database_face_basis.push_back(face_basis);
      groupData[block]->database_face_basis_grad.push_back(face_basis_grad);
    }
    
  }
  
  /////////////////////////////////////////////////////////////////////////////
  // Step 3b: database of mass matrices while we have basis and wts
  /////////////////////////////////////////////////////////////////////////////
  
  // Create a database of mass matrices
  if (groupData[block]->use_mass_database) {

    size_t database_numElem = first_users.size();
    for (size_t set=0; set<physics->set_names.size(); ++set) {
      View_Sc3 mass("local mass",database_numElem, groups[block][0]->LIDs[set].extent(1),
                    groups[block][0]->LIDs[set].extent(1));
      
      auto offsets = wkset[block]->set_offsets[set];
      auto numDOF = groupData[block]->set_num_dof[set];
      
      bool use_sparse_quad = settings->sublist("Solver").get<bool>("use sparsifying mass quadrature",false);
      bool include_high_order = false;

      for (size_type n=0; n<numDOF.extent(0); n++) {
        string btype = wkset[block]->basis_types[wkset[block]->set_usebasis[set][n]];
        
        vector<vector<string> > qrules;

        if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
          // throw an error
        }
        else if (btype.substr(0,4) == "HDIV") {
          //vector<string> qrule1 = {"GAUSS","GAUSS","GAUSS"};
          //qrules.push_back(qrule1);
          //vector<string> qrule2 = {"GAUSS-LOBATTO","GAUSS","GAUSS"};
          //qrules.push_back(qrule2);
          //vector<string> qrule3 = {"GAUSS","GAUSS-LOBATTO","GAUSS"};
          //qrules.push_back(qrule3);
          //vector<string> qrule4 = {"GAUSS","GAUSS","GAUSS-LOBATTO"};
          //qrules.push_back(qrule4);
        }
        else if (btype.substr(0,5) == "HCURL") {
          vector<string> qrule1 = {"GAUSS-LOBATTO","GAUSS-LOBATTO","GAUSS-LOBATTO"};
          qrules.push_back(qrule1);
          //vector<string> qrule2 = {"GAUSS","GAUSS-LOBATTO","GAUSS-LOBATTO"};
          //qrules.push_back(qrule2);
          //vector<string> qrule3 = {"GAUSS-LOBATTO","GAUSS","GAUSS-LOBATTO"};
          //qrules.push_back(qrule3);
          //vector<string> qrule4 = {"GAUSS-LOBATTO","GAUSS-LOBATTO","GAUSS"};
          //qrules.push_back(qrule4);
        }
        else {
         // throw an error
        }

        if (use_sparse_quad && qrules.size() > 0) {
          ScalarT mwt = physics->mass_wts[set][block][n];
          View_Sc4 cbasis = tbasis[wkset[block]->set_usebasis[set][n]];
          
          View_Sc3 mass_sparse("local mass", mass.extent(0), cbasis.extent(1), cbasis.extent(1));
          
          if (include_high_order) {
            auto cwts = database_wts;
          //for (size_type n=0; n<numDOF.extent(0); n++) {
            ScalarT mwt = physics->mass_wts[set][block][n];
            View_Sc4 cbasis = tbasis[wkset[block]->set_usebasis[set][n]];
            string btype = wkset[block]->basis_types[wkset[block]->set_usebasis[set][n]];
            auto off = subview(offsets,n,ALL());
            if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
                for (size_type i=0; i<cbasis.extent(1); i++ ) {
                  for (size_type j=0; j<cbasis.extent(1); j++ ) {
                    for (size_type k=0; k<cbasis.extent(2); k++ ) {
                      mass_sparse(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k)*mwt;
                    }
                  }
                }
              });
            }
            else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
                for (size_type i=0; i<cbasis.extent(1); i++ ) {
                  for (size_type j=0; j<cbasis.extent(1); j++ ) {
                    for (size_type k=0; k<cbasis.extent(2); k++ ) {
                      for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                        mass_sparse(e,off(i),off(j)) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k)*mwt;
                      }
                    }
                  }
                }
              });
            }
          //}
          }
          for (size_t q=0; q<qrules.size(); ++q) {
            vector<string> qrule = qrules[q];
            DRV cwts;
            DRV cbasis = disc->evaluateBasisNewQuadrature(groupData[block], block, wkset[block]->set_usebasis[set][n], qrule,
                                                          database_ids, cwts);

            View_Sc3 newmass("local mass", mass.extent(0), cbasis.extent(1), cbasis.extent(1));
              
            parallel_for("Group get mass",
                         RangePolicy<AssemblyExec>(0,mass.extent(0)),
                         MRHYDE_LAMBDA (const size_type e ) {
              for (size_type i=0; i<cbasis.extent(1); i++ ) {
                for (size_type j=0; j<cbasis.extent(1); j++ ) {
                  for (size_type k=0; k<cbasis.extent(2); k++ ) {
                    for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                      newmass(e,i,j) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k)*mwt;
                    }
                  }
                }
              }
            });
            if (q==0 && !include_high_order) { // first qrule is the base rule
              deep_copy(mass_sparse,newmass);
            }
            else { // see if any alternative rules are better for each entry
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
            
                for (size_type i=0; i<newmass.extent(1); i++ ) {
                  for (size_type j=0; j<newmass.extent(2); j++ ) {
                    if (i==j) {
                      if (newmass(e,i,j) > mass_sparse(e,i,j)) { // not using abs since always positive
                        mass_sparse(e,i,j) = newmass(e,i,j);
                      }
                    }
                    else {
                      if (abs(newmass(e,i,j)) < abs(mass_sparse(e,i,j))) {
                        mass_sparse(e,i,j) = newmass(e,i,j);
                      }
                    }
                  }
                }
              });
            }
          }
          
          // Permute the entries in mass matrix using the offsets
          auto off = subview(offsets,n,ALL());
          parallel_for("Group get mass",
                       RangePolicy<AssemblyExec>(0,mass.extent(0)),
                       MRHYDE_LAMBDA (const size_type e ) {
            for (size_type i=0; i<mass_sparse.extent(1); i++ ) {
              for (size_type j=0; j<mass_sparse.extent(2); j++ ) {
                mass(e,off(i),off(j)) = mass_sparse(e,i,j);
              }
            }
          });
        }
      
        else {
          auto cwts = database_wts;
          //for (size_type n=0; n<numDOF.extent(0); n++) {
            ScalarT mwt = physics->mass_wts[set][block][n];
            View_Sc4 cbasis = tbasis[wkset[block]->set_usebasis[set][n]];
            string btype = wkset[block]->basis_types[wkset[block]->set_usebasis[set][n]];
            auto off = subview(offsets,n,ALL());
            if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
                for (size_type i=0; i<cbasis.extent(1); i++ ) {
                  for (size_type j=0; j<cbasis.extent(1); j++ ) {
                    for (size_type k=0; k<cbasis.extent(2); k++ ) {
                      mass(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k)*mwt;
                    }
                  }
                }
              });
            }
            else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
                for (size_type i=0; i<cbasis.extent(1); i++ ) {
                  for (size_type j=0; j<cbasis.extent(1); j++ ) {
                    for (size_type k=0; k<cbasis.extent(2); k++ ) {
                      for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                        mass(e,off(i),off(j)) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k)*mwt;
                      }
                    }
                  }
                }
              });
            }
          //}
        }
      }
      
      bool use_sparse = settings->sublist("Solver").get<bool>("sparse mass format",false);
      if (use_sparse) {
        ScalarT tol = settings->sublist("Solver").get<double>("sparse mass TOL",1.0e-10);
        Teuchos::RCP<Sparse3DView> sparse_mass = Teuchos::rcp( new Sparse3DView(mass,tol) );
        groupData[block]->sparse_database_mass.push_back(sparse_mass);
        groupData[block]->use_sparse_mass = true;
        cout << " - Processor " << comm->getRank() << ": Sparse mass format savings on " << blocknames[block] << ": "
             << (100.0 - 100.0*((double)sparse_mass->size()/(double)mass.size())) << "%" << endl;
      }
      //else {
        groupData[block]->database_mass.push_back(mass);
      //}

      bool write_matrices_to_file = false;
      if (write_matrices_to_file) {
        std::stringstream ss;
        ss << set;
        string filename = "mass_matrices." + ss.str() + ".out";
        KokkosTools::printToFile(mass,filename);
      }
    }
  }
}


/////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::buildVolumetricIPDatabase(const size_t & block, vector<std::pair<size_t,size_t> > & first_users_x,
                                                      vector<std::pair<size_t,size_t> > & first_users_y,
                                                      vector<std::pair<size_t,size_t> > & first_users_z) {
  
  Teuchos::TimeMonitor localtimer(*group_database_basis_timer);
  
  using namespace std;

  int dimension = groupData[block]->dimension;
  size_type numip = groupData[block]->ref_ip.extent(0);
  
  // Build x ip database
  {
    size_t database_numElem = first_users_x.size();
    Kokkos::View<ScalarT**,AssemblyDevice> database_x("database x ip", database_numElem, numip);
    auto database_x_host = create_mirror_view(database_x);

    for (size_t e=0; e<first_users_x.size(); ++e) {
      size_t refgrp = first_users_x[e].first;
      size_t refelem = first_users_x[e].second;
    
      View_Sc2 twts("temp physical wts",groups[block][refgrp]->numElem, numip);
      vector<View_Sc2> newip;
      disc->getPhysicalIntegrationData(groupData[block], groups[block][refgrp]->localElemID, newip, twts);
      auto newip_x_host = create_mirror_view(newip[0]);
      deep_copy(newip_x_host, newip[0]);
      for (size_type pt=0; pt<newip_x_host.extent(1); ++pt) {
        database_x_host(e,pt) = newip_x_host(refelem,pt);
      }
    }
    deep_copy(database_x, database_x_host);
    groupData[block]->database_x = database_x;
  }

  // Build y ip database
  if (dimension > 1) {
    size_t database_numElem = first_users_y.size();
    Kokkos::View<ScalarT**,AssemblyDevice> database_y("database y ip", database_numElem, numip);
    auto database_y_host = create_mirror_view(database_y);

    for (size_t e=0; e<first_users_y.size(); ++e) {
      size_t refgrp = first_users_y[e].first;
      size_t refelem = first_users_y[e].second;
    
      View_Sc2 twts("temp physical wts",groups[block][refgrp]->numElem, numip);
      vector<View_Sc2> newip;
      disc->getPhysicalIntegrationData(groupData[block], groups[block][refgrp]->localElemID, newip, twts);
      auto newip_y_host = create_mirror_view(newip[1]);
      deep_copy(newip_y_host, newip[1]);
      for (size_type pt=0; pt<newip_y_host.extent(1); ++pt) {
        database_y_host(e,pt) = newip_y_host(refelem,pt);
      }
    }
    deep_copy(database_y, database_y_host);
    groupData[block]->database_y = database_y;
  }

  // Build z ip database
  if (dimension > 2) {
    size_t database_numElem = first_users_z.size();
    Kokkos::View<ScalarT**,AssemblyDevice> database_z("database z ip", database_numElem, numip);
    auto database_z_host = create_mirror_view(database_z);

    for (size_t e=0; e<first_users_z.size(); ++e) {
      size_t refgrp = first_users_z[e].first;
      size_t refelem = first_users_z[e].second;
    
      View_Sc2 twts("temp physical wts",groups[block][refgrp]->numElem, numip);
      vector<View_Sc2> newip;
      disc->getPhysicalIntegrationData(groupData[block], groups[block][refgrp]->localElemID, newip, twts);
      auto newip_z_host = create_mirror_view(newip[2]);
      deep_copy(newip_z_host, newip[2]);
      for (size_type pt=0; pt<newip_z_host.extent(1); ++pt) {
        database_z_host(e,pt) = newip_z_host(refelem,pt);
      }
    }
    deep_copy(database_z, database_z_host);
    groupData[block]->database_z = database_z;
  }
  
}

/////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::buildBoundaryDatabase(const size_t & block, vector<std::pair<size_t,size_t> > & first_boundary_users) {
  
  //int dimension = groupData[block]->dimension;
  size_type numsideip = groupData[block]->ref_side_ip[0].extent(0);
  
  size_t database_boundary_numElem = first_boundary_users.size();
  vector<View_Sc4> bbasis, bbasis_grad;
  for (size_t i=0; i<groupData[block]->basis_pointers.size(); i++) {
    int numb = groupData[block]->basis_pointers[i]->getCardinality();
    View_Sc4 basis_vals, basis_grad_vals;
    if (groupData[block]->basis_types[i].substr(0,5) == "HGRAD"){
      basis_vals = View_Sc4("basis vals",database_boundary_numElem,numb,numsideip,1);
      basis_grad_vals = View_Sc4("basis vals",database_boundary_numElem,numb,numsideip,groupData[block]->dimension);
    }
    else if (groupData[block]->basis_types[i].substr(0,4) == "HVOL"){ // does not require orientations
      basis_vals = View_Sc4("basis vals",database_boundary_numElem,numb,numsideip,1);
    }
    else if (groupData[block]->basis_types[i].substr(0,5) == "HFACE"){
      basis_vals = View_Sc4("basis vals",database_boundary_numElem,numb,numsideip,1);
    }
    else if (groupData[block]->basis_types[i].substr(0,4) == "HDIV"){
      basis_vals = View_Sc4("basis vals",database_boundary_numElem,numb,numsideip,groupData[block]->dimension);
    }
    else if (groupData[block]->basis_types[i].substr(0,5) == "HCURL"){
      basis_vals = View_Sc4("basis vals",database_boundary_numElem,numb,numsideip,groupData[block]->dimension);
    }
    bbasis.push_back(basis_vals);
    bbasis_grad.push_back(basis_grad_vals);
  }
  for (size_t e=0; e<first_boundary_users.size(); ++e) {
    size_t refgrp = first_boundary_users[e].first;
    size_t refelem = first_boundary_users[e].second;
    
    Kokkos::View<LO*,AssemblyDevice> database_localID("tmp local elem id",1);
    Kokkos::deep_copy(database_localID, Kokkos::subview(boundary_groups[block][refgrp]->localElemID, std::make_pair(refelem, refelem+1)));
    
    // Boundary group localElemIDs are process-local (not block-local), so use the
    // nodes and orientations stored on the BoundaryGroup rather than looking them up by ID
    DRV nodes = boundary_groups[block][refgrp]->nodes;
    DRV database_bnodes("nodes for the database", 1, nodes.extent(1), nodes.extent(2));
    Kokkos::DynRankView<Intrepid2::Orientation,PHX::Device> database_borientation("database orientations", 1);

    auto database_bnodes_host = create_mirror_view(database_bnodes);
    auto database_borientation_host = create_mirror_view(database_borientation);

    LO localSideID = boundary_groups[block][refgrp]->localSideID;
    // Get the nodes on the host
    auto nodes_host = create_mirror_view(nodes);
    deep_copy(nodes_host, nodes);

    for (size_type node=0; node<database_bnodes.extent(1); ++node) {
      for (size_type dim=0; dim<database_bnodes.extent(2); ++dim) {
        database_bnodes_host(0,node,dim) = nodes_host(refelem,node,dim);
      }
    }
    deep_copy(database_bnodes, database_bnodes_host);

    // Get the orientations on the host
    auto orientations_host = create_mirror_view(boundary_groups[block][refgrp]->orientation);
    deep_copy(orientations_host, boundary_groups[block][refgrp]->orientation);
    database_borientation_host(0) = orientations_host(refelem);
    deep_copy(database_borientation, database_borientation_host);

    vector<View_Sc4> tbasis, tbasis_grad, tbasis_curl;
    vector<View_Sc3> tbasis_div;
    disc->getPhysicalBoundaryBasis(groupData[block], database_bnodes, localSideID, database_borientation,
                                   tbasis, tbasis_grad, tbasis_curl, tbasis_div);
    
    for (size_t i=0; i<groupData[block]->basis_pointers.size(); i++) {
      auto tbasis_slice = subview(tbasis[i],0,ALL(),ALL(),ALL());
      auto bbasis_slice = subview(bbasis[i],e,ALL(),ALL(),ALL());
      deep_copy(bbasis_slice, tbasis_slice);
    }
  }
  
  groupData[block]->database_side_basis = bbasis;
  groupData[block]->database_side_basis_grad = bbasis_grad;
  
  
}

/////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::buildPhaseVolumetricDatabase(const size_t & block, vector<std::pair<size_t,size_t> > & first_users) {
  
  Teuchos::TimeMonitor localtimer(*group_database_basis_timer);
  
  using namespace std;

  //int dimension = groupData[block]->phase_dimension;
  int phase_numElem = mesh->getNumPhaseElements();
  size_t database_numElem = first_users.size();
  
  //DRV database_nodes("nodes for the database",database_numElem, mesh->num_phase_nodes_per_elem, dimension);
  //Kokkos::DynRankView<Intrepid2::Orientation,PHX::Device> database_orientation("database orientations",database_numElem);
  View_Sc2 database_wts("physical wts",database_numElem, groupData[block]->phase_ref_ip.extent(0));
  Kokkos::View<LO*,AssemblyDevice> database_ids("database local elem ids", database_numElem);
  //auto database_nodes_host = create_mirror_view(database_nodes);
  auto database_ids_host = create_mirror_view(database_ids);
  //auto database_orientation_host = create_mirror_view(database_orientation);
  auto database_wts_host = create_mirror_view(database_wts);
  
  for (size_t e=0; e<first_users.size(); ++e) {
    //size_t refgrp = first_users[e].first;
    size_t refelem = first_users[e].second;
    
    database_ids_host(e) = refelem; //groups[block][refgrp]->localElemID(refelem);
    
    // Get the wts on the host
    View_Sc2 twts("temp physical wts", phase_numElem, database_wts.extent(1));
    vector<View_Sc2> tmpip;
    Kokkos::View<LO*,AssemblyDevice> elemIDs("element ids",phase_numElem);
    auto elemIDs_host = create_mirror_view(elemIDs);
    for (size_type e=0; e<phase_numElem; ++e) {
      elemIDs_host(e) = e;
    }
    deep_copy(elemIDs, elemIDs_host);
    
    disc->getPhaseIntegrationData(groupData[block], elemIDs, tmpip, twts);
    
    //auto wts_host = groups[block][refgrp]->wts;
    auto wts_host = create_mirror_view(twts);
    deep_copy(wts_host, twts);
    
    for (size_type pt=0; pt<database_wts_host.extent(1); ++pt) {
      database_wts_host(e,pt) = wts_host(refelem,pt);
    }
    
  }
  
  //deep_copy(database_nodes, database_nodes_host);
  deep_copy(database_ids, database_ids_host);
  //deep_copy(database_orientation, database_orientation_host);
  deep_copy(database_wts, database_wts_host);
  groupData[block]->database_wts = database_wts;
  
  vector<View_Sc4> tbasis, tbasis_grad, tbasis_curl;
  vector<View_Sc3> tbasis_div;
  
  disc->getPhaseVolumetricBasis(groupData[block], database_ids,
                                tbasis, tbasis_grad, tbasis_curl,
                                tbasis_div, true);
  groupData[block]->phase_database_basis = tbasis;
  groupData[block]->phase_database_basis_grad = tbasis_grad;
  groupData[block]->phase_database_basis_div = tbasis_div;
  groupData[block]->phase_database_basis_curl = tbasis_curl;
  
  /////////////////////////////////////////////////////////////////////////////
  // Step 3b: database of mass matrices while we have basis and wts
  /////////////////////////////////////////////////////////////////////////////
  
  /*
  // Create a database of mass matrices
  if (groupData[block]->use_mass_database) {

    size_t database_numElem = first_users.size();
    for (size_t set=0; set<physics->set_names.size(); ++set) {
      View_Sc3 mass("local mass",database_numElem, groups[block][0]->LIDs[set].extent(1),
                    groups[block][0]->LIDs[set].extent(1));
      
      auto offsets = wkset[block]->set_offsets[set];
      auto numDOF = groupData[block]->set_num_dof[set];
      
      bool use_sparse_quad = settings->sublist("Solver").get<bool>("use sparsifying mass quadrature",false);
      bool include_high_order = false;

      for (size_type n=0; n<numDOF.extent(0); n++) {
        string btype = wkset[block]->basis_types[wkset[block]->set_usebasis[set][n]];
        
        vector<vector<string> > qrules;

        if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
          // throw an error
        }
        else if (btype.substr(0,4) == "HDIV") {
          //vector<string> qrule1 = {"GAUSS","GAUSS","GAUSS"};
          //qrules.push_back(qrule1);
          //vector<string> qrule2 = {"GAUSS-LOBATTO","GAUSS","GAUSS"};
          //qrules.push_back(qrule2);
          //vector<string> qrule3 = {"GAUSS","GAUSS-LOBATTO","GAUSS"};
          //qrules.push_back(qrule3);
          //vector<string> qrule4 = {"GAUSS","GAUSS","GAUSS-LOBATTO"};
          //qrules.push_back(qrule4);
        }
        else if (btype.substr(0,5) == "HCURL") {
          vector<string> qrule1 = {"GAUSS-LOBATTO","GAUSS-LOBATTO","GAUSS-LOBATTO"};
          qrules.push_back(qrule1);
          //vector<string> qrule2 = {"GAUSS","GAUSS-LOBATTO","GAUSS-LOBATTO"};
          //qrules.push_back(qrule2);
          //vector<string> qrule3 = {"GAUSS-LOBATTO","GAUSS","GAUSS-LOBATTO"};
          //qrules.push_back(qrule3);
          //vector<string> qrule4 = {"GAUSS-LOBATTO","GAUSS-LOBATTO","GAUSS"};
          //qrules.push_back(qrule4);
        }
        else {
         // throw an error
        }

        if (use_sparse_quad && qrules.size() > 0) {
          ScalarT mwt = physics->mass_wts[set][block][n];
          View_Sc4 cbasis = tbasis[wkset[block]->set_usebasis[set][n]];
          
          View_Sc3 mass_sparse("local mass", mass.extent(0), cbasis.extent(1), cbasis.extent(1));
          
          if (include_high_order) {
            auto cwts = database_wts;
          //for (size_type n=0; n<numDOF.extent(0); n++) {
            ScalarT mwt = physics->mass_wts[set][block][n];
            View_Sc4 cbasis = tbasis[wkset[block]->set_usebasis[set][n]];
            string btype = wkset[block]->basis_types[wkset[block]->set_usebasis[set][n]];
            auto off = subview(offsets,n,ALL());
            if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
                for (size_type i=0; i<cbasis.extent(1); i++ ) {
                  for (size_type j=0; j<cbasis.extent(1); j++ ) {
                    for (size_type k=0; k<cbasis.extent(2); k++ ) {
                      mass_sparse(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k)*mwt;
                    }
                  }
                }
              });
            }
            else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
                for (size_type i=0; i<cbasis.extent(1); i++ ) {
                  for (size_type j=0; j<cbasis.extent(1); j++ ) {
                    for (size_type k=0; k<cbasis.extent(2); k++ ) {
                      for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                        mass_sparse(e,off(i),off(j)) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k)*mwt;
                      }
                    }
                  }
                }
              });
            }
          //}
          }
          for (size_t q=0; q<qrules.size(); ++q) {
            vector<string> qrule = qrules[q];
            DRV cwts;
            DRV cbasis = disc->evaluateBasisNewQuadrature(groupData[block], block, wkset[block]->set_usebasis[set][n], qrule,
                                                          database_ids, cwts);

            View_Sc3 newmass("local mass", mass.extent(0), cbasis.extent(1), cbasis.extent(1));
              
            parallel_for("Group get mass",
                         RangePolicy<AssemblyExec>(0,mass.extent(0)),
                         MRHYDE_LAMBDA (const size_type e ) {
              for (size_type i=0; i<cbasis.extent(1); i++ ) {
                for (size_type j=0; j<cbasis.extent(1); j++ ) {
                  for (size_type k=0; k<cbasis.extent(2); k++ ) {
                    for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                      newmass(e,i,j) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k)*mwt;
                    }
                  }
                }
              }
            });
            if (q==0 && !include_high_order) { // first qrule is the base rule
              deep_copy(mass_sparse,newmass);
            }
            else { // see if any alternative rules are better for each entry
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
            
                for (size_type i=0; i<newmass.extent(1); i++ ) {
                  for (size_type j=0; j<newmass.extent(2); j++ ) {
                    if (i==j) {
                      if (newmass(e,i,j) > mass_sparse(e,i,j)) { // not using abs since always positive
                        mass_sparse(e,i,j) = newmass(e,i,j);
                      }
                    }
                    else {
                      if (abs(newmass(e,i,j)) < abs(mass_sparse(e,i,j))) {
                        mass_sparse(e,i,j) = newmass(e,i,j);
                      }
                    }
                  }
                }
              });
            }
          }
          
          // Permute the entries in mass matrix using the offsets
          auto off = subview(offsets,n,ALL());
          parallel_for("Group get mass",
                       RangePolicy<AssemblyExec>(0,mass.extent(0)),
                       MRHYDE_LAMBDA (const size_type e ) {
            for (size_type i=0; i<mass_sparse.extent(1); i++ ) {
              for (size_type j=0; j<mass_sparse.extent(2); j++ ) {
                mass(e,off(i),off(j)) = mass_sparse(e,i,j);
              }
            }
          });
        }
      
        else {
          auto cwts = database_wts;
          //for (size_type n=0; n<numDOF.extent(0); n++) {
            ScalarT mwt = physics->mass_wts[set][block][n];
            View_Sc4 cbasis = tbasis[wkset[block]->set_usebasis[set][n]];
            string btype = wkset[block]->basis_types[wkset[block]->set_usebasis[set][n]];
            auto off = subview(offsets,n,ALL());
            if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
                for (size_type i=0; i<cbasis.extent(1); i++ ) {
                  for (size_type j=0; j<cbasis.extent(1); j++ ) {
                    for (size_type k=0; k<cbasis.extent(2); k++ ) {
                      mass(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k)*mwt;
                    }
                  }
                }
              });
            }
            else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
              parallel_for("Group get mass",
                           RangePolicy<AssemblyExec>(0,mass.extent(0)),
                           MRHYDE_LAMBDA (const size_type e ) {
                for (size_type i=0; i<cbasis.extent(1); i++ ) {
                  for (size_type j=0; j<cbasis.extent(1); j++ ) {
                    for (size_type k=0; k<cbasis.extent(2); k++ ) {
                      for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                        mass(e,off(i),off(j)) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k)*mwt;
                      }
                    }
                  }
                }
              });
            }
          //}
        }
      }
      
      bool use_sparse = settings->sublist("Solver").get<bool>("sparse mass format",false);
      if (use_sparse) {
        ScalarT tol = settings->sublist("Solver").get<double>("sparse mass TOL",1.0e-10);
        Teuchos::RCP<Sparse3DView> sparse_mass = Teuchos::rcp( new Sparse3DView(mass,tol) );
        groupData[block]->sparse_database_mass.push_back(sparse_mass);
        groupData[block]->use_sparse_mass = true;
        cout << " - Processor " << comm->getRank() << ": Sparse mass format savings on " << blocknames[block] << ": "
             << (100.0 - 100.0*((double)sparse_mass->size()/(double)mass.size())) << "%" << endl;
      }
      //else {
        groupData[block]->database_mass.push_back(mass);
      //}

      bool write_matrices_to_file = false;
      if (write_matrices_to_file) {
        std::stringstream ss;
        ss << set;
        string filename = "mass_matrices." + ss.str() + ".out";
        KokkosTools::printToFile(mass,filename);
      }
    }
  }*/
}



/////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////

template<class Node>
void AssemblyManager<Node>::writeVolumetricData(const size_t & block, vector<vector<size_t>> & all_orients) {
  
  vector<vector<ScalarT> > all_meas;
  vector<vector<ScalarT> > all_fros;
  int dimension = groupData[block]->dimension;
  size_type numip = groupData[block]->ref_ip.extent(0);
  
  for (size_t grp=0; grp<groups[block].size(); ++grp) {
    
    // Get the Jacobian for this group
    DRV jacobian("jacobian", groups[block][grp]->numElem, numip, dimension, dimension);
    disc->getJacobian(groupData[block], groups[block][grp]->localElemID, jacobian);
    
    // Get the measures for this group
    DRV measure("measure", groups[block][grp]->numElem);
    disc->getMeasure(groupData[block], jacobian, measure);
    
    DRV fro("fro norm of J", groups[block][grp]->numElem);
    disc->getFrobenius(groupData[block], jacobian, fro);
    auto measure_host = Kokkos::create_mirror_view_and_copy(HostMem(), measure);
    auto jacobian_host = Kokkos::create_mirror_view_and_copy(HostMem(), jacobian);
    vector<ScalarT> currmeas;
    for (size_type e=0; e<measure.extent(0); ++e) {
      currmeas.push_back(measure_host(e));
      //currmeas.push_back(jacobian(e,0,0,0));
    }
    all_meas.push_back(currmeas);
    
    
    vector<ScalarT> currfro;
    for (size_type e=0; e<fro.extent(0); ++e) {
      ScalarT val = 0.0;
      for (size_type d1=0; d1<jacobian.extent(2); ++d1) {
        for (size_type d2=0; d2<jacobian.extent(3); ++d2) {
          for (size_type pt=0; pt<jacobian.extent(1); ++pt) {
            ScalarT cval = jacobian_host(e,pt,d1,d2) - jacobian_host(e,pt,d2,d1);
            val += cval*cval;
          }
        }
      }
      currfro.push_back(val);
      //currfro.push_back(jacobian(e,0,1,1));
    }
    all_fros.push_back(currfro);
  }
  
  if (comm->getRank() == 0) {
    
    string outfile = "jacobian_data.out";
    std::ofstream respOUT(outfile.c_str());
    respOUT.precision(16);
    
    for (size_t grp=0; grp<groups[block].size(); ++grp) {
      // Get the Jacobian for this group
      DRV jac("jacobian", groups[block][grp]->numElem, numip, dimension, dimension);
      disc->getJacobian(groupData[block], groups[block][grp]->localElemID, jac);
      
      DRV wts("jacobian", groups[block][grp]->numElem, numip);
      disc->getPhysicalWts(groupData[block], groups[block][grp]->localElemID, jac, wts);
      
      for (size_t e=0; e<groups[block][grp]->numElem; ++e) {
        /*
        ScalarT j00 = 0.0, j01 = 0.0, j02 = 0.0;
        ScalarT j10 = 0.0, j11 = 0.0, j12 = 0.0;
        ScalarT j20 = 0.0, j21 = 0.0, j22 = 0.0;
        
        for (size_type pt=0; pt<jac.extent(1); ++pt) {
          j00 += jac(e,pt,0,0)*wts(e,pt);
          j01 += jac(e,pt,0,1)*wts(e,pt);
          j02 += jac(e,pt,0,2)*wts(e,pt);
          j10 += jac(e,pt,1,0)*wts(e,pt);
          j11 += jac(e,pt,1,1)*wts(e,pt);
          j12 += jac(e,pt,1,2)*wts(e,pt);
          j20 += jac(e,pt,2,0)*wts(e,pt);
          j21 += jac(e,pt,2,1)*wts(e,pt);
          j22 += jac(e,pt,2,2)*wts(e,pt);
        }
        */

        //respOUT << j00 << ", " << j01 << ", " << j02 << ", " << j10 << ", " << j11 << ", " << j12 << ", " << j20 << ", " << j21 << ", " << j22 << endl;
        respOUT << all_orients[grp][e] << ", " << all_meas[grp][e] << ", " << all_fros[grp][e] << endl;
      }
    }
    respOUT.close();
  }
}

// ========================================================================================
// Order-2 hex E residual from 1D tables (maxwell::volumeResidualETensor)
// ========================================================================================

template<class Node>
void AssemblyManager<Node>::buildTensorResidualData(const size_t & block, Kokkos::View<LO*,AssemblyDevice> database_ids) {
  
  auto gd = groupData[block];
  gd->tensor_hex = TensorHexData();
  constexpr int p = 2, NO = p, NC = p+1, NQ = 3, NP = NQ*NQ*NQ, NE = 3*NO*NC*NC, NB = 3*NC*NO*NO;
  const size_t nk = database_ids.extent(0);
  if (gd->dimension != 3 || gd->cell_topo->getKey() != shards::Hexahedron<8>::key || nk == 0 || nk > 4096 ||
      (int)gd->ref_ip.extent(0) != NP) {
    return;
  }
  int bE = -1, bB = -1;
  for (size_t i=0; i<gd->basis_pointers.size(); ++i) {
    const string name = gd->basis_pointers[i]->getName();
    if (bE < 0 && name == "Intrepid2_HCURL_HEX_In_FEM" && gd->basis_pointers[i]->getDegree() == p) {
      bE = i;
    }
    if (bB < 0 && name == "Intrepid2_HDIV_HEX_In_FEM" && gd->basis_pointers[i]->getDegree() == p) {
      bB = i;
    }
  }
  if (bE < 0 || bB < 0) {
    return;
  }
  
  // The volume points must be the tensor product of one line rule, x fastest
  auto ip = Kokkos::create_mirror_view_and_copy(HostMem(), gd->ref_ip);
  Kokkos::DynRankView<double,HostDevice> pts("tensor 1D points", NQ, 1);
  for (int q=0; q<NQ; ++q) {
    pts(q,0) = ip(q,0);
  }
  for (int q3=0; q3<NQ; ++q3) {
    for (int q2=0; q2<NQ; ++q2) {
      for (int q1=0; q1<NQ; ++q1) {
        const int pt = q1 + NQ*(q2 + NQ*q3);
        if (ip(pt,0) != pts(q1,0) || ip(pt,1) != pts(q2,0) || ip(pt,2) != pts(q3,0)) {
          return;
        }
      }
    }
  }
  
  // The line factors Intrepid2 multiplies in Basis_HCURL_HEX_In_FEM and Basis_HDIV_HEX_In_FEM
  Intrepid2::Basis_HGRAD_LINE_Cn_FEM<HostDevice> line(p, Intrepid2::POINTTYPE_EQUISPACED);
  Intrepid2::Basis_HVOL_LINE_Cn_FEM<HostDevice> bubble(p-1, Intrepid2::POINTTYPE_GAUSS);
  Kokkos::DynRankView<double,HostDevice> lv("line values", NC, NQ), ld("line derivatives", NC, NQ, 1), bv("bubble values", NO, NQ);
  line.getValues(lv, pts, Intrepid2::OPERATOR_VALUE);
  line.getValues(ld, pts, Intrepid2::OPERATOR_GRAD);
  bubble.getValues(bv, pts, Intrepid2::OPERATOR_VALUE);
  
  // Reference values (and E curls) rebuilt from the factors, in Intrepid2's ordinal order
  vector<double> rE(NE*NP*3, 0.0), rC(NE*NP*3, 0.0), rB(NB*NP*3, 0.0);
  auto at = [](vector<double> & v, int f, int pt, int d) -> double & { return v[(f*NP + pt)*3 + d]; };
  for (int q3=0; q3<NQ; ++q3) {
    for (int q2=0; q2<NQ; ++q2) {
      for (int q1=0; q1<NQ; ++q1) {
        const int pt = q1 + NQ*(q2 + NQ*q3);
        for (int c=0; c<NC; ++c) {
          for (int b=0; b<NC; ++b) {
            for (int a=0; a<NO; ++a) {
              const int f = a + NO*(b + NC*c);
              at(rE,f,pt,0) = bv(a,q1)*lv(b,q2)*lv(c,q3);
              at(rC,f,pt,1) = bv(a,q1)*lv(b,q2)*ld(c,q3,0);
              at(rC,f,pt,2) = -bv(a,q1)*ld(b,q2,0)*lv(c,q3);
            }
          }
        }
        for (int c=0; c<NC; ++c) {
          for (int b=0; b<NO; ++b) {
            for (int a=0; a<NC; ++a) {
              const int f = 18 + a + NC*(b + NO*c);
              at(rE,f,pt,1) = lv(a,q1)*bv(b,q2)*lv(c,q3);
              at(rC,f,pt,0) = -lv(a,q1)*bv(b,q2)*ld(c,q3,0);
              at(rC,f,pt,2) = ld(a,q1,0)*bv(b,q2)*lv(c,q3);
            }
          }
        }
        for (int c=0; c<NO; ++c) {
          for (int b=0; b<NC; ++b) {
            for (int a=0; a<NC; ++a) {
              const int f = 36 + a + NC*(b + NC*c);
              at(rE,f,pt,2) = lv(a,q1)*lv(b,q2)*bv(c,q3);
              at(rC,f,pt,0) = lv(a,q1)*ld(b,q2,0)*bv(c,q3);
              at(rC,f,pt,1) = -ld(a,q1,0)*lv(b,q2)*bv(c,q3);
            }
          }
        }
        for (int c=0; c<NO; ++c) {
          for (int b=0; b<NO; ++b) {
            for (int a=0; a<NC; ++a) {
              at(rB, a + NC*(b + NO*c), pt, 0) = lv(a,q1)*bv(b,q2)*bv(c,q3);
            }
          }
        }
        for (int c=0; c<NO; ++c) {
          for (int b=0; b<NC; ++b) {
            for (int a=0; a<NO; ++a) {
              at(rB, 12 + a + NO*(b + NC*c), pt, 1) = bv(a,q1)*lv(b,q2)*bv(c,q3);
            }
          }
        }
        for (int c=0; c<NC; ++c) {
          for (int b=0; b<NO; ++b) {
            for (int a=0; a<NO; ++a) {
              at(rB, 24 + a + NO*(b + NO*c), pt, 2) = bv(a,q1)*bv(b,q2)*lv(c,q3);
            }
          }
        }
      }
    }
  }
  
  // Each key's Jacobian, constant on its element, and its orientation as a signed permutation probed through Intrepid2
  DRV nodes = disc->getMyNodes(block, database_ids);
  DRV jac("tensor jacobian", nk, NP, 3, 3), jinv("tensor jacobian inverse", nk, NP, 3, 3), jdet("tensor jacobian det", nk, NP);
  Intrepid2::CellTools<PHX::Device::execution_space>::setJacobian(jac, gd->ref_ip, nodes, *(gd->cell_topo));
  Intrepid2::CellTools<PHX::Device::execution_space>::setJacobianDet(jdet, jac);
  Intrepid2::CellTools<PHX::Device::execution_space>::setJacobianInv(jinv, jac);
  auto jac_h = Kokkos::create_mirror_view_and_copy(HostMem(), jac);
  auto jinv_h = Kokkos::create_mirror_view_and_copy(HostMem(), jinv);
  auto jdet_h = Kokkos::create_mirror_view_and_copy(HostMem(), jdet);
  Kokkos::DynRankView<Intrepid2::Orientation,PHX::Device> ort("tensor orientations", nk);
  disc->getPhysicalOrientations(gd, database_ids, ort, true);
  auto probe = [&](const int b, const int n) {
    DRV in("orientation probe", nk, n, n, 3), out("oriented probe", nk, n, n, 3);
    auto in_h = Kokkos::create_mirror_view(in);
    for (size_t k=0; k<nk; ++k) {
      for (int j=0; j<n; ++j) {
        in_h(k,j,j,0) = 1.0;
      }
    }
    Kokkos::deep_copy(in, in_h);
    Intrepid2::OrientationTools<PHX::Device::execution_space>::modifyBasisByOrientation(out, in, ort, gd->basis_pointers[b].get());
    return Kokkos::create_mirror_view_and_copy(HostMem(), out);
  };
  auto cE = probe(bE, NE);
  auto cB = probe(bB, NB);
  
  Kokkos::View<int**,AssemblyDevice> srcE("tensor E slots", nk, NE), srcB("tensor B slots", nk, NB);
  View_Sc2 sgnE("tensor E signs", nk, NE), sgnB("tensor B signs", nk, NB);
  View_Sc3 tjinv("tensor J^{-1}", nk, 3, 3), tjdj("tensor J/det J", nk, 3, 3);
  auto srcE_h = Kokkos::create_mirror_view(srcE);
  auto srcB_h = Kokkos::create_mirror_view(srcB);
  auto sgnE_h = Kokkos::create_mirror_view(sgnE);
  auto sgnB_h = Kokkos::create_mirror_view(sgnB);
  auto tjinv_h = Kokkos::create_mirror_view(tjinv);
  auto tjdj_h = Kokkos::create_mirror_view(tjdj);
  auto permutation = [&](decltype(cE) & C, const int n, const size_t k, decltype(srcE_h) & src, decltype(sgnE_h) & sgn) {
    vector<int> used(n, 0);
    for (int j=0; j<n; ++j) {
      int found = -1;
      for (int i=0; i<n; ++i) {
        const double v = C(k,i,j,0);
        if (std::abs(v) > 0.5) {
          if (found >= 0 || std::abs(std::abs(v) - 1.0) > 1.0e-12) {
            return false;
          }
          found = i;
        }
        else if (std::abs(v) > 1.0e-12) {
          return false;
        }
      }
      if (found < 0 || used[found]++) {
        return false;
      }
      src(k,j) = found;
      sgn(k,j) = C(k,found,j,0) > 0.0 ? 1.0 : -1.0;
    }
    return true;
  };
  for (size_t k=0; k<nk; ++k) {
    double jmax = 0.0;
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        jmax = std::max(jmax, std::abs(jac_h(k,0,i,j)));
      }
    }
    for (int pt=1; pt<NP; ++pt) {
      for (int i=0; i<3; ++i) {
        for (int j=0; j<3; ++j) {
          if (std::abs(jac_h(k,pt,i,j) - jac_h(k,0,i,j)) > 1.0e-13*jmax) {
            return;
          }
        }
      }
    }
    for (int i=0; i<3; ++i) {
      for (int j=0; j<3; ++j) {
        tjinv_h(k,i,j) = jinv_h(k,0,i,j);
        tjdj_h(k,i,j) = jac_h(k,0,i,j)/jdet_h(k,0);
      }
    }
    if (!permutation(cE, NE, k, srcE_h, sgnE_h) || !permutation(cB, NB, k, srcB_h, sgnB_h)) {
      return;
    }
  }
  
  // Self-check: the physical, oriented tables of every key rebuilt from the factors must match the database
  auto tE = Kokkos::create_mirror_view_and_copy(HostMem(), gd->database_basis[bE]);
  auto tC = Kokkos::create_mirror_view_and_copy(HostMem(), gd->database_basis_curl[bE]);
  auto tB = Kokkos::create_mirror_view_and_copy(HostMem(), gd->database_basis[bB]);
  if (tE.extent(0) != nk || tE.extent(1) != (size_t)NE || tE.extent(2) != (size_t)NP || tC.extent(1) != (size_t)NE ||
      tB.extent(1) != (size_t)NB || tB.extent(3) != 3) {
    return;
  }
  double maxdiff = 0.0, maxval = 0.0;
  auto compare = [&](decltype(tE) & table, vector<double> & ref, const int n, decltype(srcE_h) & src,
                     decltype(sgnE_h) & sgn, const bool covariant, const size_t k) {
    for (int j=0; j<n; ++j) {
      for (int pt=0; pt<NP; ++pt) {
        for (int d=0; d<3; ++d) {
          double v = 0.0;
          for (int m=0; m<3; ++m) {
            v += (covariant ? tjinv_h(k,m,d) : tjdj_h(k,d,m))*at(ref,j,pt,m);
          }
          const double t = table(k,src(k,j),pt,d);
          maxdiff = std::max(maxdiff, std::abs(sgn(k,j)*v - t));
          maxval = std::max(maxval, std::abs(t));
        }
      }
    }
  };
  for (size_t k=0; k<nk; ++k) {
    compare(tE, rE, NE, srcE_h, sgnE_h, true, k);
    compare(tC, rC, NE, srcE_h, sgnE_h, false, k);
    compare(tB, rB, NB, srcB_h, sgnB_h, false, k);
  }
  if (!(maxdiff <= 1.0e-12*maxval)) {
    debugger->print("**** Tensor E residual data rejected on block " + std::to_string(block) + ": table mismatch " +
                    std::to_string(maxdiff/maxval));
    return;
  }
  
  View_Sc2 tline("tensor line values", NC, NQ), tdline("tensor line derivatives", NC, NQ), tbubble("tensor bubble values", NO, NQ);
  auto tline_h = Kokkos::create_mirror_view(tline);
  auto tdline_h = Kokkos::create_mirror_view(tdline);
  auto tbubble_h = Kokkos::create_mirror_view(tbubble);
  for (int q=0; q<NQ; ++q) {
    for (int a=0; a<NC; ++a) {
      tline_h(a,q) = lv(a,q);
      tdline_h(a,q) = ld(a,q,0);
    }
    for (int a=0; a<NO; ++a) {
      tbubble_h(a,q) = bv(a,q);
    }
  }
  Kokkos::deep_copy(tline, tline_h);
  Kokkos::deep_copy(tdline, tdline_h);
  Kokkos::deep_copy(tbubble, tbubble_h);
  Kokkos::deep_copy(srcE, srcE_h);
  Kokkos::deep_copy(srcB, srcB_h);
  Kokkos::deep_copy(sgnE, sgnE_h);
  Kokkos::deep_copy(sgnB, sgnB_h);
  Kokkos::deep_copy(tjinv, tjinv_h);
  Kokkos::deep_copy(tjdj, tjdj_h);
  
  TensorHexData & th = gd->tensor_hex;
  th.tableE = gd->database_basis[bE];
  th.tableCurlE = gd->database_basis_curl[bE];
  th.tableB = gd->database_basis[bB];
  th.line = tline;
  th.dline = tdline;
  th.bubble = tbubble;
  th.srcE = srcE;
  th.srcB = srcB;
  th.sgnE = sgnE;
  th.sgnB = sgnB;
  th.jinv = tjinv;
  th.jdj = tjdj;
  th.ok = true;
  debugger->print("**** Tensor E residual data built on block " + std::to_string(block) + ": " + std::to_string(nk) +
                  " keys, table mismatch " + std::to_string(maxdiff/maxval));
}
