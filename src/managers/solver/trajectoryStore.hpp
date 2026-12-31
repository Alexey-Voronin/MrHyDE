/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#ifndef MRHYDE_TRAJECTORY_STORE_H
#define MRHYDE_TRAJECTORY_STORE_H

#include "trilinos.hpp"
#include "preferences.hpp"
#include "revolveTrajectory.hpp"
#include "trajectoryFile.hpp"
#include "checkpointChooser.hpp"
#include "memoryInfo.hpp"

#include <chrono>
#include <cstring>
#include <memory>
#include <type_traits>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime_api.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif

namespace MrHyDE {

  // 'Solver: Trajectory checkpointing' as parsed; both kinds share it.
  struct TrajectorySettings {
    CheckpointType type = CheckpointType::None;
    long long num_checkpoints = 0;      // 0 = auto
    double memory_budget_mb = 0.0;      // 0 = use memory_fraction
    double memory_fraction = 0.5;
    double device_fraction = 0.8;       // share of a GPU's free memory, with what the store holds, that device slots may take
    string disk_directory;              // empty = no disk
    bool host_memory = false;           // disk slots in pinned host memory instead of a file
    double disk_budget_mb = 0.0;        // 0 = no limit
    bool report = false;
    string run_id;                      // file name prefix, the same on every rank
  };

  // One trajectory kind, state or tangent. A checkpointed kind is kept here, in the storage the chooser picks at the
  // start of each forward sweep; any other kind is left to SolutionStorage.
  template<class Node>
  class TrajectoryStore {

    typedef Tpetra::MultiVector<ScalarT,LO,GO,Node> LA_MultiVector;
    typedef Tpetra::Map<LO,GO,Node> LA_Map;
    typedef Tpetra::Import<LO,GO,Node> LA_Import;
    typedef std::chrono::steady_clock Clock;
    typedef typename Node::execution_space exec_space;
    typedef typename Node::device_type device_type;
    typedef Kokkos::View<ScalarT*,Kokkos::SharedHostPinnedSpace> HostSlot;
    // the vectors live in GPU memory (device or unified), not in host memory
    static constexpr bool device_build_ = !std::is_same<typename Node::memory_space, Kokkos::HostSpace>::value;

  public:

    typedef Teuchos::RCP<LA_MultiVector> vector_RCP;
    // one vector per physics set, stepped together
    typedef std::vector<vector_RCP> State;
    typedef std::vector<State> SlotPool;

    TrajectoryStore(const string & kind, const bool checkpointed, const TrajectorySettings & settings,
                    const Teuchos::RCP<MpiComm> & comm, const std::vector<Teuchos::RCP<const LA_Map> > & owned_maps,
                    const std::vector<Teuchos::RCP<const LA_Map> > & overlapped_maps,
                    const std::vector<Teuchos::RCP<LA_Import> > & importers, const bool owned_allowed,
                    const Teuchos::RCP<SlotPool> & pool)
      : kind_(kind), checkpointed_(checkpointed), settings_(settings), comm_(comm),
        owned_maps_(owned_maps), overlapped_maps_(overlapped_maps), importers_(importers),
        owned_allowed_(owned_allowed), pool_(pool) {
      const size_t num_sets = owned_maps_.size();
      distinct_maps_.assign(num_sets, false);
      owned_rows_.resize(num_sets);
      num_vectors_.assign(num_sets, 1);
      for (size_t set=0; set<num_sets; ++set) {
        distinct_maps_[set] = owned_maps_[set].get() != overlapped_maps_[set].get();
        if (distinct_maps_[set]) {
          const size_t n = owned_maps_[set]->getLocalNumElements();
          owned_rows_[set] = Kokkos::View<LO*,device_type>("trajectory owned rows", n);
          auto rows = Kokkos::create_mirror_view(owned_rows_[set]);
          for (size_t i=0; i<n; ++i) {
            const LO row = overlapped_maps_[set]->getLocalElement(owned_maps_[set]->getGlobalElement(static_cast<LO>(i)));
            if (row == Teuchos::OrdinalTraits<LO>::invalid()) {
              rows_found_ = false;
            }
            else {
              rows(i) = row;
            }
          }
          Kokkos::deep_copy(owned_rows_[set], rows);
        }
      }
    }

    bool isCheckpointed() const { return checkpointed_; }

    bool report() const { return settings_.report; }

    // Collective: picks the storage for the N steps of this forward sweep from u_0 and the memory available now.
    void begin(const int num_steps, const State & u0) {

      ++generation_;
      disk_writes_ = 0;
      disk_reads_ = 0;
      const bool distinct = std::find(distinct_maps_.begin(), distinct_maps_.end(), true) != distinct_maps_.end();
      for (size_t set=0; set<u0.size(); ++set) {
        num_vectors_[set] = u0[set]->getNumVectors();
      }

      const bool owned = distinct && owned_allowed_ && this->ownedImportIsExact(u0);
      std::uint64_t held = this->heldBytes();
      if (!pool_.is_null()) {
        // Idle slots this sweep cannot take are freed, as a release without the pool frees them; with owned slots it
        // takes overlapped ones only for the two work vectors of a new trajectory.
        const std::vector<Teuchos::RCP<const LA_Map> > & slot_maps = owned ? owned_maps_ : overlapped_maps_;
        int work = (owned && (traj_.is_null() || !owned_)) ? 2 : 0;
        SlotPool kept;
        for (const State & u : *pool_) {
          const bool slot = this->onMaps(u, slot_maps);
          if (slot || (work > 0 && this->onMaps(u, overlapped_maps_))) {
            work -= slot ? 0 : 1;
            held += bytesOf(u);
            kept.push_back(u);
          }
        }
        pool_->swap(kept);
      }
      const std::uint64_t width = sizeof(ScalarT);
      std::uint64_t store_len = 0, over_len = 0, owned_len = 0;
      for (size_t set=0; set<u0.size(); ++set) {
        store_len += (owned ? owned_maps_[set] : overlapped_maps_[set])->getLocalNumElements()*num_vectors_[set];
        over_len += overlapped_maps_[set]->getLocalNumElements()*num_vectors_[set];
        owned_len += owned_maps_[set]->getLocalNumElements()*num_vectors_[set];
      }
      const bool have_disk = !settings_.disk_directory.empty() || settings_.host_memory;

      // one stored state, the RAM besides the checkpoints (two buffers, two work vectors, the disk staging vector
      // and the file's host copy) and one overlapped state, each on the largest rank
      std::uint64_t local[3] = {store_len*width, 0, over_len*width};
      local[1] = 2*local[0] + 2*local[2] + ((owned && have_disk) ? local[0] : 0)
                 + (settings_.disk_directory.empty() ? 0 : local[0]);
      std::uint64_t sizes[3] = {0, 0, 0};
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 3, local, sizes);
      std::uint64_t mine[2] = {owned_len*width, local[2]}, totals[2] = {0, 0};
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_SUM, 2, mine, totals);

      const RankMemoryBudget budget = rankMemoryBudget(*(comm_->getRawMpiComm()), settings_.memory_budget_mb,
                                                       settings_.memory_fraction);
      // Device slots never write their host mirrors, so on a GPU build only host slots count as held host memory
      const std::uint64_t host_held = this->hostSlotBytes() + (device_build_ ? 0 : held);
      // A deck budget includes what the rank holds. Available node memory excludes what the store holds, so the
      // fraction applies to that too; adding it back whole would let the store grow at every sweep.
      long long room = budget.from_deck ? static_cast<long long>(budget.bytes) - static_cast<long long>(budget.resident)
                                          + static_cast<long long>(host_held)
                                        : static_cast<long long>(budget.bytes)
                                          + static_cast<long long>(settings_.memory_fraction*static_cast<double>(host_held));
      // RAM slots, then the slots of host memory
      long long rooms[2] = {room, settings_.host_memory ? room : 0};
      // On a CPU build RAM slots and host slots share host memory, so a type that can use both gives each half
      if (settings_.host_memory && !device_build_ && settings_.type != CheckpointType::Revolve
          && settings_.type != CheckpointType::None) {
        rooms[0] = room/2;
        rooms[1] = room/2;
      }
      // Slots are device vectors on a GPU build, so their share of the GPU's free memory bounds them as well
      if (device_build_ && ranks_on_gpu_ == 0) {
        ranks_on_gpu_ = ranksOnGpu(*(comm_->getRawMpiComm()));
      }
      std::uint64_t dev_free = 0, dev_total = 0;
      const bool device_slots = deviceMemory(dev_free, dev_total);
      if (device_slots) {
        rooms[0] = std::min(rooms[0], static_cast<long long>(settings_.device_fraction
                                        *(static_cast<double>(dev_free)/ranks_on_gpu_ + static_cast<double>(held))));
      }
      long long min_rooms[2] = {0, 0};
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MIN, 2, rooms, min_rooms);
      const long long min_room = min_rooms[0];
      // a tenth stays free for what grows later, such as Krylov bases and optimizer vectors
      const long long headroom = (min_room > 0) ? min_room - min_room/10 : min_room;
      const long long host_headroom = (min_rooms[1] > 0) ? min_rooms[1] - min_rooms[1]/10 : 0;

      double times[3] = {forward_seconds_, 0.0, 0.0};
      if (settings_.host_memory && host_writes_ > 0) {
        times[1] = host_write_seconds_/host_writes_;
      }
      if (settings_.host_memory && host_reads_ > 0) {
        times[2] = host_read_seconds_/host_reads_;
      }
      if (file_ && file_->bytesWritten() > 0) {
        times[1] = file_->secondsWritten()/(static_cast<double>(file_->bytesWritten())/this->fileSlotBytes());
      }
      if (file_ && file_->bytesRead() > 0) {
        times[2] = file_->secondsRead()/(static_cast<double>(file_->bytesRead())/this->fileSlotBytes());
      }
      double slowest[3] = {0.0, 0.0, 0.0};
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 3, times, slowest);

      int c = 1, D = 0;
      decision_ = CheckpointDecision();
      decision_.mode = CheckpointType::Revolve;
      if (num_steps >= 1) {
        CheckpointInputs in;
        in.num_steps = num_steps;
        in.state_bytes = sizes[0];
        in.ram_bytes = headroom;
        in.store_extra_bytes = sizes[1];
        in.have_disk = have_disk;
        in.disk_bytes = static_cast<std::uint64_t>(settings_.disk_budget_mb*1048576.0);
        // 0 would read as an unlimited disk, so no host room is one byte
        if (settings_.host_memory) {
          const std::uint64_t host = static_cast<std::uint64_t>(std::max(1LL, host_headroom));
          in.disk_bytes = (in.disk_bytes > 0) ? std::min(in.disk_bytes, host) : host;
        }
        in.forward_seconds = slowest[0];
        in.write_seconds = slowest[1];
        in.read_seconds = slowest[2];
        in.type = settings_.type;
        in.num_checkpoints = settings_.num_checkpoints;
        try {
          decision_ = chooseCheckpointing(in);
        }
        catch (const std::runtime_error & e) {
          // the chooser sees only what is left, so name what a deck budget was measured against
          TEUCHOS_TEST_FOR_EXCEPTION(budget.from_deck && min_room <= 0, std::runtime_error, string(e.what())
            + " 'memory budget per rank' is " + checkpointBytes(budget.bytes) + ", and this rank already holds "
            + checkpointBytes(budget.resident) + ".");
          throw;
        }
        // RAM store-all is Revolve with a checkpoint for every step
        if (decision_.mode == CheckpointType::None) {
          c = std::max(1, num_steps - 1);
        }
        else if (decision_.mode == CheckpointType::Disk) {
          D = num_steps;
        }
        else {
          c = static_cast<int>(decision_.checkpoints);
          D = (decision_.mode == CheckpointType::TwoLevel) ? static_cast<int>(decision_.disk_slots) : 0;
        }
      }

      if (traj_.is_null() || owned != owned_) {
        traj_ = Teuchos::null;
        staging_.clear();
        given_.clear();
        owned_ = owned;
        this->makeTrajectory();
      }
      if (D > 0 && num_steps >= 2) {
        this->openFile(std::min(D, num_steps), store_len);
      }
      // a decision without disk slots frees the host slots
      else if (!host_slots_.empty()) {
        host_slots_.clear();
        host_slot_length_ = 0;
      }
      traj_->begin(num_steps, c, D);
      // slots the trajectory dropped for a smaller checkpoint count go back to the pool, or are freed without one
      std::vector<State> holding;
      for (const State & u : given_) {
        if (!unused(u)) {
          holding.push_back(u);
        }
        else if (!pool_.is_null()) {
          pool_->push_back(u);
        }
      }
      given_.swap(holding);

      if (settings_.report && comm_->getRank() == 0) {
        const string storage = !distinct ? " (owned and overlapped maps agree)"
                               : owned ? " owned (" + std::to_string(sizes[2]) + " overlapped)"
                               : !owned_allowed_ ? " overlapped (strong Dirichlet data that change in time)"
                               : " overlapped (an import of the owned rows differs from the overlapped state)";
        cout << decision_.text << "; kind " << kind_ << ", state bytes " << sizes[0] << storage << ", all ranks "
             << totals[0] << " owned and " << totals[1] << " overlapped, RAM headroom " << headroom
             << " bytes, budget bound by " << memorySourceName(budget.bound)
             << (device_slots ? " and the GPU, free " + std::to_string(dev_free) + " of " + std::to_string(dev_total)
                                + " bytes on rank 0" : string())
             << (settings_.host_memory ? ", disk slots in pinned host memory, headroom " + std::to_string(host_headroom)
                                         + " bytes" : string()) << endl;
      }
    }

    void record(const int k, const State & u, const ScalarT & t, const ScalarT & dt) {
      TEUCHOS_TEST_FOR_EXCEPTION(k > traj_->numSteps(), std::runtime_error,
        "Error: the " + kind_ + " forward sweep took more than the " + std::to_string(traj_->numSteps())
        + " planned steps, as a cut time step does; 'Solver: Trajectory checkpointing' needs a fixed step count.");
      const Clock::time_point start = Clock::now();
      if (k == traj_->numSteps() && k > 0) {
        const double sweep = std::chrono::duration<double>(start - sweep_start_).count();
        forward_seconds_ = std::max(0.0, sweep - record_seconds_)/k;
      }
      traj_->record(k, u, t, dt);
      // Updates add imported increments, so ghosts that match their owners at begin still match; the last step checks it once
      if (owned_ && k == traj_->numSteps() && k > 0) {
        this->requireOwnedImport(u, "an owned slot (checked on the last step of each forward sweep)");
      }
      const Clock::time_point end = Clock::now();
      if (k == 0) {
        sweep_start_ = end;
        record_seconds_ = 0.0;
      }
      else {
        record_seconds_ += std::chrono::duration<double>(end - start).count();
      }
    }

    size_t numRecordedSteps() const {
      TEUCHOS_TEST_FOR_EXCEPTION(traj_.is_null() || traj_->numRecordedSteps() != traj_->numSteps(), std::runtime_error,
        "Error: the " + kind_ + " trajectory is incomplete; with 'Solver: Trajectory checkpointing'"
        " every reverse sweep must follow a complete forward sweep.");
      return static_cast<size_t>(traj_->numSteps());
    }

    void fetch(const int k, TrajectoryStepper<State> & stepper, State & u_k, State & u_km1, ScalarT & t_km1) {
      if (k == traj_->numSteps()) {
        disk_reads_ = 0;
      }
      double t = 0.0;
      traj_->fetch(k, stepper, u_k, u_km1, t);
      t_km1 = t;
    }

    // time of step k as the forward sweep recorded it
    ScalarT time(const int k) const { return traj_->time(k); }

    string summary(const size_t stored_states) const {
      return "**** Trajectory checkpointing: kind " + kind_ + ", steps " + std::to_string(traj_->numSteps())
             + ", checkpoints " + std::to_string(traj_->numCheckpoints()) + ", re-solves "
             + std::to_string(traj_->resolves()) + ", predicted " + std::to_string(traj_->predictedResolves())
             + ", stored states " + std::to_string(stored_states) + ", mode " + checkpointTypeName(decision_.mode)
             + ", disk slots " + std::to_string(traj_->numDiskSlots()) + ", disk writes " + std::to_string(disk_writes_)
             + ", disk reads " + std::to_string(disk_reads_);
    }

    // Returns this trajectory's slots to the shared pool; any disk file is kept for the next begin.
    void release() {
      if (traj_.is_null()) {
        return;
      }
      const std::uint64_t held = this->heldBytes();
      std::uint64_t pooled = 0;
      traj_ = Teuchos::null;
      staging_.clear();
      for (const State & u : given_) {
        if (!pool_.is_null() && unused(u)) {
          pool_->push_back(u);
          pooled += bytesOf(u);
        }
      }
      given_.clear();
      // the other kind's sweeps may need the pinned memory of these host slots
      host_slots_.clear();
      host_slot_length_ = 0;
      if (settings_.report && comm_->getRank() == 0) {
        cout << "**** Trajectory checkpointing release: kind " << kind_ << ", "
             << (pool_.is_null() ? std::to_string(held) + " bytes freed"
                                 : std::to_string(pooled) + " bytes returned to the slot pool") << " on rank 0" << endl;
      }
    }

    // Public because nvcc rejects a device lambda inside a private member function
    void gather(const size_t set, const vector_RCP & owned, const vector_RCP & overlapped) const {
      auto src = overlapped->getLocalViewDevice(Tpetra::Access::ReadOnly);
      auto dst = owned->getLocalViewDevice(Tpetra::Access::ReadWrite);
      auto rows = owned_rows_[set];
      const bool found = rows_found_;
      const size_t cols = dst.extent(1);
      Kokkos::parallel_for("trajectory owned gather", Kokkos::RangePolicy<exec_space>(0, rows.extent(0)),
                           MRHYDE_LAMBDA (const size_t i) {
        for (size_t j=0; j<cols; ++j) {
          dst(i,j) = found ? src(rows(i),j) : 0.0;
        }
      });
    }

    // Collective: true on every rank only if importing the owned rows reproduces u bitwise for every set on every rank.
    bool ownedImportIsExact(const State & u) const {
      int same = rows_found_ ? 1 : 0;
      for (size_t set=0; set<u.size(); ++set) {
        if (!distinct_maps_[set]) {
          continue;
        }
        vector_RCP owned = Teuchos::rcp(new LA_MultiVector(owned_maps_[set], u[set]->getNumVectors()));
        vector_RCP back = Teuchos::rcp(new LA_MultiVector(overlapped_maps_[set], u[set]->getNumVectors()));
        this->gather(set, owned, u[set]);
        back->doImport(*owned, *importers_[set], Tpetra::REPLACE);
        if (same) {
          auto a = u[set]->getLocalViewDevice(Tpetra::Access::ReadOnly);
          auto b = back->getLocalViewDevice(Tpetra::Access::ReadOnly);
          const size_t cols = a.extent(1);
          typedef typename std::conditional<sizeof(ScalarT) == 8, std::uint64_t, std::uint32_t>::type Bits;
          size_t differ = 0;
          // Bit patterns: -0.0 and 0.0 differ, a NaN equals its copy
          Kokkos::parallel_reduce("trajectory owned import check", Kokkos::RangePolicy<exec_space>(0, a.extent(0)),
                                  MRHYDE_LAMBDA (const size_t i, size_t & d) {
            for (size_t j=0; j<cols; ++j) {
              d += (Kokkos::bit_cast<Bits>(a(i,j)) != Kokkos::bit_cast<Bits>(b(i,j))) ? 1 : 0;
            }
          }, differ);
          same = (differ == 0) ? 1 : 0;
        }
      }
      int all = 0;
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MIN, 1, &same, &all);
      return all == 1;
    }

  private:

    void makeTrajectory() {
      const bool owned = owned_;
      auto make = [this, owned]() { return this->take(owned ? owned_maps_ : overlapped_maps_); };
      auto make_work = [this]() { return this->take(overlapped_maps_); };
      auto copy = [this](State & dst, const State & src) {
        for (size_t set=0; set<dst.size(); ++set) {
          this->transfer(set, dst[set], src[set]);
        }
      };
      traj_ = Teuchos::rcp(new RevolveTrajectory<State>(make, copy, make_work));
      traj_->setDisk([this](const int slot, const State & u) { this->diskWrite(slot, u); },
                     [this](const int slot, State & u) { this->diskRead(slot, u); });
    }

    // A state on the given maps, from the pool when it holds one
    State take(const std::vector<Teuchos::RCP<const LA_Map> > & maps) {
      State u;
      if (!pool_.is_null()) {
        auto it = std::find_if(pool_->rbegin(), pool_->rend(), [&](const State & s) { return this->onMaps(s, maps); });
        if (it != pool_->rend()) {
          u = *it;
          pool_->erase((it + 1).base());
        }
      }
      if (u.empty()) {
        for (size_t set=0; set<maps.size(); ++set) {
          u.push_back(Teuchos::rcp(new LA_MultiVector(maps[set], num_vectors_[set])));
        }
      }
      given_.push_back(u);
      return u;
    }

    bool onMaps(const State & u, const std::vector<Teuchos::RCP<const LA_Map> > & maps) const {
      bool same = u.size() == maps.size();
      for (size_t set=0; same && set<u.size(); ++set) {
        same = u[set]->getMap().get() == maps[set].get() && u[set]->getNumVectors() == num_vectors_[set];
      }
      return same;
    }

    // true when nothing but given_ holds u
    static bool unused(const State & u) {
      return std::all_of(u.begin(), u.end(), [](const vector_RCP & v) { return v.strong_count() == 1; });
    }

    static std::uint64_t bytesOf(const State & u) {
      std::uint64_t len = 0;
      for (const vector_RCP & v : u) {
        len += v->getLocalLength()*v->getNumVectors();
      }
      return len*sizeof(ScalarT);
    }

    // Free and total memory of this rank's GPU; false when the vectors live in host memory
    static bool deviceMemory(std::uint64_t & free_bytes, std::uint64_t & total_bytes) {
      size_t f = 0, t = 0;
#if defined(KOKKOS_ENABLE_CUDA)
      const bool ok = device_build_ && cudaMemGetInfo(&f, &t) == cudaSuccess;
#elif defined(KOKKOS_ENABLE_HIP)
      const bool ok = device_build_ && hipMemGetInfo(&f, &t) == hipSuccess;
#else
      const bool ok = false;
#endif
      free_bytes = f;
      total_bytes = t;
      return ok;
    }

    // Ranks of this node on this rank's GPU, matched by PCI bus id since a rank may see its GPU as device 0. Collective.
    static int ranksOnGpu(MPI_Comm comm) {
      char bus[32] = {0};
#if defined(KOKKOS_ENABLE_CUDA)
      int dev = 0;
      if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(bus, sizeof(bus), dev) != cudaSuccess) {
        bus[0] = '\0';
      }
#elif defined(KOKKOS_ENABLE_HIP)
      int dev = 0;
      if (hipGetDevice(&dev) != hipSuccess || hipDeviceGetPCIBusId(bus, sizeof(bus), dev) != hipSuccess) {
        bus[0] = '\0';
      }
#endif
      bus[sizeof(bus) - 1] = '\0';
      int rank = 0, size = 1;
      MPI_Comm_rank(comm, &rank);
      MPI_Comm node;
      MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
      MPI_Comm_size(node, &size);
      std::vector<char> all(sizeof(bus)*static_cast<size_t>(size));
      MPI_Allgather(bus, sizeof(bus), MPI_CHAR, all.data(), sizeof(bus), MPI_CHAR, node);
      MPI_Comm_free(&node);
      int same = 0;
      for (int r=0; r<size; ++r) {
        same += (std::strncmp(bus, &all[sizeof(bus)*static_cast<size_t>(r)], sizeof(bus)) == 0) ? 1 : 0;
      }
      return std::max(1, same);
    }

    bool isOwned(const size_t set, const vector_RCP & v) const {
      return distinct_maps_[set] && v->getMap().get() == owned_maps_[set].get();
    }

    // A checkpoint keeps the owned rows and the overlapped state comes back by import. Collective.
    void transfer(const size_t set, const vector_RCP & dst, const vector_RCP & src) const {
      const bool dst_owned = this->isOwned(set, dst), src_owned = this->isOwned(set, src);
      if (dst_owned == src_owned) {
        dst->assign(*src);
      }
      else if (dst_owned) {
        this->gather(set, dst, src);
      }
      else {
        dst->doImport(*src, *importers_[set], Tpetra::REPLACE);
      }
    }

    // Collective: throws on every rank when owned storage would not restore u, which begin could test on u_0 only.
    void requireOwnedImport(const State & u, const string & where) const {
      TEUCHOS_TEST_FOR_EXCEPTION(!this->ownedImportIsExact(u), std::runtime_error,
        "Error: Solver: Trajectory checkpointing: a step of the " + kind_ + " trajectory stored in " + where
        + " has ghost rows that differ from their owners, and only the owned rows are kept; owned storage was chosen"
        " from u_0, which had none.");
    }

    std::uint64_t heldBytes() const {
      if (traj_.is_null()) {
        return 0;
      }
      std::uint64_t store_len = 0, over_len = 0;
      for (size_t set=0; set<owned_maps_.size(); ++set) {
        store_len += (owned_ ? owned_maps_[set] : overlapped_maps_[set])->getLocalNumElements()*num_vectors_[set];
        over_len += overlapped_maps_[set]->getLocalNumElements()*num_vectors_[set];
      }
      const std::uint64_t stored = traj_->numSlotsAllocated() + (traj_->haveBuffers() ? 2 : 0)
                                   + (staging_.empty() ? 0 : 1);
      return (stored*store_len + (traj_->haveBuffers() ? 2*over_len : 0))*sizeof(ScalarT);
    }

    double fileSlotBytes() const { return static_cast<double>(file_->slotLength()*sizeof(double)); }

    // Throws on every rank when any rank fails, so a local I/O error cannot leave the others waiting in a collective.
    template<class F>
    void collectively(const string & what, F && f) {
      int bad = 0, any = 0;
      string msg;
      try {
        f();
      }
      catch (const std::exception & e) {
        bad = 1;
        msg = e.what();
      }
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 1, &bad, &any);
      TEUCHOS_TEST_FOR_EXCEPTION(any != 0, std::runtime_error,
        "Error: Solver: Trajectory checkpointing: " + what + " failed"
        + (bad ? ": " + msg : string(" on another rank")) + ".");
    }

    void openFile(const int slots, const std::uint64_t length) {
      if (owned_ && staging_.empty()) {
        staging_ = this->take(owned_maps_);
      }
      if (settings_.host_memory) {
        const bool fresh = host_slots_.size() < static_cast<size_t>(slots) || host_slot_length_ != length;
        if (fresh) {
          slot_generation_.assign(slots, 0);
        }
        // pinned pages can run out on one rank, and the other ranks must not wait for it in a collective
        this->collectively("allocating the " + kind_ + " host slots", [&]() {
          if (fresh) {
            host_slots_.clear();
            host_slot_length_ = 0;
            for (int s=0; s<slots; ++s) {
              host_slots_.push_back(HostSlot(Kokkos::view_alloc(Kokkos::WithoutInitializing, "trajectory host slot"),
                                             static_cast<size_t>(length)));
            }
            host_slot_length_ = length;
          }
        });
        return;
      }
      TEUCHOS_TEST_FOR_EXCEPTION(!(std::is_same<ScalarT,double>::value), std::runtime_error,
        "Error: Solver: Trajectory checkpointing: disk storage needs double precision.");
      const bool reuse = file_ && file_->numSlots() >= static_cast<size_t>(slots) && file_->slotLength() == length;
      int mine = (reuse || length == 0) ? 1 : 0, all_reuse = 0;
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MIN, 1, &mine, &all_reuse);
      if (all_reuse == 1) {
        return;
      }
      file_.reset();
      slot_generation_.assign(slots, 0);
      this->collectively("creating the " + kind_ + " trajectory file in '" + settings_.disk_directory + "'", [&]() {
        stage_host_ = HostSlot(Kokkos::view_alloc(Kokkos::WithoutInitializing, "trajectory file slot"),
                               static_cast<size_t>(length));
        if (length > 0) {
          file_.reset(new TrajectoryFile(settings_.disk_directory, settings_.run_id + "." + kind_, comm_->getRank(),
                                         static_cast<size_t>(slots), static_cast<size_t>(length)));
        }
      });
    }

    // Copies the local rows of v into 'buf' from 'off', or back, and returns their number
    size_t toHost(const vector_RCP & v, const HostSlot & buf, const size_t off) const {
      auto dv = v->getLocalViewDevice(Tpetra::Access::ReadOnly);
      const size_t n = dv.extent(0)*dv.extent(1);
      Kokkos::View<const ScalarT*,device_type,Kokkos::MemoryUnmanaged> flat(dv.data(), n);
      Kokkos::deep_copy(Kokkos::subview(buf, std::make_pair(off, off + n)), flat);
      return n;
    }

    size_t fromHost(const vector_RCP & v, const HostSlot & buf, const size_t off) const {
      auto dv = v->getLocalViewDevice(Tpetra::Access::ReadWrite);
      const size_t n = dv.extent(0)*dv.extent(1);
      Kokkos::View<ScalarT*,device_type,Kokkos::MemoryUnmanaged> flat(dv.data(), n);
      Kokkos::deep_copy(flat, Kokkos::subview(buf, std::make_pair(off, off + n)));
      return n;
    }

    // A disk slot holds the stored rows of every set in set order: the owned rows, gathered on the device, or the
    // overlapped state
    void diskWrite(const int slot, const State & u) {
      const Clock::time_point start = Clock::now();
      this->collectively("writing " + kind_ + " disk slot " + std::to_string(slot), [&]() {
        size_t off = 0;
        for (size_t set=0; set<u.size(); ++set) {
          if (owned_) {
            this->gather(set, staging_[set], u[set]);
          }
          const vector_RCP & from = owned_ ? staging_[set] : u[set];
          TEUCHOS_TEST_FOR_EXCEPTION(!from->isConstantStride(), std::runtime_error, "the state is not contiguous");
          off += this->toHost(from, settings_.host_memory ? host_slots_[slot] : stage_host_, off);
        }
        if (file_) {
          file_->write(static_cast<size_t>(slot), reinterpret_cast<const double *>(stage_host_.data()), file_->slotLength());
        }
      });
      if (settings_.host_memory) {
        host_write_seconds_ += std::chrono::duration<double>(Clock::now() - start).count();
        ++host_writes_;
      }
      slot_generation_[slot] = generation_;
      ++disk_writes_;
    }

    void diskRead(const int slot, State & u) {
      TEUCHOS_TEST_FOR_EXCEPTION(slot_generation_[slot] != generation_, std::runtime_error,
        "Error: Solver: Trajectory checkpointing: " + kind_ + " disk slot " + std::to_string(slot)
        + " holds a state of an earlier forward sweep.");
      const Clock::time_point start = Clock::now();
      this->collectively("reading " + kind_ + " disk slot " + std::to_string(slot), [&]() {
        if (file_) {
          file_->read(static_cast<size_t>(slot), reinterpret_cast<double *>(stage_host_.data()), file_->slotLength());
        }
        size_t off = 0;
        for (size_t set=0; set<u.size(); ++set) {
          const vector_RCP & into = owned_ ? staging_[set] : u[set];
          TEUCHOS_TEST_FOR_EXCEPTION(!into->isConstantStride(), std::runtime_error, "the state is not contiguous");
          off += this->fromHost(into, settings_.host_memory ? host_slots_[slot] : stage_host_, off);
        }
      });
      if (owned_) {
        for (size_t set=0; set<u.size(); ++set) {
          u[set]->doImport(*staging_[set], *importers_[set], Tpetra::REPLACE);
        }
      }
      if (settings_.host_memory) {
        host_read_seconds_ += std::chrono::duration<double>(Clock::now() - start).count();
        ++host_reads_;
      }
      ++disk_reads_;
    }

    std::uint64_t hostSlotBytes() const {
      return static_cast<std::uint64_t>(host_slots_.size())*host_slot_length_*sizeof(ScalarT);
    }

    string kind_;
    bool checkpointed_;
    TrajectorySettings settings_;
    Teuchos::RCP<MpiComm> comm_;
    std::vector<Teuchos::RCP<const LA_Map> > owned_maps_, overlapped_maps_;
    std::vector<Teuchos::RCP<LA_Import> > importers_;
    bool owned_allowed_ = true, rows_found_ = true, owned_ = false;
    std::vector<bool> distinct_maps_;
    std::vector<Kokkos::View<LO*,device_type> > owned_rows_;   // overlapped row of each owned row
    std::vector<size_t> num_vectors_;

    Teuchos::RCP<RevolveTrajectory<State> > traj_;
    std::vector<State> given_;             // states take() handed out that traj_ or staging_ still holds
    // Slots shared by the state and tangent stores; one store uses them at a time, and begin counts them as held.
    Teuchos::RCP<SlotPool> pool_;
    CheckpointDecision decision_;
    std::unique_ptr<TrajectoryFile> file_;
    HostSlot stage_host_;                  // one file slot on the host
    std::vector<HostSlot> host_slots_;     // the disk slots with 'host memory: true'
    std::uint64_t host_slot_length_ = 0;
    int ranks_on_gpu_ = 0;                 // ranks sharing this rank's GPU, found at the first begin
    double host_write_seconds_ = 0.0, host_read_seconds_ = 0.0;
    long host_writes_ = 0, host_reads_ = 0;
    State staging_;                        // owned rows of one disk slot, one vector per set
    std::vector<long> slot_generation_;    // forward sweep that wrote each disk slot
    long generation_ = 0, disk_writes_ = 0, disk_reads_ = 0;

    Clock::time_point sweep_start_;
    double record_seconds_ = 0.0, forward_seconds_ = 0.0;
  };

}

#endif
