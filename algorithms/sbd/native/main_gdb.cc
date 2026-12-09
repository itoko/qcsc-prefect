// General-determinant-basis (sbd::gdb) solver for the RHF workflow.
//
// Same output files as main.cc (davidson_energy.txt, occ_a/b.txt, rdm1_a/b.txt, rdm2.txt), so the
// Python side reads them with the same code, plus
//   spin_square.txt   <S^2> of the solved state, from the alpha-beta 2-RDM block (--rdm != 0)
//   gdb_dim.txt       number of determinants diagonalized (after sort/dedup, all ranks)
//   <savename>00000r.bin  sbd::SaveWavefunction of rank r: [size_t n][size_t W][n*W words][n doubles]
//   carryover.bin     empty (the determinant carryover is selected on the Python side)
//
// Input determinant file (--detfile, default dets.bin): n rows of two little-endian uint64 words
// (lo, hi); bit p of the 128-bit value is spin-orbital p = 2*orbital + spin (0 = alpha), the
// interleaving sbd::gdb uses. Rows may come in any order on one process; they are sorted and
// deduplicated here.
//
// Several processes: the determinants are distributed over b_comm (--b_comm_size = number of
// processes, t_comm_size = 1). Rank r reads rows [r*n/P, (r+1)*n/P) of the file, which must then be
// sorted and free of duplicates (the Python side writes it so), and --determinant_distribution
// picks the layout: equal-bra-a (default, sbd::redistribution_equal_bra_a: every rank owns a
// contiguous range of alpha strings) or input (keep the contiguous slices). The Davidson start
// vector is the closed-shell HF determinant (lowest N spin-orbitals) when it is in the basis,
// otherwise the first determinant of rank 0, or the one given by --initial_determinant_bitstring.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>
#include <chrono>
#include <random>
#include <deque>

#include <unistd.h>

#define _USE_MATH_DEFINES
#include <cmath>

#include "sbd/sbd.h"
#include "mpi.h"

int main(int argc, char * argv[]) {

  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

  MPI_Comm comm = MPI_COMM_WORLD;
  int mpi_rank; MPI_Comm_rank(comm,&mpi_rank);
  int mpi_size; MPI_Comm_size(comm,&mpi_size);

  auto sbd_data = sbd::gdb::generate_sbd_data(argc,argv);

  std::string detfile("dets.bin");
  std::string fcidumpfile("fcidump.txt");
  std::string savename("wf");
  for(int i = 0; i < argc; i++) {
    if( std::string(argv[i]) == "--fcidump" && i + 1 < argc ) {
      fcidumpfile = argv[i + 1];
    }
    if( std::string(argv[i]) == "--detfile" && i + 1 < argc ) {
      detfile = argv[i + 1];
    }
    if( std::string(argv[i]) == "--savename" && i + 1 < argc ) {
      savename = argv[i + 1];
    }
  }
  if( sbd_data.b_comm_size != mpi_size || sbd_data.t_comm_size != 1 ) {
    if( mpi_rank == 0 ) {
      std::cerr << "main_gdb: need --b_comm_size = number of processes (" << mpi_size
                << ") and --t_comm_size 1" << std::endl;
    }
    MPI_Abort(comm, 2);
  }
  if( sbd_data.carryover_type != 0 ) {
    if( mpi_rank == 0 ) {
      std::cerr << "main_gdb: --carryover_type must be 0 (carryover is selected outside)" << std::endl;
    }
    MPI_Abort(comm, 2);
  }
  std::string distribution = sbd_data.determinant_distribution;
  std::replace(distribution.begin(), distribution.end(), '_', '-');
  if( distribution.empty() ) distribution = "equal-bra-a";
  if( distribution != "equal-bra-a" && distribution != "input" ) {
    if( mpi_rank == 0 ) {
      std::cerr << "main_gdb: --determinant_distribution must be equal-bra-a or input (got "
                << distribution << ")" << std::endl;
    }
    MPI_Abort(comm, 2);
  }
  if( mpi_rank == 0 ) {
    sbd::gdb::cout_options(sbd_data);
    std::cout << "# processes: " << mpi_size << ", determinant distribution: "
              << (mpi_size > 1 ? distribution : std::string("single")) << std::endl;
  }

  int L = 0;
  int N = 0;
  sbd::FCIDump fcidump = sbd::LoadFCIDump(fcidumpfile);
  for(const auto & [key,value] : fcidump.header) {
    if( key == std::string("NORB") ) {
      L = std::atoi(value.c_str());
    }
    if( key == std::string("NELEC") ) {
      N = std::atoi(value.c_str());
    }
  }
  if( 2*L > 128 ) {
    std::cerr << "main_gdb: 2*NORB = " << 2*L << " does not fit the 128-bit input rows" << std::endl;
    MPI_Abort(comm, 2);
  }
  std::cout.precision(16);

  /**
     load determinants (rank r: rows [r*n/P, (r+1)*n/P))
  */
  const size_t bit_length = sbd_data.bit_length;
  const size_t n_words = (2*static_cast<size_t>(L) + bit_length - 1) / bit_length;
  sbd::det_vector<size_t>::init_elem_size(n_words);
  sbd::det_vector<size_t, sbd::det_kind::half>::init_elem_size((L + bit_length - 1) / bit_length);

  std::ifstream ifs(detfile, std::ios::binary | std::ios::ate);
  if( !ifs ) {
    std::cerr << "main_gdb: cannot open " << detfile << std::endl;
    MPI_Abort(comm, 2);
  }
  const size_t n_bytes = static_cast<size_t>(ifs.tellg());
  if( n_bytes % 16 != 0 ) {
    std::cerr << "main_gdb: " << detfile << " size " << n_bytes << " is not a multiple of 16" << std::endl;
    MPI_Abort(comm, 2);
  }
  const size_t n_file = n_bytes / 16;
  const size_t row_begin = n_file * static_cast<size_t>(mpi_rank) / static_cast<size_t>(mpi_size);
  const size_t row_end = n_file * static_cast<size_t>(mpi_rank + 1) / static_cast<size_t>(mpi_size);
  const size_t n_in = row_end - row_begin;
  std::vector<uint64_t> raw(2*n_in);
  ifs.seekg(static_cast<std::streamoff>(16 * row_begin));
  ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(16 * n_in));
  if( !ifs ) {
    std::cerr << "main_gdb: short read of " << detfile << " on rank " << mpi_rank << std::endl;
    MPI_Abort(comm, 2);
  }
  ifs.close();

  sbd::det_vector<size_t> det(n_in);
  if( bit_length == 64 ) {
    for(size_t i = 0; i < n_in; i++) {
      det[i][0] = raw[2*i];
      if( n_words > 1 ) det[i][1] = raw[2*i + 1];
    }
  } else {
    for(size_t i = 0; i < n_in; i++) {
      for(size_t w = 0; w < n_words; w++) det[i][w] = 0;
      for(size_t p = 0; p < 2*static_cast<size_t>(L); p++) {
        if( (raw[2*i + p / 64] >> (p % 64)) & 1ULL ) {
          det[i][p / bit_length] |= (static_cast<size_t>(1) << (p % bit_length));
        }
      }
    }
  }
  std::vector<uint64_t>().swap(raw);

  // electron count per spin: even spin-orbitals are alpha, odd are beta
  size_t n_bad = 0;
  for(size_t i = 0; i < n_in && n_bad == 0; i++) {
    int na = 0, nb = 0;
    for(size_t p = 0; p < 2*static_cast<size_t>(L); p++) {
      if( (det[i][p / bit_length] >> (p % bit_length)) & 1 ) {
        if( p % 2 == 0 ) na++; else nb++;
      }
    }
    if( na + nb != N || na != nb ) n_bad++;
  }
  MPI_Allreduce(MPI_IN_PLACE, &n_bad, 1, SBD_MPI_SIZE_T, MPI_SUM, comm);
  if( n_bad != 0 ) {
    if( mpi_rank == 0 ) {
      std::cerr << "main_gdb: input has a determinant with the wrong electron count (need "
                << N/2 << " alpha + " << N/2 << " beta)" << std::endl;
    }
    MPI_Abort(comm, 2);
  }

  // sorted and unique within the slice; across slices the last row of rank r must be below the
  // first row of rank r+1 (several processes need a globally sorted, duplicate-free file)
  bool sorted_unique = true;
  for(size_t i = 1; i < n_in; i++) {
    if( !sbd::less_from_back(det[i-1], det[i]) ) { sorted_unique = false; break; }
  }
  if( mpi_size > 1 ) {
    std::vector<size_t> first(n_words, 0), last(n_words, 0);
    size_t has = n_in > 0 ? 1 : 0;
    if( has ) {
      for(size_t w = 0; w < n_words; w++) { first[w] = det[0][w]; last[w] = det[n_in-1][w]; }
    }
    std::vector<size_t> all_first(n_words*mpi_size), all_last(n_words*mpi_size), all_has(mpi_size);
    MPI_Allgather(first.data(), static_cast<int>(n_words), SBD_MPI_SIZE_T,
                  all_first.data(), static_cast<int>(n_words), SBD_MPI_SIZE_T, comm);
    MPI_Allgather(last.data(), static_cast<int>(n_words), SBD_MPI_SIZE_T,
                  all_last.data(), static_cast<int>(n_words), SBD_MPI_SIZE_T, comm);
    MPI_Allgather(&has, 1, SBD_MPI_SIZE_T, all_has.data(), 1, SBD_MPI_SIZE_T, comm);
    int ok = sorted_unique ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm);
    // compare the last row of each non-empty slice with the first row of the next non-empty one
    int prev = -1;
    for(int r = 0; r < mpi_size && ok; r++) {
      if( !all_has[r] ) continue;
      if( prev >= 0 ) {
        std::vector<size_t> a(all_last.begin() + n_words*prev, all_last.begin() + n_words*(prev+1));
        std::vector<size_t> b(all_first.begin() + n_words*r, all_first.begin() + n_words*(r+1));
        if( !sbd::less_from_back(a, b) ) ok = 0;
      }
      prev = r;
    }
    if( !ok ) {
      if( mpi_rank == 0 ) {
        std::cerr << "main_gdb: with several processes " << detfile
                  << " must be sorted and free of duplicates" << std::endl;
      }
      MPI_Abort(comm, 2);
    }
    if( distribution == "equal-bra-a" ) {
      sbd::redistribution_equal_bra_a(det, bit_length, 2*static_cast<size_t>(L), comm);
    }
  } else if( !sorted_unique ) {
    sbd::sort_bitarray(det);
  }

  size_t n_local = det.size();
  size_t n_total = n_local;
  MPI_Allreduce(MPI_IN_PLACE, &n_total, 1, SBD_MPI_SIZE_T, MPI_SUM, comm);
  std::vector<size_t> n_per_rank(mpi_size);
  MPI_Gather(&n_local, 1, SBD_MPI_SIZE_T, n_per_rank.data(), 1, SBD_MPI_SIZE_T, 0, comm);
  if( mpi_rank == 0 ) {
    std::cout << "main_gdb: loaded " << n_file << " determinants, " << n_total
              << " after sort/dedup (input " << (sorted_unique ? "already sorted" : "re-sorted")
              << "), bit_length " << bit_length << std::endl;
    if( mpi_size > 1 ) {
      size_t n_max = *std::max_element(n_per_rank.begin(), n_per_rank.end());
      std::cout << "main_gdb: determinants per rank:";
      for(int r = 0; r < mpi_size; r++) std::cout << " " << n_per_rank[r];
      std::cout << " (max/mean " << static_cast<double>(n_max) * mpi_size / static_cast<double>(n_total)
                << ")" << std::endl;
    }
  }

  // Davidson start: the closed-shell HF determinant (lowest N spin-orbitals) unless one is given.
  if( sbd_data.initial_determinant_bitstring.empty() ) {
    std::vector<size_t> hf(n_words, 0);
    for(size_t p = 0; p < static_cast<size_t>(N); p++) {
      hf[p / bit_length] |= (static_cast<size_t>(1) << (p % bit_length));
    }
    size_t hf_found = std::find(det.begin(), det.end(), hf) != det.end() ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &hf_found, 1, SBD_MPI_SIZE_T, MPI_SUM, comm);
    if( hf_found == 1 ) {
      sbd_data.initial_determinant_bitstring = sbd::makestring(hf, bit_length, 2*static_cast<size_t>(L));
    } else if( mpi_rank == 0 ) {
      std::cout << "main_gdb: WARNING the HF determinant is not in the basis; "
                << "Davidson starts from the first determinant of rank 0" << std::endl;
    }
  }
  if( mpi_rank == 0 ) {
    std::ofstream ofs("gdb_dim.txt");
    ofs << n_total << std::endl;
  }

  /**
     diagonalization
  */
  double energy;
  std::vector<double> density;
  sbd::det_vector<size_t> codet;
  std::vector<std::vector<double>> one_p_rdm;
  std::vector<std::vector<double>> two_p_rdm;
  sbd::gdb::diag(comm,sbd_data,fcidump,det,std::string(""),savename,
                 energy,density,codet,one_p_rdm,two_p_rdm);

  // every rank has the energy and the (allreduced) RDMs; rank 0 writes them
  if( mpi_rank != 0 ) {
    MPI_Finalize();
    return 0;
  }
  std::cout << "Davidson energy: " << energy << std::endl;
  {
    std::ofstream ofs_energy("davidson_energy.txt");
    ofs_energy.precision(16);
    ofs_energy << energy << std::endl;
  }
  {
    std::ofstream ofs_occa("occ_a.txt");
    ofs_occa.precision(16);
    std::ofstream ofs_occb("occ_b.txt");
    ofs_occb.precision(16);
    for(size_t i=0; i < density.size()/2; i++) {
      ofs_occa << density[2*i] << std::endl;
      ofs_occb << density[2*i + 1] << std::endl;
    }
  }
  { std::ofstream ofs("carryover.bin", std::ios::binary); }

  // RDM layout is the one sbd::tpb uses (shared correlation kernels):
  //   one_p_rdm[s][io + L*jo]                        = <c^dag_{io,s} c_{jo,s}>
  //   two_p_rdm[s+2*t][io + L*jo + L^2*ia + L^3*ja]  = <c^dag_{io,s} c^dag_{jo,t} c_{ja,t} c_{ia,s}>
  // written exactly as main.cc writes them (rdm1_a/b.txt, spin-summed rdm2.txt in prqs storage).
  if( sbd_data.do_rdm != 0 ) {
    auto write_rdm1 = [&](const std::string & fn, const std::vector<double> & r1) {
      std::ofstream ofs(fn); ofs.precision(16);
      for(int i=0; i<L; i++)
        for(int j=0; j<L; j++)
          ofs << r1[i + L*j] << std::endl;
    };
    write_rdm1("rdm1_a.txt",  one_p_rdm[0]);
    write_rdm1("rdm1_b.txt",  one_p_rdm[1]);
    {
      std::ofstream ofs("rdm2.txt"); ofs.precision(16);
      for(int i=0; i<L; i++)
        for(int j=0; j<L; j++)
          for(int k=0; k<L; k++)
            for(int l=0; l<L; l++) {
              size_t idx = i + L*j + L*L*k + static_cast<size_t>(L)*L*L*l;
              ofs << two_p_rdm[0][idx] + two_p_rdm[1][idx] + two_p_rdm[2][idx] + two_p_rdm[3][idx]
                  << std::endl;
            }
    }
    // <S^2> = ((Na - Nb)/2)^2 + (Na + Nb)/2 - sum_pq <c^dag_{p,a} c^dag_{q,b} c_{p,b} c_{q,a}>
    // (block 2 = ab with io = p, jo = q, ja = p, ia = q).
    {
      double na = 0.0, nb = 0.0, exch = 0.0;
      for(int p=0; p<L; p++) {
        na += one_p_rdm[0][p + L*p];
        nb += one_p_rdm[1][p + L*p];
        for(int q=0; q<L; q++) {
          exch += two_p_rdm[2][p + L*q + static_cast<size_t>(L)*L*q + static_cast<size_t>(L)*L*L*p];
        }
      }
      double s2 = 0.25*(na - nb)*(na - nb) + 0.5*(na + nb) - exch;
      std::ofstream ofs("spin_square.txt"); ofs.precision(16);
      ofs << s2 << std::endl;
      std::cout << "<S^2> = " << s2 << std::endl;
    }
    std::cout << "Wrote RDM files (do_rdm=" << sbd_data.do_rdm
              << "): rdm1_a/b.txt, rdm2.txt (spin-summed), spin_square.txt" << std::endl;

    // RDM-contracted energy against the same FCIDUMP (diagnostic, as in main.cc).
    double zerobody = 0.0;
    double onebody = 0.0;
    double twobody = 0.0;
    double I0;
    sbd::oneInt<double> I1;
    sbd::twoInt<double> I2;
    sbd::SetupIntegrals(fcidump,L,N,I0,I1,I2);
    zerobody = I0;
    for(int s=0; s < 2; s++)
      for(int io=0; io < L; io++)
        for(int jo=0; jo < L; jo++)
          onebody += I1.Value(2*io+s, 2*jo+s) * one_p_rdm[s][io+L*jo];
    for(int s=0; s < 2; s++)
      for(int t=0; t < 2; t++) {
        const std::vector<double> & g2 = two_p_rdm[s + 2*t];
        for(int io=0; io < L; io++)
          for(int jo=0; jo < L; jo++)
            for(int ia=0; ia < L; ia++)
              for(int ja=0; ja < L; ja++)
                twobody += 0.5 * I2.Value(2*io+s, 2*ia+s, 2*jo+t, 2*ja+t)
                           * g2[io+L*jo+L*L*ia+static_cast<size_t>(L)*L*L*ja];
      }
    std::cout << " [RDM-CHECK] Zero+One+Two-Body (E_RDM_recon) = " << zerobody + onebody + twobody << std::endl;
    std::cout << " [RDM-CHECK] Davidson energy (E_davidson)    = " << energy << std::endl;
    std::cout << " [RDM-CHECK] Delta (E_RDM_recon - E_davidson) = "
              << (zerobody + onebody + twobody) - energy << std::endl;
  }

  MPI_Finalize();
  return 0;
}
