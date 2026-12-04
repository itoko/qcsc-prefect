// General-determinant-basis (sbd::gdb) solver for the RHF workflow.
//
// Same output files as main.cc (davidson_energy.txt, occ_a/b.txt, rdm1_a/b.txt, rdm2.txt), so the
// Python side reads them with the same code, plus
//   spin_square.txt   <S^2> of the solved state, from the alpha-beta 2-RDM block (--rdm != 0)
//   gdb_dim.txt       number of determinants diagonalized (after sort/dedup)
//   <savename>000000.bin  sbd::SaveWavefunction: [size_t n][size_t W][n*W words][n doubles]
//   carryover.bin     empty (the determinant carryover is selected on the Python side)
//
// Input determinant file (--detfile, default dets.bin): n rows of two little-endian uint64 words
// (lo, hi); bit p of the 128-bit value is spin-orbital p = 2*orbital + spin (0 = alpha), the
// interleaving sbd::gdb uses. Rows may come in any order; they are sorted and deduplicated here.
// Single process only (b_comm_size = t_comm_size = 1).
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
  if( mpi_size != 1 || sbd_data.b_comm_size != 1 || sbd_data.t_comm_size != 1 ) {
    if( mpi_rank == 0 ) {
      std::cerr << "main_gdb: only a single process (b_comm_size = t_comm_size = 1) is supported"
                << std::endl;
    }
    MPI_Abort(comm, 2);
  }
  if( sbd_data.carryover_type != 0 ) {
    std::cerr << "main_gdb: --carryover_type must be 0 (carryover is selected outside)" << std::endl;
    MPI_Abort(comm, 2);
  }
  sbd::gdb::cout_options(sbd_data);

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
     load determinants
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
  const size_t n_in = n_bytes / 16;
  std::vector<uint64_t> raw(2*n_in);
  ifs.seekg(0);
  ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n_bytes));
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
  if( n_bad != 0 ) {
    std::cerr << "main_gdb: input has a determinant with the wrong electron count (need "
              << N/2 << " alpha + " << N/2 << " beta)" << std::endl;
    MPI_Abort(comm, 2);
  }

  bool sorted_unique = true;
  for(size_t i = 1; i < n_in; i++) {
    if( !sbd::less_from_back(det[i-1], det[i]) ) { sorted_unique = false; break; }
  }
  if( !sorted_unique ) {
    sbd::sort_bitarray(det);
  }
  std::cout << "main_gdb: loaded " << n_in << " determinants, " << det.size()
            << " after sort/dedup (input " << (sorted_unique ? "already sorted" : "re-sorted")
            << "), bit_length " << bit_length << std::endl;

  // --init 0 starts Davidson from det[0]; for the closed shell the HF determinant (lowest N
  // spin-orbitals) is the smallest value, so it is det[0] whenever it is in the basis.
  bool hf_first = true;
  for(size_t p = 0; p < 2*static_cast<size_t>(L); p++) {
    bool bit = (det[0][p / bit_length] >> (p % bit_length)) & 1;
    if( bit != (p < static_cast<size_t>(N)) ) { hf_first = false; break; }
  }
  if( !hf_first ) {
    std::cout << "main_gdb: WARNING the first determinant is not HF" << std::endl;
  }
  {
    std::ofstream ofs("gdb_dim.txt");
    ofs << det.size() << std::endl;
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
