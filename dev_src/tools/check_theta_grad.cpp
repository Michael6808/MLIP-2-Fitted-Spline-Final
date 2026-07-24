/*
 * Standalone finite-difference gradient check for the spline-cutoff MTP.
 * Reuses MLIP-2's own NonLinearRegression::CheckLossConsistency_debug
 * (via MTPR_trainer, which inherits it unmodified) -- the exact same
 * machinery dev_self_test.cpp's "MTPR loss gradient test" uses, just
 * pointed at your real 18.mtp and train.cfg instead of the test fixtures.
 *
 * This exercises the REAL training code path end to end:
 *   CheckLossConsistency_debug -> CalcObjectiveFunctionGrad
 *     -> AddLossGrad -> AccumulateEFSCombinationGrad
 *     -> AccumulateCombinationGrad (the function patched throughout this thread)
 *
 * Build (adjust flags to match your normal dev_src build):
 *   mpicxx -O2 -I<path to dev_src> -I<path to src> -std=c++11 -DMLIP_DEV \
 *       check_theta_grad.cpp -o check_theta_grad \
 *       <all the .o files your normal `mlp` build produces, or link against
 *        the same object files / static lib your Makefile already builds>
 *
 * Usage:
 *   ./check_theta_grad 18.mtp train.cfg [num_configs] [displacement] [control_delta]
 *
 * IMPORTANT: make sure the theta gradient is FULLY re-enabled in mtpr.cpp
 * before running this (both "if (P > 0)" and the force-path "if (... && 
 * se_ders_weights != nullptr)" should be plain conditions, no "false &&").
 * This test is only meaningful against the real, fully-enabled gradient.
 */

#include "mtpr.h"
#include "mtpr_trainer.h"
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <exception>

#ifdef MLIP_MPI
#include <mpi.h>
#endif

void CustomTerminateHandler()
{
    std::cerr << "\n=== std::terminate invoked -- attempting to extract in-flight exception ===\n";
    try
    {
        throw;  // rethrow whatever exception is currently propagating, if any
    }
    catch (const MlipException& e)
    {
        std::cerr << "MlipException (via terminate handler): " << e.What() << std::endl;
    }
    catch (const std::exception& e)
    {
        std::cerr << "std::exception (via terminate handler): " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "Unknown/non-exception termination (via terminate handler)." << std::endl;
    }
    std::cerr << "=== end terminate handler output ===\n" << std::endl;
    std::abort();
}

int main(int argc, char** argv)
{
    std::set_terminate(CustomTerminateHandler);

#ifdef MLIP_MPI
    MPI_Init(&argc, &argv);
    int mpi_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
#else
    int mpi_rank = 0;
#endif

    if (argc < 3)
    {
        if (mpi_rank == 0)
            std::cerr << "Usage: " << argv[0]
                      << " <pot.mtp> <configs_file> [num_configs=3] [displacement=1e-6] [control_delta=1e-2]"
                      << std::endl;
        return 1;
    }

    std::string mtp_file = argv[1];
    std::string cfg_file = argv[2];
    int num_configs = (argc > 3) ? std::atoi(argv[3]) : 3;
    double displacement = (argc > 4) ? std::atof(argv[4]) : 1e-6;
    double control_delta = (argc > 5) ? std::atof(argv[5]) : 1e-2;

    if (mpi_rank == 0)
    {
        std::cout << "Loading potential: " << mtp_file << std::endl;
        std::cout << "Loading configs from: " << cfg_file << std::endl;
        std::cout << "Checking first " << num_configs << " configuration(s), "
                  << "displacement=" << displacement << ", control_delta=" << control_delta
                  << std::endl;
    }

    try
    {
        MLMTPR mtpr(mtp_file);

        if (mpi_rank == 0)
            std::cout << "CoeffCount() = " << mtpr.CoeffCount() << std::endl;

        // Small nonzero weights on energy/forces so both gradient paths (the
        // energy-path mom_theta_jacobian_ AND the force-path
        // mom_theta_coord_jacobian_) actually get exercised by this test --
        // zero force weight would silently skip checking the force-path term.
        MTPR_trainer nlr(&mtpr, /*opt_en_coeff=*/1.0, /*opt_fr_coeff=*/1.0, /*opt_st_coeff=*/0.0);

        std::ifstream ifs(cfg_file, std::ios::binary);
        if (!ifs.is_open())
        {
            if (mpi_rank == 0)
                std::cerr << "ERROR: could not open " << cfg_file << std::endl;
            return 1;
        }

        Configuration cfg;
        int count = 0, fail_count = 0;
        while (count < num_configs && cfg.Load(ifs))
        {
            bool ok = nlr.CheckLossConsistency_debug(cfg, displacement, control_delta);
            if (mpi_rank == 0)
                std::cout << "Config " << count << ": " << (ok ? "PASS" : "FAIL") << std::endl;
            if (!ok)
                fail_count++;
            count++;
        }
        ifs.close();

        if (mpi_rank == 0)
        {
            if (count == 0)
                std::cerr << "WARNING: no configurations were loaded from " << cfg_file << std::endl;
            std::cout << (fail_count == 0 && count > 0 ? "ALL PASSED" : "SOME FAILED") << std::endl;
        }

#ifdef MLIP_MPI
        MPI_Finalize();
#endif
        return (fail_count > 0) ? 1 : 0;
    }
    catch (const MlipException& e)
    {
        std::cerr << "MlipException caught: " << e.What() << std::endl;
#ifdef MLIP_MPI
        MPI_Finalize();
#endif
        return 1;
    }
    catch (const std::exception& e)
    {
        std::cerr << "std::exception caught: " << e.what() << std::endl;
#ifdef MLIP_MPI
        MPI_Finalize();
#endif
        return 1;
    }
    catch (...)
    {
        std::cerr << "Unknown exception caught (not derived from std::exception or MlipException)" << std::endl;
#ifdef MLIP_MPI
        MPI_Finalize();
#endif
        return 1;
    }
}