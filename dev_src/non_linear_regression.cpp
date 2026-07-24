/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 */

#ifdef MLIP_MPI
#	include <mpi.h>
#endif

#include <random>
#include <ctime>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cmath>

#include "non_linear_regression.h"
#include "../src/common/bfgs.h"
#include "mtpr.h"

using namespace std;

void NonLinearRegression::AddLoss(const Configuration & orig)
{
	if (orig.size() == 0)
		return;

	Configuration cfg = orig;
	p_mlip->CalcEFS(cfg);

	int fn = norm_by_forces;
	double d = 0.1;
	double avef = 0;

	if (orig.has_forces())
		for (int ind = 0; ind < orig.size(); ind++)
			avef += orig.force(ind).NormSq() / orig.size();

	if (wgt_eqtn_forces != 0 && orig.has_forces())
		for (int i=0; i<cfg.size(); i++)
		{
			double wgt = (wgt_rel_forces<=0.0) ?
						 wgt_eqtn_forces :
						 wgt_eqtn_forces*wgt_rel_forces / (orig.force(i).NormSq() + wgt_rel_forces);

			if (weighting == "structures")
				wgt /= cfg.size();

			loss_ += wgt * (orig.force(i) - cfg.force(i)).NormSq() * d/ (d + fn*avef);
		}

	double wgt_energy = wgt_eqtn_energy;
	double wgt_stress = wgt_eqtn_stress;

	if (weighting == "structures")
	{
		wgt_energy /= cfg.size();
		wgt_stress /= cfg.size();
	}
	else if (weighting == "molecules")
	{
		wgt_energy *= cfg.size();
		wgt_stress *= cfg.size();
	}

	if (wgt_stress!=0 && orig.has_stresses())
		loss_ += wgt_stress * (orig.stresses-cfg.stresses).NormFrobeniusSq() 
				 * (1.0/cfg.size());

	p_mlip->AddPenaltyGrad(wgt_eqtn_constr, loss_);

	// it is important to add energy latest - less round-off errors this way
	if (wgt_energy!=0 && orig.has_energy())
		loss_ += wgt_energy * (orig.energy-cfg.energy)*(orig.energy-cfg.energy) 
				 * d / ((d + fn*avef)*cfg.size());
}

void NonLinearRegression::AddLossGrad(const Configuration & orig)
{
	if (orig.size() == 0)
		return;

	loss_grad_.resize(p_mlip->CoeffCount());

	Configuration cfg = orig;
	p_mlip->CalcEFS(cfg);
	//for (int i = 0; i < p_mlip->CoeffCount(); i++)
	//	cout << p_mlip->Coeff()[i] << " ";
	//cout << endl;

	// the derivatives of loss_ wrt energy, forces and stresses
	double dLdE;
	dLdF.resize(cfg.size());

	int fn = norm_by_forces;
	double d = 0.1;
	double avef = 0;

	if (orig.has_forces())
		for (int ind = 0; ind < orig.size(); ind++)
			avef += orig.force(ind).NormSq() / orig.size();

	// it is important to add the energy latest - less round-off errors this way
	if (wgt_eqtn_forces != 0 && orig.has_forces())
		for (int i = 0; i < cfg.size(); i++)
		{
			double wgt = (wgt_rel_forces<=0.0) ?
						 wgt_eqtn_forces :
						 wgt_eqtn_forces*wgt_rel_forces / (orig.force(i).NormSq() + wgt_rel_forces);

			if (weighting == "structures")
				wgt /= cfg.size();

			loss_ += wgt * (cfg.force(i) - orig.force(i)).NormSq() * d / (d + fn*avef);
			dLdF[i] = 2.0 * wgt * (cfg.force(i) - orig.force(i)) * d / (d + fn*avef);
		}
	else
		FillWithZero(dLdF);

	double wgt_energy = wgt_eqtn_energy;
	double wgt_stress = wgt_eqtn_stress;

	if (weighting == "structures")
	{
		wgt_energy /= cfg.size();
		wgt_stress /= cfg.size();
	}
	else if (weighting == "molecules")
	{
		wgt_energy *= cfg.size();
		wgt_stress *= cfg.size();
	}

	if (wgt_stress!=0 && orig.has_stresses())
	{
		loss_ += wgt_stress * (cfg.stresses - orig.stresses).NormFrobeniusSq() / cfg.size();
		dLdS = -2.0 * wgt_stress * (cfg.stresses - orig.stresses) * (1.0/cfg.size());
	}
	else
		dLdS *= 0.0;

	if (wgt_energy!=0 && orig.has_energy())
	{
		loss_ += wgt_energy * (cfg.energy - orig.energy)*(cfg.energy - orig.energy) *d/ ((d + fn*avef)*cfg.size());
		dLdE = 2.0 * wgt_energy * (cfg.energy - orig.energy)*d /((d + fn*avef)*cfg.size());
	}
	else
		dLdE = 0.0;

	p_mlip->AddPenaltyGrad(wgt_eqtn_constr, loss_, &loss_grad_);

	// Now we compute gradients, this adds to loss_grad_
	p_mlip->AccumulateEFSCombinationGrad(cfg, dLdE, dLdF, dLdS, loss_grad_);
}


// Calculates objective function summed over train_set
double NonLinearRegression::ObjectiveFunction(vector<Configuration>& training_set)
{
	loss_ = 0.0;
	for (const Configuration& cfg : training_set)
		AddLoss(cfg);
	return loss_;
}

// Calculates objective function summed over train_set with their gradients
void NonLinearRegression::CalcObjectiveFunctionGrad(vector<Configuration>& training_set)
{
	loss_ = 0.0;
	loss_grad_.resize(p_mlip->CoeffCount());
	FillWithZero(loss_grad_);

	for (const Configuration& cfg : training_set) 
		AddLossGrad(cfg);
}

#ifdef MLIP_MPI
void NonLinearRegression::Train(std::vector<Configuration>& train_set)
{
	int mpi_rank;
	int mpi_size;
	MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

	if (mpi_rank == 0)
	{
    std::stringstream logstrm1;
		logstrm1	<< "\tTrainer(default): Training over "
			<< train_set.size() << " configurations" << endl;
    MLP_LOG("dev",logstrm1.str());
	}

	int size = p_mlip->CoeffCount();
	double *x = p_mlip->Coeff();

        int m = (int)train_set.size(); // train set size on the current core
        int K = m;                     // train set size over all cores

        MPI_Allreduce(&m, &K, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        BFGS bfgs;
        double bfgs_f;
        Array1D bfgs_g(size);

        bfgs.Set_x(x, size);

        for (int i = 0; i < size; i++)
                for (int j = 0; j < size; j++)
			if (i == j)
                                bfgs.inv_hess(i,j) = 1;
                        else
                                bfgs.inv_hess(i,j) = 0;

        int max_step_count = 500;
        double linstop = 1e-6;
        int num_step = 0;
        double linf = 9e99;
        bool converge = false;
        bool linesearch = false;

        while (!converge)
        {
                if (!linesearch)
                {
					//if (mpi_rank == 0) cout << num_step << endl;
                        if (mpi_rank == 0)
                                bfgs.Set_x(x, size);

                        MPI_Bcast(&x[0], size, MPI_DOUBLE, 0, MPI_COMM_WORLD);

                        //if (mpi_rank == 0) {
                        //        p_mlip->Save("current.mlip");
                        //}

                }

                for (int i = 0; i < size; i++)
                        x[i] = bfgs.x(i);

                MPI_Bcast(&x[0], size, MPI_DOUBLE, 0, MPI_COMM_WORLD);

                CalcObjectiveFunctionGrad(train_set);
                loss_ /= K;
                for (int i = 0; i < size; i++)
                        loss_grad_[i] /= K;

		MPI_Barrier(MPI_COMM_WORLD);
                MPI_Reduce(&loss_, &bfgs_f, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(&loss_grad_[0], &bfgs_g[0], size, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

                if (mpi_rank == 0) {
                        if (!converge) {
                                bfgs.Iterate(bfgs_f,bfgs_g);
				//if (!linesearch) {
		            //            cout << bfgs_f << endl;
					//for (int i = 0; i < size; i++)
					//	cout << bfgs.x(i) << " ";
					//cout << endl;
					//for (int i = 0; i < size; i++)
					//	cout << bfgs_g[i] << " ";
					//cout << endl;
				//}

                                while (abs(bfgs.x(0) - x[0]) > 0.5) 
                                        bfgs.ReduceStep(0.25);
                        }
                }

                linesearch = bfgs.is_in_linesearch();

                if (!linesearch) {
                        if (mpi_rank == 0) {

                                num_step++;
                                //cout << num_step << endl;

                                if (num_step % 100 == 0)
                                {
                                        if ((linf - bfgs_f) / bfgs_f < linstop)
                                        {
                                                converge = true;
                                        }

                                        //cout << (linf - bfgs_f) << " " << linf << " " << bfgs_f << endl;

                                        linf = bfgs_f;
                                }

                                if (num_step >= max_step_count || bfgs_f < 1E-15)
                                {
                                        converge = true;
                                }
                        }
                }

		MPI_Barrier(MPI_COMM_WORLD);
                MPI_Bcast(&converge, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
                MPI_Bcast(&linesearch, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
                MPI_Bcast(&num_step, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }

	if (mpi_rank == 0)
	{
		if (!converge)
			Warning("Convergence was not achieved while training");
		else // Ok
    {
      std::stringstream logstrm1;
			logstrm1 << "\tTrainer(default): Training# "
					<< ++train_cntr << " complete" << endl;
      MLP_LOG("dev",logstrm1.str());
    }
	}
}
#else
void NonLinearRegression::Train(std::vector<Configuration>& train_set)
{
	int size = p_mlip->CoeffCount();
	double *x = p_mlip->Coeff();

        BFGS bfgs;
        double bfgs_f;
        Array1D bfgs_g(size);

        bfgs.Set_x(x, size);

        for (int i = 0; i < size; i++)
                for (int j = 0; j < size; j++)
			if (i == j)
                                bfgs.inv_hess(i,j) = 1;
                        else
                                bfgs.inv_hess(i,j) = 0;

        int max_step_count = 500;
        double linstop = 1e-6;
        int num_step = 0;
        double linf = 9e99;
        bool converge = false;
        bool linesearch = false;

        while (!converge)
        {
                if (!linesearch)
                {
                        bfgs.Set_x(x, size);

                        //p_mlip->Save("current.mlip");

                }

                for (int i = 0; i < size; i++)
                        x[i] = bfgs.x(i);

                CalcObjectiveFunctionGrad(train_set);
                loss_ /= train_set.size();
                for (int i = 0; i < size; i++)
                        loss_grad_[i] /= train_set.size();

		bfgs_f = loss_;
		memcpy(&bfgs_g[0], &loss_grad_[0], p_mlip->CoeffCount()*sizeof(double));		

                if (!converge) {
                        bfgs.Iterate(bfgs_f,bfgs_g);
			//if (!linesearch) {
	                        //cout << bfgs_f << endl;
				//for (int i = 0; i < size; i++)
				//	cout << bfgs.x(i) << " ";
				//cout << endl;
				//for (int i = 0; i < size; i++)
				//	cout << bfgs_g[i] << " ";
				//cout << endl;
			//}

                        while (abs(bfgs.x(0) - x[0]) > 0.5) 
                                bfgs.ReduceStep(0.25);
                }

                linesearch = bfgs.is_in_linesearch();

                if (!linesearch) {

                       num_step++;
                        //cout << num_step << endl;

                        if (num_step % 100 == 0)
                        {
                                if ((linf - bfgs_f) / bfgs_f < linstop)
                                {
                                        converge = true;
                                }

                                //cout << (linf - bfgs_f) << " " << linf << " " << bfgs_f << endl;

                                linf = bfgs_f;
                        }

                        if (num_step >= max_step_count || bfgs_f < 1E-15)
                        {
                                converge = true;
                        }

                }

        }

	if (!converge)
		Warning("Convergence was not achieved while training");
	else // Ok
  {
    std::stringstream logstrm1;
		logstrm1 << "\tTrainer(default): Training# "
			<< ++train_cntr << " complete" << endl;
    MLP_LOG("dev",logstrm1.str());
  }
}
#endif

bool NonLinearRegression::CheckLossConsistency_debug(Configuration cfg, double displacement, double control_delta)
{
	default_random_engine generator(777);
	uniform_real_distribution<double> distribution(0.0, 1.0);
	double delta_c = displacement;
	double dloss_actual;
	double rel_err_max = 0;
	int worst_idx = -1;
	double worst_predict = 0, worst_actual = 0;
	int n = p_mlip->CoeffCount();
	vector<double> dloss_predict(n);
	vector<double> dloss_actual_all(n);

	vector<Configuration> train_set(1, cfg);

	// Contained here (not in the production hot path): MLMTPR-specific
	// radial-basis "extra parameter" (theta) support needs an explicit
	// sync from Coeff() into p_RadialBasis after each perturbation below,
	// since RB_Calc only ever reads p_RadialBasis's own internal copy.
	// dynamic_cast keeps this entirely local to this diagnostic function --
	// no change to the generic AnyLocalMLIP interface, and zero overhead
	// for every other potential type (cast is null, sync calls skipped).
	MLMTPR* p_mtpr_for_sync = dynamic_cast<MLMTPR*>(p_mlip);

	//for (int i=0; i<n; i++)
		//p_mlip->Coeff()[i] = distribution(generator);

	if (p_mtpr_for_sync) p_mtpr_for_sync->SyncRadialBasisExtraParams();
	CalcObjectiveFunctionGrad(train_set);

	//double loss0 = loss_;
	double lossp, lossm;

	for (int i=0; i<n; i++)
		dloss_predict[i] = loss_grad_[i];

	for (int i=0; i<n; i++)
	{
		p_mlip->Coeff()[i] += delta_c;
		if (p_mtpr_for_sync) p_mtpr_for_sync->SyncRadialBasisExtraParams();
		//cout << p_mlip->Coeff()[i] << " ";
		lossp = ObjectiveFunction(train_set);
		p_mlip->Coeff()[i] -= 2*delta_c;
		if (p_mtpr_for_sync) p_mtpr_for_sync->SyncRadialBasisExtraParams();
		//cout << p_mlip->Coeff()[i] << endl;
		lossm = ObjectiveFunction(train_set);
		p_mlip->Coeff()[i] += delta_c;
		if (p_mtpr_for_sync) p_mtpr_for_sync->SyncRadialBasisExtraParams();
		dloss_actual = (lossp - lossm) / (2*displacement);
		dloss_actual_all[i] = dloss_actual;

		//cout << i << " " << lossp << " " << lossm << endl;
		//cout << loss_grad_[i] << " " << dloss_actual << " " << fabs(dloss_actual-loss_grad_[i]) << endl; 

		// Epsilon-floored denominator: a raw relative-error metric blows up
		// to "inf" whenever the finite-difference estimate happens to round
		// to exactly 0.0 (very possible for genuinely near-zero-gradient
		// coefficients, given displacement*true_gradient can easily fall
		// below double-precision noise for typical loss magnitudes) --
		// that's a flaw in the metric, not necessarily a real discrepancy.
		// Flooring the denominator avoids flagging those as false failures
		// while leaving well-conditioned (non-near-zero) coefficients'
		// relative error computed normally.
		double denom = std::max(std::abs(dloss_actual), 1e-8);
		double this_rel_err = std::abs(dloss_actual - dloss_predict[i]) / denom;
		if (this_rel_err > rel_err_max)
		{
			rel_err_max = this_rel_err;
			worst_idx = i;
			worst_predict = dloss_predict[i];
			worst_actual = dloss_actual;
		}
	}

	if (rel_err_max >= control_delta)
		std::cerr << "CheckLossConsistency_debug FAILED: worst coefficient index = " << worst_idx
		          << " / " << n << " (rel_err = " << rel_err_max
		          << ", analytic grad = " << worst_predict
		          << ", finite-diff grad = " << worst_actual << ")" << std::endl;

	// DIAGNOSTIC: unconditionally print theta's known index range for this
	// specific 18.mtp (C=2,K=5,R=8 -> radial block [0,160), theta [160,166))
	// regardless of what the whole-array worst-index search above picked up
	// -- lets us see theta's actual analytic-vs-finite-diff agreement
	// directly, without it being masked or falsely dominated by unrelated
	// near-zero-gradient radial coefficients elsewhere in the array.
	{
		int theta_lo = 160, theta_hi = 166;
		if (theta_hi <= n)
		{
			std::cerr << "--- theta range [" << theta_lo << "," << theta_hi << ") diagnostic ---" << std::endl;
			for (int i = theta_lo; i < theta_hi; i++)
			{
				double denom = std::max(std::abs(dloss_actual_all[i]), 1e-8);
				double rel = std::abs(dloss_actual_all[i] - dloss_predict[i]) / denom;
				std::cerr << "  theta[" << (i - theta_lo) << "] (global idx " << i << "): "
				          << "analytic = " << dloss_predict[i]
				          << ", finite-diff = " << dloss_actual_all[i]
				          << ", rel_err = " << rel << std::endl;
			}
		}
	}

	// DIAGNOSTIC: gradient MAGNITUDE comparison across coefficient classes
	// -- this is what actually determines whether BFGS's single step size
	// behaves well across theta vs. everything else, NOT parameter value
	// scale (which is what the earlier, failed theta_mults attempt wrongly
	// calibrated against). Prints min/max/mean |analytic gradient| for the
	// radial block [0,160) and the species+moment tail [166,n), for direct
	// comparison against theta's own values printed just above. Uses
	// dloss_predict, already computed above -- zero extra cost.
	{
		auto print_stats = [&](const char* label, int lo, int hi) {
			if (lo >= hi || hi > n) return;
			double mn = 1e300, mx = 0.0, sum = 0.0;
			int cnt = 0;
			for (int i = lo; i < hi; i++) {
				double v = std::abs(dloss_predict[i]);
				mn = std::min(mn, v);
				mx = std::max(mx, v);
				sum += v;
				cnt++;
			}
			std::cerr << "  " << label << " [" << lo << "," << hi << "): "
			          << "min|grad|=" << mn << " max|grad|=" << mx
			          << " mean|grad|=" << (cnt ? sum / cnt : 0.0)
			          << " (n=" << cnt << ")" << std::endl;
		};
		std::cerr << "--- gradient magnitude comparison across coefficient classes ---" << std::endl;
		print_stats("radial ", 0, 160);
		print_stats("theta  ", 160, 166);
		print_stats("species+moment", 166, n);
	}

	return (rel_err_max < control_delta);
}