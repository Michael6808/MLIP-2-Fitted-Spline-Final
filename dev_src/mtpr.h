/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 */

#include "../src/basic_mlip.h"
#include "../src/common/multidimensional_arrays.h"

#ifndef MLIP_MTPR_H
#define MLIP_MTPR_H

class MLMTPR : virtual public AnyLocalMLIP
{
protected:
	void MemAlloc();

	void ReadLinearCoeffs(std::ifstream& ifs);				//Read linear regression coeffs from MTP file
	void WriteLinearCoeffs(std::ofstream& ofs);				//Write linear regression coeffs to MTP file


	int alpha_moments_count;						//	/=================================================================================================
	int alpha_index_basic_count;					//	|                                                                                                |
	int(*alpha_index_basic)[4];						//	|   Internal representation of Moment Tensor Potential basis                                     |
	int alpha_index_times_count;					//	|   These items is required for calculation of basis functions values and their derivatives      |
	int(*alpha_index_times)[4];						//	|                                                                                                |
	int *alpha_moment_mapping;						//	\=================================================================================================
	std::string pot_desc;
	std::string rbasis_type;

	double *moment_vals; //!< Array of basis function values calculated for certain atomic neighborhood
	Array3D moment_ders;//!< Array of basis function derivatives w.r.t. motion of neighboring atoms calculated for certain atomic neighborhood
	double *basis_vals;	//!< Array of the basis functions values calculated for certain neighbor	hood of the certain configuration
	Array3D basis_ders;	//!< Array derivatives w.r.t. each atom in neiborhood of the basis functions values calculated for certain neighborhood of the certain configuration

	Array3D moment_jacobian_;
	std::vector<double> site_energy_ders_wrt_moments_;
	std::vector<double> dist_powers_;
	std::vector<Vector3> coords_powers_;


	void CalcSiteEnergyDers(const Neighborhood& nbh) override;

public:
	double scaling = 1.0; //!< how to scale moments
	std::vector<double> regression_coeffs;
	Array3D radial_coeffs;								//!< array of radial coefficients
	std::vector<double> linear_coeffs;

	std::vector<double> linear_mults;					//!< array of multiplers for basis functions
	std::vector<double> theta_mults;					//!< fixed per-parameter scale factors for radial-basis extra
	                                                    //!< (e.g. spline cutoff) parameters: real_theta_k = stored_theta_k * theta_mults[k].
	                                                    //!< Computed ONCE at Load() time from theta's initial magnitude (unlike
	                                                    //!< linear_mults, which is designed to be periodically re-scaled via
	                                                    //!< Perform_scaling() -- theta_mults is intentionally NOT re-scaled
	                                                    //!< mid-training, since that would require simultaneously rescaling
	                                                    //!< BFGS's inv_hess to stay consistent, which the existing
	                                                    //!< linear_mults/Perform_scaling mechanism does not currently do safely
	                                                    //!< (that's why its call site is commented out in mtpr_trainer.cpp).
	std::vector<double> max_linear;						//!< maximum absolute values of basis functions

	std::vector<double> max_radial;                         	//!< maximum values of r.b.f on the training set

	bool inited = false;

	double* energy_cmpnts;								// Energy components for SLAE matrix
	Array3D forces_cmpnts;								// Force components for SLAE matrix
	double(*stress_cmpnts)[3][3];						// Stress components for SLAE matrix

	void CalcBasisFuncs(Neighborhood& Neighborhood, double* bf_vals); //Linear basic functions calculation
	void CalcBasisFuncsDers(const Neighborhood& Neighborhood);		//Linear basic functions and their derivatives calculation
	void CalcEFSComponents(Configuration& cfg);						//Calculate the components for linear regression matrix
	void CalcEComponents(Configuration& cfg);			//Calculate the components for linear regression matrix
	void CalcEFS(Configuration& cfg) override
	{
		// Sync theta ONCE per configuration here, rather than once per
		// atom inside CalcSiteEnergyDers (which is what caused a real,
		// avoidable slowdown -- SyncRadialBasisExtraParams involves a
		// small heap allocation + copy, and CalcSiteEnergyDers runs once
		// per atom, so that overhead was being paid many times over for
		// no benefit: theta doesn't change between atoms within a single
		// forward-pass evaluation). This is the natural once-per-config
		// entry point AnyLocalMLIP::CalcEFS calls into.
		SyncRadialBasisExtraParams();
		AnyLocalMLIP::CalcEFS(cfg);
	}

	void AccumulateCombinationGrad(	const Neighborhood& nbh,
									std::vector<double>& out_grad_accumulator,
									const double se_weight = 0.0,
									const Vector3* se_ders_weights = nullptr) override;
	MLMTPR():
		AnyLocalMLIP() {
	}
	MLMTPR(const std::string& mtpfnm) :
		AnyLocalMLIP() {
		Load(mtpfnm);
	}

	~MLMTPR();

	void ReadMTPBasis(std::ifstream& ifs);		// Read MTP basis from file	
	void WriteMTPBasis(std::ofstream& ofs);		// Write MTP basis for file

	void Load(const std::string& filename) override;
	void Save(const std::string& filename) override;

	void RadialCoeffsInit(std::ifstream& ifs_rad);
	void Perform_scaling();

	int CoeffCount() //!< number of coefficients
	{
		return (int)regression_coeffs.size();
	}
	double* Coeff() //!< coefficients themselves
	{
		return &regression_coeffs[0];
	}
	std::vector<double> LinCoeff()								//returns linear coefficients
	{
		// NOTE: +p_RadialBasis->NumExtraParams() accounts for the radial
		// basis's extra (e.g. spline cutoff) parameters, which sit between
		// the radial block and the linear block: [radial | theta | linear].
		// Without this term, Rsize would point INTO the theta block instead
		// of the actual linear coefficients whenever NumExtraParams() > 0.
		// For every existing radial basis type NumExtraParams() == 0, so
		// this is a no-op and Rsize is unchanged from before.
		int Rsize = p_RadialBasis->rb_size *species_count*species_count*radial_func_count
			+ p_RadialBasis->NumExtraParams();

		for (int i = Rsize; i < Rsize + alpha_count + species_count - 1;i++)
			linear_coeffs[i-Rsize]=regression_coeffs[i];


		return linear_coeffs;
	}
	void DistributeCoeffs()									//Combine radial and linear coefficients in one array
	{
		int radial_size = (int)regression_coeffs.size();
		int max_comp = species_count - 1;				//maximum index of component

		regression_coeffs.resize(radial_size + alpha_count + max_comp);


		if (linear_coeffs.size() == alpha_count)
		{
			for (int i = 0; i <= max_comp; i++)
				regression_coeffs[radial_size + i] = linear_coeffs[0];				//constants for component's site energy shift

			for (int i = 1; i < alpha_count; i++)
				regression_coeffs[radial_size + i + max_comp] = linear_coeffs[i];

		}
		else
			for (int i = 0; i < (int)linear_coeffs.size(); i++)
				regression_coeffs[radial_size + i] = linear_coeffs[i];

		linear_mults.resize(alpha_scalar_moments);
		max_linear.resize(alpha_scalar_moments);

		for (int i=0;i<alpha_scalar_moments;i++)
		{
			linear_mults[i]=1;
			max_linear[i]=1e-10;

		}


	}
	int Get_RB_size()
	{
		return p_RadialBasis->rb_size;
	}

	void AddPenaltyGrad(const double coeff, 
						double& out_penalty_accumulator, 
						Array1D* out_penalty_grad_accumulator) override;

	// --- Radial-basis extra (e.g. spline cutoff) parameter support ---------
	// See radial_basis.h's AnyRadialBasis::NumExtraParams()/SetExtraParams()
	// and mtpr_trainer_patch.txt / mtpr_accumulategrad_patch.txt for the
	// full design. Layout: regression_coeffs = [radial | theta | linear].
	void SyncRadialBasisExtraParams();      // copies regression_coeffs' theta slice into p_RadialBasis
	int NumRadialBasisExtraParams() const;  // = p_RadialBasis->NumExtraParams(); public accessor for callers like MTPR_trainer

	int alpha_count;								//!< Basis functions count 
	int alpha_scalar_moments;						//!< = alpha_count-1 (MTP-basis except constant function)
	int radial_func_count;							//!< number of radial basis functions used
	int species_count;							//!< number of components present in the potential

	void Orthogonalize();						//!<Orthogonalize the basic functions
};



#endif