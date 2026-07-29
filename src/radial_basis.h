/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 *
 *   This file contributors: Alexander Shapeev, Evgeny Podryabinkin, Konstantin Gubaev
 */

#ifndef MLIP_RADIAL_BASIS_H
#define MLIP_RADIAL_BASIS_H

#include "mlip.h"
#include <array>
#include "bspline_cutoff.h"
#include "spline.h"

class AnyRadialBasis
{	
public:
	int rb_size;

	double min_dist;
	double max_dist;
	double scaling = 1.0; // all functions are multiplied by scaling 

	// values and derivatives, set by calc(r)
	std::vector<double> rb_vals;
	std::vector<double> rb_ders;

	virtual std::string GetRBTypeString()
	{
		return "RBAny";
	}

	virtual void ReadRadialBasis(std::ifstream& ifs);
	virtual void WriteRadialBasis(std::ofstream& ofs);

	AnyRadialBasis(double _min_dist, double _max_dist, int _size);
	AnyRadialBasis(std::ifstream& ifs);
	virtual ~AnyRadialBasis() {};
	
	virtual void RB_Calc(double r) = 0;	// calculates values and derivatives
	virtual void RB_Calc(double r, int i, int j) {RB_Calc(r);}

	// ------------------------------------------------------------------
	// Optional interface for radial bases with EXTRA trainable nonlinear
	// parameters beyond the linear regression_coeffs (e.g. a fitted
	// cutoff-envelope spline). Default implementations are no-ops so every
	// existing radial basis type is completely unaffected (NumExtraParams()
	// == 0 means callers skip the extra-parameter code paths entirely).
	//
	// RB_CalcExtraGrad(r, ...) must be called AFTER RB_Calc(r) for the same
	// r; it fills, for each of the rb_size basis functions xi and each of
	// the NumExtraParams() extra parameters k:
	//   d_rbvals[xi][k] = d(rb_vals[xi]) / d(extra_param_k)
	//   d_rbders[xi][k] = d(rb_ders[xi]) / d(extra_param_k)
	// ------------------------------------------------------------------
	virtual int NumExtraParams() const { return 0; }
	virtual void GetExtraParams(std::vector<double>& p) const { p.clear(); }
	virtual void SetExtraParams(const std::vector<double>& p) {}
	virtual void RB_CalcExtraGrad(double r,
	                               std::vector<std::vector<double>>& d_rbvals,
	                               std::vector<std::vector<double>>& d_rbders) const
	{
		d_rbvals.clear();
		d_rbders.clear();
	}
};



class RadialBasis_Shapeev : public AnyRadialBasis
{
private:
	static const int ALLOCATED_DEGREE = 11;
	double rb_coeffs[ALLOCATED_DEGREE + 1][ALLOCATED_DEGREE + 3];
	void InitShapeevRB();
	
public:	
	std::string GetRBTypeString() override
	{
		return "RBShapeev";
	}

	RadialBasis_Shapeev(double _min_dist, double _max_dist, int _size);
	RadialBasis_Shapeev(std::ifstream& ifs);

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};



class RadialBasis_Chebyshev : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBChebyshev";
	}

	RadialBasis_Chebyshev(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_Chebyshev(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_Cosine : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBCosine";
	}

	RadialBasis_Cosine(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_Cosine(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_Cubic : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBCubic";
	}

	RadialBasis_Cubic(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_Cubic(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_Quartic : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBQuartic";
	}

	RadialBasis_Quartic(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_Quartic(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_Quintic : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBQuintic";
	}

	RadialBasis_Quintic(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_Quintic(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_ThreeHalves : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBThreeHalves";
	}

	RadialBasis_ThreeHalves(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_ThreeHalves(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_SplineNF : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBSplineNF";
	}

	RadialBasis_SplineNF(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_SplineNF(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_Rann : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBRann";
	}

	RadialBasis_Rann(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_Rann(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};



class RadialBasis_Chebyshev_repuls : public AnyRadialBasis
{
public:
	std::string GetRBTypeString() override
	{
		return "RBChebyshev_repuls";
	}

	RadialBasis_Chebyshev_repuls(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_Chebyshev_repuls(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};



class RadialBasis_Chebyshev_SplineCutoff : public AnyRadialBasis
{
private:
	mutable BSplineCutoff cutoff;   // mutable: UpdateDomain() must be callable from RB_CalcCutoffGrad (const) to keep the knot vector in sync if min_dist/max_dist change after construction
	int n_spline_ctrl;

	// Scratch buffers for the Chebyshev recursion (T_i(ksi), T_i'(ksi)),
	// reused across calls instead of reallocated every RB_Calc/
	// RB_CalcCutoffGrad call -- both are hot paths, called once per
	// neighbor. mutable because RB_CalcCutoffGrad is const but still needs
	// to write into these.
	mutable std::vector<double> T_buf, Td_buf;
	mutable std::vector<double> df_dp_buf, dfder_dp_buf;

public:
	std::string GetRBTypeString() override
	{
		return "RBChebyshev_SplineCutoff";
	}

	RadialBasis_Chebyshev_SplineCutoff(double _min_dist, double _max_dist, int _size, int _n_spline_ctrl = 8);
	RadialBasis_Chebyshev_SplineCutoff(std::ifstream& ifs);

	void ReadRadialBasis(std::ifstream& ifs) override;
	void WriteRadialBasis(std::ofstream& ofs) override;

	void RB_Calc(double r) override;
	void RB_Calc(double r, int i, int j) override {RB_Calc(r);}

	// --- Training interface, for hooking into BFGS -------------------------
	int NumCutoffParams() const { return cutoff.NumFreeParams(); }
	void SetCutoffParams(const std::vector<double>& p) { cutoff.SetFreeParams(p); }
	void GetCutoffParams(std::vector<double>& p) const { cutoff.GetFreeParams(p); }

	// AnyRadialBasis generic extra-parameter interface (see above)
	int NumExtraParams() const override { return NumCutoffParams(); }
	void GetExtraParams(std::vector<double>& p) const override { GetCutoffParams(p); }
	void SetExtraParams(const std::vector<double>& p) override { SetCutoffParams(p); }
	void RB_CalcExtraGrad(double r,
	                       std::vector<std::vector<double>>& d_rbvals,
	                       std::vector<std::vector<double>>& d_rbders) const override;

	void RB_CalcCutoffGrad(double r,
	                        std::vector<std::vector<double>>& d_rbvals,
	                        std::vector<std::vector<double>>& d_rbders) const;
};



class RadialBasis_Taylor : public AnyRadialBasis
{
public:	
	std::string GetRBTypeString() override
	{
		return "RBTaylor";
	}

	RadialBasis_Taylor(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_Taylor(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_vdW : public AnyRadialBasis
{
public:
        static const double ZEROTH_POLY;
        static const double RECURSIVE_COEFF[22][3];
	std::string GetRBTypeString() override
	{
		return "RBvdW";
	}

	RadialBasis_vdW(double _min_dist, double _max_dist, int _size)
		: AnyRadialBasis(_min_dist, _max_dist, _size) {};
	RadialBasis_vdW(std::ifstream& ifs)
		: AnyRadialBasis(ifs) {};

	void RB_Calc(double r);
	void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};

class RadialBasis_vdW_damped : public AnyRadialBasis
{
public:
	static const double COV_RADII[2];
	const double multiplier = 100;
	double a1;
	double a2;

	std::string GetRBTypeString()
	{
		return "RBvdW_damped";
	}

	RadialBasis_vdW_damped(double _min_dist, double _max_dist, int _size,
	double _a1 = -0.33528, double _a2 = 2.86229) : AnyRadialBasis(_min_dist, _max_dist, _size), a1(_a1), a2(_a2)
	{
		if (rb_size > 2)
			ERROR("RadialBasis error: RadialBasis_vdW_damped size shouldn't be greater than 2.");
		rb_vals.resize(rb_size);
		rb_ders.resize(rb_size);
	}
	RadialBasis_vdW_damped(std::ifstream& ifs): RadialBasis_vdW_damped(0.0, 1.0, 1) {
		ReadRadialBasis(ifs);
		if (rb_size > 2)
			ERROR("RadialBasis error: RadialBasis_vdW_damped size shouldn't be greater than 2.");
		};

	void ReadRadialBasis(std::ifstream& ifs) override;
	void WriteRadialBasis(std::ofstream& ofs) override;

	void RB_Calc(double r){ERROR("RadialBasis error: RadialBasis_vdW_damped.RB_Calc(r) called");}
	void RB_Calc(double r, int i, int j) override;
};

class CinfRadialBasis : public AnyRadialBasis
{
private:
        void Init_CinfRadialBasis();
        int size_; // assumed >0
        double mindist_, maxdist_;
        double maxdist_sq_minus_eps; // maxdist after which return zero
        double min_to_max_ratio, maxdist_sq, exp_ratio;
        std::vector<std::array<double, 3>> recursive_coeffs;
        double zeroth_poly;
public:
        std::string GetRBTypeString() override
        {
                return "CinfRadialBasis";
        }

        CinfRadialBasis(double _min_dist, double _max_dist, int _size);
        CinfRadialBasis(std::ifstream& ifs);

        void RB_Calc(double r) override;
		void RB_Calc(double r, int i, int j) {RB_Calc(r);}
};


#endif // MLIP_RADIAL_BASIS_H