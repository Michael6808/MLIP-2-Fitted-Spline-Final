#ifndef MLIP_RADIAL_BASIS_CHEBYSHEV_SPLINECUTOFF_H
#define MLIP_RADIAL_BASIS_CHEBYSHEV_SPLINECUTOFF_H

#include "radial_basis.h"      // AnyRadialBasis, as provided
#include "bspline_cutoff.h"    // BSplineCutoff helper
#include <vector>

// ============================================================================
// RadialBasis_Chebyshev_SplineCutoff
//
// Same recursion structure as RadialBasis_Chebyshev, but the hardcoded
// (r - max_dist)^2 envelope is replaced by a trainable cubic B-spline
// f(r), with the last two control points clamped to 0 so that
// f(max_dist) = 0 and f'(max_dist) = 0 -- reproducing the two properties
// (r-Rmax)^2 gave you, while the interior shape is now a fitted parameter
// set (NumCutoffParams() of them) suitable for optimization with the
// existing BFGS routine.
//
//   rb_vals[i] = scaling * f(r)  * T_i(ksi)
//   rb_ders[i] = scaling * (f'(r)*T_i(ksi) + f(r)*T_i'(ksi)*mult)
//
// where T_i(ksi) is the STANDARD (unweighted) Chebyshev recursion -- unlike
// RadialBasis_Chebyshev::RB_Calc, the envelope is no longer folded into the
// two-term recursion seed, because a spline isn't a simple polynomial in ksi.
//
// NOTE ON FILE I/O: I do not have RadialBasis.cpp, so the exact text format
// used by AnyRadialBasis::ReadRadialBasis / WriteRadialBasis for the common
// fields (min_dist, max_dist, rb_size, scaling) is not verified here. This
// class calls the base implementation for those fields and appends its own
// clearly-tagged "n_spline_ctrl" / "spline_params" block after. Please
// check this against RadialBasis.cpp (or an example .mtp RBChebyshev block)
// before trusting it against real .mtp files.
// ============================================================================
class RadialBasis_Chebyshev_SplineCutoff : public AnyRadialBasis
{
private:
	BSplineCutoff cutoff;
	int n_spline_ctrl;

public:
	std::string GetRBTypeString() override
	{
		return "RBChebyshev_SplineCutoff";
	}

	RadialBasis_Chebyshev_SplineCutoff(double _min_dist, double _max_dist, int _size,
	                                    int _n_spline_ctrl = 8)
		: AnyRadialBasis(_min_dist, _max_dist, _size), n_spline_ctrl(_n_spline_ctrl)
	{
		cutoff.Init(min_dist, max_dist, n_spline_ctrl);
	}

	// AnyRadialBasis(std::ifstream&) calls ReadRadialBasis(ifs) FROM WITHIN
	// THE BASE CONSTRUCTOR, which in C++ never dispatches to a derived
	// override (the vtable still points at AnyRadialBasis at that point).
	// So -- exactly like RadialBasis_vdW_damped does -- we delegate to a
	// placeholder-value constructor first (which finishes constructing the
	// object and sets the vtable to THIS derived type), then explicitly
	// call ReadRadialBasis(ifs) from the constructor BODY, where normal
	// virtual dispatch applies and correctly resolves to our override.
	RadialBasis_Chebyshev_SplineCutoff(std::ifstream& ifs)
		: RadialBasis_Chebyshev_SplineCutoff(0.0, 1.0, 1, 100)
	{
		ReadRadialBasis(ifs);
	}

	// Format matches AnyRadialBasis::WriteRadialBasis's convention exactly:
	// tab-indented "key = value" lines, tag read via `ifs >> tag`, then
	// `ifs.ignore(2)` to skip the " =" before reading the value.
	void ReadRadialBasis(std::ifstream& ifs) override
	{
		// Explicit (non-virtual) call to the base implementation: reads
		// optional "scaling", then "min_dist", "max_dist",
		// "radial_basis_size", and resizes rb_vals/rb_ders to rb_size.
		AnyRadialBasis::ReadRadialBasis(ifs);

		std::string tag;
		ifs >> tag;
		if (tag != "n_spline_ctrl")
			ERROR("Error reading .mtp file: expected n_spline_ctrl");
		ifs.ignore(2);
		ifs >> n_spline_ctrl;
		if (ifs.fail())
			ERROR("Error reading .mtp file");

		cutoff.Init(min_dist, max_dist, n_spline_ctrl);

		ifs >> tag;
		if (tag != "spline_params")
			ERROR("Error reading .mtp file: expected spline_params");
		ifs.ignore(2);
		std::vector<double> params(cutoff.NumFreeParams());
		for (double& p : params)
		{
			ifs >> p;
			if (ifs.fail())
				ERROR("Error reading .mtp file");
		}
		cutoff.SetFreeParams(params);
	}

	void WriteRadialBasis(std::ofstream& ofs) override
	{
		if (!ofs.is_open())
			ERROR("RadialBasis::WriteRadialBasis: Output stream isn't open");

		// Calls the base version, which itself calls GetRBTypeString() --
		// this IS a normal (non-constructor) virtual call, so it correctly
		// resolves to our override and prints "RBChebyshev_SplineCutoff".
		AnyRadialBasis::WriteRadialBasis(ofs);

		ofs << "\tn_spline_ctrl = " << n_spline_ctrl << '\n';
		std::vector<double> params;
		cutoff.GetFreeParams(params);
		ofs << "\tspline_params =";
		for (double p : params)
			ofs << ' ' << p;
		ofs << '\n';
	}

	void RB_Calc(double r) override
	{
		double mult = 2.0 / (max_dist - min_dist);
		double ksi = (2 * r - (min_dist + max_dist)) / (max_dist - min_dist);

		double f, f_der;
		cutoff.Eval(r, f, f_der);

		std::vector<double> T(rb_size), Td(rb_size);
		T[0] = 1.0;  Td[0] = 0.0;
		T[1] = ksi;  Td[1] = 1.0;
		for (int i = 2; i < rb_size; ++i)
		{
			T[i]  = 2 * ksi * T[i - 1] - T[i - 2];
			Td[i] = 2 * (T[i - 1] + ksi * Td[i - 1]) - Td[i - 2];
		}

		for (int i = 0; i < rb_size; ++i)
		{
			rb_vals[i] = scaling * f * T[i];
			rb_ders[i] = scaling * (f_der * T[i] + f * Td[i] * mult);
		}
	}

	void RB_Calc(double r, int i, int j) override { RB_Calc(r); }

	// --- Training interface, for hooking into BFGS -------------------------
	int NumCutoffParams() const { return cutoff.NumFreeParams(); }
	void SetCutoffParams(const std::vector<double>& p) { cutoff.SetFreeParams(p); }
	void GetCutoffParams(std::vector<double>& p) const { cutoff.GetFreeParams(p); }

	// AnyRadialBasis generic extra-parameter interface (see radial_basis.h)
	int NumExtraParams() const /*override */{ return NumCutoffParams(); }
	void GetExtraParams(std::vector<double>& p) const /*override*/ { GetCutoffParams(p); }
	void SetExtraParams(const std::vector<double>& p) /*override*/{ SetCutoffParams(p); }
	void RB_CalcExtraGrad(double r,
	                       std::vector<std::vector<double>>& d_rbvals,
	                       std::vector<std::vector<double>>& d_rbders) const /*override*/
	{
		RB_CalcCutoffGrad(r, d_rbvals, d_rbders);
	}

	// d_rbvals[i][k] = d(rb_vals[i]) / d(cutoff_param_k), same for d_rbders.
	// Call right after RB_Calc(r) for the same r (recomputes T, Td; cheap).
	void RB_CalcCutoffGrad(double r,
	                        std::vector<std::vector<double>>& d_rbvals,
	                        std::vector<std::vector<double>>& d_rbders) const
	{
		double mult = 2.0 / (max_dist - min_dist);
		double ksi = (2 * r - (min_dist + max_dist)) / (max_dist - min_dist);

		double f, f_der;
		std::vector<double> df_dp, dfder_dp;
		cutoff.EvalWithParamGrad(r, f, f_der, df_dp, dfder_dp);

		std::vector<double> T(rb_size), Td(rb_size);
		T[0] = 1.0;  Td[0] = 0.0;
		T[1] = ksi;  Td[1] = 1.0;
		for (int i = 2; i < rb_size; ++i)
		{
			T[i]  = 2 * ksi * T[i - 1] - T[i - 2];
			Td[i] = 2 * (T[i - 1] + ksi * Td[i - 1]) - Td[i - 2];
		}

		int np = (int)df_dp.size();
		d_rbvals.assign(rb_size, std::vector<double>(np, 0.0));
		d_rbders.assign(rb_size, std::vector<double>(np, 0.0));
		for (int i = 0; i < rb_size; ++i)
			for (int k = 0; k < np; ++k)
			{
				d_rbvals[i][k] = scaling * df_dp[k] * T[i];
				d_rbders[i][k] = scaling * (dfder_dp[k] * T[i] + df_dp[k] * Td[i] * mult);
			}
	}
};

#endif // MLIP_RADIAL_BASIS_CHEBYSHEV_SPLINECUTOFF_H