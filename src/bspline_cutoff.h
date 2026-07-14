#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>

// ============================================================================
// BSplineCutoff
//
// A degree-3 (cubic), open/clamped B-spline defined on [r_min, r_max] with
// n_ctrl control points, intended as a *trainable replacement* for the fixed
// (Rmax - r)^2 cutoff envelope in RadialBasis_Chebyshev.
//
// Why "clamped": an open-uniform knot vector with knot multiplicity = degree+1
// at both ends makes the spline INTERPOLATE its first and last control point
// exactly (a standard clamped-B-spline property). We exploit this:
//
//     c[n_ctrl-1] = 0   =>  f(r_max)  = 0
//     c[n_ctrl-2] = 0   =>  f'(r_max) = 0   (derivative at the clamped end
//                                            depends only on the last two
//                                            control points)
//
// So fixing the LAST TWO control points to zero reproduces both properties
// that (Rmax - r)^2 gave you "for free", while all other control points
// (c[0] .. c[n_ctrl-3]) are free, trainable shape parameters.
//
// Because a B-spline is LINEAR in its control points at fixed knots, the
// gradient of f(r) (and f'(r)) with respect to any free control point is
// just the corresponding basis function value (derivative), which this
// class exposes directly -- no autodiff / finite differences needed, so it
// plugs straight into a gradient-based optimizer such as the BFGS routine
// already used elsewhere in mlip-2's training driver.
// ============================================================================
class BSplineCutoff
{
public:
    static const int degree = 3; // cubic

    // r_min, r_max: domain (matches RadialBasis::min_dist / max_dist)
    // n_ctrl: number of control points (>= degree+2 recommended, e.g. 6-10)
    void Init(double r_min, double r_max, int n_ctrl)
    {
        if (n_ctrl < degree + 2)
            throw std::invalid_argument("BSplineCutoff: n_ctrl too small (need >= degree+2)");

        this->r_min = r_min;
        this->r_max = r_max;
        this->n_ctrl = n_ctrl;

        coeffs.assign(n_ctrl, 0.0);
        BuildClampedKnotVector();

        // Sensible default shape: emulate (Rmax - r)^2 initially so training
        // starts from a reasonable point, then let BFGS reshape it.
        for (int i = 0; i < n_ctrl - 2; ++i)
        {
            double r_i = r_min + (r_max - r_min) * double(i) / double(n_ctrl - 3);
            coeffs[i] = (r_max - r_i) * (r_max - r_i);
        }
        // Last two control points MUST stay 0 to keep f(Rmax)=0, f'(Rmax)=0.
        coeffs[n_ctrl - 2] = 0.0;
        coeffs[n_ctrl - 1] = 0.0;
    }

    int NumFreeParams() const { return n_ctrl - 2; }

    // Set the free (trainable) control points c[0..n_ctrl-3].
    // The last two entries are left at 0 regardless of input.
    void SetFreeParams(const std::vector<double>& p)
    {
        if ((int)p.size() != NumFreeParams())
            throw std::invalid_argument("BSplineCutoff::SetFreeParams: size mismatch");
        for (int i = 0; i < n_ctrl - 2; ++i)
            coeffs[i] = p[i];
        coeffs[n_ctrl - 2] = 0.0;
        coeffs[n_ctrl - 1] = 0.0;
    }

    void GetFreeParams(std::vector<double>& p) const
    {
        p.assign(coeffs.begin(), coeffs.begin() + (n_ctrl - 2));
    }

    // Value and derivative of the cutoff envelope at r.
    void Eval(double r, double& val, double& der) const
    {
        int span = FindSpan(r);
        std::vector<double> N(degree + 1), dN(degree + 1);
        BasisFunsAndDers(span, r, N, dN);

        val = 0.0;
        der = 0.0;
        for (int i = 0; i <= degree; ++i)
        {
            double c = coeffs[span - degree + i];
            val += N[i] * c;
            der += dN[i] * c;
        }
    }

    // dval_dp[k], dder_dp[k] = d(val)/d(c_k), d(der)/d(c_k) for k=0..NumFreeParams()-1
    // (zero for control points outside the local support of r, and always
    // zero for the last two clamped control points since they're not free).
    void EvalWithParamGrad(double r, double& val, double& der,
                            std::vector<double>& dval_dp, std::vector<double>& dder_dp) const
    {
        int span = FindSpan(r);
        std::vector<double> N(degree + 1), dN(degree + 1);
        BasisFunsAndDers(span, r, N, dN);

        val = 0.0;
        der = 0.0;
        dval_dp.assign(NumFreeParams(), 0.0);
        dder_dp.assign(NumFreeParams(), 0.0);

        for (int i = 0; i <= degree; ++i)
        {
            int k = span - degree + i;          // global control-point index
            double c = coeffs[k];
            val += N[i] * c;
            der += dN[i] * c;
            if (k < n_ctrl - 2)                  // only free (non-clamped) points
            {
                dval_dp[k] = N[i];
                dder_dp[k] = dN[i];
            }
        }
    }

private:
    double r_min = 0.0, r_max = 0.0;
    int n_ctrl = 0;
    std::vector<double> knots;   // size n_ctrl + degree + 1
    std::vector<double> coeffs;  // size n_ctrl

    void BuildClampedKnotVector()
    {
        int m = n_ctrl + degree + 1; // total knot count
        knots.assign(m, 0.0);
        int n_interior = n_ctrl - degree - 1;

        for (int i = 0; i <= degree; ++i)
            knots[i] = r_min;
        for (int i = 0; i < n_interior; ++i)
            knots[degree + 1 + i] = r_min + (r_max - r_min) * double(i + 1) / double(n_interior + 1);
        for (int i = 0; i <= degree; ++i)
            knots[m - 1 - i] = r_max;
    }

    // Cox-de Boor: find knot span index such that knots[span] <= r < knots[span+1]
    int FindSpan(double r) const
    {
        if (r >= r_max) return n_ctrl - 1;
        if (r <= r_min) return degree;
        int lo = degree, hi = n_ctrl; // n_ctrl == index one past last control point
        int mid = (lo + hi) / 2;
        while (r < knots[mid] || r >= knots[mid + 1])
        {
            if (r < knots[mid]) hi = mid; else lo = mid;
            mid = (lo + hi) / 2;
        }
        return mid;
    }

    // Nonzero basis functions N[0..degree] and their first derivatives dN[0..degree]
    // at the given span (standard NURBS-book style algorithm, degree hardcoded
    // generically via the recursion below).
    void BasisFunsAndDers(int span, double r, std::vector<double>& N, std::vector<double>& dN) const
    {
        std::vector<double> left(degree + 1), right(degree + 1);
        std::vector<std::vector<double>> ndu(degree + 1, std::vector<double>(degree + 1));
        ndu[0][0] = 1.0;

        for (int j = 1; j <= degree; ++j)
        {
            left[j] = r - knots[span + 1 - j];
            right[j] = knots[span + j] - r;
            double saved = 0.0;
            for (int r_ = 0; r_ < j; ++r_)
            {
                ndu[j][r_] = right[r_ + 1] + left[j - r_];
                double temp = ndu[r_][j - 1] / ndu[j][r_];
                ndu[r_][j] = saved + right[r_ + 1] * temp;
                saved = left[j - r_] * temp;
            }
            ndu[j][j] = saved;
        }

        N.assign(degree + 1, 0.0);
        for (int j = 0; j <= degree; ++j)
            N[j] = ndu[j][degree];

        // First derivatives, closed form for a single derivative order (k=1),
        // expressed via the already-computed ndu table (pk = degree-1):
        //   N'_{i,p} = p * ( N_{i-1,p-1}/ndu[p][i-1] - N_{i,p-1}/ndu[p][i] )
        dN.assign(degree + 1, 0.0);
        int pk = degree - 1;
        for (int r_ = 0; r_ <= degree; ++r_)
        {
            double term1 = (r_ > 0) ? ndu[r_ - 1][pk] / ndu[pk + 1][r_ - 1] : 0.0;
            double term2 = (r_ <= pk) ? ndu[r_][pk] / ndu[pk + 1][r_] : 0.0;
            dN[r_] = degree * (term1 - term2);
        }
    }
};