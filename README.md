# Trainable B-Spline Cutoff for MLIP-2 MTP: How the Fitting Works

This document walks the entire fitting pipeline for the `RBChebyshev_SplineCutoff`
radial basis, end to end: what the trainable object is, where its parameters live,
how they enter the forward pass (energies/forces/stresses), how their gradient is
computed, and how BFGS moves them. Each stage is anchored to the file and function
where it happens.

Files involved:

| File | Role |
|---|---|
| `bspline_cutoff.h` | The spline itself: evaluation + analytic parameter gradients |
| `radial_basis.h/.cpp` | `RadialBasis_Chebyshev_SplineCutoff`: folds the spline into the Chebyshev radial basis; generic "extra parameter" interface |
| `mtpr.h/.cpp` | `MLMTPR`: parameter vector layout, sync into the radial basis, backpropagation of the loss to every parameter (incl. theta) |
| `non_linear_regression.cpp` | Loss definition (E/F/S weighted squared errors) and the BFGS training loop |
| `bfgs.h/.cpp` | Quasi-Newton engine + linesearch |
| `mtpr_train.cpp` | Driver: init, linear pre-fit, `Rescale`, BFGS, save |

Throughout, **theta** (θ) means the spline's free control points — the extra
nonlinear parameters being fitted alongside MTP's usual radial and linear
coefficients.

---

## 1. The trainable object: a clamped cubic B-spline (`bspline_cutoff.h`)

The stock Chebyshev basis hardcodes the cutoff envelope `(Rmax − r)²`. The spline
replaces that envelope with `f(r)`, a degree-3 clamped B-spline on
`[min_dist, max_dist]` with `n_ctrl` control points. Clamping (knot multiplicity
degree+1 at both ends) makes the spline interpolate its end control points, so
fixing the **last two** control points to zero reproduces the two properties the
hardcoded envelope provided for free — `f(Rmax) = 0` and `f'(Rmax) = 0`:

```cpp
// bspline_cutoff.h, Init()
// Last two control points MUST stay 0 to keep f(Rmax)=0, f'(Rmax)=0.
coeffs[n_ctrl - 2] = 0.0;
coeffs[n_ctrl - 1] = 0.0;
```

Everything else is free, so the number of fitted parameters is:

```cpp
int NumFreeParams() const { return n_ctrl - 2; }
```

`Init()` seeds the free control points to emulate `(Rmax − r)²`, so training
starts from the stock behavior and BFGS reshapes it from there.

The property the whole gradient scheme rests on: **a B-spline is linear in its
control points**. Therefore `∂f(r)/∂c_k` is just the k-th basis function value at
`r`, and `∂f'(r)/∂c_k` its derivative — no autodiff or finite differences needed.
`EvalWithParamGrad` returns both, restricted to the free (non-clamped) points:

```cpp
// bspline_cutoff.h, EvalWithParamGrad()
val += N[i] * c;
der += dN[i] * c;
if (k < n_ctrl - 2)                  // only free (non-clamped) points
{
    dval_dp[k] = N[i];
    dder_dp[k] = dN[i];
}
```

`BasisFunsAndDers` is the standard NURBS-book Cox–de Boor evaluation, with a
0/0 → 0 convention at the repeated boundary knots (a legitimately degenerate case
for clamped splines, and the source of an earlier NaN in the derivative path).
`UpdateDomain` rebuilds the knot vector without touching the control points if
`min_dist`/`max_dist` change after construction (e.g. `--update-mindist`).

---

## 2. Folding the spline into the radial basis (`radial_basis.cpp`)

`RadialBasis_Chebyshev_SplineCutoff::RB_Calc(r)` produces the same
`rb_vals`/`rb_ders` arrays every other radial basis produces, but with the
envelope factored out as `f(r)`:

```cpp
// radial_basis.cpp, RB_Calc()
//   rb_vals[i] = scaling * f(r)  * T_i(ksi)
//   rb_ders[i] = scaling * (f'(r)*T_i(ksi) + f(r)*T_i'(ksi)*mult)
double f, f_der;
cutoff.Eval(r, f, f_der);
...
for (int i = 0; i < rb_size; i++)
{
    rb_vals[i] = scaling * f * T_buf[i];
    rb_ders[i] = scaling * (f_der * T_buf[i] + f * Td_buf[i] * mult);
}
```

`T_i(ksi)` is the plain Chebyshev recursion in the rescaled coordinate `ksi`.
Unlike stock `RadialBasis_Chebyshev`, the envelope can no longer be folded into
the recursion seed (a spline isn't a polynomial in `ksi`), so it multiplies
outside.

The parameter gradient mirrors this by product rule, substituting
`∂f/∂θ_k` and `∂f'/∂θ_k` from `EvalWithParamGrad`:

```cpp
// radial_basis.cpp, RB_CalcCutoffGrad()
d_rbvals[i][k] = scaling * df_dp_buf[k] * T_buf[i];
d_rbders[i][k] = scaling * (dfder_dp_buf[k] * T_buf[i] + df_dp_buf[k] * Td_buf[i] * mult);
```

so `d_rbvals[xi][k] = ∂(rb_vals[xi])/∂θ_k` and likewise for the r-derivatives.

### The generic "extra parameters" interface (`radial_basis.h`)

So that `MLMTPR` never has to know it is talking to a spline specifically, the
base class exposes an opt-in interface whose defaults are no-ops:

```cpp
// radial_basis.h, AnyRadialBasis
virtual int NumExtraParams() const { return 0; }
virtual void GetExtraParams(std::vector<double>& p) const { p.clear(); }
virtual void SetExtraParams(const std::vector<double>& p) {}
virtual void RB_CalcExtraGrad(double r, ...)
```

`RadialBasis_Chebyshev_SplineCutoff` overrides these to forward to the cutoff
(`NumExtraParams() == NumCutoffParams()`, `RB_CalcExtraGrad` →
`RB_CalcCutoffGrad`). Every existing radial basis reports `P = 0` and all
theta code paths in `mtpr.cpp` skip themselves — that is the mechanism that keeps
stock potentials completely unaffected.

---

## 3. Where theta lives: the flat parameter vector (`mtpr.cpp` / `mtpr.h`)

BFGS optimizes a single flat vector, `MLMTPR::regression_coeffs`. Its layout is:

```
[ radial coeffs (C*C*K*R) | theta (P) | species consts (C) | moment coeffs (alpha_count-1) ]
```

Theta is inserted **between** the radial block and the linear tail during
`Load()`, immediately after the radial coefficients are read and *before*
`DistributeCoeffs()` appends the linear tail:

```cpp
// mtpr.cpp, Load()
std::vector<double> theta;
p_RadialBasis->GetExtraParams(theta);   // REAL (physical) values
int P = (int)theta.size();
theta_mults.assign(P, 1.0);
regression_coeffs.insert(regression_coeffs.end(), theta.begin(), theta.end());
```

The placement matters: `MTPR_trainer`'s linear solver locates the linear tail by
counting backward from `regression_coeffs.size()`, so theta must not sit *after*
the tail. Correspondingly, every accessor that walks past the radial block was
given a `+P` offset. The linear-coefficient view:

```cpp
// mtpr.h, LinCoeff()
int Rsize = p_RadialBasis->rb_size * species_count * species_count * radial_func_count
    + p_RadialBasis->NumExtraParams();
```

and the per-basis-function rescaling used during training:

```cpp
// mtpr.cpp, Perform_scaling()
regression_coeffs[C*C*R*K + P + j + species_count] *= linear_mults[j];
```

`CoeffCount()` is simply `regression_coeffs.size()`, so BFGS automatically sees
the `P` extra dimensions.

### `theta_mults`

`theta_mults` is chain-rule scaffolding for preconditioning:
`real_theta_k = stored_theta_k * theta_mults[k]`. It is currently a no-op
(all 1.0) — an earlier attempt to match theta's *value* scale to the radial
coefficients broke the first BFGS step, because what needs matching is
*gradient* scale. The factors remain in `SyncRadialBasisExtraParams` (stored →
real) and in the gradient accumulation (real → stored) so a future calibration
only has to change the values.

---

## 4. Keeping the two copies of theta in sync

The radial basis reads theta from its own private `BSplineCutoff::coeffs`, while
BFGS mutates the copy inside `regression_coeffs`. The bridge is:

```cpp
// mtpr.cpp, SyncRadialBasisExtraParams()
int theta_offset = C*C*R*K;
std::vector<double> theta(P);
for (int k = 0; k < P; k++)
    theta[k] = regression_coeffs[theta_offset + k] * theta_mults[k];   // stored -> real
p_RadialBasis->SetExtraParams(theta);
```

It is invoked once per configuration, at the single entry point every
forward/backward pass funnels through:

```cpp
// mtpr.h
void CalcEFS(Configuration& cfg) override
{
    SyncRadialBasisExtraParams();
    AnyLocalMLIP::CalcEFS(cfg);
}
```

(Per-config rather than per-atom deliberately: theta cannot change between atoms
within one evaluation, and the sync involves a small heap allocation.) It is also
called in `Save()` right before `WriteRadialBasis`, so the `.mtp` file records
the latest trained theta rather than a stale copy.

Both `AddLoss` and `AddLossGrad` in `non_linear_regression.cpp` begin with
`p_mlip->CalcEFS(cfg)`, so every loss and gradient evaluation runs against
freshly synced theta.

---

## 5. The objective function (`non_linear_regression.cpp`)

The loss is the standard MLIP weighted sum of squared errors over the training
set, e.g. the force term in `AddLossGrad`:

```cpp
loss_ += wgt * (cfg.force(i) - orig.force(i)).NormSq() * d / (d + fn*avef);
dLdF[i] = 2.0 * wgt * (cfg.force(i) - orig.force(i)) * d / (d + fn*avef);
```

plus analogous energy and stress terms, plus a radial-orthonormality penalty via
`AddPenaltyGrad` (weight `wgt_eqtn_constr`, set to `1e-9` by the driver — this
number matters later). `AddLossGrad` ends by handing the per-observable loss
derivatives (`dLdE`, `dLdF`, `dLdS`) to the model:

```cpp
p_mlip->AccumulateEFSCombinationGrad(cfg, dLdE, dLdF, dLdS, loss_grad_);
```

which loops over atomic neighborhoods and calls the function where all the real
work happens.

---

## 6. Backpropagation: `MLMTPR::AccumulateCombinationGrad` (`mtpr.cpp`)

For one neighborhood, this function computes the site energy and, in the same
pass, `∂(loss)/∂(every parameter)`. Its inputs are `se_weight` (= dL/dE for
this site) and `se_ders_weights` (= dL/d(site-energy spatial derivatives), i.e.
the force/stress path).

### 6.1 Forward: basic moments

Each basic moment `mom_val[i]` is a sum over neighbors of
(radial function) × (angular monomial):

```cpp
mom_val[i] += regression_coeffs[(type_central*C + type_outer)*K*R + mu*R + xi]
              * p_RadialBasis->rb_vals[xi] * powk * mult0;
```

Non-elementary moments are then built as products (`alpha_index_times`), the site
energy is a linear combination of scalar moments, and the standard reverse pass
produces two key arrays:

* `site_energy_ders_wrt_moments_[i]` = ∂E_site/∂mom_i
* `dloss_dmom[i]` = full dL/∂mom_i, including the cross-terms that arise because
  forces also depend on the moments (filled only when `se_ders_weights != nullptr`).

### 6.2 Theta's Jacobians

While looping neighbors, alongside the radial-coefficient Jacobians the code
accumulates two theta analogues. The energy path (∂mom_i/∂θ_k) — note it *keeps*
the `regression_coeffs` factor `c`, because θ is inside `rb_vals`, not a
coefficient of the sum:

```cpp
p_RadialBasis->RB_CalcExtraGrad(nbh.dists[j], d_rbvals, d_rbders);
...
double c = regression_coeffs[(type_central*C + type_outer)*K*R + mu*R + xi];
for (int pk = 0; pk < P; pk++)
    mom_theta_jacobian_[i][pk] += c * d_rbvals[xi][pk] * powk * mult0;
```

and the force path (∂²mom_i/∂r_j∂θ_k contracted with `se_ders_weights`), built
with the same `derx/dery/derz` structure as the radial force path but with
`d_rbvals/d_rbders` substituted for `rb_vals/rb_ders`:

```cpp
mom_theta_coord_jacobian_[i][pk] +=
    c * (se_ders_weights[j][0]*dderx + se_ders_weights[j][1]*ddery + se_ders_weights[j][2]*dderz);
```

### 6.3 Final accumulation (and the bug that lived here)

The theta gradient is assembled exactly in parallel with the radial one. Radial,
for reference:

```cpp
out_grad_accumulator[...] += dloss_dmom[i] * mom_rad_jacobian_(i, j, k);            // value path
out_grad_accumulator[...] += site_energy_ders_wrt_moments_[i]
                             * mom_rad_coord_jacobian_(i, j, k);                     // force path
```

Theta (as patched):

```cpp
out_grad_accumulator[coeff_count + pk] += dloss_dmom[i] * mom_theta_jacobian_[i][pk] * theta_mults[pk];

if (se_ders_weights != nullptr)
    out_grad_accumulator[coeff_count + pk] += site_energy_ders_wrt_moments_[i]
                                              * mom_theta_coord_jacobian_[i][pk] * theta_mults[pk];
```

The chain rule behind the second line: the force contribution to the loss
differentiated w.r.t. θ is Σᵢ (∂E/∂mom_i) · ∂²mom_i/∂r∂θ (the other half of the
product rule — ∂²E/∂mom∂θ · ∂mom/∂r — is already inside `dloss_dmom` in the first
line). **The `site_energy_ders_wrt_moments_[i]` factor was previously missing**,
which made ∂L/∂θ wrong whenever the force weight was nonzero and was the primary
cause of the training stall (an inconsistent gradient prevents the linesearch's
Wolfe conditions from ever resolving). The trailing `theta_mults[pk]` converts
the real-theta gradient into the stored-theta gradient BFGS actually sees
(currently ×1.0).

Theta writes land at `out_grad_accumulator[coeff_count + pk]`, i.e. the slice
`[C*C*R*K, C*C*R*K + P)`, and the linear tail's offsets are shifted accordingly:

```cpp
int species_offset = coeff_count + P;
int moment_offset  = coeff_count + P + species_count;
```

---

## 7. The optimizer (`non_linear_regression.cpp` + `bfgs.cpp`)

The training loop evaluates loss and gradient over the (MPI-distributed)
training set, reduces to rank 0, and feeds BFGS:

```cpp
// non_linear_regression.cpp, Train()
CalcObjectiveFunctionGrad(train_set);
loss_ /= K;
...
MPI_Reduce(&loss_, &bfgs_f, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
MPI_Reduce(&loss_grad_[0], &bfgs_g[0], size, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
...
bfgs.Iterate(bfgs_f, bfgs_g);
```

`BFGS::Iterate` either continues a linesearch along the current direction `p` or,
once the Wolfe conditions pass, updates the inverse Hessian and forms a new
direction:

```cpp
// bfgs.cpp, Iterate()
if (f > f_start + wolfe_c1*linesearch.x()*p_dot_g_start
    || std::abs(p_dot_g) > wolfe_c2*std::abs(p_dot_g_start)) {
    // stay in linesearch: shrink/adjust the step
} else {
    UpdateInvHess(g);
    for (...) p[i] -= inv_hess(i, j) * g[j];   // new descent direction
}
```

Since theta simply occupies `P` extra slots of `x`/`g`, BFGS needs no knowledge
of it. Two safeguards were added here because theta stresses this machinery in
ways the stock parameters don't:

**Non-finite guard** (top of `Iterate`). Theta's initial values are O(1–10) while
radial coefficients are O(10⁻³–10⁻⁶); with an identity initial inverse Hessian,
early theta steps can be large enough to overflow the loss. NaN then fails every
comparison, gets misclassified as "Wolfe satisfied," poisons `inv_hess`, and the
linesearch cycles forever — the silent stall. Now a non-finite `f` or `g` is
treated as "step too far":

```cpp
if (bad) {
    if (f_start == HUGE_DOUBLE)
        ERROR("BFGS: non-finite f or g at the starting point.");
    is_in_linesearch_ = true;
    return ReduceStep(0.25);
}
```

**Curvature guard** (`UpdateInvHess`). Scaling the whole spline up while scaling
all radial coefficients down is (up to the 1e-9 penalty) a symmetry of the loss —
a near-flat direction. Along it, `py = αpᵀ(g − g_start)` approaches zero, and the
stock update divides by `py²`, exploding the inverse Hessian. The update is now
skipped unless the curvature condition holds with margin:

```cpp
if (!(py > 1e-10 * std::sqrt(ss * yy)))
    return; // keep the previous (still SPD) approximation
```

---

## 8. The driver sequence (`mtpr_train.cpp`, `Train_MTPR`)

Putting it together, one training run does:

1. **`mtpr.Load(args[0])`** — parses the `.mtp` file. For
   `radial_basis_type = RBChebyshev_SplineCutoff`, `ReadRadialBasis` reads
   `n_spline_ctrl` / `spline_params`, or (backward compatibility) rewinds and
   seeds the `(Rmax − r)²`-equivalent spline if those lines are absent. Theta is
   then mirrored into `regression_coeffs` (§3).
2. **Random init** of the radial block if the potential was untrained
   (`!mtpr.inited`) — theta is untouched, keeping the stock-cutoff seed.
3. **Linear pre-fit + `Rescale`** — `TrainLinear` solves the linear tail exactly
   (SLAE) with the nonlinear parameters frozen; `Rescale` scans `mtpr.scaling`
   for the best-conditioned linear problem. Theta participates only through the
   frozen `rb_vals` it produces.
4. **`trainer.Train(training_set)`** — the BFGS loop of §7, moving radial +
   theta + linear coefficients simultaneously.
5. **`TrainLinear` + `Rescale` again**, then **`mtpr.Save(trained_fnm)`** — which
   syncs theta and writes `n_spline_ctrl`/`spline_params` back out via
   `WriteRadialBasis`, so the fitted cutoff round-trips through the file format.

---

## 9. Known structural caveat: the amplitude gauge

Because the model is (radial coeffs) × `f(r)` × (Chebyshev), the overall
amplitude of `f` is redundant with the norm of the radial coefficients (and with
`mtpr.scaling`, which `Rescale` optimizes separately). Only the orthonormality
penalty at `1e-9` pins it, so BFGS sees a near-flat direction. The curvature
guard in §7 makes this safe, but the clean structural fix is to remove the
freedom: pin `c[0]` at its seed value in `BSplineCutoff` (treat it like the two
clamped end points, `NumFreeParams() → n_ctrl - 3`), making the spline
shape-only. Note this changes the `spline_params` count in the file format, so
previously saved potentials would need migrating.

## 10. Verifying a change to the gradient

`NonLinearRegression::CheckLossConsistency_debug` finite-differences the loss
against the analytic gradient. After touching anything in §6, run it **with a
nonzero force weight** — the force-path theta term is invisible to an
energy-only check, which is how the missing factor survived earlier validation.
