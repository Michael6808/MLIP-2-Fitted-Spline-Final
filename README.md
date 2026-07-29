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

### 1.1 Linearity in the control points

The property the whole gradient scheme rests on: **a B-spline is linear in its
control points**. As a formula, the spline is

```
f(r) = Σ_k  N_k(r) · c_k
```

where the `c_k` are the control points (the trainable θ) and the `N_k(r)` are the
basis functions. The crucial detail is that the basis functions depend only on
the knot vector and the degree — never on the control points (the knots are
built by `Init()`/`BuildClampedKnotVector()` from `[r_min, r_max]` and `n_ctrl`
alone). So the control points enter `f(r)` purely as weights on fixed shape
functions, exactly like the coefficients of a linear regression `y = Σ β_k x_k`
where the "features" are the values `N_k(r)`. Differentiate the sum with respect
to one control point and everything else drops out:

```
∂f(r)/∂c_k = N_k(r)        ∂f'(r)/∂c_k = N'_k(r)
```

The gradient of the spline with respect to a parameter. Contrast a nonlinearly
parameterized cutoff — say a Gaussian envelope `exp(−(r−μ)²/σ²)` with fitted
`σ` — where `∂f/∂σ` is a genuinely different expression that must be derived and
coded separately. Linearity makes the very
first link of the chain rule a lookup instead of a computation, and it is exact.

`EvalWithParamGrad` implements exactly this: `BasisFunsAndDers` computes `N[]`
and `dN[]` (needed anyway for `val`/`der`), and the same numbers are copied into
the gradient outputs, restricted to the free (non-clamped) points:

```cpp
// bspline_cutoff.h, EvalWithParamGrad()
val += N[i] * c;          // evaluating the spline...
der += dN[i] * c;
if (k < n_ctrl - 2)       // ...and its parameter gradient is the same N, dN
{
    dval_dp[k] = N[i];
    dder_dp[k] = dN[i];
}
```

The `k < n_ctrl - 2` guard is the clamping from above: the last two control
points aren't free parameters, so they get no gradient slots. Also note the loop
runs over only `degree + 1 = 4` values of `i`: B-spline basis functions have
**local support**, so at any given `r` only 4 of the `n_ctrl` basis functions are
nonzero and `dval_dp` has at most 4 nonzero entries. Each neighbor distance only
"informs" the handful of control points whose support covers it — which also
means that at large `n_ctrl`, control points sitting in gaps of the radial
distance distribution receive no gradient and never move.

### 1.2 `BasisFunsAndDers`: Cox–de Boor and the 0/0 → 0 convention

`BasisFunsAndDers` is the standard NURBS-book Cox–de Boor evaluation. Degree-0 basis functions are
indicator boxes on single knot intervals, and each higher degree blends two
neighbors from the degree below:

```
N_{i,j}(r) = (r − u_i)/(u_{i+j} − u_i) · N_{i,j−1}(r)
           + (u_{i+j+1} − r)/(u_{i+j+1} − u_{i+1}) · N_{i+1,j−1}(r)
```

In the code this is the triangular `ndu` table build; `FindSpan` first locates
the active knot span by binary search, and thanks to local support the whole
table is 4×4, fixed-size `std::array`, zero heap allocation — deliberate, since
this runs once per neighbor per atom per BFGS evaluation.

Both terms of the recursion divide by a *knot difference*. For distinct knots
those are always positive, but this spline is clamped:
`BuildClampedKnotVector` deliberately repeats the boundary knot
`degree + 1 = 4` times at each end — that repetition is what makes the spline
interpolate its end control points (the property the whole `f(Rmax) = 0`,
`f'(Rmax) = 0` construction relies on). The price is that knot differences
spanning only repeated knots are exactly zero, so when `r` sits at or near a
boundary the recursion produces `0/0`. Mathematically this isn't undefined — the
numerator (a basis function with zero-width support) is also zero, so the term
contributes nothing — and the universal convention is to define it as 0. The
code enforces that with explicit guards in both the table build and the
derivative formula:

```cpp
// bspline_cutoff.h, BasisFunsAndDers()
double temp = (ndu[j][r_] != 0.0) ? (ndu[r_][j - 1] / ndu[j][r_]) : 0.0;
...
double term1 = (r_ > 0 && denom1 != 0.0) ? ndu[r_ - 1][pk] / denom1 : 0.0;
double term2 = (r_ <= pk && denom2 != 0.0) ? ndu[r_][pk] / denom2 : 0.0;
dN[r_] = degree * (term1 - term2);
```

Without the guards, IEEE `0.0/0.0 = NaN` rides the chain rule up through
`d_rbvals` → `mom_theta_jacobian_` → the loss gradient and poisons BFGS. This
was hit in practice (in the derivative path specifically), and it is not an
exotic case: `--update-mindist` sets `min_dist` to the smallest distance
actually *observed* in the training data, so some neighbor sits essentially
exactly on the boundary knot.

### 1.3 `UpdateDomain`: keeping the knots honest

The knot vector is built from `[r_min, r_max]` once, in `Init()`, at
construction. But MLIP can mutate `AnyRadialBasis::min_dist` *after*
construction — concretely, the `--update-mindist` option in `Train_MTPR`:

```cpp
// mtpr_train.cpp
mtpr.p_RadialBasis->min_dist = 0.99 * total_min_dist;
```

That writes the base-class field directly; nothing notifies the `BSplineCutoff`
inside the derived radial basis. Without a resync, every subsequent `RB_Calc`
would evaluate against a **stale knot vector** tied to the original domain —
`FindSpan` would silently clamp any `r` outside the old range, and the spline
geometry would no longer match the domain the rest of the basis believes in. No
crash; just quietly wrong numbers.

So `RB_Calc` and `RB_CalcCutoffGrad` both open with
`cutoff.UpdateDomain(min_dist, max_dist)`, and `UpdateDomain` does the minimal
correct thing — rebuild the knots for the new interval, leave the control points
alone:

```cpp
// bspline_cutoff.h, UpdateDomain()
if (new_r_min == r_min && new_r_max == r_max)
    return;                     // two double compares; free when nothing changed
r_min = new_r_min;
r_max = new_r_max;
BuildClampedKnotVector();
// coeffs intentionally left untouched
```

Preserving `coeffs` matters because the alternative — re-running `Init()` —
would reset every control point to the `(Rmax−r)²` seed and discard whatever
cutoff shape training had learned; rebuilding only the knots stretches the
learned shape onto the new domain instead. And the early-out at the top is why
it's safe to call unconditionally on every evaluation rather than trying to
detect domain changes at their (unknowable) mutation sites: the no-change case
costs two comparisons, and the one time the domain does shift, it's caught at
the next evaluation with no coordination required.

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

### 3.1 Why one flat vector

BFGS knows no physics. Its entire interface is: given a point `x ∈ ℝⁿ`, a scalar
`f(x)`, and a gradient `g(x) ∈ ℝⁿ`, produce a new `x`. The training loop honors
that contract literally — the model's coefficient array is handed over as a raw
pointer and treated as an anonymous vector from then on:

```cpp
// non_linear_regression.cpp, Train()
int size = p_mlip->CoeffCount();
double *x = p_mlip->Coeff();        // == &regression_coeffs[0]
...
bfgs.Set_x(x, size);
```

So every trainable number in the model, whatever its physical meaning, must live
at a fixed index of one contiguous array — and the gradient code must write
∂L/∂(that number) at the **same** index of `loss_grad_`. `regression_coeffs` is
that array; the "layout" is the contract about which index means what.

### 3.2 The layout

Four parameter families share the vector:

```
index:  0 ..................... CCKR-1 | CCKR .. CCKR+P-1 | +C        | +alpha_count-1
        [ radial coeffs c_{s1,s2,mu,xi} | theta (spline)   | species   | moment coeffs ]
                     nonlinear          |    nonlinear     |      linear tail
```

* **Radial coefficients** (`C·C·K·R`): for each ordered species pair and each of
  the `K` radial functions, the `R` Chebyshev expansion weights. Nonlinear
  parameters (moments get multiplied together downstream).
* **Theta** (`P = n_ctrl − 2`): the spline's free control points. Also nonlinear.
* **Species constants** (`C`): per-species site-energy shifts.
* **Moment coefficients** (`alpha_count − 1`): weights on the scalar basis
  functions. The last two blocks are the "linear tail" — the site energy is
  exactly linear in them, which is why `TrainLinear` can solve for them in
  closed form (an SLAE) with the nonlinear blocks frozen.

Concrete example: one species, `K = 8`, `R = 8`, `n_ctrl = 8`, `alpha_count =
121` gives `64 | 6 | 1 | 120` → 191 parameters, theta at indices 64–69.

### 3.3 How `Load()` assembles it, in order

The layout is a *consequence of construction order*, not a declared schema —
which is exactly why insertion position matters. `Load()` proceeds:

1. Radial coefficients are read (or defaulted): vector size `C·C·K·R`.
2. Theta is pulled out of the radial basis and appended:

```cpp
// mtpr.cpp, Load()
std::vector<double> theta;
p_RadialBasis->GetExtraParams(theta);   // REAL (physical) values
int P = (int)theta.size();
theta_mults.assign(P, 1.0);
regression_coeffs.insert(regression_coeffs.end(), theta.begin(), theta.end());
```

   At this instant the vector is `[radial | theta]`. Note the direction of
   information flow: the `.mtp` file (via `ReadRadialBasis`) is the authority on
   theta's values; this step mirrors them into the flat vector so BFGS can touch
   them.
3. `DistributeCoeffs()` appends the linear tail to *whatever is currently there*:

```cpp
// mtpr.h, DistributeCoeffs()
int radial_size = (int)regression_coeffs.size();   // == C*C*K*R + P at this point
regression_coeffs.resize(radial_size + alpha_count + max_comp);
```

   The variable is *named* `radial_size`, but it really means "everything before
   the linear tail" — because theta was inserted first, the tail lands after it
   automatically. Inserting theta after `DistributeCoeffs()` instead would give
   `[radial | species | moments | theta]` and break the invariant below.

### 3.4 Why theta must precede the tail

Two pieces of code locate the linear tail *positionally* rather than by name.
`MTPR_trainer`'s linear solver finds it by counting **backward** from
`regression_coeffs.size()` (i.e. `size − (alpha_count + species_count − 1)`), so
anything appended after the tail would shift what it thinks are linear
coefficients. And `LinCoeff()` finds it by counting **forward** past everything
nonlinear — which is where the `+P` shows up:

```cpp
// mtpr.h, LinCoeff()
int Rsize = p_RadialBasis->rb_size * species_count * species_count * radial_func_count
    + p_RadialBasis->NumExtraParams();   // skip radial AND theta
```

With `[radial | theta | tail]`, both methods agree on where the tail is. Without
the `+ NumExtraParams()`, `LinCoeff` would start reading `P` slots too early —
handing `TrainLinear`/`Rescale` a "linear coefficient" vector whose first `P`
entries are actually spline control points, and the linear solve would then
*write* its solution partially into theta. That silent-corruption class is what
the `+P` audit was about. Same pattern in the per-basis-function rescaling used
during training — read the index left to right as a walk through the layout
(skip radial, skip theta, skip species constants, land on moment coefficient
`j`):

```cpp
// mtpr.cpp, Perform_scaling()
regression_coeffs[C*C*R*K + P + j + species_count] *= linear_mults[j];
```

The economical part of the design: because `CoeffCount()` is simply
`regression_coeffs.size()`, nothing downstream needed to be told about theta.
`Set_x`, `loss_grad_.resize(CoeffCount())`, `bfgs_g`, the MPI reductions — all
sized themselves to the larger count automatically. The only code that has to
*know* about theta is the code that computes its gradient
(`AccumulateCombinationGrad` writing into `[coeff_count, coeff_count+P)`, §6)
and the accessors that step over it. For any basis with `P = 0` every one of
these expressions degenerates to the stock code exactly (`+0` offsets,
zero-length insert), which is the mechanism guaranteeing existing radial bases
are untouched.

One asymmetry to keep in mind: theta exists in **two places** — the flat vector
(which BFGS mutates) and `BSplineCutoff::coeffs` inside the radial basis (which
`RB_Calc` reads). The flat vector is the master copy during training;
`SyncRadialBasisExtraParams()` (§4) is the one-way bridge pushing it into the
spline before every evaluation. The reverse direction happens exactly once, at
the `GetExtraParams` call in `Load()`.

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

## 9. Continuation/consolidation of data

Each of the previously encoded cutoff functions that have been tested for implementation with MLIP-2 have also been given within this directory under the same MLIP-2 build. Check the mtpr.cpp file for how to call these different cutoff functions including the RANN, Cosine, Cubic, Quartic, Quintic, and the Non-fitted Spline. The zip files for BaseMTP.zip and SplineMTP2.zip contain the lammps data runs and the potentials that we used to complete those runs. The validation_runs.zip folder consists the MTP runs for BaseMTP and the SplineMTP with the potential files and folders containing the RMSE values for each run.

