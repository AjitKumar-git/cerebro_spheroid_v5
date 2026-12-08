import Std

/-!
# CerebroSpheroid V5 — Contractive Deliberation, Radial Depth Profile & Efference Stability

Formally verifies the volumetric core recurrence, radial laminar depth scaling,
spherical norm-preservation clamp, and convex efference feedback implemented in:
  - `src/pytorch/spheroid_v5.py` (`_compute_radial_profile`, `generate`, `generate_causal_prefill`, `step_efference_fast`)
  - `src/jax/v5_model.py` (`_compute_radial_profile_jax`, `deliberate_step`, `step_efference_fast`)

Every theorem is kernel-checked with zero `sorry`s.
-/

namespace CerebroSpheroidV5.Deliberation

/-- Helper: every rational square is non-negative. -/
theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Rat.mul_nonneg h h
  · have hneg : 0 ≤ -x := by grind
    have hmul := Rat.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := by grind
    rw [heq] at hmul
    exact hmul

/-- Helper: product of two positive rationals is positive. -/
theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have hnn : 0 ≤ a * b := Rat.mul_nonneg (by grind) (by grind)
  have hne : a * b ≠ 0 := by
    intro h0
    have h1 : a = 0 ∨ b = 0 := by
      by_cases ha0 : a = 0
      · exact Or.inl ha0
      · right
        have hinv : a⁻¹ * (a * b) = b := by
          rw [← Rat.mul_assoc, Rat.inv_mul_cancel a ha0, Rat.one_mul]
        rw [h0, Rat.mul_zero] at hinv
        exact hinv.symm
    grind
  grind

/-- Helper: reciprocal of a positive rational is positive. -/
theorem rat_inv_pos {a : Rat} (ha : 0 < a) : 0 < a⁻¹ := by
  by_cases h : 0 < a⁻¹
  · exact h
  · have hle : a⁻¹ ≤ 0 := by grind
    have hne : a ≠ 0 := by grind
    have hprod : a * a⁻¹ = 1 := Rat.mul_inv_cancel a hne
    have hnonpos : a * a⁻¹ ≤ 0 := by
      have hneg : 0 ≤ -a⁻¹ := by grind
      have hnn := Rat.mul_nonneg (by grind : 0 ≤ a) hneg
      have heq : a * (-a⁻¹) = -(a * a⁻¹) := by grind
      rw [heq] at hnn
      grind
    grind

/-- Helper: `a / b` is positive when `a > 0` and `b > 0`. -/
theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact rat_mul_pos ha (rat_inv_pos hb)

/-- Helper: `a / b ≤ 1` when `0 < b` and `a ≤ b`. -/
theorem rat_div_le_one {a b : Rat} (hb : 0 < b) (hab : a ≤ b) : a / b ≤ 1 := by
  have hinv_pos : 0 < b⁻¹ := rat_inv_pos hb
  have hdiff : 0 ≤ (b - a) * b⁻¹ := Rat.mul_nonneg (by grind) (by grind)
  have hne : b ≠ 0 := by grind
  have heq : (b - a) * b⁻¹ = 1 - a / b := by
    have h1 : (b - a) * b⁻¹ = b * b⁻¹ - a * b⁻¹ := by grind
    rw [h1, Rat.mul_inv_cancel b hne, ← Rat.div_def]
  rw [heq] at hdiff
  grind

/-- Helper: strict monotonicity of division by a positive denominator. -/
theorem rat_div_lt_div_of_lt {a1 a2 b : Rat} (hb : 0 < b) (hlt : a1 < a2) :
    a1 / b < a2 / b := by
  have hpos : 0 < (a2 - a1) * b⁻¹ := rat_mul_pos (by grind) (rat_inv_pos hb)
  have heq : (a2 - a1) * b⁻¹ = a2 / b - a1 / b := by
    rw [Rat.div_def, Rat.div_def]
    grind
  rw [heq] at hpos
  grind

/-- Helper: `Nat` coercion to `Rat` is non-negative. -/
theorem natCast_nonneg : ∀ n : Nat, (0 : Rat) ≤ (n : Rat)
  | 0 => by grind
  | n + 1 => by
    have ih := natCast_nonneg n
    have hcast : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by simp [Nat.cast]
    rw [hcast]; grind

/-- Helper: `Nat` coercion to `Rat` strictly preserves `<`. -/
theorem natCast_lt_natCast {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) := by
  induction b with
  | zero => omega
  | succ b ih =>
    have hcast : ((b + 1 : Nat) : Rat) = (b : Rat) + 1 := by simp [Nat.cast]
    rw [hcast]
    by_cases heq : a = b
    · subst heq; grind
    · have := ih (by omega)
      grind

/-- Helper: `Nat` coercion to `Rat` preserves `≤`. -/
theorem natCast_le_natCast {a b : Nat} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  by_cases heq : a = b
  · subst heq; grind
  · have := natCast_lt_natCast (by omega : a < b)
    grind

/-- Helper: positive `Nat` casts to positive `Rat`. -/
theorem natCast_pos {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) := by
  have h0 : ((0 : Nat) : Rat) = 0 := by simp [Nat.cast]
  rw [← h0]
  exact natCast_lt_natCast h

/-!
## 1. Radial Laminar Depth Taper (`_compute_radial_profile`)
-/

/-- Standard radial taper: `r_std(k, K) = (k + 1) / K` for shell `0 ≤ k < K`. -/
def radialProfileStd (k K : Nat) : Rat :=
  ((k + 1 : Nat) : Rat) / (K : Rat)

/-- Synchronous inward cascade taper: `r_sync(k, K) = 1/2 + (1/2) * (k / (K - 1))` for `K > 1`. -/
def radialProfileSync (k K : Nat) : Rat :=
  (1 / 2 : Rat) + (1 / 2 : Rat) * ((k : Rat) / ((K - 1 : Nat) : Rat))

/--
**Theorem 1 (Standard Radial Profile Bounds & Outer Shell Normalization)**:
For `K ≥ 1` and `k < K`:
  1. `0 < r_std(k, K) ≤ 1`
  2. `r_std(K - 1, K) = 1` (outermost cerebral cortex shell has unit gain).
-/
theorem radialProfileStd_bounds {k K : Nat} (hK : 0 < K) (hk : k < K) :
    0 < radialProfileStd k K ∧ radialProfileStd k K ≤ 1 := by
  unfold radialProfileStd
  have hKpos : (0 : Rat) < (K : Rat) := natCast_pos hK
  have hnum_pos : (0 : Rat) < ((k + 1 : Nat) : Rat) := natCast_pos (by omega)
  have hnum_le : ((k + 1 : Nat) : Rat) ≤ (K : Rat) := natCast_le_natCast (by omega)
  exact ⟨rat_div_pos hnum_pos hKpos, rat_div_le_one hKpos hnum_le⟩

theorem radialProfileStd_outer_one {K : Nat} (hK : 0 < K) :
    radialProfileStd (K - 1) K = 1 := by
  unfold radialProfileStd
  have hsub : K - 1 + 1 = K := by omega
  rw [hsub]
  have hKpos : (0 : Rat) < (K : Rat) := natCast_pos hK
  have hKne : (K : Rat) ≠ 0 := by grind
  rw [Rat.div_def, Rat.mul_inv_cancel _ hKne]

theorem radialProfileStd_strictMono {k1 k2 K : Nat} (hK : 0 < K) (hlt : k1 < k2) :
    radialProfileStd k1 K < radialProfileStd k2 K := by
  unfold radialProfileStd
  have hKpos : (0 : Rat) < (K : Rat) := natCast_pos hK
  have hnum : ((k1 + 1 : Nat) : Rat) < ((k2 + 1 : Nat) : Rat) := natCast_lt_natCast (by omega)
  exact rat_div_lt_div_of_lt hKpos hnum

/--
**Theorem 2 (Synchronous Cascade Radial Profile Bounds & Endpoints)**:
For `K > 1` and `k < K`:
  1. `1/2 ≤ r_sync(k, K) ≤ 1` (prevents subcortical shell-0 gradient starvation)
  2. `r_sync(0, K) = 1/2` and `r_sync(K - 1, K) = 1`
  3. Strictly increasing from subcortical core (`k = 0`) to cortex (`k = K - 1`).
-/
theorem radialProfileSync_bounds {k K : Nat} (hK : 1 < K) (hk : k < K) :
    (1 / 2 : Rat) ≤ radialProfileSync k K ∧ radialProfileSync k K ≤ 1 := by
  unfold radialProfileSync
  have hDpos : (0 : Rat) < ((K - 1 : Nat) : Rat) := natCast_pos (by omega)
  have hk_nn : (0 : Rat) ≤ (k : Rat) := natCast_nonneg k
  have hk_le : (k : Rat) ≤ ((K - 1 : Nat) : Rat) := natCast_le_natCast (by omega)
  have hfrac_nn : 0 ≤ (k : Rat) / ((K - 1 : Nat) : Rat) := by
    rw [Rat.div_def]
    exact Rat.mul_nonneg hk_nn (by have := rat_inv_pos hDpos; grind)
  have hfrac_le : (k : Rat) / ((K - 1 : Nat) : Rat) ≤ 1 := rat_div_le_one hDpos hk_le
  grind

theorem radialProfileSync_endpoints {K : Nat} (hK : 1 < K) :
    radialProfileSync 0 K = (1 / 2 : Rat) ∧ radialProfileSync (K - 1) K = 1 := by
  unfold radialProfileSync
  have hDpos : (0 : Rat) < ((K - 1 : Nat) : Rat) := natCast_pos (by omega)
  have hDne : ((K - 1 : Nat) : Rat) ≠ 0 := by grind
  constructor
  · have hz : ((0 : Nat) : Rat) / ((K - 1 : Nat) : Rat) = 0 := by
      rw [Rat.div_def]; grind
    rw [hz]; grind
  · have ho : ((K - 1 : Nat) : Rat) / ((K - 1 : Nat) : Rat) = 1 := by
      rw [Rat.div_def, Rat.mul_inv_cancel _ hDne]
    rw [ho]; grind

theorem radialProfileSync_strictMono {k1 k2 K : Nat} (hK : 1 < K) (hlt : k1 < k2) :
    radialProfileSync k1 K < radialProfileSync k2 K := by
  unfold radialProfileSync
  have hDpos : (0 : Rat) < ((K - 1 : Nat) : Rat) := natCast_pos (by omega)
  have hfrac : (k1 : Rat) / ((K - 1 : Nat) : Rat) < (k2 : Rat) / ((K - 1 : Nat) : Rat) :=
    rat_div_lt_div_of_lt hDpos (natCast_lt_natCast hlt)
  grind

/-!
## 2. Contractive Deliberation & Spherical Norm Preservation

Models the exact contractive deliberation update in `generate` / `generate_causal_prefill`:
  - `α_c = λ^c` (`delib_decay = 0.75 ∈ (0, 1)`)
  - `u_c = s_c + α_c * (f(s_c) - s_c)`
  - `s_{c+1} = (target_scale / ‖u_c‖) * u_c` (norm clamp)
-/

/-- Squared Euclidean norm of a finite-dimensional shell vector `v : List Rat`. -/
def vecNormSq : List Rat → Rat
  | [] => 0
  | x :: xs => x * x + vecNormSq xs

/-- Scalar multiplication of a shell vector. -/
def vecScale (c : Rat) : List Rat → List Rat
  | [] => []
  | x :: xs => (c * x) :: vecScale c xs

/-- Vector addition of two equal-length shell vectors. -/
def vecAdd : List Rat → List Rat → List Rat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x + y) :: vecAdd xs ys

/-- Vector subtraction of two equal-length shell vectors. -/
def vecSub : List Rat → List Rat → List Rat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x - y) :: vecSub xs ys

theorem vecNormSq_nonneg (v : List Rat) : 0 ≤ vecNormSq v := by
  induction v with
  | nil => simp [vecNormSq]
  | cons x xs ih =>
    simp only [vecNormSq]
    have hx := rat_sq_nonneg x
    grind

/-- Exact scaling law for squared Euclidean norm: `‖c · v‖² = c² · ‖v‖²`. -/
theorem vecNormSq_scale (c : Rat) (v : List Rat) :
    vecNormSq (vecScale c v) = (c * c) * vecNormSq v := by
  induction v with
  | nil => simp [vecScale, vecNormSq]
  | cons x xs ih =>
    simp only [vecScale, vecNormSq, ih]
    grind

/--
**Theorem 3 (Exact Spherical Norm Preservation Under Deliberation Norm-Clamp)**:
For any non-zero updated shell vector `u` with Euclidean norm `normU > 0` (`normU² = ‖u‖²`)
and target shell scale `targetScale`, the norm-clamped state `s_next = (targetScale / normU) · u`
lies **strictly on the sphere of radius `targetScale`**: `‖s_next‖² = targetScale²`.
This eliminates activation explosion and norm collapse over arbitrarily many thinking cycles.
-/
theorem contractive_norm_clamp_preserves_sphere
    (u : List Rat) (normU targetScale : Rat)
    (hnorm_pos : 0 < normU)
    (hnorm_eq : normU * normU = vecNormSq u) :
    vecNormSq (vecScale (targetScale / normU) u) = targetScale * targetScale := by
  rw [vecNormSq_scale, ← hnorm_eq]
  have hne : normU ≠ 0 := by grind
  have hsq_ne : normU * normU ≠ 0 := by
    intro h0
    have := rat_mul_pos hnorm_pos hnorm_pos
    grind
  rw [Rat.div_def]
  have hstep :
      (targetScale * normU⁻¹) * (targetScale * normU⁻¹) * (normU * normU)
      = (targetScale * targetScale) * ((normU * normU⁻¹) * (normU * normU⁻¹)) := by grind
  rw [hstep, Rat.mul_inv_cancel normU hne]
  grind

/--
**Theorem 4 (Exponential Step Decay & Uniform Geometric Path-Length Bound)**:
For contraction decay `0 < λ < 1` (default `λ = 3/4` in CerebroSpheroid V5):
  1. `0 < λ^c ≤ 1` for every cycle `c`, and `λ^(c+1) < λ^c` (strictly decreasing).
  2. The partial sum of contraction steps satisfies the exact geometric identity
     `∑_{c=0}^{C-1} λ^c = (1 - λ^C) / (1 - λ) < 1 / (1 - λ)`.
-/
def geomSum (lam : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => geomSum lam n + lam ^ n

theorem pow_pos_of_pos {lam : Rat} (hpos : 0 < lam) : ∀ c : Nat, 0 < lam ^ c
  | 0 => by simp; grind
  | c + 1 => by
    rw [Rat.pow_succ]
    exact rat_mul_pos (pow_pos_of_pos hpos c) hpos

theorem pow_le_one_of_le_one {lam : Rat} (hpos : 0 < lam) (hle : lam ≤ 1) : ∀ c : Nat, lam ^ c ≤ 1
  | 0 => by simp
  | c + 1 => by
    rw [Rat.pow_succ]
    have hc := pow_le_one_of_le_one hpos hle c
    have hcp := pow_pos_of_pos hpos c
    have hdiff : 0 ≤ (1 - lam) * (lam ^ c) := Rat.mul_nonneg (by grind) (by grind)
    grind

theorem pow_strict_anti {lam : Rat} (hpos : 0 < lam) (hlt : lam < 1) (c : Nat) :
    lam ^ (c + 1) < lam ^ c := by
  rw [Rat.pow_succ]
  have hcp := pow_pos_of_pos hpos c
  have hdiff : 0 < (lam ^ c) * (1 - lam) := rat_mul_pos hcp (by grind)
  grind

theorem geomSum_closed_form (lam : Rat) (C : Nat) :
    (1 - lam) * geomSum lam C = 1 - lam ^ C := by
  induction C with
  | zero => simp [geomSum]; grind
  | succ n ih =>
    simp only [geomSum]
    rw [Rat.mul_add, ih, Rat.pow_succ]
    grind

theorem geomSum_strict_upper_bound {lam : Rat} (hpos : 0 < lam) (hlt : lam < 1) (C : Nat) :
    geomSum lam C < 1 / (1 - lam) := by
  have h1m : 0 < 1 - lam := by grind
  have hpow_pos : 0 < lam ^ C := pow_pos_of_pos hpos C
  have hcf := geomSum_closed_form lam C
  have hlt1 : (1 - lam) * geomSum lam C < 1 := by grind
  have hmul := rat_mul_pos (by grind : 0 < 1 - (1 - lam) * geomSum lam C) (rat_inv_pos h1m)
  have hne : 1 - lam ≠ 0 := by grind
  have heq : (1 - (1 - lam) * geomSum lam C) * (1 - lam)⁻¹ = 1 / (1 - lam) - geomSum lam C := by
    have hdist : (1 - (1 - lam) * geomSum lam C) * (1 - lam)⁻¹
        = 1 * (1 - lam)⁻¹ - ((1 - lam) * (1 - lam)⁻¹) * geomSum lam C := by grind
    rw [hdist, Rat.mul_inv_cancel _ hne, Rat.div_def]
    grind
  rw [heq] at hmul
  grind

/-- Concrete CerebroSpheroid V5 default (`λ = 3/4`): total path-length multiplier is strictly `< 4`. -/
theorem v5_default_decay_bound (C : Nat) :
    geomSum (3 / 4 : Rat) C < 4 := by
  have h := geomSum_strict_upper_bound (lam := (3 / 4 : Rat)) (by grind) (by grind) C
  have h4 : (1 : Rat) / (1 - 3 / 4) = 4 := by grind
  rw [h4] at h
  exact h

/-!
## 3. Convex Efference Feedback Stability (`step_efference_fast`)

Models `s' = (1 - γ) * s + γ * e` for depth-decayed `γ ∈ [0, 1]` (with `γ_{K-1} = 0`).
-/

/-- Convex combination of two shell vectors. -/
def efferenceMix (γ : Rat) (s e : List Rat) : List Rat :=
  vecAdd (vecScale (1 - γ) s) (vecScale γ e)

/-- Scalar squared-norm convexity identity: `((1-γ)a + γb)² = (1-γ)a² + γb² - γ(1-γ)(a-b)²`. -/
theorem scalar_convex_sq_identity (γ a b : Rat) :
    ((1 - γ) * a + γ * b) * ((1 - γ) * a + γ * b)
    = (1 - γ) * (a * a) + γ * (b * b) - γ * (1 - γ) * ((a - b) * (a - b)) := by
  grind

/--
**Theorem 5 (Efference Copy Squared-Norm Convexity / Non-Expansion)**:
For any `0 ≤ γ ≤ 1` and equal-length shell state `s` and normalized efference `e`:
  `‖(1 - γ) s + γ e‖² ≤ (1 - γ) ‖s‖² + γ ‖e‖²`.
Consequently, `‖s'‖² ≤ max(‖s‖², ‖e‖²)` — efference feedback can NEVER amplify state energy.
-/
theorem efferenceMix_normSq_le (γ : Rat) (h0 : 0 ≤ γ) (h1 : γ ≤ 1) :
    ∀ (s e : List Rat), s.length = e.length →
      vecNormSq (efferenceMix γ s e) ≤ (1 - γ) * vecNormSq s + γ * vecNormSq e
  | [], [], _ => by simp [efferenceMix, vecScale, vecAdd, vecNormSq]; grind
  | a :: xs, b :: ys, hlen => by
    have htail : xs.length = ys.length := by simpa using hlen
    have ih := efferenceMix_normSq_le γ h0 h1 xs ys htail
    simp only [efferenceMix, vecScale, vecAdd, vecNormSq] at ih ⊢
    have hid := scalar_convex_sq_identity γ a b
    have hpen_nn : 0 ≤ γ * (1 - γ) * ((a - b) * (a - b)) :=
      Rat.mul_nonneg (Rat.mul_nonneg h0 (by grind)) (rat_sq_nonneg (a - b))
    grind

/--
**Theorem 6 (Outer Cortical Shell Invariance)**:
When `γ = 0` (outermost shell `K - 1` in `step_efference_fast`), `efferenceMix 0 s e = s`.
-/
theorem efferenceMix_zero_eq_self :
    ∀ (s e : List Rat), s.length = e.length → efferenceMix 0 s e = s
  | [], [], _ => by simp [efferenceMix, vecScale, vecAdd]
  | a :: xs, b :: ys, hlen => by
    have htail : xs.length = ys.length := by simpa using hlen
    have ih := efferenceMix_zero_eq_self xs ys htail
    simp only [efferenceMix, vecScale, vecAdd] at ih ⊢
    rw [ih]
    have ha : (1 - 0) * a + 0 * b = a := by grind
    rw [ha]

end CerebroSpheroidV5.Deliberation
