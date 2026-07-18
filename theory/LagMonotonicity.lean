/-
  Kernel of Theorem 1 (lag-monotonicity of Kunchenko–Godambe information),
  THEOREM_LAG_MONOTONICITY.md, exploration/spacings_pmm_sanity.

  One-function-extension (Schur) step in scalar form. With
    F' = [[f11, f12], [f12, f22]] ≻ 0,   d' = (d1, d2):

    Jbase = d1²/f11                       — information of the old basis
    Jext  = d'ᵀ F'⁻¹ d'                   — information of the extended basis
          = (f22·d1² − 2·f12·d1·d2 + f11·d2²)/(f11·f22 − f12²)

  Results:
    increment_eq : Jext − Jbase = (f11·d2 − f12·d1)² / (f11·(f11·f22 − f12²))
    info_mono    : Jbase ≤ Jext
    info_eq_iff  : Jext = Jbase ↔ f11·d2 = f12·d1   (residual sensitivity = 0)

  The general (m,k) case follows by induction on added basis functions —
  each step is this scalar Schur step after projecting onto the current
  basis (see the .md, sec. 2, "рекурсія одного додавання"); the general
  block identity is verified in exact rational arithmetic in
  verify_theorem_kernel.py (696 random SPD instances, no floats).

  Build: place in a Lean 4 project with mathlib
  (e.g. `lake new deppmm math && cp LagMonotonicity.lean deppmm/`)
  and run `lake env lean LagMonotonicity.lean`.
  Written against mathlib ~2025-26 API; minor tactic-level adjustments
  may be needed depending on the pinned mathlib revision.
-/
import Mathlib.Tactic

namespace DepPMM

/-- Information of the extended 2-basis: the explicit quadratic form
    `d'ᵀ F'⁻¹ d'` for the 2×2 block. -/
noncomputable def Jext (f11 f12 f22 d1 d2 : ℝ) : ℝ :=
  (f22 * d1 ^ 2 - 2 * f12 * d1 * d2 + f11 * d2 ^ 2) / (f11 * f22 - f12 ^ 2)

/-- Information of the base 1-basis. -/
noncomputable def Jbase (f11 d1 : ℝ) : ℝ := d1 ^ 2 / f11

/-- **Schur-step increment identity**:
    `Jext − Jbase = d̃₂² / (f11 · S · f11⁻¹-normalized)`, where
    `d̃₂ = d2 − (f12/f11)·d1` is the residual sensitivity and
    `S = f22 − f12²/f11` the Schur complement; in cleared form:
    increment `= (f11·d2 − f12·d1)² / (f11·(f11·f22 − f12²))`. -/
theorem increment_eq (f11 f12 f22 d1 d2 : ℝ)
    (h11 : 0 < f11) (hdet : 0 < f11 * f22 - f12 ^ 2) :
    Jext f11 f12 f22 d1 d2 - Jbase f11 d1 =
      (f11 * d2 - f12 * d1) ^ 2 / (f11 * (f11 * f22 - f12 ^ 2)) := by
  have h1 : f11 ≠ 0 := ne_of_gt h11
  have h2 : f11 * f22 - f12 ^ 2 ≠ 0 := ne_of_gt hdet
  unfold Jext Jbase
  field_simp
  ring

/-- **Monotonicity**: extending the estimating basis never decreases
    the Kunchenko–Godambe information (oracle statement). -/
theorem info_mono (f11 f12 f22 d1 d2 : ℝ)
    (h11 : 0 < f11) (hdet : 0 < f11 * f22 - f12 ^ 2) :
    Jbase f11 d1 ≤ Jext f11 f12 f22 d1 d2 := by
  have h := increment_eq f11 f12 f22 d1 d2 h11 hdet
  have hnn : 0 ≤ (f11 * d2 - f12 * d1) ^ 2 / (f11 * (f11 * f22 - f12 ^ 2)) :=
    div_nonneg (sq_nonneg _) (le_of_lt (mul_pos h11 hdet))
  linarith

/-- **Equality criterion**: the extension adds nothing iff the residual
    sensitivity of the added function vanishes, `f11·d2 = f12·d1`
    (equivalently `d̃₂ = d2 − f12·f11⁻¹·d1 = 0`). This is clause (iii)
    of Theorem 1 and the mechanism behind the ablation result
    (local reweighting: d̃₂ ≈ 0; cross-lag block: d̃₂ ≠ 0). -/
theorem info_eq_iff (f11 f12 f22 d1 d2 : ℝ)
    (h11 : 0 < f11) (hdet : 0 < f11 * f22 - f12 ^ 2) :
    Jext f11 f12 f22 d1 d2 = Jbase f11 d1 ↔ f11 * d2 = f12 * d1 := by
  have hpos : 0 < f11 * (f11 * f22 - f12 ^ 2) := mul_pos h11 hdet
  have hne : f11 * (f11 * f22 - f12 ^ 2) ≠ 0 := ne_of_gt hpos
  have h := increment_eq f11 f12 f22 d1 d2 h11 hdet
  constructor
  · intro heq
    have hz : (f11 * d2 - f12 * d1) ^ 2 / (f11 * (f11 * f22 - f12 ^ 2)) = 0 := by
      linarith
    rcases (div_eq_zero_iff).mp hz with h' | h'
    · have : f11 * d2 - f12 * d1 = 0 :=
        (pow_eq_zero_iff (two_ne_zero)).mp h'
      linarith
    · exact absurd h' hne
  · intro heq
    have hz : f11 * d2 - f12 * d1 = 0 := by linarith
    have : (f11 * d2 - f12 * d1) ^ 2 / (f11 * (f11 * f22 - f12 ^ 2)) = 0 := by
      rw [hz]; simp
    linarith

end DepPMM
