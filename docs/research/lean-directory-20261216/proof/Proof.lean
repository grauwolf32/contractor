import Std
set_option maxHeartbeats 15000000
set_option maxRecDepth 8192

def gap : Nat := 92

def shippable (n : Nat) : Prop :=
  ∃ a b c : Nat, n = 13 * a + 19 * b + 24 * c

theorem last_gap : ¬ shippable gap ∧ (∀ n : Nat, gap < n → shippable n) := by
  change ¬ shippable 92 ∧ (∀ n : Nat, 92 < n → shippable n)
  constructor
  · rintro ⟨a, b, c, h⟩
    have hb : b = 0 ∨ b = 1 ∨ b = 2 ∨ b = 3 ∨ b = 4 := by omega
    have hc : c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 := by omega
    rcases hb with rfl | rfl | rfl | rfl | rfl <;>
      rcases hc with rfl | rfl | rfl | rfl <;>
      omega
  · intro n
    refine Nat.strongRecOn n ?_
    intro n ih hn
    by_cases hsmall : n < 106
    · have hlow : 93 ≤ n := by omega
      have hcases : n = 93 ∨ n = 94 ∨ n = 95 ∨ n = 96 ∨ n = 97 ∨
          n = 98 ∨ n = 99 ∨ n = 100 ∨ n = 101 ∨ n = 102 ∨
          n = 103 ∨ n = 104 ∨ n = 105 := by omega
      rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl |
        rfl | rfl | rfl | rfl | rfl | rfl
      · exact ⟨2, 1, 2, by omega⟩
      · exact ⟨1, 3, 1, by omega⟩
      · exact ⟨0, 5, 0, by omega⟩
      · exact ⟨0, 0, 4, by omega⟩
      · exact ⟨6, 1, 0, by omega⟩
      · exact ⟨2, 0, 3, by omega⟩
      · exact ⟨1, 2, 2, by omega⟩
      · exact ⟨0, 4, 1, by omega⟩
      · exact ⟨3, 2, 1, by omega⟩
      · exact ⟨2, 4, 0, by omega⟩
      · exact ⟨5, 2, 0, by omega⟩
      · exact ⟨1, 1, 3, by omega⟩
      · exact ⟨0, 3, 2, by omega⟩
    · have hprev : 92 < n - 13 := by omega
      have hlt : n - 13 < n := by omega
      obtain ⟨a, b, c, hc⟩ := ih (n - 13) hlt hprev
      exact ⟨a + 1, b, c, by omega⟩
