import Std
set_option maxHeartbeats 15000000
set_option maxRecDepth 8192

def gap : Nat := 0

def shippable (n : Nat) : Prop :=
  ∃ a b c : Nat, n = 13 * a + 19 * b + 24 * c

theorem last_gap : ¬ shippable gap ∧ (∀ n : Nat, gap < n → shippable n) := by
  sorry
