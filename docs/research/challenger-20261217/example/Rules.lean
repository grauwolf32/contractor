import Std

def value (x y : Nat) : Nat := x * y / 33

def votes (x y : Nat) : List Nat :=
  [if value x y >= 24 then 1 else 0, if value x y >= 25 then 1 else 0, if value x y >= 26 then 1 else 0]
