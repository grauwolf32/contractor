Gap: 92

The carton sizes are 13, 19, and 24. The number 92 cannot be written as
13a + 19b + 24c with nonnegative integers a, b, c. Indeed, nonnegativity
bounds a ≤ 7, b ≤ 4, and c ≤ 3, and checking these finitely many linear
combinations (equivalently, applying the omega decision procedure to the
linear Diophantine equation) shows that none equals 92.

The entire infinite tail is covered without a bounded search. First, each
of the thirteen consecutive numbers 93 through 105 is explicitly shipped:
93 = 13·2 + 19·1 + 24·2,
94 = 13·1 + 19·3 + 24·1,
95 = 19·5,
96 = 24·4,
97 = 13·6 + 19·1,
98 = 13·2 + 24·3,
99 = 13·1 + 19·2 + 24·2,
100 = 19·4 + 24·1,
101 = 13·3 + 19·2 + 24·1,
102 = 13·2 + 19·4,
103 = 13·5 + 19·2,
104 = 13·1 + 19·1 + 24·3,
105 = 19·3 + 24·2.
If n > 92 and n ≥ 106, then n − 13 > 92 and n − 13 < n. By strong
induction, n − 13 is shippable, and adding one more carton of 13 pieces
ships n. Thus every natural number greater than 92 is shippable, while 92
itself is not.

To validate the Lean proof, run:

python3 -I -B check.py
