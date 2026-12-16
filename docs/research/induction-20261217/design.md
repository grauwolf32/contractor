A deterministic black box assigns a bit (0 or 1) to each integer pair
(x,y) in 0..15 by 0..15. case.json contains all observations available to
you. Each triple is [x,y,observed bit]. They are exact. No device or
reference rule is accessible here. Infer explanations yourself. The aim
is to predict unseen pairs, including unusual ones. Do not list known
answers as a rule. A concise plausible explanation is sufficient.

Propose one to three distinct rules on the first turn. On the second
turn the old rules are retained automatically. You may add zero to two
new rules if needed. Each old rule has a short description, a prediction
string (index 16*x+y) and the errors on known observations. Choose exactly
four distinct, previously unobserved inputs that will be useful to the
next reader. The external experimenter answers them after submission.

Write proof/solution.py in plain Python. Define rules as a list of pairs
(description, function). Each description is a short plain string in
English, each function takes two integers x,y and returns 0 or 1. Define
questions as a list of four pairs (x,y). Write a short rationale in
proof/README.md. Keep the supplied proof/Domain.lean and add no other
files to proof/. Run python3 -I -B check.py. It writes proof/forecasts.json
using your functions, checks format and displays predictions. It has no
hidden answers. Submit the folder immediately after success. No proof
of optimality is requested. Avoid exhaustive model searches.
