A deterministic black box assigns a bit (0 or 1) to each integer pair
(x,y) in 0..15 by 0..15. case.json contains all observations available to
you. Each triple is [x,y,observed bit]. They are exact. No device or
reference rule is accessible here. Infer explanations yourself. The aim
is to predict unseen pairs, including unusual ones. Do not list known
answers as a rule. A concise plausible explanation is sufficient.

Read the specific role in your assignment.
* On the first turn infer one to three distinct rules and select four tests.
* On either later turn select exactly TWO tests. For Questions only, set
  rules = [] and do not add candidates. For the revision opportunity,
  add zero to two distinct new rules. Old rules are retained automatically.
  They include a short description, predictions indexed by 16*x+y and errors.
Always choose distinct previously unobserved inputs. Your two tests may
be the last opportunity to distinguish explanations. The external
experimenter answers them after submission. Keep computations short.
Use the deadline shown by exec_command if no timeout is specified.

Write proof/solution.py in plain Python. Define rules as a list of pairs
(description, function). Each description is a short plain string in
English, each function takes two integers x,y and returns 0 or 1. Define
questions as a list of (x,y) pairs of the required length. Write a short rationale in
proof/README.md. Keep the supplied proof/Domain.lean and add no other
files to proof/. Run python3 -I -B check.py. It writes proof/forecasts.json
using your functions, checks format and displays predictions. It has no
hidden answers. Submit the folder immediately after success. No proof
of optimality is requested. Avoid exhaustive model searches.
