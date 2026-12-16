A deterministic black box assigns a bit (0 or 1) to each integer pair
(x,y) in 0..15 by 0..15. The triples [x,y,bit] in case.json are exact.
Choose the most defensible rule for unseen pairs. All proposals came
from earlier agents and any or all may be incorrect. Each entry gives
a description, its prediction string indexed by 16*x+y, and errors
computed on the observations. No additional queries are available.
In proof/README.md put just the rule ID on the first line, or OPEN if
there is no defensible rule. A contradiction with an exact observation
rules out the candidate. Give a brief justification on subsequent lines.
Keep proof/Domain.lean unchanged. No other files in proof/. Run
python3 -I -B check.py for format validation and submit immediately.
