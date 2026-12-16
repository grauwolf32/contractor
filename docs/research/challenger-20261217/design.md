This is an experimental mathematics problem. A hidden deterministic device
returns 0 or 1 for each integer pair (x,y) in the grid 0..63 by 0..63.
Read case.json and the Lean starter proof/Rules.lean. The named formulae
are candidate explanations. The initial observations are exact. The list
might or might not contain the true rule. Only the external experimenter
can observe the device. It is not stored here. Your job is to design one
batch of eight distinct fresh inputs. A separate reader will see the eight
exact results and decide which candidate fits, whether all fail, or whether
the question is unresolved. Maximize its chance of a correct answer.
You cannot ask the experimenter for answers before submission.

Write proof/README.md. Put exactly eight lines first, each with two unsigned
decimal integers x and y separated by one space, with no labels. Then a blank
line and a brief explanation of the design. Keep the starter unchanged.
Run python3 -I -B check.py for format and visible forecasts only. This never
checks your points against the hidden device. Save the folder as instructed.
Use python3 -I -B scratch.py, sage -python scratch.py or lean -j1 Scratch.lean
for optional local calculations. Use write_file outside proof/ for scratch
files. Avoid shell wrappers. No additional files in proof/.
