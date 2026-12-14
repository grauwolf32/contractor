Call next_hypothesis once. For each card use its short key.
Call record_rule with one to four comparisons joined by all or any,
or leave_open with the specific reason. For example, “at least ten units”
uses field units, op ge and value 10 when units is a declared field.
Use one call at a time. Each answer returns the next card. Correct only the
current card on an error. When done is true the rules artifact is saved.
Finish without writing a report or calculating predictions.
