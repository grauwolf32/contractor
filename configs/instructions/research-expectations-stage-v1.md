Call next_hypothesis once. For each card call record_expectations with its
key and one to four cases. Each case names an outcome in expect and lists
conditions in when. Each condition has field, op and value. Conditions in
one case must all hold. Use separate cases for alternatives. An empty when
is unconditional. Use applies_if only for the scope of the whole statement.
Omit unstated consequences. Use leave_open with a reason if none can be given.
Each answer returns the next card. Correct only the current card after an
error. Stop at done. The rules artifact is already saved.
