Forecast any absolute move of at least 5 percent from the current close
to a close in the next five trading dates. Direction and trading returns
are outside this experiment. Missing future closes give unknown outcomes.
A cutoff requires 26 consecutive traded bars for that symbol. Windows
advance five dates. History in bars.csv is raw. On each effective split
in events.csv divide earlier OHLC prices by the ratio and multiply earlier
volume by it. Preserve cash turnover.

In features.py define features(window, parameters). The window is a dict
keyed by eligible symbol. Each value is a list of exactly 26 dicts from
oldest to newest. Keys are date (ISO string), open, high, low, close,
volume and value_rub. Numeric values are already adjusted to this cutoff,
including splits effective up to today. Return a dict with precisely the
same symbols. Each value is a list of ordinary finite Python numbers with
absolute value at most 1e12, components first then joint functions. Do not
print or read files. Use deterministic computation under offline Python
in math@2. Each date starts fresh.

Write proposal.json as one object. Include hypothesis, mechanism, scope,
contrast (a forecast against the controls) and falsifier as nonempty strings.
Include components (two to four distinct strings defining how each feature
uses input fields), joint (zero to two strings defining combinations), and
parameters (JSON object given to features, 4096 bytes maximum). Each string
has at most 1024 characters. Include tests of the implementation using
unittest in test_features.py. All three files together must fit 64 KiB.

A separate calculator fits standardized L2 logistic regression with intercept
and C=1 on prior completed blocks. Its controls are the training event rate,
each component alone and all components together. Lower mean squared
probability error is better. Each date counts equally. The full model
must beat the frequency and every single component by more than 1e-8 on
a fresh selection block. A subsequent held-out period remains outside search.
