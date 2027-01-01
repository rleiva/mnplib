# mnplib 2.0: Machine Learning with the Minimum Nescience Principle

`mnplib` evaluates the information in a dataset, the predictions of a fitted model, and the complexity of its description. It can also search for classifiers, regressors, and time-series forecasters. It builds on [scikit-learn](https://scikit-learn.org/stable/) and [statsmodels](https://www.statsmodels.org/).

The [Minimum Nescience Principle](https://www.amazon.com/dp/B0GZH1FZ9J) asks how well a representation and a description together explain a problem. In machine learning, the representation is typically a set of features and the description is a fitted model. Lower nescience means a better balance between the two on the data being evaluated.

## Installation

Install the release with Python 3.10 or later:

```bash
python -m pip install mnplib==2.0.0
```

## Quick Start

Evaluate a trained decision tree on Iris. The report shows which features the tree uses, how much target information its predictions preserve, and how compressible its description is.

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from mnplib import Nescience
from mnplib.reporting import format_analysis

X, y = load_iris(as_frame=True, return_X_y=True)
tree = DecisionTreeClassifier(min_samples_leaf=5, random_state=42).fit(X, y)

metric = Nescience().fit(X, y)
report = metric.model_analysis(tree)
print(format_analysis(report))
```

For example, the score section of the report looks like this:

```text
Nescience                                                           0.5418
Deficiency                                                          0.0868
Surplus                                                             0.6345
Inaccuracy                                                          0.0991
Surfeit                                                             0.8685
Miscoding                                                           0.4528
Mismodel                                                            0.6181
```

Use `metric.nescience_model(tree)` for just the scalar. These are training-data diagnostics. To measure predictive performance on new observations, set aside test data before training.

## Examples

The [notebooks](https://github.com/rleiva/mnplib/tree/master/examples) use generated data or datasets bundled with the dependencies. From a repository checkout:

```bash
python -m pip install -e ".[examples]"
python -m jupyterlab examples
```

| Task | Notebook |
| --- | --- |
| Select and rank features | [Miscoding](https://github.com/rleiva/mnplib/blob/master/examples/Miscoding.ipynb) |
| Measure prediction and description quality | [Inaccuracy](https://github.com/rleiva/mnplib/blob/master/examples/Inaccuracy.ipynb), [Surfeit](https://github.com/rleiva/mnplib/blob/master/examples/Surfeit.ipynb) |
| Compare fitted models | [Nescience and Mismodel](https://github.com/rleiva/mnplib/blob/master/examples/Nescience.ipynb), [scikit-learn models](https://github.com/rleiva/mnplib/blob/master/examples/Sklearn.ipynb) |
| Search and export a model | [Classification](https://github.com/rleiva/mnplib/blob/master/examples/Classifier.ipynb), [Regression](https://github.com/rleiva/mnplib/blob/master/examples/Regressor.ipynb) |
| Analyze lags and forecast | [Time-series analysis](https://github.com/rleiva/mnplib/blob/master/examples/TimeSeriesAnalysis.ipynb), [Forecasting](https://github.com/rleiva/mnplib/blob/master/examples/TimeSeries.ipynb) |
| Investigate prediction errors | [Residuals and anomalies](https://github.com/rleiva/mnplib/blob/master/examples/Anomalies.ipynb) |
| Inspect and share results | [Text reports](https://github.com/rleiva/mnplib/blob/master/examples/Reporting.ipynb), [Model descriptions](https://github.com/rleiva/mnplib/blob/master/examples/ModelDescriptions.ipynb) |
| Compute empirical code lengths | [Utilities](https://github.com/rleiva/mnplib/blob/master/examples/Utils.ipynb) |

## Working with Reports

The library returns numerical metrics and factual diagnostics. Applications own interpretation thresholds, qualitative labels, recommendations, and explanatory wording. Reliability decisions and machine-readable failure codes remain part of the numerical API.

Use `Nescience.analysis(subset=..., predictions=..., model_string=...)` for explicit artifacts, `model_analysis(model)` for fitted estimators, and `analysis()` on `NescienceClassifier`, `NescienceRegressor`, `TimeSeries`, or `ResidualAnalysis`. These reports do not assign qualitative profiles. Canonical model descriptions remain in mnplib because their compressed lengths determine surfeit.

`Mismodel` evaluates predictions and a model description through inaccuracy and surfeit. `from mnplib.mismodel import mismodel` provides the scalar `mismodel(inaccuracy=..., surfeit=...)` helper when these components are already available. Both interfaces use their equal-weight root mean square. Mismodel is also included in nescience analysis reports and AutoML result dataframes.

### Reliability of Empirical Estimates

Invalid inputs raise exceptions. Reliability diagnostics describe the statistical
support of an empirical estimate: a computable estimate is returned even when
`is_reliable=False`. That flag does not mean the metric is unavailable.

Both `empirical_distribution_vector` and `empirical_distribution_array` return
an `EmpiricalSummary`. A state is a category, a numeric bin, or a combination
of these labels. Only states observed in the sample count, not empty bins or
all possible combinations. Changing the discretization can change which
observations share a state. The summary's `states`, `counts`, and
`probabilities` arrays are read-only. Use `.copy()` for an editable array.

```python
from mnplib.utils import assess_reliability, empirical_distribution_vector

summary = empirical_distribution_vector(list("abcccddd"), numeric=False)
print(summary.n_samples, summary.n_states, summary.n_singletons)  # 8 4 2
print(summary.mean_occupancy, summary.singleton_state_fraction)  # 2.0 0.5
print(summary.singleton_sample_fraction)                        # 0.25
print(assess_reliability(summary))                              # True
print(assess_reliability(summary, min_mean_occupancy=3))        # False
```

For `n` observations and `q` distinct observed states, mean occupancy is `n / q`.
A singleton is a state seen exactly once. For `q1` singletons:

- `singleton_state_fraction` is the share of observed states seen once (`q1 / q`).
- `singleton_sample_fraction` is the share of samples in those states (`q1 / n`).

By default, `assess_reliability` requires mean occupancy of at least 2 and
`singleton_state_fraction` of at most 0.5. The sample fraction is descriptive only.
The keyword arguments
`min_mean_occupancy` and `max_singleton_state_fraction` apply only to that call.
Neither constructing a summary nor assessing it warns about sparsity.

These are heuristic checks of empirical support, not statistical guarantees.
Passing them does not ensure the code length accurately approximates
Kolmogorov complexity: frequency-based codes can miss algorithmic regularities
even in well-supported distributions.

Joint distribution reports use the same eight fields:

| Field | Meaning |
|---|---|
| `n_samples` | Number of observations (`n`) |
| `n_observed_joint_states` | Distinct observed combinations (`q`) |
| `mean_joint_occupancy` | Observations per observed combination (`n / q`) |
| `n_singleton_joint_states` | Combinations seen once (`q1`) |
| `singleton_state_fraction` | Share of combinations seen once (`q1 / q`) |
| `singleton_sample_fraction` | Share of observations in those combinations (`q1 / n`) |
| `is_reliable` | Whether the joint distribution passes both empirical support checks |
| `failure_reason` | `None` if supported, otherwise `"joint_distribution_too_sparse"` |

Miscoding checks the joint distribution of nonconstant selected features
and the target. Nescience, AutoML candidate tables, and time-series reports
use these same subset diagnostics. For an empty or constant-only subset,
`n_samples` remains available, the five joint-state statistics are unset,
and the subset is treated as reliable with no failure reason.
Inaccuracy describes prediction-target pairs. ResidualAnalysis describes
correction patterns, which can differ from Inaccuracy's pairs for numeric
targets because the two analyses use different bin edges.

Miscoding's feature, subset, and model scoring methods emit one `RuntimeWarning`
per call when returning an unreliable estimate. Analysis methods return numerical
metrics and diagnostics quietly. Feature selection and ranking use finite scores;
their detailed paths are quiet, and their compact outputs warn once if an accepted
step is unreliable. The functional interfaces follow the same policy.

AutoML and time-series search rank finite candidates by nescience, regardless of
reliability. Fitting warns once when the selected candidate has weak empirical
support. Inspect `analysis()` and `results_dataframe()` when comparing candidates;
a small score alone does not establish statistical support. A `CandidateResult`
without a subset assessment has `is_reliable=None`, displayed as "Not assessed".

NaN represents an unavailable or nonfinite quantity, not weak statistical support.
Examples include a missing native estimator score, a metric aggregate with a
nonfinite component, and time-series fitted values before a complete lag window.
Inaccuracy and ResidualAnalysis report weak support without emitting a warning,
rejecting a score, or changing anomaly detection. Surfeit uses its defined
compression calculation.

### Residual and Correction Analysis

`ResidualAnalysis` analyzes explicit predictions without training or selecting a
model. It combines full-population correction information with model-relative
anomaly detection, optional attribute explanations, and predicted-state
compressibility.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from mnplib import ResidualAnalysis
from mnplib.reporting import format_analysis

data, target = load_diabetes(as_frame=True, return_X_y=True)
X_train, X, y_train, y = train_test_split(data, target, random_state=42)
fitted_model = LinearRegression().fit(X_train, y_train)

diagnostics = ResidualAnalysis(task="regression").fit(
    X, y, predictions=fitted_model.predict(X),
)
print(format_analysis(diagnostics.analysis()))
samples = diagnostics.results_dataframe()  # all evaluated observations
patterns = diagnostics.patterns_dataframe(only_anomalies=True)
attributes = diagnostics.feature_analysis(kind="under_predicted")  # lazy, cached
distribution = diagnostics.attribute_distribution(X.columns[0])
compression = diagnostics.compressibility()
```

Use `fit_y(y, predictions=...)` when no explanatory attributes are available.
Optional `sample_ids` must be unique and aligned with y. Predictions must be
finite, non-missing, one-dimensional and aligned; no rows are silently dropped.
Returned reports are independent copies. Refitting invalidates cached details.

Classification anomalies are label mismatches. Regression anomalies are
mismatches in common uniform bins learned from the observed target (one bin for
a constant target), with separate out-of-range prediction states. This is not
an information threshold. Local correction information is
`-log2 p(observed_state | predicted_state)`; negative local explanatory gain is
`max(0, -log2[p(observed_state | predicted_state) / p(observed_state)])`.
Probabilities always use the full fitted population, including when reporting
only anomalies.

`analysis()` reports empirical code lengths K(target), K(predictions), K(joint),
K(target | predictions) and K(predictions | target), without codebook costs.
These are empirical Shannon descriptions, not exact Kolmogorov complexity or
generalization estimates. For correction patterns, `singleton_state_fraction` is the
share of **distinct patterns** seen once, while `singleton_sample_fraction` is
the share of **samples** with a unique pattern. For pattern counts of
`[1, 1, 1, 9]`, these are 3/4 and 3/12, respectively. Neither determines anomaly status.
Deterministic wrong mappings may have zero conditional information.
The independently computed `inaccuracy` retains Inaccuracy's encoding, which
fits numeric edges independently. Common-state correction lengths are therefore
**not a decomposition of that score**.

The top-level reliability flag describes correction patterns; the nested flag
describes prediction-target pairs. They can differ in regression. To inspect
both for the same fitted detector:

```python
report = diagnostics.analysis()
for label, analysis in [("Corrections", report), ("Inaccuracy", report["inaccuracy_analysis"])]:
    print(label, analysis["is_reliable"], analysis["failure_reason"])
```

`feature_analysis()` uses all supplied attributes to describe variation between
correction patterns within a requested anomaly group. It does not explain
anomaly membership or establish causality. Empty/insufficient anomaly groups,
single patterns, and missing attributes have machine-readable statuses.
Feature-subset reliability diagnostics are delegated to Miscoding; computable
scores remain available even for sparsely populated correction patterns. The optional
`max_features` bounds the greedy selection; returned DataFrames preserve names.

`compressibility()` concerns predicted states among the requested anomalies,
relative to a uniform code over the complete target alphabet. It does not
measure numerical-residual compression or surfeit. Empty groups return
`status="no_anomalies"`; their numeric zero convention is not evidence of
compression. `attribute_distribution()` returns all-population and anomaly
counts using shared bins. Qualitative interpretations belong to applications.

### Core Concepts

The library combines four primitive components through three standard scalar metrics:

```text
miscoding = sqrt((deficiency**2 + surplus**2) / 2)
mismodel  = sqrt((inaccuracy**2 + surfeit**2) / 2)
nescience = sqrt(weight * miscoding**2 + (1 - weight) * mismodel**2)
```

The first two metrics always use equal-weight root mean square (RMS). Only the
final combination accepts `weight` in [0, 1] for miscoding; mismodel receives
`1 - weight`. The default is `weight=0.5`. For the same primitive values, default nescience
equals `sqrt((deficiency**2 + surplus**2 + inaccuracy**2 + surfeit**2) / 4)`.
These scalar computations are practical estimates, not exact computations of
the theory's non-computable quantities.

#### Miscoding

`Miscoding` measures how well a dataset represents the target variable of a learning problem. It has two complementary components: `deficiency` and `surplus`. `Deficiency` measures the amount of target-relevant information that is missing from the available features, while `surplus` measures the amount of information contained in the features that is not useful to describe the target. A good representation should therefore have low deficiency and low surplus: it should contain the information needed to explain the target, but avoid unnecessary or irrelevant information.

```python
from sklearn.datasets import load_iris
from mnplib import Miscoding

X, y = load_iris(as_frame=True, return_X_y=True)
miscoding = Miscoding().fit(X, y)
fields = ["feature_name", "deficiency", "surplus", "miscoding", "is_reliable"]
print(miscoding.feature_analysis()[fields].round(3).to_string(index=False))
```

```text
     feature_name  deficiency  surplus  miscoding  is_reliable
 petal width (cm)       0.109    0.506      0.366         True
petal length (cm)       0.148    0.525      0.386         True
sepal length (cm)       0.543    0.767      0.664         True
 sepal width (cm)       0.725    0.847      0.788         True
```

For interactive applications, fit once and request only the needed diagnostics:

```python
from sklearn.datasets import load_iris
from mnplib import Miscoding

X, y = load_iris(as_frame=True, return_X_y=True)
miscoding = Miscoding().fit(X, y)
# Subset metrics and reliability.
overview = miscoding.subset_analysis([0, 1, 2])
ordering = miscoding.rank_features(
    criterion="miscoding", return_details=True, include_pairwise_miscoding=False,
)
selection = miscoding.select_features(return_details=True, include_pairwise_miscoding=False)

# Request the full pairwise matrix only when needed; values are cached.
pairwise_miscoding = miscoding.pairwise_miscoding_matrix()
```

The pairwise miscoding matrix is symmetric, with values between zero and one and a zero diagonal. Low values indicate that the two features describe each other well; high values indicate little shared information. It compares features without using the target.

Every feature, subset, fitted-model, and pairwise miscoding score is the RMS of
its own deficiency and surplus. Pairwise comparisons treat one feature as the
representation and the other as the target; exchanging them swaps the two
components without changing the RMS. A constant versus a nonconstant feature
has components 0 and 1 and therefore miscoding `1 / sqrt(2)`.
The empty subset also has this miscoding when the target has positive code
length; all three values are zero for a constant target. The scalar
`mnplib.miscoding.miscoding(deficiency=..., surplus=...)` helper combines
already-computed components without fitting.

`feature_analysis()` marks single-state columns with `is_constant`.
For a varying target, a constant feature has deficiency 1, surplus 0, and
miscoding `1 / sqrt(2)`. This is the empty-subset score, not evidence of
predictive information. For a constant target, a constant feature scores zero.

Explicit subset reports retain the requested column names, indices, and mask.
Only nonconstant columns determine the bin count, code lengths, and reliability.
A constant-only subset uses the empty-subset calculation. Selection, ranking,
and AutoML feature searches skip constants without renumbering columns.
Classification and regression searches require at least one varying feature;
predictions and exported pipelines accept the full original input layout.

Subset analysis reports metrics, reliability, and selected-feature metadata without computing pairwise miscoding. For detailed selection and ranking reports, `include_pairwise_miscoding=False` omits the `pairwise_miscoding` field without changing metric values, reliability decisions, selection, or ranking paths. The functional `rank_features` and `select_features` helpers accept the same option. Fitted data and variable types are snapshots; refitting resets caches. Serialize concurrent access to a retained estimator, as its lazy caches are mutable.

#### Debug Diagnostics

For empirical calculation details, enable `Miscoding(debug=True)`:

```python
from sklearn.datasets import load_iris
from mnplib import Miscoding
from mnplib.reporting import format_analysis

X, y = load_iris(as_frame=True, return_X_y=True)
diagnostics = Miscoding(debug=True).fit(X, y)
print(format_analysis(diagnostics.feature_analysis()))
print(format_analysis(diagnostics.subset_analysis([0, 1])))
```

Debug reports add the following code lengths, all in bits. Here `X` denotes
one feature in `feature_analysis()` or the selected subset in `subset_analysis()`
and `model_analysis()`.

| Field | Quantity |
| --- | --- |
| `code_length_bits` | K(X) |
| `target_code_length_bits` | K(Y) |
| `joint_code_length_bits` | K(X, Y) |
| `target_conditional_code_length_bits` | K(Y given X) = K(X, Y) - K(X) |
| `feature_conditional_code_length_bits` | K(X given Y) = K(X, Y) - K(Y) |

The reports also expose `resolved_n_bins`, `target_n_bins`, observed feature,
target, and joint state counts, occupancy, singleton counts, and reliability.
Bin counts describe the resolved numeric discretization, not the number of
occupied states; categorical variables are not binned. Joint and marginal code
lengths use the same bin count for each subset, so K(Y) can differ between subset
sizes. The empty subset has K(X)=0 and uses the feature-level target code length,
with `target_n_bins` identifying its target discretization.

Raw conditional differences are not clipped. Sparse subsets expose both their
computed scores and raw debug values. Feature-level reports include reliability
flags and joint-state diagnostics regardless of debug mode. Debug mode does not print automatically
or change scores, selected features, or ranking. Detailed search reports include
these fields in their paths. Functional `feature_analysis`, `subset_analysis`,
`model_analysis`, `select_features`, and `rank_features` also accept `debug=True`.

#### Discretization

Metrics and model searches resolve numeric discretization internally. `Miscoding` uses `max(2, floor(2 * n_samples**(1/3) / log2(d + 1)))` bins for `d` nonconstant features, excluding the target, when `d > 0`. It applies that count consistently to joint and marginal distributions. Individual varying features use `d=1`; pairs of varying features use `d=2`.

`Inaccuracy` and `Surfeit` use the target-vector rule, `max(2, floor(2 * n_samples**(1/3)))`. Inaccuracy shares the count across target, prediction, and joint distributions. Regression anomaly detection uses the same vector rule with common target-domain bin edges. Nescience, AutoML, and time series delegate to these component policies.

For example, at 63, 64, and 65 observations, the vector rule gives 7, 8, and 8 bins, respectively. With three nonconstant features, the adaptive rule gives 3, 4, and 4 bins.

Reports expose resolved bin counts where relevant. Sparse subset distributions remain subject to reliability checks. Explicit bin configuration is available in the low-level `mnplib.utils` functions: `discretize_vector`, `empirical_distribution_vector`, and `empirical_distribution_array`.

#### Inaccuracy

`Inaccuracy` measures how well a model predicts the target variable. It compares the observed target values with the values predicted by the model, estimating how much information is lost or distorted by the prediction process. A model with low inaccuracy produces predictions that preserve most of the relevant information in the target, while a model with high inaccuracy leaves many errors to be corrected. In `mnplib`, inaccuracy captures the predictive adequacy of a model.

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from mnplib.inaccuracy import Inaccuracy
from mnplib.reporting import format_analysis

X, y = load_iris(return_X_y=True)

model = DecisionTreeClassifier(min_samples_leaf=5, random_state=42)
model.fit(X, y)

inaccuracy = Inaccuracy()
inaccuracy.fit(X, y)

report = inaccuracy.model_analysis(model)
print(format_analysis(report))
```

Inaccuracy reports contain the information-based score, empirical code lengths
in bits, and joint-distribution diagnostics for both numeric and categorical
targets. Even perfect predictions can have `is_reliable=False` if every
prediction-target pair occurs just once. The flag assesses support for the
empirical estimate, not the model's predictive performance.

#### Surfeit

`Surfeit` measures the unnecessary complexity contained in a model description. A model may predict the target accurately but still include redundant structure, accidental details, or overly complex rules that are not needed to describe the underlying regularities of the data. A model with low surfeit provides a compact and economical description, while a model with high surfeit may be memorizing details that do not improve understanding. In `mnplib`, surfeit captures the descriptive economy of a model.

The library applies a fixed compression policy to canonical model descriptions,
shared by standalone metrics, AutoML, and time-series searches. Analysis reports
include raw, compressed, and reference code lengths in bits.

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from mnplib.surfeit import Surfeit
from mnplib.reporting import format_analysis

X, y = load_iris(return_X_y=True)

model = DecisionTreeClassifier(min_samples_leaf=5, random_state=42)
model.fit(X, y)

surfeit = Surfeit()
surfeit.fit(X, y)

report = surfeit.model_analysis(model)
print(format_analysis(report))
```

#### Mismodel

`Mismodel` coordinates `Inaccuracy` and `Surfeit`: the former measures mismatch
between targets and predictions, and the latter measures redundancy in the
model description. Its practical scalar estimate is
`sqrt((inaccuracy**2 + surfeit**2) / 2)`, not an exact computation of the theory's
non-computable quantities. There are no internal weights or alternative
aggregation rules.

Use `fit_y(y)` when predictions and a model-description string are available:

```python
from mnplib import Mismodel
from mnplib.reporting import format_analysis

y = [0, 0, 1, 1, 0, 1]
predictions = [0, 1, 1, 1, 0, 1]
model_string = "def predict(x):\n    return x[0]\n"

metric = Mismodel(y_type="categorical").fit_y(y)
components = metric.components(predictions=predictions, model_string=model_string)
value = metric.mismodel(predictions=predictions, model_string=model_string)
report = metric.analysis(predictions=predictions, model_string=model_string)
print(format_analysis(report))
```

Use `fit(X, y)` to retain evaluation inputs for an already-fitted supported
estimator. Mismodel does not train the supplied model or compute feature
relevance. Its model methods obtain predictions and the description from the
same canonical artifact layer used by Nescience and AutoML:

```python
from sklearn.linear_model import LinearRegression
from mnplib import Mismodel

X = [[0], [1], [2], [3], [4], [5]]
y = [1, 3, 5, 7, 9, 11]
model = LinearRegression().fit(X, y)

metric = Mismodel(y_type="numeric").fit(X, y)
value = metric.mismodel_model(model)
report = metric.model_analysis(model)
assert value == report["mismodel"]
print(report)
```

All evaluation methods require successful fitting. After `fit_y(y)`, supply
`X` explicitly to model methods. Its sample count and row order must match the
fitted target; row order cannot be verified automatically. `feature_names` and
`feature_indices` follow canonical artifact conventions: explicit X contains
estimator input columns, whereas indices select columns from stored X.
DataFrame labels and mixed feature types are preserved when retaining inputs.
Refitting replaces evaluation state; a failed fit leaves the metric unfitted.

`components()` returns exactly `inaccuracy` and `surfeit`; `analysis()` adds
their `mismodel`. `model_analysis()` also supplies `model_type` and `model_string`.
Normalized finite components yield a mismodel in [0, 1]; exact zero components
remain zero. A NaN or infinite component yields NaN mismodel. Malformed
predictions and invalid descriptions still raise validation errors. The scalar
`mismodel()` helper and `Mismodel.aggregate_components()` work without fitting;
finite negative component values are rejected.

Nescience owns a fitted `mismodel_` coordinator. The top-level weight does not change
the reported inaccuracy, surfeit, or equal-weight mismodel. Unreliable miscoding
subsets do not prevent independent mismodel diagnostics.

#### Nescience

`Nescience` measures how well a dataset, a target variable, and a model together describe a learning problem. It combines representation quality (`miscoding`) with predictive and descriptive quality (`mismodel`) using weighted RMS. Lower nescience indicates a better balance between these two dimensions.

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from mnplib.nescience import Nescience
from mnplib.reporting import format_analysis

X, y = load_iris(return_X_y=True)

model = DecisionTreeClassifier(min_samples_leaf=5, random_state=42)
model.fit(X, y)

nescience = Nescience()
nescience.fit(X, y)

report = nescience.model_analysis(model)
print(format_analysis(report))
```

For an advanced comparison, give the model dimension three times the weight of
the representation dimension:

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from mnplib import Nescience
from mnplib.reporting import format_analysis

X, y = load_iris(return_X_y=True)
model = DecisionTreeClassifier(min_samples_leaf=5, random_state=42).fit(X, y)
weighted = Nescience(weight=0.25).fit(X, y)
report = weighted.model_analysis(model)
print(format_analysis(report))
```

`weight` must be a finite real number between 0 and 1, inclusive. It controls
miscoding's contribution; mismodel's coefficient is always `1 - weight`.
The default `0.5` balances both dimensions. Set `weight=0` to score only mismodel
or `weight=1` to score only miscoding. Reports expose the single `weight` value.
The same weight convention
applies to `NescienceClassifier`, `NescienceRegressor`, and `TimeSeries`.

A zero weight removes that dimension's numerical contribution. A zero weighted
score therefore need not mean that every primitive is zero. Nonfinite estimates
remain visible: either nonfinite primitive makes its derived metric NaN, and
either nonfinite derived metric makes nescience NaN, even with zero weight.
An unavailable metric does not erase the other metric's diagnostics.

`components(...)` returns exactly deficiency, surplus, inaccuracy, and surfeit.
`analysis(...)` and `model_analysis(...)` additionally return miscoding,
mismodel, nescience, weight, and reliability diagnostics. When the two
derived scores are already available, use
`Nescience(weight=...).aggregate_components(miscoding=..., mismodel=...)`.

#### Text Reports

Analysis methods return dictionaries or DataFrames. Use `format_analysis()` for
an aligned text summary in a notebook, terminal, or log:

```python
from sklearn.datasets import load_iris
from mnplib import Miscoding
from mnplib.reporting import format_analysis

X, y = load_iris(as_frame=True, return_X_y=True)
miscoding = Miscoding().fit(X, y)
selected_features = miscoding.select_features()
report = miscoding.subset_analysis(selected_features)
print(format_analysis(report))
print(format_analysis(miscoding.feature_analysis()))
```

| Class | Supported report methods |
| --- | --- |
| `Miscoding` | `subset_analysis()`, `model_analysis()`, `feature_analysis()` |
| `Inaccuracy` | `prediction_analysis()`, `model_analysis()` |
| `Surfeit` | `description_analysis()`, `model_analysis()` |
| `Mismodel` | `analysis()`, `model_analysis()` |
| `Nescience` | `analysis()`, `model_analysis()` |
| `NescienceClassifier`, `NescienceRegressor` | `analysis()` |
| `TimeSeries` | `analysis()`, `lag_analysis()` |
| `ResidualAnalysis` | `analysis()` |

Functional analysis helpers return the same supported structures. Formatting
does not fit or score a model, modify a report, or print automatically. Summaries
include metric values, relevant context, and available reliability diagnostics.
Code lengths are labeled in bits. AutoML estimator scores are identified as
training-data scores, not held-out results; classification scores use percentages.
Model-description strings and prediction arrays are omitted, long feature lists
are abbreviated, and tables show at most 20 rows. The structured report remains
available for programmatic use.

See [Reporting.ipynb](https://github.com/rleiva/mnplib/blob/master/examples/Reporting.ipynb) for examples of formatted reports.

### Automated Machine Learning

`NescienceClassifier` and `NescienceRegressor` select the candidate with the lowest finite nescience. Search uses the training data, not cross-validation. Compare candidates with `results_dataframe()`, and use `score(X_test, y_test)` on a separate test set for accuracy or R-squared.

| Task | Supported family names for `models` |
| --- | --- |
| Classification | `decision_tree`, `logistic_regression`, `naive_bayes`, `linear_svc`, `polynomial_svc` (binary only), `mlp` |
| Regression | `decision_tree`, `linear_regression`, `linear_svr`, `polynomial_svr`, `mlp` |

Omit `models` to search all applicable families. Pass a list of names to limit the search. Candidates that do not converge or fail the canonical prediction check are excluded; inspect `diagnostics_` for the reasons.

#### Auto Classification

The auto-classification class in `mnplib` automatically searches for a good classification model using the Minimum Nescience Principle. It analyzes the available features, builds candidate classifiers, evaluates their predictions, and compares their nescience components to select the model that best balances relevant data, predictive quality, and model simplicity. Instead of optimizing accuracy alone, auto-classification looks for a classifier that explains the target with low miscoding, low inaccuracy, and low surfeit.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from mnplib import NescienceClassifier
from mnplib.reporting import format_analysis

X, y = load_breast_cancer(as_frame=True, return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)

model = NescienceClassifier(random_state=42).fit(X_train, y_train)
print(format_analysis(model.analysis()))
print("Test accuracy:", model.score(X_test, y_test))

pipeline = model.get_model(as_pipeline=True)
predictions = pipeline.predict(X_test)
```

#### Auto Regression

The auto-regressor class in `mnplib` automatically searches for a good regression model using the Minimum Nescience Principle. It analyzes the available features, builds candidate regressors, evaluates their predictions, and compares their nescience components to select the model that best balances relevant data, predictive quality, and model simplicity. Instead of minimizing prediction error alone, auto-regression looks for a regressor that explains the target with low miscoding, low inaccuracy, and low surfeit.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from mnplib import NescienceRegressor
from mnplib.reporting import format_analysis

X, y = load_diabetes(as_frame=True, return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

model = NescienceRegressor(random_state=42).fit(X_train, y_train)
print(format_analysis(model.analysis()))
print("Test R-squared:", model.score(X_test, y_test))

pipeline = model.get_model(as_pipeline=True)
predictions = pipeline.predict(X_test)
```

`get_model(as_pipeline=True)` returns an independent scikit-learn pipeline with column selection and any fitted preprocessing. Give it the full input layout, including unused columns, in training order. Keep DataFrame names and order consistent. `get_model()` returns the fitted estimator alone, which expects only its own inputs after selection and preprocessing.

### Standalone Time-Series Analysis

Analyze temporal information without fitting a forecasting model:

```python
from statsmodels.datasets import co2
from mnplib import TimeSeriesAnalysis

data = co2.load_pandas().data["co2"].interpolate()
analysis = TimeSeriesAnalysis(max_lag=100).fit(data)
auto_miscoding = analysis.lag_analysis()
selected_lags = analysis.select_lags()
selected_report = analysis.subset_analysis(selected_lags)
```

`data` must be a finite numeric series with more observations than `max_lag`.
Lag 1 denotes the immediately preceding observation. Every diagnostic uses the
same target positions, starting at `max_lag`. With `max_lag="auto"` (the default),
the largest lag is `floor(sqrt(n_observations))`.

Pass `X` to analyze exogenous lags alongside target lags:

```python
from statsmodels.datasets import macrodata
from mnplib import TimeSeriesAnalysis

data = macrodata.load_pandas().data
y, X = data["realgdp"], data[["realcons", "realinv"]]
analysis = TimeSeriesAnalysis(max_lag=12).fit(y, X)
lags = analysis.lag_analysis()
auto = lags.query("source == 'target'")
cross = lags.query("source == 'exogenous'")
joint = analysis.subset_analysis(["y_lag_1", "y_lag_2"])
selection = analysis.select_lags(return_details=True)
ranking = analysis.rank_lags(max_features=5, return_details=True)
pairwise = analysis.pairwise_miscoding_matrix()
```

Inputs must be chronologically ordered and equally spaced. Exogenous rows align
with the target by position; DataFrame column names identify their variables.
Selection and ranking return feature names by default. Detailed output includes
labelled paths and the empirical reliability fields supplied by `Miscoding`.
Sparse estimates remain numerical; inspect `is_reliable`, `failure_reason`, and
joint-state occupancy before interpreting them. Pairwise miscoding is computed
only when explicitly requested. These diagnostics measure empirical information,
not causality or held-out forecasting accuracy.

The [time-series analysis notebook](https://github.com/rleiva/mnplib/blob/master/examples/TimeSeriesAnalysis.ipynb) showcases
synthetic signals, Mauna Loa weekly CO2, and US macroeconomic data. It includes
joint window-size comparisons on common target rows and rolling analysis, plus
copper-market forecasting with chronological holdouts and persistence baselines. The
`TimeSeries` forecasting class delegates its `lag_analysis()` method to this
same analysis implementation.

### Candidate-specific time-series forecasts

Lag searches exclude columns that are constant on the aligned training rows.
Autoregression uses an intercept when no lag varies. Moving averages and
exponential smoothing require contiguous lags, so windows containing constant
lags are skipped with a `constant_lag` diagnostic unless the window and target
share a single value. In that case the forecast is that value.

```python
from statsmodels.datasets import copper
from mnplib import TimeSeries

y = copper.load_pandas().data["WORLDCONSUMPTION"]
search = TimeSeries().fit(y)
candidate = search.results_dataframe().iloc[-1]["candidate"]
future = search.forecast(steps=12, candidate=candidate)
fitted = search.fitted_values(candidate=candidate)
```

Omitting `candidate` uses the minimum-nescience model. Named-candidate calls do
not change `best_result_`, `model_`, or the selected metrics. `fitted_values()`
returns an independent array aligned with the original series, with NaN in the
initial lag-window positions. These values are in-sample predictions, not
held-out forecast performance.

`TimeSeries.family_capabilities()` reports external-input support, forecast
strategy, subset semantics, and executable-description availability.

### Nonseasonal ARIMA

`TimeSeries()` searches autoregression, moving averages and exponential
smoothing. Opt in to ARIMA with `models=["arima"]`, or include it alongside
the other families to compare all candidates by minimum nescience:

```python
from statsmodels.datasets import copper
from mnplib.timeseries import TimeSeries

y = copper.load_pandas().data["WORLDCONSUMPTION"]
search = TimeSeries(models=[
    "autoregressive", "moving_average", "exponential_smoothing", "arima"
]).fit(y)
print(search.results_dataframe()[["candidate", "nescience", "selected_features"]])
print(search.forecast(steps=5))
```

The default ARIMA grid has 12 orders `(p, d, q)` with `d` in `{0, 1}` and
`p + q <= 2`. Models use a constant when `d=0` and no drift when differenced.
To limit or expand the grid, pass for example
`search_options={"arima": {"orders": [(0, 1, 1), (1, 1, 1)], "max_iter": 100}}`.
The default iteration limit is 50. Inspect `diagnostics_` for excluded orders,
including non-convergence, insufficient history, or failed prediction checks.

ARIMA uses the target series only. It fits the full history and scores one-step
predictions after the same initial window as the other families. Forecasts use
the fitted statsmodels result. With `q=0`, the window must cover `p+d` lags and
miscoding uses the nonzero lag terms. With `q>0`, prediction errors depend on
earlier history. Miscoding uses the nonconstant target lags in the window as
a **diagnostic proxy**, identified by `metadata["subset_semantics"]`. The
recurrence itself carries information across consecutive windows.

### Structural State-Space Models

Opt in with `models=["state_space"]` to compare three univariate structural
models by minimum nescience. Each estimates measurement noise and its state
disturbances from the series:

| Structure | State dynamics |
|---|---|
| `local_level` | A changing level without a slope. |
| `smooth_trend` | A changing slope drives the level. |
| `local_linear_trend` | Both level and slope can change independently. |

```python
from statsmodels.datasets import copper
from mnplib.timeseries import TimeSeries

y = copper.load_pandas().data["WORLDCONSUMPTION"]
search = TimeSeries(models=["state_space"], window_size=3).fit(y)
print(search.results_dataframe()[["candidate", "nescience", "inaccuracy", "surfeit"]])
print(search.forecast(steps=5))
```

The copper series has just 25 observations. A three-lag window keeps the
empirical distribution used for miscoding from becoming too sparse here.
It does not truncate the filter's history.

For a mixed search, include `"state_space"` alongside other families in
`models`. To restrict the structures or adjust the optimizer limit, use
`search_options={"state_space": {"models": ["local_level", "smooth_trend"], "max_iter": 100}}`.
The default limit is 50 iterations per structure. The search skips failed,
non-converged, nonfinite or unfaithful candidates and records the reasons
in `diagnostics_`.

The models use target history only. Inaccuracy compares one-step predictions
with observations after the shared lag window. Miscoding uses nonconstant
target lags as a diagnostic proxy for the filter history. Surfeit uses the
executable recurrence, including the fitted noise terms. Future forecasts
use the full-precision statsmodels result.

### Executable Model Descriptions

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from mnplib import describe_model
from mnplib.models.language import execute

X, y = load_iris(return_X_y=True)
fitted_model = DecisionTreeClassifier(min_samples_leaf=5, random_state=42).fit(X, y)
description = describe_model(fitted_model)
canonical_text = description.canonical
predictions = execute(description.ast, X)
semantic_json = description.to_dict()
```

Canonical descriptions use an immutable semantic AST, a restricted Lark grammar,
and one deterministic renderer. Numeric parameters are rounded to three
significant digits consistently in text, JSON, and execution. Full-precision
estimator predictions can differ near decision boundaries. Human-readable
feature names never change canonical text or surfeit.

`describe_model()` describes the fitted model without predicting. When evaluating
a model, `Nescience` and `Mismodel` check the canonical predictions against the
estimator on the supplied rows. Classification requires exact labels; regression
uses `rtol=0.02` and `atol=0.03`. A mismatch raises `ValueError`. Automated
searches skip such candidates and record `description_fidelity_failed`.
For full-precision predictions, use the fitted estimator or exported pipeline.

MLP models support ReLU as the only hidden-layer activation. Hidden neurons use
explicit conditional arithmetic; regression outputs remain linear, and
classification uses score comparisons without computing probabilities. AutoML
searches features and network architecture, with ReLU fixed rather than tunable.

SVM support includes `LinearSVC`/`LinearSVR` and polynomial `SVR`/binary `SVC`.
Polynomial descriptions expose support vectors and coefficients through nested
bounded sums and arithmetic. RBF, sigmoid, callable kernels, and multiclass
polynomial SVC are unsupported. AutoML families `polynomial_svc` and
`polynomial_svr` search a small C/degree grid on one standardized feature prefix.
Candidates whose quantized descriptions fail prediction checks are skipped
with diagnostics; the three-significant-digit policy remains fixed.

The JSON schema is `mnplib-model`: version `4` for row expressions, `5` for
single-shock recurrences without measurement noise, and `6` for recurrences
with explicit observation variance. The AST is the authoritative
executable description. Model metadata contains compact semantic hints, such as
distribution, kernel, class count, or activation structure, plus lightweight
summaries. Metadata never controls execution, canonical text, or metric scores.
Search metadata separately records how candidates were obtained. External
applications such as Cajal may use these hints for presentation, without
reconstructing computation from them. See
[the model-language guide](https://github.com/rleiva/mnplib/blob/master/examples/SerializerGrammarExamples.md) for syntax,
supported families, precision, execution safety, and schema details.

## Development

From the repository root, install the development dependencies and run the tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

To build and validate the source distribution and wheel for this release, use a dedicated output directory:

```bash
python -m build --outdir dist/2.0.0
python -m twine check --strict dist/2.0.0/*
```

Contributions are welcome. When [reporting an issue](https://github.com/rleiva/mnplib/issues), include `mnplib.__version__`, your Python version, operating system, a minimal reproducer, and the full traceback. For data-dependent issues, include the dataset shape and target type.

## License

`mnplib` is distributed under the [GNU General Public License, version 3 only](https://github.com/rleiva/mnplib/blob/master/LICENSE).

## Citation

If you use `mnplib` in academic or research work, please cite the associated theoretical work on the [*Minimum Nescience Principle*](https://www.amazon.com/dp/B0GZH1FZ9J).

```tex
@book{garcialeiva2026unknown,
  author    = {García Leiva, Rafael Ángel},
  title     = {A Mathematical Theory of the Unknown: Journey Beyond the Frontiers of Human Understanding},
  year      = {2026},
  isbn      = {9798258956484},
  note      = {ASIN: B0GZH1FZ9J},
  url       = {https://www.amazon.com/dp/B0GZH1FZ9J}
}
```
