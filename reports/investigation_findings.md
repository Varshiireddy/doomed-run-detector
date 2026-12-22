# Investigation Findings

## 1. Validation Leakage

The unseen-scenario experiment showed that the Random Forest failed to identify the `val_leakage` scenario.

All five held-out validation-leakage runs were predicted as healthy.

### Observation
- Validation accuracy was higher than the corresponding healthy runs.
- Validation loss was lower than the corresponding healthy runs.
- Training metrics were identical for matched seeds.

### Interpretation
The model learned failure patterns from other scenarios but struggled with validation leakage because its telemetry signature was different.

This demonstrates a limitation in generalizing to unseen failure types.

## 2. Extreme Validation Loss in Healthy Runs

Some healthy-labelled runs exhibited extremely high validation loss despite relatively high validation accuracy.

For healthy seed 202:
- Mean validation accuracy: approximately 93.49%.
- Mean validation loss: approximately 1724.99.
- Mean training loss: approximately 0.24.

### Interpretation
Accuracy and cross-entropy loss capture different aspects of model behavior. A small number of highly confident incorrect predictions may contribute disproportionately to cross-entropy loss.

The exact cause remains under investigation.

## 3. Project Limitations

- The dataset contains only 265 eligible runs.
- Only 23 runs are labelled healthy.
- Labels represent scenario membership, not independently verified final model failure.
- Unseen-scenario evaluation uses small held-out seed groups.
- Results should not be interpreted as production failure-prediction performance.

## 4. Key Lesson

Training telemetry should be evaluated using multiple signals. High validation accuracy or low validation loss alone cannot establish that a training run is healthy.
