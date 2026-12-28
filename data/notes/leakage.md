# Data leakage and validation

## leakage.definition | What data leakage means
Data leakage happens when training uses information that would not be available at prediction time. Offline scores look excellent, then performance drops in production. A result that seems too good to be true deserves a leakage check first.

## leakage.preprocessing | Split first, then fit the preprocessing
A scaler, an imputer or a feature selector learns statistics from data. If it is fitted on the full dataset before the split, the training data carries information about the test set. The correct order is: split, fit the transformation on the training part only, then apply that same fitted transformation to the validation and test parts. In cross-validation, repeat this inside each fold, which a pipeline does automatically.

## leakage.test_set | The test set is used once
Use the training set to fit parameters, the validation set to choose models and hyperparameters, and the test set for one final estimate. If you compare twenty configurations on the test set and keep the best, you have selected the one that suits this particular sample, so its score is optimistic. The test set has become a validation set. Choose with validation data or cross-validation, and open the test set at the end.

## leakage.target | Features that contain the answer
Some columns are recorded after the event we want to predict. A "date of account closure" column reveals churn, and a treatment can reveal a diagnosis. For each feature ask: would I know this value at the moment of the prediction? If not, remove it.

## leakage.time_groups | Time and groups
With temporal data, a random split trains on the future to predict the past. Use a chronological split instead. When several rows belong to the same patient or customer, keep all rows of a group on the same side of the split, otherwise the model can recognise the individual.
