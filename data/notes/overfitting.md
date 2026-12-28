# Overfitting and regularisation

## overfitting.definition | What overfitting means
A model overfits when it learns details of the training sample that do not hold for new data. The symptom is a gap: a low training error with a clearly higher validation error. Underfitting is the opposite situation, where both errors are high because the model is too simple or not trained enough.

## overfitting.train_score | Why the training score is not evidence
A training score measures how well the model reproduces examples it has already seen. A deep decision tree can reach 100% on its training set by memorising it. Only data kept out of training estimates future performance, so judge a model on its validation or test score and read the training score next to it to diagnose the gap. Example: 99% in training and 71% in validation signals overfitting, not a 99% model.

## overfitting.regularisation | What regularisation does
Regularisation limits the freedom of a model. L2 adds a penalty on large squared weights and shrinks them towards zero; L1 penalises absolute values and can set some weights exactly to zero. A stronger penalty gives a simpler model with more bias and less variance. It therefore helps against overfitting. If the model underfits, a stronger penalty makes things worse: reduce the penalty instead.

## overfitting.bias_variance | Bias and variance
Bias is the error caused by assumptions that are too simple. Variance is the error caused by sensitivity to the particular training sample. Making a model more flexible typically lowers bias and raises variance. We look for the level of complexity with the lowest validation error, not the lowest training error.

## overfitting.remedies | Remedies
Against overfitting: collect more data, simplify the model, strengthen regularisation, use dropout, stop training early when the validation error stops improving, or augment the data. Against underfitting: use a richer model, add informative features, train longer or weaken regularisation. Diagnose first, because the two lists point in opposite directions.
