# Classification metrics

## metrics.confusion_matrix | The four outcomes
Every prediction of a binary classifier falls in one of four boxes. True positives (TP) are positives we flagged, false positives (FP) are negatives we flagged by mistake, false negatives (FN) are positives we missed, and true negatives (TN) are negatives we left alone. Write the four counts down before computing any metric: most mistakes come from picking the wrong boxes.

## metrics.precision_recall | Precision and recall
Precision answers "when the model raises an alert, how often is it right?". It is TP / (TP + FP), so its denominator is everything the model flagged. Recall answers "of all the real positives, how many did the model find?". It is TP / (TP + FN), so its denominator is everything that was really positive. A memory aid: precision looks at the predictions, recall looks at reality. Example: a filter flags 10 emails, 8 are spam, and 12 spam emails existed. Precision is 8/10 and recall is 8/12.

## metrics.accuracy_imbalance | Accuracy on imbalanced data
Accuracy counts all correct predictions, so the majority class dominates it. If 1% of transactions are fraudulent, a model that always answers "not fraud" reaches 99% accuracy and finds no fraud at all. On imbalanced data, compare with that trivial baseline and report precision, recall, F1 or the precision-recall curve for the rare class.

## metrics.threshold | Moving the decision threshold
A classifier usually outputs a score, and a threshold turns it into a decision. Raising the threshold makes the model more demanding: it flags fewer cases, so recall can only fall or stay equal, while precision usually rises. The right threshold depends on the cost of each error. Missing a disease is often worse than a false alarm, which favours recall. Blocking a legitimate payment annoys a customer, which favours precision.

## metrics.f1 | F1 score
F1 is the harmonic mean of precision and recall: 2PR / (P + R). The harmonic mean stays close to the smaller value, so a model cannot hide a very poor recall behind an excellent precision. F1 weights both errors equally. When one error costs more, use F-beta or optimise the cost directly.
