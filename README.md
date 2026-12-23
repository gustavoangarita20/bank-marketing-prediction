# Bank Marketing Prediction

Predicting whether a bank client will subscribe to a term deposit after a phone campaign.
Course project for CMPS 530, Machine Learning and Pattern Recognition, Bay Atlantic University.

## Approach
- Models: K-Nearest Neighbors, Logistic Regression and Naive Bayes, compared with an always-"no" baseline
- 10% stratified test set and 5-fold cross-validation on the training data
- Call `duration` is excluded because it is only known after the call ends

## Data
[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing). Download it and place `bank-full.csv` in `data/`.

## Run
```
pip install -r requirements.txt
python bank_marketing.py
```

## Results
45,211 records, of which 11.7% subscribed. Test set: 10% of the data.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV ROC-AUC |
|---|---|---|---|---|---|---|
| Baseline (always "no") | 0.883 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 |
| KNN | 0.889 | 0.604 | 0.153 | 0.244 | 0.735 | 0.736 |
| Logistic Regression | 0.754 | 0.262 | 0.611 | 0.367 | 0.765 | 0.766 |
| Naive Bayes | 0.839 | 0.353 | 0.456 | 0.398 | 0.743 | 0.742 |

![ROC curves](results/roc_curves.png)

## What the results mean
- Accuracy is misleading here: always predicting "no" already scores 88.3%.
- Logistic Regression ranks clients best (highest ROC-AUC) and finds 61% of subscribers, but only about 1 in 4 clients it flags actually subscribes.
- KNN is right more often when it predicts "yes" (60%) but finds only 15% of subscribers.
- Which model to use depends on the cost of an extra call compared with a missed subscriber.

## Data source
Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository.
https://doi.org/10.24432/C5K306 (CC BY 4.0)
