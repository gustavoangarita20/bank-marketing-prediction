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
_To be added after running on the full dataset._
