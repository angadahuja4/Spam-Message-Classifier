# Spam Message Classifier

This project checks a text message and tells you if it's spam or ham (a normal message). I built it with Python and Scikit-learn to learn how machine learning works in practice.

## Dataset

I used the [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) from Kaggle. After removing duplicates, I had 5,169 messages, and about 13% of them were spam. These are SMS texts, not emails.

## How It Works

1. **Clean the data:** I kept only the label and message columns and removed duplicate messages.
2. **Split it:** The model learns from 80% of the messages. I kept the other 20% hidden to check if it really learned or just memorised.
3. **Turn text into numbers:** Models only understand numbers, so I used TF-IDF. It gives rare words a higher score than common ones like "to".
4. **Train:** I tried three models: Naive Bayes, Logistic Regression and Balanced Logistic Regression.
5. **Compare:** I looked at accuracy, precision, recall and F1, because accuracy alone can hide a lot of missed spam.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 0.956 | 1.00 | 0.68 | 0.81 |
| Logistic Regression | 0.968 | 0.97 | 0.79 | 0.87 |
| Balanced Logistic Regression | 0.980 | 0.91 | 0.95 | 0.93 |

Precision, recall and F1 are for the spam class.

## Why I Chose Naive Bayes

The balanced model has the best F1 score, but it blocked 14 real messages in testing. Naive Bayes blocked none. I would rather see some extra spam than miss an important message.

The downside is that Naive Bayes missed 46 of the 145 spam messages.

## Where It Goes Wrong

I also tested the models on messages I wrote myself:

- Naive Bayes missed "Tap the link to get free money", which is clearly spam.
- The balanced model marked "Are you free to call now?" as spam, even though it's a normal message.
- The balanced model missed an OTP scam. The words "otp" and "lakh" were not in the training data, so it had never seen them.

## How to Run

1. Download `spam.csv` from the Kaggle link above and put it in this folder.
2. Install the libraries:

   pip install -r requirements.txt

3. Train and save the model:

   python spam_classifier.py

4. Check your own message:

   python predict.py

## What I Want to Improve

- Catch more spam without blocking real messages.
- Train on more data, especially recent Indian messages with OTP and UPI scams.