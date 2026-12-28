import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
import joblib

df = pd.read_csv("spam.csv" , encoding = "latin-1" )
# keep two useful columns and rename them
df= df[['v1' , 'v2']]
df.columns = ['label' , 'message']

print(df.head())
print(df.shape)
#print(df.isnull().sum())
print("Duplicates:" , df.duplicated().sum())

df_clean = df.copy()
tot_count = df_clean['label'].count()
ham_count = df_clean[df_clean['label']=='ham'].count()
spam_count = df_clean[df_clean['label']=='spam'].count()
#print(ham_count)
#print(spam_count)
per_ham = (ham_count*100)/tot_count
per_spam = (spam_count*100)/tot_count
#print(per_ham)
#print(per_spam)
df_clean= df_clean.drop_duplicates()
#print(df_clean)
df_clean['length'] = df_clean['message'].str.len()
#print(df_clean['length'])
#print(df_clean.groupby('label')['length'].mean()) # mean of ham and spam 

long_messages = df_clean[df_clean["length"] > 100]
#print(long_messages.shape)
#print(long_messages['label'].value_counts())

X = df_clean['message']
y = df_clean['label']
X_train , X_test , y_train , y_test = train_test_split(X,y,test_size=0.2 , random_state =42)
#print(X_train.shape) # prints count of  messages to train a model
#print(X_test.shape) # prints count of messages to test a model


vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train) # will learn and then convert
X_test_tfidf = vectorizer.transform(X_test) # Just convert, don't learn 

#print(X_train_tfidf.shape)
#print(X_test_tfidf.shape)

model = MultinomialNB()
model.fit(X_train_tfidf , y_train)
nb_predictions = model.predict(X_test_tfidf) # naive bytes model
lr_model = LogisticRegression()
lr_model.fit(X_train_tfidf , y_train)
lr_predictions = lr_model.predict(X_test_tfidf) # logistic regression model
balanced_model = LogisticRegression(class_weight="balanced")
balanced_model.fit(X_train_tfidf , y_train)
balanced_predictions = balanced_model.predict(X_test_tfidf) # balanced logistic regression model


def show_results(name, predictions):
    print("---", name, "---")
    print(confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions))

show_results("Naive Bayes", nb_predictions)
show_results("Logistic Regression", lr_predictions)
show_results("Balanced Logistic Regression", balanced_predictions)


# F1 is one score that combines precision and recall.
# F1 = 2 × (precision × recall) ÷ (precision + recall)
# It treats precision and recall as equally important. If blocking a real message 
# is much worse for you than letting spam through, you might still prefer a model 
# with a lower F1.

missed_spam = X_test[(y_test == "spam") & (balanced_predictions == "ham")]

#for message in missed_spam:
#    print("-", message)

blocked_ham = X_test[(y_test == 'ham') & (balanced_predictions == 'spam')]

#for msg in blocked_ham :
#     print('->', msg)



# saving two files 
joblib.dump(vectorizer, "vectorizer.joblib")
joblib.dump(model, "model.joblib") 



