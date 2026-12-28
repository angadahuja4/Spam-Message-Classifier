import joblib

# 1. load the two files
vectorizer = joblib.load("vectorizer.joblib")
model = joblib.load('model.joblib')

# 2. Ask the user for a msg
message = input("Type a message: ")

# 3. convert it to numbers, then predict
message_tfidf = vectorizer.transform([message]) #[messages]-> vectorizer expects a list of messages 
result = model.predict(message_tfidf) 

print("This message is:", result[0]) # result[0]-> takes the first answer out of the list.
# so u are gonna see spam instead of ['spam']



