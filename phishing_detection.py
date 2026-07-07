from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Congratulations! You won a prize. Click here.",
    "Update your bank account immediately.",
    "Meeting at 10 AM tomorrow.",
    "Project submission is due today.",
    "Claim your free gift now!",
    "Team meeting has been rescheduled."
]

labels = [
    "Phishing",
    "Phishing",
    "Safe",
    "Safe",
    "Phishing",
    "Safe"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

test_email = input("Enter an email message: ")

test = vectorizer.transform([test_email])
prediction = model.predict(test)

print("\nPrediction:", prediction
