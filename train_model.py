import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# ── Dataset ──────────────────────────────────────────────
data = {
    'text': [
        # Spam
        "Congratulations! You won a free iPhone. Click here to claim now!",
        "URGENT: Your bank account has been compromised. Verify immediately.",
        "Get rich quick! Make $5000 from home with no effort.",
        "You have been selected for a cash prize of $10,000. Reply now.",
        "FREE entry to win tickets. Text WIN to 87121 now.",
        "Cheap medications online. No prescription needed. Order today!",
        "You are a winner of our weekly lottery. Claim your prize.",
        "Act now! Limited time offer. Buy one get three free!!!",
        "Earn money fast working from home. No experience needed.",
        "Your account will be suspended. Click link to verify.",
        "Hot singles in your area are waiting for you.",
        "We have tried to contact you regarding your loan application.",
        "Win a brand new car! Just answer this simple survey.",
        "ALERT: Suspicious login detected. Confirm your password now.",
        "Exclusive deal just for you! 90% off luxury watches.",
        "Claim your free gift card now. Limited stock available!",
        "You owe taxes. Pay immediately to avoid legal action.",
        "Double your investment in just 7 days. Guaranteed returns!",
        "Meet beautiful girls online tonight. Join free.",
        "Your parcel could not be delivered. Click to reschedule.",
        "Lose 10kg in 10 days with this one weird trick.",
        "Congratulations winner! Collect your Amazon voucher today.",
        "Make money online from home today. Thousands already earning.",
        "FINAL NOTICE: Your subscription expires. Renew now to avoid charges.",
        "Crypto investment opportunity. 500% profit guaranteed.",

        # Not Spam
        "Hey, are we still meeting for lunch tomorrow?",
        "Please find attached the project report for your review.",
        "Mom, I will be home by 7pm today.",
        "The assignment is due on Friday. Don't forget.",
        "Can you send me the notes from today's lecture?",
        "Happy birthday! Hope you have a wonderful day.",
        "The meeting has been rescheduled to 3pm on Thursday.",
        "Your order has been shipped and will arrive in 2 days.",
        "I wanted to follow up on our conversation from last week.",
        "Let me know when you are free to discuss the project.",
        "Great work on the presentation today. Really impressed.",
        "Please review the attached document and share your feedback.",
        "I have submitted my assignment. Can you confirm receipt?",
        "The library books are due for return this Saturday.",
        "Dinner at my place this weekend. Are you coming?",
        "Your appointment is confirmed for Monday at 10am.",
        "Thanks for your help yesterday. Really appreciated it.",
        "Can we reschedule our call to tomorrow morning?",
        "Just checking in to see how you are doing.",
        "The results for semester exams will be out next week.",
        "I loved the movie you recommended. It was amazing.",
        "Please bring your ID card to the exam hall.",
        "We are planning a trip to Pune next month. Join us?",
        "Your GitHub pull request has been merged successfully.",
        "Good luck with your interview today. You will do great.",
    ],
    'label': [1]*25 + [0]*25  # 1 = spam, 0 = not spam
}

df = pd.DataFrame(data)

# ── Train ─────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ── Accuracy ──────────────────────────────────────────────
predictions = model.predict(X_test_vec)
acc = accuracy_score(y_test, predictions)
print(f"✅ Model trained successfully!")
print(f"📊 Accuracy: {acc*100:.1f}%")

# ── Save ──────────────────────────────────────────────────
os.makedirs('model', exist_ok=True)
joblib.dump(model,      'model/spam_model.pkl')
joblib.dump(vectorizer, 'model/vectorizer.pkl')
print("💾 Model saved to /model folder")
