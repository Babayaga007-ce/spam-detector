import pandas as pd
import re
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

# Step 1 - Load dataset
df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])
print("Dataset loaded! Shape:", df.shape)

# Step 2 - Preprocess text
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()                               # lowercase
    text = re.sub(r'[^a-z\s]', '', text)             # remove punctuation/numbers
    tokens = text.split()                              # split into words
    tokens = [w for w in tokens if w not in stop_words]  # remove stopwords
    return ' '.join(tokens)

df['clean_message'] = df['message'].apply(preprocess)

# See the difference before and after cleaning
print("\nBefore cleaning:")
print(df['message'][2])

print("\nAfter cleaning:")
print(df['clean_message'][2])
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Step 3 - Convert text to numbers using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_message'])
y = df['label']

print("\nFeature matrix shape:", X.shape)

# Step 4 - Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples: ", X_test.shape[0])
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Step 5 - Train models
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

print("\nBoth models trained successfully!")

# Step 6 - Evaluate both models
def evaluate(name, model):
    preds = model.predict(X_test)
    print(f"\n--- {name} ---")
    print(f"Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"Precision: {precision_score(y_test, preds, pos_label='spam'):.4f}")
    print(f"Recall   : {recall_score(y_test, preds, pos_label='spam'):.4f}")
    print(f"F1 Score : {f1_score(y_test, preds, pos_label='spam'):.4f}")

evaluate("Naive Bayes", nb_model)
evaluate("Logistic Regression", lr_model)

# Step 7 - Test on custom messages
def predict(text):
    clean = preprocess(text)
    features = vectorizer.transform([clean])
    result = nb_model.predict(features)[0]
    print(f"\nMessage: {text}")
    print(f"Prediction: {result.upper()}")

predict("Congratulations! You won a FREE iPhone. Click now to claim!")
predict("Hey, are we still meeting for lunch tomorrow?")
predict("URGENT! Your account has been compromised. Call now!")
predict("Can you pick up some groceries on your way home?")