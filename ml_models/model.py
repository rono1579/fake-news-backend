import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.utils import shuffle
import joblib
import os

# 1. Load your dataset
df_fake = pd.read_csv("../dataset/fake.csv")
df_true = pd.read_csv("../dataset/true.csv")
# df_true["label"] = df_true["text"]

print(df_true)
# print(df_fake)

df = pd.concat([df_fake, df_true], axis=0)
##shuffling 
df = shuffle(df).reset_index(drop=True)

#cleaning
df = df.dropna()

df = df.drop(["subject", "date"], axis=1, inplace=False)

df = df.head(3000)

# 2. Split data
x_train, x_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

# 3. Vectorize text
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
tfidf_train = vectorizer.fit_transform(x_train)
tfidf_test = vectorizer.transform(x_test)

# 4. Train model
model = PassiveAggressiveClassifier(max_iter=50)
model = model.fit(tfidf_train, y_train)

#Save model and vectorizer
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print(f"Model and vectorizer saved successfully in {os.getcwd()}")
