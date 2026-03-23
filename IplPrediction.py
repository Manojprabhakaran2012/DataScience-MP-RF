import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report



matches = pd.read_csv(r"D:\matches\matches.csv")
deliveries = pd.read_csv(r"D:\matches\deliveries.csv")

print("Matches Dataset Shape:", matches.shape)
print("Deliveries Dataset Shape:", deliveries.shape)

print(matches.head())
print(deliveries.head())



matches = matches.fillna("Unknown")


matches.replace("Delhi Daredevils", "Delhi Capitals", inplace=True)
matches.replace("Deccan Chargers", "Sunrisers Hyderabad", inplace=True)



data = matches[['team1','team2','toss_winner','toss_decision','venue','winner']].copy()

print(data.head())



le = LabelEncoder()

for col in data.columns:
    data[col] = le.fit_transform(data[col])



plt.figure(figsize=(10,6))
sns.countplot(y=matches['winner'])
plt.title("Matches Won by Teams")
plt.show()

plt.figure()
sns.countplot(x=matches['toss_decision'])
plt.title("Toss Decision")
plt.show()

plt.figure(figsize=(10,6))
sns.countplot(x=matches['season'])
plt.xticks(rotation=90)
plt.title("Matches per Season")
plt.show()



X = data.drop('winner', axis=1)
y = data['winner']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = RandomForestClassifier(n_estimators=300)

model.fit(X_train, y_train)



y_pred = model.predict(X_test)

print("Sample Predictions:", y_pred[:10])



accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))



sample = pd.DataFrame([[3,5,3,1,10]],
columns=['team1','team2','toss_winner','toss_decision','venue'])

prediction = model.predict(sample)

print("Predicted Winner Team Code:", prediction)



import joblib

joblib.dump(model,"ipl_prediction_model.pkl")

print("Model saved successfully")