import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
data = pd.read_csv("sleep_data.csv")
encoder = LabelEncoder()
data['caffeine'] = encoder.fit_transform(data['caffeine'])
data['sleep_quality'] = encoder.fit_transform(data['sleep_quality'])
X = data[['sleep_duration', 'screen_time', 'exercise_minutes', 'caffeine', 'stress']]
y = data['sleep_quality']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier()
model.fit(X_train, y_train)
print("\n--- Sleep Quality Predictor ---")
sleep_duration = float(input("Enter sleep duration (hours): "))
screen_time = int(input("Screen time before bed (minutes): "))
exercise = int(input("Exercise duration (minutes): "))
caffeine_input = input("Caffeine intake (None / Low / Moderate / High): ")
stress = int(input("Stress level (0-10): "))
caffeine_map = {"None": 0, "Low": 1, "Moderate": 2, "High": 3}
caffeine = caffeine_map.get(caffeine_input, 1)
prediction = model.predict([[sleep_duration, screen_time, exercise, caffeine, stress]])
result_map = {0: "Average", 1: "Good", 2: "Poor"}
result = result_map[prediction[0]]
print("\n🛌 Predicted Sleep Quality:", result)
print("\n💡 Suggestions:")
if result == "Poor":
    print("- Reduce screen time before bed")
    print("- Avoid caffeine in the evening")
    print("- Try light exercise or meditation")
elif result == "Average":
    print("- Improve sleep schedule consistency")
    print("- Reduce stress before bedtime")
else:
    print("- Great job! Maintain your healthy routine 😄")
