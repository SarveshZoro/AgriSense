import pandas as pd
import pickle
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv('tn_agri_4years.csv')

encoders = {}
for col in ['District', 'Soil_Type', 'Crop_Type']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

with open('tn_encoder.pkl', 'wb') as f:
    pickle.dump(encoders, f)

X = df.drop('Water_Required', axis=1)
y = df['Water_Required']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

with open('tn_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Training Tamil Nadu Deep Neural Network... ⏳")
dnn = MLPRegressor(hidden_layer_sizes=(256, 128, 64, 32), activation='relu', solver='adam', max_iter=2000, random_state=42)
dnn.fit(X_train_scaled, y_train)

preds = dnn.predict(X_test_scaled)
print(f"DL Model MSE: {mean_squared_error(y_test, preds):.2f} | R2: {r2_score(y_test, preds):.2f}")

with open('tn_dl_model.pkl', 'wb') as f:
    pickle.dump(dnn, f)