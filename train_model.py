import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor

# The specific file causing the binary error
INPUT_FILE = 'aiml traffic data.csv'
TARGET = 'Optimized_Green_Time_Sec'

def load_data():
    try:
        # Step 1: Try reading as Excel (Fixes the binary/gibberish error)
        print("Reading file structure...")
        data = pd.read_excel(INPUT_FILE, engine='openpyxl')
        return data
    except Exception as e:
        # Step 2: Fallback to standard CSV if it's not an Excel file
        return pd.read_csv(INPUT_FILE)

if not os.path.exists(INPUT_FILE):
    print(f"File not found: {INPUT_FILE}")
else:
    df = load_data()
    
    # Clean hidden spaces from column names to prevent KeyError
    df.columns = df.columns.str.strip()
    
    # Drop Timestamp if it exists
    if 'Timestamp' in df.columns:
        df = df.drop(columns=['Timestamp'])
    
    # One-hot encode categorical variables
    df_encoded = pd.get_dummies(df, columns=['Lane_ID', 'Weather'])
    
    # Define features and target
    X = df_encoded.drop(TARGET, axis=1)
    y = df_encoded[TARGET]
    
    # Train the model
    print("Training the AI model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Save the 'Brain' and the 'List of columns' for Streamlit
    joblib.dump(model, 'traffic_model.pkl')
    joblib.dump(X.columns.tolist(), 'model_columns.pkl')
    
    # Save dropdown options for your Streamlit UI
    joblib.dump(df['Lane_ID'].unique().tolist(), 'lanes.pkl')
    joblib.dump(df['Weather'].unique().tolist(), 'weather.pkl')
    
    print("✅ Success! You can now run: streamlit run app.py")