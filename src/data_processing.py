import os
import pandas as pd
import numpy as np
import torch
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from feature_engine.creation import CyclicalFeatures
import calendar

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

def process_data():
    file_path = os.path.join(DATA_DIR, 'raw', 'data.txt')
    df = pd.read_csv(file_path, sep=r'\s+', names=["Day", "Month", "Leap", "Decade", "Date"], header=0)
    
    # 1. Clean Text and Brackets
    for col in ['Day', 'Month', 'Leap', 'Decade']:
        df[col] = df[col].astype(str).str.replace('[', '', regex=False).str.replace(']', '', regex=False).str.upper()
        
    day_map = {'MON':1,'TUE':2,'WED':3,'THU':4,'FRI':5,'SAT':6,'SUN':7}
    month_map = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,
                 'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
                 
    df['Day'] = df['Day'].map(day_map)
    df['Month'] = df['Month'].map(month_map)
    df = df.dropna(subset=['Day', 'Month'])
    df['Leap'] = df['Leap'].map({'TRUE':1, 'FALSE':0})
    df['Decade'] = pd.to_numeric(df['Decade'])
    
    raw_conditions = df[['Day', 'Month', 'Leap', 'Decade']].values.astype(np.float32)
    
    # 2. Cyclical Encoding for Condition Matrix (X)
    df_cyc = df[['Day','Month','Leap','Decade']].copy()
    cyclical = CyclicalFeatures(variables=['Day','Month'], max_values={'Day':7,'Month':12})
    df_cyc = cyclical.fit_transform(df_cyc)
    
    decade_scaler = MinMaxScaler()
    df_cyc['Decade'] = decade_scaler.fit_transform(df_cyc[['Decade']])
    X = df_cyc.values.astype(np.float32)
    
    # 3. Form Discrete Token Targets (y)
    def tokenize_date_stochastic(date_str):
        d, m, y = date_str.split('-')
        d, m, y = d.zfill(2), m.zfill(2), y.zfill(4)
        return [int(m[0]), int(m[1]), int(y[0]), int(y[1]), int(y[2]), int(y[3]), int(d[0]), int(d[1])]
        
    tokens_stochastic = df['Date'].apply(tokenize_date_stochastic).tolist()
    y_tokens_stoc = np.array(tokens_stochastic, dtype=np.int64) 
    
    # Version B: New (Deterministic) for RNN only
    def get_deterministic_tokens(row):
        day_num, month_num, is_leap, decade = int(row[0]), int(row[1]), bool(row[2]), int(row[3])
        year = decade if decade >= 1000 else decade * 10
        while calendar.isleap(year) != is_leap: year += 1
            
        target_weekday = day_num - 1 
        cal = calendar.monthcalendar(year, month_num)
        target_day = cal[0][target_weekday]
        if target_day == 0: target_day = cal[1][target_weekday]
            
        d, m, y = str(target_day).zfill(2), str(month_num).zfill(2), str(year).zfill(4)
        return [int(m[0]), int(m[1]), int(y[0]), int(y[1]), int(y[2]), int(y[3]), int(d[0]), int(d[1])]
        
    tokens_deterministic = [get_deterministic_tokens(row) for row in raw_conditions]
    y_tokens_det = np.array(tokens_deterministic, dtype=np.int64) 

    # 4. Train/Test Split (Now we split both target arrays)
    (X_tr, X_te, 
     y_stoc_tr, y_stoc_te, 
     y_det_tr, y_det_te, 
     raw_tr, raw_te) = train_test_split(
        X, y_tokens_stoc, y_tokens_det, raw_conditions, test_size=0.2, random_state=42
    )
    
    # 5. Save to directory
    os.makedirs(os.path.join(DATA_DIR, 'train'), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, 'test'), exist_ok=True)
    
    torch.save(torch.tensor(X_tr), os.path.join(DATA_DIR, 'train', 'X.pt'))
    torch.save(torch.tensor(raw_tr), os.path.join(DATA_DIR, 'train', 'raw.pt'))
    # Save the two different training targets
    torch.save(torch.tensor(y_stoc_tr), os.path.join(DATA_DIR, 'train', 'y_tokens.pt'))      # For GAN/VAE/Diffusion
    torch.save(torch.tensor(y_det_tr), os.path.join(DATA_DIR, 'train', 'y_tokens_rnn.pt'))   # For RNN

    torch.save(torch.tensor(X_te), os.path.join(DATA_DIR, 'test', 'X.pt'))
    torch.save(torch.tensor(raw_te), os.path.join(DATA_DIR, 'test', 'raw.pt'))
    # Save the two different testing targets
    torch.save(torch.tensor(y_stoc_te), os.path.join(DATA_DIR, 'test', 'y_tokens.pt'))      
    torch.save(torch.tensor(y_det_te), os.path.join(DATA_DIR, 'test', 'y_tokens_rnn.pt'))   

    # We only need to save the decade scaler now
    joblib.dump({'decade': decade_scaler}, os.path.join(DATA_DIR, 'scalers.pkl'))
    print("Data tokenized and saved successfully.")

if __name__ == "__main__":
    process_data()