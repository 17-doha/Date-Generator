import os
import torch
import joblib
import pandas as pd
import numpy as np
import calendar
from sklearn.preprocessing import MinMaxScaler
from feature_engine.creation import CyclicalFeatures

import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Import model architectures
from diffusion import DiscreteScoreNetwork, MASK_TOKEN, SEQ_LEN, VOCAB_SIZE, T_MAX
from date_predictor import AutoregressiveDatePredictor
from cgan import Generator
from cvae import CVAE

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

def check_conditions(date, row):
    if date is None: return False, False, False, False
    
    expected_day = int(row[0])
    expected_month = int(row[1])
    expected_leap = bool(row[2])
    expected_decade = int(row[3])
    
    day_ok = (date.weekday() + 1) == expected_day
    month_ok = date.month == expected_month
    leap_ok = int(calendar.isleap(date.year)) == expected_leap
    
    if expected_decade > 1000: decade_ok = date.year == expected_decade
    else: decade_ok = (date.year // 10) == expected_decade
        
    return day_ok, month_ok, leap_ok, decade_ok

def tokens_to_date(tokens):
    # tokens: [m1, m2, y1, y2, y3, y4, d1, d2]
    try:
        m = tokens[0]*10 + tokens[1]
        y = tokens[2]*1000 + tokens[3]*100 + tokens[4]*10 + tokens[5]
        d = tokens[6]*10 + tokens[7]
        return pd.Timestamp(year=y, month=m, day=d)
    except:
        return None

def evaluate_model(model_name: str):
    model_name = model_name.lower().strip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Evaluating '{model_name}' on device: {device}\n" + "-"*40)
    
    try:
        X_test = torch.load(os.path.join(DATA_DIR, 'test', 'X.pt'), weights_only=True).to(device)
        raw_test = torch.load(os.path.join(DATA_DIR, 'test', 'raw.pt'), weights_only=True).numpy()
    except FileNotFoundError:
        print("Data files missing. Please run data_processing.py first.")
        return

    n_samples = len(X_test)
    model_path = os.path.join(BASE_DIR, 'models', f'{model_name}.pth')
    
    if not os.path.exists(model_path):
        print(f"Error: Could not find model weights at {model_path}")
        return

    day_hits = month_hits = leap_hits = decade_hits = all_hits = 0

    def update_hits(date, row):
        nonlocal day_hits, month_hits, leap_hits, decade_hits, all_hits
        day_ok, month_ok, leap_ok, decade_ok = check_conditions(date, row)
        if day_ok: day_hits += 1
        if month_ok: month_hits += 1
        if leap_ok: leap_hits += 1
        if decade_ok: decade_hits += 1
        if day_ok and month_ok and leap_ok and decade_ok: all_hits += 1

    if model_name == "date_predictor":
        model = AutoregressiveDatePredictor(cond_dim=X_test.shape[1]).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        with torch.no_grad():
            tokens = model(X_test).cpu().numpy() # RNN returns (B, 8) directly
        for i, val in enumerate(tokens):
            update_hits(tokens_to_date(val), raw_test[i])

    elif model_name == "cgan":
        generator = Generator(noise_dim=100, condition_dim=X_test.shape[1], output_dim=80).to(device)
        generator.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        generator.eval()
        noise = torch.randn(n_samples, 100).to(device)
        with torch.no_grad():
            preds = generator(noise, X_test) # (B, 80)
            tokens = preds.view(-1, 8, 10).argmax(dim=-1).cpu().numpy()
        for i, val in enumerate(tokens):
            update_hits(tokens_to_date(val), raw_test[i])

    elif model_name == "cvae":
        cvae = CVAE(cond_dim=X_test.shape[1]).to(device)
        cvae.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        cvae.eval()
        z = torch.randn(n_samples, 32).to(device)
        with torch.no_grad():
            tokens = cvae.decoder(z, X_test).cpu().numpy() # RNN returns (B, 8) directly
        for i, val in enumerate(tokens):
            update_hits(tokens_to_date(val), raw_test[i])

    elif model_name == "diffusion":
        model = DiscreteScoreNetwork(cond_dim=X_test.shape[1]).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()

        guidance_scale = 3.0
        n_steps        = 500
        uncond_cond    = torch.zeros_like(X_test)

        # Start fully masked — the "base distribution" of the absorbing process
        x_t = torch.full((n_samples, SEQ_LEN), MASK_TOKEN, dtype=torch.long, device=device)

        # Reverse CTMC: run time backwards from T_MAX → 0
        timesteps = torch.linspace(T_MAX, 1e-3, n_steps + 1, device=device)

        with torch.no_grad():
            for i in range(n_steps):
                t_curr = timesteps[i]
                t_next = timesteps[i + 1]
                dt     = (t_curr - t_next).item()      # positive step size

            t_batch = t_curr.expand(n_samples)

            # Classifier-Free Guidance on concrete scores
            s_cond   = model(x_t, t_batch, X_test)         # (B, L, V)
            s_uncond = model(x_t, t_batch, uncond_cond)    # (B, L, V)
            scores   = (s_uncond + guidance_scale * (s_cond - s_uncond)).clamp(min=0)

            new_x_t = x_t.clone()
            for k in range(SEQ_LEN):
                masked_k = (x_t[:, k] == MASK_TOKEN)
                if not masked_k.any():
                    continue

                # Reverse rate from MASK → token y (lecture slide 36):
                #   Q̄_t(y, MASK) = s_θ(MASK, t)_y * Q_fwd(MASK→y)
                # For absorbing: Q_fwd(MASK, y) = 1  (rate token y transitions to MASK)
                # So: p(unmask to y in dt) = s_θ(MASK, t)_y * dt
                s_k         = scores[masked_k, k, :MASK_TOKEN]   # (n, 10) original tokens only
                unmask_prob = (s_k * dt).clamp(0, 1)             # (n, 10)
                stay_prob   = (1 - unmask_prob.sum(dim=-1, keepdim=True)).clamp(min=1e-8)

                all_probs = torch.cat([unmask_prob, stay_prob], dim=-1)  # (n, 11)
                all_probs = all_probs / all_probs.sum(dim=-1, keepdim=True)

                sampled = torch.multinomial(all_probs, 1).squeeze(-1)   # (n,)
                new_x_t[masked_k, k] = sampled

            x_t = new_x_t

        # Final pass: resolve any residual masks via argmax
        still_masked = (x_t == MASK_TOKEN).any(dim=-1)
        if still_masked.any():
            t_zero  = torch.full((n_samples,), 1e-3, device=device)
            s_final = model(x_t, t_zero, X_test)
            for k in range(SEQ_LEN):
                rem = (x_t[:, k] == MASK_TOKEN)
                if rem.any():
                    x_t[rem, k] = s_final[rem, k, :MASK_TOKEN].argmax(dim=-1)

            tokens = x_t.cpu().numpy()   # (B, 8) integers ∈ {0…9}, NO UNSCALING NEEDED
            for i, val in enumerate(tokens):
                update_hits(tokens_to_date(val), raw_test[i])
    else:
        print(f"Invalid model name: '{model_name}'")
        return

    print("=============================================")
    print("   CONDITION-BASED VALIDATION RESULTS")
    print("=============================================")
    print(f"  Day    accuracy: {day_hits:6d} / {n_samples}  ({(day_hits/n_samples)*100:6.2f}%)")
    print(f"  Month  accuracy: {month_hits:6d} / {n_samples}  ({(month_hits/n_samples)*100:6.2f}%)")
    print(f"  Leap   accuracy: {leap_hits:6d} / {n_samples}  ({(leap_hits/n_samples)*100:6.2f}%)")
    print(f"  Decade accuracy: {decade_hits:6d} / {n_samples}  ({(decade_hits/n_samples)*100:6.2f}%)")
    print("---------------------------------------------")
    print(f"  ALL conditions : {all_hits:6d} / {n_samples}  ({(all_hits/n_samples)*100:6.2f}%)")
    print("=============================================")
    return (all_hits / n_samples) * 100

def generate_predictions(model_name: str, input_file_path: str, output_file_path: str = None):
    model_name = model_name.lower().strip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if output_file_path is None:
        base, ext = os.path.splitext(input_file_path)
        output_file_path = f"{base}_predictions{ext}"
        
    print(f"\nGenerating predictions using '{model_name}' for {os.path.basename(input_file_path)}")
    
    with open(input_file_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
        
    parsed_data = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 4:
            day = parts[0].replace('[', '').replace(']', '').upper()
            month = parts[1].replace('[', '').replace(']', '').upper()
            leap = parts[2].replace('[', '').replace(']', '').upper()
            decade = parts[3].replace('[', '').replace(']', '')
            parsed_data.append([day, month, leap, decade])
            
    df = pd.DataFrame(parsed_data, columns=['Day', 'Month', 'Leap', 'Decade'])
    
    day_map = {'MON':1,'TUE':2,'WED':3,'THU':4,'FRI':5,'SAT':6,'SUN':7}
    month_map = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,
                 'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
                 
    df['Day_num'] = df['Day'].map(day_map)
    df['Month_num'] = df['Month'].map(month_map)
    df['Leap_num'] = df['Leap'].map({'TRUE':1, 'FALSE':0})
    df['Decade_num'] = pd.to_numeric(df['Decade'])
    
    df_cyc = df[['Day_num','Month_num','Leap_num','Decade_num']].copy()
    df_cyc.columns = ['Day', 'Month', 'Leap', 'Decade']
    
    cyclical = CyclicalFeatures(variables=['Day','Month'], max_values={'Day':7,'Month':12})
    df_cyc = cyclical.fit_transform(df_cyc)
    
    decade_scaler = joblib.load(os.path.join(DATA_DIR, 'scalers.pkl'))['decade']
    df_cyc['Decade'] = decade_scaler.transform(df_cyc[['Decade']])
    
    X_input = torch.tensor(df_cyc.values.astype(np.float32)).to(device)
    model_path = os.path.join(BASE_DIR, 'models', f'{model_name}.pth')
    n_samples = len(X_input)
    dates = []
    
    if model_name == "date_predictor":
        model = AutoregressiveDatePredictor(cond_dim=X_input.shape[1]).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        with torch.no_grad():
            tokens = model(X_input).cpu().numpy()
        for val in tokens:
            d = tokens_to_date(val)
            dates.append(d.strftime('%d-%m-%Y') if d else "01-01-2000")

    elif model_name == "cgan":
        generator = Generator(noise_dim=100, condition_dim=X_input.shape[1], output_dim=80).to(device)
        generator.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        generator.eval()
        noise = torch.randn(n_samples, 100).to(device)
        with torch.no_grad():
            preds = generator(noise, X_input).view(-1, 8, 10).argmax(dim=-1).cpu().numpy()
        for val in preds:
            d = tokens_to_date(val)
            dates.append(d.strftime('%d-%m-%Y') if d else "01-01-2000")

    elif model_name == "cvae":
        cvae = CVAE(cond_dim=X_input.shape[1]).to(device)
        cvae.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        cvae.eval()
        z = torch.randn(n_samples, 32).to(device)
        with torch.no_grad():
            tokens = cvae.decoder(z, X_input).cpu().numpy()
        for val in tokens:
            d = tokens_to_date(val)
            dates.append(d.strftime('%d-%m-%Y') if d else "01-01-2000")

    elif model_name == "diffusion":
        model = DiscreteScoreNetwork(cond_dim=X_input.shape[1]).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()

        guidance_scale = 3.0
        n_steps        = 500
        uncond_cond    = torch.zeros_like(X_input)

        # Start fully masked — the "base distribution" of the absorbing process
        x_t = torch.full((n_samples, SEQ_LEN), MASK_TOKEN, dtype=torch.long, device=device)

        # Reverse CTMC: run time backwards from T_MAX → 0
        timesteps = torch.linspace(T_MAX, 1e-3, n_steps + 1, device=device)

        with torch.no_grad():
            for i in range(n_steps):
                t_curr = timesteps[i]
                t_next = timesteps[i + 1]
                dt     = (t_curr - t_next).item()      # positive step size

                t_batch = t_curr.expand(n_samples)

                # Classifier-Free Guidance on concrete scores
                s_cond   = model(x_t, t_batch, X_input)         # (B, L, V)
                s_uncond = model(x_t, t_batch, uncond_cond)    # (B, L, V)
                scores   = (s_uncond + guidance_scale * (s_cond - s_uncond)).clamp(min=0)

                new_x_t = x_t.clone()
                for k in range(SEQ_LEN):
                    masked_k = (x_t[:, k] == MASK_TOKEN)
                    if not masked_k.any():
                        continue

                    s_k         = scores[masked_k, k, :MASK_TOKEN]   # (n, 10) original tokens only
                    unmask_prob = (s_k * dt).clamp(0, 1)             # (n, 10)
                    stay_prob   = (1 - unmask_prob.sum(dim=-1, keepdim=True)).clamp(min=1e-8)

                    all_probs = torch.cat([unmask_prob, stay_prob], dim=-1)  # (n, 11)
                    all_probs = all_probs / all_probs.sum(dim=-1, keepdim=True)

                    sampled = torch.multinomial(all_probs, 1).squeeze(-1)   # (n,)
                    new_x_t[masked_k, k] = sampled

                x_t = new_x_t

            # Final pass: resolve any residual masks via argmax
            still_masked = (x_t == MASK_TOKEN).any(dim=-1)
            if still_masked.any():
                t_zero  = torch.full((n_samples,), 1e-3, device=device)
                s_final = model(x_t, t_zero, X_input)
                for k in range(SEQ_LEN):
                    rem = (x_t[:, k] == MASK_TOKEN)
                    if rem.any():
                        x_t[rem, k] = s_final[rem, k, :MASK_TOKEN].argmax(dim=-1)

            tokens = x_t.cpu().numpy()   # (B, 8) integers ∈ {0…9}, NO UNSCALING NEEDED
            
        for val in tokens:
            d = tokens_to_date(val)
            dates.append(d.strftime('%d-%m-%Y') if d else "01-01-2000")
                
    with open(output_file_path, 'w') as f:
        for i, line in enumerate(lines):
            f.write(f"{line} {dates[i]}\n")
            
    print(f"Saved predictions to {output_file_path}")
    return output_file_path

def evaluate_predictions_file(predictions_file_path: str):
    print(f"\nEvaluating predictions in {os.path.basename(predictions_file_path)}")
    with open(predictions_file_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
        
    day_map = {'MON':1,'TUE':2,'WED':3,'THU':4,'FRI':5,'SAT':6,'SUN':7}
    month_map = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,
                 'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
                 
    day_hits = month_hits = leap_hits = decade_hits = all_hits = 0
    n_samples = len(lines)
    
    for line in lines:
        parts = line.split()
        if len(parts) >= 5:
            day_str = parts[0].replace('[', '').replace(']', '').upper()
            month_str = parts[1].replace('[', '').replace(']', '').upper()
            leap_str = parts[2].replace('[', '').replace(']', '').upper()
            decade_str = parts[3].replace('[', '').replace(']', '')
            date_str = parts[4]
            
            day_num = day_map.get(day_str, 1)
            month_num = month_map.get(month_str, 1)
            leap_num = 1 if leap_str == 'TRUE' else 0
            decade_num = int(decade_str)
            
            row = [day_num, month_num, leap_num, decade_num]
            
            if date_str == "01-01-2000":
                d = None
            else:
                d = pd.to_datetime(date_str, format='%d-%m-%Y', errors='coerce')
                if pd.isnull(d): d = None
                
            day_ok, month_ok, leap_ok, decade_ok = check_conditions(d, row)
            if day_ok: day_hits += 1
            if month_ok: month_hits += 1
            if leap_ok: leap_hits += 1
            if decade_ok: decade_hits += 1
            if day_ok and month_ok and leap_ok and decade_ok: all_hits += 1

    print("=============================================")
    print(f"   FILE PREDICTIONS ACCURACY")
    print("=============================================")
    if n_samples > 0:
        print(f"  Day    accuracy: {day_hits:6d} / {n_samples}  ({(day_hits/n_samples)*100:6.2f}%)")
        print(f"  Month  accuracy: {month_hits:6d} / {n_samples}  ({(month_hits/n_samples)*100:6.2f}%)")
        print(f"  Leap   accuracy: {leap_hits:6d} / {n_samples}  ({(leap_hits/n_samples)*100:6.2f}%)")
        print(f"  Decade accuracy: {decade_hits:6d} / {n_samples}  ({(decade_hits/n_samples)*100:6.2f}%)")
        print("---------------------------------------------")
        print(f"  ALL conditions : {all_hits:6d} / {n_samples}  ({(all_hits/n_samples)*100:6.2f}%)")
    else:
        print("  No samples found in file.")
    print("=============================================")
    return (all_hits / n_samples) * 100 if n_samples > 0 else 0.0

if __name__ == "__main__":
    evaluate_model("date_predictor")