import pandas as pd
import numpy as np
import os

def load_excel_data(config):
    """Loads multi-sheet Excel, filters by year, and cleans columns."""
    settings = config["excel_settings"]
    path = os.path.join(config["paths"]["raw_dir"], "excel", settings["data_file"])
    
    print(f"🔵 [INFO] Loading Excel from: {path}")
    sheet_names = [f"{year}-{str(year + 1)[-2:]}" for year in range(settings["start_year"], settings["end_year"] + 1)]
    df_list = []

    for sheet in sheet_names:
        try:
            temp_df = pd.read_excel(path, sheet_name=sheet)
            temp_df["source_sheet"] = sheet
            df_list.append(temp_df)
        except ValueError:
            print(f"🟠 [WARN] Sheet '{sheet}' not found. Skipping.")

    df = pd.concat(df_list, ignore_index=True)
    
    # Clean columns
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('.', '', regex=False).str.replace('\n', '', regex=False)
    
    # Filter by year
    extracted_year = df["date_of_accident"].astype(str).str.extract(r'(\d{4})')[0]
    df = df[pd.to_numeric(extracted_year, errors="coerce") <= settings["end_year"]].reset_index(drop=True)
    
    # Drop redundant columns
    df = df.drop(columns=['srno', 'sno'], errors='ignore')
    return df

def impute_missing_departments(df):
    """Imputes FORS based on 'Negligence of Road user' pattern matching."""
    print("🔵 [INFO] Imputing missing departments (FORS logic)...")
    cols_with_text = ['prima_facie_cause', 'final_cause', 'brief_description', 'train_no']
    for col in cols_with_text:
        df[col] = df[col].fillna("UNKNOWN")

    for col in ['resp_deptt', 'resp_sub_deptt', 'resp_cause']:
        df[col] = df[col].astype(str).str.upper().str.strip()

    mask_fors = df["final_cause"].str.contains("Negligence of Road user", case=False, na=False)
    df.loc[mask_fors & df["resp_deptt"].isna(), "resp_deptt"] = "FORS"
    df.loc[mask_fors & df["resp_sub_deptt"].isna(), "resp_sub_deptt"] = "FORS"
    df.loc[mask_fors & df["resp_cause"].isna(), "resp_cause"] = "FORS"

    for col in ['resp_cause', 'resp_deptt', 'resp_sub_deptt']:
        df[col] = df[col].fillna("UNKNOWN")
    return df

def split_and_map_departments(df, mappings):
    """Splits sub-departments into 3 columns and applies mapping dictionary."""
    print("🔵 [INFO] Splitting and mapping sub-departments...")
    split_cols = df["resp_sub_deptt"].str.split(r"\s+AND\s+(?![^()]*\))", expand=True)
    split_cols = split_cols.reindex(columns=range(3), fill_value="NONE")
    split_cols.columns = ["sub_deptt1", "sub_deptt2", "sub_deptt3"]
    split_cols = split_cols.apply(lambda col: col.str.strip())
    
    df = pd.concat([df, split_cols], axis=1)
    sub_depts = ["sub_deptt1", "sub_deptt2", "sub_deptt3"]
    for col in sub_depts:
        df[col] = df[col].replace(mappings["sub_deptt_changes"])
        
    df["resp_sub_deptt"] = df["resp_sub_deptt"].replace(mappings["sub_deptt_changes"], regex=True)
    return df

def add_temporal_features(df):
    """Extracts date, time, year, month, day, and season."""
    print("🔵 [INFO] Adding temporal features...")
    df["date_of_accident"] = pd.to_datetime(df["date_of_accident"], format="%d/%m/%Y - %H:%M", errors='coerce')
    df.insert(1, "date", df["date_of_accident"].dt.normalize())
    df.insert(2, "time", pd.to_datetime(df["date_of_accident"].dt.strftime("%H:%M"), format="%H:%M", errors='coerce').dt.time)
    
    df['year'] = df['date_of_accident'].dt.year
    df['month'] = df['date_of_accident'].dt.month
    df['day_of_week'] = df['date_of_accident'].dt.day_name()

    def get_season(date):
        if pd.isna(date): return 'Unknown'
        month, day = date.month, date.day
        if (month == 2 and day >= 15) or month in [3, 4, 5] or (month == 6 and day < 15): return 'Summer'
        elif (month == 6 and day >= 15) or month in [7, 8, 9] or (month == 10 and day < 15): return 'Rainy'
        else: return 'Winter'

    df['season'] = df['date_of_accident'].apply(get_season)
    return df

def clean_casualties_and_severity(df):
    """Cleans K, G, S columns and calculates severity index."""
    print("🔵 [INFO] Cleaning casualties and calculating severity...")
    casualty_cols = ['k', 'g', 's']
    for col in casualty_cols:
        df[col] = df[col].astype(str).str.replace('\xa0', '', regex=False).str.strip()
        df[col] = df[col].replace({'Nil': '0', 'NIL': '0', 'nil': '0', 'None': '0', 'none': '0', '-': '0', 'nan': '0', 'NaN': '0', '': '0'})
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    df['severity_index'] = (df['k'] * 1 + df['g'] * 0.1 + df['s'] * 0.005)
    return df

def standardize_accident_types(df, mappings):
    """Standardizes accident category and type columns."""
    print("🔵 [INFO] Standardizing accident types...")
    cat_cols = ['accident_category', 'type_of_accident', 'rly', 'div']
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip().str.upper()
    df["type_of_accident"] = df["type_of_accident"].replace(mappings["accident_type_changes"])
    return df

def run_full_etl(config):
    """Master function to run the entire Excel ETL pipeline."""
    df = load_excel_data(config)
    df = impute_missing_departments(df)
    df = split_and_map_departments(df, config["mappings"])
    df = add_temporal_features(df)
    df = clean_casualties_and_severity(df)
    df = standardize_accident_types(df, config["mappings"])
    
    # Save Checkpoint using path from master config
    output_path = os.path.join(config["paths"]["processed_dir"], config["excel_settings"]["output_checkpoint"])
    df.to_pickle(output_path)
    print(f"🟢 [OK] ETL Complete! Checkpoint saved to: {output_path}")
    return df