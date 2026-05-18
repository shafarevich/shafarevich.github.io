import sqlite3
import csv
from datetime import datetime, timedelta
import os
import pandas as pd

# --- CONFIGURATION ---
trace_dir = r"C:\Trace"
db_name = 'trace_data.db'

# 1. INITIALIZE DATABASE
conn = sqlite3.connect(db_name)
cursor = conn.cursor()

# SCRAP OLD TABLES (Testing Mode)
cursor.execute('DROP TABLE IF EXISTS batch_code_change_table')
cursor.execute('DROP TABLE IF EXISTS transition_panel_splits')
cursor.execute('DROP TABLE IF EXISTS current_state')
cursor.execute('DROP TABLE IF EXISTS station_lookup')
cursor.execute('DROP TABLE IF EXISTS head_lookup')

# --- LOOKUP TABLES for Compression ---
cursor.execute('''
CREATE TABLE station_lookup (
    station_id   INTEGER PRIMARY KEY,
    station_name TEXT UNIQUE          -- SQLite auto-creates a B-tree index on UNIQUE
)''')

cursor.execute('''
CREATE TABLE part_lookup (
    part_id   INTEGER PRIMARY KEY,
    part_name TEXT UNIQUE             -- B-tree index: fast lookup by name AND by id
)''')

# Ledger: Stores the 'Macro' change event with compressed IDs
cursor.execute('''
CREATE TABLE batch_code_change_table (
    station_id INTEGER, 
    head_name TEXT, 
    part_number TEXT, 
    change_time TIMESTAMP, 
    batch_code INTEGER,
    FOREIGN KEY (station_id) REFERENCES station_lookup(station_id),
)''')

# Split Table: Stores 'Micro' detail ONLY for panels where a reel ran out
cursor.execute('''
CREATE TABLE transition_panel_splits (
    panel_id TEXT,
    datamatrix TEXT,
    part_number TEXT,
    batch_code INTEGER
)''')

# Current State Table: The "hash table" persisted to disk
cursor.execute('''
CREATE TABLE current_state (
    station_id INTEGER,
    head_name TEXT,
    part_number TEXT,
    batch_code INTEGER,
    last_update TIMESTAMP,
    PRIMARY KEY (station_id, head_name, part_number),
    FOREIGN KEY (station_id) REFERENCES station_lookup(station_id),
)''')

conn.commit()

# 2. LOOKUP HELPERS
station_cache = {}  # station_name -> station_id
head_cache = {}     # head_name -> head_name

def get_or_create_station_id(station_name):
    """Get station_id from cache or create new entry"""
    if station_name not in station_cache:
        cursor.execute('SELECT station_id FROM station_lookup WHERE station_name = ?', (station_name,))
        row = cursor.fetchone()
        if row:
            station_cache[station_name] = row[0]
        else:
            cursor.execute('INSERT INTO station_lookup (station_name) VALUES (?)', (station_name,))
            station_cache[station_name] = cursor.lastrowid
    return station_cache[station_name]

# 3. LOGIC HELPERS
state_cache = {}  # (station_id, head_name, part) -> batch_code

def get_time_midpoint(s_str, e_str):
    fmt = '%Y-%m-%d %H:%M:%S'
    s, e = datetime.strptime(s_str, fmt), datetime.strptime(e_str, fmt)
    return (s + (e - s) / 2).strftime(fmt)

def process_mixed_panel(p_id, stn_id, head_name, part, batches_found, t_rows, start_time):
    """
    If a part has multiple batches on one panel, we map designators to PCBs.
    Most SMT programs use the suffix (A, B, C...) to denote the PCB on the panel.
    """
    for row in t_rows:
        if row[1].strip() == part:
            designator = row[3].strip()
            # Extract PCB ID from designator suffix (e.g., R23H -> H)
            pcb_suffix = designator[-1] if designator else "Unknown"
            batch = row[6].strip()
            
            cursor.execute('INSERT INTO transition_panel_splits VALUES (?, ?, ?, ?)',
                           (p_id, f"{p_id}_{pcb_suffix}", part, batch))

def load_current_state():
    """Load current state from database into memory cache"""
    cursor.execute('SELECT station_id, head_name, part_number, batch_code FROM current_state')
    for row in cursor.fetchall():
        state_cache[(row[0], row[1], row[2])] = row[3]

def update_current_state(station_id, head_name, part, batch_code, timestamp):
    """Update both in-memory cache and database current state"""
    state_cache[(station_id, head_name, part)] = batch_code
    cursor.execute('''
        INSERT OR REPLACE INTO current_state (station_id, head_name, part_number, batch_code, last_update)
        VALUES (?, ?, ?, ?, ?)
    ''', (station_id, head_name, part, batch_code, timestamp))

# 4. PROCESSING LOOP
# Load existing state from database
load_current_state()

all_files = sorted([f.name for f in os.scandir(trace_dir) if f.name.upper().endswith('.CSV')])

for fname in all_files[:5]:
    head_name = fname.split('-')[-1].split('.')[0] if '-' in fname else "1"
    
    with open(os.path.join(trace_dir, fname), 'r', encoding='utf-8-sig', errors='ignore') as f:
        reader = list(csv.reader(f))
        
        # Parse Header
        h = [r for r in reader if r[0] == 'H'][0]
        start_dt = datetime.strptime(f"{h[8]} {h[7]}", '%m/%d/%Y %H:%M:%S').strftime('%Y-%m-%d %H:%M:%S')
        end_dt = datetime.strptime(f"{h[10]} {h[9]}", '%m/%d/%Y %H:%M:%S').strftime('%Y-%m-%d %H:%M:%S')
        p_id, stn_name = h[2].strip(), h[11].strip()

        # Get compressed IDs
        station_id = get_or_create_station_id(stn_name)

        t_records = [r for r in reader if r[0] == 'T']
        unique_parts = set(r[1].strip() for r in t_records)

        for part in unique_parts:
            # Check for multiple batches of the SAME part in THIS panel
            batches_in_panel = list(set(r[10].strip() for r in t_records if r[1].strip() == part))
            new_batch = batches_in_panel[-1] # The latest batch in this file
            
            key = (station_id, head_name, part)
            current_batch = state_cache.get(key)

            # Detect Change
            if new_batch != current_batch:
                is_mixed = len(batches_in_panel) > 1
                
                # Logical change time: Start of panel if clean, Midpoint if mixed
                logical_time = get_time_midpoint(start_dt, end_dt) if is_mixed else start_dt
                
                cursor.execute('INSERT INTO batch_code_change_table VALUES (?, ?, ?, ?, ?)',
                               (station_id, head_name, part, logical_time, new_batch))
                
                if is_mixed:
                    process_mixed_panel(p_id, station_id, head_name, part, batches_in_panel, t_records, start_dt)
                
                # Update current state in both cache and database
                update_current_state(station_id, head_name, part, new_batch, logical_time)

conn.commit()

# 5. VIEW RESULTS
print("\n--- Station Lookup Table ---")
print(pd.read_sql_query("SELECT * FROM station_lookup", conn))

print("\n--- Head Lookup Table ---")
print(pd.read_sql_query("SELECT * FROM head_lookup", conn))

print("\n--- Current State (Hash Table) ---")
df_state = pd.read_sql_query("""
    SELECT s.station_name, h.head_name, cs.part_number, cs.batch_code, cs.last_update
    FROM current_state cs
    JOIN station_lookup s ON cs.station_id = s.station_id
    ORDER BY s.station_name, h.head_name, cs.part_number
""", conn)
print(df_state)

print("\n--- Main Batch Ledger (Reel Swaps) ---")
df_ledger = pd.read_sql_query("""
    SELECT s.station_name, h.head_name, bc.part_number, bc.change_time, bc.batch_code
    FROM batch_code_change_table bc
    JOIN station_lookup s ON bc.station_id = s.station_id
    ORDER BY bc.change_time
""", conn)
print(df_ledger)

print("\n--- Split Details (Transition Panels Only) ---")
print(pd.read_sql_query("SELECT * FROM transition_panel_splits", conn))

conn.close()