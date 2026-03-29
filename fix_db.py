import sqlite3

conn = sqlite3.connect("users.db")
c = conn.cursor()

# Add missing columns if they don't exist
columns_to_add = {
    "image_path": "TEXT",
    "prediction": "TEXT",
    "confidence": "REAL",
    "timestamp": "TEXT"
}

for column, col_type in columns_to_add.items():
    try:
        c.execute(f"ALTER TABLE history ADD COLUMN {column} {col_type}")
        print(f"Added column: {column}")
    except sqlite3.OperationalError:
        print(f"Column already exists: {column}")

conn.commit()
conn.close()
print("Database fixed! You can now run crop_app.py")