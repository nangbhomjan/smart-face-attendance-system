import sqlite3

conn = sqlite3.connect("attendance.db")

conn.execute(
    "ALTER TABLE students ADD COLUMN status TEXT DEFAULT 'active'"
)

conn.commit()
conn.close()

print("STATUS COLUMN ADDED")