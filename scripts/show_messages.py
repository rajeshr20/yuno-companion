"""Print the most recent messages from the database, with their status."""
import sqlite3

conn = sqlite3.connect("data/companion.db")
rows = conn.execute(
    "SELECT id, role, status, content FROM messages ORDER BY id DESC LIMIT 12"
).fetchall()

for msg_id, role, status, content in reversed(rows):
    tail = content[-60:].replace("\n", " ")  # last 60 characters only
    print(f"#{msg_id} {role:<9} {status:<11} ...{tail}")
