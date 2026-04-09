import sqlite3, os, hashlib

DB_PATH = os.path.join(os.path.dirname(__file__), "parking.db")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

SLOTS = (
    [f"G-{i:02d}" for i in range(1,11)] +
    [f"F1-{i:02d}" for i in range(1,9)] +
    [f"F2-{i:02d}" for i in range(1,7)]
)
FLOOR_MAP = {s: ("Ground" if s.startswith("G") else "Floor 1" if s.startswith("F1") else "Floor 2") for s in SLOTS}

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = get_db()
    cur = c.cursor()

    cur.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        name       TEXT    NOT NULL,
        phone      TEXT    NOT NULL,
        email      TEXT    UNIQUE NOT NULL,
        password   TEXT    NOT NULL,
        role       TEXT    DEFAULT 'user',
        created_at TEXT    DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS slots (
        slot_id    TEXT PRIMARY KEY,
        floor      TEXT NOT NULL,
        status     TEXT DEFAULT 'available',
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS bookings (
        booking_id     TEXT PRIMARY KEY,
        user_id        INTEGER NOT NULL,
        vehicle_number TEXT NOT NULL,
        slot_id        TEXT NOT NULL,
        parking_date   TEXT NOT NULL,
        start_time     TEXT NOT NULL,
        end_time       TEXT NOT NULL,
        duration       REAL,
        amount         REAL,
        status         TEXT DEFAULT 'confirmed',
        created_at     TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id)  REFERENCES users(id),
        FOREIGN KEY (slot_id)  REFERENCES slots(slot_id)
    );
    CREATE TABLE IF NOT EXISTS cnn_logs (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        slot_id    TEXT,
        prediction TEXT,
        confidence REAL,
        logged_at  TEXT DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Seed admin
    if not cur.execute("SELECT 1 FROM users WHERE email='admin@smartpark.com'").fetchone():
        cur.execute("INSERT INTO users(name,phone,email,password,role) VALUES(?,?,?,?,?)",
                    ("Admin","9999999999","admin@smartpark.com",hash_pw("admin123"),"admin"))
    if not cur.execute("SELECT 1 FROM users WHERE email='demo@smartpark.com'").fetchone():
        cur.execute("INSERT INTO users(name,phone,email,password,role) VALUES(?,?,?,?,?)",
                    ("Demo User","9876543210","demo@smartpark.com",hash_pw("demo123"),"user"))

    # Seed slots
    for s in SLOTS:
        cur.execute("INSERT OR IGNORE INTO slots(slot_id,floor) VALUES(?,?)", (s, FLOOR_MAP[s]))

    c.commit(); c.close()
    print(f"✅ DB ready — {len(SLOTS)} slots seeded.")
