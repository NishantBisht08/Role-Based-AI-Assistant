import os
import time
import psycopg2
from psycopg2 import pool

DATABASE_URL = os.environ.get("DATABASE_URL")

_KEEPALIVE_KW = {
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 5,
    "connect_timeout": 10,
}


class ResilientConnectionPool:
    """Thread-safe pool wrapper that detects and replaces closed Neon SSL sockets."""

    def __init__(self, minconn=1, maxconn=20):
        if DATABASE_URL:
            self._pool = pool.ThreadedConnectionPool(
                minconn,
                maxconn,
                dsn=DATABASE_URL,
                **_KEEPALIVE_KW,
            )
        else:
            self._pool = pool.ThreadedConnectionPool(
                minconn,
                maxconn,
                host="localhost",
                database="rbac_db",
                user="app_user",
                password="1234",
                **_KEEPALIVE_KW,
            )

    def getconn(self):
        # Drain any stale/closed idle connections returned by the pool,
        # and retry up to 3 times if creating a fresh connection fails.
        connect_failures = 0
        while True:
            conn = None
            try:
                conn = self._pool.getconn()
                if conn.closed:
                    self._pool.putconn(conn, close=True)
                    continue

                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                conn.rollback()
                return conn
            except (psycopg2.OperationalError, psycopg2.InterfaceError):
                if conn is not None:
                    try:
                        self._pool.putconn(conn, close=True)
                    except Exception:
                        pass
                else:
                    connect_failures += 1
                    if connect_failures >= 3:
                        raise
                    time.sleep(0.5)

    def putconn(self, conn, close=False):
        if conn is None:
            return
        should_close = close or bool(conn.closed)
        if not should_close:
            try:
                conn.rollback()
            except (psycopg2.OperationalError, psycopg2.InterfaceError):
                should_close = True
        try:
            self._pool.putconn(conn, close=should_close)
        except Exception:
            try:
                conn.close()
            except Exception:
                pass


connection_pool = ResilientConnectionPool(1, 20)
