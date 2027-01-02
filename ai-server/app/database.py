import os

from pathlib import Path

import psycopg

from dotenv import load_dotenv
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parents[2]

ENV_PATH = ROOT / ".env"

def get_connection() -> psycopg.Connection:
    """PostgreSQL에 연결하고 pgvector 타입을 등록한다."""

    # 환경변수 로딩
    load_dotenv(ENV_PATH)

    required_keys = (
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_PORT",
    )

    # 필수 환경변수 검증
    for key in required_keys:
        if not os.getenv(key):
            raise ValueError(f"필수 환경변수가 없습니다: {key}")

    # PostgreSQL 연결
    conn = psycopg.connect(
        host = os.getenv("POSTGRES_HOST", "localhost"),
        port = int(os.environ["POSTGRES_PORT"]),
        dbname = os.environ["POSTGRES_DB"],
        user = os.environ["POSTGRES_USER"],
        password = os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5
    )

    try:
        # pgvector 연결
        register_vector(conn)

        return conn

    except Exception:
        conn.close()
        raise