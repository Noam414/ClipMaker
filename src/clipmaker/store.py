"""Database models (projects, jobs, clips, users, connections) and schema setup through Alembic migrations.

The schema is owned by the migrations in `clipmaker/migrations/versions`; `init_db` upgrades
the database behind DATABASE_URL to the latest revision (SQLite by default, Postgres works).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    source_file: Mapped[str] = mapped_column(String(512))  # relative to the project directory
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    owner: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)  # visitor id (D-030)
    client_ip: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    jobs: Mapped[list[Job]] = relationship(back_populates="project", order_by="Job.id")
    clips: Mapped[list[Clip]] = relationship(back_populates="project", order_by="Clip.id")


class User(Base):
    """A login for servers with CLIPMAKER_AUTH=1 (D-052). Passwords are scrypt hashes."""
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)  # manages users in /account (D-053)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Connection(Base):
    """A user's connected social account (M8, D-056). `tokens` is Fernet-encrypted JSON."""
    __tablename__ = "connections"
    __table_args__ = (UniqueConstraint("owner", "platform", name="uq_connections_owner_platform"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner: Mapped[str] = mapped_column(String(64), index=True)  # accounts.owner_id(user)
    platform: Mapped[str] = mapped_column(String(32))  # youtube | tiktok
    account: Mapped[str] = mapped_column(String(255), default="")  # channel/user name to show
    tokens: Mapped[str] = mapped_column(Text)  # never stored in clear text
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow)


class Post(Base):
    """A clip posted (or being posted) to a connected account (M8 part 2, D-058).

    No foreign key to clips: projects expire after 24 h, but the post rows stay so the daily
    platform quota keeps counting and the user can still find the link.
    """
    __tablename__ = "posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner: Mapped[str] = mapped_column(String(64), index=True)
    clip_id: Mapped[int] = mapped_column(Integer, index=True)
    platform: Mapped[str] = mapped_column(String(32))
    title: Mapped[str] = mapped_column(String(255), default="")
    privacy: Mapped[str] = mapped_column(String(16), default="private")
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|uploading|done|failed
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    remote_id: Mapped[str] = mapped_column(String(64), default="")
    url: Mapped[str] = mapped_column(String(255), default="")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)

    def to_dict(self) -> dict:
        return {"id": self.id, "clip_id": self.clip_id, "platform": self.platform, "status": self.status,
                "progress": round(self.progress, 3), "privacy": self.privacy, "url": self.url,
                "error": self.error}


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)  # queued|running|done|failed
    stage: Mapped[str] = mapped_column(String(64), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)

    project: Mapped[Project] = relationship(back_populates="jobs")

    def to_dict(self) -> dict:
        return {"id": self.id, "project_id": self.project_id, "status": self.status, "stage": self.stage,
                "progress": round(self.progress, 3), "error": self.error}


class Clip(Base):
    __tablename__ = "clips"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id"), index=True)
    key: Mapped[str] = mapped_column(String(32))  # clip_01 ...
    start: Mapped[float] = mapped_column(Float)
    end: Mapped[float] = mapped_column(Float)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    title: Mapped[str] = mapped_column(String(255), default="")
    text: Mapped[str] = mapped_column(Text, default="")
    file: Mapped[str | None] = mapped_column(String(512), nullable=True)  # relative to the project directory
    data: Mapped[dict] = mapped_column(JSON, default=dict)  # the clip's full clips.json entry

    project: Mapped[Project] = relationship(back_populates="clips")

    def to_dict(self) -> dict:
        return {"id": self.id, "key": self.key, "start": self.start, "end": self.end, "score": self.score,
                "title": self.title, "text": self.text, "file": self.file,
                "duration": round(self.data.get("output_duration", self.end - self.start), 3)}


def init_db(engine: Engine) -> None:
    """Bring the database schema up to date (alembic upgrade head)."""
    from alembic import command
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")


def session_factory(engine: Engine) -> sessionmaker:
    return sessionmaker(engine, expire_on_commit=False)
