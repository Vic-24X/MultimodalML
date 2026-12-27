"""Persistent vector search and a catalog that tracks file moves."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from uuid import uuid4

from .config import PROJECT_DIR


@dataclass(frozen=True)
class Match:
    path: Path
    distance: float
    page: int
    text: str


def fingerprint(path):
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def catalog_path(path):
    if path.is_relative_to(PROJECT_DIR):
        return path.relative_to(PROJECT_DIR).as_posix()
    return str(path)


@contextmanager
def open_index(directory, kind, signature):
    directory.mkdir(parents=True, exist_ok=True)
    # Embedded Chroma and the file catalog share a single writer across CLI processes.
    with closing(sqlite3.connect(directory / "access.sqlite3", timeout=60)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        with closing(sqlite3.connect(directory / "catalog.sqlite3")) as database:
            yield Index(directory, database, kind, signature)


class Index:
    def __init__(self, directory, database, kind, signature):
        import chromadb
        from chromadb.config import Settings

        self.database = database
        database.row_factory = sqlite3.Row
        database.executescript("""
            CREATE TABLE IF NOT EXISTS assets (
                collection TEXT NOT NULL,
                path TEXT NOT NULL,
                asset TEXT NOT NULL,
                stamp TEXT NOT NULL,
                generation TEXT NOT NULL,
                vector_count INTEGER NOT NULL,
                PRIMARY KEY (collection, path)
            );
            CREATE TABLE IF NOT EXISTS moves (
                source TEXT PRIMARY KEY,
                destination TEXT NOT NULL,
                stamp TEXT NOT NULL
            );
        """)
        self.recover_moves()
        client = chromadb.PersistentClient(
            path=str(directory / "vectors"), settings=Settings(anonymized_telemetry=False)
        )
        self.name = f"{kind}-{signature[:32]}"
        self.collection = client.get_or_create_collection(
            self.name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
        )

    def lookup(self, path):
        return self.database.execute(
            "SELECT * FROM assets WHERE collection = ? AND path = ?",
            (self.name, catalog_path(path)),
        ).fetchone()

    def unchanged(self, path, stamp):
        row = self.lookup(path)
        return row if row is not None and row["stamp"] == stamp else None

    def save(self, path, stamp, vectors, *, passages=None, pages=None):
        if fingerprint(path) != stamp:
            raise ValueError("索引期间文件发生变更，请重新执行该命令。")
        previous = self.lookup(path)
        asset = previous["asset"] if previous else uuid4().hex
        generation = uuid4().hex
        count = len(vectors)
        if count == 0:
            raise ValueError("没有可写入索引的向量。")
        identifiers = [f"{generation}:{index}" for index in range(count)]
        for start in range(0, count, 256):
            end = min(start + 256, count)
            metadata = [
                {
                    "asset": asset, "generation": generation, "position": position,
                    "page": pages[position] if pages is not None else 0,
                }
                for position in range(start, end)
            ]
            self.collection.upsert(
                ids=identifiers[start:end], embeddings=vectors[start:end].tolist(),
                metadatas=metadata, documents=passages[start:end] if passages is not None else None,
            )
        # Only complete vector generations are published for searching.
        with self.database:
            self.database.execute(
                "INSERT OR REPLACE INTO assets VALUES (?, ?, ?, ?, ?, ?)",
                (self.name, catalog_path(path), asset, stamp, generation, count),
            )
        if previous:
            self.collection.delete(where={"generation": previous["generation"]})

    def live_assets(self):
        active = {}
        rows = self.database.execute("SELECT * FROM assets WHERE collection = ?", (self.name,))
        for row in rows:
            path = PROJECT_DIR / row["path"]
            try:
                if path.is_file() and fingerprint(path) == row["stamp"]:
                    active[row["generation"]] = (row, path)
            except OSError:
                continue
        return active

    def _query(self, vector, count, where):
        hits = self.collection.query(
            query_embeddings=[vector.tolist()], n_results=count, where=where,
            include=["metadatas", "distances", "documents"],
        )
        return zip(hits["metadatas"][0], hits["distances"][0], hits["documents"][0])

    def search_images(self, vector, assets, limit):
        where = {"generation": {"$in": list(assets)}}
        return [
            Match(assets[metadata["generation"]][1], distance, 0, "")
            for metadata, distance, _ in self._query(vector, min(len(assets), limit), where)
        ]

    def search_papers(self, vector, assets, limit):
        if not assets:
            return []
        generations = {"generation": {"$in": list(assets)}}
        summaries = self._query(vector, len(assets), {"$and": [generations, {"position": 0}]})
        total = sum(row["vector_count"] for row, _ in assets.values())
        passages = self._query(vector, min(total, max(80, limit * 10)), generations)
        best = {}
        for metadata, distance, text in passages:
            if metadata["position"] > 0:
                best.setdefault(metadata["generation"], (distance, metadata["page"], text))
        matches = []
        for metadata, distance, text in summaries:
            generation = metadata["generation"]
            passage_distance, page, excerpt = best.get(generation, (distance, 0, text))
            # The abstract anchors the ranking when other papers cite the same concept.
            combined = 0.65 * distance + 0.35 * min(distance, passage_distance)
            matches.append(Match(assets[generation][1], combined, page, excerpt or ""))
        return sorted(matches, key=lambda match: (match.distance, str(match.path)))[:limit]

    def move_paper(self, source, destination, stamp):
        if fingerprint(source) != stamp:
            raise ValueError("论文在归档前发生变更，请重试。")
        with self.database:
            self.database.execute(
                "INSERT INTO moves VALUES (?, ?, ?)",
                (catalog_path(source), catalog_path(destination), stamp),
            )
        try:
            # The link is created atomically and fails if the destination exists.
            destination.hardlink_to(source)
        except OSError:
            self.finish_move(catalog_path(source), catalog_path(destination), completed=False)
            raise
        try:
            source.unlink()
        except OSError:
            destination.unlink()
            self.finish_move(catalog_path(source), catalog_path(destination), completed=False)
            raise
        self.finish_move(catalog_path(source), catalog_path(destination), completed=True)

    def finish_move(self, source, destination, *, completed):
        with self.database:
            if completed:
                self.database.execute(
                    "DELETE FROM assets WHERE path = ? AND collection LIKE 'papers-%'",
                    (destination,),
                )
                self.database.execute(
                    "UPDATE assets SET path = ? WHERE path = ? AND collection LIKE 'papers-%'",
                    (destination, source),
                )
            self.database.execute("DELETE FROM moves WHERE source = ?", (source,))

    def recover_moves(self):
        for row in self.database.execute("SELECT * FROM moves").fetchall():
            source = PROJECT_DIR / row["source"]
            destination = PROJECT_DIR / row["destination"]
            completed = (
                not destination.is_symlink() and destination.is_file()
                and fingerprint(destination) == row["stamp"]
            )
            if completed and source.is_file():
                completed = source.samefile(destination)
                if completed:
                    source.unlink()
            self.finish_move(row["source"], row["destination"], completed=completed)
