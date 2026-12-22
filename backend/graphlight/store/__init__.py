from .base import GraphStore
from .snapshot import SnapshotStore


def open_store(settings) -> GraphStore:
    if settings.store == "neo4j":
        from .neo4j_store import Neo4jStore

        return Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
    return SnapshotStore.from_file(settings.snapshot_path)
