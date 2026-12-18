"""Knowledge folder sync worker -- scheduled wrapper around folder_sync."""
import logging

from forge.ingest.folder_sync import sync_folder

logger = logging.getLogger(__name__)


async def run_knowledge_sync() -> dict:
    """Sync the mounted knowledge folder using the app's graph engine."""
    from forge.api.main import get_graph_engine

    engine = get_graph_engine()
    if engine is None:
        logger.warning("Knowledge sync skipped: graph engine not initialised")
        return {"skipped": True}
    return await sync_folder(engine)
