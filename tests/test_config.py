"""Comprehensive tests for forge.config — 40+ tests covering all config values."""
import importlib
import os

import pytest


def _reload_config(monkeypatch=None, env_overrides=None):
    """Reload the config module with optional env overrides."""
    if env_overrides:
        for key, value in env_overrides.items():
            monkeypatch.setenv(key, value)
    import forge.config as cfg
    importlib.reload(cfg)
    return cfg


class TestLLMDefaults:
    """LLM (llama-server, Qwen3.6-35B-A3B) configuration."""

    def test_llm_url_default(self):
        cfg = _reload_config()
        assert cfg.LLM_URL == "http://host.docker.internal:8080"

    def test_llm_model_default(self):
        cfg = _reload_config()
        assert cfg.LLM_MODEL == "qwen3.6-35b-a3b"

    def test_thinking_off_by_default(self):
        cfg = _reload_config()
        assert cfg.LLM_ENABLE_THINKING is False

    def test_thinking_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"LLM_ENABLE_THINKING": "true"})
        assert cfg.LLM_ENABLE_THINKING is True

    def test_llm_url_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"LLM_URL": "http://localhost:9000"})
        assert cfg.LLM_URL == "http://localhost:9000"


class TestEmbeddingAndRerankDefaults:
    """Embedding (Qwen3-Embedding-4B) and reranker (Qwen3-Reranker-0.6B)."""

    def test_embed_url_default(self):
        cfg = _reload_config()
        assert cfg.EMBED_URL == "http://host.docker.internal:8081"

    def test_embed_dim_default_matches_qwen3_embedding_4b(self):
        cfg = _reload_config()
        assert cfg.EMBED_DIM == 2560

    def test_embed_dim_env_override_for_lite_profile(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"EMBED_DIM": "1024"})
        assert cfg.EMBED_DIM == 1024

    def test_query_instruction_non_empty(self):
        cfg = _reload_config()
        assert cfg.EMBED_QUERY_INSTRUCTION

    def test_embed_cache_ttl_default(self):
        cfg = _reload_config()
        assert cfg.EMBED_CACHE_TTL == 300

    def test_embed_cache_max_default(self):
        cfg = _reload_config()
        assert cfg.EMBED_CACHE_MAX == 500

    def test_embed_batch_size_default(self):
        cfg = _reload_config()
        assert cfg.EMBED_BATCH_SIZE == 16

    def test_rerank_url_default(self):
        cfg = _reload_config()
        assert cfg.RERANK_URL == "http://host.docker.internal:8082"

    def test_rerank_enabled_default(self):
        cfg = _reload_config()
        assert cfg.RERANK_ENABLED is True

    def test_rerank_disable(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"RERANK_ENABLED": "false"})
        assert cfg.RERANK_ENABLED is False


class TestKnowledgeFolderDefaults:
    def test_knowledge_dir_default(self):
        cfg = _reload_config()
        assert cfg.KNOWLEDGE_DIR == "/data/knowledge"

    def test_sync_minutes_default(self):
        cfg = _reload_config()
        assert cfg.KNOWLEDGE_SYNC_MINUTES == 15

    def test_contradiction_check_on_ingest_default(self):
        cfg = _reload_config()
        assert cfg.CONTRADICTION_CHECK_ON_INGEST is True

    def test_scrape_disabled_by_default(self):
        cfg = _reload_config()
        assert cfg.SCRAPE_ENABLED is False

    def test_api_token_empty_by_default(self):
        cfg = _reload_config()
        assert cfg.FORGE_API_TOKEN == ""


class TestQdrantDefaults:
    """Tests for Qdrant vector database configuration."""

    def test_qdrant_url_default(self):
        cfg = _reload_config()
        assert cfg.QDRANT_URL == "http://qdrant:6333"

    def test_qdrant_collection_default(self):
        cfg = _reload_config()
        assert cfg.QDRANT_COLLECTION == "neuralforge"

    def test_qdrant_url_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"QDRANT_URL": "http://localhost:6333"})
        assert cfg.QDRANT_URL == "http://localhost:6333"

    def test_qdrant_collection_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"QDRANT_COLLECTION": "test_collection"})
        assert cfg.QDRANT_COLLECTION == "test_collection"


class TestGraphDefaults:
    """Tests for cuGraph configuration."""

    def test_graph_data_dir_default(self):
        cfg = _reload_config()
        assert cfg.GRAPH_DATA_DIR == "data/graph"


class TestGuardrailsDefaults:
    """Tests for local guardrails configuration."""

    def test_guardrails_judge_off_by_default(self):
        cfg = _reload_config()
        assert cfg.GUARDRAILS_JUDGE is False

    def test_guardrails_enabled_default_true(self):
        cfg = _reload_config()
        assert cfg.GUARDRAILS_ENABLED is True

    def test_guardrails_enabled_false(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"GUARDRAILS_ENABLED": "false"})
        assert cfg.GUARDRAILS_ENABLED is False

    def test_guardrails_enabled_case_insensitive(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"GUARDRAILS_ENABLED": "FALSE"})
        assert cfg.GUARDRAILS_ENABLED is False

    def test_guardrails_enabled_true_explicit(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"GUARDRAILS_ENABLED": "True"})
        assert cfg.GUARDRAILS_ENABLED is True


class TestDataAndServerDefaults:
    """Tests for data directories and server configuration."""

    def test_data_dir_default(self):
        cfg = _reload_config()
        assert cfg.DATA_DIR == "data"

    def test_log_dir_default(self):
        cfg = _reload_config()
        assert cfg.LOG_DIR == "data/logs"


class TestSearchConstants:
    """Tests for search-related constants."""

    def test_search_default_limit(self):
        cfg = _reload_config()
        assert cfg.SEARCH_DEFAULT_LIMIT == 10

    def test_search_candidate_multiplier(self):
        cfg = _reload_config()
        assert cfg.SEARCH_CANDIDATE_MULTIPLIER == 3

    def test_bm25_max_keywords(self):
        cfg = _reload_config()
        assert cfg.BM25_MAX_KEYWORDS == 5

    def test_bm25_min_keyword_len(self):
        cfg = _reload_config()
        assert cfg.BM25_MIN_KEYWORD_LEN == 4


class TestIngestionAndDiscovery:
    """Tests for ingestion and discovery configuration."""

    def test_scrape_request_delay_default(self):
        cfg = _reload_config()
        assert cfg.SCRAPE_REQUEST_DELAY == 1.5

    def test_scrape_request_delay_is_float(self):
        cfg = _reload_config()
        assert isinstance(cfg.SCRAPE_REQUEST_DELAY, float)

    def test_scrape_request_timeout_default(self):
        cfg = _reload_config()
        assert cfg.SCRAPE_REQUEST_TIMEOUT == 15

    def test_discovery_interval_hours_default(self):
        cfg = _reload_config()
        assert cfg.DISCOVERY_INTERVAL_HOURS == 6

    def test_discovery_pairs_per_run_default(self):
        cfg = _reload_config()
        assert cfg.DISCOVERY_PAIRS_PER_RUN == 20

    def test_discovery_confidence_floor_default(self):
        cfg = _reload_config()
        assert cfg.DISCOVERY_CONFIDENCE_FLOOR == 0.6

    def test_discovery_confidence_floor_is_float(self):
        cfg = _reload_config()
        assert isinstance(cfg.DISCOVERY_CONFIDENCE_FLOOR, float)

    def test_scrape_request_delay_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"SCRAPE_REQUEST_DELAY": "3.0"})
        assert cfg.SCRAPE_REQUEST_DELAY == 3.0

    def test_discovery_interval_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"DISCOVERY_INTERVAL_HOURS": "12"})
        assert cfg.DISCOVERY_INTERVAL_HOURS == 12

    def test_discovery_confidence_floor_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"DISCOVERY_CONFIDENCE_FLOOR": "0.8"})
        assert cfg.DISCOVERY_CONFIDENCE_FLOOR == 0.8


class TestSupportedFileTypes:
    """Tests for the supported file types set."""

    def test_supported_file_types_is_set(self):
        cfg = _reload_config()
        assert isinstance(cfg.SUPPORTED_FILE_TYPES, set)

    def test_office_formats_supported(self):
        cfg = _reload_config()
        assert {".docx", ".pptx", ".xlsx"} <= cfg.SUPPORTED_FILE_TYPES

    def test_supported_types_match_loaders(self):
        from forge.ingest.document_loader import LOADERS
        cfg = _reload_config()
        assert cfg.SUPPORTED_FILE_TYPES == set(LOADERS)

    def test_pdf_supported(self):
        cfg = _reload_config()
        assert ".pdf" in cfg.SUPPORTED_FILE_TYPES

    def test_csv_supported(self):
        cfg = _reload_config()
        assert ".csv" in cfg.SUPPORTED_FILE_TYPES

    def test_html_supported(self):
        cfg = _reload_config()
        assert ".html" in cfg.SUPPORTED_FILE_TYPES

    def test_unsupported_type_not_present(self):
        cfg = _reload_config()
        assert ".exe" not in cfg.SUPPORTED_FILE_TYPES

    def test_file_types_count(self):
        cfg = _reload_config()
        assert len(cfg.SUPPORTED_FILE_TYPES) == 8
