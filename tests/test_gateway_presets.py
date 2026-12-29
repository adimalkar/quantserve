"""Opt-in Web Studio gateways, using a local Studio server and mocked inference."""
from unittest.mock import AsyncMock

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer

from quantserve.shadow.config import EndpointTarget, ShadowConfig, detect_all_primaries_from_env
from quantserve.shadow.proxy import create_shadow_app
from quantserve.shadow.replay import call_candidate_once
from quantserve.shadow.store import CaptureStore


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "url", "env", "model"), [
    ("Cheaper Inference", "https://api.cheaperinference.com/v1", "CHEAPER_INFERENCE_API_KEY", "deepseek-v4.1-flash-1214"),
    ("FreeAI", "https://www.freeai.com/api/v1", "FREEAI_API_KEY", "auto/coding:free"),
])
async def test_studio_gateway_preset(tmp_path, monkeypatch, name, url, env, model):
    db_path = tmp_path / "presets.db"
    store = CaptureStore(db_path)
    try:
        config = ShadowConfig(db_path=str(db_path))
        app = create_shadow_app(config=config, store=store, config_path=tmp_path / "quantserve.yaml")
        async with TestClient(TestServer(app)) as client:
            settings = await (await client.get("/api/config")).json()
        preset = next(p for p in settings["presets"] if p["name"] == name)
        assert preset["base_url"] == url
        assert preset["api_key_env"] == env
        assert preset["default_model"] == model

        target = EndpointTarget(base_url=url, api_key_env=env, model=model)
        monkeypatch.delenv(env, raising=False)
        assert target.resolved_api_key("Bearer primary-fixture") is None
        monkeypatch.setenv(env, "gateway-fixture")
        assert name not in {provider for _, provider, _ in detect_all_primaries_from_env()}

        post = AsyncMock(return_value=httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        }))
        monkeypatch.setattr(httpx.AsyncClient, "post", post)
        result = await call_candidate_once(
            target, [{"role": "user", "content": "test"}], store,
            use_cache=False, fallback_api_key="Bearer primary-fixture",
        )
        assert result["ok"]
        post.assert_awaited_once()
        assert post.await_args.args == (url + "/chat/completions",)
        assert post.await_args.kwargs["headers"]["Authorization"] == "Bearer gateway-fixture"
        assert post.await_args.kwargs["json"]["model"] == model
    finally:
        store.close()
