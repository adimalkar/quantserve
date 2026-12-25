import pytest


@pytest.fixture
def seed_export_captures():
    def seed(store):
        for cid in ("missing", "matched"):
            messages = [{"role": "user", "content": f"Return JSON for {cid}"}]
            store.insert_capture("Primary", "local", "primary", messages, '{"id": 1}', capture_id=cid)
            store.upsert_shadow_result(cid, "Other", "local", "other", '{"id": 1}', "match", "match", 1.0, {})
        store.upsert_shadow_result("matched", "Local", "local", "local", '{"id": 1}', "match", "match", 1.0, {})
        store.upsert_shadow_result("missing", "Local", "local", "local", "{}", "diverged", "missing_json_key", 0.5, {})

    return seed
