from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_env_file() -> None:
    """Load PROJECT_ROOT/.env into process env if keys are not already set."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _force_local_env() -> None:
    """Force the local Qwen 0.5B provider for this run, overriding .env."""
    os.environ["Guga_MODEL_PROVIDER"] = "local"
    cache = Path(os.environ.get("Guga_CACHE_DIR") or PROJECT_ROOT / "models_cache")
    local_model_dir = cache / "Qwen2.5-0.5B-Instruct"
    if (local_model_dir / "model.safetensors").exists():
        model_id = str(local_model_dir)
    else:
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    os.environ["Guga_MODEL_ID"] = model_id
    os.environ["Guga_CACHE_DIR"] = str(cache)
    os.environ["Guga_DEBUG"] = "1"
    os.environ["Guga_MAX_NEW_TOKENS"] = "256"
    # 0.5B 无法可靠产出记忆整理要求的严格 JSON，这里关闭 LLM 记忆整理，
    # 保留 RAG 全流程（入库 -> 索引 -> 检索 -> 组装 -> 生成 -> 写回）。
    os.environ["Guga_MEMORY_USE_LLM_SUMMARY"] = "0"


def main() -> int:
    _force_local_env()
    _load_env_file()

    from guga.chat import ChatSession
    from guga.config import default_generation_config
    from guga.memory.agent_identity import identity_from_persona
    from guga.memory.manager import MemoryManager
    from guga.models import create_chat_model
    from guga.persona import PersonaManager
    from guga.utils.debug_reporter import FileDebugSink
    from guga.utils.paths import personas_dir

    from tempfile import mkdtemp
    scratch = Path(mkdtemp(prefix="guga-qwen05b-"))
    memory_root = scratch / "memory"
    debug_dir = scratch / "debug_reports"
    debug_dir.mkdir(parents=True, exist_ok=True)

    persona = PersonaManager(personas_dir()).load("default")
    agent_identity = identity_from_persona(persona)
    sink = FileDebugSink(debug_dir)

    print("[1/5] 加载本地 Qwen 0.5B 模型 ...", flush=True)
    model_id = os.environ["Guga_MODEL_ID"]
    cache_dir = os.environ["Guga_CACHE_DIR"]
    print(f"      model_id={model_id} cache_dir={cache_dir}", flush=True)
    model = create_chat_model(model_id=model_id, cache_dir=cache_dir)
    print(f"      loaded model class={type(model).__name__}", flush=True)

    print("[2/5] 构建 MemoryManager（BGE-M3 + FAISS 语义检索）...", flush=True)
    manager = MemoryManager(
        memory_root=memory_root,
        model=model,
        debug=True,
        debug_sink=sink,
        agent_identity=agent_identity,
    )
    session = ChatSession(
        model=model,
        system_prompt=persona.system_prompt,
        generation=default_generation_config(),
        memory_manager=manager,
        debug=True,
        debug_sink=sink,
    )

    print("[3/5] 第一轮：写入一条会被索引的事实 ...", flush=True)
    seed = "我在杭州做后端开发，主要用 Go 和 PostgreSQL。"
    answer_seed = session.reply(seed)
    print(f"      你>   {seed}", flush=True)
    print(f"      咕嘎> {answer_seed}", flush=True)
    manager.wait_for_background_tasks(timeout=60)

    print("[4/5] 第二轮：触发语义检索并生成 ...", flush=True)
    query = "你记得我在哪个城市、做什么工作吗？"
    answer_query = session.reply(query)
    print(f"      你>   {query}", flush=True)
    print(f"      咕嘎> {answer_query}", flush=True)
    manager.wait_for_background_tasks(timeout=60)

    print("[5/5] 收尾整理与校验 ...", flush=True)
    settle = session.settle_memory_for_shutdown()
    print(f"      settle={json.dumps(settle, ensure_ascii=False)}", flush=True)

    log_files = sorted(debug_dir.glob("*.log"))
    logs = "\n".join(path.read_text(encoding="utf-8") for path in log_files)

    checks = {
        "session_ready": "session_ready" in logs,
        "ingest_user": "ingest role=user" in logs,
        "index_update": "index_update" in logs,
        "retrieve_start": "retrieve_start" in logs,
        "retrieve_done": "retrieve_done" in logs,
        "prompt_assemble_done": "prompt_assemble_done" in logs,
        "model_generate_done": "model_generate_done" in logs,
        "writeback": "writeback" in logs,
    }

    print("      RAG 闭环校验：", flush=True)
    for name, ok in checks.items():
        print(f"        [{'OK' if ok else 'MISS'}] {name}", flush=True)

    print(f"      调试日志目录: {debug_dir}", flush=True)
    for path in log_files:
        print(f"        - {path.name}", flush=True)

    ok_all = all(checks.values())
    print("      RESULT:", "PASS" if ok_all else "PARTIAL", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
