"""按需学术翻译：保真术语/统计指标的 LLM 翻译 + SQLite 缓存（纯逻辑，无 UI）。

- 缓存键 = (原文 SHA-256 哈希 + 目标语言 + 模型名)，重复查看 0 次模型调用；
- 复用既有 llm_cache 表与 get/set_llm_cache_batch（payload 落盘前自动擦 URL/裸 DOI）；
- 仅触发式调用（调用方 UI 控制按钮），绝不默认全量翻译；
- 未配置真实 LLM（MockLLMClient / 无 Key）时返回 ok=False 的友好原因，不抛异常。
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
from typing import Any, Dict, Optional

from pydantic import BaseModel

logger = logging.getLogger(__name__)

TRANSLATE_SYSTEM = (
    "你是资深学术翻译。把用户提供的学术文本翻译成目标语言（默认简体中文），要求：\n"
    "1. 保真优先：统计指标（OR、RR、HR、95% CI、p 值、I²、AUC、C-index 等）、基因/蛋白符号、"
    "突变位点命名（如 p.Val600Glu、BRAF V600E）、耐药基因（如 rpoB S531L）、缩写（WHO、MTB、"
    "ICU、PCR 等）一律保留英文原形，首次出现可括注中文；\n"
    "2. 术语规范：采用该学科中文文献的通行译法，不意译、不增删事实；\n"
    "3. 数字、单位、区间、置信区间上下限、样本量必须与原文完全一致；\n"
    "4. 语气忠实原文（结论的确定性程度不变），不添加评价或解释。\n"
    "只输出 JSON：{\"translation\": \"译文全文\"}。"
)

_TARGET_LANGS = {"zh": "简体中文", "en": "English"}


class TranslationResult(BaseModel):
    """_structured 的输出 Schema。"""

    translation: str


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def translate_academic(text: str, llm: Any, storage: Any = None,
                       target_lang: str = "zh") -> Dict[str, Any]:
    """按需学术翻译入口。返回 {ok, translation, cached, reason, lang, model}。

    - llm 必须是真实 LLMClient（mode == "llm"）才有翻译能力；离线 Mock 返回 no_llm；
    - storage 提供时按 (原文哈希 + 目标语言 + 模型) 读写 llm_cache；
    - 任何失败都不抛异常，统一降级为 ok=False + 人话 reason。
    """
    clean = str(text or "").strip()
    if not clean:
        return {"ok": False, "reason": "没有可翻译的文本", "translation": "",
                "cached": False, "lang": target_lang, "model": ""}
    mode = str(getattr(llm, "mode", "mock"))
    if mode != "llm":
        return {"ok": False, "reason": "未配置 LLM API Key，翻译不可用（其余 0-LLM 功能不受影响）",
                "translation": "", "cached": False, "lang": target_lang, "model": ""}
    model = str(getattr(llm, "model", "") or "")
    lang = str(target_lang or "zh").lower()
    lang_label = _TARGET_LANGS.get(lang, str(target_lang))

    cache_key = ""
    if storage is not None:
        try:
            from core.storage import make_cache_key
            cache_key = make_cache_key(f"translate:{lang}", _text_hash(clean)[:32],
                                       {"lang": lang_label}, model)
            hits = storage.get_llm_cache_batch([cache_key])
            if cache_key in hits:
                payload = hits[cache_key].get("payload") or {}
                translated = str(payload.get("translation") or "").strip()
                if translated:
                    return {"ok": True, "translation": translated, "cached": True,
                            "reason": "", "lang": lang, "model": model}
        except Exception as exc:  # noqa: BLE001 - 缓存读写失败不影响翻译主链路
            logger.warning("翻译缓存读取失败（跳过缓存）：%s", exc)
            cache_key = ""

    try:
        coro = getattr(llm, "_structured")(
            TRANSLATE_SYSTEM + f"\n目标语言：{lang_label}。",
            clean[:6000], TranslationResult,
        )
        # LLMClient._structured 是协程：同步入口用 asyncio.run 驱动；
        # 兼容测试替身直接返回同步结果的情况。
        result = asyncio.run(coro) if inspect.iscoroutine(coro) else coro
        translated = str(getattr(result, "translation", "") or "").strip()
        if not translated:
            raise ValueError("模型返回空译文")
    except Exception as exc:  # noqa: BLE001
        kind = str(getattr(exc, "kind", "") or "")
        reason = "翻译调用失败：" + (f"（{kind}）" if kind else "") + str(exc)[:160]
        return {"ok": False, "reason": reason, "translation": "",
                "cached": False, "lang": lang, "model": model}

    if storage is not None and cache_key:
        try:
            storage.set_llm_cache_batch([{
                "cache_key": cache_key, "paper_key": "translate",
                "task_type": f"translate:{lang}", "model_name": model,
                "payload": {"translation": translated},
            }])
        except Exception as exc:  # noqa: BLE001 - 写缓存失败不影响本次返回
            logger.warning("翻译缓存写入失败：%s", exc)
    return {"ok": True, "translation": translated, "cached": False,
            "reason": "", "lang": lang, "model": model}
