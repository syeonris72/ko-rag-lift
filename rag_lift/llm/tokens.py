"""응답에 usage 가 없을 때 토큰 수 직접 계산.

token_source 값
- usage      : 백엔드 응답의 usage
- tokenizer  : Hugging Face 토크나이저로 계산 (프롬프트는 chat template 적용 후)
- estimate   : 토크나이저도 못 불러온 경우 글자 수 기반 추정 (분석에서 따로 표시해야 함)
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

log = logging.getLogger(__name__)

CHARS_PER_TOKEN_ESTIMATE = 1.5  # 한국어 혼합 텍스트 대략값, estimate 일 때만 사용


@lru_cache(maxsize=8)
def _load_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def get_tokenizer(name: str | None):
    if not name:
        return None
    try:
        return _load_tokenizer(name)
    except Exception as e:  # 인증 필요 모델(Gemma), 오프라인 등
        log.warning("토크나이저 로드 실패 (%s): %s", name, type(e).__name__)
        return None


class TokenCounter:
    """모델별 토크나이저를 감싸는 계산기. 테스트에서는 tokenizer 객체를 직접 넣을 수 있음."""

    def __init__(self, tokenizer_name: str | None = None, tokenizer: Any = None):
        self.tokenizer_name = tokenizer_name
        self._tok = tokenizer
        self._loaded = tokenizer is not None

    def _tokenizer(self):
        if not self._loaded:
            self._tok = get_tokenizer(self.tokenizer_name)
            self._loaded = True
        return self._tok

    def count_prompt(self, messages: list[dict], extra: dict | None = None) -> tuple[int, str]:
        tok = self._tokenizer()
        if tok is not None:
            try:
                kwargs = dict((extra or {}).get("chat_template_kwargs", {}))
                ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kwargs)
                if isinstance(ids, dict):  # 일부 버전은 BatchEncoding 반환
                    ids = ids["input_ids"]
                return len(ids), "tokenizer"
            except Exception:
                text = "\n".join(str(m.get("content", "")) for m in messages)
                return len(tok.encode(text, add_special_tokens=False)), "tokenizer"
        text = "".join(str(m.get("content", "")) for m in messages)
        return round(len(text) / CHARS_PER_TOKEN_ESTIMATE), "estimate"

    def count_text(self, text: str) -> tuple[int, str]:
        tok = self._tokenizer()
        if tok is not None:
            return len(tok.encode(text or "", add_special_tokens=False)), "tokenizer"
        return round(len(text or "") / CHARS_PER_TOKEN_ESTIMATE), "estimate"
