"""
filter_data.py 필터링 로직 테스트.
데이터 품질 필터가 제대로 동작하는지 검증.
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.filter_data import (
    count_korean_chars,
    korean_ratio,
    get_text_hash,
    filter_dataset,
)
from datasets import Dataset


class TestKoreanCharDetection:
    """한국어 문자 감지"""

    def test_pure_korean(self):
        assert count_korean_chars("안녕하세요") == 5

    def test_mixed_text(self):
        assert count_korean_chars("Hello 안녕") == 2

    def test_no_korean(self):
        assert count_korean_chars("Hello World") == 0

    def test_empty_string(self):
        assert count_korean_chars("") == 0

    def test_korean_with_numbers(self):
        assert count_korean_chars("테스트123") == 3


class TestKoreanRatio:
    """한국어 비율 계산"""

    def test_pure_korean(self):
        ratio = korean_ratio("안녕하세요")
        assert ratio == 1.0

    def test_pure_english(self):
        ratio = korean_ratio("Hello World")
        assert ratio == 0.0

    def test_empty_string(self):
        ratio = korean_ratio("")
        assert ratio == 0.0

    def test_mixed(self):
        ratio = korean_ratio("안녕 Hello")
        assert 0 < ratio < 1

    def test_spaces_ignored(self):
        # 공백 제외 후 계산
        ratio = korean_ratio("안녕   ")
        assert ratio == 1.0


class TestTextHash:
    """텍스트 해시 (중복 제거)"""

    def test_same_text_same_hash(self):
        assert get_text_hash("테스트") == get_text_hash("테스트")

    def test_different_text_different_hash(self):
        assert get_text_hash("테스트1") != get_text_hash("테스트2")

    def test_case_insensitive(self):
        assert get_text_hash("Hello") == get_text_hash("hello")

    def test_strip_whitespace(self):
        assert get_text_hash("  테스트  ") == get_text_hash("테스트")


class TestFilterDataset:
    """데이터셋 필터링"""

    def _make_dataset(self, rows):
        return Dataset.from_list(rows)

    def test_filters_short_messages(self):
        ds = self._make_dataset([
            {"messages": [{"role": "user", "content": "짧"}, {"role": "assistant", "content": "짧"}]},
            {"messages": [{"role": "user", "content": "이것은 충분히 긴 한국어 텍스트입니다"}, {"role": "assistant", "content": "네, 이것은 충분히 긴 한국어 응답입니다"}]},
        ])
        filtered = filter_dataset(ds, min_length=10)
        assert len(filtered) == 1

    def test_filters_non_korean(self):
        ds = self._make_dataset([
            {"messages": [{"role": "user", "content": "What is Python?"}, {"role": "assistant", "content": "Python is a programming language."}]},
            {"messages": [{"role": "user", "content": "파이썬이란?"}, {"role": "assistant", "content": "프로그래밍 언어입니다. 매우 유용합니다."}]},
        ])
        filtered = filter_dataset(ds, min_korean_ratio=0.3)
        assert len(filtered) == 1

    def test_removes_duplicates(self):
        row = {"messages": [{"role": "user", "content": "한국어 질문입니다"}, {"role": "assistant", "content": "한국어 답변입니다"}]}
        ds = self._make_dataset([row, row, row])
        filtered = filter_dataset(ds, remove_duplicates=True)
        assert len(filtered) == 1

    def test_keeps_duplicates_when_disabled(self):
        row = {"messages": [{"role": "user", "content": "한국어 질문입니다"}, {"role": "assistant", "content": "한국어 답변입니다"}]}
        ds = self._make_dataset([row, row])
        filtered = filter_dataset(ds, remove_duplicates=False)
        assert len(filtered) == 2

    def test_filters_empty_messages(self):
        ds = self._make_dataset([
            {"messages": []},
            {"messages": [{"role": "user", "content": "한국어 질문입니다"}, {"role": "assistant", "content": "한국어 답변입니다"}]},
        ])
        filtered = filter_dataset(ds)
        assert len(filtered) == 1

    def test_filters_single_message(self):
        ds = self._make_dataset([
            {"messages": [{"role": "user", "content": "질문만"}]},
            {"messages": [{"role": "user", "content": "한국어 질문입니다"}, {"role": "assistant", "content": "한국어 답변입니다"}]},
        ])
        filtered = filter_dataset(ds)
        assert len(filtered) == 1
