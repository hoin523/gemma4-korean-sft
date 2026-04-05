"""
format_to_chat 7가지 포맷 변환 테스트.
데이터 포맷 변환 오류는 12시간 학습 낭비로 이어지므로 반드시 사전 검증.
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.data_utils import format_to_chat, FORMAT_MAP


class TestUsrBotFormat:
    """<usr> / <bot> 태그 형식 (open-korean-instructions)"""

    def test_basic_conversion(self):
        row = {"text": "<usr> 안녕하세요 <bot> 안녕하세요! 무엇을 도와드릴까요?"}
        result = format_to_chat(row, "usr_bot")
        assert len(result["messages"]) == 2
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][0]["content"] == "안녕하세요"
        assert result["messages"][1]["role"] == "assistant"
        assert "도와드릴까요" in result["messages"][1]["content"]

    def test_empty_text(self):
        row = {"text": ""}
        result = format_to_chat(row, "usr_bot")
        assert result["messages"] == []

    def test_missing_bot_tag(self):
        row = {"text": "<usr> 안녕하세요"}
        result = format_to_chat(row, "usr_bot")
        assert result["messages"] == []

    def test_output_field_fallback(self):
        row = {"output": "<usr> 질문 <bot> 답변"}
        result = format_to_chat(row, "usr_bot")
        assert len(result["messages"]) == 2

    def test_multi_turn(self):
        row = {"text": "<usr> 질문1 <bot> 답변1 <usr> 질문2 <bot> 답변2"}
        result = format_to_chat(row, "usr_bot")
        assert len(result["messages"]) == 4
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][1]["role"] == "assistant"
        assert result["messages"][2]["role"] == "user"
        assert result["messages"][3]["role"] == "assistant"

    def test_trailing_user_trimmed(self):
        row = {"text": "<usr> 질문1 <bot> 답변1 <usr> 질문2"}
        result = format_to_chat(row, "usr_bot")
        assert len(result["messages"]) == 2
        assert result["messages"][-1]["role"] == "assistant"


class TestInstructionOutputFormat:
    """instruction / output 형식 (KoAlpaca)"""

    def test_basic_conversion(self):
        row = {"instruction": "파이썬이란?", "output": "프로그래밍 언어입니다."}
        result = format_to_chat(row, "instruction_output")
        assert len(result["messages"]) == 2
        assert result["messages"][0]["content"] == "파이썬이란?"
        assert result["messages"][1]["content"] == "프로그래밍 언어입니다."

    def test_empty_instruction(self):
        row = {"instruction": "", "output": "답변"}
        result = format_to_chat(row, "instruction_output")
        assert result["messages"] == []

    def test_empty_output(self):
        row = {"instruction": "질문", "output": ""}
        result = format_to_chat(row, "instruction_output")
        assert result["messages"] == []

    def test_none_values(self):
        row = {"instruction": None, "output": None}
        result = format_to_chat(row, "instruction_output")
        assert result["messages"] == []


class TestPromptAnswerFormat:
    """prompt / answer 형식"""

    def test_basic_conversion(self):
        row = {"prompt": "수도는?", "answer": "서울입니다."}
        result = format_to_chat(row, "prompt_answer")
        assert len(result["messages"]) == 2
        assert result["messages"][0]["content"] == "수도는?"

    def test_empty_prompt(self):
        row = {"prompt": "", "answer": "서울"}
        result = format_to_chat(row, "prompt_answer")
        assert result["messages"] == []


class TestBodyAnswerFormat:
    """body / answer 형식 (korean_textbooks)"""

    def test_basic_conversion(self):
        row = {"body": "경제학 개론에서...", "answer": "수요와 공급의 법칙입니다."}
        result = format_to_chat(row, "body_answer")
        assert len(result["messages"]) == 2
        assert result["messages"][0]["role"] == "user"

    def test_empty_body(self):
        row = {"body": "", "answer": "답변"}
        result = format_to_chat(row, "body_answer")
        assert result["messages"] == []


class TestConversationFormat:
    """conversation list 형식 (korean_safe_conversation)"""

    def test_basic_conversion(self):
        row = {
            "conversation": [
                {"role": "user", "content": "안녕하세요"},
                {"role": "assistant", "content": "안녕하세요!"},
            ]
        }
        result = format_to_chat(row, "conversation")
        assert len(result["messages"]) == 2

    def test_multi_turn(self):
        row = {
            "conversation": [
                {"role": "user", "content": "질문1"},
                {"role": "assistant", "content": "답변1"},
                {"role": "user", "content": "질문2"},
                {"role": "assistant", "content": "답변2"},
            ]
        }
        result = format_to_chat(row, "conversation")
        assert len(result["messages"]) == 4

    def test_empty_conversation(self):
        row = {"conversation": []}
        result = format_to_chat(row, "conversation")
        assert result["messages"] == []

    def test_non_list_conversation(self):
        row = {"conversation": "not a list"}
        result = format_to_chat(row, "conversation")
        assert result["messages"] == []

    def test_alternative_role_names(self):
        row = {
            "conversation": [
                {"role": "human", "content": "질문"},
                {"role": "gpt", "content": "답변"},
            ]
        }
        result = format_to_chat(row, "conversation")
        assert len(result["messages"]) == 2
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][1]["role"] == "assistant"

    def test_empty_content_filtered(self):
        row = {
            "conversation": [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": "답변"},
            ]
        }
        result = format_to_chat(row, "conversation")
        assert len(result["messages"]) == 1  # empty user content filtered


class TestTitleTextFormat:
    """title / text 형식 (wikipedia-korean) -> instruction 합성"""

    def test_basic_conversion(self):
        row = {"title": "대한민국", "text": "대한민국은 동아시아에 위치한 나라입니다."}
        result = format_to_chat(row, "title_text")
        assert len(result["messages"]) == 2
        assert "대한민국에 대해" in result["messages"][0]["content"]
        assert "동아시아" in result["messages"][1]["content"]

    def test_empty_title(self):
        row = {"title": "", "text": "내용"}
        result = format_to_chat(row, "title_text")
        assert result["messages"] == []

    def test_empty_text(self):
        row = {"title": "제목", "text": ""}
        result = format_to_chat(row, "title_text")
        assert result["messages"] == []

    def test_content_field_fallback(self):
        row = {"title": "제목", "content": "내용입니다."}
        result = format_to_chat(row, "title_text")
        assert len(result["messages"]) == 2


class TestFormatToChat:
    """format_to_chat 공통 동작"""

    def test_unknown_format_raises_error(self):
        with pytest.raises(ValueError, match="알 수 없는 데이터 포맷"):
            format_to_chat({"text": "test"}, "unknown_format")

    def test_all_formats_registered(self):
        expected_formats = [
            "usr_bot", "instruction_output", "prompt_answer",
            "body_answer", "conversation", "title_text",
        ]
        for fmt in expected_formats:
            assert fmt in FORMAT_MAP, f"FORMAT_MAP에 '{fmt}' 누락"

    def test_format_map_count(self):
        assert len(FORMAT_MAP) == 6
