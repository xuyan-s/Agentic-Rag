"""
Prompt 模板加载器单元测试

测试范围：
- PromptLoader: 文件系统加载、内存加载、模板渲染
- 内置模板: intent_classifier, question_rewrite, answer_chat_kb
"""

import pytest
from pathlib import Path

from ragent.core.prompt.loader import (
    PromptLoader,
    get_builtin_prompt_loader,
    BUILTIN_TEMPLATES,
)


class TestPromptLoader:
    """测试 Prompt 加载器"""

    def test_from_dict(self):
        """从字典创建加载器"""
        loader = PromptLoader.from_dict({"test": "Hello {{ name }}"})
        result = loader.render("test", name="World")
        assert result == "Hello World"

    def test_render_string(self):
        """直接渲染字符串"""
        loader = PromptLoader()
        result = loader.render_string("Value: {{ value }}", value=42)
        assert result == "Value: 42"

    def test_render_with_condition(self):
        """渲染带条件的模板"""
        template = "{% if flag %}Yes{% else %}No{% endif %}"
        loader = PromptLoader.from_dict({"cond": template})

        assert loader.render("cond", flag=True) == "Yes"
        assert loader.render("cond", flag=False) == "No"

    def test_render_with_loop(self):
        """渲染带循环的模板"""
        template = "{% for item in items %}{{ item }}{% endfor %}"
        loader = PromptLoader.from_dict({"loop": template})

        result = loader.render("loop", items=["a", "b", "c"])
        assert result == "abc"

    def test_list_templates(self):
        """列出模板"""
        loader = PromptLoader.from_dict({"a": "1", "b": "2"})
        templates = loader.list_templates()
        assert "a" in templates
        assert "b" in templates

    def test_template_not_found(self):
        """模板不存在时抛出异常"""
        loader = PromptLoader.from_dict({})
        with pytest.raises(Exception):
            loader.render("nonexistent")


class TestBuiltinTemplates:
    """测试内置模板"""

    def test_all_templates_exist(self):
        """所有内置模板都存在"""
        expected = [
            "intent_classifier",
            "question_rewrite",
            "answer_chat_kb",
            "conversation_summary",
            "guidance_prompt",
        ]
        for name in expected:
            assert name in BUILTIN_TEMPLATES

    def test_intent_classifier_render(self):
        """意图分类模板渲染"""
        loader = get_builtin_prompt_loader()
        intents = [
            {"name": "product", "description": "产品咨询"},
            {"name": "support", "description": "售后支持"},
        ]
        result = loader.render(
            "intent_classifier",
            query="这个产品怎么用？",
            intents=intents,
            history=[],
        )
        assert "产品咨询" in result
        assert "这个产品怎么用？" in result
        assert "JSON" in result

    def test_question_rewrite_render(self):
        """问题重写模板渲染"""
        loader = get_builtin_prompt_loader()
        history = [{"role": "user", "content": "你好"}]
        result = loader.render(
            "question_rewrite",
            query="它多少钱？",
            history=history,
        )
        assert "它多少钱？" in result
        assert "对话历史" in result

    def test_answer_chat_kb_render(self):
        """知识库回答模板渲染"""
        loader = get_builtin_prompt_loader()
        chunks = [{"content": "产品售价 199 元"}]
        result = loader.render(
            "answer_chat_kb",
            query="多少钱？",
            chunks=chunks,
        )
        assert "产品售价 199 元" in result
        assert "多少钱？" in result
        assert "参考资料" in result

    def test_conversation_summary_render(self):
        """会话摘要模板渲染"""
        loader = get_builtin_prompt_loader()
        messages = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "您好"},
        ]
        result = loader.render("conversation_summary", messages=messages)
        assert "你好" in result
        assert "您好" in result

    def test_guidance_prompt_render(self):
        """引导提示模板渲染"""
        loader = get_builtin_prompt_loader()
        intents = [{"name": "a", "display_name": "选项A", "description": "描述A"}]
        result = loader.render(
            "guidance_prompt",
            query="测试",
            candidate_intents=intents,
        )
        assert "测试" in result
        assert "描述A" in result
