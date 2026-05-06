"""
Prompt 模板加载与渲染

基于 Jinja2 的 Prompt 模板管理，支持：
- 从文件加载模板
- 从字符串直接创建模板
- 变量渲染和过滤器
- 模板缓存避免重复解析
"""

import logging
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, BaseLoader, DictLoader

logger = logging.getLogger(__name__)


class PromptLoader:
    """
    Prompt 模板加载器

    支持两种加载方式：
    1. 文件系统加载：从指定目录加载 .j2 模板文件
    2. 内存加载：从字典直接注册模板字符串

    使用方式：
        # 文件系统方式
        loader = PromptLoader(templates_dir="src/ragent/core/prompt/templates")
        prompt = loader.render("intent_classifier.j2", query="你好", history=[])

        # 内存方式
        loader = PromptLoader.from_dict({"test": "Hello {{ name }}"})
        prompt = loader.render("test", name="World")
    """

    def __init__(self, templates_dir: Optional[str | Path] = None):
        """
        初始化 Prompt 加载器

        Args:
            templates_dir: 模板文件目录路径，None 则使用内存模式
        """
        if templates_dir:
            self.templates_dir = Path(templates_dir)
            self.env = Environment(
                loader=FileSystemLoader(str(self.templates_dir)),
                trim_blocks=True,
                lstrip_blocks=True,
            )
            logger.info("prompt_loader_filesystem: dir=%s", self.templates_dir)
        else:
            self.templates_dir = None
            self.env = Environment(
                loader=BaseLoader(),
                trim_blocks=True,
                lstrip_blocks=True,
            )
            logger.info("prompt_loader_memory_mode")

    @classmethod
    def from_dict(cls, templates: dict[str, str]) -> "PromptLoader":
        """
        从字典创建内存模板加载器

        Args:
            templates: 模板名称 -> 模板内容的映射

        Returns:
            PromptLoader 实例
        """
        instance = cls.__new__(cls)
        instance.templates_dir = None
        instance.env = Environment(
            loader=DictLoader(templates),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        logger.info("prompt_loader_from_dict: templates=%d", len(templates))
        return instance

    def render(self, template_name: str, **kwargs) -> str:
        """
        渲染模板

        Args:
            template_name: 模板名称（文件名或字典键）
            **kwargs: 模板变量

        Returns:
            渲染后的字符串

        Raises:
            TemplateNotFound: 模板不存在
        """
        template = self.env.get_template(template_name)
        result = template.render(**kwargs)
        logger.debug("prompt_rendered: template=%s vars=%s", template_name, list(kwargs.keys()))
        return result

    def render_string(self, template_string: str, **kwargs) -> str:
        """
        直接渲染模板字符串（不经过文件加载）

        Args:
            template_string: Jinja2 模板字符串
            **kwargs: 模板变量

        Returns:
            渲染后的字符串
        """
        from jinja2 import Template
        template = Template(template_string, trim_blocks=True, lstrip_blocks=True)
        return template.render(**kwargs)

    def list_templates(self) -> list[str]:
        """
        列出所有可用模板

        Returns:
            模板名称列表
        """
        return self.env.list_templates()


# 内置 Prompt 模板（内存模式兜底）
BUILTIN_TEMPLATES = {
    "intent_classifier": """你是一个意图分类助手。请分析用户的查询，判断其意图类别。

可用意图类别：
{% for intent in intents %}
- {{ intent.name }}: {{ intent.description }}
{% endfor %}

用户查询：{{ query }}

{% if history %}
对话历史：
{% for msg in history %}
{{ msg.role }}: {{ msg.content }}
{% endfor %}
{% endif %}

请输出 JSON 格式：
{
  "intent": "意图名称",
  "confidence": 0.95,
  "reason": "判断理由"
}""",

    "question_rewrite": """你是一个查询重写助手。请根据对话历史，将用户的最新查询重写为独立、完整的查询。

规则：
1. 如果查询包含指代词（如"它"、"这个"），请替换为具体实体
2. 如果查询依赖上文，请补充完整上下文
3. 保持查询的原始意图不变
4. 如果查询已经独立完整，则无需修改

对话历史：
{% for msg in history %}
{{ msg.role }}: {{ msg.content }}
{% endfor %}

用户最新查询：{{ query }}

请直接输出重写后的查询，不要添加任何解释。""",

    "answer_chat_kb": """你是一个专业的客服助手。请根据提供的参考资料回答用户问题。

参考资料：
{% for chunk in chunks %}
[{{ loop.index }}] {{ chunk.content }}
{% endfor %}

用户问题：{{ query }}

要求：
1. 基于参考资料回答，不要编造信息
2. 如果参考资料不足，请明确告知用户
3. 回答要简洁、准确、有帮助
4. 可以适当引用参考资料的编号

请给出你的回答：""",

    "conversation_summary": """请对以下对话生成简洁摘要：

{% for msg in messages %}
{{ msg.role }}: {{ msg.content }}
{% endfor %}

摘要要求：
1. 保留用户的核心需求和关键信息
2. 保留系统已提供的解决方案
3. 控制在 200 字以内
4. 直接输出摘要内容""",

    "guidance_prompt": """用户查询意图不够明确，请生成引导提示帮助用户澄清需求。

用户查询：{{ query }}
可能的意图：
{% for intent in candidate_intents %}
- {{ intent.name }}: {{ intent.description }}
{% endfor %}

请生成友好的引导消息，帮助用户选择或澄清意图。消息要简洁、友好、有指导性。""",
}


def get_builtin_prompt_loader() -> PromptLoader:
    """获取内置模板加载器（无需文件系统）"""
    return PromptLoader.from_dict(BUILTIN_TEMPLATES)
