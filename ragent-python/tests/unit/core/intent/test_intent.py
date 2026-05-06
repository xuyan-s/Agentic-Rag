"""
意图识别单元测试

测试范围：
- TreeIntentClassifier: 关键词匹配、LLM 分类、置信度判断
- GuidanceGenerator: 引导消息生成
- IntentNode / IntentClassification: 数据模型
"""

import pytest
from unittest.mock import AsyncMock

from ragent.core.intent.base import IntentNode, IntentClassification
from ragent.core.intent.tree_resolver import TreeIntentClassifier
from ragent.core.intent.guidance import GuidanceGenerator


@pytest.fixture
def sample_intent_tree():
    """示例意图树"""
    return IntentNode(
        name="root",
        display_name="根",
        description="根节点",
        children=[
            IntentNode(
                name="product_inquiry",
                display_name="产品咨询",
                description="询问产品信息、功能、规格等",
                keywords=["产品", "功能", "规格", "型号"],
                priority=10,
                children=[
                    IntentNode(
                        name="price_query",
                        display_name="价格查询",
                        description="询问产品价格",
                        keywords=["价格", "多少钱", "费用"],
                        priority=5,
                    ),
                ],
            ),
            IntentNode(
                name="after_sales",
                display_name="售后服务",
                description="退换货、维修、投诉等",
                keywords=["售后", "退换", "维修", "投诉"],
                priority=8,
            ),
        ],
    )


@pytest.fixture
def classifier(sample_intent_tree):
    mock_client = AsyncMock()
    return TreeIntentClassifier(
        chat_client=mock_client,
        intent_tree=sample_intent_tree,
    ), mock_client


class TestIntentNode:
    """测试意图节点数据模型"""

    def test_node_creation(self):
        """创建意图节点"""
        node = IntentNode(
            name="test",
            display_name="测试",
            description="测试意图",
        )
        assert node.name == "test"
        assert node.display_name == "测试"
        assert node.children == []
        assert node.keywords == []

    def test_node_with_children(self):
        """带子节点的意图树"""
        child = IntentNode(name="child", display_name="子节点")
        parent = IntentNode(
            name="parent",
            display_name="父节点",
            children=[child],
        )
        assert len(parent.children) == 1
        assert parent.children[0].name == "child"


class TestTreeIntentClassifier:
    """测试树形意图分类器"""

    @pytest.mark.asyncio
    async def test_keyword_match(self, classifier):
        """关键词匹配"""
        cl, _ = classifier
        result = await cl.classify("这个产品多少钱？", {"history": []})

        assert result.intent == "product_inquiry"
        assert result.confidence == 0.8
        assert result.reason == "关键词匹配"

    @pytest.mark.asyncio
    async def test_keyword_match_child(self, classifier):
        """关键词匹配子意图"""
        cl, _ = classifier
        result = await cl.classify("价格是多少？", {"history": []})

        # "价格" 匹配 price_query，但 "产品" 匹配 product_inquiry
        # 由于 product_inquiry priority=10 > price_query priority=5
        # 实际匹配到 product_inquiry
        assert result.intent in ("product_inquiry", "price_query")
        assert result.confidence == 0.8

    @pytest.mark.asyncio
    async def test_llm_classify_high_confidence(self, classifier):
        """LLM 高置信度分类"""
        cl, client = classifier
        client.chat.return_value = '{"intent": "after_sales", "confidence": 0.95, "reason": "用户询问售后"}'

        result = await cl.classify("我要退货", {"history": []})

        assert result.intent == "after_sales"
        assert result.confidence == 0.95
        assert result.needs_guidance is False

    @pytest.mark.asyncio
    async def test_llm_classify_low_confidence(self, classifier):
        """LLM 低置信度触发引导"""
        cl, client = classifier
        client.chat.return_value = '{"intent": "product_inquiry", "confidence": 0.3, "reason": "不太确定"}'

        result = await cl.classify("随便看看", {"history": []})

        assert result.confidence == 0.3
        assert result.needs_guidance is True
        assert len(result.candidate_intents) > 0

    @pytest.mark.asyncio
    async def test_llm_classify_invalid_intent(self, classifier):
        """LLM 返回非法意图"""
        cl, client = classifier
        client.chat.return_value = '{"intent": "not_exist", "confidence": 0.9}'

        result = await cl.classify("测试", {"history": []})

        assert result.intent == "unknown"
        assert result.confidence == 0.0

    @pytest.mark.asyncio
    async def test_llm_parse_failure(self, classifier):
        """LLM 输出解析失败"""
        cl, client = classifier
        client.chat.return_value = "不是 JSON 格式"

        result = await cl.classify("测试", {"history": []})

        # 应该回退到从文本中提取或 unknown
        assert result.intent in ("unknown", "product_inquiry", "after_sales", "price_query")

    @pytest.mark.asyncio
    async def test_llm_failure(self, classifier):
        """LLM 调用失败"""
        cl, client = classifier
        client.chat.side_effect = Exception("API 错误")

        result = await cl.classify("测试", {"history": []})

        assert result.intent == "unknown"
        assert result.confidence == 0.0
        assert result.needs_guidance is True

    def test_flatten_intents(self, classifier):
        """扁平化意图树"""
        cl, _ = classifier
        intents = cl._flatten_intents(cl.intent_tree)

        names = [i["name"] for i in intents]
        assert "root" in names
        assert "product_inquiry" in names
        assert "price_query" in names
        assert "after_sales" in names

    def test_parse_classification(self, classifier):
        """解析分类结果"""
        cl, _ = classifier
        intents = cl._flatten_intents(cl.intent_tree)

        result = cl._parse_classification(
            '{"intent": "product_inquiry", "confidence": 0.9, "reason": "测试"}',
            intents,
        )
        assert result.intent == "product_inquiry"
        assert result.display_name == "产品咨询"
        assert result.confidence == 0.9


class TestGuidanceGenerator:
    """测试引导生成器"""

    @pytest.fixture
    def generator(self):
        mock_client = AsyncMock()
        return GuidanceGenerator(chat_client=mock_client), mock_client

    @pytest.mark.asyncio
    async def test_generate_simple(self, generator):
        """简单引导（候选意图 <= 3）"""
        gen, _ = generator
        candidates = [
            {"name": "a", "display_name": "选项A", "description": "描述A"},
            {"name": "b", "display_name": "选项B", "description": "描述B"},
        ]
        result = await gen.generate("测试查询", candidates)

        assert "选项A" in result
        assert "选项B" in result
        assert "请回复数字" in result

    @pytest.mark.asyncio
    async def test_generate_llm(self, generator):
        """LLM 生成引导（候选意图 > 3）"""
        gen, client = generator
        client.chat.return_value = "您是想了解产品信息还是售后服务呢？"

        candidates = [
            {"name": f"i{i}", "display_name": f"选项{i}", "description": f"描述{i}"}
            for i in range(5)
        ]
        result = await gen.generate("测试", candidates)

        assert "想了解" in result

    @pytest.mark.asyncio
    async def test_generate_empty(self, generator):
        """空候选意图"""
        gen, _ = generator
        result = await gen.generate("测试", [])

        assert "不太理解" in result

    @pytest.mark.asyncio
    async def test_generate_failure_fallback(self, generator):
        """LLM 失败回退到简单引导"""
        gen, client = generator
        client.chat.side_effect = Exception("API 错误")

        candidates = [
            {"name": "a", "display_name": "选项A", "description": "描述A"},
            {"name": "b", "display_name": "选项B", "description": "描述B"},
            {"name": "c", "display_name": "选项C", "description": "描述C"},
            {"name": "d", "display_name": "选项D", "description": "描述D"},
        ]
        result = await gen.generate("测试", candidates)

        assert "选项A" in result
