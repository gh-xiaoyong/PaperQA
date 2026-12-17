"""查询改写 + 意图分类：一次 LLM 调用完成两件事。

1. intent 分类：extractive（提取型，答案在原文某处）| analytical（推理型，需跨片段归纳）；
2. queries 改写：口语化 → 检索友好；中文问题追加英文变体；
   推理型追加「信号扩展」变体（论文实际会出现的表述：limitation/future work/scope 等）；
   论文检索特征命中时追加「按表名 / 按公式 / 按实验设置」三类变体。

任何失败都优雅降级：intent=extractive + 原始查询，不阻断问答。
改动边界：仅 query_rewriter.py 与 prompts.py 两个文件（分工文档第 4 份要求）；
提示词常量 REWRITE_SYSTEM 已归入 prompts.py，本文件保留同名导入以兼容下游引用；
RewriteResult(intent, queries) 返回结构保持不变，便于单独回滚。
"""
import json
import re
from dataclasses import dataclass

from .llm import LLM
from .prompts import REWRITE_SYSTEM  # 提示词统一归口 prompts.py（分工文档要求）；保留同名导出

# 改写/分类是机械任务：GLM 网关要求显式低档思考，避免每次改写都深度思考拖慢响应
REWRITE_EXTRA_BODY = {"thinking": {"type": "enabled", "level": "low"}}

# 三类学术检索变体的领域词：用于「明显偏离原意」的兜底判定。
# 依据：retriever.tokenize() 仅保留 [a-z0-9]+ 与中文分词，符号 / 公式编号会被丢弃，
# 因此合法变体必然落在这些论文常见表述附近。
ACADEMIC_HINTS = (
    "table", "figure", "equation", "eq.", "formula", "loss", "objective",
    "dataset", "baseline", "hyperparameter", "batch", "ablation", "accuracy",
    "auc", "evaluation", "experiment", "setup", "method", "result", "limitation",
    "scope", "sample", "token", "chunk", "retriev", "rerank", "embedding",
    "论文", "表格", "公式", "损失", "数据集", "基线", "实验", "准确率", "参数",
    "方法", "结果", "局限", "分块", "检索", "重排", "消融", "设置",
)


@dataclass
class RewriteResult:
    intent: str  # "extractive" | "analytical"
    queries: list[str]  # 首个元素恒为原始查询


class QueryRewriter:
    def __init__(self, llm: LLM):
        self.llm = llm
        # 降级可观测：挂在实例上，不进 RewriteResult，避免改变下游依赖的返回结构
        self.last_fallback = False
        self.last_rejects: list[str] = []

    def rewrite(self, query: str, max_variants: int = 6) -> RewriteResult:
        """返回意图分类 + 改写查询列表（首个元素恒为原始查询）。

        max_variants 含原始查询，故实际变体名额为 max_variants - 1；
        由 4 放宽到 6，保证三类学术变体不被 queries[:max_variants] 截断。
        """
        queries = [query]
        intent = "extractive"
        self.last_fallback = False
        self.last_rejects = []
        try:
            raw = self.llm.chat(REWRITE_SYSTEM, query, temperature=0.0, extra_body=REWRITE_EXTRA_BODY)
            intent, parsed = self._parse(raw)
            if not parsed:
                self.last_fallback = True
            for q in parsed:
                q = q.strip()
                if not q or q in queries:
                    continue
                if not self._is_faithful(query, q):
                    self.last_rejects.append(q)
                    continue  # 明显偏离原意 → 只丢弃该变体，原问题仍在 queries[0]
                queries.append(q)
            if len(queries) == 1 and parsed:
                self.last_fallback = True  # 有改写但全被拒 → 实际已降级
        except Exception:
            intent = "extractive"
            self.last_fallback = True  # 改写/分类失败 → 降级为提取型 + 原始查询
        return RewriteResult(intent=intent, queries=queries[:max_variants])

    @staticmethod
    def _is_faithful(original: str, variant: str) -> bool:
        """判断改写变体是否「明显偏离原意」（保守启发式，宁可少一个变体也不错放）。

        1) 结构校验：非空、不重复原句、不过长、无换行、非回答式句子；
        2) 原意锚点：原问题里的数字或英文术语至少保留一个（跨语言稳定的锚点）；
           未保留锚点时，若变体命中 ACADEMIC_HINTS 仍视为合法的专业化变体
           （按表名 / 按公式 / 按实验设置 三类模板天然命中，避免误杀）；
        3) 领域相关性：完全不含学术检索词且不含锚点的跑偏内容一律拒绝。
        """
        if not variant or variant == original:
            return False
        low = variant.lower()
        if len(variant) > 160 or "\n" in variant:
            return False
        if variant.startswith(("论文中", "根据论文", "答案是", "答：", "The answer is")):
            return False
        nums = set(re.findall(r"\d+", original))
        terms = {t.lower() for t in re.findall(r"[A-Za-z]{3,}", original)}
        anchors = nums | terms
        v_nums = set(re.findall(r"\d+", variant))
        v_terms = {t.lower() for t in re.findall(r"[A-Za-z]{3,}", variant)}
        kept_anchor = bool(v_nums & nums) or bool(v_terms & terms)
        has_hint = any(h in low for h in ACADEMIC_HINTS)
        if anchors:
            return kept_anchor or has_hint
        # 原问题无数字 / 英文术语（纯中文口语）：至少要求命中一个学术检索词
        return has_hint

    @staticmethod
    def _parse(raw: str) -> tuple[str, list[str]]:
        """解析 {"intent", "queries"} 对象；兼容旧版裸数组输出。"""
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    intent = obj.get("intent", "extractive")
                    intent = intent if intent in ("extractive", "analytical") else "extractive"
                    queries = [q for q in obj.get("queries", []) if isinstance(q, str)]
                    return intent, queries
            except Exception:
                pass
        m = re.search(r"\[.*\]", raw, re.S)
        if m:
            try:
                arr = json.loads(m.group(0))
                if isinstance(arr, list):
                    return "extractive", [q for q in arr if isinstance(q, str)]
            except Exception:
                pass
        return "extractive", []
