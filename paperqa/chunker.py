"""语义分块：按段落聚合，控制 token 上限与重叠（第 2 份任务改进版）。

三项改进：
1. 页码锚点：每块带 page / page_anchor / metadata，可反查原文页码与页内序号；
2. 表格原子成块：解析出的表格整块输出，不参与长度切分，避免表格被切断；
3. chunk size / overlap 可配置：默认从 Settings（环境变量）读取，调用方可覆盖。

返回块结构（兼容旧字段 id/page/text，新增可追溯字段）：
    {id, text, page, page_anchor, type, token_count, metadata}
"""
import re

from .config import settings as _default_settings


def _approx_tokens(text: str) -> int:
    """粗估 token 数：英文约 4 字符/token，中文约 1.5 字符/token。"""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cjk
    return int(cjk / 1.5 + other / 4)


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _resolve_params(max_tokens, overlap_tokens, settings) -> tuple[int, int]:
    """参数优先级：显式传参 > Settings > 代码默认值 800/80。"""
    cfg = settings or _default_settings
    mt = cfg.chunk_max_tokens if max_tokens is None else max_tokens
    ot = cfg.chunk_overlap_tokens if overlap_tokens is None else overlap_tokens
    return int(mt), int(ot)


def _split_long_text(text: str, max_tokens: int) -> list[str]:
    """超长单段兜底切分：修复原版「单段落超过上限也不切」的问题。"""
    units = [u.strip() for u in re.split(r"(?<=[.!?。！？])\s+|\n", text) if u.strip()]
    if not units:
        return []
    out: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for u in units:
        ut = _approx_tokens(u)
        if ut > max_tokens:  # 单句仍超长：按比例硬切
            if buf:
                out.append(" ".join(buf))
                buf, buf_tokens = [], 0
            chars_per_token = max(1.0, len(u) / max(1, _approx_tokens(u)))
            step = max(1, int(max_tokens * chars_per_token))
            for k in range(0, len(u), step):
                out.append(u[k : k + step].strip())
            continue
        if buf and buf_tokens + ut > max_tokens:
            out.append(" ".join(buf))
            buf, buf_tokens = [], 0
        buf.append(u)
        buf_tokens += ut
    if buf:
        out.append(" ".join(buf))
    return [x for x in out if x]


def _carry_overlap(cur: list[str], overlap_tokens: int) -> tuple[list[str], int]:
    overlap: list[str] = []
    ot = 0
    for p in reversed(cur):
        pt = _approx_tokens(p)
        if ot + pt > overlap_tokens:
            break
        overlap.insert(0, p)
        ot += pt
    return overlap, ot


def _make_chunk(
    text: str, page: int, chunk_id: int, block_type: str, anchor: str, extra: dict | None = None
) -> dict:
    tokens = _approx_tokens(text)
    metadata = {
        "page": page,
        "page_anchor": anchor,
        "type": block_type,
        "token_count": tokens,
    }
    if extra:
        metadata.update(extra)
    return {
        "id": chunk_id,
        "text": text,
        "page": page,
        "page_anchor": anchor,
        "type": block_type,
        "token_count": tokens,
        "metadata": metadata,
    }


def chunk_pages(
    pages: list[dict],
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
    settings=None,
    include_tables: bool = True,
) -> list[dict]:
    """把每页文本切成带页码锚点的块。返回 [{id,text,page,page_anchor,type,token_count,metadata}]。

    - max_tokens / overlap_tokens 可从 Settings 读取或调用方显式覆盖；
    - include_tables=False 可关闭表格独立成块（回退为纯正文分块），便于对比实验。
    """
    max_tokens, overlap_tokens = _resolve_params(max_tokens, overlap_tokens, settings)
    chunks: list[dict] = []
    chunk_id = 0

    for page in pages:
        pno = int(page["page"])

        # 表格块：原子输出，整表不切分，带独立锚点 p{page}-t{n}
        if include_tables:
            for ti, table in enumerate(page.get("tables", []), 1):
                ttext = (table.get("text") or "").strip()
                if not ttext:
                    continue
                anchor = f"p{pno}-t{ti}"
                chunks.append(_make_chunk(
                    ttext, pno, chunk_id, "table", anchor,
                    {
                        "row_count": table.get("row_count"),
                        "col_count": table.get("col_count"),
                        "detect_method": table.get("method"),
                        "bbox": table.get("bbox"),
                    },
                ))
                chunk_id += 1

        # 正文块：段落聚合 + 重叠，锚点 p{page}-c{n}
        paragraphs: list[str] = []
        for para in _split_paragraphs(page.get("text", "")):
            paragraphs.extend(_split_long_text(para, max_tokens))
        cur: list[str] = []
        cur_tokens = 0
        text_chunk_no = 0
        for para in paragraphs:
            pt = _approx_tokens(para)
            if cur and cur_tokens + pt > max_tokens:
                text_chunk_no += 1
                anchor = f"p{pno}-c{text_chunk_no}"
                chunks.append(_make_chunk("\n\n".join(cur), pno, chunk_id, "text", anchor))
                chunk_id += 1
                cur, cur_tokens = _carry_overlap(cur, overlap_tokens)
            cur.append(para)
            cur_tokens += pt
        if cur:
            text_chunk_no += 1
            anchor = f"p{pno}-c{text_chunk_no}"
            chunks.append(_make_chunk("\n\n".join(cur), pno, chunk_id, "text", anchor))
            chunk_id += 1

    return chunks
