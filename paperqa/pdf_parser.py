"""PDF 解析。

改进（第 2 份任务）：
- 保留按页提取的纯文本（text 为去掉表格后的正文，full_text 为原始全文）；
- 识别页内表格区域并单独返回，供 chunker 原子成块，避免表格被切断或与正文混块；
- 表格识别双策略：PyMuPDF 原生 find_tables（线框）+ 管道符文本兜底（无框表格）。

保留原接口 parse_pdf(path) -> list[dict]，新增字段对旧调用方向后兼容。
"""
import re

import pymupdf as fitz  # PyMuPDF（新版统一入口名，避免 fitz 弃用警告）

# 表格行判定：至少 2 个管道符（3 列）且有一定长度，避免把普通文本中的 | 误判为表格
_PIPE_ROW_MIN_COLS = 2
_PIPE_ROW_MIN_LEN = 8


def _is_pipe_row(line: str) -> bool:
    s = line.strip()
    return s.count("|") >= _PIPE_ROW_MIN_COLS and len(s) >= _PIPE_ROW_MIN_LEN


def _text_table_regions(lines: list[str], min_rows: int) -> list[dict]:
    """文本兜底：扫描连续的管道符行，视为表格区域。"""
    regions: list[dict] = []
    i = 0
    while i < len(lines):
        if _is_pipe_row(lines[i]):
            j = i
            while j + 1 < len(lines) and _is_pipe_row(lines[j + 1]):
                j += 1
            if j - i + 1 >= min_rows:
                rows = [ln.strip() for ln in lines[i : j + 1]]
                regions.append({
                    "start": i, "end": j, "rows": rows,
                    "text": "\n".join(rows), "method": "pipe-text",
                })
            i = j + 1
        else:
            i += 1
    return regions


def _native_tables(page) -> list[dict]:
    """PyMuPDF 原生表格识别（线框表格）；版本不支持时安全跳过。"""
    out: list[dict] = []
    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", None)
        if tables is None:
            return out
        for t in tables:
            try:
                data = t.extract()
            except Exception:
                continue
            rows = [
                [str(c).strip() if c is not None else "" for c in row]
                for row in data if row
            ]
            rows = [r for r in rows if any(r)]
            if len(rows) < 2 or max((len(r) for r in rows), default=0) < 2:
                continue
            out.append({
                "bbox": tuple(float(x) for x in t.bbox),
                "rows": rows,
                "text": "\n".join(" | ".join(r) for r in rows),
                "method": "pymupdf-lines",
            })
    except Exception:
        pass
    return out


def _norm_head(text: str) -> str:
    """取首行前 24 个归一化字符，用于两种识别结果去重。"""
    first = text.splitlines()[0] if text else ""
    return re.sub(r"\s+", " ", first).strip()[:24]


def _shape(rows: list[str]) -> tuple[int, int]:
    if not rows:
        return 0, 0
    cols = max((r.count("|") + 1 for r in rows), default=0)
    return len(rows), cols


def _find_tables(page, raw_text: str, min_rows: int) -> tuple[list[dict], set[int]]:
    """返回 (表格列表, 属于表格的文本行号集合)。"""
    lines = raw_text.splitlines()
    regions = _text_table_regions(lines, min_rows)
    native = _native_tables(page)
    tables: list[dict] = []
    table_line_idx: set[int] = set()

    for r in regions:
        table_line_idx.update(range(r["start"], r["end"] + 1))
        rows, cols = _shape(r["rows"])
        bbox = None
        method = r["method"]
        key = _norm_head(r["text"])
        for nt in native:
            if key and _norm_head(nt["text"]).startswith(key[:12]):
                bbox = nt["bbox"]
                method = "pymupdf-lines+pipe-text"
                break
        tables.append({
            "text": r["text"], "bbox": bbox,
            "row_count": rows, "col_count": cols, "method": method,
        })

    # 原生识别到、但文本兜底未覆盖的表格（无 | 分隔的线框表格）
    for nt in native:
        key = _norm_head(nt["text"])
        covered = any(key and key in re.sub(r"\s+", " ", t["text"])[:200] for t in tables)
        if not covered:
            tables.append({
                "text": nt["text"], "bbox": nt["bbox"],
                "row_count": len(nt["rows"]),
                "col_count": max((len(r) for r in nt["rows"]), default=0),
                "method": nt["method"],
            })
    return tables, table_line_idx


def parse_pdf(
    path: str, detect_tables: bool = True, table_min_rows: int = 3
) -> list[dict]:
    """解析 PDF，返回 [{page: int, text: str, full_text: str, tables: list[dict]}]。

    page 为 1-based 页码；text 为移除表格后的正文；full_text 为原始整页文本；
    tables 为 [{text, bbox, row_count, col_count, method}]，供分块阶段原子成块。
    """
    pages: list[dict] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            raw = page.get_text("text").strip()
            if not raw:
                continue
            tables: list[dict] = []
            table_line_idx: set[int] = set()
            if detect_tables:
                tables, table_line_idx = _find_tables(page, raw, table_min_rows)
            body = "\n".join(
                ln for k, ln in enumerate(raw.splitlines()) if k not in table_line_idx
            ).strip()
            pages.append({
                "page": i + 1,
                "text": body,
                "full_text": raw,
                "tables": tables,
            })
    return pages
