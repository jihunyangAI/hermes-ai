"""실험 리포트 내보내기: 지표 · 헤르메스 해설 · 그래프(화면에서 만든 PNG)를 HTML / PDF / DOCX 한 파일로.

그래프 이미지는 프론트엔드가 Plotly로 그린 것을 PNG(base64)로 보내 준다 (서버에서 다시 그리지 않음).
파일은 <소스 폴더>/reports/ 에 저장하고, 같은 내용을 내려받기 응답으로도 돌려준다.
"""

from __future__ import annotations

import base64
import html
import io
import re
from datetime import datetime
from pathlib import Path

from . import settings
from .codegen import TASK_LABEL
from .registry import get_algorithm

FONT_DIR = Path(r"C:\Windows\Fonts")
FORMATS = {"html": "text/html; charset=utf-8", "pdf": "application/pdf",
           "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
MAX_CHARTS = 60
MAX_PNG_BYTES = 8 * 1024 * 1024

METRIC_LABEL = {
    "accuracy": "정확도", "f1_macro": "F1 (macro)", "roc_auc": "ROC AUC", "rmse": "RMSE", "mae": "MAE", "r2": "R²",
    "silhouette": "실루엣", "calinski_harabasz": "Calinski-Harabasz", "davies_bouldin": "Davies-Bouldin", "ari": "ARI", "nmi": "NMI",
    "p_value": "p값", "concordance": "C-index", "skill": "단순 예측 대비 개선", "naive_rmse": "단순 예측 RMSE", "interval_coverage": "95% 구간 적중률",
    "mape": "MAPE", "wape": "WAPE", "precision_at_k": "정밀도@K", "recall_at_k": "재현율@K", "ndcg_at_k": "NDCG@K", "hit_rate": "적중률",
    "coverage": "커버리지", "ndcg_vs_popularity": "인기 기반 대비 NDCG", "n_users": "사용자 수", "n_items": "상품 수", "n_eval_users": "검증 사용자 수",
    "density": "채워진 칸 비율", "n_rules": "규칙 수", "n_test_ratings": "숨긴 평점 수",
    "backtest_wape": "백테스트 평균 WAPE", "n_series": "시계열 수", "zero_share": "판매 0인 칸 비율",
}


class ReportError(ValueError):
    pass


def _plain(s: str) -> str:
    """해설의 **굵게** · `코드` 표시를 걷어낸 평문"""
    return re.sub(r"\*\*(.+?)\*\*|`(.+?)`", lambda m: m.group(1) or m.group(2), str(s))


def _md_html(s: str) -> str:
    t = html.escape(str(s))
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def _num(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if v != v:
            return "—"
        return f"{v:,.4g}" if abs(v) >= 1e4 or (v and abs(v) < 1e-3) else f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def _decode_png(data: str) -> bytes:
    raw = data.split(",", 1)[1] if data.startswith("data:") else data
    try:
        b = base64.b64decode(raw, validate=True)
    except (ValueError, TypeError):
        raise ReportError("그래프 이미지를 읽을 수 없습니다.") from None
    if not b.startswith(b"\x89PNG") or len(b) > MAX_PNG_BYTES:
        raise ReportError("그래프 이미지는 8MB 이하의 PNG여야 합니다.")
    from PIL import Image

    try:
        im = Image.open(io.BytesIO(b))
        ok = im.format == "PNG" and im.width * im.height <= 40_000_000
        im.verify()
    except Exception:  # noqa: BLE001 -- 깨진 PNG
        ok = False
    if not ok:
        raise ReportError("그래프 이미지를 읽을 수 없습니다 (깨졌거나 너무 큼).")
    return b


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|\x1b\[[0-9;]*m")


def _clean(s) -> str:
    """워드(XML)가 받지 않는 제어 문자 · 터미널 색 코드를 지운다"""
    return _CTRL.sub("", str(s))


# PDF용: 맑은 고딕에 없는 글자는 fpdf2가 말없이 빼므로 (− 가 빠지면 부호가 바뀜) 비슷한 글자로 바꾸고 이모지는 뺀다
_PDF_MAP = str.maketrans({0x2212: "-", 0x2248: "~", 0x2713: "v", 0x2714: "v", 0x2705: "v", 0x274C: "x", 0x26A0: "!"})
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def _pdf_text(s) -> str:
    return _EMOJI.sub("", str(s).translate(_PDF_MAP))


def build(exp: dict, dataset_name: str, charts: list[dict]) -> dict:
    """리포트에 들어갈 내용을 한 구조로 정리 (세 형식이 같은 내용을 쓴다)."""
    if not isinstance(charts, list) or not all(isinstance(c, dict) for c in charts):
        raise ReportError("그래프 목록 형식이 잘못되었습니다.")
    if len(charts) > MAX_CHARTS:
        raise ReportError(f"그래프는 {MAX_CHARTS}개까지 넣을 수 있습니다.")
    try:
        algo = get_algorithm(exp["algorithm_id"])["name"]
    except Exception:  # noqa: BLE001 -- 레지스트리에서 빠진 예전 알고리즘
        algo = exp["algorithm_id"]
    r = exp.get("result") or {}
    h = exp.get("hermes") or {}
    hp = exp.get("hyperparams") or {}
    setting = [("데이터", dataset_name), ("알고리즘", algo), ("과제", TASK_LABEL.get(exp["task"], exp["task"]))]
    if exp.get("target"):
        setting.append(("타겟", exp["target"]))
    if exp.get("features"):
        f = exp["features"]
        setting.append(("피처", ", ".join(f[:30]) + (f" 외 {len(f) - 30}개" if len(f) > 30 else "")))
    if exp.get("group_col"):
        setting.append(("그룹 열", exp["group_col"]))
    if hp:
        setting.append(("하이퍼파라미터", ", ".join(f"{k}={v}" for k, v in hp.items())))
    if r.get("n_train") is not None:
        setting.append(("학습 / 테스트 행", f"{r['n_train']:,} / {r.get('n_test', 0):,}"))
    if exp.get("cv_folds"):
        setting.append(("교차검증", f"{exp['cv_folds']}겹"))
    if exp.get("deep"):
        setting.append(("심화 진단", "켬"))
    setting.append(("실행", f"{str(exp.get('created_at') or '')[:16].replace('T', ' ')} · {exp.get('runtime_sec') or 0}초"))

    metrics = []
    test, train, base = r.get("metrics") or {}, r.get("train_metrics") or {}, r.get("baseline") or {}
    cv_mean, cv_std = (r.get("cv") or {}).get("mean") or {}, (r.get("cv") or {}).get("std") or {}
    for k, v in test.items():
        if isinstance(v, (int, float)):
            cv = f"{_num(cv_mean[k])} ± {_num(cv_std.get(k))}" if cv_mean.get(k) is not None else ""
            metrics.append((METRIC_LABEL.get(k, k), _num(v), _num(train.get(k)) if k in train else "", _num(base.get(k)) if k in base else "", cv))

    sections: list[tuple[str, list[str]]] = []
    if h.get("results"):
        sections.append(("결과 해석", h["results"]))
    if h.get("issues"):
        sections.append(("주의할 점", [f"{x['issue']} → {x['fix']}" for x in h["issues"]]))
    if h.get("limits"):
        sections.append(("한계", [f"{x['issue']} → {x['fix']}" for x in h["limits"]]))
    if h.get("tries"):
        sections.append(("다음에 해 볼 것", h["tries"]))
    if not h.get("headline") and h.get("points"):  # 예전 형식 해설
        sections.append(("해설", h["points"]))
        if h.get("suggestions"):
            sections.append(("제안", h["suggestions"]))

    imgs, total = [], 0
    for c in charts:
        png = _decode_png(str(c.get("png") or ""))
        total += len(png)
        if total > 64 * 1024 * 1024:
            raise ReportError("그래프 이미지가 너무 많습니다 (합계 64MB 이하).")
        imgs.append({"title": _clean(c.get("title") or "")[:200], "note": _clean(c.get("note") or "")[:500],
                     "section": _clean(c.get("section") or "")[:40], "png": png})
    setting = [(k, _clean(v)) for k, v in setting]
    sections = [(t, [_clean(x) for x in items]) for t, items in sections]
    return {"title": f"헤르메스 실험 리포트 #{exp['id']}", "subtitle": f"{algo} · {TASK_LABEL.get(exp['task'], exp['task'])}",
            "headline": _clean(h.get("headline") or ""),
            "badges": [{"label": _clean(b.get("label", "")), "value": _clean(b.get("value", "")), "tone": _clean(b.get("tone", ""))}
                       for b in (h.get("badges") or []) if isinstance(b, dict)], "setting": setting, "metrics": metrics,
            "sections": sections, "charts": imgs, "status": exp.get("status"), "error": _clean(exp.get("error") or ""),
            "made": datetime.now().strftime("%Y-%m-%d %H:%M")}


# ---------------------------------------------------------------- HTML (그림을 파일 안에 넣어 한 파일로)
CSS = """
body{font-family:Pretendard,"Malgun Gothic",system-ui,sans-serif;color:#18213a;max-width:1040px;margin:32px auto;padding:0 24px;line-height:1.6;background:#f7f8fb}
h1{font-size:24px;margin:0}h2{font-size:17px;margin:28px 0 10px;padding-bottom:4px;border-bottom:2px solid #3451d1}
.sub{color:#687089;margin:2px 0 16px}.head{background:#fff;border:1px solid #e3e6ee;border-radius:12px;padding:18px 20px}
.headline{font-size:15px;margin:10px 0}.badge{display:inline-block;margin:2px 6px 2px 0;padding:2px 10px;border-radius:999px;background:#eef1fb;font-size:12px}
.badge.good{background:#e4f4ee;color:#1e8a6e}.badge.bad{background:#fdf0f1;color:#c43d4e}.badge.ok{background:#fbf4e6;color:#8a6a1f}
table{border-collapse:collapse;width:100%;background:#fff;font-size:13px}th,td{border:1px solid #e3e6ee;padding:6px 10px;text-align:left}
th{background:#f1f3f8;width:180px}td.n{text-align:right;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:14px}
figure{margin:0;background:#fff;border:1px solid #e3e6ee;border-radius:12px;padding:12px}figure img{width:100%;height:auto}
figcaption{font-weight:600;font-size:13px;margin-bottom:6px}.note{color:#687089;font-size:12px;margin:4px 0 0}
ul{background:#fff;border:1px solid #e3e6ee;border-radius:12px;padding:12px 12px 12px 32px;margin:0}li{margin:3px 0}
.foot{color:#a3a9bb;font-size:12px;margin-top:32px}
"""


def to_html(rep: dict) -> bytes:
    e = html.escape
    out = [f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>{e(rep['title'])}</title><style>{CSS}</style></head><body>",
           f"<div class='head'><h1>{e(rep['title'])}</h1><p class='sub'>{e(rep['subtitle'])} · 만든 시각 {e(rep['made'])}</p>"]
    if rep["headline"]:
        out.append(f"<p class='headline'>{_md_html(rep['headline'])}</p>")
    out.append("".join(f"<span class='badge {e(b.get('tone', ''))}'>{e(b['label'])} <b>{e(str(b['value']))}</b></span>" for b in rep["badges"]))
    out.append("</div><h2>실험 설정</h2><table>")
    out += [f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>" for k, v in rep["setting"]]
    out.append("</table>")
    if rep["status"] != "success":
        out.append(f"<h2>오류</h2><ul><li>{e(rep['error'] or '')}</li></ul>")
    if rep["metrics"]:
        out.append("<h2>성능 지표</h2><table><tr><th>지표</th><th>테스트</th><th>학습</th><th>기준선</th><th>교차검증</th></tr>")
        out += [f"<tr><td>{e(m[0])}</td>" + "".join(f"<td class='n'>{e(x)}</td>" for x in m[1:]) + "</tr>" for m in rep["metrics"]]
        out.append("</table>")
    for title, items in rep["sections"]:
        out.append(f"<h2>{e(title)}</h2><ul>" + "".join(f"<li>{_md_html(x)}</li>" for x in items) + "</ul>")
    if rep["charts"]:
        out.append("<h2>그래프</h2><div class='grid'>")
        for c in rep["charts"]:
            b64 = base64.b64encode(c["png"]).decode()
            out.append(f"<figure><figcaption>{e(c['title'])}</figcaption><img alt='{e(c['title'])}' src='data:image/png;base64,{b64}'>"
                       + (f"<p class='note'>{e(c['note'])}</p>" if c["note"] else "") + "</figure>")
        out.append("</div>")
    out.append(f"<p class='foot'>헤르메스 AI 데이터과학자가 만든 리포트입니다.</p></body></html>")
    return "".join(out).encode("utf-8")


# ---------------------------------------------------------------- DOCX (워드)
def to_docx(rep: dict) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2)
        s.top_margin = s.bottom_margin = Cm(1.8)
    for name in ("Normal", "Title", "Heading 1", "Heading 2"):
        st = doc.styles[name]
        st.font.name = "Malgun Gothic"
        rf = st.element.rPr.rFonts
        rf.set(qn("w:eastAsia"), "Malgun Gothic")  # 한글 글꼴
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):  # 테마 글꼴이 우선하므로 지운다
            rf.attrib.pop(qn(a), None)
    doc.styles["Normal"].font.size = Pt(10)

    doc.add_heading(rep["title"], level=0)
    p = doc.add_paragraph(f"{rep['subtitle']} · 만든 시각 {rep['made']}")
    p.runs[0].font.color.rgb = RGBColor(0x68, 0x70, 0x89)

    def rich(par, text):  # **굵게** 유지
        for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", str(text))):
            if part:
                par.add_run(part.replace("`", "")).bold = i % 2 == 1

    if rep["headline"]:
        rich(doc.add_paragraph(), rep["headline"])
    if rep["badges"]:
        doc.add_paragraph(" · ".join(f"{b['label']} {b['value']}" for b in rep["badges"]))

    def table(rows, header=None, widths=None):
        t = doc.add_table(rows=0, cols=len(rows[0]) if rows else len(header))
        t.style = "Light Grid Accent 1"
        if header:
            cells = t.add_row().cells
            for c, v in zip(cells, header):
                c.text = v
                c.paragraphs[0].runs[0].bold = True
        for row in rows:
            cells = t.add_row().cells
            for i, (c, v) in enumerate(zip(cells, row)):
                c.text = str(v)
                if header and i:
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        if widths:
            for row in t.rows:
                for c, w in zip(row.cells, widths):
                    c.width = Cm(w)

    doc.add_heading("실험 설정", level=1)
    table([list(x) for x in rep["setting"]], widths=[4, 13])
    if rep["status"] != "success":
        doc.add_heading("오류", level=1)
        doc.add_paragraph(rep["error"] or "")
    if rep["metrics"]:
        doc.add_heading("성능 지표", level=1)
        table([list(m) for m in rep["metrics"]], header=["지표", "테스트", "학습", "기준선", "교차검증"])
    for title, items in rep["sections"]:
        doc.add_heading(title, level=1)
        for x in items:
            rich(doc.add_paragraph(style="List Bullet"), x)
    if rep["charts"]:
        doc.add_heading("그래프", level=1)
        for c in rep["charts"]:
            doc.add_heading(c["title"], level=2)
            from PIL import Image

            doc.add_picture(io.BytesIO(c["png"]), width=Cm(min(16.5, Image.open(io.BytesIO(c["png"])).width / 2 * 0.03)))
            if c["note"]:
                n = doc.add_paragraph(c["note"])
                n.runs[0].font.size = Pt(8.5)
                n.runs[0].font.color.rgb = RGBColor(0x68, 0x70, 0x89)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------- PDF (맑은 고딕 내장)
def to_pdf(rep: dict) -> bytes:
    import logging

    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)  # 글꼴 일부만 넣을 때의 경고 줄이기

    regular, bold = FONT_DIR / "malgun.ttf", FONT_DIR / "malgunbd.ttf"
    if not regular.exists():
        raise ReportError("PDF에 쓸 한글 글꼴(맑은 고딕)을 찾지 못했습니다. HTML이나 DOCX로 저장해 주세요.")
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=16)
    pdf.set_margins(16, 16, 16)
    pdf.add_font("malgun", "", str(regular))
    pdf.add_font("malgun", "B", str(bold if bold.exists() else regular))
    pdf.set_title(rep["title"])
    pdf.add_page()
    W = pdf.epw
    nl = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT}

    def h1(t):
        pdf.ln(3)
        pdf.set_font("malgun", "B", 13)
        pdf.set_text_color(0x18, 0x21, 0x3a)
        pdf.cell(W, 8, t, **nl)
        pdf.set_draw_color(0x34, 0x51, 0xd1)
        pdf.set_line_width(0.6)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + W, pdf.get_y())
        pdf.ln(2)

    def text(t, size=10, color=(0x18, 0x21, 0x3a), style=""):
        pdf.set_font("malgun", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(W, size * 0.55, _pdf_text(_plain(t)), **nl)

    pdf.set_font("malgun", "B", 18)
    pdf.cell(W, 10, _pdf_text(rep["title"]), **nl)
    text(f"{rep['subtitle']} · 만든 시각 {rep['made']}", 9, (0x68, 0x70, 0x89))
    pdf.ln(2)
    if rep["headline"]:
        text(rep["headline"], 11)
    if rep["badges"]:
        text(" · ".join(f"{b['label']} {b['value']}" for b in rep["badges"]), 9, (0x34, 0x51, 0xd1))

    def table(rows, header=None, widths=None):
        pdf.set_draw_color(0xdd, 0xe1, 0xea)
        pdf.set_line_width(0.2)
        pdf.set_font("malgun", "", 9)
        pdf.set_text_color(0x18, 0x21, 0x3a)
        from fpdf.fonts import FontFace

        with pdf.table(col_widths=widths, text_align="LEFT", line_height=5.5, first_row_as_headings=bool(header),
                       headings_style=FontFace(emphasis="BOLD", fill_color=(0xf1, 0xf3, 0xf8))) as t:
            for row in ([header] if header else []) + rows:
                r = t.row()
                for v in row:
                    r.cell(_pdf_text(v))

    h1("실험 설정")
    table([list(x) for x in rep["setting"]], widths=(30, 100))
    if rep["status"] != "success":
        h1("오류")
        text(rep["error"] or "")
    if rep["metrics"]:
        h1("성능 지표")
        table([list(m) for m in rep["metrics"]], header=["지표", "테스트", "학습", "기준선", "교차검증"], widths=(34, 22, 22, 22, 30))
    for title, items in rep["sections"]:
        h1(title)
        for x in items:
            text(f"• {x}", 9.5)
            pdf.ln(0.8)
    if rep["charts"]:
        if pdf.get_y() > pdf.h * 0.6:  # 제목만 페이지 끝에 남지 않게
            pdf.add_page()
        h1("그래프")
        from PIL import Image

        for c in rep["charts"]:
            im = Image.open(io.BytesIO(c["png"]))
            w = min(W, im.width / 2 * 0.3)  # 화면 크기(2배로 찍음)에 가깝게 — 작은 그래프를 종이 폭까지 키우면 글자가 너무 커짐
            h = w * im.height / im.width
            if pdf.get_y() + h + 14 > pdf.h - pdf.b_margin:
                pdf.add_page()
            pdf.set_font("malgun", "B", 10)
            pdf.set_text_color(0x18, 0x21, 0x3a)
            pdf.multi_cell(W, 5.5, _pdf_text(c["title"]), **nl)
            s = min(1.0, (pdf.h - pdf.b_margin - pdf.get_y()) / h)  # 남은 높이에 맞추되 가로세로 비율은 유지
            w, h = w * s, h * s
            pdf.image(io.BytesIO(c["png"]), x=pdf.l_margin + (W - w) / 2, w=w, h=h)
            if c["note"]:
                text(c["note"], 8, (0x68, 0x70, 0x89))
            pdf.ln(3)
    return bytes(pdf.output())


def render(rep: dict, fmt: str) -> bytes:
    if fmt not in FORMATS:
        raise ReportError("형식은 html, pdf, docx 중 하나여야 합니다.")
    try:
        return _render(rep, fmt)
    except ReportError:
        raise
    except (ValueError, OSError) as e:
        raise ReportError(f"리포트를 만들지 못했습니다: {e}") from None


def _render(rep: dict, fmt: str) -> bytes:
    if fmt == "html":
        return to_html(rep)
    if fmt == "docx":
        return to_docx(rep)
    if fmt == "pdf":
        return to_pdf(rep)
    raise ReportError("형식은 html, pdf, docx 중 하나여야 합니다.")


def save(exp_id: int, fmt: str, data: bytes) -> Path:
    """<소스 폴더>/reports/hermes_exp00012_20261205_0130.html"""
    folder = settings.source_root() / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"hermes_exp{exp_id:05d}_{datetime.now():%Y%m%d_%H%M%S}"
    for i in range(1, 100):
        path = folder / (f"{stem}.{fmt}" if i == 1 else f"{stem}_{i}.{fmt}")
        try:
            with path.open("xb") as f:  # 같은 초에 두 번 저장해도 덮어쓰지 않음
                f.write(data)
            return path
        except FileExistsError:
            continue
    raise ReportError("리포트 파일 이름을 정하지 못했습니다.")
