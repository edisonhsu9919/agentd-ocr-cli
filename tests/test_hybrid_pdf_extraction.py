from __future__ import annotations

import argparse
import tempfile
import sys
import unittest
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ocr.assembler import assemble_markdown, ensure_markdown_table_header, normalize_markdown_pipe_runs
from ocr.models import BBox, Block, BlockType, Document, Page
from ocr.paragraph import recover_paragraphs
from ocr.paddle_table import (
    assess_ocr_output_quality,
    contains_structural_tokens,
    parse_paddle_table_tokens,
    render_markdown_table,
)
from ocr.pdf_text import PdfTextSpan, pdf_bbox_to_px
from ocr.sidecar import build_blocks_sidecar
from ocr.table_split import resolve_table_split_policy
from ocr import vlm as vlm_module
from ocr.text_alignment import attach_pdf_text_to_blocks, select_blocks_for_vlm
from ocr.vlm import _postprocess_block_content, _prompt_for_block


def _span(text: str, x1: float, y1: float, x2: float, y2: float, *, line_no: int = 0) -> PdfTextSpan:
    bbox = BBox(x1, y1, x2, y2)
    return PdfTextSpan(
        page_num=1,
        text=text,
        bbox_pdf=bbox,
        bbox_px=bbox,
        line_no=line_no,
        span_no=0,
    )


class HybridPdfExtractionTests(unittest.TestCase):
    def test_pdf_bbox_to_px_uses_dpi_zoom_and_page_offset(self):
        rect = fitz.Rect(10, 20, 210, 220)
        bbox = pdf_bbox_to_px((20, 40, 120, 140), page_rect=rect, dpi=144)

        self.assertEqual(bbox.to_dict(), {"x1": 20, "y1": 40, "x2": 220, "y2": 240})

    def test_recover_paragraphs_joins_chinese_lines_and_splits_bullets(self):
        lines = [
            [_span("第一行中文", 0, 0, 80, 10, line_no=1)],
            [_span("第二行继续", 0, 12, 80, 22, line_no=2)],
            [_span("1. 新项目", 0, 40, 80, 50, line_no=3)],
        ]

        self.assertEqual(recover_paragraphs(lines), ["第一行中文第二行继续", "1. 新项目"])

    def test_attach_pdf_text_to_text_block_and_selects_table_for_vlm(self):
        text_block = Block(
            index=0,
            block_type=BlockType.TEXT,
            bbox=BBox(0, 0, 200, 80),
            confidence=0.9,
        )
        table_block = Block(
            index=1,
            block_type=BlockType.TABLE,
            bbox=BBox(0, 100, 200, 200),
            confidence=0.9,
        )
        page = Page(
            page_num=1,
            image_path=Path("page.png"),
            width=200,
            height=220,
            blocks=[text_block, table_block],
        )
        doc = Document(source=Path("sample.pdf"), pages=[page])
        spans = {
            1: [
                _span("数字PDF正文", 10, 10, 180, 30, line_no=1),
                _span("继续内容", 10, 32, 180, 52, line_no=2),
            ]
        }

        attach_pdf_text_to_blocks(doc, spans, min_text_coverage=0.05)
        selected = select_blocks_for_vlm(doc, mode="hybrid")

        self.assertEqual(text_block.content, "数字PDF正文继续内容")
        self.assertEqual(text_block.metadata["content_source"], "pdf_text")
        self.assertEqual(selected, [table_block])
        self.assertEqual(table_block.metadata["content_source"], "vlm_table")

    def test_text_first_does_not_select_vlm_blocks(self):
        block = Block(index=0, block_type=BlockType.TABLE, bbox=BBox(0, 0, 100, 100), confidence=0.9)
        doc = Document(source=Path("sample.pdf"), pages=[Page(page_num=1, image_path=Path("p.png"), blocks=[block])])

        self.assertEqual(select_blocks_for_vlm(doc, mode="text-first"), [])
        self.assertEqual(block.metadata["content_source"], "skipped")

    def test_blocks_sidecar_reports_pdf_text_and_vlm_stats(self):
        text_block = Block(
            index=0,
            block_type=BlockType.TEXT,
            bbox=BBox(0, 0, 100, 40),
            confidence=0.9,
            content="text",
            metadata={"content_source": "pdf_text", "text_coverage": 0.9},
        )
        table_block = Block(
            index=1,
            block_type=BlockType.TABLE,
            bbox=BBox(0, 50, 100, 100),
            confidence=0.9,
            content="| A |",
            metadata={"content_source": "vlm_table"},
        )
        page = Page(
            page_num=1,
            image_path=Path("p.png"),
            blocks=[text_block, table_block],
            metadata={"text_layer_available": True},
        )
        sidecar = build_blocks_sidecar(Document(source=Path("sample.pdf"), pages=[page]), mode="hybrid")

        self.assertEqual(sidecar["mode"], "hybrid")
        self.assertEqual(sidecar["stats"]["pdf_text_blocks"], 1)
        self.assertEqual(sidecar["stats"]["vlm_blocks"], 1)
        self.assertEqual(sidecar["pages"][0]["blocks"][0]["content_source"], "pdf_text")

    def test_cli_parser_accepts_hybrid_mode(self):
        import cli

        parser = cli.build_parser()
        args = parser.parse_args([
            "to-markdown",
            "--input",
            "/tmp/in.pdf",
            "--output-markdown",
            "/tmp/out.md",
            "--mode",
            "hybrid",
            "--vlm-profile",
            "paddleocr_vl",
            "--vlm-temperature",
            "0",
            "--no-emit-sidecar",
        ])

        self.assertIsInstance(args, argparse.Namespace)
        self.assertEqual(args.mode, "hybrid")
        self.assertEqual(args.vlm_profile, "paddleocr_vl")
        self.assertEqual(args.vlm_temperature, 0)
        self.assertFalse(args.emit_sidecar)

    def test_paddle_table_tokens_convert_to_markdown(self):
        parsed = parse_paddle_table_tokens("<fcel>药品<ecel><fcel>剂型<ecel><nl><fcel>阿司匹林<ecel><fcel>片剂<ecel>")

        self.assertTrue(parsed.ok)
        self.assertIn("| 药品 | 剂型 |", parsed.markdown)
        self.assertIn("| 阿司匹林 | 片剂 |", parsed.markdown)

    def test_paddle_table_token_stream_without_ecel(self):
        parsed = parse_paddle_table_tokens(
            "<fcel>序号<fcel>药品名称<fcel>序号<fcel>药品名称<nl>"
            "<fcel>1<fcel>氨酚伪麻胶囊<fcel>25<fcel>复方酚咖伪麻胶囊<nl>"
        )

        self.assertTrue(parsed.ok)
        self.assertIn("| 序号 | 药品名称 | 序号 | 药品名称 |", parsed.markdown)
        self.assertIn("| 1 | 氨酚伪麻胶囊 | 25 | 复方酚咖伪麻胶囊 |", parsed.markdown)
        self.assertFalse(contains_structural_tokens(parsed.markdown))

    def test_paddle_table_token_stream_with_ecel(self):
        parsed = parse_paddle_table_tokens("<fcel>甲<ecel><fcel>1<ecel><fcel>复方硼砂<ecel><nl>")

        self.assertTrue(parsed.ok)
        self.assertIn("| 甲 | 1 | 复方硼砂 |", parsed.markdown)
        self.assertFalse(contains_structural_tokens(parsed.markdown))

    def test_paddle_table_removes_loc_tokens(self):
        parsed = parse_paddle_table_tokens("<fcel>甲<|LOC_1|><fcel>1<nl>")

        self.assertTrue(parsed.ok)
        self.assertIn("| 甲 | 1 |", parsed.markdown)
        self.assertNotIn("<|LOC_", parsed.markdown)

    def test_paddle_table_ucel_token_stream(self):
        parsed = parse_paddle_table_tokens("<ucel>Hours<ucel>Fees<nl><fcel>1.0<fcel>2.0<nl>")

        self.assertTrue(parsed.ok)
        self.assertIn("| Hours | Fees |", parsed.markdown)
        self.assertFalse(contains_structural_tokens(parsed.markdown))

    def test_paddle_table_ucel_empty_header_marker(self):
        parsed = parse_paddle_table_tokens("<ucel><fcel>Hours<nl><ucel>Constant<fcel>(2.47)<nl>")

        self.assertTrue(parsed.ok)
        self.assertNotIn("<ucel>", parsed.markdown)
        self.assertIn("Hours", parsed.markdown)

    def test_paddle_table_mixed_ucel_fcel_lcel(self):
        parsed = parse_paddle_table_tokens("<ucel>Model<fcel>One<lcel>Two<nl><fcel>A<fcel>B<fcel>C<nl>")

        self.assertTrue(parsed.ok)
        self.assertIn("| Model | One | Two |", parsed.markdown)
        self.assertFalse(contains_structural_tokens(parsed.markdown))

    def test_paddle_table_output_gate_blocks_structural_tokens(self):
        markdown = render_markdown_table([["序号<cell>药品", "剂型|规格"], ["1", "A\nB"]])

        self.assertFalse(contains_structural_tokens(markdown))
        self.assertIn("序号药品", markdown)
        self.assertIn("剂型\\|规格", markdown)
        self.assertIn("A<br>B", markdown)

    def test_quality_gate_catches_loc_and_truncation(self):
        warnings = assess_ocr_output_quality(
            "<|LOC_1|> noisy",
            completion_tokens=4096,
            max_tokens=4096,
            finish_reason="length",
            is_table=True,
            table_parse_ok=True,
        )

        self.assertIn("loc_token_leak", warnings)
        self.assertIn("likely_truncated", warnings)

    def test_formula_quality_gate_does_not_hard_fail_latex(self):
        formula = r"\ln(\mathrm{Hours}_{it}) = \alpha + \beta_1 \mathrm{Fees}_{it} + \gamma_i + \epsilon_{it}"

        warnings = assess_ocr_output_quality(
            formula,
            is_table=False,
            block_type="formula",
            prompt_kind="formula_recognition",
        )

        self.assertNotIn("language_noise", warnings)

    def test_formula_like_ocr_language_noise_is_soft_warning(self):
        formula_like = (r"To assess this, we estimate y_{i,t} = \alpha + \beta x_{i,t} + "
                        r"\gamma_i + \delta_t + \epsilon_{i,t}. ") * 6

        warnings = assess_ocr_output_quality(formula_like, is_table=False, prompt_kind="ocr")

        self.assertIn("formula_like_language_noise", warnings)
        self.assertNotIn("language_noise", warnings)

    def test_language_noise_still_catches_hallucination(self):
        noisy = ("正常 text " + "☠♞ЖЖЖ§§§※※※" * 12) * 8

        warnings = assess_ocr_output_quality(noisy, is_table=False, prompt_kind="ocr")

        self.assertIn("language_noise", warnings)

    def test_paddle_profile_prompt_and_table_postprocess(self):
        block = Block(index=3, block_type=BlockType.TABLE, bbox=BBox(0, 0, 100, 100), confidence=0.9)

        prompt, kind = _prompt_for_block(block, profile="paddleocr_vl")
        content = _postprocess_block_content(
            block,
            "<fcel>A<ecel><fcel>B<ecel><nl><fcel>1<ecel><fcel>2<ecel>",
            profile="paddleocr_vl",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=20,
            max_tokens=4096,
            elapsed=1.2,
            prompt_kind=kind,
            temperature=0.0,
        )

        self.assertEqual(prompt, "Table Recognition:")
        self.assertEqual(kind, "table_recognition")
        self.assertIn("| A | B |", content)
        self.assertEqual(block.metadata["table_postprocess"], "paddle_tokens_to_markdown")
        self.assertEqual(block.metadata["temperature"], 0.0)

    def test_paddle_profile_truncated_table_uses_placeholder(self):
        block = Block(index=4, block_type=BlockType.TABLE, bbox=BBox(0, 0, 100, 100), confidence=0.9)

        content = _postprocess_block_content(
            block,
            "<|LOC_1|><fcel>A<ecel>",
            profile="paddleocr_vl",
            finish_reason="length",
            prompt_tokens=10,
            completion_tokens=4096,
            max_tokens=4096,
            elapsed=1.2,
            prompt_kind="table_recognition",
            temperature=0.0,
        )

        self.assertIn("识别结果已拦截", content)
        self.assertTrue(block.metadata["truncated"])
        self.assertTrue(block.metadata["quality_failed"])

    def test_vlm_postprocess_never_returns_structural_tokens_to_markdown(self):
        block = Block(index=5, block_type=BlockType.TABLE, bbox=BBox(0, 0, 100, 100), confidence=0.9)

        content = _postprocess_block_content(
            block,
            "<fcel>序号<fcel>药品名称<row><fcel>1<fcel>阿司匹林<row>",
            profile="paddleocr_vl",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=20,
            max_tokens=4096,
            elapsed=1.2,
            prompt_kind="table_recognition",
            temperature=0.0,
        )

        self.assertFalse(contains_structural_tokens(content))
        self.assertIn("| 序号 | 药品名称 |", content)

    def test_vlm_postprocess_keeps_formula_like_language_noise(self):
        block = Block(index=6, block_type=BlockType.TEXT, bbox=BBox(0, 0, 100, 100), confidence=0.9)
        formula_like = (r"y_{i,t} = \alpha + \beta x_{i,t} + \gamma_i + \delta_t + \epsilon_{i,t}. ") * 6

        content = _postprocess_block_content(
            block,
            formula_like,
            profile="paddleocr_vl",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=50,
            max_tokens=4096,
            elapsed=1.2,
            prompt_kind="ocr",
            temperature=0.0,
        )

        self.assertEqual(content, formula_like)
        self.assertFalse(block.metadata.get("quality_failed", False))
        self.assertIn("formula_like_language_noise", block.metadata["quality_warning"])

    def test_english_line_span_spacing(self):
        line = [
            _span("For", 0, 0, 18, 10),
            _span("our", 24, 0, 42, 10),
            _span("measure", 49, 0, 95, 10),
        ]

        self.assertEqual(recover_paragraphs([line]), ["For our measure"])

    def test_english_hyphen_line_break_still_merges(self):
        lines = [
            [_span("potential-", 0, 0, 60, 10, line_no=1)],
            [_span("litigation", 0, 12, 60, 22, line_no=2)],
        ]

        self.assertEqual(recover_paragraphs(lines), ["potentiallitigation"])

    def test_chinese_adjacent_spans_do_not_add_spaces(self):
        line = [
            _span("第一", 0, 0, 20, 10),
            _span("行", 25, 0, 35, 10),
            _span("中文", 40, 0, 60, 10),
        ]

        self.assertEqual(recover_paragraphs([line]), ["第一行中文"])

    def test_table_header_inserted_for_pipe_rows_without_separator(self):
        table = ensure_markdown_table_header(
            "| Constant | (2.47) | (2.39) |\n| Controls | Yes | Yes |",
            previous_header=["Variable", "Model 1", "Model 2"],
        )

        self.assertIn("| Variable | Model 1 | Model 2 |", table)
        self.assertIn("| --- | --- | --- |", table)

    def test_global_pipe_run_without_separator_is_normalized(self):
        markdown = normalize_markdown_pipe_runs(
            "from publisher\n"
            "| Constant | (2.47) | (2.39) |\n"
            "| Controls | Yes | Yes |\n"
            "\nend"
        )

        self.assertIn("| Constant | (2.47) | (2.39) |\n| --- | --- | --- |\n| Controls | Yes | Yes |", markdown)

    def test_continuation_table_merges_without_page_comment(self):
        first = Block(
            index=0,
            block_type=BlockType.TABLE,
            bbox=BBox(0, 900, 600, 1000),
            confidence=0.9,
            content="| Variable | Model 1 | Model 2 |\n| --- | --- | --- |\n| Hours | 1 | 2 |",
            metadata={"continues_to": 2},
        )
        second = Block(
            index=0,
            block_type=BlockType.TABLE,
            bbox=BBox(0, 0, 600, 100),
            confidence=0.9,
            content="| Constant | (2.47) | (2.39) |",
            metadata={"continuation_of": 1, "continuation_confirmed": True},
        )
        doc = Document(
            source=Path("paper.pdf"),
            pages=[
                Page(page_num=1, image_path=Path("p1.png"), width=600, height=1000, blocks=[first]),
                Page(page_num=2, image_path=Path("p2.png"), width=600, height=1000, blocks=[second]),
            ],
        )

        markdown = assemble_markdown(doc)

        self.assertNotIn("continued from page", markdown)
        self.assertNotIn("### Page 2\n\n| Constant", markdown)
        self.assertIn("| Variable | Model 1 | Model 2 |\n| --- | --- | --- |\n| Hours | 1 | 2 |\n| Constant | (2.47) | (2.39) |", markdown)
        self.assertEqual(second.metadata["header_source"], "previous_table")

    def test_table_split_policy_defaults_to_adaptive_for_paddle(self):
        import os

        old_policy = os.environ.pop("OCR_TABLE_SPLIT_POLICY", None)
        old_profile = os.environ.get("OCR_VLM_PROFILE")
        os.environ["OCR_VLM_PROFILE"] = "paddleocr_vl"
        try:
            self.assertEqual(resolve_table_split_policy(), "adaptive")
        finally:
            if old_policy is not None:
                os.environ["OCR_TABLE_SPLIT_POLICY"] = old_policy
            else:
                os.environ.pop("OCR_TABLE_SPLIT_POLICY", None)
            if old_profile is not None:
                os.environ["OCR_VLM_PROFILE"] = old_profile
            else:
                os.environ.pop("OCR_VLM_PROFILE", None)

    def test_cli_profile_drives_table_split_policy_without_env(self):
        import os

        old_policy = os.environ.pop("OCR_TABLE_SPLIT_POLICY", None)
        old_profile = os.environ.pop("OCR_VLM_PROFILE", None)
        try:
            self.assertEqual(resolve_table_split_policy(profile="paddleocr_vl"), "adaptive")
            self.assertEqual(resolve_table_split_policy(profile="generic_vlm"), "legacy_strip")
        finally:
            if old_policy is not None:
                os.environ["OCR_TABLE_SPLIT_POLICY"] = old_policy
            if old_profile is not None:
                os.environ["OCR_VLM_PROFILE"] = old_profile

    def test_adaptive_table_fallback_retries_row_groups(self):
        async def fake_recognize_block(client, model, strip, **kwargs):
            strip.metadata.update({
                "finish_reason": "stop",
                "completion_tokens": 12,
                "max_tokens": 4096,
                "table_postprocess": "paddle_tokens_to_markdown",
            })
            return f"| row {strip.metadata['strip_index']} |\n| --- |\n| ok |"

        original = vlm_module._recognize_block
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "table.png"
            img = Image.new("RGB", (600, 1200), "white")
            draw = ImageDraw.Draw(img)
            for y in range(0, 1201, 120):
                draw.line((0, y, 600, y), fill="black", width=3)
            for x in range(0, 601, 200):
                draw.line((x, 0, x, 1200), fill="black", width=3)
            img.save(image_path)

            block = Block(
                index=7,
                block_type=BlockType.TABLE,
                bbox=BBox(0, 0, 600, 1200),
                confidence=0.9,
                image_path=image_path,
                metadata={"split_policy": "adaptive", "truncated": True, "quality_warning": ["likely_truncated"]},
            )

            try:
                vlm_module._recognize_block = fake_recognize_block
                content = asyncio_run(vlm_module._recognize_adaptive_table_fallback(
                    object(),
                    "model",
                    block,
                    profile="paddleocr_vl",
                    temperature=0.0,
                    max_tokens_table=4096,
                ))
            finally:
                vlm_module._recognize_block = original

        self.assertIn("| row 0 |", content)
        self.assertTrue(block.metadata["adaptive_fallback_succeeded"])
        self.assertGreater(block.metadata["adaptive_fallback_blocks"], 1)
        self.assertIn("likely_truncated", block.metadata["adaptive_fallback_reason"])
        self.assertTrue(block.metadata["whole_table_truncated"])
        self.assertFalse(block.metadata["quality_failed"])


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)


if __name__ == "__main__":
    unittest.main()
