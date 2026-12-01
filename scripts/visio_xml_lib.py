#!/usr/bin/env python3
"""Reusable stdlib-only MS-VSDX (Visio 2013-2024 OpenXML) vector diagram library.

Produces 100% native Visio OpenXML shapes (RelMoveTo/RelLineTo resizable 2D shapes,
true 1D connectors, native Visio Groups, strictly upright ArialMT/Arial-BoldMT text,
zero embedded bitmaps, zero TextBkgnd/ArcTo/Foreign elements) and validates every
generated .vsdx archive with zipfile + xml.etree.ElementTree + VisioSchema15 order checks.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Tuple

# Visio LinePattern constants verified on libvisio + Visio Desktop
LP_SOLID = 1
LP_SHDASH = 9    # Crisp short dashes when paired with LineCap=1
LP_DOT = 10      # visLPFineDot: crisp dense dots when paired with LineCap=1

# Unified OSDI '27 MorphServe B&W-Friendly Palette (AGENTS.md Section 3)
COL_OURS = "#B91C1C"        # MorphServe (deep crimson)
COL_BLUE = "#1D4ED8"        # Monolithic-DP / Understanding / Control
COL_PURPLE = "#7E22CE"      # Prism+TetriServe / Generation DiT
COL_TEAL = "#0F766E"        # Static-Fission / KV / Success
COL_AMBER = "#B45309"       # TwoStage-SHM / VAE / ABI
COL_SLATE = "#4B5563"       # Naive-Offload / Muted

# Soft tints for readable vector boxes (high contrast in B&W print!)
BG_PAGE = "#FFFFFF"
BG_REGION = "#F8FAFC"
BG_BAR = "#F1F5F9"
BG_HEADER = "#E2E8F0"
BG_RED_SOFT = "#FEF2F2"
BG_RED_MIST = "#FFF8F8"
BG_BLUE_SOFT = "#EFF6FF"
BG_BLUE_MID = "#DBEAFE"
BG_PURPLE_SOFT = "#F5F3FF"
BG_PURPLE_MID = "#EDE9FE"
BG_TEAL_SOFT = "#F0FDFA"
BG_TEAL_MID = "#CCFBF1"
BG_AMBER_SOFT = "#FFFBEB"
BG_AMBER_MID = "#FEF3C7"
BG_GREEN_SOFT = "#ECFDF5"

COL_BORDER = "#334155"
COL_BORDER_MUTED = "#64748B"
COL_TEXT = "#0F172A"
COL_MUTED = "#334155"

LW_BOX = 0.58
LW_ARROW = 0.85

# Rich text span: (text, bold, pos) where pos: 0=normal, 1=superscript, 2=subscript
RichSpan = Tuple[str, bool, int]


def p2i(val_pt: float) -> float:
    """Convert PostScript points (1/72 in) to Visio internal inches."""
    return val_pt / 72.0


def xml_esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


class ShapeCollector:
    """Collects MS-VSDX <Shape> elements in strict back-to-front paint order with unique IDs."""

    def __init__(self) -> None:
        self._shapes: list[str] = []
        self._next_id: int = 1
        self._active_group: tuple[int, str, float, float, float, float, list[str]] | None = None

    @property
    def count(self) -> int:
        return len(self._shapes)

    @property
    def shapes_xml(self) -> str:
        return "\n".join(self._shapes)

    def _alloc_id(self) -> int:
        sid = self._next_id
        self._next_id += 1
        return sid

    def _emit_shape(self, xml_str: str) -> None:
        if self._active_group is not None:
            indented = "\n".join("    " + ln for ln in xml_str.splitlines())
            self._active_group[6].append(indented)
        else:
            self._shapes.append(xml_str)

    def begin_group(self, name_u: str, x0: float, y0: float, x1: float, y1: float) -> int:
        if self._active_group is not None:
            raise RuntimeError("Nested Visio groups are not supported")
        gid = self._alloc_id()
        w = max(x1 - x0, 0.001)
        h = max(y1 - y0, 0.001)
        self._active_group = (gid, name_u, x0, y0, w, h, [])
        return gid

    def end_group(self) -> int:
        if self._active_group is None:
            raise RuntimeError("No active Visio group to close")
        gid, name_u, gx0, gy0, gw, gh, children = self._active_group
        self._active_group = None
        gcx = gx0 + 0.5 * gw
        gcy = gy0 + 0.5 * gh
        children_xml = "\n".join(children)
        group_xml = (
            f'    <Shape ID="{gid}" NameU="{name_u}" Name="{name_u}" Type="Group" LineStyle="0" FillStyle="0" TextStyle="0">\n'
            f'      <Cell N="PinX" V="{gcx:.8f}"/>\n'
            f'      <Cell N="PinY" V="{gcy:.8f}"/>\n'
            f'      <Cell N="Width" V="{gw:.8f}"/>\n'
            f'      <Cell N="Height" V="{gh:.8f}"/>\n'
            f'      <Cell N="LocPinX" V="{gw * 0.5:.8f}" F="Width*0.5"/>\n'
            f'      <Cell N="LocPinY" V="{gh * 0.5:.8f}" F="Height*0.5"/>\n'
            f'      <Cell N="Angle" V="0"/>\n'
            f'      <Cell N="FlipX" V="0"/>\n'
            f'      <Cell N="FlipY" V="0"/>\n'
            f'      <Cell N="ResizeMode" V="0"/>\n'
            f'      <Cell N="SelectMode" V="1"/>\n'
            f'      <Cell N="DisplayMode" V="2"/>\n'
            f"      <Shapes>\n"
            f"{children_xml}\n"
            f"      </Shapes>\n"
            f"    </Shape>"
        )
        self._shapes.append(group_xml)
        return gid

    def _box_geom_cells(self, cx: float, cy: float, w: float, h: float) -> list[str]:
        if self._active_group is None:
            return [
                f'<Cell N="PinX" V="{cx:.8f}"/>',
                f'<Cell N="PinY" V="{cy:.8f}"/>',
                f'<Cell N="Width" V="{w:.8f}"/>',
                f'<Cell N="Height" V="{h:.8f}"/>',
                f'<Cell N="LocPinX" V="{w * 0.5:.8f}" F="Width*0.5"/>',
                f'<Cell N="LocPinY" V="{h * 0.5:.8f}" F="Height*0.5"/>',
            ]
        gid, _, gx0, gy0, gw, gh, _ = self._active_group
        lcx = cx - gx0
        lcy = cy - gy0
        return [
            f'<Cell N="PinX" V="{lcx:.8f}" F="Sheet.{gid}!Width*{lcx / gw:.8f}"/>',
            f'<Cell N="PinY" V="{lcy:.8f}" F="Sheet.{gid}!Height*{lcy / gh:.8f}"/>',
            f'<Cell N="Width" V="{w:.8f}" F="Sheet.{gid}!Width*{w / gw:.8f}"/>',
            f'<Cell N="Height" V="{h:.8f}" F="Sheet.{gid}!Height*{h / gh:.8f}"/>',
            f'<Cell N="LocPinX" V="{w * 0.5:.8f}" F="Width*0.5"/>',
            f'<Cell N="LocPinY" V="{h * 0.5:.8f}" F="Height*0.5"/>',
        ]

    def _build_text_parts(
        self,
        w: float,
        h: float,
        text: str | None,
        spans: list[RichSpan] | None,
        font_pt: float,
        font_color: str,
        bold: bool,
        horz_align: int,
        vert_align: int,
        sp_line: float | None,
        txt_dy: float | None,
        txt_min_w: float,
        txt_min_h: float,
    ) -> tuple[list[str], list[str], str]:
        eff_spans: list[RichSpan] | None = None
        if spans is not None:
            eff_spans = spans
        elif text is not None:
            eff_spans = [(text, bold, 0)]

        if eff_spans is None:
            return [], [], ""

        full_plain = "".join(s[0] for s in eff_spans)
        is_multiline = "\n" in full_plain
        eff_sp_line = sp_line if sp_line is not None else (-1.05 if is_multiline else -1.00)
        fsize = font_pt / 72.0

        if vert_align == 0:
            tw = w
            th = h
            t_cells = [
                f'<Cell N="TxtPinX" V="{w * 0.5:.8f}" F="Width*0.5"/>',
                f'<Cell N="TxtPinY" V="{h * 0.5:.8f}" F="Height*0.5"/>',
                f'<Cell N="TxtWidth" V="{tw:.8f}" F="Width"/>',
                f'<Cell N="TxtHeight" V="{th:.8f}" F="Height"/>',
                f'<Cell N="TxtLocPinX" V="{tw * 0.5:.8f}" F="TxtWidth*0.5"/>',
                f'<Cell N="TxtLocPinY" V="{th * 0.5:.8f}" F="TxtHeight*0.5"/>',
                '<Cell N="TxtAngle" V="0"/>',
            ]
        else:
            eff_dy = txt_dy if txt_dy is not None else ((-0.015 if is_multiline else -0.012) * fsize)
            tw = max(w, txt_min_w)
            n_lines = full_plain.count("\n") + 1
            th = max(h, txt_min_h, (1.30 * n_lines + 0.35) * fsize)
            if tw <= w + 1e-9:
                txt_pin_x_cell = f'<Cell N="TxtPinX" V="{w * 0.5:.8f}" F="Width*0.5"/>'
                txt_w_cell = f'<Cell N="TxtWidth" V="{tw:.8f}" F="Width"/>'
            else:
                if horz_align == 0:
                    txt_pin_x = 0.5 * tw
                elif horz_align == 2:
                    txt_pin_x = w - 0.5 * tw
                else:
                    txt_pin_x = 0.5 * w
                txt_pin_x_cell = f'<Cell N="TxtPinX" V="{txt_pin_x:.8f}"/>'
                txt_w_cell = f'<Cell N="TxtWidth" V="{tw:.8f}"/>'
            t_cells = [
                txt_pin_x_cell,
                f'<Cell N="TxtPinY" V="{h * 0.5 + eff_dy:.8f}"/>',
                txt_w_cell,
                f'<Cell N="TxtHeight" V="{th:.8f}"/>',
                f'<Cell N="TxtLocPinX" V="{tw * 0.5:.8f}" F="TxtWidth*0.5"/>',
                f'<Cell N="TxtLocPinY" V="{th * 0.5:.8f}" F="TxtHeight*0.5"/>',
                '<Cell N="TxtAngle" V="0"/>',
            ]

        char_rows: list[str] = []
        text_chunks: list[str] = []
        for ix, (chunk, is_bold, pos_code) in enumerate(eff_spans):
            style_bits = "1" if is_bold else "0"
            char_rows.append(
                f"""        <Row IX="{ix}">
          <Cell N="Font" V="0"/>
          <Cell N="Color" V="{font_color}"/>
          <Cell N="Style" V="{style_bits}"/>
          <Cell N="Case" V="0"/>
          <Cell N="Pos" V="{pos_code}"/>
          <Cell N="FontScale" V="1"/>
          <Cell N="Size" V="{fsize:.8f}" U="PT"/>
        </Row>"""
            )
            if ix == 0:
                text_chunks.append(f'<cp IX="{ix}"/><pp IX="0"/>{xml_esc(chunk)}')
            else:
                text_chunks.append(f'<cp IX="{ix}"/>{xml_esc(chunk)}')

        t_sections = [
            '      <Section N="Character">\n' + "\n".join(char_rows) + "\n      </Section>",
            f"""      <Section N="Paragraph">
        <Row IX="0">
          <Cell N="IndFirst" V="0"/>
          <Cell N="IndLeft" V="0"/>
          <Cell N="IndRight" V="0"/>
          <Cell N="SpLine" V="{eff_sp_line:.4f}"/>
          <Cell N="SpBefore" V="0"/>
          <Cell N="SpAfter" V="0"/>
          <Cell N="HorzAlign" V="{horz_align}"/>
        </Row>
      </Section>""",
        ]
        t_xml = "\n      <Text>" + "".join(text_chunks) + "</Text>"
        return t_cells, t_sections, t_xml

    def add_rect(
        self,
        name_u: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        fill_hex: str | None = None,
        stroke_hex: str | None = None,
        stroke_pt: float = LW_BOX,
        line_pattern: int = LP_SOLID,
        line_cap: int = 0,
        corner_r: float = 0.0,
        text: str | None = None,
        spans: list[RichSpan] | None = None,
        font_pt: float = 7.0,
        font_color: str = COL_TEXT,
        bold: bool = False,
        horz_align: int = 1,
        vert_align: int = 1,
        sp_line: float | None = None,
        margin_lr: float = 0.0,
        margin_tb: float = 0.0,
        margin_top: float | None = None,
        margin_bot: float | None = None,
        txt_dy: float | None = None,
        txt_min_w: float = 0.0,
        txt_min_h: float = 0.0,
        lock_bg: bool = False,
    ) -> int:
        sid = self._alloc_id()
        w = max(x1 - x0, 0.001)
        h = max(y1 - y0, 0.001)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        lw = stroke_pt / 72.0
        rounding_val = max(0.0, corner_r)

        no_fill = "1" if fill_hex is None else "0"
        fill_pat = "0" if fill_hex is None else "1"
        fill_fg = fill_hex or "#FFFFFF"
        no_line = "1" if (stroke_hex is None or line_pattern == 0 or stroke_pt <= 0.0) else "0"
        actual_lp = "0" if no_line == "1" else str(line_pattern)
        lc = stroke_hex or "#000000"
        eff_top = margin_top if margin_top is not None else margin_tb
        eff_bot = margin_bot if margin_bot is not None else margin_tb

        cells = self._box_geom_cells(cx, cy, w, h) + [
            '<Cell N="Angle" V="0"/>',
            '<Cell N="FlipX" V="0"/>',
            '<Cell N="FlipY" V="0"/>',
            '<Cell N="ResizeMode" V="0"/>',
            f'<Cell N="LineWeight" V="{lw:.8f}"/>',
            f'<Cell N="LineColor" V="{lc}"/>',
            f'<Cell N="LinePattern" V="{actual_lp}"/>',
            f'<Cell N="Rounding" V="{rounding_val:.8f}"/>',
            f'<Cell N="LineCap" V="{line_cap}"/>',
            f'<Cell N="FillForegnd" V="{fill_fg}"/>',
            '<Cell N="FillBkgnd" V="#FFFFFF"/>',
            f'<Cell N="FillPattern" V="{fill_pat}"/>',
            '<Cell N="ShdwPattern" V="0"/>',
            f'<Cell N="LeftMargin" V="{margin_lr:.8f}"/>',
            f'<Cell N="RightMargin" V="{margin_lr:.8f}"/>',
            f'<Cell N="TopMargin" V="{eff_top:.8f}"/>',
            f'<Cell N="BottomMargin" V="{eff_bot:.8f}"/>',
            f'<Cell N="VerticalAlign" V="{vert_align}"/>',
        ]
        if lock_bg:
            cells.extend(
                [
                    '<Cell N="LockMoveX" V="1"/>',
                    '<Cell N="LockMoveY" V="1"/>',
                    '<Cell N="LockDelete" V="1"/>',
                    '<Cell N="LockSelect" V="1"/>',
                ]
            )

        t_cells, sections, text_xml = self._build_text_parts(
            w=w,
            h=h,
            text=text,
            spans=spans,
            font_pt=font_pt,
            font_color=font_color,
            bold=bold,
            horz_align=horz_align,
            vert_align=vert_align,
            sp_line=sp_line,
            txt_dy=txt_dy,
            txt_min_w=txt_min_w,
            txt_min_h=txt_min_h,
        )
        cells.extend(t_cells)

        sections.append(
            f"""      <Section N="Geometry" IX="0">
        <Cell N="NoFill" V="{no_fill}"/>
        <Cell N="NoLine" V="{no_line}"/>
        <Row T="RelMoveTo" IX="1"><Cell N="X" V="0"/><Cell N="Y" V="0"/></Row>
        <Row T="RelLineTo" IX="2"><Cell N="X" V="1"/><Cell N="Y" V="0"/></Row>
        <Row T="RelLineTo" IX="3"><Cell N="X" V="1"/><Cell N="Y" V="1"/></Row>
        <Row T="RelLineTo" IX="4"><Cell N="X" V="0"/><Cell N="Y" V="1"/></Row>
        <Row T="RelLineTo" IX="5"><Cell N="X" V="0"/><Cell N="Y" V="0"/></Row>
      </Section>"""
        )

        cell_xml = "\n      ".join(cells)
        sec_xml = "\n".join(sections)
        self._emit_shape(
            f'    <Shape ID="{sid}" NameU="{name_u}" Name="{name_u}" Type="Shape" LineStyle="1" FillStyle="1" TextStyle="1">\n'
            f"      {cell_xml}\n"
            f"{sec_xml}{text_xml}\n"
            f"    </Shape>"
        )
        return sid

    def add_circle(
        self,
        name_u: str,
        cx: float,
        cy: float,
        r: float,
        fill_hex: str | None = "#FFFFFF",
        stroke_hex: str | None = "#000000",
        stroke_pt: float = 0.45,
        text: str | None = None,
        font_pt: float = 7.0,
        font_color: str = "#FFFFFF",
        bold: bool = True,
        txt_dy: float | None = None,
    ) -> int:
        sid = self._alloc_id()
        d = 2.0 * r
        lw = stroke_pt / 72.0
        no_fill = "1" if fill_hex is None else "0"
        fill_pat = "0" if fill_hex is None else "1"
        fill_fg = fill_hex or "#FFFFFF"
        no_line = "1" if (stroke_hex is None or stroke_pt <= 0.0) else "0"
        actual_lp = "0" if no_line == "1" else str(LP_SOLID)
        lc = stroke_hex or "#000000"

        cells = self._box_geom_cells(cx, cy, d, d) + [
            '<Cell N="Angle" V="0"/>',
            f'<Cell N="LineWeight" V="{lw:.8f}"/>',
            f'<Cell N="LineColor" V="{lc}"/>',
            f'<Cell N="LinePattern" V="{actual_lp}"/>',
            '<Cell N="LineCap" V="0"/>',
            f'<Cell N="FillForegnd" V="{fill_fg}"/>',
            '<Cell N="FillBkgnd" V="#FFFFFF"/>',
            f'<Cell N="FillPattern" V="{fill_pat}"/>',
            '<Cell N="ShdwPattern" V="0"/>',
            '<Cell N="LeftMargin" V="0"/>',
            '<Cell N="RightMargin" V="0"/>',
            '<Cell N="TopMargin" V="0"/>',
            '<Cell N="BottomMargin" V="0"/>',
            '<Cell N="VerticalAlign" V="1"/>',
        ]

        t_cells, sections, text_xml = self._build_text_parts(
            w=d,
            h=d,
            text=text,
            spans=None,
            font_pt=font_pt,
            font_color=font_color,
            bold=bold,
            horz_align=1,
            vert_align=1,
            sp_line=-1.00,
            txt_dy=txt_dy,
            txt_min_w=0.22,
            txt_min_h=0.16,
        )
        cells.extend(t_cells)

        n_sides = 24
        circ_pts = [
            (
                0.5 + 0.5 * math.cos(2.0 * math.pi * (k % n_sides) / n_sides),
                0.5 + 0.5 * math.sin(2.0 * math.pi * (k % n_sides) / n_sides),
            )
            for k in range(n_sides + 1)
        ]
        circ_rows = [
            f'        <Row T="{"RelMoveTo" if idx == 1 else "RelLineTo"}" IX="{idx}">'
            f'<Cell N="X" V="{px:.8f}"/><Cell N="Y" V="{py:.8f}"/></Row>'
            for idx, (px, py) in enumerate(circ_pts, start=1)
        ]
        rows_xml = "\n".join(circ_rows)
        sections.append(
            f"""      <Section N="Geometry" IX="0">
        <Cell N="NoFill" V="{no_fill}"/>
        <Cell N="NoLine" V="{no_line}"/>
{rows_xml}
      </Section>"""
        )

        cell_xml = "\n      ".join(cells)
        sec_xml = "\n".join(sections)
        self._emit_shape(
            f'    <Shape ID="{sid}" NameU="{name_u}" Name="{name_u}" Type="Shape" LineStyle="1" FillStyle="1" TextStyle="1">\n'
            f"      {cell_xml}\n"
            f"{sec_xml}{text_xml}\n"
            f"    </Shape>"
        )
        return sid

    def add_line(
        self,
        name_u: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke_hex: str = "#000000",
        stroke_pt: float = LW_ARROW,
        line_pattern: int = LP_SOLID,
        line_cap: int = 0,
        end_arrow: int = 0,
        end_arrow_size: int = 1,
    ) -> int:
        sid = self._alloc_id()
        dx = x2 - x1
        dy = y2 - y1
        length = max(math.hypot(dx, dy), 1e-6)
        angle = math.atan2(dy, dx)
        lw = stroke_pt / 72.0

        if self._active_group is None:
            lx1, ly1, lx2, ly2 = x1, y1, x2, y2
            end_cells = (
                f'      <Cell N="BeginX" V="{lx1:.8f}"/>\n'
                f'      <Cell N="BeginY" V="{ly1:.8f}"/>\n'
                f'      <Cell N="EndX" V="{lx2:.8f}"/>\n'
                f'      <Cell N="EndY" V="{ly2:.8f}"/>'
            )
        else:
            gid, _, gx0, gy0, gw, gh, _ = self._active_group
            lx1, ly1 = x1 - gx0, y1 - gy0
            lx2, ly2 = x2 - gx0, y2 - gy0
            end_cells = (
                f'      <Cell N="BeginX" V="{lx1:.8f}" F="Sheet.{gid}!Width*{lx1 / gw:.8f}"/>\n'
                f'      <Cell N="BeginY" V="{ly1:.8f}" F="Sheet.{gid}!Height*{ly1 / gh:.8f}"/>\n'
                f'      <Cell N="EndX" V="{lx2:.8f}" F="Sheet.{gid}!Width*{lx2 / gw:.8f}"/>\n'
                f'      <Cell N="EndY" V="{ly2:.8f}" F="Sheet.{gid}!Height*{ly2 / gh:.8f}"/>'
            )

        self._emit_shape(
            f"""    <Shape ID="{sid}" NameU="{name_u}" Name="{name_u}" Type="Shape" LineStyle="1" FillStyle="1" TextStyle="1">
      <Cell N="PinX" V="{(lx1 + lx2) * 0.5:.8f}" F="(BeginX+EndX)*0.5"/>
      <Cell N="PinY" V="{(ly1 + ly2) * 0.5:.8f}" F="(BeginY+EndY)*0.5"/>
      <Cell N="Width" V="{length:.8f}" F="SQRT((EndX-BeginX)^2+(EndY-BeginY)^2)"/>
      <Cell N="Height" V="0"/>
      <Cell N="LocPinX" V="{length * 0.5:.8f}" F="Width*0.5"/>
      <Cell N="LocPinY" V="0"/>
      <Cell N="Angle" V="{angle:.8f}" F="ATAN2(EndY-BeginY,EndX-BeginX)"/>
{end_cells}
      <Cell N="ObjType" V="2"/>
      <Cell N="LineWeight" V="{lw:.8f}"/>
      <Cell N="LineColor" V="{stroke_hex}"/>
      <Cell N="LinePattern" V="{line_pattern}"/>
      <Cell N="LineCap" V="{line_cap}"/>
      <Cell N="BeginArrow" V="0"/>
      <Cell N="EndArrow" V="{end_arrow}"/>
      <Cell N="EndArrowSize" V="{end_arrow_size}"/>
      <Cell N="FillPattern" V="0"/>
      <Section N="Geometry" IX="0">
        <Cell N="NoFill" V="1"/>
        <Cell N="NoLine" V="0"/>
        <Row T="MoveTo" IX="1"><Cell N="X" V="0"/><Cell N="Y" V="0"/></Row>
        <Row T="LineTo" IX="2"><Cell N="X" V="{length:.8f}" F="Width"/><Cell N="Y" V="0"/></Row>
      </Section>
    </Shape>"""
        )
        return sid

    def add_polygon(
        self,
        name_u: str,
        pts: list[tuple[float, float]],
        fill_hex: str | None = "#000000",
        stroke_hex: str | None = None,
        stroke_pt: float = 0.0,
    ) -> int:
        sid = self._alloc_id()
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w = max(max_x - min_x, 0.001)
        h = max(max_y - min_y, 0.001)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        lw = stroke_pt / 72.0

        no_fill = "1" if fill_hex is None else "0"
        fill_pat = "0" if fill_hex is None else "1"
        fill_fg = fill_hex or "#FFFFFF"
        no_line = "1" if (stroke_hex is None or stroke_pt <= 0.0) else "0"
        actual_lp = "0" if no_line == "1" else str(LP_SOLID)
        lc = stroke_hex or "#000000"

        closed_pts = list(pts) + [pts[0]]
        rows: list[str] = []
        for idx, (px, py) in enumerate(closed_pts, start=1):
            row_t = "RelMoveTo" if idx == 1 else "RelLineTo"
            ux = (px - min_x) / w
            uy = (py - min_y) / h
            rows.append(
                f'        <Row T="{row_t}" IX="{idx}"><Cell N="X" V="{ux:.8f}"/><Cell N="Y" V="{uy:.8f}"/></Row>'
            )
        rows_xml = "\n".join(rows)

        cells = self._box_geom_cells(cx, cy, w, h) + [
            '<Cell N="Angle" V="0"/>',
            f'<Cell N="LineWeight" V="{lw:.8f}"/>',
            f'<Cell N="LineColor" V="{lc}"/>',
            f'<Cell N="LinePattern" V="{actual_lp}"/>',
            '<Cell N="LineCap" V="0"/>',
            f'<Cell N="FillForegnd" V="{fill_fg}"/>',
            '<Cell N="FillBkgnd" V="#FFFFFF"/>',
            f'<Cell N="FillPattern" V="{fill_pat}"/>',
            '<Cell N="ShdwPattern" V="0"/>',
        ]
        cell_xml = "\n      ".join(cells)

        self._emit_shape(
            f"""    <Shape ID="{sid}" NameU="{name_u}" Name="{name_u}" Type="Shape" LineStyle="1" FillStyle="1" TextStyle="1">
      {cell_xml}
      <Section N="Geometry" IX="0">
        <Cell N="NoFill" V="{no_fill}"/>
        <Cell N="NoLine" V="{no_line}"/>
{rows_xml}
      </Section>
    </Shape>"""
        )
        return sid


class VisioCanvas:
    """Point-space (1 unit = 1 pt) builder for publication-grade editable Visio diagrams."""

    def __init__(self, width_in: float, height_in: float, title: str, page_name: str) -> None:
        self.page_w = width_in
        self.page_h = height_in
        self.w_pt = width_in * 72.0
        self.h_pt = height_in * 72.0
        self.title = title
        self.page_name = page_name
        self.sc = ShapeCollector()
        # Full-page locked white background at z=-1
        self.sc.add_rect(
            "Page_Background",
            0.0,
            0.0,
            self.page_w,
            self.page_h,
            fill_hex=BG_PAGE,
            stroke_hex=None,
            stroke_pt=0.0,
            lock_bg=True,
        )

    def box_pt(
        self,
        name: str,
        x_pt: float,
        y_pt: float,
        w_pt: float,
        h_pt: float,
        fc: str | None = "#FFFFFF",
        ec: str | None = COL_BORDER,
        lw: float = LW_BOX,
        r_pt: float = 0.0,
        lp: int = LP_SOLID,
        line_cap: int = 0,
        text: str | None = None,
        spans: list[RichSpan] | None = None,
        fs: float = 7.0,
        bold: bool = False,
        col: str = COL_TEXT,
        horz_align: int = 1,
        vert_align: int = 1,
        sp_line: float | None = None,
        margin_lr_pt: float = 1.2,
        margin_top_pt: float = 0.0,
        margin_bot_pt: float = 0.0,
        txt_min_w_pt: float = 0.0,
    ) -> int:
        eff_cap = line_cap if lp == LP_SOLID else max(line_cap, 1)
        return self.sc.add_rect(
            name_u=name,
            x0=p2i(x_pt),
            y0=p2i(y_pt),
            x1=p2i(x_pt + w_pt),
            y1=p2i(y_pt + h_pt),
            fill_hex=fc,
            stroke_hex=ec,
            stroke_pt=lw,
            line_pattern=lp,
            line_cap=eff_cap,
            corner_r=p2i(r_pt),
            text=text,
            spans=spans,
            font_pt=fs,
            font_color=col,
            bold=bold,
            horz_align=horz_align,
            vert_align=vert_align,
            sp_line=sp_line,
            margin_lr=p2i(margin_lr_pt),
            margin_top=p2i(margin_top_pt),
            margin_bot=p2i(margin_bot_pt),
            txt_min_w=p2i(txt_min_w_pt),
        )

    def txt_pt(
        self,
        name: str,
        x_pt: float,
        y_pt: float,
        text: str | None = None,
        spans: list[RichSpan] | None = None,
        fs: float = 7.0,
        bold: bool = False,
        col: str = COL_TEXT,
        ha: str = "center",
        box_w_pt: float = 50.0,
        box_h_pt: float = 9.5,
        sp_line: float | None = None,
    ) -> int:
        if ha == "left":
            x0_pt, x1_pt, h_align = x_pt, x_pt + box_w_pt, 0
        elif ha == "right":
            x0_pt, x1_pt, h_align = x_pt - box_w_pt, x_pt, 2
        else:
            x0_pt, x1_pt, h_align = x_pt - 0.5 * box_w_pt, x_pt + 0.5 * box_w_pt, 1

        return self.sc.add_rect(
            name_u=name,
            x0=p2i(x0_pt),
            y0=p2i(y_pt - 0.5 * box_h_pt),
            x1=p2i(x1_pt),
            y1=p2i(y_pt + 0.5 * box_h_pt),
            fill_hex=None,
            stroke_hex=None,
            text=text,
            spans=spans,
            font_pt=fs,
            font_color=col,
            bold=bold,
            horz_align=h_align,
            sp_line=sp_line,
            txt_min_w=p2i(box_w_pt + 4.0),
        )

    def line_pt(
        self,
        name: str,
        x0_pt: float,
        y0_pt: float,
        x1_pt: float,
        y1_pt: float,
        col: str = COL_BORDER,
        lw: float = 0.70,
        lp: int = LP_SOLID,
        line_cap: int | None = None,
    ) -> int:
        eff_lcap = line_cap if line_cap is not None else (1 if lp != LP_SOLID else 0)
        return self.sc.add_line(
            name_u=name,
            x1=p2i(x0_pt),
            y1=p2i(y0_pt),
            x2=p2i(x1_pt),
            y2=p2i(y1_pt),
            stroke_hex=col,
            stroke_pt=lw,
            line_pattern=lp,
            line_cap=eff_lcap,
            end_arrow=0,
        )

    def arrow_pt(
        self,
        name: str,
        x0_pt: float,
        y0_pt: float,
        x1_pt: float,
        y1_pt: float,
        col: str = COL_OURS,
        lw: float = LW_ARROW,
        lp: int = LP_SOLID,
        line_cap: int | None = None,
        head_l_pt: float = 3.4,
        head_w_pt: float = 2.8,
        bidir: bool = False,
    ) -> int:
        """Emit a single-click selectable Visio Group with 1D shaft + crisp RelMoveTo arrowhead(s)."""
        dx = x1_pt - x0_pt
        dy = y1_pt - y0_pt
        dist = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux

        eff_hl = min(head_l_pt, 0.42 * dist if bidir else 0.78 * dist)
        eff_hw = head_w_pt * (eff_hl / head_l_pt)
        shaft_start_x = x0_pt + (0.78 * eff_hl * ux if bidir else 0.0)
        shaft_start_y = y0_pt + (0.78 * eff_hl * uy if bidir else 0.0)
        shaft_end_x = x1_pt - 0.78 * eff_hl * ux
        shaft_end_y = y1_pt - 0.78 * eff_hl * uy
        eff_lcap = line_cap if line_cap is not None else (1 if lp != LP_SOLID else 0)

        half_w = 0.5 * eff_hw
        bx = x1_pt - eff_hl * ux
        by = y1_pt - eff_hl * uy
        tri_end = [
            (x1_pt, y1_pt),
            (bx + half_w * nx, by + half_w * ny),
            (bx - half_w * nx, by - half_w * ny),
        ]
        tris = [tri_end]
        if bidir:
            sx = x0_pt + eff_hl * ux
            sy = y0_pt + eff_hl * uy
            tri_start = [
                (x0_pt, y0_pt),
                (sx + half_w * nx, sy + half_w * ny),
                (sx - half_w * nx, sy - half_w * ny),
            ]
            tris.append(tri_start)

        all_x = [x0_pt, x1_pt] + [p[0] for t in tris for p in t]
        all_y = [y0_pt, y1_pt] + [p[1] for t in tris for p in t]
        gx0_pt, gx1_pt = min(all_x), max(all_x)
        gy0_pt, gy1_pt = min(all_y), max(all_y)
        if gx1_pt - gx0_pt < 0.5:
            mid = 0.5 * (gx0_pt + gx1_pt)
            gx0_pt, gx1_pt = mid - 0.25, mid + 0.25
        if gy1_pt - gy0_pt < 0.5:
            mid = 0.5 * (gy0_pt + gy1_pt)
            gy0_pt, gy1_pt = mid - 0.25, mid + 0.25

        gid = self.sc.begin_group(name, p2i(gx0_pt), p2i(gy0_pt), p2i(gx1_pt), p2i(gy1_pt))
        try:
            shaft_len = math.hypot(shaft_end_x - shaft_start_x, shaft_end_y - shaft_start_y)
            if shaft_len > 0.3:
                self.sc.add_line(
                    name_u=f"{name}_Shaft",
                    x1=p2i(shaft_start_x),
                    y1=p2i(shaft_start_y),
                    x2=p2i(shaft_end_x),
                    y2=p2i(shaft_end_y),
                    stroke_hex=col,
                    stroke_pt=lw,
                    line_pattern=lp,
                    line_cap=eff_lcap,
                    end_arrow=0,
                )
            for idx, tri in enumerate(tris):
                tri_in = [(p2i(px), p2i(py)) for px, py in tri]
                self.sc.add_polygon(f"{name}_Head{idx}", tri_in, fill_hex=col, stroke_hex=None, stroke_pt=0.0)
        finally:
            self.sc.end_group()
        return gid

    def polyline_arrow_pt(
        self,
        name: str,
        pts: list[tuple[float, float]],
        col: str = COL_OURS,
        lw: float = LW_ARROW,
        lp: int = LP_SOLID,
        head_l_pt: float = 3.2,
        head_w_pt: float = 2.6,
    ) -> int:
        """Emit a grouped multi-segment orthogonal connector ending with a crisp triangle arrowhead."""
        assert len(pts) >= 2
        eff_lcap = 1 if lp != LP_SOLID else 0
        x0, y0 = pts[-2]
        x1, y1 = pts[-1]
        dx, dy = x1 - x0, y1 - y0
        dist = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux
        eff_hl = min(head_l_pt, 0.78 * dist)
        eff_hw = head_w_pt * (eff_hl / head_l_pt)
        bx, by = x1 - eff_hl * ux, y1 - eff_hl * uy
        half_w = 0.5 * eff_hw
        tri = [
            (x1, y1),
            (bx + half_w * nx, by + half_w * ny),
            (bx - half_w * nx, by - half_w * ny),
        ]
        all_x = [p[0] for p in pts] + [p[0] for p in tri]
        all_y = [p[1] for p in pts] + [p[1] for p in tri]
        gx0_pt, gx1_pt = min(all_x), max(all_x)
        gy0_pt, gy1_pt = min(all_y), max(all_y)
        if gx1_pt - gx0_pt < 0.5:
            mid = 0.5 * (gx0_pt + gx1_pt)
            gx0_pt, gx1_pt = mid - 0.25, mid + 0.25
        if gy1_pt - gy0_pt < 0.5:
            mid = 0.5 * (gy0_pt + gy1_pt)
            gy0_pt, gy1_pt = mid - 0.25, mid + 0.25

        gid = self.sc.begin_group(name, p2i(gx0_pt), p2i(gy0_pt), p2i(gx1_pt), p2i(gy1_pt))
        try:
            for seg_i in range(len(pts) - 1):
                sx0, sy0 = pts[seg_i]
                sx1, sy1 = pts[seg_i + 1]
                if seg_i == len(pts) - 2:
                    sx1 = x1 - 0.78 * eff_hl * ux
                    sy1 = y1 - 0.78 * eff_hl * uy
                if math.hypot(sx1 - sx0, sy1 - sy0) > 0.25:
                    self.sc.add_line(
                        name_u=f"{name}_Seg{seg_i}",
                        x1=p2i(sx0),
                        y1=p2i(sy0),
                        x2=p2i(sx1),
                        y2=p2i(sy1),
                        stroke_hex=col,
                        stroke_pt=lw,
                        line_pattern=lp,
                        line_cap=eff_lcap,
                        end_arrow=0,
                    )
            self.sc.add_polygon(
                f"{name}_Head",
                [(p2i(px), p2i(py)) for px, py in tri],
                fill_hex=col,
                stroke_hex=None,
                stroke_pt=0.0,
            )
        finally:
            self.sc.end_group()
        return gid

    def badge_pt(
        self,
        name: str,
        label: str,
        cx_pt: float,
        cy_pt: float,
        fill_hex: str = COL_OURS,
        r_pt: float = 4.2,
        fs: float = 7.0,
    ) -> int:
        return self.sc.add_circle(
            name_u=name,
            cx=p2i(cx_pt),
            cy=p2i(cy_pt),
            r=p2i(r_pt),
            fill_hex=fill_hex,
            stroke_hex=None,
            stroke_pt=0.0,
            text=label,
            font_pt=fs,
            font_color="#FFFFFF",
            bold=True,
            txt_dy=p2i(-0.35),
        )

    def save_and_validate(self, vsdx_path: Path) -> int:
        parts = _build_vsdx_parts(
            sc=self.sc,
            page_w=self.page_w,
            page_h=self.page_h,
            title=self.title,
            page_name=self.page_name,
        )
        validate_visio_schema_ordering(parts)

        vsdx_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(vsdx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, xml_str in parts.items():
                assert not name.startswith("/"), f"ZIP entry must not have leading '/': {name}"
                zf.writestr(name, xml_str.encode("utf-8"))

        # Post-write round-trip archive & XML parse validation
        with zipfile.ZipFile(vsdx_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"Corrupt ZIP member in {vsdx_path}: {bad}")
            names = set(zf.namelist())
            missing = set(parts.keys()) - names
            if missing:
                raise ValueError(f"Missing ZIP entries in {vsdx_path}: {missing}")
            for member in names:
                ET.fromstring(zf.read(member))

        return self.sc.count


def validate_visio_schema_ordering(parts: dict[str, str]) -> None:
    """Validate XML well-formedness, RelMoveTo editability, <cp>/<pp> order, and VisioSchema15 child order."""
    ns = {"v": "http://schemas.microsoft.com/office/visio/2012/main"}
    for part_name, xml_str in parts.items():
        root = ET.fromstring(xml_str.encode("utf-8"))
        if part_name == "visio/document.xml":
            faces = root.findall(".//v:FaceName", ns)
            if len(faces) != 1 or faces[0].get("Name") != "Arial" or faces[0].get("ID") != "0":
                raise ValueError(
                    f"Expected sole Arial FaceName (ID='0'), got {[(f.get('ID'), f.get('Name')) for f in faces]}"
                )
            local_tags = [el.tag.split("}")[-1] for el in list(root)]
            expected = ["DocumentSettings", "Colors", "FaceNames", "StyleSheets", "DocumentSheet"]
            if local_tags != expected:
                raise ValueError(f"VisioDocument child order mismatch: {local_tags} != {expected}")
            for sheet in root.findall(".//v:StyleSheet", ns) + root.findall(".//v:DocumentSheet", ns):
                tags = [c.tag.split("}")[-1] for c in list(sheet)]
                seen_sec = False
                for t in tags:
                    if t == "Section":
                        seen_sec = True
                    elif t == "Cell" and seen_sec:
                        raise ValueError("Found <Cell> after <Section> in StyleSheet/DocumentSheet")
        elif part_name == "visio/pages/page1.xml":
            for forbidden in ("TextBkgnd", "ArcTo", "Foreign", "<Text><pp"):
                if forbidden in xml_str:
                    raise ValueError(f"Forbidden token {forbidden!r} detected in page1.xml")

            seen_ids: set[int] = set()
            seen_names: set[str] = set()
            for shape in root.findall(".//v:Shape", ns):
                sid_str = shape.get("ID", "")
                if not sid_str.isdigit() or int(sid_str) <= 0:
                    raise ValueError(f"Invalid Shape ID: {sid_str!r}")
                sid = int(sid_str)
                if sid in seen_ids:
                    raise ValueError(f"Duplicate Shape ID: {sid}")
                seen_ids.add(sid)

                name_u = shape.get("NameU", "")
                if not name_u or name_u in seen_names:
                    raise ValueError(f"Missing or duplicate Shape NameU: {name_u!r}")
                seen_names.add(name_u)

                tags = [c.tag.split("}")[-1] for c in list(shape)]
                phase = 0
                for t in tags:
                    if t == "Cell":
                        if phase > 0:
                            raise ValueError(f"Shape {name_u}: <Cell> after <Section>/<Text>/<Shapes>")
                    elif t == "Section":
                        if phase > 1:
                            raise ValueError(f"Shape {name_u}: <Section> after <Text>/<Shapes>")
                        phase = 1
                    elif t == "Text":
                        if phase > 2:
                            raise ValueError(f"Shape {name_u}: <Text> after <Shapes>")
                        phase = 2
                    elif t == "Shapes":
                        phase = 3
                    else:
                        raise ValueError(f"Shape {name_u}: unexpected child <{t}>")

                for sec in shape.findall("v:Section", ns):
                    stags = [c.tag.split("}")[-1] for c in list(sec)]
                    seen_row = False
                    for st in stags:
                        if st == "Row":
                            seen_row = True
                        elif st == "Cell" and seen_row:
                            raise ValueError(f"Shape {name_u}: <Cell> after <Row> in Section")

                obj_type_cell = shape.find("v:Cell[@N='ObjType']", ns)
                is_1d_line = obj_type_cell is not None and obj_type_cell.get("V") == "2"
                if shape.get("Type") != "Group" and not is_1d_line:
                    geom_sec = shape.find("v:Section[@N='Geometry']", ns)
                    if geom_sec is not None:
                        for row in geom_sec.findall("v:Row", ns):
                            if row.get("T") in {"MoveTo", "LineTo"}:
                                raise ValueError(
                                    f"2D Shape {name_u}: static {row.get('T')!r} found instead of RelMoveTo/RelLineTo"
                                )

                text_el = shape.find("v:Text", ns)
                if text_el is not None:
                    t_children = [el.tag.split("}")[-1] for el in list(text_el)]
                    if not t_children or t_children[0] != "cp" or "pp" not in t_children:
                        raise ValueError(f"Shape {name_u}: unexpected <Text> child tags {t_children}")


def _build_vsdx_parts(
    sc: ShapeCollector,
    page_w: float,
    page_h: float,
    title: str,
    page_name: str,
) -> dict[str, str]:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/visio/document.xml" ContentType="application/vnd.ms-visio.drawing.main+xml"/>
  <Override PartName="/visio/pages/pages.xml" ContentType="application/vnd.ms-visio.pages+xml"/>
  <Override PartName="/visio/pages/page1.xml" ContentType="application/vnd.ms-visio.page+xml"/>
  <Override PartName="/visio/windows.xml" ContentType="application/vnd.ms-visio.windows+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/document" Target="visio/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

    core_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>{xml_esc(title)}</dc:title>
  <dc:creator>MorphServe Visio OpenXML Generator</dc:creator>
  <dcterms:created xsi:type="dcterms:W3CDTF">2026-11-26T08:00:00Z</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">2026-11-26T08:00:00Z</dcterms:modified>
</cp:coreProperties>"""

    app_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Microsoft Visio</Application>
  <ScaleCrop>false</ScaleCrop>
  <HeadingPairs>
    <vt:vector size="2" baseType="variant">
      <vt:variant><vt:lpstr>Pages</vt:lpstr></vt:variant>
      <vt:variant><vt:i4>1</vt:i4></vt:variant>
    </vt:vector>
  </HeadingPairs>
  <TitlesOfParts>
    <vt:vector size="1" baseType="lpstr">
      <vt:lpstr>{xml_esc(page_name)}</vt:lpstr>
    </vt:vector>
  </TitlesOfParts>
  <LinksUpToDate>false</LinksUpToDate>
  <SharedDoc>false</SharedDoc>
  <HyperlinksChanged>false</HyperlinksChanged>
  <AppVersion>16.0000</AppVersion>
</Properties>"""

    doc_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/pages" Target="pages/pages.xml"/>
  <Relationship Id="rId2" Type="http://schemas.microsoft.com/visio/2010/relationships/windows" Target="windows.xml"/>
</Relationships>"""

    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<VisioDocument xmlns="http://schemas.microsoft.com/office/visio/2012/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xml:space="preserve">
  <DocumentSettings TopPage="0" DefaultTextStyle="0" DefaultLineStyle="0" DefaultFillStyle="0" DefaultGuideStyle="0">
    <GlueSettings>9</GlueSettings>
    <SnapSettings>65847</SnapSettings>
    <SnapExtensions>34</SnapExtensions>
    <DynamicGridEnabled>1</DynamicGridEnabled>
  </DocumentSettings>
  <Colors>
    <ColorEntry IX="0" RGB="#000000"/>
    <ColorEntry IX="1" RGB="#FFFFFF"/>
    <ColorEntry IX="2" RGB="#B91C1C"/>
    <ColorEntry IX="3" RGB="#0F766E"/>
    <ColorEntry IX="4" RGB="#1D4ED8"/>
    <ColorEntry IX="5" RGB="#B45309"/>
  </Colors>
  <FaceNames>
    <FaceName ID="0" Name="Arial" NameU="Arial" UnicodeRanges="-536859905 -1073711040 9 0" CharSets="1073742335 -65536" Panos="2 11 6 4 2 2 2 2 2 4" Flags="325"/>
  </FaceNames>
  <StyleSheets>
    <StyleSheet ID="0" NameU="No Style" Name="No Style">
      <Cell N="EnableLineProps" V="1"/>
      <Cell N="EnableFillProps" V="1"/>
      <Cell N="EnableTextProps" V="1"/>
      <Cell N="HideForApply" V="0"/>
      <Cell N="LineWeight" V="0.00625000"/>
      <Cell N="LineColor" V="0"/>
      <Cell N="LinePattern" V="1"/>
      <Cell N="Rounding" V="0"/>
      <Cell N="EndArrowSize" V="2"/>
      <Cell N="BeginArrow" V="0"/>
      <Cell N="EndArrow" V="0"/>
      <Cell N="LineCap" V="0"/>
      <Cell N="BeginArrowSize" V="2"/>
      <Cell N="FillForegnd" V="1"/>
      <Cell N="FillBkgnd" V="0"/>
      <Cell N="FillPattern" V="1"/>
      <Cell N="ShdwForegnd" V="0"/>
      <Cell N="ShdwBkgnd" V="1"/>
      <Cell N="ShdwPattern" V="0"/>
      <Cell N="LeftMargin" V="0"/>
      <Cell N="RightMargin" V="0"/>
      <Cell N="TopMargin" V="0"/>
      <Cell N="BottomMargin" V="0"/>
      <Cell N="VerticalAlign" V="1"/>
      <Cell N="DefaultTabStop" V="0.5"/>
      <Cell N="TextDirection" V="0"/>
      <Section N="Character">
        <Row IX="0">
          <Cell N="Font" V="0"/>
          <Cell N="Color" V="0"/>
          <Cell N="Style" V="0"/>
          <Cell N="Case" V="0"/>
          <Cell N="Pos" V="0"/>
          <Cell N="FontScale" V="1"/>
          <Cell N="Size" V="0.09722222" U="PT"/>
        </Row>
      </Section>
      <Section N="Paragraph">
        <Row IX="0">
          <Cell N="IndFirst" V="0"/>
          <Cell N="IndLeft" V="0"/>
          <Cell N="IndRight" V="0"/>
          <Cell N="SpLine" V="-1.08"/>
          <Cell N="SpBefore" V="0"/>
          <Cell N="SpAfter" V="0"/>
          <Cell N="HorzAlign" V="1"/>
        </Row>
      </Section>
    </StyleSheet>
    <StyleSheet ID="1" NameU="Normal" Name="Normal" LineStyle="0" FillStyle="0" TextStyle="0"/>
  </StyleSheets>
  <DocumentSheet NameU="TheDoc" Name="TheDoc" LineStyle="0" FillStyle="0" TextStyle="0">
    <Cell N="DocLangID" V="1033"/>
  </DocumentSheet>
</VisioDocument>"""

    windows_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Windows ClientWidth="1280" ClientHeight="960" xmlns="http://schemas.microsoft.com/office/visio/2012/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <Window ID="0" WindowType="Drawing" WindowState="1073741824" WindowLeft="0" WindowTop="0" WindowWidth="1280" WindowHeight="960" ViewScale="-1" ViewCenterX="{page_w * 0.5:.8f}" ViewCenterY="{page_h * 0.5:.8f}">
    <ShowRulers>1</ShowRulers>
    <ShowGrid>1</ShowGrid>
    <ShowPageBreaks>0</ShowPageBreaks>
    <ShowGuides>1</ShowGuides>
    <ShowConnectionPoints>1</ShowConnectionPoints>
    <PageRel r:id="rId1"/>
  </Window>
</Windows>"""

    windows_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/page" Target="pages/page1.xml"/>
</Relationships>"""

    pages_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Pages xmlns="http://schemas.microsoft.com/office/visio/2012/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xml:space="preserve">
  <Page ID="0" NameU="Page-1" Name="{xml_esc(page_name)}" ViewScale="-1" ViewCenterX="{page_w * 0.5:.8f}" ViewCenterY="{page_h * 0.5:.8f}">
    <PageSheet LineStyle="0" FillStyle="0" TextStyle="0">
      <Cell N="PageWidth" V="{page_w:.10f}"/>
      <Cell N="PageHeight" V="{page_h:.10f}"/>
      <Cell N="ShdwOffsetX" V="0.125"/>
      <Cell N="ShdwOffsetY" V="-0.125"/>
      <Cell N="PageScale" V="1" U="IN_F"/>
      <Cell N="DrawingScale" V="1" U="IN_F"/>
      <Cell N="DrawingSizeType" V="0"/>
      <Cell N="DrawingScaleType" V="0"/>
      <Cell N="InhibitSnap" V="0"/>
      <Cell N="UIVisibility" V="0"/>
      <Cell N="ShdwType" V="0"/>
      <Cell N="ShdwObliqueAngle" V="0"/>
      <Cell N="ShdwScaleFactor" V="1"/>
      <Cell N="DrawingResizeType" V="1"/>
      <Cell N="PageShapeSplit" V="1"/>
    </PageSheet>
    <Rel r:id="rId1"/>
  </Page>
</Pages>"""

    pages_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/page" Target="page1.xml"/>
</Relationships>"""

    page1_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<PageContents xmlns="http://schemas.microsoft.com/office/visio/2012/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xml:space="preserve">\n'
        "  <Shapes>\n"
        f"{sc.shapes_xml}\n"
        "  </Shapes>\n"
        "</PageContents>"
    )

    return {
        "[Content_Types].xml": content_types,
        "_rels/.rels": root_rels,
        "docProps/core.xml": core_xml,
        "docProps/app.xml": app_xml,
        "visio/document.xml": document_xml,
        "visio/_rels/document.xml.rels": doc_rels,
        "visio/windows.xml": windows_xml,
        "visio/_rels/windows.xml.rels": windows_rels,
        "visio/pages/pages.xml": pages_xml,
        "visio/pages/_rels/pages.xml.rels": pages_rels,
        "visio/pages/page1.xml": page1_xml,
    }
