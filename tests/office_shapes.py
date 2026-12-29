"""Build Office files whose flow charts are drawn with native shapes."""

from __future__ import annotations

from pathlib import Path

LABELS = ("Receive order", "In stock?", "Ship order")
_EMU = 914400


def make_pptx(path: Path) -> None:
    """Write a slide with a heading, three shapes, two arrows and an arrow label."""
    import pptx
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.oxml import parse_xml
    from pptx.oxml.ns import nsdecls
    from pptx.util import Inches

    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])

    def label(x: float, y: float, text: str) -> None:
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(3), Inches(0.4))
        box.text_frame.text = text

    label(0.5, 0.3, "Order handling")
    kinds = (MSO_SHAPE.RECTANGLE, MSO_SHAPE.DIAMOND, MSO_SHAPE.ROUNDED_RECTANGLE)
    shapes = []
    for index, (kind, text) in enumerate(zip(kinds, LABELS)):
        shape = slide.shapes.add_shape(kind, Inches(3.5), Inches(1.2 + 2 * index),
                                       Inches(2.6), Inches(1.2))
        shape.text_frame.text = text
        shapes.append(shape)
    for above, below in zip(shapes, shapes[1:]):
        line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
        line.begin_connect(above, 2)
        line.end_connect(below, 0)
        line.line._get_or_add_ln().append(
            parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle"/>'))
    label(4.9, 4.45, "yes")
    deck.save(path)


def _anchor(number: int, x: float, y: float, w: float, h: float, preset: str, text: str) -> str:
    """Return a paragraph holding one floating Word shape, sized in inches."""
    x, y, w, h = (int(v * _EMU) for v in (x, y, w, h))
    is_line = preset == "straightConnector1"
    body = "" if is_line else (f"<wps:txbx><w:txbxContent><w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
                               "</w:txbxContent></wps:txbx>")
    fill = "" if is_line else '<a:solidFill><a:srgbClr val="DDE8FF"/></a:solidFill>'
    tail = '<a:tailEnd type="triangle"/>' if is_line else ""
    kind = "<wps:cNvCnPr/>" if is_line else "<wps:cNvSpPr/>"
    return f"""<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"><w:r><w:drawing>
<wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="{number}"
 behindDoc="0" locked="0" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/>
<wp:positionH relativeFrom="page"><wp:posOffset>{x}</wp:posOffset></wp:positionH>
<wp:positionV relativeFrom="page"><wp:posOffset>{y}</wp:posOffset></wp:positionV>
<wp:extent cx="{w}" cy="{h}"/><wp:wrapNone/><wp:docPr id="{number}" name="Shape {number}"/>
<wp:cNvGraphicFramePr/><a:graphic>
<a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"><wps:wsp>
{kind}<wps:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
<a:prstGeom prst="{preset}"><a:avLst/></a:prstGeom>{fill}
<a:ln w="12700"><a:solidFill><a:srgbClr val="000000"/></a:solidFill>{tail}</a:ln></wps:spPr>
{body}<wps:bodyPr/></wps:wsp></a:graphicData></a:graphic></wp:anchor></w:drawing></w:r></w:p>"""


def make_docx(path: Path) -> None:
    """Write a Word page with a paragraph and a flow chart of floating shapes."""
    import docx
    from docx.oxml import parse_xml

    document = docx.Document()
    document.add_paragraph("Orders are handled in three steps.")
    body = document.element.body
    items = [(3, 2 + 2 * i, 2.4, 1.2, "flowChartDecision" if i == 1 else "rect", text)
             for i, text in enumerate(LABELS)]
    items += [(4.2, 3.2 + 2 * i, 0, 0.8, "straightConnector1", "") for i in range(2)]
    for number, item in enumerate(items, 1):
        body.insert(len(body) - 1, parse_xml(_anchor(number, *item)))
    document.save(path)
