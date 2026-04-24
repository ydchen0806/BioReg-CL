"""Convert survey.md to a self-contained, print-friendly HTML file.

Usage:
    python scripts/md_to_html.py docs/survey.md docs/survey.html

The generated HTML can be opened in any browser and printed to PDF via
Ctrl+P -> Save as PDF with excellent formatting.
"""

import sys
import markdown
from pathlib import Path

CSS = """
<style>
@media print {
    body { font-size: 10pt; }
    h1 { page-break-before: always; }
    h1:first-of-type { page-break-before: avoid; }
    table { page-break-inside: avoid; }
    pre { page-break-inside: avoid; }
}
body {
    font-family: "Noto Sans SC", "Microsoft YaHei", "PingFang SC", sans-serif;
    max-width: 900px;
    margin: 40px auto;
    padding: 0 20px;
    line-height: 1.7;
    color: #333;
    background: #fff;
}
h1 { font-size: 1.8em; border-bottom: 2px solid #2c3e50; padding-bottom: 8px; margin-top: 40px; }
h2 { font-size: 1.4em; color: #2c3e50; border-bottom: 1px solid #ddd; padding-bottom: 6px; margin-top: 30px; }
h3 { font-size: 1.15em; color: #34495e; margin-top: 20px; }
h4 { font-size: 1.05em; color: #555; }
table { border-collapse: collapse; width: 100%; margin: 15px 0; font-size: 0.9em; }
th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: left; }
th { background-color: #f5f5f5; font-weight: 600; }
tr:nth-child(even) { background-color: #fafafa; }
code { background: #f4f4f4; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }
pre { background: #f8f8f8; padding: 15px; border-radius: 5px; overflow-x: auto;
      border: 1px solid #e0e0e0; font-size: 0.85em; line-height: 1.5; }
blockquote { border-left: 4px solid #2c3e50; margin: 15px 0; padding: 10px 20px;
             background: #f9f9f9; color: #555; }
strong { color: #2c3e50; }
a { color: #2980b9; text-decoration: none; }
hr { border: none; border-top: 1px solid #eee; margin: 30px 0; }
</style>
"""


def convert(input_path: str, output_path: str):
    md_text = Path(input_path).read_text(encoding="utf-8")

    extensions = ["tables", "fenced_code", "codehilite", "toc", "smarty"]
    html_body = markdown.markdown(md_text, extensions=extensions)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>持续学习与生物启发正则化：系统调研</title>
{CSS}
</head>
<body>
{html_body}
</body>
</html>"""

    Path(output_path).write_text(html, encoding="utf-8")
    print(f"HTML generated: {output_path}")
    print("To create PDF: open in browser -> Ctrl+P -> Save as PDF")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python scripts/md_to_html.py <input.md> <output.html>")
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2])
