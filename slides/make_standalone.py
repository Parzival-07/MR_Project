"""Write slides/UnluckMaxxing-Final-Slides.html: the deck as one file (scripts, styles and images embedded).

  python slides/make_standalone.py
"""
import base64
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    t = (HERE / "index.html").read_text(encoding="utf-8")
    t = t.replace('<link rel="stylesheet" href="vendor/reveal.min.css">',
                  "<style>" + (HERE / "vendor/reveal.min.css").read_text(encoding="utf-8") + "</style>")
    for js in ("vendor/reveal.min.js", "vendor/three.min.js", "cloud08.js"):
        tag = f'<script src="{js}"></script>'
        assert tag in t, tag
        code = (HERE / js).read_text(encoding="utf-8").replace("</script", "<\\/script")
        t = t.replace(tag, "<script>" + code + "</script>")
    for img in sorted((HERE / "img").glob("*.png")):
        ref = f'src="img/{img.name}"'
        if ref in t:
            t = t.replace(ref, 'src="data:image/png;base64,' + base64.b64encode(img.read_bytes()).decode() + '"')
    assert 'src="img/' not in t and 'src="vendor/' not in t
    out = HERE / "UnluckMaxxing-Final-Slides.html"
    out.write_text(t, encoding="utf-8")
    print("wrote", out, "%.1f MB" % (out.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
