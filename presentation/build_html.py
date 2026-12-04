"""Fill deck_template.html with the speaker notes from the .pptx and the learning-curve data."""
import html, json, re, zipfile
from pathlib import Path

HERE = Path(__file__).parent
z = zipfile.ZipFile(HERE / "drone_search_mappo.pptx")
names = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", n)),
               key=lambda n: int(re.findall(r"\d+", n)[0]))
notes = []
for n in names:
    text = " ".join(re.findall(r"<a:t>([^<]*)</a:t>", z.read(n).decode("utf-8")))
    notes.append(html.unescape(re.sub(r"^\d+\s*$", "", text).strip()))
notes = [re.sub(r"\s\d+$", "", t) for t in notes]  # drop slide-number field text
curves = json.loads((HERE / "build" / "curves.json").read_text())
page = (HERE / "deck_template.html").read_text(encoding="utf-8")
page = page.replace("/*NOTES*/[]", json.dumps(notes, ensure_ascii=False)).replace("/*CURVES*/{}", json.dumps(curves))
(HERE / "drone_search_mappo.html").write_text(page, encoding="utf-8")
print(len(notes), "notes;", [len(t.split()) for t in notes])
