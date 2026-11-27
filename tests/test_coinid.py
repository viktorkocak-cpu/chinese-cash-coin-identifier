import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))

from coinid import Catalog, CatalogEntry, CoinReading, identify  # noqa: E402
from coinid.public_data import build_catalog, era_for_years, true_era  # noqa: E402
from coinid.retrieve import find_candidates, missing_information  # noqa: E402
from fetch_commons import parse_name  # noqa: E402
from run_eval import evaluate, summarize  # noqa: E402

# Real file names from the CC0 Gary Lee Todd collection on Wikimedia Commons.
REAL_NAMES = [
    "File:186 S-547 Shenzong, 1067-1085, 1078-1085, 25.5mm.jpg",
    "File:176 S-529 Shenzong, 1067-1085, 24 & 25mm.jpg",
    "File:191 S-567 Zhezong, 1085-1100, 1086-1094, 24.5mm, cursive style.jpg",
    "File:183 S-542a Shenzong, 1067-1085, 1068-1078, 32mm.jpg",
    "File:136 S-468 Taizong, 976-997, 995-997, 25mm, Grass Script.jpg",
    "File:103 S-312 Tang Kaiyuan, Gaozu, 618-626 ff, 24.5mm.jpg",
]


def raw(top, right, bottom, left, script="running", metal="bronze", reverse="unknown", conf=0.9):
    return {"is_cash_coin": True, "top": top, "right": right, "bottom": bottom, "left": left,
            "script": script, "metal": metal, "reverse": reverse, "confidence": conf}


YUAN_FENG = raw("元", "豐", "通", "寶")            # clockwise
HUANG_SONG = raw("皇", "通", "宋", "寶", "regular")  # top-bottom-right-left


# ---------- file-name parsing ----------

def test_parse_real_names():
    p = parse_name(REAL_NAMES[0])
    assert p["schjoth"] == "547" and p["emperor"] == "Shenzong"
    assert p["cast_years"] == [1078, 1085] and p["diameter_mm"] == 25.5
    assert parse_name(REAL_NAMES[1])["diameter_mm"] == 24.0          # "24 & 25mm" -> first value
    assert parse_name(REAL_NAMES[2])["extra"] == "cursive style"
    assert parse_name(REAL_NAMES[3])["schjoth"] == "542a"
    assert parse_name(REAL_NAMES[4])["cast_years"] == [995, 997]
    assert parse_name(REAL_NAMES[5]) is None                          # Tang file, different pattern: ignored


# ---------- reading ----------

def test_clockwise_reading():
    r = CoinReading.from_model(YUAN_FENG)
    assert (r.reign_pinyin, r.suffix, r.reading_order) == ("Yuan Feng", "tong bao", "clockwise")


def test_top_bottom_right_left_reading():
    r = CoinReading.from_model(HUANG_SONG)
    assert (r.reign_pinyin, r.suffix, r.reading_order) == ("Huang Song", "tong bao", "top-bottom-right-left")


def test_simplified_characters_are_normalized():
    r = CoinReading.from_model(raw("元", "丰", "通", "宝"))
    assert r.reign_pinyin == "Yuan Feng" and r.inscription == "元豐通寶"


def test_unreadable_coin_has_no_era():
    r = CoinReading.from_model(raw("", "", "", "", conf=0.1))
    assert r.reign_pinyin is None


# ---------- eras ----------

def test_era_for_years():
    assert era_for_years(1078, 1085).pinyin == "Yuan Feng"
    assert era_for_years(1008, 1017, "Zhenzong").pinyin == "Xiang Fu"
    assert true_era({"emperor": "Shenzong", "cast_years": None}) is None  # two eras -> unknown


# ---------- retrieval ----------

def _catalog():
    return Catalog([
        CatalogEntry("S-547", "Yuan Feng", "tong bao", "Shenzong", (1078, 1085), "running", "bronze", 25.5),
        CatalogEntry("S-545", "Yuan Feng", "tong bao", "Shenzong", (1078, 1085), "seal", "bronze", 25.5),
        CatalogEntry("S-553", "Yuan Feng", "tong bao", "Shenzong", (1078, 1085), "seal", "bronze", 28.0),
        CatalogEntry("S-527", "Xi Ning", "yuan bao", "Shenzong", (1068, 1077), "seal", "bronze", 24.0),
    ])


def test_retrieval_prefers_matching_script():
    c = find_candidates(_catalog(), CoinReading.from_model(YUAN_FENG))
    assert c[0].entry.id == "S-547"
    assert all(x.entry.reign_pinyin == "Yuan Feng" for x in c)  # era filter


def test_diameter_separates_same_inscription():
    seal = CoinReading.from_model(raw("元", "豐", "通", "寶", script="seal"))
    assert find_candidates(_catalog(), seal, diameter_mm=28.2)[0].entry.id == "S-553"
    assert find_candidates(_catalog(), seal, diameter_mm=25.4)[0].entry.id == "S-545"


def test_asks_for_diameter_when_it_would_help():
    seal = CoinReading.from_model(raw("元", "豐", "通", "寶", script="seal"))
    cands = find_candidates(_catalog(), seal)
    assert "diameter" in missing_information(cands, seal, None, has_reverse=False)


# ---------- end-to-end with a fake model ----------

class FakeVision:
    def __init__(self, reading, ranking=None):
        self.reading, self.ranking, self.choose_calls = reading, ranking, 0

    def read(self, images):
        return self.reading

    def choose(self, query_images, candidates):
        self.choose_calls += 1
        ids = [c[0] for c in candidates]
        return [i for i in (self.ranking or []) if i in ids] + [i for i in ids if i not in (self.ranking or [])]


@pytest.fixture
def img(tmp_path):
    p = tmp_path / "coin.jpg"
    Image.new("RGB", (64, 64), "gray").save(p)
    return p


def test_identify_end_to_end(img):
    res = identify(FakeVision(YUAN_FENG), _catalog(), img, diameter_mm=25.5, rerank=False)
    assert res.top(1)[0].entry.id == "S-547"
    assert res.reading.inscription == "元豐通寶"


def test_visual_rerank_breaks_ties(img, tmp_path):
    for n in ("a.jpg", "b.jpg"):
        Image.new("RGB", (32, 32)).save(tmp_path / n)
    cat = Catalog([CatalogEntry("S-1", "Yuan Feng", "tong bao", script="seal", diameter_mm=25, images=["a.jpg"]),
                   CatalogEntry("S-2", "Yuan Feng", "tong bao", script="seal", diameter_mm=25, images=["b.jpg"])],
                  root=tmp_path)
    model = FakeVision(raw("元", "豐", "通", "寶", script="seal"), ranking=["S-2", "S-1"])
    res = identify(model, cat, img, diameter_mm=25)
    assert res.reranked and model.choose_calls == 1
    assert res.top(1)[0].entry.id == "S-2"


# ---------- catalogue building + evaluation harness ----------

def _manifest():
    recs = []
    for seq, s, emp, cast, d in [(186, "547", "Shenzong", [1078, 1085], 25.5), (187, "547", "Shenzong", [1078, 1085], 25.5),
                                 (188, "553", "Shenzong", [1078, 1085], 28.0), (177, "533", "Shenzong", [1068, 1078], 24.0)]:
        recs.append({"seq": seq, "schjoth": s, "emperor": emp, "reign_years": [1067, 1085], "cast_years": cast,
                     "diameter_mm": d, "image": f"images/{seq}.jpg", "license": "CC0"})
    return recs


def _readings():
    return {"images/186.jpg": YUAN_FENG, "images/187.jpg": YUAN_FENG,
            "images/188.jpg": raw("元", "豐", "通", "寶", script="seal"),
            "images/177.jpg": raw("熙", "寧", "元", "寶", script="seal")}


def test_build_catalog_groups_by_schjoth():
    cat = build_catalog(_manifest(), _readings())
    by_id = {e.id: e for e in cat.entries}
    assert set(by_id) == {"S-547", "S-553", "S-533"}
    assert by_id["S-547"].script == "running" and len(by_id["S-547"].images) == 2
    assert by_id["S-533"].reign_pinyin == "Xi Ning"   # from years, not from the model


def test_leave_one_out_eval(tmp_path):
    rows = evaluate(_manifest(), _readings(), tmp_path, use_diameter=True)
    s = summarize(rows)
    assert s["photos"] == 4
    assert s["top-1"] == "100% (2/2)"   # only the two S-547 photos are answerable
    assert json.dumps(rows)              # serialisable


# ---------- app wiring (no network) ----------

def test_app_run_with_fake_model(monkeypatch, tmp_path, img):
    Image.new("RGB", (32, 32)).save(tmp_path / "a.jpg")
    cat = Catalog([CatalogEntry("S-547", "Yuan Feng", "tong bao", "Shenzong", (1078, 1085), "running",
                                diameter_mm=25.5, images=["a.jpg"], source={"author": "T", "license": "CC0"})])
    cat.save(tmp_path / "catalog.json")
    monkeypatch.setenv("COINID_CATALOG", str(tmp_path / "catalog.json"))
    import importlib
    import app
    importlib.reload(app)

    class Fake(FakeVision):
        def __init__(self, api_key=None):
            super().__init__(YUAN_FENG)
            self.usage = {"calls": 1, "input_tokens": 0, "output_tokens": 0}
    monkeypatch.setattr(app, "ClaudeVision", Fake)
    md, gallery = app.run(Image.open(img), None, 25.5, "test-key", True)
    assert "S-547" in md and "元豐通寶" in md
    assert len(gallery) == 1


# ---------- general catalogues (any dynasty, inscription stored as one pinyin string) ----------

def test_similarity_tolerates_one_bad_syllable():
    from coinid.retrieve import inscription_similarity
    assert inscription_similarity("Yuan Feng tong bao", "Yuan Feng tong bao") == 1
    assert inscription_similarity("Yuan Feng tong bao", "Yuan Feng yuan bao") == 0.75
    assert inscription_similarity("Ban Liang", "Kai Yuan tong bao") == 0


def test_model_pinyin_used_outside_northern_song():
    cat = Catalog([CatalogEntry("H7.6", "Ban Liang", diameter_mm=35, description="Diameter 35 mm"),
                   CatalogEntry("H7.7", "Ban Liang", diameter_mm=30),
                   CatalogEntry("H14.1", "Kai Yuan tong bao")])
    r = CoinReading.from_model(raw("", "半", "", "兩", script="seal") | {"pinyin": "Ban Liang"})
    assert r.reign_pinyin is None and r.query_pinyin == "Ban Liang"
    c = find_candidates(cat, r, diameter_mm=34.8)
    assert [x.entry.id for x in c] == ["H7.6", "H7.7"]


def test_mint_mark_on_reverse_separates_qing_coins():
    cat = Catalog([CatalogEntry("H22.234", "Qian Long tong bao", reverse="Boo chiowan left and right. (The Board of Revenue)"),
                   CatalogEntry("H22.277", "Qian Long tong bao", reverse="Boo guwang left and right. (Guangzhou, Guangdong)"),
                   CatalogEntry("H22.351", "Qian Long tong bao", reverse="Boo je left and right. (Hangzhou, Zhejiang)")])
    r = CoinReading.from_model(raw("乾", "寶", "隆", "通", "regular", reverse="Boo guwang") | {"pinyin": "Qian Long tong bao"})
    assert find_candidates(cat, r)[0].entry.id == "H22.277"


def test_many_ties_get_text_shortlist_then_visual(img, tmp_path):
    Image.new("RGB", (16, 16)).save(tmp_path / "x.jpg")
    entries = [CatalogEntry(f"H22.{i}", "Qian Long tong bao", description=f"variety {i}", images=["x.jpg"])
               for i in range(200, 220)]
    cat = Catalog(entries, root=tmp_path)
    model = FakeVision(raw("乾", "寶", "隆", "通", "regular") | {"pinyin": "Qian Long tong bao"},
                       ranking=["H22.215", "H22.207"])
    res = identify(model, cat, img)
    assert res.tied == 20 and "too_many_ties" in res.ask_for
    assert model.choose_calls == 2                      # text shortlist + visual
    assert res.top(1)[0].entry.id == "H22.215"
