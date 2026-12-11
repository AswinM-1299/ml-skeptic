"""The skill bundles a copy of the scanner; keep it identical, and keep SKILL.md files spec-valid."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bundled_scanner_is_in_sync():
    a = (ROOT / "src/ml_skeptic/scanner.py").read_text()
    b = (ROOT / "skills/ml-skeptic/scripts/ml_skeptic.py").read_text()
    assert a == b, "run: cp src/ml_skeptic/scanner.py skills/ml-skeptic/scripts/ml_skeptic.py"


def test_skill_frontmatter():
    allowed = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
    for skill in (ROOT / "skills").iterdir():
        text = (skill / "SKILL.md").read_text()
        fm = text.split("---")[1]
        keys = {line.split(":")[0] for line in fm.splitlines() if line and not line.startswith(" ")}
        assert keys <= allowed, keys
        name = re.search(r"^name: (.+)$", fm, re.M).group(1).strip()
        desc = re.search(r"^description: (.+)$", fm, re.M).group(1).strip()
        assert name == skill.name and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64
        assert 0 < len(desc) <= 1024
        assert text.count("\n") < 500
