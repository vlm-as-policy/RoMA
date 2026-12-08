import py_compile
import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Generic local/cluster absolute path prefixes that should not appear in portable release files.
DISALLOWED_PATH_PATTERNS = [
    r"(?<![A-Za-z0-9_])/Users/",
    r"(?<![A-Za-z0-9_])/home/",
    r"(?<![A-Za-z0-9_])/mnt/",
    r"hdfs://",
]

MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


class RepoHygieneTests(unittest.TestCase):
    def test_all_shell_scripts_pass_bash_syntax_check(self):
        scripts = sorted(REPO_ROOT.rglob("*.sh"))
        self.assertGreaterEqual(len(scripts), 8)
        for script in scripts:
            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=f"bash -n failed for {script}:\n{proc.stderr}")

    def test_all_python_files_compile(self):
        py_files = sorted(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 15)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)

    def test_verl_patches_present_and_well_formed(self):
        upstream = (REPO_ROOT / "3rdparty" / "verl" / "UPSTREAM").read_text(encoding="utf-8")
        self.assertIn("VERL_TAG=v0.8.0", upstream)
        patches = sorted((REPO_ROOT / "3rdparty" / "verl" / "patches").glob("*.patch"))
        self.assertEqual(len(patches), 3)
        for patch in patches:
            text = patch.read_text(encoding="utf-8")
            self.assertIn("diff --git ", text, msg=f"Invalid unified diff: {patch}")

    def test_no_machine_specific_paths(self):
        compiled = [re.compile(pat, re.IGNORECASE) for pat in DISALLOWED_PATH_PATTERNS]
        text_exts = {".py", ".sh", ".md", ".yaml", ".yml", ".toml", ".jsonl", ".patch", ".txt", ".csv"}
        for path in sorted(REPO_ROOT.rglob("*")):
            if not path.is_file():
                continue
            if path == Path(__file__).resolve():
                continue
            if path.suffix not in text_exts and path.name not in ("UPSTREAM", "LICENSE", "NOTICE", ".gitignore"):
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pat in compiled:
                match = pat.search(content)
                self.assertIsNone(
                    match,
                    msg=f"Disallowed path pattern {pat.pattern!r} matched in {path.relative_to(REPO_ROOT)}: {match.group(0)!r}"
                    if match
                    else "",
                )

    def test_markdown_relative_links_resolve(self):
        for md in sorted(REPO_ROOT.rglob("*.md")):
            text = md.read_text(encoding="utf-8")
            for target in MD_LINK_RE.findall(text):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_path = target.split("#", 1)[0]
                if not rel_path:
                    continue
                resolved = (md.parent / rel_path).resolve()
                self.assertTrue(
                    resolved.exists(),
                    msg=f"Broken link {target!r} in {md.relative_to(REPO_ROOT)} -> {resolved}",
                )


if __name__ == "__main__":
    unittest.main()
