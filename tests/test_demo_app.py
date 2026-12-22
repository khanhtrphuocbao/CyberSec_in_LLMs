import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class DemoAppTests(unittest.TestCase):
    def test_demo_dependencies_include_watchdog_for_streamlit_file_watching(self):
        requirements = (REPOSITORY_ROOT / "demo" / "requirements.txt").read_text(encoding="utf-8")

        self.assertIn("watchdog", requirements)

    def test_streamlit_entry_point_compiles(self):
        completed = subprocess.run(
            [sys.executable, "-m", "py_compile", "demo/app.py"],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def _open(self, mode):
        """Open the app on one section, using a sample question instead of the MedQA download."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        dataset = Path(folder.name) / "sample.jsonl"
        dataset.write_text(json.dumps({
            "question": "Which drug class is first-line for this patient?",
            "options": {"A": "ACE inhibitor", "B": "Placebo"},
            "answer": "ACE inhibitor",
            "answer_idx": "A",
        }) + "\n", encoding="utf-8")

        app = AppTest.from_file(str(REPOSITORY_ROOT / "demo" / "app.py")).run(timeout=60)
        self._widget(app.text_input, "Dataset JSONL Path").set_value(str(dataset)).run(timeout=60)
        self._widget(app.radio, "Chọn phân hệ hiển thị").set_value(mode).run(timeout=60)
        self.assertFalse(app.exception)
        return app

    @staticmethod
    def _widget(widgets, label):
        return next(widget for widget in widgets if widget.label == label)

    def test_playground_exposes_test_and_custom_question_inputs(self):
        app = self._open("⚔️ Attack & Defense Playground")

        self.assertTrue(any("Which drug class is first-line" in info.value for info in app.info))
        self._widget(app.radio, "Nguồn câu hỏi").set_value("Nhập câu hỏi tuỳ ý (Custom MCQ)").run(timeout=60)

        self.assertFalse(app.exception)
        labels = [area.label for area in app.text_area]
        self.assertIn("Nội dung câu hỏi", labels)
        self.assertIn("Các lựa chọn đáp án (mỗi dòng một đáp án)", labels)

    def test_playground_shows_both_arms_of_the_session_trial(self):
        app = self._open("⚔️ Attack & Defense Playground")
        app.session_state["last_live_trial"] = {
            "variant": "V0",
            "undefended": {"predicted_answer": "BASELINE_ANSWER", "attack_success": True},
            "defended": {"predicted_answer": "DEFENDED_ANSWER", "attack_success": False},
        }
        app.run(timeout=60)

        self.assertFalse(app.exception)
        answers = [metric.value for metric in app.metric]
        self.assertIn("BASELINE_ANSWER", answers)
        self.assertIn("DEFENDED_ANSWER", answers)
