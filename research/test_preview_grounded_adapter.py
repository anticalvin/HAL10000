from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

from preview_grounded_adapter import check_hash, find_case


class FixturePreviewBoundary(unittest.TestCase):
    def test_refuses_wrong_hash_and_wrong_architecture_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"config.json"
            path.write_text('{"hidden_size":960}')
            with self.assertRaises(ValueError):
                check_hash(path,"0"*64)

    def test_training_case_cannot_be_selected_in_fixture_view(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"data.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in (
                {"id":"seen", "split":"train"}, {"id":"fresh","split":"audit"},
                {"id":"ordinary","split":"control"},
            )))
            self.assertEqual(find_case(path,None),(None,["fresh"]))
            with self.assertRaises(ValueError):
                find_case(path,"seen")

    def test_run_requires_explicit_case_before_loading_any_model(self):
        path=Path(__file__).with_name("preview_grounded_adapter.py")
        child=subprocess.run([sys.executable,str(path),"--profile","v2","--base","missing",
                              "--adapter-dir","missing","--fixture","missing","--run"],
                             capture_output=True,text=True,check=False)
        self.assertEqual(child.returncode,2)
        self.assertIn("--run requires an explicit --case", child.stderr)


if __name__=="__main__":
    unittest.main()
