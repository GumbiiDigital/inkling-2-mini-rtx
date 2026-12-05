import json
from pathlib import Path
import shutil
import tempfile
import unittest

from verify_regrade import verify


class RegradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.ids = root / "ids.txt"
        self.ids.write_text("example\n")
        self.source, self.replay = root / "direct", root / "regrade"
        self.src = self.source / "example__first"
        self.dst = self.replay / "example__fresh"
        self.result = dict(task_name="suite/example", task_checksum="abc", exception_info=None,
                           verifier_result={"rewards": {"reward": 1}})
        for trial in (self.src, self.dst):
            (trial / "agent").mkdir(parents=True)
            (trial / "result.json").write_text(json.dumps(self.result))
        self.patch = self.src / "agent/model.patch"
        self.patch.write_text("sample diff")
        self.evidence = dict(task="example", patch="/original/direct/example__first/agent/model.patch", apply_rc=0)
        self.set_replay()

    def set_replay(self, **changes):
        result = dict(self.result, agent_info={"name": "patch-replay-agent"})
        result.update(changes)
        (self.dst / "result.json").write_text(json.dumps(result))
        (self.dst / "agent/replay.json").write_text(json.dumps(self.evidence))

    def check(self):
        return verify(self.ids, self.source, self.replay)

    def test_relocated_pair_and_legitimate_regrade_loss(self):
        self.assertEqual(self.check(), (1, 1, 1))
        self.set_replay(verifier_result={"rewards": {"reward": 0}})
        self.assertEqual(self.check(), (1, 0, 1))

    def test_partial_and_duplicate_trials(self):
        (self.replay / "example__interrupted" / "agent").mkdir(parents=True)
        self.assertEqual(self.check(), (1, 1, 1))
        self.ids.write_text("example\nsecond\n")
        with self.assertRaisesRegex(ValueError, "missing"):
            self.check()
        self.ids.write_text("example\n")
        shutil.copytree(self.dst, self.replay / "example__retry")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check()

    def test_invalid_trial_metadata(self):
        for change in ({"exception_info": {"exception_type": "Timeout"}},
                       {"verifier_result": {}}, {"task_checksum": "other"},
                       {"agent_info": {"name": "oracle"}}):
            with self.subTest(change=change):
                self.set_replay(**change)
                with self.assertRaises(ValueError):
                    self.check()

    def test_wrong_patch_or_failed_application(self):
        for change in ({"patch": "/other/trial/agent/model.patch"}, {"apply_rc": 1}):
            with self.subTest(change=change):
                (self.dst / "agent/replay.json").write_text(json.dumps(dict(self.evidence, **change)))
                with self.assertRaises(ValueError):
                    self.check()

    def test_empty_patch(self):
        self.patch.write_text("")
        self.evidence["patch"] = None
        self.set_replay()
        with self.assertRaisesRegex(ValueError, "empty patch"):
            self.check()
        self.set_replay(verifier_result={"rewards": {"reward": 0}})
        self.assertEqual(self.check(), (1, 0, 1))


if __name__ == "__main__":
    unittest.main()
