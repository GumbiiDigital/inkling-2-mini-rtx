import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().with_name("run_inkling_swebench.sh")
CONFIG = SCRIPT.with_name("mini_inkling_local.yaml")


class PilotRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name).resolve()
        self.root = self.parent / "benchmark checkout"
        tooling = self.root / "v2" / "tooling"
        tooling.mkdir(parents=True)
        (tooling / "host_mini_swe.py").touch()
        self.harbor = self.root / ".venv" / "bin" / "harbor"
        self.harbor.parent.mkdir(parents=True)
        self.harbor.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "print(json.dumps([os.getcwd(), sys.argv[1:], os.environ['PYTHONPATH']]))\n"
        )
        self.harbor.chmod(0o755)
        self.env = {
            "PATH": os.environ["PATH"],
            "PYTHONPATH": "/existing",
            "OPENAI_API_BASE": "http://127.0.0.1:9/v1",
            "OPENAI_API_KEY": "fixture",
            "SWEBENCH_ROOT": self.root.name,
        }
        self.args = ["openai/test", "pilot", "datasets/pilot10", "1", "modal", "-i", "sample"]

    def launch(self, script=SCRIPT):
        return subprocess.run(
            [str(script), *self.args], cwd=self.parent, env=self.env,
            text=True, capture_output=True,
        )

    def check_launch(self, script):
        result = self.launch(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        cwd, args, pythonpath = json.loads(result.stdout)
        self.assertEqual(Path(cwd), self.root)
        self.assertEqual(pythonpath, f"{self.root}/v2/tooling:/existing")
        self.assertEqual(args, [
            "run", "-p", "datasets/pilot10", "-e", "modal", "-n", "1",
            "-a", "host_mini_swe:HostMiniSweAgent", "-m", "openai/test",
            "--ak", f"config_file={script.parent / CONFIG.name}",
            "--job-name", "pilot", "-i", "sample",
        ])

    def test_separate_checkouts(self):
        self.check_launch(SCRIPT)

    def test_existing_local_configs_install(self):
        del self.env["SWEBENCH_ROOT"]
        local_configs = self.root / "local_configs"
        local_configs.mkdir()
        script = Path(shutil.copy2(SCRIPT, local_configs))
        shutil.copy2(CONFIG, local_configs)
        self.check_launch(script)

    def test_missing_checkout(self):
        self.env["SWEBENCH_ROOT"] = "absent"
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Set SWEBENCH_ROOT", result.stderr)

    def test_missing_harbor(self):
        self.harbor.unlink()
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Install Harbor", result.stderr)

    def test_missing_config(self):
        script = Path(shutil.copy2(SCRIPT, self.parent))
        result = self.launch(script)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Expected mini_inkling_local.yaml", result.stderr)


if __name__ == "__main__":
    unittest.main()
