# Verifying a pilot10 result

Run this from the Inkling stack checkout, passing the source job and its
fresh-container regrade. The default manifest is `swebench/pilot10_ids.txt`.

```bash
python3 swebench/verify_regrade.py /path/to/jobs/direct /path/to/jobs/direct-regrade
```

The command reports first-pass and replay scores only after it finds one
completed trial per expected task in each job, matching task checksums, binary
rewards, and a replay record for each source patch. A patch that applies cleanly
can still fail its tests and earn zero. A missing trial, verifier exception,
or failed patch application exits nonzero. For an interrupted run, report the
number of completed regrades alongside the planned denominator.

## Recovering a run after a Spot interruption

Keep the Harbor job directories on persistent storage. Copy completed trial
results, source patches and replay records off the VM as it runs. Alert on a VM
interruption and on completion of each regrade so that the researcher can tell
which score is available while the next arm runs.

With Harbor 0.22.0, restore the original checkout, job paths, model endpoint
and Python environment. Save a copy of the interrupted job before resuming.
Harbor can remove incomplete trial directories during recovery. For example,
from the SWE-bench Pro checkout:

```bash
PYTHONPATH=v2/tooling .venv/bin/harbor job resume -p jobs/direct-regrade
```

Resume the phase that was interrupted. In our trial, all ten source patches had
already been generated, eight regrades had finished, and resuming the replay
completed the remaining two. The verifier above also works on a relocated copy
of the artifacts. It checks the source trial and patch filename recorded by
Harbor. Archive the original patch bytes alongside those records.

## Independent SGLang baseline

On one RTX PRO 6000, Zero-Cool-Mini passed **10/10 first-pass and 10/10
fresh-container regrades**, with zero trial exceptions in both jobs. This was
one run of the public ten-task pilot at 120 steps using the checked-in
HostMiniSweAgent configuration. The NodeBB reference patch passed and an empty
patch failed in the instrument check.

The agent used 735 calls in total (73.5 per task). Teleport exhausted the
120-step allowance and its captured patch still passed replay. Proton Mail
submitted after 85 calls and passed replay. The fresh score already reaches the
pilot ceiling. For the 160-step follow-up, compare any per-task regressions
and agent calls alongside pass rate. A single ten-task run cannot establish
that one runtime is better.

| Component | Revision |
| --- | --- |
| Zero-Cool-Mini | `0cf85ede3361856865c7cdde3da89a01adb52970` |
| SGLang | `lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de` (TP=1, EP=1, DSPARK) |
| SWE-bench Pro V2 | `66f92766bba642462d4bbe5479e83f91f9211862` |
| Pilot list and agent settings | `814cb07b10a0eeeb19c0d0f052093ab153338c1e` (same files at `10fa3b7`) |
| Harness | Harbor 0.22.0, mini-swe-agent 2.4.6, one concurrent trial |

The SGLang run used direct inference. The TensorFold and Consensus measurements
in the main README were obtained in separate runs.

Each baseline patch below passed fresh replay. The SHA-256 prefixes identify
the archived patches used in this run.

| Repository | Agent calls | Patch digest (first 12 hex digits) |
| --- | ---: | --- |
| NodeBB/NodeBB | 76 | `8e027d205094` |
| ansible/ansible | 85 | `bd34bb2b7bbb` |
| element-hq/element-web | 104 | `e693380fbd1b` |
| flipt-io/flipt | 44 | `53f05443d58f` |
| future-architect/vuls | 44 | `b6da9a46eef3` |
| gravitational/teleport | 120 | `6680616333d8` |
| internetarchive/openlibrary | 29 | `0293c5466b1b` |
| navidrome/navidrome | 55 | `aab518540074` |
| protonmail/webclients | 85 | `871907ffb727` |
| qutebrowser/qutebrowser | 93 | `e9ca16b251ec` |
