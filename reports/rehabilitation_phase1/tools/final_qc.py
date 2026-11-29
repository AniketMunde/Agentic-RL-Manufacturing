"""Refresh the handoff inventory and verify preserved evidence without rerunning tests."""
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/rehabilitation_phase1"
EVIDENCE = REPORT / "evidence"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


baseline = read_json(ROOT / "artifacts/historical_v1/baseline_manifest.json")
verification = read_json(EVIDENCE / "historical_verification.json")
archive = ROOT / "artifacts/historical_v1/snapshot.zip"
assert hashlib.sha256(archive.read_bytes()).hexdigest() == verification["snapshot_sha256"]
with zipfile.ZipFile(archive) as snapshot:
    for name, metadata in baseline["files"].items():
        assert hashlib.sha256(snapshot.read(name)).hexdigest() == metadata["sha256"], name
        if name.startswith("reports/") or name.startswith("models/") or name.startswith("results/"):
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == metadata["sha256"], name

required = [
    "PHASE0_BASELINE_MANIFEST.md", "PHASE1_IMPLEMENTATION_PLAN.md",
    "PHASE1_IMPLEMENTATION_JOURNAL.md", "ARCHITECTURE_BEFORE_AND_AFTER.md",
    "DOMAIN_AND_OBSERVATION_CONTRACTS.md", "REGRESSION_TEST_REPORT.md",
    "SCENARIO_AND_EVALUATION_PROTOCOL.md", "DEPENDENCY_REPRODUCIBILITY_REPORT.md",
    "HISTORICAL_ARTIFACT_VERIFICATION.md", "PHASE1_ACCEPTANCE_REPORT.md",
    "PHASE2_PPO_EXPERIMENT_PROPOSAL.md",
]
assert all((REPORT / name).is_file() for name in required)
subprocess.run(["git", "-c", "core.safecrlf=false", "diff", "--check"], cwd=ROOT, check=True)
inventory_path = EVIDENCE / "final_worktree.json"
inventory = read_json(inventory_path)
created = []
for folder in ["src", "experiments", "reports/rehabilitation_phase1", "artifacts/historical_v1", "scenarios"]:
    for path in (ROOT / folder).rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            name = path.relative_to(ROOT).as_posix()
            if name not in baseline["files"]:
                created.append(name)
created.extend(name for name in ["README.md", "requirements.lock.txt", "pytest.ini"] if name not in baseline["files"])
inventory["created_phase0_phase1_files"] = sorted(set(created))
inventory["generated_run_files_git_ignored"] = sorted(
    path.relative_to(ROOT).as_posix() for path in (ROOT / "runs/phase1").rglob("*") if path.is_file()
)
inventory["branch"] = git("branch", "--show-current")
inventory["modified_tracked_files"] = git("diff", "--name-only").splitlines()
inventory["diff_stat_tracked_only"] = git("-c", "core.safecrlf=false", "diff", "--stat") + "\n"
inventory["whitespace_check_exit"] = 0
inventory["final_qc"] = {"required_reports_present": len(required), "all_preservation_hashes_rechecked": True}
inventory_path.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
(EVIDENCE / "final_git_status.txt").write_text(git("status", "--short", "--untracked-files=all") + "\n", encoding="utf-8")
(EVIDENCE / "final_git_diff_stat.txt").write_text(inventory["diff_stat_tracked_only"], encoding="utf-8")
print(json.dumps({"reports": len(required), "archive_members_verified": len(baseline["files"]),
                  "created_phase_files": len(inventory["created_phase0_phase1_files"]),
                  "generated_ignored_run_files": len(inventory["generated_run_files_git_ignored"]),
                  "branch": inventory["branch"], "whitespace_check": "PASS"}, indent=2))
