"""Profiler retries must validate the contents of previously exported reports."""

import json
import subprocess

from pageturn.bench import profile


def test_denied_counters_cannot_be_reused_as_a_success(tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "_binary", lambda tool: tool)
    (tmp_path / "batch1-long-ncu.ncu-rep").write_bytes(b"incomplete export")
    log = tmp_path / "batch1-long-ncu.log"
    log.write_text("==ERROR== ERR_NVGPUCTRPERM")
    assert profile.collect(["ncu"], ["batch1-long"], tmp_path) == 1
    (row,) = json.loads((tmp_path / "profile.json").read_text())
    assert row["detail"] == "ERR_NVGPUCTRPERM"
    assert row["log"] == str(log)


def test_boundary_profile_requires_real_pack_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(profile, "_binary", lambda tool: tool)
    (tmp_path / "sealing-boundary-nsys.nsys-rep").write_bytes(b"export")
    (tmp_path / "sealing-boundary-nsys.log").write_text("profile ready")
    kernels = ["_append", "_decode_paged", "PageTurn step", "FlashInfer step"]

    def stats(command, *, stdout, **kwargs):
        assert command[:2] == ["nsys", "stats"]
        print("\n".join(kernels), file=stdout)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", stats)
    assert profile.collect(["nsys"], ["sealing-boundary"], tmp_path) == 1
    kernels.append("_pack")
    assert profile.collect(["nsys"], ["sealing-boundary"], tmp_path) == 0
    (row,) = json.loads((tmp_path / "profile.json").read_text())
    assert row["status"] == "existing"
