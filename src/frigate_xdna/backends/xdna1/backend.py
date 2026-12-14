"""XDNA1 (Phoenix / Hawk Point) bf16 backend adapter."""
from __future__ import annotations

import os

from ...compiler import xdna1 as _x
from ...runtime import native as _native
from . import hardware


class Xdna1Backend:
    backend_id = _x.BACKEND_ID
    single_context = True

    def __init__(self, config=None):
        self.config = config or _x.Xdna1Config.from_env()
        self.worker_bin = self.config.worker_bin

    def identity(self) -> dict:
        return self.config.identity()

    def make_compile_job(self, supervisor, **kw):
        if not kw.get("compile_key"):
            return None
        source_path = kw.get("source_path", "") or \
            supervisor._compile_source_path(kw.get("source_sha256") or "")
        return _x.Xdna1CompileJob(
            source_sha256=kw.get("source_sha256", ""),
            compile_key=kw.get("compile_key", ""),
            source_path=source_path,
            workdir=os.path.join(supervisor.data_dir, "work",
                                 kw.get("job_uuid", "nojobs")),
            config=self.config, timeout_s=supervisor.compiler_timeout_s,
            data_dir=supervisor.data_dir)

    def spawn_worker(self, worker_bin: str):
        # Activation-side hardware gate (OPEN-02): the physical device
        # must agree with the configured target before any worker
        # exists. A refusal is re-raised as WorkerError("WORKER_SPAWN")
        # so the supervisor's existing policy inhibits activation —
        # never an auto-retry, and the exception stays inside the
        # worker-error contract instead of escaping activation.
        # Offline compilation does not pass through here and stays
        # device-free.
        try:
            hardware.check_ready(self.config.target, self.config.device)
        except hardware.HardwareRefused as e:
            raise _native.WorkerError("WORKER_SPAWN", str(e)) from e
        return _native.NativeWorker.spawn(
            worker_bin, list(self.config.lib_dirs),
            xrt_root=self.config.xrt_root, use_shm=True,
            extra_env={
                # runtime gate inputs for the worker process: the
                # configured accelerator and the explicitly selected
                # target (npu2 serving is experimental opt-in)
                "FXDNA_XDNA1_DEVICE": self.config.device,
                "FXDNA_XDNA1_TARGET": self.config.target,
            })
