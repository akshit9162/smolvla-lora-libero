import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pipeline_script", ROOT / "scripts" / "pipeline.py")
pipeline_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline_script)


class FlakyApi:
    """run_uv_job resets once; `created` says whether the job was submitted before the reset."""

    def __init__(self, created: bool):
        self.created, self.calls, self.jobs = created, 0, []

    def run_uv_job(self, script, **kw):
        self.calls += 1
        if self.calls == 1:
            if self.created:
                self.jobs.append(SimpleNamespace(id="job-1", url="u1", labels=kw["labels"]))
            raise ConnectionError("Connection reset by peer")
        job = SimpleNamespace(id=f"job-{self.calls}", url="u", labels=kw["labels"])
        self.jobs.append(job)
        return job

    def list_jobs(self, *, labels, namespace):
        return [j for j in self.jobs if all(j.labels.get(k) == v for k, v in labels.items())]


def test_reset_before_submit_retries_once():
    api = FlakyApi(created=False)
    info = pipeline_script.submit_once(api, "s.py", wait_s=0, name="smolvla-x")
    assert api.calls == 2 and len(api.jobs) == 1 and info.id == "job-2"


def test_reset_after_submit_adopts_the_job_instead_of_duplicating():
    api = FlakyApi(created=True)
    info = pipeline_script.submit_once(api, "s.py", wait_s=0, name="smolvla-x")
    assert api.calls == 1 and len(api.jobs) == 1 and info.id == "job-1"
