"""The steps of .github/workflows/mlops.yml that need Azure ML or the local cluster.

They run on a GitHub runner on the laptop, which is signed in to Azure and can reach the
cluster. Every step uses only the standard library, so the runner needs no packages.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, MODEL = "complaints-raw", "complaint-router"
# Where Azure ML stores the output `raw` of azure/data.yml
OUTPUT_PATH = "azureml://datastores/workspaceblobstore/paths/azureml/{job}/raw/"
NAMESPACE, CONTEXT = "complaint-router", "docker-desktop"
FINISHED = {"Completed", "Failed", "Canceled"}
# A change in one of these files can change the model. Changes to the API can't.
TRAINING_FILES = ["azure/**/*", *(f"src/complaint_router/{n}.py" for n in
                  ("labels", "text", "prepare", "train", "quality_gate"))]
API_PATHS = ["src", "k8s", "Dockerfile", "pyproject.toml", "uv.lock"]


def run(*command, check: bool = True, **options) -> subprocess.CompletedProcess:
    # On Windows, az is a .cmd file next to a Linux script with the same name
    names = [command[0] + end for end in (".cmd", ".exe", "")]
    program = next(filter(None, map(shutil.which, names)), command[0])
    options = {"capture_output": True, "text": True, "encoding": "utf-8", "cwd": ROOT} | options
    result = subprocess.run([program, *map(str, command[1:])], **options)
    if check and result.returncode:
        sys.exit(f"{' '.join(map(str, command[:4]))} failed:\n{result.stderr or result.stdout}")
    return result


def az(*command, check: bool = True):
    """Call Azure ML. Without check, the answer is None when the call fails."""
    place = ["--subscription", os.environ["AZURE_SUBSCRIPTION"]]
    place += ["-g", os.environ["AZURE_GROUP"], "-w", os.environ["AZURE_WORKSPACE"]]
    result = run("az", "ml", *command, *place, "-o", "json", check=check)
    return json.loads(result.stdout) if result.returncode == 0 and result.stdout.strip() else None


def output(**values) -> None:
    """Pass values to the next jobs, and show them in the log."""
    for name, value in values.items():
        value = str(value).lower() if isinstance(value, bool) else value
        print(f"{name}={value}")
        if path := os.environ.get("GITHUB_OUTPUT"):
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"{name}={value}\n")


def summary(text: str) -> None:
    """Show a line on the page of the workflow run."""
    print(text)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n\n")


def data_version() -> str:
    """The version in azure/pipeline.yml decides which data is used."""
    text = (ROOT / "azure/pipeline.yml").read_text(encoding="utf-8")
    return re.search(rf"azureml:{DATA}:(\d+)", text)[1]


def fingerprint() -> str:
    """A short code for everything that determines the model, including the data version."""
    files = sorted({f for pattern in TRAINING_FILES for f in ROOT.glob(pattern) if f.is_file()})
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(ROOT).as_posix().encode())
        # The same on Windows and Linux
        digest.update(file.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def already_trained(jobs: list[dict], code: str) -> bool:
    """Accepted and rejected models both count: training again would give the same model."""
    for job in jobs:
        tags = job.get("tags") or {}
        if tags.get("fingerprint") == code and (
            job["status"] == "Completed" or tags.get("outcome") == "rejected"
        ):
            return True
    return False


def next_version(tags: list[str], major: str, model: str) -> str:
    """API version: major.model.patch. A new model raises the middle number, other changes
    raise the last one. The major number comes from pyproject.toml and is raised by hand
    when the API changes in a way that breaks existing software."""
    found = [re.fullmatch(rf"v{major}\.{model}\.(\d+)", tag) for tag in tags]
    return f"{major}.{model}.{max((int(m[1]) for m in found if m), default=-1) + 1}"


def check(args) -> None:
    """Decide which of the next steps are needed."""
    version, code = data_version(), fingerprint()
    # Stops on errors, so a failed sign-in never looks like missing data
    known = DATA in {d["name"] for d in az("data", "list")}
    new_data = not known or version not in {d["version"] for d in az("data", "list", "-n", DATA)}
    jobs = az("job", "list", "--max-results", "100") or []
    train = args.force or new_data or not already_trained(jobs, code)
    last = run("git", "describe", "--tags", "--match", "v[0-9]*", "--abbrev=0", check=False)
    changed = last.returncode != 0 or run(
        "git", "diff", "--quiet", last.stdout.strip(), "HEAD", "--", *API_PATHS, check=False
    ).returncode != 0
    output(new_data=new_data, train=train, api_changed=changed, data_version=version)
    for name, needed in {
        f"Download data version {version}": new_data,
        "Train a model": train,
        "Build and deploy for changed code": changed,
    }.items():
        summary(f"- {name}: {'**needed**' if needed else 'skipped, nothing changed'}")


def submit(file: str, *options) -> tuple[str, str]:
    """Start a job in Azure ML and wait until it ends."""
    job = az("job", "create", "-f", file, *options)
    print(f"Started {job['name']}", flush=True)
    while True:
        time.sleep(30)
        # None after a short network problem: just try again
        status = (az("job", "show", "-n", job["name"], check=False) or {}).get("status")
        if status in FINISHED:
            print(f"{job['name']}: {status}", flush=True)
            return job["name"], status


def data(args) -> None:
    """Download the data in Azure and register it as a data asset."""
    version = args.version or data_version()
    name, status = submit("azure/data.yml", "--set", f"inputs.version={version}")
    if status != "Completed":
        sys.exit(f"{name} ended as {status}")
    # Only now, so an incomplete download never looks like a finished data version
    az("data", "create", "-n", DATA, "-v", version, "--type", "uri_folder",
       "--path", OUTPUT_PATH.format(job=name), "--set", f"tags.job={name}")
    summary(f"Registered data asset `{DATA}:{version}`")


def rejection(job: str) -> str | None:
    """The reason when the quality gate refused the model, None for any other problem."""
    steps = az("job", "list", "--parent-job-name", job) or []
    gate = next((s["name"] for s in steps if s["display_name"] == "quality_gate"), None)
    if not gate:
        return None
    with tempfile.TemporaryDirectory() as folder:
        place = ("job", "download", "-n", gate, "--download-path", folder)
        az(*place, check=False)
        for log in Path(folder).rglob("*.txt"):
            if m := re.search(r"^Rejected: .*$", log.read_text("utf-8", "replace"), re.M):
                return m[0].strip()
    return None


def train(args) -> None:
    """Train in Azure ML. Only an accepted model is tagged, and released on GitHub."""
    before = {m["version"] for m in az("model", "list", "-n", MODEL) or []}
    commit, code, version = os.environ.get("GITHUB_SHA", "local"), fingerprint(), data_version()
    tags = [f"tags.fingerprint={code}", f"tags.git_commit={commit}", f"tags.data_version={version}"]
    job, status = submit("azure/pipeline.yml", "--set", *tags)
    if status != "Completed":
        if reason := rejection(job):
            az("job", "update", "-n", job, "--set", "tags.outcome=rejected")
            summary(f"{reason}. The current model stays in use.")
            return output(model_version="")
        sys.exit(f"{job} ended as {status}")

    new = {m["version"] for m in az("model", "list", "-n", MODEL)} - before
    if len(new) != 1:
        sys.exit(f"Expected one new model version, found {sorted(new)}")
    model = new.pop()
    with tempfile.TemporaryDirectory() as folder:
        place = ("model", "download", "-n", MODEL, "-v", model, "--download-path", folder)
        az(*place, check=False)
        file = next(Path(folder).rglob("model.joblib"))
        scores = json.loads((file.parent / "comparison.json").read_text(encoding="utf-8"))
        old, best = (scores[k]["macro_f1"] for k in ("current_model", "new_model"))
        az("model", "update", "-n", MODEL, "-v", model, "--set", f"tags.data_version={version}",
           f"tags.git_commit={commit}", f"tags.macro_f1={best:.4f}")
        notes = (
            f"Trained in Azure ML by job `{job}`, from commit {commit[:7]} and data version "
            f"{version}.\n\nMacro F1 on the same complaints: {best:.4f}, previous model {old:.4f}."
        )
        run("gh", "release", "create", f"model-v{model}", file, "--target", commit,
            "--title", f"Model version {model}", "--notes", notes)
    summary(f"Accepted model version {model}: macro F1 {best:.4f}, previous model {old:.4f}")
    output(model_version=model)


def version(args) -> None:
    """Choose the model for the image and the version of the API."""
    tags = run("git", "tag", "--list").stdout.split()
    models = [int(t.removeprefix("model-v")) for t in tags if re.fullmatch(r"model-v\d+", t)]
    model = args.model or str(max(models))
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    major = re.search(r'^version = "(\d+)\.', project, re.M)[1]
    output(model=model, api=next_version(tags, major, model))


def kubectl(*command, **options) -> subprocess.CompletedProcess:
    return run("kubectl", "--context", CONTEXT, "-n", NAMESPACE, *command, **options)


def write_docker_login(folder: Path, user: str, token: str) -> None:
    """`docker login` would save the sign-in for the whole laptop, also with another
    DOCKER_CONFIG. The token expires after the run, and then every pull would be refused."""
    login = base64.b64encode(f"{user}:{token}".encode()).decode()
    config = {"auths": {"ghcr.io": {"auth": login}}}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")


def deploy(args) -> None:
    """Update the local cluster to a published image, and go back if the update fails."""
    local = f"complaint-router:{args.api}"
    with tempfile.TemporaryDirectory() as folder:
        # The image is private
        write_docker_login(Path(folder), os.environ["GITHUB_ACTOR"], os.environ["GH_TOKEN"])
        env = os.environ | {"DOCKER_CONFIG": folder}
        run("docker", "pull", f"{args.image}:{args.api}", env=env)
        run("docker", "tag", f"{args.image}:{args.api}", local)
        archive = Path(folder) / "image.tar"
        run("docker", "save", local, "-o", archive)
        for node in run("kubectl", "--context", CONTEXT, "get", "nodes", "-o", "name").stdout.split():
            node = node.removeprefix("node/")
            run("docker", "cp", archive, f"{node}:/image.tar")
            run("docker", "exec", node, "ctr", "-n", "k8s.io", "images", "import", "/image.tar")
            run("docker", "exec", node, "rm", "/image.tar")

    # Keep the password of the existing database, or make one for a new cluster
    path = "{.spec.template.spec.containers[0].env[?(@.name=='POSTGRES_PASSWORD')].valueFrom.secretKeyRef.name}"
    found = kubectl("get", "deployment", "api", "-o", f"jsonpath={path}", check=False)
    password = secrets.token_hex(16)
    if found.returncode == 0:
        secret = json.loads(kubectl("get", "secret", found.stdout.strip(), "-o", "json").stdout)
        password = base64.b64decode(secret["data"]["POSTGRES_PASSWORD"]).decode()

    with tempfile.TemporaryDirectory() as folder:
        files = Path(shutil.copytree(ROOT / "k8s", Path(folder) / "k8s"))
        (files / "database.env").write_text(f"POSTGRES_PASSWORD={password}\n", encoding="utf-8", newline="\n")
        config = files / "kustomization.yml"
        text, n = re.subn(r'newTag: ".*"', f'newTag: "{args.api}"', config.read_text(encoding="utf-8"))
        assert n == 1, "kustomization.yml must contain one newTag"
        config.write_text(text, encoding="utf-8")
        print(run("kubectl", "--context", CONTEXT, "apply", "-k", files).stdout)

    ready = kubectl("rollout", "status", "deployment/api", "--timeout=240s", check=False)
    test = None
    if ready.returncode == 0:
        script = (ROOT / "k8s/smoke_test.py").read_text(encoding="utf-8")
        test = kubectl("exec", "-i", "deployment/api", "-c", "api", "--", "python", "-",
                       args.model, args.api, input=script, check=False)
    if not test or test.returncode:
        kubectl("rollout", "undo", "deployment/api", check=False)
        sys.exit(f"Update failed, went back to the previous version.\n{ready.stderr}{test.stderr if test else ''}")
    print(test.stdout)
    print(kubectl("get", "pods,deployment", "-o", "wide").stdout)
    summary(f"The local cluster now runs API {args.api} with model version {args.model}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    s = steps.add_parser("check")
    s.add_argument("--force", action="store_true", help="train even if nothing changed")
    s.set_defaults(run=check)
    s = steps.add_parser("data")
    s.add_argument("--version", help="default: the version in azure/pipeline.yml")
    s.set_defaults(run=data)
    steps.add_parser("train").set_defaults(run=train)
    s = steps.add_parser("version")
    s.add_argument("--model", help="default: the newest released model")
    s.set_defaults(run=version)
    s = steps.add_parser("deploy")
    for name in ("--image", "--api", "--model"):
        s.add_argument(name, required=True)
    s.set_defaults(run=deploy)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
