#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Checks scripts/forward-merge.py on a repository with two release lines, `stable` and `develop`.

* a merge of a dependency update on `stable`: the version of `develop` is bumped, and `Cargo.lock` takes the newer
  versions of `stable`, those that `stable` locked for a raised requirement, a new dependency, a dependency that an
  update brings in too and one of a feature that is not on by default, but keeps the newer ones of `develop`, one that
  a requirement of `develop` rejects and one it pinned in its manifest, and lists those not taken, with a git
  dependency that `stable` updated, but not a crate of the workspace that `stable` bumped, whose version becomes the
  next pre-release of the higher of its versions on the two lines, nor one that inherits the version of the release,
  which is bumped with it once; the merge runs with the variables that git sets for a hook
* the same merge into a line of the same minor: the script refuses it, and changes nothing
* the same merge into a line of a newer minor at a release, which has the versions of all the crates at least as high:
  each crate that `stable` changed gets the first pre-release of the next patch of its version
* a merge with local changes: the script refuses it, and keeps them
* a merge of a change on `up/stream/stable` that keeps its version, such as a CI workflow: the version of `develop` is
  kept, and the commit names the line without the remote, whose name has a slash; the same change into the line at a
  release, whose crates are all as high or higher, keeps the versions of all of them
* a merge of a line that is already merged: nothing is done
* a merge with a conflict in the code and a real one in `Cargo.toml`, run from a subdirectory: the script stops with the
  files to resolve and the ways to go on, the markers name the two sides, a failed commit gives the same ways, and
  `--continue` finishes the merge, even after the line has moved on
* a merge whose merge base cannot be found: git's error gives the ways to go on
* a merge that an untracked file stops: the script ends it, with the work tree as it was, and offers no `--continue`
* a merge whose manifests cannot be resolved: the script says so, gives the ways to go on, and an abort undoes it;
  once the manifest is fixed in a merge made again, `--continue` finishes it

It needs the crates.io index, as `cargo update --precise` does.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from lib.cmd import UTF8
from lib.git import isolated_env

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "forward-merge.py"
# The root manifest of the release, which the cases change on each line.
MANIFEST = (HERE / "test-forward-merge.toml").read_text(**UTF8)
MAIN = 'fn main() { println!("base"); }\n'
# Metadata of the release with the text of its version line on develop, which cargo does not read.
METADATA = '\n[package.metadata.notes]\nversion = "0.37.0-alpha.44"\n'
# A pin on stable that cargo cannot resolve with the one of develop, `=1.0.6`.
PIN = '\n[build-dependencies]\nfnv = "=1.0.7"\n'
# The ways to go on with a merge that the script left in progress.
WAYS = ("--continue", "git merge --abort")
# The manifest of a crate of the workspace that inherits the version of the release.
COMMON = (HERE / "test-forward-merge-common.toml").read_text(**UTF8)
# The manifest of a crate that the release depends on through git.
DEPENDENCY = (HERE / "test-forward-merge-dep.toml").read_text(**UTF8)


class StopError(Exception):
    """A case cannot go on, because the script failed."""

    def __init__(self, case: str, proc: subprocess.CompletedProcess[str]) -> None:
        """Describe the failure of the script in a case."""
        super().__init__(f"{case}: the script failed: {proc.stderr}")


class Repo:
    """A test repository, with the environment of the caller kept out of its commands."""

    def __init__(self, path: Path) -> None:
        """Make the environment of the commands in a directory."""
        self.path = path
        self.env = isolated_env()

    def run(self, *args: str, cwd: str = "", env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        """Run a command in the repository, or in a directory in it, with more variables, returning its output."""
        env = self.env | (env or {})
        return subprocess.run(args, cwd=self.path / cwd, env=env, check=False, capture_output=True, **UTF8)

    def must(self, *args: str) -> str:
        """Run a command, returning its output, or exit with its errors if it fails."""
        proc = self.run(*args)
        if proc.returncode != 0:
            sys.exit(f"{' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout

    def read(self, path: str) -> str:
        """Read a file of the repository."""
        return (self.path / path).read_text(**UTF8)

    def write(self, path: str, text: str) -> None:
        """Write a file in the repository."""
        (self.path / path).write_text(text, **UTF8)

    def edit(self, path: str, old: str, new: str) -> None:
        """Replace text in a file of the repository."""
        self.write(path, self.read(path).replace(old, new, 1))

    def lock(self, *specs: str) -> None:
        """Set the locked versions of packages, each given as `name=new`, or `name@old=new` for one of several."""
        for spec in specs:
            package, version = spec.split("=")
            self.must("cargo", "update", "--quiet", "--package", package, "--precise", version)

    def commit(self, message: str) -> None:
        """Commit every change."""
        self.must("git", "add", "-A")
        self.must("git", "commit", "--quiet", "-m", message)

    def merge(self, *args: str, cwd: str = "", env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        """Run the forward-merge script."""
        return self.run(str(SCRIPT), *args, cwd=cwd, env=env)

    def merged(
        self, case: str, *args: str, cwd: str = "", env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run the forward-merge script, which must succeed."""
        proc = self.merge(*args, cwd=cwd, env=env)
        if proc.returncode != 0:
            raise StopError(case, proc)
        return proc

    def subject(self) -> str:
        """Return the subject of the last commit."""
        return self.must("git", "log", "-1", "--format=%s").strip()

    def packages(self) -> list[Any]:
        """Return the packages that `cargo metadata` reports for the working tree."""
        args = ("cargo", "metadata", "--format-version", "1", "--locked", "--all-features")
        return list(json.loads(self.must(*args))["packages"])

    def version(self) -> str:
        """Return the version of the release in the working tree."""
        return self.locked()["hl"]

    def locked(self) -> dict[str, str]:
        """Return the locked version of each package in the working tree."""
        return {entry["name"]: entry["version"] for entry in self.packages()}


def dependency(repo: Repo) -> Path:
    """Make a crate in a git repository of its own, which the release depends on, and return its path."""
    path = repo.path / "vendor" / "dep"
    (path / "src").mkdir(parents=True)
    repo.write("vendor/dep/Cargo.toml", DEPENDENCY)
    repo.write("vendor/dep/src/lib.rs", "")
    for args in (("init", "--quiet", "--initial-branch", "main"), ("add", "-A"), ("commit", "--quiet", "-m", "one")):
        repo.must("git", "-C", str(path), *args)
    return path


def crates(repo: Repo) -> None:
    """Make the crates that the release depends on through their paths.

    They are a crate of the workspace, one that inherits its version, and one that the workspace excludes, which cargo
    reports with no source, as it does the members.
    """
    rename = DEPENDENCY.replace
    for name, manifest in (
        ("sub", rename('name = "dep"', 'name = "sub"')),
        ("common", COMMON),
        ("local", rename('name = "dep"', 'name = "local"')),
    ):
        (repo.path / name / "src").mkdir(parents=True)
        repo.write(f"{name}/Cargo.toml", manifest)
        repo.write(f"{name}/src/lib.rs", "")


def init(repo: Repo) -> None:
    """Make the release v0.36.5, and the two lines from it."""
    repo.must("git", "init", "--quiet", "--initial-branch", "develop")
    repo.write(".gitignore", "target\nvendor\n")
    dep = dependency(repo)
    repo.write(
        "Cargo.toml", MANIFEST.replace("[dependencies]\n", f'[dependencies]\ndep = {{ git = "{dep.as_uri()}" }}\n')
    )
    crates(repo)
    (repo.path / "src").mkdir()
    repo.write("src/main.rs", MAIN)
    repo.must("cargo", "generate-lockfile", "--quiet")
    repo.lock("fnv=1.0.6", "half=2.2.1", "itoa=1.0.10", "memchr=2.7.1", "smallvec=1.10.0", "scopeguard=1.1.0")
    repo.commit("chore: release v0.36.5")
    repo.must("git", "tag", "v0.36.5")

    # A dependency update on stable, with a requirement raised and a dependency added, each locked below the newest, an
    # update of half, whose new version brings in cfg-if, which sorts before it, updates of fnv, smallvec and the
    # optional scopeguard, and a bump of a crate of the workspace.
    repo.must("git", "switch", "--quiet", "--create", "stable")
    repo.edit("Cargo.toml", 'version = "0.36.5"', 'version = "0.36.6-alpha.1"')
    repo.edit("sub/Cargo.toml", 'version = "0.1.0"', 'version = "0.1.1"')
    repo.edit("local/Cargo.toml", 'version = "0.1.0"', 'version = "0.1.1"')
    repo.edit("Cargo.toml", 'itoa = "1"\n', 'itoa = "1.0.11"\nhex = "0.4"\n')
    repo.must("cargo", "update", "--workspace", "--quiet")
    repo.lock(
        "itoa=1.0.11",
        "hex=0.4.2",
        "memchr=2.7.2",
        "half=2.3.1",
        "cfg-if=1.0.0",
        "fnv=1.0.7",
        "smallvec=1.11.1",
        "scopeguard=1.2.0",
    )
    repo.must("git", "-C", str(dep), "commit", "--quiet", "--allow-empty", "-m", "two")
    repo.must("cargo", "update", "--quiet", "--package", "dep")
    repo.commit("build(deps): update dependencies (#1)")

    # A feature on develop, which updates one of the packages further than stable, limits another one to its series,
    # and pins a third one in the manifest.
    repo.must("git", "switch", "--quiet", "develop")
    repo.edit("Cargo.toml", 'version = "0.36.5"', 'version = "0.37.0-alpha.43"')
    repo.edit("Cargo.toml", "[dev-dependencies]\n", '[dev-dependencies]\nryu = "1"\n')
    repo.edit("Cargo.toml", 'fnv = "1"', 'fnv = "=1.0.6"')
    repo.edit("Cargo.toml", 'smallvec = "1"', 'smallvec = "~1.10"')
    repo.must("cargo", "update", "--workspace", "--quiet")
    repo.lock("memchr=2.7.4")
    repo.commit("feat: add something (#2)")


def ours(text: str) -> str:
    """Resolve the conflicts in a file with our side."""
    return re.sub(r"<{7}.*?\n(.*?)={7}\n.*?>{7}.*?\n", r"\1", text, flags=re.DOTALL)


def check(failures: list[str], case: str, what: str, actual: object, expected: object) -> None:
    """Record a failure if a value is not the expected one."""
    if actual != expected:
        failures.append(f"{case}: {what} is {actual!r}, expected {expected!r}")


def check_error(failures: list[str], case: str, message: str, proc: subprocess.CompletedProcess[str]) -> None:
    """Record a failure if the errors of a command do not have a message."""
    if message not in proc.stderr:
        failures.append(f"{case}: the errors do not have {message!r}: {proc.stderr}")


def check_ways(failures: list[str], case: str, what: str, proc: subprocess.CompletedProcess[str]) -> None:
    """Record a failure if the errors of the script do not give both ways to go on with a merge it left."""
    ways = [way for way in WAYS if way in proc.stderr]
    check(failures, case, what, ways, list(WAYS))


def merging(repo: Repo) -> bool:
    """Return whether a merge is in progress in the repository."""
    return repo.run("git", "rev-parse", "--verify", "--quiet", "MERGE_HEAD").returncode == 0


def merge_update(repo: Repo, failures: list[str]) -> None:
    """Merge the dependency update, and land the merge on develop."""
    case = "dependency update"
    repo.must("git", "switch", "--quiet", "--create", "merge-1", "develop")
    # A hook of git sets these, which point git at the repository and its index from any directory.
    hook = {"GIT_DIR": str(repo.path / ".git"), "GIT_INDEX_FILE": str(repo.path / ".git" / "index")}
    proc = repo.merged(case, "stable", "--into", "develop", env=hook)
    check(failures, case, "the version", repo.version(), "0.37.0-alpha.44")
    locked = repo.locked()
    for name, version in {
        "itoa": "1.0.11",
        "hex": "0.4.2",
        "memchr": "2.7.4",
        "half": "2.3.1",
        "cfg-if": "1.0.0",
        "fnv": "1.0.6",
        "smallvec": "1.10.0",
        "scopeguard": "1.2.0",
        "sub": "0.1.2-alpha.1",
        "local": "0.1.1",
        "common": "0.37.0-alpha.44",
    }.items():
        check(failures, case, f"the locked {name}", locked.get(name), version)
    crates, _, lock = proc.stdout.partition("- Package versions taken")
    check(
        failures,
        case,
        "the crates",
        re.findall(r"`(\S+)` (\S+) → (\S+)", crates),
        [("common", "0.37.0-alpha.43", "0.37.0-alpha.44"), ("sub", "0.1.0", "0.1.2-alpha.1")],
    )
    taken = re.findall(r"`(\S+)` (\S+) → (\S+)", lock)
    expected = [
        ("cfg-if", "none", "1.0.0"),
        ("half", "2.2.1", "2.3.1"),
        ("hex", "none", "0.4.2"),
        ("itoa", "1.0.10", "1.0.11"),
        ("scopeguard", "1.1.0", "1.2.0"),
    ]
    check(failures, case, "the versions taken", taken, expected)
    skipped = re.findall(r"^  - `(\S+)` (.*?): (.*)$", proc.stdout, re.MULTILINE)
    lock = repo.must("git", "show", "stable:Cargo.lock")
    origin = re.search(r'^source = "(git\+\S+)"$', lock, re.MULTILINE)
    expected = [
        ("dep", f"0.1.0 {origin[1] if origin else '?'}", "not from a registry, so it is not replayed"),
        ("fnv", "1.0.7", "the lock has 1.0.6"),
        ("memchr", "2.7.2", "the lock has 2.7.4"),
        ("smallvec", "1.11.1", "the lock has 1.10.0"),
    ]
    check(failures, case, "the versions not taken", skipped, expected)
    check(failures, case, "the commit", repo.subject(), "build: merge stable into develop")
    repo.must("git", "switch", "--quiet", "develop")
    repo.must("git", "merge", "--quiet", "--ff-only", "merge-1")


def merge_refused(repo: Repo, failures: list[str]) -> None:
    """Merge the dependency update into a line of the same minor, which the script refuses before any change."""
    case = "same minor"
    repo.must("git", "switch", "--quiet", "--create", "merge-release", "v0.36.5")
    proc = repo.merge("stable", "--into", "release/0.36")
    check(failures, case, "the exit status", proc.returncode, 1)
    found = re.findall(r"stable at (\S+) is not older than the target at (\S+):", proc.stderr)
    check(failures, case, "the versions refused", found, [("0.36.6-alpha.1", "0.36.5")])
    check(failures, case, "the merge", "in progress" if merging(repo) else "none", "none")
    check(failures, case, "the changes", repo.must("git", "status", "--porcelain"), "")
    repo.must("git", "switch", "--quiet", "develop")


def merge_release(repo: Repo, failures: list[str]) -> None:
    """Merge the dependency update into a line of a newer minor at a release, whose crates are all as high or higher."""
    case = "release target"
    repo.must("git", "switch", "--quiet", "--create", "release-0.37", "v0.36.5")
    repo.edit("Cargo.toml", 'version = "0.36.5"', 'version = "0.37.0"')
    repo.edit("sub/Cargo.toml", 'version = "0.1.0"', 'version = "0.1.1"')
    repo.must("cargo", "update", "--workspace", "--quiet")
    repo.commit("chore: release v0.37.0")
    repo.must("git", "switch", "--quiet", "--create", "merge-release-0.37", "release-0.37")
    repo.merged(case, "stable", "--into", "release/0.37")
    locked = repo.locked()
    for name, version in {"hl": "0.37.1-alpha.1", "common": "0.37.1-alpha.1", "sub": "0.1.2-alpha.1"}.items():
        check(failures, case, f"the version of {name}", locked.get(name), version)
    repo.must("git", "switch", "--quiet", "develop")


def merge_ci(repo: Repo, failures: list[str]) -> None:
    """Merge a change on stable that keeps its version, then merge it again."""
    case = "CI change"
    repo.must("git", "switch", "--quiet", "stable")
    (repo.path / ".github").mkdir()
    repo.write(".github/ci.yml", "on: push\n")
    repo.commit("ci: add a workflow (#3)")
    repo.must("git", "remote", "add", "up/stream", str(repo.path))
    repo.must("git", "fetch", "--quiet", "up/stream")
    repo.must("git", "switch", "--quiet", "--create", "merge-2", "develop")

    case = "local changes"
    head = repo.must("git", "rev-parse", "HEAD").strip()
    lock = repo.read("Cargo.lock") + "# a local change\n"
    repo.write("Cargo.lock", lock)
    proc = repo.merge("up/stream/stable", "--into", "develop")
    check(failures, case, "the exit status", proc.returncode, 2)
    check(failures, case, "the local change", "kept" if repo.read("Cargo.lock") == lock else "lost", "kept")
    repo.must("git", "reset", "--quiet", "--hard", head)

    case = "CI change"
    repo.merged(case, "up/stream/stable", "--into", "develop")
    check(failures, case, "the version", repo.version(), "0.37.0-alpha.44")
    check(failures, case, "the commit", repo.subject(), "build: merge stable into develop")

    case = "CI change into a release"
    repo.must("git", "switch", "--quiet", "merge-release-0.37")
    repo.merged(case, "stable", "--into", "release/0.37")
    check(failures, case, "the version", repo.version(), "0.37.1-alpha.1")
    check(failures, case, "the version of sub", repo.locked().get("sub"), "0.1.2-alpha.1")
    repo.must("git", "switch", "--quiet", "merge-2")

    case = "already merged"
    head = repo.must("git", "rev-parse", "HEAD")
    proc = repo.merge("stable", "--into", "develop")
    check(failures, case, "the exit status", proc.returncode, 0)
    check(failures, case, "HEAD", repo.must("git", "rev-parse", "HEAD"), head)
    repo.must("git", "switch", "--quiet", "develop")
    repo.must("git", "merge", "--quiet", "--ff-only", "merge-2")


def merge_conflict(repo: Repo, failures: list[str]) -> None:
    """Merge a fix that conflicts with develop in the code and in Cargo.toml, from a subdirectory."""
    case = "conflict"
    repo.must("git", "switch", "--quiet", "stable")
    repo.edit(
        "Cargo.toml", 'version = "0.36.6-alpha.1"\nedition = "2021"', 'version = "0.36.6-alpha.2"\nedition = "2018"'
    )
    repo.edit("src/main.rs", "base", "stable")
    repo.must("cargo", "update", "--workspace", "--quiet")
    repo.commit("fix: correct something (#4)")
    repo.must("git", "switch", "--quiet", "develop")
    repo.edit("Cargo.toml", 'edition = "2021"', 'edition = "2024"')
    # A line with the text of the version line, which the version of the merge must leave alone.
    repo.edit("Cargo.toml", "edition.workspace = true\n", f"edition.workspace = true\n{METADATA}")
    repo.edit("src/main.rs", "base", "develop")
    repo.commit("feat: add more (#5)")
    repo.must("git", "switch", "--quiet", "--create", "merge-3", "develop")

    proc = repo.merge("stable", "--into", "develop", cwd="src")
    check(failures, case, "the exit status", proc.returncode, 1)
    check(
        failures,
        case,
        "the files to resolve",
        re.findall(r"^  (\S+)$", proc.stderr, re.MULTILINE),
        ["Cargo.toml", "src/main.rs"],
    )
    check_ways(failures, case, "the ways to go on", proc)
    manifest = repo.read("Cargo.toml")
    markers = re.findall(r"^[<>]{7} (.*)$", manifest, re.MULTILINE)
    check(failures, case, "the markers in Cargo.toml", markers, ["HEAD", "stable"])
    versions = re.findall(r'^version = "(.*)"$', manifest, re.MULTILINE)
    check(failures, case, "the versions in Cargo.toml", versions, ["0.37.0-alpha.44", "0.37.0-alpha.44"])

    repo.write("Cargo.toml", ours(manifest))
    repo.write("src/main.rs", MAIN.replace("base", "both"))
    repo.must("git", "add", "Cargo.toml", "src/main.rs")
    # The line moves on while the conflicts are resolved, as after a fetch of a remote one.
    merged_head = repo.must("git", "rev-parse", "stable").strip()
    later = repo.must("git", "commit-tree", "stable^{tree}", "-p", "stable", "-m", "fix: correct more (#6)").strip()
    repo.must("git", "update-ref", "refs/heads/stable", later)
    hook = repo.path / ".git" / "hooks" / "commit-msg"
    hook.write_text("#!/bin/sh\nexit 1\n", **UTF8)
    hook.chmod(0o755)
    proc = repo.merge("stable", "--into", "develop", "--continue", cwd="src")
    check(failures, case, "the exit status of a failed commit", proc.returncode, 1)
    check_ways(failures, case, "the ways to go on after a failed commit", proc)
    hook.unlink()
    repo.merged(case, "stable", "--into", "develop", "--continue", cwd="src")
    check(failures, case, "the version", repo.version(), "0.37.0-alpha.45")
    kept = "kept" if METADATA in repo.read("Cargo.toml") else "changed"
    check(failures, case, "the metadata with the text of the old version", kept, "kept")
    check(failures, case, "the commit", repo.subject(), "build: merge stable into develop")
    check(failures, case, "the parents", repo.must("git", "log", "-1", "--format=%P").split()[1:], [merged_head])
    repo.must("git", "switch", "--quiet", "develop")
    repo.must("git", "merge", "--quiet", "--ff-only", "merge-3")


def merge_unrelated(repo: Repo, failures: list[str]) -> None:
    """Go on with a merge of a commit that has no history in common with the target, so git finds no merge base."""
    case = "unrelated"
    repo.must("git", "switch", "--quiet", "--create", "merge-unrelated", "develop")
    orphan = repo.must("git", "commit-tree", "HEAD^{tree}", "-m", "an orphan").strip()
    repo.must("git", "branch", "orphan", orphan)
    repo.write(".git/MERGE_HEAD", f"{orphan}\n")
    proc = repo.merge("orphan", "--into", "develop", "--continue")
    check(failures, case, "the exit status", proc.returncode, 1)
    check_ways(failures, case, "the ways to go on", proc)
    (repo.path / ".git" / "MERGE_HEAD").unlink()
    repo.must("git", "switch", "--quiet", "develop")


def merge_blocked(repo: Repo, failures: list[str]) -> None:
    """Merge a file of stable over an untracked one, which the script refuses, leaving no merge to go on with."""
    case = "untracked file"
    repo.must("git", "switch", "--quiet", "stable")
    repo.write("new.txt", "stable\n")
    repo.commit("fix: add a file (#7)")
    repo.must("git", "switch", "--quiet", "--create", "merge-blocked", "develop")
    repo.write("new.txt", "local\n")
    proc = repo.merge("stable", "--into", "develop")
    check(failures, case, "the exit status", proc.returncode, 1)
    check_error(failures, case, "untracked working tree files would be overwritten", proc)
    check(failures, case, "the merge", "in progress" if merging(repo) else "none", "none")
    check(failures, case, "--continue", "offered" if "--continue" in proc.stderr else "not offered", "not offered")
    check(failures, case, "the changes", repo.must("git", "status", "--porcelain"), "?? new.txt\n")
    (repo.path / "new.txt").unlink()
    repo.must("git", "switch", "--quiet", "develop")


def merge_unresolvable(repo: Repo, failures: list[str]) -> None:
    """Merge a requirement of stable that cargo cannot resolve with a pin of develop, and abort the merge."""
    case = "unresolvable"
    repo.must("git", "switch", "--quiet", "stable")
    # Cargo resolves a requirement on fnv 1 to one version, and the pin of develop allows another one.
    repo.write("Cargo.toml", repo.read("Cargo.toml") + PIN)
    repo.must("cargo", "update", "--workspace", "--quiet")
    repo.commit("fix: require more (#8)")
    repo.must("git", "switch", "--quiet", "--create", "merge-unresolvable", "develop")
    proc = repo.merge("stable", "--into", "develop")
    check(failures, case, "the exit status", proc.returncode, 1)
    check_error(failures, case, "cargo cannot resolve the dependencies", proc)
    check_ways(failures, case, "the ways to go on", proc)
    check(failures, case, "the abort", repo.run("git", "merge", "--abort").returncode, 0)
    check(failures, case, "the changes", repo.must("git", "status", "--porcelain"), "")

    # The merge again, with the manifest fixed this time, which --continue finishes.
    repo.merge("stable", "--into", "develop")
    repo.write("Cargo.toml", repo.read("Cargo.toml").replace(PIN, ""))
    repo.must("git", "add", "Cargo.toml")
    repo.merged(case, "stable", "--into", "develop", "--continue")
    check(failures, case, "the version", repo.version(), "0.37.0-alpha.45")
    repo.must("git", "switch", "--quiet", "develop")


def main() -> int:
    """Run the test, and return the exit status."""
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as work:
        repo = Repo(Path(work).resolve())
        init(repo)
        try:
            for case in (
                merge_update,
                merge_refused,
                merge_release,
                merge_ci,
                merge_conflict,
                merge_unrelated,
                merge_blocked,
                merge_unresolvable,
            ):
                case(repo, failures)
        except StopError as stop:
            failures.append(str(stop))
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print("✅ forward merges are as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
