#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Merges a release line into a newer one, such as `stable` into `develop`, resolving the conflicts such merges have.

Run it on a branch made from the target. It resolves the versions of the crates of the workspace and Cargo.lock, and
stops for any other conflict; once those are resolved and added, run it again with the same arguments and `--continue`.
See scripts/README.md for the rules it follows.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lib.cmd import UTF8, succeeds, try_output, warn
from lib.git import env, fields

MANIFEST = "Cargo.toml"
LOCK = "Cargo.lock"
PACKAGE = "hl"
REGISTRY = ("registry+", "sparse+")
REMOTE_REF = "refs/remotes/"
CONTINUE = "once that is fixed, run again with the same arguments and --continue, or abort with `git merge --abort`"


class MergeError(Exception):
    """The merge cannot be completed without a person."""


@dataclass(frozen=True, order=True)
class Version:
    """A SemVer version, ordered by precedence, without build metadata."""

    core: tuple[int, int, int]
    # 1 for a release, which orders after all its pre-releases, 0 for a pre-release.
    release: int
    # The identifiers of a pre-release: numeric ones order before the others, and numerically among themselves.
    pre: tuple[tuple[int, int, str], ...]

    @staticmethod
    def parse(text: str) -> "Version":
        """Parse a version such as `1.2.3-alpha.4+build`."""
        core, _, pre = text.split("+", 1)[0].partition("-")
        major, minor, patch = (int(part) for part in core.split("."))
        ids = (
            tuple((0, int(i), "") if i.isascii() and i.isdigit() else (1, 0, i) for i in pre.split(".")) if pre else ()
        )
        return Version((major, minor, patch), 0 if pre else 1, ids)

    def series(self) -> tuple[int, ...]:
        """Return the part of the version that a caret requirement, the default of cargo, keeps."""
        major, minor, patch = self.core
        return (major,) if major else (0, minor) if minor else (0, 0, patch)


# A package that a lock file resolves: its name, version and source, which is empty for a path dependency.
type Package = tuple[str, str, str]
# An update of a package in a lock file: its name, and the version before and after.
type Update = tuple[str, str, str]
# The versions of the crates of a workspace, by name.
type Versions = dict[str, str]


@dataclass(frozen=True)
class Snapshot:
    """A commit of a release line, as cargo sees it: the versions of the crates of its workspace and its lock."""

    versions: Versions
    packages: frozenset[Package]


@dataclass
class Resolution:
    """What the merge did: the version of the target before and after, and the summary lines on the rest."""

    old: str
    new: str
    crates: list[str]
    updated: list[str]
    skipped: list[str]


def git(*args: str) -> str:
    """Return the output of a git command without the trailing newline."""
    text = try_output("git", *args)
    if text is None:
        msg = f"`git {' '.join(args)}` failed"
        raise MergeError(msg)
    return text.removesuffix("\n")


def conflicts() -> list[str]:
    """Return the files that still have conflicts."""
    return fields(git("diff", "--name-only", "--diff-filter=U", "-z"))


def stage() -> None:
    """Add the changes of the manifests and the lock file to the index."""
    git("add", "--update", "--", f"*{MANIFEST}", LOCK)


def metadata(root: Path, name: str, *, deps: bool = True) -> Any:  # noqa: ANN401
    """Return what `cargo metadata` reports for the workspace in a directory, without changing its lock.

    The name of the checkout is the one in an error. Cargo runs in the current directory, so that it uses the toolchain
    of the work tree for the other checkouts too. All the features are on, since the lock file has the packages of every
    feature. Without the dependencies, cargo reads only the manifests, even if the lock file does not match them.
    """
    args = ["cargo", "metadata", "--format-version", "1", "--locked", "--all-features"]
    args += ["--manifest-path", str(root / MANIFEST)]
    if not deps:
        args.append("--no-deps")
    text = try_output(*args)
    if text is None:
        msg = f"`cargo metadata --locked` failed on {name}"
        raise MergeError(msg)
    return json.loads(text)


def members(found: Any) -> Versions:  # noqa: ANN401
    """Return the versions of the crates of the workspace, from what `cargo metadata` reports.

    A path dependency that is not a member has no source either, so the members are taken from their list.
    """
    ids = set(found["workspace_members"])
    return {entry["name"]: entry["version"] for entry in found["packages"] if entry["id"] in ids}


def release_version(versions: Versions) -> str:
    """Return the version of the release among the versions of the crates of a workspace."""
    if PACKAGE not in versions:
        msg = f"the workspace has no package {PACKAGE}"
        raise MergeError(msg)
    return versions[PACKAGE]


def locked_packages(found: Any) -> frozenset[Package]:  # noqa: ANN401
    """Return the packages that a lock file resolves, from what `cargo metadata` reports."""
    return frozenset((entry["name"], entry["version"], entry["source"] or "") for entry in found["packages"])


def snapshot(root: Path, name: str) -> Snapshot:
    """Return the versions of the crates and the locked packages in a directory, which the name is in an error."""
    found = metadata(root, name)
    return Snapshot(members(found), locked_packages(found))


@contextmanager
def worktrees(*revs: str) -> Iterator[list[Path]]:
    """Check out each revision in a temporary worktree, which is removed at the end."""
    with tempfile.TemporaryDirectory() as tmp:
        paths: list[Path] = []
        try:
            for index, rev in enumerate(revs):
                path = Path(tmp, str(index))
                git("worktree", "add", "--quiet", "--detach", str(path), rev)
                paths.append(path)
            yield paths
        finally:
            for path in paths:
                succeeds("git", "worktree", "remove", "--force", str(path))


def set_version(root: Path, packages: list[str], *args: str) -> None:
    """Set the version of crates of the workspace in a directory, given as cargo-edit takes it, which does it.

    It refuses to lower a version. Crates that inherit the version of the workspace, named in one call, change it once.
    """
    named = [arg for package in packages for arg in ("--package", package)]
    if try_output("cargo", "set-version", "--manifest-path", str(root / MANIFEST), *named, *args) is None:
        msg = f"`cargo set-version` failed for {', '.join(packages)}"
        raise MergeError(msg)


def check_lines(target: str, source: str, label: str) -> None:
    """Check that the source is an older line than the target, from the versions of their releases."""
    if Version.parse(target).core[:2] <= Version.parse(source).core[:2]:
        msg = f"{label} at {source} is not older than the target at {target}: a forward merge goes into a newer minor"
        raise MergeError(msg)


def set_versions(root: Path, wanted: Versions) -> None:
    """Raise the versions of the crates in a directory to those wanted, with one call for the crates of each version."""
    current = members(metadata(root, "a checkout", deps=False))
    raised: dict[str, list[str]] = {}
    for name, version in sorted(wanted.items()):
        if name in current and Version.parse(version) > Version.parse(current[name]):
            raised.setdefault(version, []).append(name)
    for version, names in raised.items():
        set_version(root, names, version)


def commit(root: Path, message: str) -> str:
    """Commit every change of a checkout, and return the commit."""
    git(
        *("-C", str(root), "-c", "commit.gpgSign=false", "commit", "--quiet", "--all", "--allow-empty", "--no-verify"),
        *("--message", message),
    )
    return git("-C", str(root), "rev-parse", "HEAD")


def aligned(root: Path, wanted: Versions) -> str:
    """Commit a checkout with the versions of the crates raised to those wanted, and return the commit."""
    set_versions(root, wanted)
    return commit(root, "build: give the crates the versions of the merge")


def highest(target: Versions, source: Versions) -> Versions:
    """Return the higher of the two versions of each crate that both lines have.

    `cargo set-version` cannot lower a version, so the copies that the merge starts from get the higher one.
    """
    return {name: max(target[name], source[name], key=Version.parse) for name in target.keys() & source.keys()}


def merge_trees(base: str, ours: str, theirs: str, label: str) -> None:
    """Merge the copies of the target and the source into the index and the work tree, from that of the merge base."""
    git("read-tree", "-m", "-u", "HEAD", ours)
    # Conflict markers name the commits by these variables, the way that `git merge` names a branch.
    labels = os.environ | {f"GITHEAD_{ours}": "HEAD", f"GITHEAD_{theirs}": label}
    sys.stdout.flush()
    proc = subprocess.run(
        ["git", "merge-recursive", base, "--", ours, theirs], check=False, stdout=sys.stderr, env=labels
    )
    # It exits with 1 when files conflict, and with a higher status when the merge cannot be made.
    if proc.returncode > 1:
        msg = "`git merge-recursive` failed"
        raise MergeError(msg)


def start(source: str, label: str) -> None:
    """Start the merge of the source, from copies of the merge base, the target and the source with the same versions.

    The two lines change the versions each in its own way, so they would conflict in every merge. With the same
    versions in all three, they merge cleanly, and a conflict that is left is a real one.
    """
    source = git("rev-parse", "--verify", f"{source}^{{commit}}")
    bases = git("merge-base", "--all", "HEAD", source).split()
    if len(bases) != 1:
        msg = f"the merge needs one merge base, and there are {len(bases)}"
        raise MergeError(msg)
    with worktrees(bases[0], "HEAD", source) as (base_root, target_root, source_root):
        target = members(metadata(target_root, "HEAD", deps=False))
        versions = members(metadata(source_root, label, deps=False))
        check_lines(release_version(target), release_version(versions), label)
        wanted = highest(target, versions)
        base, ours, theirs = (aligned(root, wanted) for root in (base_root, target_root, source_root))
    # The merge is in progress from here on, for `git commit` and `git merge --abort`, as after `git merge --no-commit`,
    # and its commit has the target and the source as its parents, not the copies with the versions set.
    Path(git("rev-parse", "--git-path", "MERGE_HEAD")).write_text(f"{source}\n", **UTF8)
    try:
        merge_trees(base, ours, theirs, label)
    except MergeError as error:
        # The merge was not made, so a run with --continue would commit the target as a merge of the source. It is
        # ended instead, with the work tree as it was.
        git("merge", "--abort")
        msg = f"{error}, so the merge is not started"
        raise MergeError(msg) from error


def replayable(package: Package) -> bool:
    """Return whether a package comes from a registry, so that `cargo update --precise` can set its version."""
    return package[2].startswith(REGISTRY)


def next_update(
    locked: frozenset[Package], wanted: frozenset[Package], known: frozenset[Package], tried: set[Update]
) -> Update | None:
    """Return an update of a locked package to a version wanted that is not tried yet, or None if there is none.

    A locked version gives way to a wanted one of the same series that is newer, or to any wanted one of the series if
    it is not known, that is, neither line locked it, as one that cargo picked for a requirement or a dependency that
    the source added. A version of another series is left alone, since a caret requirement, which allows one series,
    would refuse it.
    """
    for name, text, _ in sorted(package for package in wanted - locked if replayable(package)):
        version = Version.parse(text)
        olds = [
            package[1]
            for package in locked
            if package[0] == name and package[1] != text and replayable(package)
            if Version.parse(package[1]).series() == version.series()
            if Version.parse(package[1]) < version or package not in known
        ]
        for old in sorted(olds, key=lambda old: (Version.parse(old), old), reverse=True):
            if (name, old, text) not in tried:
                return name, old, text
    return None


def update_packages(wanted: frozenset[Package], known: frozenset[Package]) -> frozenset[Package]:
    """Update the packages in the lock file in the work tree to the versions wanted, where cargo allows it.

    Return the packages locked at the end, which `cargo metadata --locked` checked to be consistent.

    Cargo refuses a version that the requirements of the manifests do not allow, so a pin in a manifest stays. A version
    that the target pinned back only in its lock file gives way to a newer one, so a pin belongs in the manifest.
    """
    # An update can bring in a package, or move one, so the updates repeat until none is left to try. Each one that
    # worked is tried at most once, which bounds the repetition, and one that cargo refused is tried again after another
    # one has worked, since that can lift what stood in its way.
    done: set[Update] = set()
    refused: set[Update] = set()
    locked = locked_packages(metadata(Path(), "the work tree"))
    while (update := next_update(locked, wanted, known, done | refused)) is not None:
        name, old, text = update
        # Cargo refuses a version that the manifests do not allow, which is expected, so its errors are not shown.
        if succeeds("cargo", "update", "--quiet", "--package", f"{name}@{old}", "--precise", text):
            done.add(update)
            refused.clear()
            locked = locked_packages(metadata(Path(), "the work tree"))
        else:
            refused.add(update)
    return locked


def replay_lock(
    original: frozenset[Package], base: frozenset[Package], wanted: frozenset[Package]
) -> tuple[list[str], list[str]]:
    """Replay the package versions that the source locked on the lock file of the target, which is in place.

    The packages are those that the target, the merge base and the source locked. Return the lines of the summary on the
    versions of the source that were taken, and on those that were not.
    """
    # Brings the lock file in line with the merged manifests, such as the versions or a dependency of the source,
    # without updating anything else.
    if try_output("cargo", "update", "--workspace", "--quiet") is None:
        msg = f"cargo cannot resolve the dependencies of the merged manifests from the {LOCK} of the target"
        raise MergeError(msg)
    try:
        final = update_packages(wanted, original | wanted)
    finally:
        stage()
    updated: list[str] = []
    skipped: list[str] = []

    def versions(found: frozenset[Package], name: str) -> str:
        return ", ".join(sorted(text for n, text, _ in found if n == name)) or "none"

    for name, text, _ in sorted(package for package in (wanted & final) - original if replayable(package)):
        updated.append(f"`{name}` {versions(original - final, name)} → {text}")
    # Versions the source kept from the merge base are not its changes, so they are not reported.
    for package in sorted(wanted - base - final):
        name, text, origin = package
        if replayable(package):
            skipped.append(f"`{name}` {text}: the lock has {versions(final, name)}")
        elif origin:
            skipped.append(f"`{name}` {text} {origin}: not from a registry, so it is not replayed")
    return updated, skipped


def summary(source: str, target: str, resolution: Resolution) -> str:
    """Return the description of the merge, in Markdown."""
    lines = [f"Merges `{source}` into `{target}`.", ""]
    if resolution.old == resolution.new:
        lines.append(f"- Version: {resolution.old}, kept, because the version of `{source}` did not change")
    else:
        lines.append(f"- Version: {resolution.old} → {resolution.new}")
    for title, items in (
        ("Versions of the other crates of the workspace", resolution.crates),
        (f"Package versions taken from `{source}`", resolution.updated),
        (f"Package versions of `{source}` not taken", resolution.skipped),
    ):
        if items:
            lines.append(f"- {title}:")
            lines.extend(f"  - {line}" for line in items)
    return "\n".join(lines) + "\n"


def resolve() -> Resolution:
    """Resolve the merge in progress."""
    left = [path for path in conflicts() if path != LOCK]
    if left:
        files = "".join(f"\n  {path}" for path in left)
        msg = f"resolve and add these files:{files}"
        raise MergeError(msg)
    source = git("rev-parse", "MERGE_HEAD")
    with worktrees("HEAD", git("merge-base", "HEAD", source), source) as (target_root, base_root, source_root):
        target = snapshot(target_root, "HEAD")
        base = snapshot(base_root, "the merge base")
        merged = snapshot(source_root, "MERGE_HEAD")
        # Each crate whose version the source changed gets the next pre-release of the higher of its two versions, so
        # that it is not lower than either. It is set in a checkout of the target, and bumped there in one call, so that
        # the version of the workspace is bumped once.
        changed = sorted(
            name
            for name, version in merged.versions.items()
            if name in target.versions and base.versions.get(name, version) != version
        )
        final = target.versions
        if changed:
            set_versions(target_root, {name: highest(target.versions, merged.versions)[name] for name in changed})
            set_version(target_root, changed, "--bump", "alpha")
            final = members(metadata(target_root, "HEAD", deps=False))
    # The lock file of the target, which cargo reads in all the steps below, replaces the merged one.
    git("checkout", "HEAD", "--", LOCK)
    # The merge left each crate at the higher of its two versions, and the final one is that, or the next pre-release of
    # it, so it only needs to be raised, which `cargo set-version` does at the line of the version, and a run with
    # --continue finds it done. A version that a person set higher while resolving a conflict is not lowered.
    current = members(metadata(Path(), "the work tree", deps=False))
    higher = [
        name
        for name, version in sorted(final.items())
        if Version.parse(current.get(name, version)) > Version.parse(version)
    ]
    if higher:
        found = ", ".join(f"`{name}` {current[name]}" for name in higher)
        msg = f"the work tree has higher versions than the merge gives, {found}; set them to {final}"
        raise MergeError(msg)
    if current != final:
        # `cargo set-version` resolves the dependencies, so they are checked first, for the error that names the cause.
        if try_output("cargo", "update", "--workspace", "--quiet") is None:
            msg = f"cargo cannot resolve the dependencies of the merged manifests from the {LOCK} of the target"
            raise MergeError(msg)
        try:
            set_versions(Path(), final)
        finally:
            # Each change is added as it is made, so that `git merge --abort` can undo it.
            stage()
    lines = [
        f"`{name}` {version} → {final[name]}"
        for name, version in sorted(target.versions.items())
        if name != PACKAGE and final[name] != version
    ]
    old, new = release_version(target.versions), release_version(final)
    return Resolution(old, new, lines, *replay_lock(target.packages, base.packages, merged.packages))


def line_name(source: str) -> str:
    """Return the name of the line that a ref names, without the remote of a remote-tracking one."""
    full = (try_output("git", "rev-parse", "--symbolic-full-name", source, quiet=True) or "").strip()
    # A name of a remote can have a slash in it, so the longest one that the ref starts with is the remote.
    for remote in sorted(git("remote").split(), key=len, reverse=True):
        if full.startswith(prefix := f"{REMOTE_REF}{remote}/"):
            return full.removeprefix(prefix)
    return source


def merging() -> bool:
    """Return whether a merge is in progress."""
    return succeeds("git", "rev-parse", "--verify", "--quiet", "MERGE_HEAD")


def main() -> None:
    """Merge the source into the current branch."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("source", help="the line to merge, such as stable or origin/stable")
    parser.add_argument("--into", required=True, help="the name of the target line, such as develop")
    parser.add_argument("--continue", dest="resume", action="store_true", help="finish a merge after manual resolution")
    args = parser.parse_args()
    try:
        # Variables that locate a repository, as git sets them for a hook, would point the commands in the temporary
        # worktrees at the repository of the caller.
        kept = env()
        os.environ.clear()
        os.environ.update(kept)
        # The paths that git reports, and those of the files the script edits, are relative to the top of the work
        # tree.
        os.chdir(git("rev-parse", "--show-toplevel"))
        name = line_name(args.source)
        if args.resume:
            # The line may have moved on since the merge started, as after a fetch.
            if not merging() or not succeeds("git", "merge-base", "--is-ancestor", "MERGE_HEAD", args.source):
                parser.error(f"--continue needs a merge of {args.source} in progress")
        else:
            if merging():
                parser.error("finish the merge in progress first")
            if succeeds("git", "merge-base", "--is-ancestor", args.source, "HEAD"):
                warn(f"{args.source} is already merged")
                return
            # The script replaces the manifest and the lock file, and commits what is staged.
            if not succeeds("git", "diff", "--quiet", "HEAD"):
                parser.error("commit or stash the local changes first")
            start(args.source, name)
        resolution = resolve()
    except MergeError as error:
        # A merge that did not start leaves nothing to go on with.
        warn(f"error: {error}" + (f"\n{CONTINUE}" if merging() else ""))
        sys.exit(1)

    text = summary(name, args.into, resolution)
    message = f"build: merge {name} into {args.into}\n\n{text}"
    if subprocess.run(["git", "commit", "--quiet", "--file", "-"], input=message, check=False, **UTF8).returncode != 0:
        warn(f"error: `git commit` failed\n{CONTINUE}")
        sys.exit(1)
    print(text, end="")


if __name__ == "__main__":
    main()
