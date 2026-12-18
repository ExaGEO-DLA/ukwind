#!/usr/bin/env bash
# Publish main to the public repo as one commit, tagged with the version in pyproject.toml.
#
# Reads: the committed tree of the local `main` branch and its pyproject.toml version
# Writes: one commit on the `public` remote's main branch and the tag v<version>
# Run: scripts/publish.sh "What this release adds, in one sentence"
#
# The public repo gets one commit per release, so its history reads as a list of versions and
# the day-to-day commits stay private. Each release commit has the previous release as parent.
# Only files committed on main are published: uncommitted and git-ignored files (data/,
# outputs/, .env, CLAUDE.md) never are. To see what a release adds: git diff --stat v<last> main
# Before each release, bump the version in pyproject.toml and commit it on main: the script
# refuses a version that is already published.
#
# One-time setup:
#   create an empty public repo on GitHub (no README, licence or .gitignore)
#   git remote add public git@github.com:<owner>/ukwind.git
#   git config user.name "..." and git config user.email "..." (the email becomes public)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

summary=${1:?usage: scripts/publish.sh "what this release adds"}
version=v$(git show main:pyproject.toml | sed -n 's/^version = "\(.*\)"$/\1/p')

git fetch --tags public
if git rev-parse -q --verify "refs/tags/$version" >/dev/null; then
    echo "$version is already published: bump the version in pyproject.toml on main" >&2
    exit 1
fi

parent=$(git rev-parse -q --verify refs/remotes/public/main || true)
# useConfigOnly stops git from stamping a guessed user@host email into the public history.
commit=$(git -c user.useConfigOnly=true commit-tree "main^{tree}" ${parent:+-p "$parent"} \
    -m "$version: $summary")
git push public "$commit:refs/heads/main" "$commit:refs/tags/$version"
git tag "$version" "$commit"
echo "Published $version"
