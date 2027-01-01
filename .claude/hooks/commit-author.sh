#!/bin/sh
# Cloud Claude Code sessions commit as "Claude", so the work doesn't count on
# GitHub for the person who asked for it. This sets the author to the owner of
# the GitHub account the session uses. Claude stays the committer and co-author.
# No name is stored here. It does nothing on a computer with its own git identity.
[ "$CLAUDE_CODE_REMOTE" = "true" ] || exit 0
cd "$(dirname "$0")/../.." || exit 0
[ "$(git config user.email)" = "noreply@anthropic.com" ] || exit 0

name=$(gh api user --jq '.name // .login' 2>/dev/null) || exit 0
email=$(gh api user --jq '"\(.id)+\(.login)@users.noreply.github.com"' 2>/dev/null) || exit 0
[ -n "$name" ] && [ -n "$email" ] || exit 0

git config --local author.name "$name"
git config --local author.email "$email"
