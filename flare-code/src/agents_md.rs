/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Repository guidance discovery: `AGENTS.md` files composed into the trunk system prompt.
//!
//! Guidance is read once per system-prompt construction (session creation, continuation rebuild,
//! and compaction) so every continuation of a session starts from the same message 0 and the
//! `scout` / `audit` / `modify` forks that reuse it through `require_exact_prefix` inherit the
//! same guidance.

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
};

/// File name searched in the repository root and in its ancestor directories.
pub const AGENTS_MD_NAME: &str = "AGENTS.md";

/// Total byte budget shared by every discovered `AGENTS.md` file.
///
/// Guidance occupies the system prompt of every worker continuation, so it competes with
/// repository content for the model context window.
pub const AGENTS_MD_TOTAL_BYTE_CAP: usize = 32 * 1024;

/// Maximum number of ancestor directories inspected above the repository root.
const MAX_ANCESTOR_DEPTH: usize = 8;

// Limit link metadata separately from the guidance text budget.
const MAX_GIT_SYMLINKS: usize = 40;
const MAX_GIT_SYMLINK_BYTES: usize = 4096;
// Each path lookup can launch a separate Git process.
const MAX_GIT_PATH_STEPS: usize = 256;

/// One `AGENTS.md` document from disk or a Git tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentsDoc {
    /// Absolute path of the guidance file, before resolving its symlinks.
    pub path: PathBuf,
    /// Document text, clipped to the remaining byte budget.
    pub text: String,
    /// True when the document was clipped by [`AGENTS_MD_TOTAL_BYTE_CAP`].
    pub truncated: bool,
}

/// Reads `AGENTS.md` in `repo_root` and in up to [`MAX_ANCESTOR_DEPTH`] parent directories.
///
/// The byte budget is spent from the most specific document outward, so the cap can only clip the
/// least specific guidance. Returned documents are ordered from the outermost ancestor to
/// `repo_root`, letting the most specific instructions appear last. A missing or unreadable
/// document is skipped without error, and `AGENTS.md` files in subdirectories are not searched
/// because the trunk does not know which subdirectories a turn will touch.
pub fn discover_agents_docs(repo_root: &Path) -> Vec<AgentsDoc> {
    discover(repo_root, None)
}

/// Reads guidance from `target_git_tree_oid` at every visited level inside the Git worktree
/// (within [`MAX_ANCESTOR_DEPTH`] and [`AGENTS_MD_TOTAL_BYTE_CAP`]). Only ancestors above the
/// worktree contribute guidance from disk. The depth, byte budget and document order match
/// [`discover_agents_docs`].
pub fn discover_agents_docs_for_git_tree(
    repo_root: &Path,
    target_git_tree_oid: &str,
) -> Vec<AgentsDoc> {
    discover(repo_root, Some(target_git_tree_oid))
}

fn discover(repo_root: &Path, tree: Option<&str>) -> Vec<AgentsDoc> {
    let Ok(root) = repo_root.canonicalize() else {
        return Vec::new();
    };
    let toplevel = git_toplevel(&root);
    if let Some(oid) = tree
        && toplevel
            .as_deref()
            .is_none_or(|top| !valid_git_tree(top, oid))
    {
        // Only a known snapshot can inherit guidance from disk ancestors.
        return Vec::new();
    }
    let display_root = if repo_root.is_absolute()
        && !repo_root
            .as_os_str()
            .as_encoded_bytes()
            .split(|&b| std::path::is_separator(b.into()))
            .any(|part| matches!(part, b"." | b".."))
    {
        repo_root
    } else {
        &root
    };
    let mut docs = Vec::new();
    let mut seen = Vec::new();
    let mut remaining = AGENTS_MD_TOTAL_BYTE_CAP;
    for (depth, dir) in root.ancestors().take(MAX_ANCESTOR_DEPTH + 1).enumerate() {
        if remaining == 0 {
            break;
        }
        let worktree = toplevel.as_deref().filter(|top| dir.starts_with(top));
        let result = match (tree, worktree) {
            (Some(oid), Some(top)) => read_agents_md_from_git_tree(top, oid, dir, &seen, remaining),
            _ => read_agents_md_from_disk(
                dir,
                worktree,
                tree.and(toplevel.as_deref()),
                &seen,
                remaining,
            ),
        };
        let Some((target, bytes)) = result else {
            continue;
        };
        seen.push(target);
        // An absolute alias can name the requested directory without naming its real parents.
        let display_dir = display_root
            .ancestors()
            .nth(depth)
            .filter(|p| depth == 0 || *p == dir || p.canonicalize().is_ok_and(|real| real == dir))
            .unwrap_or(dir);
        let kept = truncate_utf8(&bytes, remaining);
        docs.push(AgentsDoc {
            path: display_dir.join(AGENTS_MD_NAME),
            text: String::from_utf8_lossy(kept).into_owned(),
            truncated: bytes.len() > remaining,
        });
        remaining -= kept.len();
    }
    docs.reverse();
    docs
}

fn git_path(bytes: &[u8]) -> Option<&Path> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(Path::new(std::ffi::OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        Some(Path::new(std::str::from_utf8(bytes).ok()?))
    }
}

fn git_command(dir: &Path) -> Command {
    let mut command = Command::new("git");
    command
        .arg("-C")
        .arg(dir)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_TERMINAL_PROMPT", "0");
    command
}

fn git_toplevel(root: &Path) -> Option<PathBuf> {
    // Repository configuration cannot extend the worktree past its nearest .git entry.
    let boundary = root
        .ancestors()
        .find(|dir| fs::symlink_metadata(dir.join(".git")).is_ok())?;
    let output = git_command(root)
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = git_path(output.stdout.strip_suffix(b"\n")?)?
        .canonicalize()
        .ok()?;
    (path == boundary).then_some(path)
}

#[cfg(unix)]
fn dir_is_world_writable_or_unreadable(dir: &Path) -> bool {
    !fs::metadata(dir).is_ok_and(|meta| meta.mode() & 0o002 == 0)
}

#[cfg(unix)]
fn trusted_ancestor_file(dir: &Path, owner: u32) -> bool {
    // Other users can supply guidance in a shared directory even if it has the sticky bit.
    owner == 0 || owner == unsafe { libc::geteuid() } || !dir_is_world_writable_or_unreadable(dir)
}

#[cfg(unix)]
fn resolve_ancestor_candidate(dir: &Path) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;

    let mut current = dir.to_path_buf();
    let mut pending = vec![std::ffi::OsString::from(AGENTS_MD_NAME)];
    let mut links = 0;
    for step in 0..MAX_GIT_PATH_STEPS {
        let part = pending.pop()?;
        if part == "." {
            continue;
        }
        if part == ".." {
            if current == dir || !current.pop() {
                return None;
            }
            continue;
        }
        if part.eq_ignore_ascii_case(".git") {
            return None;
        }
        let parent_untrusted = dir_is_world_writable_or_unreadable(&current);
        let next = current.join(&part);
        let meta = fs::symlink_metadata(&next).ok()?;
        if parent_untrusted
            && (meta.file_type().is_symlink()
                || (meta.uid() != 0 && meta.uid() != unsafe { libc::geteuid() }))
        {
            return None;
        }
        if meta.file_type().is_symlink() {
            links += 1;
            if links > MAX_GIT_SYMLINKS {
                return None;
            }
            let dest = fs::read_link(&next).ok()?;
            let dest_bytes = dest.as_os_str().as_bytes();
            if dest_bytes.is_empty()
                || (pending.is_empty()
                    && (dest_bytes.ends_with(b"/")
                        || dest_bytes.ends_with(b"/.")
                        || dest_bytes == b"."))
            {
                return None;
            }
            let rel = if dest.is_absolute() {
                let stripped = dest.strip_prefix(dir).ok()?;
                current = dir.to_path_buf();
                stripped
            } else {
                dest.as_path()
            };
            let parts: Vec<std::ffi::OsString> = rel
                .components()
                .map(|c| match c {
                    Component::Normal(name) => Some(name.to_owned()),
                    Component::CurDir => Some(std::ffi::OsString::from(".")),
                    Component::ParentDir => Some(std::ffi::OsString::from("..")),
                    Component::RootDir | Component::Prefix(_) => None,
                })
                .collect::<Option<Vec<_>>>()?;
            if parts.len() + pending.len() > MAX_GIT_PATH_STEPS - step - 1 {
                return None;
            }
            pending.extend(parts.into_iter().rev());
            continue;
        }
        current = next;
        if pending.is_empty() {
            return (meta.is_file() && current.starts_with(dir)).then_some(current);
        }
        if !meta.is_dir() {
            return None;
        }
    }
    None
}

fn read_agents_md_from_disk(
    dir: &Path,
    worktree: Option<&Path>,
    rewinding: Option<&Path>,
    seen: &[PathBuf],
    remaining: usize,
) -> Option<(PathBuf, Vec<u8>)> {
    let candidate = dir.join(AGENTS_MD_NAME);
    #[cfg(unix)]
    let target = if worktree.is_none() {
        resolve_ancestor_candidate(dir)?
    } else {
        candidate.canonicalize().ok()?
    };
    #[cfg(not(unix))]
    let target = candidate.canonicalize().ok()?;
    let relative = target.strip_prefix(worktree.unwrap_or(dir)).ok()?;
    if relative
        .iter()
        .any(|part| part.eq_ignore_ascii_case(".git"))
        || rewinding.is_some_and(|top| target.starts_with(top))
        || seen.contains(&target)
        || !fs::symlink_metadata(&target).ok()?.is_file()
    {
        return None;
    }
    let mut options = fs::File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // A FIFO substituted before open must not block the descriptor check.
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = options.open(&target).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    #[cfg(unix)]
    if worktree.is_none()
        && (!trusted_ancestor_file(dir, metadata.uid())
            || !target
                .parent()
                .is_some_and(|parent| trusted_ancestor_file(parent, metadata.uid())))
    {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(remaining.saturating_add(1) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    Some((target, bytes))
}

fn valid_oid(oid: &[u8]) -> bool {
    matches!(oid.len(), 40 | 64) && oid.iter().all(u8::is_ascii_hexdigit)
}

fn valid_git_tree(top: &Path, oid: &str) -> bool {
    valid_oid(oid.as_bytes())
        && git_command(top)
            .args(["cat-file", "-t", oid])
            .output()
            .is_ok_and(|output| output.status.success() && output.stdout == b"tree\n")
}

fn read_agents_md_from_git_tree(
    top: &Path,
    tree: &str,
    dir: &Path,
    seen: &[PathBuf],
    remaining: usize,
) -> Option<(PathBuf, Vec<u8>)> {
    let path = dir.strip_prefix(top).ok()?.join(AGENTS_MD_NAME);
    let (target, blob_oid) = resolve_git_blob(top, tree, path)?;
    if seen.contains(&target) {
        return None;
    }
    let bytes = read_git_blob(top, &blob_oid, remaining)?;
    Some((target, bytes))
}

// Distinct paths may share a blob. Resolve both identities before reading guidance.
fn resolve_git_blob(top: &Path, tree: &str, mut path: PathBuf) -> Option<(PathBuf, Vec<u8>)> {
    let mut pending = Vec::new();
    let mut links = 0;
    for step in 0..MAX_GIT_PATH_STEPS {
        // After a link, resolve each component before applying a subsequent `..`.
        if links > 0 {
            let part = pending.pop()?;
            if part == "." {
                continue;
            }
            if part == ".." {
                if !path.pop() {
                    return None;
                }
                continue;
            }
            path.push(part);
        }
        if path.as_os_str().is_empty()
            || path.components().any(|part| match part {
                Component::Normal(name) => name.eq_ignore_ascii_case(".git"),
                _ => true,
            })
        {
            return None;
        }
        let output = git_command(top)
            .args(["--literal-pathspecs", "ls-tree", "-z", tree, "--"])
            .arg(&path)
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let entry = output.stdout.split(|&b| b == b'\t').next()?;
        if let Some(oid) = entry
            .strip_prefix(b"100644 blob ")
            .or_else(|| entry.strip_prefix(b"100755 blob "))
        {
            return pending.is_empty().then(|| (top.join(path), oid.to_vec()));
        }
        if entry.is_empty() && links == 0 {
            // A directory in the requested path can itself be a link in the snapshot.
            pending.push(path.file_name()?.to_owned());
            path.pop();
            continue;
        }
        if let Some(oid) = entry.strip_prefix(b"120000 blob ") {
            links += 1;
            if links > MAX_GIT_SYMLINKS {
                return None;
            }
            let link = read_git_blob(top, oid, MAX_GIT_SYMLINK_BYTES)?;
            let destination = git_path(&link)?;
            if link.is_empty()
                || link.len() > MAX_GIT_SYMLINK_BYTES
                || destination.has_root()
                || (pending.is_empty()
                    && (link.ends_with(b"/") || link.ends_with(b"/.") || link == b"."))
                || destination.iter().count() + pending.len() > MAX_GIT_PATH_STEPS - step - 1
            {
                return None;
            }
            path.pop();
            pending.extend(destination.iter().rev().map(ToOwned::to_owned));
        } else if !entry.starts_with(b"040000 tree ") || links == 0 {
            return None;
        }
    }
    None
}

fn read_git_blob(top: &Path, blob_oid: &[u8], remaining: usize) -> Option<Vec<u8>> {
    if !valid_oid(blob_oid) {
        return None;
    }
    let mut child = git_command(top)
        .args(["cat-file", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let result = (|| {
        let mut stdin = child.stdin.take()?;
        stdin.write_all(blob_oid).ok()?;
        stdin.write_all(b"\n").ok()?;
        drop(stdin);

        let mut stdout = BufReader::new(child.stdout.take()?);
        let mut header = String::new();
        // A missing entry echoes the request, but a blob header fits a SHA-256 ID and u64 size.
        stdout.by_ref().take(128).read_line(&mut header).ok()?;
        let (oid, size) = header.strip_suffix('\n')?.split_once(" blob ")?;
        if oid.as_bytes() != blob_oid {
            return None;
        }
        let size = size.parse::<u64>().ok()?;
        let mut bytes = vec![0; size.min(remaining.saturating_add(1) as u64) as usize];
        stdout.read_exact(&mut bytes).ok()?;
        if bytes.len() <= remaining {
            let mut terminator = [0];
            stdout.read_exact(&mut terminator).ok()?;
            if terminator != [b'\n'] {
                return None;
            }
        }
        Some(bytes)
    })();
    // Closing the pipe and reaping Git also covers rejected headers and short reads.
    if result.as_ref().is_none_or(|bytes| bytes.len() > remaining) {
        let _ = child.kill();
    }
    let status = child.wait().ok()?;
    result.filter(|bytes| bytes.len() > remaining || status.success())
}

/// Renders discovered guidance as one system-prompt section, or `None` when nothing was found.
pub fn compose_section(docs: &[AgentsDoc]) -> Option<String> {
    if docs.is_empty() {
        return None;
    }
    let mut section = String::from(
        "[REPOSITORY GUIDANCE] The AGENTS.md instructions below, ordered from the outermost directory to the repository root, govern work in this repository.\n",
    );
    for doc in docs {
        section.push_str("\n--- ");
        section.push_str(&doc.path.display().to_string());
        section.push_str(" ---\n");
        section.push_str(doc.text.trim_end());
        section.push('\n');
        if doc.truncated {
            section.push_str(&format!(
                "(truncated at the {AGENTS_MD_TOTAL_BYTE_CAP}-byte total AGENTS.md budget)\n"
            ));
        }
    }
    Some(section)
}

/// Appends the discovered repository guidance to `base`, returning `base` unchanged when the
/// repository has no readable `AGENTS.md`.
pub fn compose_system_prompt(base: &str, repo_root: &Path) -> String {
    let docs = discover_agents_docs(repo_root);
    let Some(section) = compose_section(&docs) else {
        return base.to_owned();
    };
    let mut prompt = String::with_capacity(base.len() + section.len() + 2);
    prompt.push_str(base);
    prompt.push_str("\n\n");
    prompt.push_str(&section);
    prompt
}

/// Appends repository guidance resolved for `target_git_tree_oid` when present, so a rewind
/// builds message 0 for the tree it is about to restore rather than the tree it is discarding.
pub fn compose_system_prompt_for_git_tree(
    base: &str,
    repo_root: &Path,
    target_git_tree_oid: Option<&str>,
) -> String {
    let docs = match target_git_tree_oid {
        Some(oid) => discover_agents_docs_for_git_tree(repo_root, oid),
        None => discover_agents_docs(repo_root),
    };
    let Some(section) = compose_section(&docs) else {
        return base.to_owned();
    };
    let mut prompt = String::with_capacity(base.len() + section.len() + 2);
    prompt.push_str(base);
    prompt.push_str("\n\n");
    prompt.push_str(&section);
    prompt
}

/// Clips `bytes` to at most `cap` bytes without splitting a UTF-8 code point.
fn truncate_utf8(bytes: &[u8], cap: usize) -> &[u8] {
    if bytes.len() <= cap {
        return bytes;
    }
    let mut end = cap;
    while end > 0 && (bytes[end] & 0xc0) == 0x80 {
        end -= 1;
    }
    &bytes[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_store::capture_git_tree_oid;
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use tempfile::TempDir;

    fn worktree() -> (TempDir, PathBuf) {
        let temp = TempDir::new().unwrap();
        // Keep the entire ancestor search inside the fixture.
        let mut repo = temp.path().to_owned();
        for _ in 0..=MAX_ANCESTOR_DEPTH {
            repo.push("level");
        }
        fs::create_dir_all(&repo).unwrap();
        let status = git_command(&repo).args(["init", "-q"]).status().unwrap();
        assert!(status.success());
        (temp, repo)
    }

    fn doc(dir: &Path, text: &str) -> AgentsDoc {
        AgentsDoc {
            path: dir.join(AGENTS_MD_NAME),
            text: text.to_owned(),
            truncated: false,
        }
    }

    #[cfg(unix)]
    #[test]
    fn guidance_links_read_the_selected_version_of_the_target() {
        let (_temp, repo) = worktree();
        let guidance = repo.join(AGENTS_MD_NAME);
        for target in ["CLAUDE.md", "./CLAUDE.md"] {
            fs::write(repo.join("CLAUDE.md"), "snapshot").unwrap();
            symlink(target, &guidance).unwrap();
            let tree = capture_git_tree_oid(&repo).unwrap();
            fs::write(repo.join("CLAUDE.md"), "working copy").unwrap();

            assert_eq!(discover_agents_docs(&repo), [doc(&repo, "working copy")]);
            assert_eq!(
                discover_agents_docs_for_git_tree(&repo, &tree),
                [doc(&repo, "snapshot")]
            );
            fs::remove_file(&guidance).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn configured_worktree_cannot_widen_the_guidance_boundary() {
        let (_temp, repo) = worktree();
        fs::write(repo.parent().unwrap().join("outside"), "outside").unwrap();
        symlink("../outside", repo.join(AGENTS_MD_NAME)).unwrap();
        let status = git_command(&repo)
            .args(["config", "core.worktree", "/"])
            .status()
            .unwrap();
        assert!(status.success());
        assert!(git_toplevel(&repo.canonicalize().unwrap()).is_none());
        assert!(discover_agents_docs(&repo).is_empty());
    }

    #[test]
    fn rewind_requires_a_known_tree_and_worktree_even_with_ancestor_guidance() {
        let (_temp, repo) = worktree();
        let parent = repo.parent().unwrap();
        fs::write(parent.join(AGENTS_MD_NAME), "outer").unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "inner").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        for oid in ["", "HEAD", &"z".repeat(tree.len()), &"f".repeat(tree.len())] {
            assert!(
                discover_agents_docs_for_git_tree(&repo, oid).is_empty(),
                "{oid}"
            );
        }
        assert!(discover_agents_docs_for_git_tree(parent, &tree).is_empty());
    }

    #[test]
    fn linked_worktree_uses_its_own_guidance_and_snapshot() {
        let (_temp, repo) = worktree();
        let status = git_command(&repo)
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "initial",
            ])
            .status()
            .unwrap();
        assert!(status.success());
        // The containing repository records this directory as a gitlink, not a document.
        let linked = repo.join(AGENTS_MD_NAME);
        let status = git_command(&repo)
            .args(["worktree", "add", "-q", "--detach"])
            .arg(&linked)
            .status()
            .unwrap();
        assert!(status.success());
        assert!(linked.join(".git").is_file());
        fs::write(linked.join(AGENTS_MD_NAME), "snapshot").unwrap();
        let tree = capture_git_tree_oid(&linked).unwrap();
        fs::write(linked.join(AGENTS_MD_NAME), "working copy").unwrap();
        assert_eq!(
            discover_agents_docs(&linked),
            [doc(&linked, "working copy")]
        );
        assert_eq!(
            discover_agents_docs_for_git_tree(&linked, &tree),
            [doc(&linked, "snapshot")]
        );
        let outer = capture_git_tree_oid(&repo).unwrap();
        assert!(discover_agents_docs_for_git_tree(&repo, &outer).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn guidance_aliases_keep_the_innermost_path_but_equal_files_are_distinct() {
        let (_temp, repo) = worktree();
        let sub = repo.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "rules").unwrap();
        let alias = sub.join(AGENTS_MD_NAME);
        symlink("../AGENTS.md", &alias).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert_eq!(discover_agents_docs(&sub), [doc(&sub, "rules")]);
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(&sub, "rules")]
        );

        fs::remove_file(&alias).unwrap();
        fs::write(alias, "rules").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        let expected = [doc(&repo, "rules"), doc(&sub, "rules")];
        assert_eq!(discover_agents_docs(&sub), expected);
        assert_eq!(discover_agents_docs_for_git_tree(&sub, &tree), expected);
    }

    #[cfg(unix)]
    #[test]
    fn guidance_rejects_escaping_and_unresolved_links() {
        let (_temp, repo) = worktree();
        let secret = repo.parent().unwrap().join("secret.txt");
        fs::write(&secret, "private").unwrap();
        let guidance = repo.join(AGENTS_MD_NAME);
        fs::write(repo.join("plain"), "not a directory").unwrap();
        for target in [
            secret.as_path(),
            Path::new("plain/rules"),
            Path::new("../secret.txt"),
            Path::new("missing"),
            Path::new(AGENTS_MD_NAME),
        ] {
            symlink(target, &guidance).unwrap();
            let tree = capture_git_tree_oid(&repo).unwrap();
            assert!(discover_agents_docs(&repo).is_empty(), "{target:?}");
            assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());
            fs::remove_file(&guidance).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn guidance_rejects_links_into_git_metadata_at_any_depth() {
        let (_temp, repo) = worktree();
        let guidance = repo.join(AGENTS_MD_NAME);
        assert!(repo.join(".git/config").is_file());
        symlink(".git/config", &guidance).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());

        for name in ["nested/.GIT", "nested/.git"] {
            fs::remove_file(&guidance).unwrap();
            fs::create_dir_all(repo.join(name)).unwrap();
            let config = Path::new(name).join("config");
            fs::write(repo.join(&config), "private").unwrap();
            symlink(config, &guidance).unwrap();
            assert!(guidance.is_file());
            assert!(discover_agents_docs(&repo).is_empty());
        }
    }

    #[cfg(unix)]
    #[test]
    fn rewind_follows_links_through_snapshot_directories() {
        let (_temp, repo) = worktree();
        let sub = repo.join("sub");
        fs::create_dir(repo.join("rules")).unwrap();
        fs::write(repo.join("rules/AGENTS.md"), "snapshot").unwrap();
        symlink("rules", &sub).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        fs::remove_file(&sub).unwrap();
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "discarded").unwrap();
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(&sub, "snapshot")]
        );
    }

    #[cfg(unix)]
    #[test]
    fn rewind_limits_link_count_and_path_steps_independently() {
        let (_temp, repo) = worktree();
        fs::write(repo.join("rules"), "snapshot").unwrap();
        let mut target = PathBuf::from("rules");
        for i in 1..MAX_GIT_SYMLINKS {
            let name = PathBuf::from(i.to_string());
            symlink(target, repo.join(&name)).unwrap();
            target = name;
        }
        let guidance = repo.join(AGENTS_MD_NAME);
        symlink(&target, &guidance).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert_eq!(
            discover_agents_docs_for_git_tree(&repo, &tree),
            [doc(&repo, "snapshot")]
        );
        fs::remove_file(&guidance).unwrap();
        symlink(target, repo.join("extra")).unwrap();
        symlink("extra", &guidance).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());

        fs::remove_file(&guidance).unwrap();
        fs::create_dir(repo.join("d")).unwrap();
        fs::write(repo.join("d/file"), "keeps the directory in the tree").unwrap();
        let path = "d/../".repeat(MAX_GIT_PATH_STEPS / 2) + "rules";
        symlink(path, &guidance).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert_eq!(discover_agents_docs(&repo), [doc(&repo, "snapshot")]);
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn shared_ancestors_accept_only_user_or_root_owned_guidance() {
        use std::os::unix::fs::PermissionsExt;

        let (_temp, repo) = worktree();
        let parent = repo.parent().unwrap();
        let guidance = parent.join(AGENTS_MD_NAME);
        fs::write(&guidance, "outer").unwrap();
        let other = if fs::metadata(&guidance).unwrap().uid() == 1 {
            2
        } else {
            1
        };
        fs::set_permissions(parent, fs::Permissions::from_mode(0o1777)).unwrap();
        assert!(!trusted_ancestor_file(parent, other));
        assert!(trusted_ancestor_file(parent, 0));
        assert_eq!(discover_agents_docs(&repo), [doc(parent, "outer")]);

        // Symlinks in a world-writable ancestor are rejected even if the target is user-owned.
        fs::remove_file(&guidance).unwrap();
        fs::write(parent.join("user.md"), "user").unwrap();
        symlink("user.md", &guidance).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());

        // Missing/unreadable directories fail closed for non-owner files.
        assert!(!trusted_ancestor_file(&parent.join("nonexistent"), other));

        // Restore non-world-writable permissions on parent and check world-writable target subdir.
        fs::set_permissions(parent, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(trusted_ancestor_file(parent, other));
        let shared = parent.join("shared");
        fs::create_dir(&shared).unwrap();
        fs::write(shared.join("rules.md"), "sub").unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o1777)).unwrap();
        assert!(!trusted_ancestor_file(&shared, other));
        fs::remove_file(&guidance).unwrap();
        symlink("shared/rules.md", &guidance).unwrap();
        assert_eq!(discover_agents_docs(&repo), [doc(parent, "sub")]);

        // A symlink planted inside a world-writable subdirectory is rejected even if it
        // redirects to a user-owned file in a non-world-writable sibling directory.
        let private = parent.join("private");
        fs::create_dir(&private).unwrap();
        fs::write(private.join("notes"), "secret").unwrap();
        fs::remove_file(shared.join("rules.md")).unwrap();
        symlink("../private/notes", shared.join("rules.md")).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn guidance_rejects_trailing_directory_markers_on_blob_links() {
        let (_temp, repo) = worktree();
        let guidance = repo.join(AGENTS_MD_NAME);
        fs::write(repo.join("rules"), "not a directory").unwrap();
        for target in ["rules/", "rules/.", "."] {
            symlink(target, &guidance).unwrap();
            let tree = capture_git_tree_oid(&repo).unwrap();
            assert!(discover_agents_docs(&repo).is_empty(), "{target}");
            assert!(
                discover_agents_docs_for_git_tree(&repo, &tree).is_empty(),
                "{target}"
            );
            fs::remove_file(&guidance).unwrap();
        }
        // Trailing slash on an intermediate directory link still resolves to its AGENTS.md blob.
        let dir_target = repo.join("rules_dir");
        fs::create_dir(&dir_target).unwrap();
        fs::write(dir_target.join(AGENTS_MD_NAME), "snapshot").unwrap();
        let sub = repo.join("sub");
        symlink("rules_dir/", &sub).unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        fs::remove_file(&sub).unwrap();
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "discarded").unwrap();
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(&sub, "snapshot")]
        );
    }

    #[test]
    fn guidance_rejects_directories_instead_of_rendering_tree_listings() {
        let (_temp, repo) = worktree();
        let guidance = repo.join(AGENTS_MD_NAME);
        fs::create_dir(&guidance).unwrap();
        fs::write(guidance.join("rules"), "not guidance").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn guidance_skips_a_fifo_without_a_writer() {
        let (_temp, repo) = worktree();
        let status = Command::new("mkfifo")
            .arg(repo.join(AGENTS_MD_NAME))
            .status()
            .unwrap();
        assert!(status.success());
        fs::write(repo.parent().unwrap().join(AGENTS_MD_NAME), "outer").unwrap();
        assert_eq!(
            discover_agents_docs(&repo),
            [doc(repo.parent().unwrap(), "outer")]
        );
    }

    #[test]
    fn relative_roots_visit_the_worktree_once_without_disk_fallback() {
        // Run in a child so the fixture's working directory is private to this test.
        let fixture = "sub/guidance-snapshot.oid";
        if let Ok(tree) = fs::read_to_string(fixture) {
            let root = Path::new(".").canonicalize().unwrap();
            let sub = root.join("sub");
            assert_eq!(git_toplevel(&sub).as_deref(), Some(root.as_path()));
            assert_eq!(
                discover_agents_docs_for_git_tree(Path::new("sub"), &tree),
                [doc(&sub, "snapshot")]
            );
            for path in [Path::new("."), Path::new("sub/..")] {
                assert_eq!(discover_agents_docs(path), [doc(&root, "discarded")]);
                assert!(discover_agents_docs_for_git_tree(path, &tree).is_empty());
            }
            return;
        }
        let (_temp, repo) = worktree();
        let sub = repo.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "snapshot").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        fs::write(repo.join(fixture), tree).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "discarded").unwrap();
        fs::remove_file(sub.join(AGENTS_MD_NAME)).unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .current_dir(repo)
            .env("GIT_DIR", "missing")
            .arg("--exact")
            .arg(std::thread::current().name().unwrap())
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{output:?}"
        );
    }

    #[test]
    fn rewind_uses_the_snapshot_through_the_worktree_root() {
        let (_temp, repo) = worktree();
        let parent = repo.parent().unwrap();
        let sub = repo.join("crates/a");
        fs::create_dir_all(&sub).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "root").unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "crate").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        fs::write(parent.join(AGENTS_MD_NAME), "user").unwrap();
        for dir in [repo.as_path(), sub.parent().unwrap(), &sub] {
            fs::write(dir.join(AGENTS_MD_NAME), "discarded").unwrap();
        }
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(parent, "user"), doc(&repo, "root"), doc(&sub, "crate")]
        );
    }

    #[cfg(unix)]
    #[test]
    fn absolute_alias_displays_the_requested_root_but_walks_real_parents() {
        let (temp, repo) = worktree();
        let sub = repo.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "root").unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "inner").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        let alias = temp.path().join("alias");
        symlink(&sub, &alias).unwrap();
        fs::write(temp.path().join(AGENTS_MD_NAME), "unrelated").unwrap();
        let expected = [
            doc(&repo.canonicalize().unwrap(), "root"),
            doc(&alias, "inner"),
        ];
        assert_eq!(discover_agents_docs(&alias), expected);
        assert_eq!(discover_agents_docs_for_git_tree(&alias, &tree), expected);
        assert_eq!(
            discover_agents_docs(&alias.join("..")),
            [doc(&repo.canonicalize().unwrap(), "root")]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rewind_preserves_non_utf8_worktree_and_directory_names() {
        use std::os::unix::ffi::OsStrExt;
        let (_temp, repo) = worktree();
        let top = repo.with_file_name(std::ffi::OsStr::from_bytes(b"repo\xff "));
        fs::rename(repo, &top).unwrap();
        let sub = top.join(std::ffi::OsStr::from_bytes(b"crate\xfe"));
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "snapshot").unwrap();
        let tree = capture_git_tree_oid(&top).unwrap();
        fs::write(sub.join(AGENTS_MD_NAME), "discarded").unwrap();
        assert_eq!(
            discover_agents_docs_for_git_tree(&sub, &tree),
            [doc(&sub, "snapshot")]
        );
    }

    #[test]
    fn disk_and_git_distinguish_exact_budget_from_oversized_guidance() {
        let (_temp, repo) = worktree();
        let cap = AGENTS_MD_TOTAL_BYTE_CAP;
        let prefix = "x".repeat(cap);
        for size in [cap, cap + 1, cap * 32] {
            fs::write(repo.join(AGENTS_MD_NAME), "x".repeat(size)).unwrap();
            let tree = capture_git_tree_oid(&repo).unwrap();
            for docs in [
                discover_agents_docs(&repo),
                discover_agents_docs_for_git_tree(&repo, &tree),
            ] {
                assert_eq!(docs.len(), 1);
                assert_eq!(docs[0].text, prefix);
                assert_eq!(docs[0].truncated, size > cap);
            }
        }
    }

    #[test]
    fn readers_limit_the_outer_document_to_the_remaining_budget_and_one_byte() {
        let (_temp, repo) = worktree();
        let root = repo.canonicalize().unwrap();
        let sub = repo.join("sub");
        fs::create_dir(&sub).unwrap();
        let inner = "x".repeat(AGENTS_MD_TOTAL_BYTE_CAP - 2);
        fs::write(sub.join(AGENTS_MD_NAME), &inner).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "a\u{540d}tail").unwrap();
        let tree = capture_git_tree_oid(&repo).unwrap();
        let disk = read_agents_md_from_disk(&root, Some(&root), None, &[], 2).unwrap();
        let git = read_agents_md_from_git_tree(&root, &tree, &root, &[], 2).unwrap();
        assert_eq!(disk.1, b"a\xe5\x90");
        assert_eq!(git.1, disk.1);
        let mut outer = doc(&repo, "a");
        outer.truncated = true;
        let expected = [outer, doc(&sub, &inner)];
        assert_eq!(discover_agents_docs(&sub), expected);
        assert_eq!(discover_agents_docs_for_git_tree(&sub, &tree), expected);
    }

    #[cfg(unix)]
    #[test]
    fn disk_ancestors_confine_links_and_cannot_reintroduce_discarded_guidance() {
        let (temp, repo) = worktree();
        let tree = capture_git_tree_oid(&repo).unwrap();
        let parent = repo.parent().unwrap();
        let guidance = parent.join(AGENTS_MD_NAME);
        let outside = temp.path().join("secret.txt");
        fs::write(&outside, "private").unwrap();
        symlink(outside, &guidance).unwrap();
        assert!(discover_agents_docs(&repo).is_empty());
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());

        fs::remove_file(&guidance).unwrap();
        fs::write(parent.join("user.md"), "user").unwrap();
        symlink("user.md", &guidance).unwrap();
        let expected = [doc(parent, "user")];
        assert_eq!(discover_agents_docs(&repo), expected);
        assert_eq!(discover_agents_docs_for_git_tree(&repo, &tree), expected);

        fs::remove_file(&guidance).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "discarded").unwrap();
        symlink(repo.join(AGENTS_MD_NAME), guidance).unwrap();
        assert!(discover_agents_docs_for_git_tree(&repo, &tree).is_empty());
    }

    #[test]
    fn truncate_utf8_preserves_code_point_boundaries() {
        let text = "a\u{e9}\u{540d}";
        let bytes = text.as_bytes();
        assert_eq!(truncate_utf8(bytes, 0), b"");
        assert_eq!(truncate_utf8(bytes, 1), b"a");
        assert_eq!(truncate_utf8(bytes, 2), b"a");
        assert_eq!(truncate_utf8(bytes, 3), b"a\xc3\xa9");
        assert_eq!(truncate_utf8(bytes, bytes.len()), bytes);
    }

    #[test]
    fn missing_guidance_leaves_the_system_prompt_unchanged() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir(&repo).unwrap();

        let prompt = compose_system_prompt("base prompt", &repo);
        assert_eq!(prompt, "base prompt");
    }

    #[test]
    fn ancestor_guidance_precedes_repository_guidance() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("nested").join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(dir.path().join(AGENTS_MD_NAME), "outer rules").unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "inner rules").unwrap();

        let docs = discover_agents_docs(&repo);
        let texts: Vec<&str> = docs.iter().map(|doc| doc.text.as_str()).collect();
        assert_eq!(texts, vec!["outer rules", "inner rules"]);

        let prompt = compose_system_prompt("base prompt", &repo);
        let outer = prompt.find("outer rules").unwrap();
        let inner = prompt.find("inner rules").unwrap();
        assert!(
            outer < inner,
            "ancestor guidance must precede repository guidance"
        );
    }

    #[test]
    fn byte_budget_clips_the_least_specific_guidance() {
        let dir = TempDir::new().unwrap();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        let large = "x".repeat(AGENTS_MD_TOTAL_BYTE_CAP);
        fs::write(dir.path().join(AGENTS_MD_NAME), &large).unwrap();
        fs::write(repo.join(AGENTS_MD_NAME), "inner rules").unwrap();

        let docs = discover_agents_docs(&repo);
        assert_eq!(docs.len(), 2);
        let inner = docs.iter().find(|doc| doc.path.starts_with(&repo)).unwrap();
        assert_eq!(inner.text, "inner rules");
        assert!(
            !inner.truncated,
            "the repository root keeps its full budget"
        );

        let outer = docs
            .iter()
            .find(|doc| doc.path == dir.path().join(AGENTS_MD_NAME))
            .unwrap();
        assert!(outer.truncated);
        assert_eq!(
            inner.text.len() + outer.text.len(),
            AGENTS_MD_TOTAL_BYTE_CAP
        );
        let section = compose_section(&docs).unwrap();
        assert!(section.contains("(truncated at the 32768-byte total AGENTS.md budget)"));
    }

    #[test]
    fn rendered_section_names_each_source_path() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join(AGENTS_MD_NAME), "rules\n").unwrap();

        let docs = discover_agents_docs(dir.path());
        let section = compose_section(&docs).unwrap();
        assert!(section.starts_with("[REPOSITORY GUIDANCE]"));
        assert!(section.contains(&format!(
            "--- {} ---",
            dir.path().join(AGENTS_MD_NAME).display()
        )));
        assert!(section.contains("rules\n"));
    }
}
